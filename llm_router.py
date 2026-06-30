"""
llm_router.py — Routeur LLM optimisé
=====================================
Claude API (principal) + Ollama (fallback offline) avec :
- Streaming Ollama (tokens affichés dès réception)
- Cache de réponses (évite les appels redondants)
- keep_alive=-1 (modèle en mémoire permanente)
- Paramètres de vitesse agressifs
- Contexte RAG optimisé
"""

import os
import re
import sys
import time
import json
import requests 
from typing import Optional, Iterator

from config import (
    CLAUDE_MODEL, CLAUDE_TIMEOUT_SEC, CLAUDE_MAX_TOKENS,
    OLLAMA_MODEL, OLLAMA_URL, OLLAMA_KEEP_ALIVE, OLLAMA_OPTIONS,
    OLLAMA_TIMEOUT_SEC, OLLAMA_PRELOAD_TIMEOUT_SEC, OLLAMA_STREAMING,
    MAX_HISTORY_PAIRS, LLM_BACKEND,
)
from cache import cache_llm
from context_optimizer import resumer_historique

# Import RAG Evoleo (optionnel)
try:
    from rag_evoleo import construire_system_prompt_rag, initialiser_rag
    RAG_DISPONIBLE = True
except ImportError:
    RAG_DISPONIBLE = False


# ── System prompts ────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_BASE = (
    "Tu es ChatFR, un assistant conversationnel intelligent qui parle exclusivement en français. "
    "Tu réponds à toutes les questions de manière claire, précise et naturelle. "
    "Tu es chaleureux, pédagogue et tu adaptes ton niveau de langage à l'utilisateur. "
    "Réponds toujours en français, même si la question est dans une autre langue. "
    "Sois très concis : 1 à 3 phrases maximum, sauf si l'utilisateur demande explicitement plus de détails. "
    "Évite les listes à puces, préfère un style conversationnel direct, sans formules d'introduction inutiles."
)


def get_api_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "")


def get_system_prompt(question: str = "") -> str:
    """Retourne le system prompt, enrichi avec le contexte RAG si disponible."""
    if RAG_DISPONIBLE:
        return construire_system_prompt_rag(question)
    return _SYSTEM_PROMPT_BASE


# ── Claude API ────────────────────────────────────────────────────────────────

def appeler_claude(messages_hist: list, question: str):
    """Retourne (texte, 'claude') ou (None, erreur_str)."""
    api_key = get_api_key()
    if not api_key:
        return None, "claude_no_key"

    messages = resumer_historique(list(messages_hist), MAX_HISTORY_PAIRS)
    messages.append({"role": "user", "content": question})

    # Garantir l'alternance user/assistant (exigée par Claude)
    messages_valides = []
    dernier_role = None
    for m in messages:
        if m["role"] == dernier_role:
            continue
        messages_valides.append({"role": m["role"], "content": str(m["content"])})
        dernier_role = m["role"]

    if not messages_valides or messages_valides[0]["role"] != "user":
        messages_valides = [{"role": "user", "content": question}]

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": CLAUDE_MODEL,
        "max_tokens": CLAUDE_MAX_TOKENS,
        "system": get_system_prompt(question),
        "messages": messages_valides,
    }

    try:
        t0 = time.perf_counter()
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=payload,
            timeout=CLAUDE_TIMEOUT_SEC,
        )
        if os.environ.get("DEBUG_LATENCE"):
            print(f"  [debug] Claude HTTP : {time.perf_counter() - t0:.2f}s", file=sys.stderr)

        if not r.ok:
            detail = r.json() if r.content else {}
            return None, f"claude_http{r.status_code}:{detail.get('error', {}).get('message', '')}"

        data = r.json()
        texte = data["content"][0]["text"].strip()
        return texte, "claude"

    except requests.exceptions.Timeout:
        return None, "claude_timeout"
    except requests.exceptions.ConnectionError:
        return None, "claude_offline"
    except Exception as e:
        return None, f"claude_error:{e}"


# ── Ollama — streaming ────────────────────────────────────────────────────────

def _nettoyer_texte(texte: str) -> str:
    """Supprime les balises <think> et les artefacts de génération."""
    texte = re.sub(r"<think>.*?</think>", "", texte, flags=re.DOTALL)
    texte = texte.strip()
    return texte


def appeler_ollama_stream(
    messages_hist: list,
    question: str,
    callback_token=None,
) -> tuple:
    """
    Appelle Ollama avec stream=True.
    Affiche les tokens en temps réel via callback_token(token: str).
    Retourne (texte_complet, 'ollama') ou (None, erreur_str).

    callback_token : fonction appelée pour chaque token reçu.
                     Si None, les tokens sont écrits sur stdout directement.
    """
    try:
        messages = [{"role": "system", "content": get_system_prompt(question)}]
        messages += resumer_historique(list(messages_hist), MAX_HISTORY_PAIRS)
        messages.append({"role": "user", "content": question})

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": OLLAMA_OPTIONS,
        }

        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT_SEC,
            stream=True,
        )

        if not r.ok:
            return None, f"ollama_http{r.status_code}"

        texte_complet = []
        buffer_think = []
        dans_think = False

        for ligne in r.iter_lines():
            if not ligne:
                continue
            try:
                data = json.loads(ligne.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

            token = data.get("message", {}).get("content", "")
            if not token:
                continue

            # Filtrer les balises <think> en temps réel
            buffer_think.append(token)
            texte_buffer = "".join(buffer_think)

            if "<think>" in texte_buffer:
                dans_think = True

            if dans_think:
                if "</think>" in texte_buffer:
                    # Extraire ce qui suit </think>
                    apres = texte_buffer.split("</think>", 1)[1]
                    buffer_think = [apres]
                    dans_think = False
                    if apres:
                        texte_complet.append(apres)
                        if callback_token:
                            callback_token(apres)
                        else:
                            print(apres, end="", flush=True)
                # Sinon on accumule sans afficher
                continue

            # Token normal : afficher immédiatement
            texte_complet.append(token)
            if callback_token:
                callback_token(token)
            else:
                print(token, end="", flush=True)
            buffer_think = []

            if data.get("done"):
                break

        texte_final = _nettoyer_texte("".join(texte_complet))
        return texte_final, "ollama"

    except requests.exceptions.ConnectionError:
        return None, "ollama_offline"
    except requests.exceptions.Timeout:
        return None, "ollama_timeout"
    except Exception as e:
        return None, f"ollama_error:{e}"


def appeler_ollama_sync(messages_hist: list, question: str) -> tuple:
    """
    Appelle Ollama sans streaming (stream=False).
    Retourne (texte, 'ollama') ou (None, erreur_str).
    Utilisé quand le streaming n'est pas souhaité (tests, API).
    """
    try:
        messages = [{"role": "system", "content": get_system_prompt(question)}]
        messages += resumer_historique(list(messages_hist), MAX_HISTORY_PAIRS)
        messages.append({"role": "user", "content": question})

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": OLLAMA_OPTIONS,
        }

        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT_SEC,
        )

        if not r.ok:
            return None, f"ollama_http{r.status_code}"

        texte = r.json()["message"]["content"].strip()
        texte = _nettoyer_texte(texte)
        return texte, "ollama"

    except requests.exceptions.ConnectionError:
        return None, "ollama_offline"
    except requests.exceptions.Timeout:
        return None, "ollama_timeout"
    except Exception as e:
        return None, f"ollama_error:{e}"


# ── Vérifications ──────────────────────────────────────────────────────────────

def verifier_claude() -> bool:
    """
    Retourne False sans même regarder la clé API si LLM_BACKEND="ollama" :
    c'est le point de garde unique utilisé partout ailleurs (generer(),
    mode_statut, etc.), donc ce seul changement désactive Claude dans tout
    le pipeline, même si une clé ANTHROPIC_API_KEY traîne dans l'environnement.
    """
    if LLM_BACKEND == "ollama":
        return False
    return bool(get_api_key())


def verifier_ollama() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def precharger_ollama(timeout_sec: int = OLLAMA_PRELOAD_TIMEOUT_SEC) -> bool:
    """
    Force le chargement du modèle Ollama en mémoire avec keep_alive=-1.
    Envoie une requête minimale (num_predict=1) pour déclencher le chargement
    sans gaspiller de temps de génération.
    Retourne True si réussi.
    """
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "ok"}],
                "stream": True,
                "keep_alive": OLLAMA_KEEP_ALIVE,  # int, pas string
                "options": {"num_predict": 1, "temperature": 0.1},
            },
            timeout=timeout_sec,
        )
        return r.ok
    except Exception:
        return False


# ── Router principal ──────────────────────────────────────────────────────────

class LLMRouter:
    def __init__(self):
        self.historique_llm = []
        self.derniere_source = None
        self.stats = {"claude": 0, "ollama": 0, "cache": 0, "echec": 0}

    def _ajouter(self, role: str, contenu: str):
        self.historique_llm.append({"role": role, "content": contenu})
        # Garder uniquement les N dernières paires
        max_msg = MAX_HISTORY_PAIRS * 2
        if len(self.historique_llm) > max_msg:
            self.historique_llm = self.historique_llm[-max_msg:]

    def generer(self, question: str, streaming: bool = False, callback_stream=None) -> dict:
        """
        Génère une réponse pour la question donnée.

        Args:
            question: Question de l'utilisateur
            streaming: Si True et Ollama utilisé, active le streaming
            callback_stream: Fonction appelée pour chaque token en mode stream.
                             Si None et streaming=True, tokens écrits sur stdout.

        Returns:
            {texte, source, succes, erreur, cache_hit}
        """
        # 1) Vérifier le cache d'abord
        cache_result = cache_llm.get(question)
        if cache_result:
            self.stats["cache"] += 1
            self.derniere_source = cache_result["source"]
            return {
                "texte": cache_result["texte"],
                "source": cache_result["source"],
                "succes": True,
                "erreur": None,
                "cache_hit": True,
            }

        # 2) Claude (principal)
        if verifier_claude():
            reponse, source = appeler_claude(self.historique_llm, question)
            if reponse:
                self._ajouter("user", question)
                self._ajouter("assistant", reponse)
                self.derniere_source = "claude"
                self.stats["claude"] += 1
                cache_llm.set(question, reponse, "claude")
                return {
                    "texte": reponse,
                    "source": "claude",
                    "succes": True,
                    "erreur": None,
                    "cache_hit": False,
                }
            erreur_claude = source
        else:
            erreur_claude = "claude_desactive(LLM_BACKEND=ollama)" if LLM_BACKEND == "ollama" else "claude_no_key"

        # 3) Ollama fallback (sauf si LLM_BACKEND="claude" : pas de fallback voulu)
        if LLM_BACKEND == "claude":
            self.stats["echec"] += 1
            self.derniere_source = None
            return {
                "texte": None,
                "source": None,
                "succes": False,
                "erreur": f"Claude: {erreur_claude} | Ollama désactivé (LLM_BACKEND=claude)",
                "cache_hit": False,
            }

        if streaming and OLLAMA_STREAMING:
            reponse, source = appeler_ollama_stream(
                self.historique_llm, question, callback_token=callback_stream
            )
        else:
            reponse, source = appeler_ollama_sync(self.historique_llm, question)

        if reponse:
            self._ajouter("user", question)
            self._ajouter("assistant", reponse)
            self.derniere_source = "ollama"
            self.stats["ollama"] += 1
            cache_llm.set(question, reponse, "ollama")
            return {
                "texte": reponse,
                "source": "ollama",
                "succes": True,
                "erreur": erreur_claude,
                "cache_hit": False,
            }

        # 4) Échec total
        self.stats["echec"] += 1
        self.derniere_source = None
        return {
            "texte": None,
            "source": None,
            "succes": False,
            "erreur": f"Claude: {erreur_claude} | Ollama: {source}",
            "cache_hit": False,
        }

    def statut(self) -> dict:
        cache_r = cache_llm.rapport()
        return {
            "claude": {"disponible": verifier_claude(), "appels": self.stats["claude"]},
            "ollama": {"disponible": verifier_ollama(), "appels": self.stats["ollama"]},
            "cache": {"hits": cache_r["hits"], "taux": cache_r["taux_hit"]},
            "echecs": self.stats["echec"],
        }

    def reinitialiser_contexte(self):
        self.historique_llm = []

    def vider_cache(self):
        cache_llm.vider()

    # Alias de compatibilité
    CLAUDE_MODEL = CLAUDE_MODEL
    OLLAMA_MODEL = OLLAMA_MODEL
    OLLAMA_URL = OLLAMA_URL