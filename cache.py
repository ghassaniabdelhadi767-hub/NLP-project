"""
cache.py — Cache de réponses LLM
==================================
Évite les appels redondants au LLM pour des questions similaires.
Stockage en mémoire (reset à chaque session) + optionnellement sur disque.
"""

import hashlib
import time
import re
from typing import Optional

try:
    from config import CACHE_ENABLED, CACHE_MAX_ENTRIES, CACHE_TTL_SECONDS
except ImportError:
    CACHE_ENABLED = True
    CACHE_MAX_ENTRIES = 200
    CACHE_TTL_SECONDS = 3600


def _normaliser_question(question: str) -> str:
    """Normalise une question pour la comparaison (insensible à la casse/ponctuation)."""
    q = question.lower().strip()
    q = re.sub(r"[!?.,;:'\"]", "", q)
    q = re.sub(r"\s+", " ", q)
    return q


def _hash_question(question: str) -> str:
    """Génère un hash MD5 court de la question normalisée."""
    normalise = _normaliser_question(question)
    return hashlib.md5(normalise.encode("utf-8")).hexdigest()[:12]


def _similarite_jaccard(q1: str, q2: str) -> float:
    """Calcule la similarité de Jaccard entre deux questions (0.0 → 1.0)."""
    mots1 = set(_normaliser_question(q1).split())
    mots2 = set(_normaliser_question(q2).split())
    if not mots1 and not mots2:
        return 1.0
    if not mots1 or not mots2:
        return 0.0
    intersection = mots1 & mots2
    union = mots1 | mots2
    return len(intersection) / len(union)


class CacheLLM:
    """
    Cache LLM en mémoire avec :
    - Lookup par hash exact (O(1))
    - Fallback par similarité Jaccard (évite les variantes orthographiques)
    - TTL configurable
    - Éviction LRU simple (oldest-first)
    """

    def __init__(self):
        # {hash: {question, response, source, timestamp, hits}}
        self._store: dict = {}
        self._enabled = CACHE_ENABLED
        self._max_entries = CACHE_MAX_ENTRIES
        self._ttl = CACHE_TTL_SECONDS
        self.stats = {"hits": 0, "misses": 0, "evictions": 0}

    def _est_expire(self, entree: dict) -> bool:
        return (time.time() - entree["timestamp"]) > self._ttl

    def _nettoyer_expires(self):
        """Supprime les entrées expirées."""
        expires = [k for k, v in self._store.items() if self._est_expire(v)]
        for k in expires:
            del self._store[k]

    def _evincer_si_plein(self):
        """Évince les entrées les plus anciennes si le cache est plein."""
        if len(self._store) >= self._max_entries:
            # Trier par timestamp ascendant (plus vieux en premier)
            tries = sorted(self._store.items(), key=lambda x: x[1]["timestamp"])
            nb_a_supprimer = max(1, len(tries) // 10)  # Supprimer 10%
            for k, _ in tries[:nb_a_supprimer]:
                del self._store[k]
                self.stats["evictions"] += 1

    def get(self, question: str, seuil_similarite: float = 0.85) -> Optional[dict]:
        """
        Cherche une réponse en cache pour la question donnée.
        Retourne le dict {texte, source, cache_hit: True} ou None.
        """
        if not self._enabled:
            return None

        self._nettoyer_expires()
        hash_q = _hash_question(question)

        # 1) Lookup exact par hash
        if hash_q in self._store:
            entree = self._store[hash_q]
            if not self._est_expire(entree):
                entree["hits"] += 1
                self.stats["hits"] += 1
                return {
                    "texte": entree["response"],
                    "source": entree["source"],
                    "cache_hit": True,
                    "cache_age_sec": int(time.time() - entree["timestamp"]),
                }

        # 2) Fallback similarité Jaccard (pour les variantes légères)
        if seuil_similarite < 1.0 and len(question.split()) >= 3:
            for k, entree in self._store.items():
                if self._est_expire(entree):
                    continue
                sim = _similarite_jaccard(question, entree["question"])
                if sim >= seuil_similarite:
                    entree["hits"] += 1
                    self.stats["hits"] += 1
                    return {
                        "texte": entree["response"],
                        "source": entree["source"],
                        "cache_hit": True,
                        "cache_age_sec": int(time.time() - entree["timestamp"]),
                        "similarite": round(sim, 2),
                    }

        self.stats["misses"] += 1
        return None

    def set(self, question: str, response: str, source: str):
        """Stocke une réponse dans le cache."""
        if not self._enabled or not response:
            return

        self._evincer_si_plein()
        hash_q = _hash_question(question)
        self._store[hash_q] = {
            "question": question,
            "response": response,
            "source": source,
            "timestamp": time.time(),
            "hits": 0,
        }

    def invalidate(self, question: str):
        """Supprime une entrée spécifique du cache."""
        hash_q = _hash_question(question)
        self._store.pop(hash_q, None)

    def vider(self):
        """Vide complètement le cache."""
        self._store.clear()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0}

    def rapport(self) -> dict:
        """Retourne les statistiques du cache."""
        total = self.stats["hits"] + self.stats["misses"]
        taux = (self.stats["hits"] / total * 100) if total > 0 else 0
        return {
            "actif": self._enabled,
            "entrees": len(self._store),
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "taux_hit": round(taux, 1),
            "evictions": self.stats["evictions"],
        }


# Instance globale partagée
cache_llm = CacheLLM()
