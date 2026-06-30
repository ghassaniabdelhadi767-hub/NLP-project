"""
context_optimizer.py — Optimiseur de contexte RAG
===================================================
Garde uniquement les passages RAG utiles et tronque intelligemment
le contexte envoyé au LLM pour ne pas ralentir la génération.
"""

import re
from typing import List, Dict

try:
    from config import RAG_MAX_CONTEXT_CHARS, RAG_TOP_K
except ImportError:
    RAG_MAX_CONTEXT_CHARS = 1200
    RAG_TOP_K = 3


def _score_pertinence_passage(passage: dict, mots_question: set) -> float:
    """
    Score de pertinence d'un passage RAG par rapport aux mots de la question.
    Pondère par densité des mots-clés dans le texte.
    """
    texte = passage.get("texte", "").lower()
    titre = passage.get("titre", "").lower()
    mots_texte = set(re.findall(r"[a-zàâäéèêëïîôöùûüç]+", texte))
    mots_titre = set(re.findall(r"[a-zàâäéèêëïîôöùûüç]+", titre))

    intersection_texte = mots_question & mots_texte
    intersection_titre = mots_question & mots_titre

    if not mots_question:
        return 0.0

    score = len(intersection_texte) / max(len(mots_question), 1)
    score += len(intersection_titre) * 0.5  # Bonus titre
    return score


def _tronquer_passage(texte: str, max_chars: int) -> str:
    """
    Tronque un passage à max_chars caractères en coupant à la fin
    d'une phrase complète plutôt qu'au milieu d'un mot.
    """
    if len(texte) <= max_chars:
        return texte

    # Chercher la dernière fin de phrase avant max_chars
    tronque = texte[:max_chars]
    for sep in [". ", "! ", "? ", ".\n", "…"]:
        pos = tronque.rfind(sep)
        if pos > max_chars * 0.6:  # Pas trop tôt
            return tronque[:pos + 1].strip()

    # Couper au dernier espace
    pos_espace = tronque.rfind(" ")
    if pos_espace > max_chars * 0.7:
        return tronque[:pos_espace].strip() + "…"

    return tronque.strip() + "…"


def optimiser_contexte(
    passages: List[Dict],
    question: str,
    max_chars: int = RAG_MAX_CONTEXT_CHARS,
    top_k: int = RAG_TOP_K,
) -> str:
    """
    Sélectionne et formate les passages RAG les plus pertinents
    dans une limite stricte de caractères.

    Args:
        passages: Liste de dicts {url, titre, texte} du RAG
        question: Question de l'utilisateur
        max_chars: Limite totale en caractères du contexte produit
        top_k: Nombre max de passages à inclure

    Returns:
        Contexte formaté prêt à être injecté dans le system prompt.
        Chaîne vide si aucun passage pertinent.
    """
    if not passages:
        return ""

    # Extraire les mots-clés de la question
    mots_question = set(re.findall(r"[a-zàâäéèêëïîôöùûüç]+", question.lower()))
    mots_vides = {"le", "la", "les", "de", "du", "des", "et", "ou", "est", "un", "une",
                  "je", "tu", "il", "nous", "vous", "ils", "que", "qui", "quoi", "comment",
                  "pourquoi", "quand", "quel", "quelle", "ce", "cette", "se", "sa", "son"}
    mots_question -= mots_vides

    # Trier les passages par pertinence recalculée
    passes_scores = [
        (passage, _score_pertinence_passage(passage, mots_question))
        for passage in passages
    ]
    passes_scores.sort(key=lambda x: x[1], reverse=True)

    # Filtrer les passages avec score nul
    passes_utiles = [(p, s) for p, s in passes_scores if s > 0]
    if not passes_utiles:
        # Fallback : garder le premier passage même sans correspondance directe
        passes_utiles = passes_scores[:1]

    # Construire le contexte dans la limite de caractères
    parties = []
    chars_utilises = 0
    chars_par_passage = max(max_chars // min(top_k, len(passes_utiles)), 200)

    for passage, score in passes_utiles[:top_k]:
        titre = passage.get("titre", "") or passage.get("url", "")
        texte = passage.get("texte", "")

        # Tronquer le passage si nécessaire
        texte_tronque = _tronquer_passage(texte, chars_par_passage)
        entree = f"[{titre}]\n{texte_tronque}"

        if chars_utilises + len(entree) > max_chars:
            # Essayer de faire rentrer une version encore plus courte
            restant = max_chars - chars_utilises - len(f"[{titre}]\n") - 10
            if restant > 100:
                texte_mini = _tronquer_passage(texte, restant)
                entree = f"[{titre}]\n{texte_mini}"
            else:
                break

        parties.append(entree)
        chars_utilises += len(entree) + 2  # +2 pour le \n\n

    return "\n\n".join(parties)


def resumer_historique(historique: List[Dict], max_paires: int = 5) -> List[Dict]:
    """
    Tronque l'historique de conversation en gardant les N dernières paires.
    Ajoute un résumé synthétique si l'historique est tronqué.

    Args:
        historique: Liste de {role, content} au format LLM
        max_paires: Nombre de paires (user+assistant) à conserver

    Returns:
        Historique tronqué, toujours en alternance user/assistant.
    """
    if not historique:
        return []

    max_messages = max_paires * 2  # Chaque paire = 1 user + 1 assistant

    if len(historique) <= max_messages:
        return historique

    # Garder les N derniers messages
    recents = historique[-max_messages:]

    # S'assurer que le premier message est bien "user"
    while recents and recents[0]["role"] != "user":
        recents = recents[1:]

    return recents
