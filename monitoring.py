"""
monitoring.py — Monitoring des performances ChatFR
====================================================
Mesure le temps de chaque étape du pipeline et affiche un rapport.
"""

import time
from typing import Optional, Dict

try:
    from config import PERF_MONITORING, PERF_WARN_THRESHOLD_SEC
except ImportError:
    PERF_MONITORING = True
    PERF_WARN_THRESHOLD_SEC = 5.0


class Chrono:
    """Chronomètre simple pour mesurer les étapes du pipeline."""

    def __init__(self):
        self._debut_global = time.perf_counter()
        self._etapes: Dict[str, float] = {}
        self._debuts: Dict[str, float] = {}

    def debut(self, etape: str):
        """Démarre le chrono pour une étape."""
        self._debuts[etape] = time.perf_counter()

    def fin(self, etape: str) -> float:
        """Termine le chrono pour une étape et retourne la durée en secondes."""
        if etape not in self._debuts:
            return 0.0
        duree = time.perf_counter() - self._debuts[etape]
        self._etapes[etape] = duree
        return duree

    def total(self) -> float:
        """Retourne le temps total écoulé depuis la création du chrono."""
        return time.perf_counter() - self._debut_global

    def rapport(self) -> Dict[str, float]:
        """Retourne toutes les durées mesurées + le total."""
        r = dict(self._etapes)
        r["total"] = self.total()
        return r


class PerfMonitor:
    """
    Moniteur de performance global qui accumule des statistiques
    sur toutes les requêtes de la session.
    """

    def __init__(self):
        self._enabled = PERF_MONITORING
        self._warn_threshold = PERF_WARN_THRESHOLD_SEC
        self._sessions: list = []  # Liste de dicts de rapport

    def enregistrer(self, rapport: Dict[str, float], source: Optional[str] = None):
        """Enregistre un rapport de performance pour une requête."""
        if not self._enabled:
            return
        entree = dict(rapport)
        entree["source"] = source
        entree["timestamp"] = time.time()
        self._sessions.append(entree)

    def afficher_rapport(
        self,
        rapport: Dict[str, float],
        source: Optional[str] = None,
        couleurs: bool = True,
    ):
        """Affiche le rapport de performance pour une requête."""
        if not self._enabled:
            return

        total = rapport.get("total", 0)

        # Couleurs ANSI
        if couleurs:
            GRIS = "\033[90m"
            VERT = "\033[92m"
            JAUNE = "\033[93m"
            ROUGE = "\033[91m"
            RESET = "\033[0m"
            BOLD = "\033[1m"
        else:
            GRIS = VERT = JAUNE = ROUGE = RESET = BOLD = ""

        couleur_total = VERT if total < 3.0 else JAUNE if total < 5.0 else ROUGE

        etapes_affichees = {
            "sentiment": "sentiment ",
            "rag": "rag      ",
            "cache": "cache    ",
            "llm": "llm      ",
        }

        print(f"\n  {GRIS}┌─ {BOLD}[PERFORMANCE]{RESET}{GRIS} ──────────────────────────────┐{RESET}")
        for cle, label in etapes_affichees.items():
            if cle in rapport:
                duree = rapport[cle]
                couleur = VERT if duree < 0.5 else JAUNE if duree < 2.0 else ROUGE
                print(f"  {GRIS}│  {label}: {couleur}{duree*1000:.0f} ms{RESET}")

        src_str = f" [{source}]" if source else ""
        print(f"  {GRIS}│  total   : {couleur_total}{BOLD}{total:.2f} s{src_str}{RESET}")

        if total > self._warn_threshold:
            print(f"  {GRIS}│  {JAUNE}⚠ Dépasse l'objectif de {self._warn_threshold}s{RESET}")

        print(f"  {GRIS}└──────────────────────────────────────────┘{RESET}")

    def resume_session(self) -> Dict:
        """Retourne un résumé des performances de toute la session."""
        if not self._sessions:
            return {}

        totaux = [s.get("total", 0) for s in self._sessions]
        llm_temps = [s.get("llm", 0) for s in self._sessions if "llm" in s]

        return {
            "nb_requetes": len(self._sessions),
            "temps_moyen_total": round(sum(totaux) / len(totaux), 2),
            "temps_max_total": round(max(totaux), 2),
            "temps_min_total": round(min(totaux), 2),
            "temps_moyen_llm": round(sum(llm_temps) / len(llm_temps), 2) if llm_temps else 0,
        }


# Instance globale
moniteur = PerfMonitor()
