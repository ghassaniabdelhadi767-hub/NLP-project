"""
config.py — Configuration centralisée de ChatFR
================================================
Toutes les variables de performance sont ici.
Modifiez ce fichier ou utilisez des variables d'environnement.
"""

import os

# ── Choix du modèle Ollama ────────────────────────────────────────────────────
# Ordre de grandeur par taille de modèle (les temps exacts dépendent FORTEMENT
# du CPU de la machine — les chiffres ci-dessous sont indicatifs, pas garantis ;
# sur un CPU 8 coeurs sans GPU, ils peuvent être 5-10x plus lents qu'annoncé) :
#   qwen2.5:1.5b-instruct-q4_K_M → le plus rapide, recommandé pour CPU pur <5s
#   llama3.2:3b                  → classe 3B, ~2x plus lent que 1.5B
#   qwen2.5:3b-instruct-q4_K_M  → classe 3B, comparable à llama3.2:3b
#   qwen3:4b                     → classe 4B, plus lent, meilleure qualité
#   llama3:8b / mistral (7B)      → trop lent pour un objectif <5s sur CPU pur

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b-instruct-q4_K_M")

# ── Backend LLM actif ─────────────────────────────────────────────────────────
# "ollama" : Ollama uniquement — Claude n'est JAMAIS appelé, même si une clé
#            ANTHROPIC_API_KEY est présente dans l'environnement.
# "auto"   : Claude en principal, Ollama en fallback automatique (comportement
#            historique du projet).
# "claude" : Claude uniquement, pas de fallback Ollama.
LLM_BACKEND = os.environ.get("LLM_BACKEND", "auto").lower()

# Modèle Claude (principal)
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")

# ── Ollama — paramètres de performance ───────────────────────────────────────
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# keep_alive : -1 = garder le modèle en mémoire indéfiniment
# IMPORTANT : doit être un entier, pas une chaîne "-1" (bug Ollama)
OLLAMA_KEEP_ALIVE = int(os.environ.get("OLLAMA_KEEP_ALIVE_SEC", "-1"))

# Paramètres de génération optimisés pour la vitesse
OLLAMA_OPTIONS = {
    "temperature": float(os.environ.get("OLLAMA_TEMPERATURE", "0.1")),  # Réduit : moins d'hésitation, plus direct
    "num_predict": int(os.environ.get("OLLAMA_NUM_PREDICT", "120")),     # Réduit : réponses plus courtes = plus rapide
    "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "1024")),           # Réduit : contexte minimal (était 2048)
    "num_thread": int(os.environ.get("OLLAMA_NUM_THREAD", "0")),        # 0 = auto-détection
    "repeat_penalty": 1.1,                                               # Évite les répétitions
    "top_k": int(os.environ.get("OLLAMA_TOP_K", "10")),                 # Réduit le pool de tokens candidats
    "top_p": float(os.environ.get("OLLAMA_TOP_P", "0.5")),             # Sampling plus agressif = plus rapide
}

# Supprimer num_thread si 0 (laisser Ollama décider)
if OLLAMA_OPTIONS["num_thread"] == 0:
    del OLLAMA_OPTIONS["num_thread"]

# ── Timeouts ──────────────────────────────────────────────────────────────────
CLAUDE_TIMEOUT_SEC = int(os.environ.get("CLAUDE_TIMEOUT_SEC", "8"))
OLLAMA_TIMEOUT_SEC = int(os.environ.get("OLLAMA_TIMEOUT_SEC", "25"))
OLLAMA_PRELOAD_TIMEOUT_SEC = int(os.environ.get("OLLAMA_PRELOAD_TIMEOUT_SEC", "120"))

# ── Tokens de réponse maximum ─────────────────────────────────────────────────
CLAUDE_MAX_TOKENS = int(os.environ.get("CLAUDE_MAX_TOKENS", "200"))

# ── Historique LLM ────────────────────────────────────────────────────────────
# Nombre de paires (question/réponse) gardées en contexte LLM
MAX_HISTORY_PAIRS = int(os.environ.get("MAX_HISTORY_PAIRS", "3"))

# ── RAG ───────────────────────────────────────────────────────────────────────
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "2"))          # Passages max injectés (était 3)
RAG_MAX_CHUNK_WORDS = int(os.environ.get("RAG_MAX_CHUNK_WORDS", "80"))  # Mots par chunk (était 100)
RAG_MAX_CONTEXT_CHARS = int(os.environ.get("RAG_MAX_CONTEXT_CHARS", "800"))  # Limite contexte injecté (était 1200)
RAG_KNOWLEDGE_BOOST = float(os.environ.get("RAG_KNOWLEDGE_BOOST", "2.5"))  # Priorité knowledge/ vs site web

# ── Cache ─────────────────────────────────────────────────────────────────────
CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "true").lower() == "true"
CACHE_MAX_ENTRIES = int(os.environ.get("CACHE_MAX_ENTRIES", "200"))
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "3600"))  # 1 heure
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", "0.85"))

# ── Monitoring ────────────────────────────────────────────────────────────────
PERF_MONITORING = os.environ.get("PERF_MONITORING", "true").lower() == "true"
PERF_WARN_THRESHOLD_SEC = float(os.environ.get("PERF_WARN_THRESHOLD_SEC", "5.0"))

# ── Streaming ─────────────────────────────────────────────────────────────────
OLLAMA_STREAMING = os.environ.get("OLLAMA_STREAMING", "true").lower() == "true"