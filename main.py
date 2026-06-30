#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════╗
║           ChatFR – Chatbot NLP Français              ║
║   Claude API (principal) + Ollama (fallback offline) ║
║   Conversation naturelle + Analyse de sentiments     ║
║   [OPTIMISÉ — objectif réponse < 5s]                 ║
╚══════════════════════════════════════════════════════╝
Usage :
    python3 main.py                    Mode interactif
    python3 main.py --demo             Démonstration
    python3 main.py --test             Tests sentiment
    python3 main.py --statut           Statut des LLMs
    python3 main.py --perf             Rapport performance session
    python3 main.py --rag-update       Crawl/rafraîchit l'index RAG
    python3 main.py --rag-update --force   Force un recrawl complet

Variables d'environnement clés :
    ANTHROPIC_API_KEY=sk-...           Clé Claude
    OLLAMA_URL=http://localhost:11434  URL Ollama
    OLLAMA_MODEL= qwen2.5:3b-instruct-q4_K_M       Modèle Ollama (recommandé pour <5s)
    PERF_MONITORING=true              Afficher les métriques de performance
    CACHE_ENABLED=true                Activer le cache de réponses
"""

import sys
import os
import re
import time
import threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── Couleurs ANSI ─────────────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    ROUGE  = "\033[91m"
    VERT   = "\033[92m"
    JAUNE  = "\033[93m"
    BLEU   = "\033[94m"
    VIOLET = "\033[95m"
    CYAN   = "\033[96m"
    BLANC  = "\033[97m"
    GRIS   = "\033[90m"


def couleur_sentiment(label):
    return {"POSITIF": C.VERT, "NÉGATIF": C.ROUGE, "NEUTRE": C.JAUNE}.get(label, C.BLANC)


def couleur_source(source):
    return {"claude": C.VIOLET, "ollama": C.CYAN}.get(source or "", C.GRIS)


def badge_source(source):
    badges = {
        "claude": f"{C.VIOLET}[Claude ✦]{C.RESET}",
        "ollama": f"{C.CYAN}[Ollama ◎]{C.RESET}",
        "cache":  f"{C.JAUNE}[Cache ⚡]{C.RESET}",
        "local":  f"{C.VERT}[Local ✓]{C.RESET}",
    }
    return badges.get(source or "", f"{C.GRIS}[local]{C.RESET}")


def formater_gras(texte):
    """Convertit **texte** en gras ANSI."""
    return re.sub(r"\*\*(.+?)\*\*", f"{C.BOLD}\\1{C.RESET}", texte)


def formater_duree(duree_sec):
    if duree_sec < 1:
        return f"{duree_sec * 1000:.0f} ms"
    elif duree_sec < 60:
        return f"{duree_sec:.2f} s"
    else:
        return f"{int(duree_sec // 60)} min {duree_sec % 60:.0f} s"


# ── Affichage ─────────────────────────────────────────────────────────────────

def afficher_entete(statut_llm):
    from config import OLLAMA_MODEL, CLAUDE_MODEL
    claude_dispo = statut_llm["claude"]["disponible"]
    ollama_dispo = statut_llm["ollama"]["disponible"]
    claude_badge = f"{C.VERT}Actif{C.RESET}" if claude_dispo else f"{C.ROUGE}Inactif{C.RESET}"
    ollama_badge = f"{C.VERT}Actif{C.RESET}" if ollama_dispo else f"{C.JAUNE}Hors ligne{C.RESET}"

    print(f"""
{C.CYAN}{C.BOLD}╔══════════════════════════════════════════════════════╗
║         ChatFR — Chatbot NLP Français [TURBO]        ║
║   Claude API + Ollama  •  Analyse de sentiments      ║
╚══════════════════════════════════════════════════════╝{C.RESET}

  {C.VIOLET}Claude ({CLAUDE_MODEL}){C.RESET}  →  {claude_badge}
  {C.CYAN}Ollama ({OLLAMA_MODEL}){C.RESET}   →  {ollama_badge}

{C.GRIS}Commandes spéciales :{C.RESET}
  {C.CYAN}sentiment <texte>{C.RESET}   → Analyser le sentiment
  {C.CYAN}historique{C.RESET}          → Voir l'historique
  {C.CYAN}statut{C.RESET}              → Statut des LLMs + cache
  {C.CYAN}reset{C.RESET}               → Effacer le contexte
  {C.CYAN}perf{C.RESET}                → Rapport de performance
  {C.CYAN}quitter / exit{C.RESET}      → Quitter

{C.GRIS}{'─' * 54}{C.RESET}""")


def afficher_badge_sentiment(resultat, compact=True):
    couleur = couleur_sentiment(resultat["label"])
    if compact:
        print(
            f"  {C.GRIS}│ Sentiment : {couleur}{resultat['label']}{C.RESET}"
            f"  {C.GRIS}Score : {couleur}{resultat['score']:+.2f}{C.RESET}"
            f"  {C.GRIS}Conf. : {resultat['confiance']}%{C.RESET}"
        )
        if resultat["mots_cles"]:
            mots = ", ".join(resultat["mots_cles"][:5])
            print(f"  {C.GRIS}│ Mots-clés : {C.DIM}{mots}{C.RESET}")


def afficher_reponse_bot_debut(source=None):
    """Affiche l'en-tête de réponse avant le streaming."""
    src_badge = badge_source(source)
    couleur = couleur_source(source)
    print(f"\n{couleur}{C.BOLD} ChatFR {src_badge} :{C.RESET}")
    print(f"  {couleur}", end="", flush=True)


def afficher_reponse_bot_fin(source=None, duree_sec=None):
    """Affiche la fin de réponse après le streaming."""
    print(f"\033[0m", end="")  # Reset couleur après streaming
    if duree_sec is not None:
        couleur_t = C.VERT if duree_sec < 3 else C.JAUNE if duree_sec < 5 else C.ROUGE
        print(f"\n  {C.GRIS}⏱ {couleur_t}{formater_duree(duree_sec)}{C.RESET}")


def afficher_reponse_bot(texte, source=None, duree_sec=None, cache_hit=False):
    """Affiche une réponse complète (mode non-streaming)."""
    src = "cache" if cache_hit else source
    src_badge = badge_source(src)
    couleur = couleur_source(source)
    print(f"\n{couleur}{C.BOLD} ChatFR {src_badge} :{C.RESET}")
    texte_formate = formater_gras(texte)
    for ligne in texte_formate.split("\n"):
        print(f"  {couleur}{ligne}{C.RESET}")
    if duree_sec is not None:
        couleur_t = C.VERT if duree_sec < 3 else C.JAUNE if duree_sec < 5 else C.ROUGE
        print(f"  {C.GRIS}⏱ {couleur_t}{formater_duree(duree_sec)}{C.RESET}")


def afficher_statut(router):
    from cache import cache_llm
    st = router.statut()
    cache_r = cache_llm.rapport()

    print(f"\n{C.CYAN}{C.BOLD}Statut des LLMs{C.RESET}")
    for nom, info in [("Claude", st["claude"]), ("Ollama", st["ollama"])]:
        dispo = f"{C.VERT}Disponible{C.RESET}" if info["disponible"] else f"{C.ROUGE}Hors ligne{C.RESET}"
        print(f"  {nom:10} {dispo}  —  {info['appels']} appel(s)")
    print(f"  Échecs     : {C.ROUGE}{st['echecs']}{C.RESET}")
    print(f"\n{C.CYAN}{C.BOLD}Cache{C.RESET}")
    print(f"  Actif      : {C.VERT if cache_r['actif'] else C.ROUGE}{cache_r['actif']}{C.RESET}")
    print(f"  Entrées    : {cache_r['entrees']}")
    print(f"  Hits       : {C.VERT}{cache_r['hits']}{C.RESET}  ({cache_r['taux_hit']}%)")
    print(f"  Misses     : {cache_r['misses']}")
    print()


def afficher_stats_session(historique_conv, router):
    from monitoring import moniteur
    messages_user = [e for e in historique_conv if e["role"] == "user"]
    if not messages_user:
        return

    sentiments = [e["sentiment"]["label"] for e in messages_user if e.get("sentiment")]
    pos = sentiments.count("POSITIF")
    neg = sentiments.count("NÉGATIF")
    neu = sentiments.count("NEUTRE")
    st = router.statut()

    print(f"\n{C.CYAN}{C.BOLD}Résumé de la session{C.RESET}")
    print(f"  Messages échangés : {len(messages_user)}")
    print(f"  Positifs : {C.VERT}{pos}{C.RESET}  Négatifs : {C.ROUGE}{neg}{C.RESET}  Neutres : {C.JAUNE}{neu}{C.RESET}")
    if sentiments:
        humeur = max(set(sentiments), key=sentiments.count)
        print(f"  Humeur dominante  : {couleur_sentiment(humeur)}{C.BOLD}{humeur}{C.RESET}")

    print(f"  {C.VIOLET}Claude{C.RESET} : {st['claude']['appels']} appel(s)  |  "
          f"{C.CYAN}Ollama{C.RESET} : {st['ollama']['appels']} appel(s)  |  "
          f"{C.JAUNE}Cache{C.RESET} : {st['cache']['hits']} hit(s)")

    # Résumé performance
    perf = moniteur.resume_session()
    if perf:
        print(f"\n{C.CYAN}{C.BOLD}Performance moyenne{C.RESET}")
        print(f"  Temps moyen   : {C.VERT}{perf['temps_moyen_total']}s{C.RESET}")
        print(f"  Temps max     : {perf['temps_max_total']}s")
        print(f"  LLM moyen     : {perf['temps_moyen_llm']}s")
    print()


# ── Commandes locales ─────────────────────────────────────────────────────────

COMMANDES_LOCALES = {
    "quitter": re.compile(r"^(quitter?|exit|quit|q|fin|stop|terminer?)$", re.I),
    "historique": re.compile(r"^(historique|hist)$", re.I),
    "statut": re.compile(r"^(statut|status|llm)$", re.I),
    "reset": re.compile(r"^(reset|réinitialiser|effacer|nouveau)$", re.I),
    "perf": re.compile(r"^(perf|performance|perfs)$", re.I),
    "cache": re.compile(r"^(vider.cache|clear.cache)$", re.I),
    "sentiment": re.compile(r"^(sentiment|analyse)\s+(.+)$", re.I),
}


def traiter_commande_locale(saisie, historique_conv, router, temps_debut):
    """
    Tente de traiter la saisie comme commande locale.
    Retourne (traite: bool, quitter: bool)
    """
    from sentiment_fr import analyser_sentiment, rapport_sentiment
    from monitoring import moniteur

    saisie_lower = saisie.strip()

    if COMMANDES_LOCALES["quitter"].match(saisie_lower):
        afficher_reponse_bot(
            "Au revoir ! Merci pour cette conversation. À bientôt !",
            source=None,
            duree_sec=time.time() - temps_debut,
        )
        afficher_stats_session(historique_conv, router)
        return True, True

    if COMMANDES_LOCALES["statut"].match(saisie_lower):
        afficher_statut(router)
        return True, False

    if COMMANDES_LOCALES["reset"].match(saisie_lower):
        router.reinitialiser_contexte()
        afficher_reponse_bot(
            "Contexte effacé ! On repart de zéro.",
            source=None,
            duree_sec=time.time() - temps_debut,
        )
        return True, False

    if COMMANDES_LOCALES["cache"].match(saisie_lower):
        router.vider_cache()
        afficher_reponse_bot("Cache vidé !", source=None, duree_sec=time.time() - temps_debut)
        return True, False

    if COMMANDES_LOCALES["perf"].match(saisie_lower):
        perf = moniteur.resume_session()
        if perf:
            print(f"\n{C.CYAN}{C.BOLD}Performance de la session{C.RESET}")
            print(f"  Requêtes      : {perf['nb_requetes']}")
            print(f"  Temps moyen   : {C.VERT}{perf['temps_moyen_total']}s{C.RESET}")
            print(f"  Temps max     : {perf['temps_max_total']}s")
            print(f"  Temps min     : {perf['temps_min_total']}s")
            print(f"  LLM moyen     : {perf['temps_moyen_llm']}s")
        else:
            print(f"  {C.GRIS}Pas encore de données de performance.{C.RESET}")
        return True, False

    if COMMANDES_LOCALES["historique"].match(saisie_lower):
        msgs = [e for e in historique_conv if e["role"] == "user"]
        if not msgs:
            afficher_reponse_bot(
                "Pas encore d'historique ! C'est notre premier échange.",
                source=None,
                duree_sec=time.time() - temps_debut,
            )
        else:
            lignes = [f"{C.CYAN}{C.BOLD}Historique de la conversation{C.RESET}"]
            for e in historique_conv[-20:]:
                src = e.get("source", "")
                src_str = f"{badge_source(src)} " if src else ""
                texte_court = e["texte"][:70] + ("…" if len(e["texte"]) > 70 else "")
                lignes.append(f"  {src_str}{C.GRIS}{e['timestamp']}{C.RESET}  {texte_court}")
            print("\n".join(lignes))
        return True, False

    m = COMMANDES_LOCALES["sentiment"].match(saisie_lower)
    if m:
        texte_a_analyser = m.group(2)
        res = analyser_sentiment(texte_a_analyser)
        couleur = couleur_sentiment(res["label"])
        print(f"\n  {C.CYAN}{C.BOLD}Analyse de sentiment{C.RESET}")
        print(f'  Texte     : "{texte_a_analyser}"')
        print(f"  Sentiment : {couleur}{C.BOLD}{res['label']}{C.RESET}")
        print(f"  Score     : {couleur}{res['score']:+.3f}{C.RESET}")
        print(f"  Confiance : {res['confiance']}%")
        if res["mots_cles"]:
            print(f"  Mots-clés : {C.DIM}{', '.join(res['mots_cles'])}{C.RESET}")
        return True, False

    return False, False


# ── Mode interactif principal ─────────────────────────────────────────────────

def mode_interactif():
    from sentiment_fr import analyser_sentiment
    from llm_router import LLMRouter, precharger_ollama, verifier_claude
    from monitoring import moniteur
    from config import OLLAMA_STREAMING, PERF_MONITORING
    from datetime import datetime

    # Charger l'index RAG si disponible (sans crawl)
    rag_actif = False
    try:
        from rag_evoleo import initialiser_rag
        index_rag = initialiser_rag(forcer_recrawl=False, autoriser_crawl=False, verbeux=True)
        rag_actif = bool(index_rag and index_rag.get("nb_chunks"))
    except ImportError:
        pass

    router = LLMRouter()
    historique_conv = []
    statut_initial = router.statut()
    afficher_entete(statut_initial)

    # Instance locale pour les intentions simples (salutations, problèmes…)
    from chatbot_fr import ConversationFR
    conv_locale = ConversationFR()

    if rag_actif:
        print(f"  {C.GRIS}[RAG] Contexte Evoleo actif — lancez --rag-update pour rafraîchir{C.RESET}\n")

    # Préchargement Ollama intelligent
    claude_dispo = statut_initial["claude"]["disponible"]
    ollama_dispo = statut_initial["ollama"]["disponible"]

    if ollama_dispo:
        if claude_dispo:
            # Claude disponible : précharger Ollama en arrière-plan sans bloquer
            threading.Thread(target=precharger_ollama, daemon=True).start()
            print(f"  {C.GRIS}[Ollama] Préchargement en arrière-plan (Claude disponible)…{C.RESET}")
        else:
            # Claude indisponible : ATTENDRE le préchargement avant toute question
            print(f"  {C.GRIS}[Ollama] Préchargement du modèle en cours…{C.RESET}", end="\r")
            t0_pre = time.perf_counter()
            ok = precharger_ollama()
            duree_pre = time.perf_counter() - t0_pre
            if ok:
                print(f"  {C.VERT}[Ollama] Modèle chargé en {duree_pre:.1f}s — prêt à répondre.{C.RESET}" + " " * 20)
            else:
                print(f"  {C.ROUGE}[Ollama] Échec du préchargement.{C.RESET}" + " " * 20)

    print()

    while True:
        try:
            print()
            saisie = input(f"{C.VIOLET}{C.BOLD} Vous : {C.RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{C.GRIS}[Interruption] Au revoir !{C.RESET}\n")
            afficher_stats_session(historique_conv, router)
            break

        if not saisie:
            continue

        chrono = __import__("monitoring").Chrono()
        temps_debut = time.time()

        # Analyse sentiment
        chrono.debut("sentiment")
        resultat_sentiment = analyser_sentiment(saisie)
        chrono.fin("sentiment")
        afficher_badge_sentiment(resultat_sentiment, compact=True)

        # Historique
        ts = datetime.now().strftime("%H:%M:%S")
        historique_conv.append({
            "role": "user",
            "texte": saisie,
            "sentiment": resultat_sentiment,
            "source": None,
            "timestamp": ts,
        })

        # Commandes locales
        traite, quitter = traiter_commande_locale(saisie, historique_conv, router, temps_debut)
        if quitter:
            break
        if traite:
            print(f"\n{C.GRIS}{'·' * 54}{C.RESET}")
            continue

        # ── Intercepteur local (salutations + intentions simples) ─────────────
        # Évite d'appeler le LLM pour des messages qui ne nécessitent pas
        # de contexte Evoleo ni de génération : bonjour, merci, au revoir...
        intention_id_local, _ = conv_locale.detecter_intention(saisie)
        INTENTIONS_LOCALES = {
            "salutation", "aurevoir", "comment_ca_va", "qui_es_tu",
            "aide", "merci", "blague", "heure",
            "positif_declare", "negatif_declare", "probleme",
        }
        if intention_id_local in INTENTIONS_LOCALES:
            resultat_local = conv_locale.repondre(saisie, resultat_sentiment)
            reponse_locale = resultat_local["texte"]
            duree_locale = time.time() - temps_debut
            afficher_reponse_bot(reponse_locale, source=None, duree_sec=duree_locale)
            historique_conv.append({
                "role": "assistant",
                "texte": reponse_locale,
                "sentiment": None,
                "source": "local",
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            })
            # Injecter dans l'historique LLM pour garder la cohérence du contexte
            router._ajouter("user", saisie)
            router._ajouter("assistant", reponse_locale)
            if PERF_MONITORING:
                rapport = chrono.rapport()
                moniteur.enregistrer(rapport, "local")
                moniteur.afficher_rapport(rapport, source="local")
            print(f"\n{C.GRIS}{'·' * 54}{C.RESET}")
            continue

        # Vérifier cache avant d'afficher "Génération en cours"
        from cache import cache_llm
        cache_result = cache_llm.get(saisie)

        if cache_result:
            # Réponse instantanée depuis le cache
            chrono.debut("cache")
            chrono.fin("cache")
            duree_sec = time.time() - temps_debut
            afficher_reponse_bot(
                cache_result["texte"],
                source=cache_result["source"],
                duree_sec=duree_sec,
                cache_hit=True,
            )
            # Ne pas consommer le cache dans router.generer — déjà affiché
            historique_conv.append({
                "role": "assistant",
                "texte": cache_result["texte"],
                "sentiment": None,
                "source": cache_result["source"],
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            })
            # Mettre à jour l'historique LLM aussi
            router._ajouter("user", saisie)
            router._ajouter("assistant", cache_result["texte"])
            router.stats["cache"] += 1

            if PERF_MONITORING:
                rapport = chrono.rapport()
                rapport["cache"] = rapport.get("cache", duree_sec)
                moniteur.enregistrer(rapport, "cache")
                moniteur.afficher_rapport(rapport, source="cache")

        elif OLLAMA_STREAMING and not verifier_claude():
            # Mode streaming Ollama
            print(f"  {C.GRIS}Connexion à Ollama…{C.RESET}", end="\r")

            chrono.debut("rag")
            # Le RAG est appelé dans get_system_prompt() automatiquement
            chrono.fin("rag")

            # Afficher l'en-tête avant le streaming
            afficher_reponse_bot_debut(source="ollama")

            tokens_recus = []
            def on_token(token):
                tokens_recus.append(token)
                print(token, end="", flush=True)

            chrono.debut("llm")
            # Effacer le message "Connexion à Ollama…"
            print(" " * 30, end="\r")

            from llm_router import appeler_ollama_stream
            reponse_texte, source_str = appeler_ollama_stream(
                router.historique_llm, saisie, callback_token=on_token
            )
            chrono.fin("llm")
            duree_sec = time.time() - temps_debut

            afficher_reponse_bot_fin(source=source_str, duree_sec=duree_sec)

            if reponse_texte:
                router._ajouter("user", saisie)
                router._ajouter("assistant", reponse_texte)
                router.stats["ollama"] += 1
                cache_llm.set(saisie, reponse_texte, "ollama")
                historique_conv.append({
                    "role": "assistant",
                    "texte": reponse_texte,
                    "sentiment": None,
                    "source": "ollama",
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                })
            else:
                print(f"\n  {C.ROUGE}Erreur Ollama.{C.RESET}")

            if PERF_MONITORING:
                rapport = chrono.rapport()
                moniteur.enregistrer(rapport, source_str)
                moniteur.afficher_rapport(rapport, source=source_str)

        else:
            # Mode standard (Claude ou Ollama sync)
            print(f"  {C.GRIS}Génération en cours…{C.RESET}", end="\r")

            chrono.debut("rag")
            chrono.fin("rag")
            chrono.debut("llm")
            resultat_llm = router.generer(saisie, streaming=False)
            chrono.fin("llm")
            duree_sec = time.time() - temps_debut

            # Effacer le message d'attente
            print(" " * 30, end="\r")

            if resultat_llm["succes"]:
                source = resultat_llm["source"]
                reponse_texte = resultat_llm["texte"]

                if source == "ollama" and resultat_llm.get("erreur"):
                    print(f"  {C.JAUNE}⚠ Claude indisponible, bascule sur Ollama{C.RESET}")

                afficher_reponse_bot(
                    reponse_texte,
                    source=source,
                    duree_sec=duree_sec,
                    cache_hit=resultat_llm.get("cache_hit", False),
                )
                historique_conv.append({
                    "role": "assistant",
                    "texte": reponse_texte,
                    "sentiment": None,
                    "source": source,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                })
            else:
                print(f"  {C.ROUGE}Aucun LLM disponible : {resultat_llm['erreur']}{C.RESET}")
                afficher_reponse_bot(
                    "Désolé, aucun LLM disponible. Vérifiez votre clé ANTHROPIC_API_KEY "
                    "ou lancez `ollama serve`.",
                    source=None,
                    duree_sec=duree_sec,
                )

            if PERF_MONITORING:
                rapport = chrono.rapport()
                moniteur.enregistrer(rapport, resultat_llm.get("source"))
                moniteur.afficher_rapport(rapport, source=resultat_llm.get("source"))

        print(f"\n{C.GRIS}{'·' * 54}{C.RESET}")


# ── Modes spéciaux ────────────────────────────────────────────────────────────

def mode_test():
    from sentiment_fr import analyser_sentiment

    cas_tests = [
        ("Je suis vraiment heureux aujourd'hui !", "POSITIF"),
        ("Ce film est magnifique et incroyable.", "POSITIF"),
        ("Je me sens un peu fatigué et triste.", "NÉGATIF"),
        ("Ce service est absolument horrible et décevant.", "NÉGATIF"),
        ("Je ne suis pas content du tout.", "NÉGATIF"),
        ("La réunion est à 14h demain.", "NEUTRE"),
        ("Il fait beau ce matin.", "NEUTRE"),
        ("Je suis extrêmement satisfait du résultat !", "POSITIF"),
        ("C'est vraiment nul, je suis déçu.", "NÉGATIF"),
        ("Tout va bien, merci.", "POSITIF"),
    ]

    print(f"\n{C.CYAN}{C.BOLD}Tests du moteur de sentiment français{C.RESET}")
    print(f"{C.GRIS}{'═' * 60}{C.RESET}\n")
    reussis = 0
    for texte, attendu in cas_tests:
        res = analyser_sentiment(texte)
        ok = res["label"] == attendu
        if ok:
            reussis += 1
        statut = f"{C.VERT}OK{C.RESET}" if ok else f"{C.ROUGE}ÉCHEC (attendu: {attendu}){C.RESET}"
        couleur = couleur_sentiment(res["label"])
        print(f"  {statut}")
        print(f"  Texte : \"{texte}\"")
        print(f"  {couleur}{res['label']}{C.RESET} (score: {res['score']:+.3f}, conf: {res['confiance']}%)")
        print()

    pct = reussis / len(cas_tests) * 100
    c = C.VERT if pct >= 80 else C.JAUNE if pct >= 60 else C.ROUGE
    print(f"{C.GRIS}{'─' * 60}{C.RESET}")
    print(f"  Résultat : {c}{C.BOLD}{reussis}/{len(cas_tests)} ({pct:.0f}%){C.RESET}\n")


def mode_statut():
    from llm_router import verifier_claude, verifier_ollama
    from config import OLLAMA_MODEL, CLAUDE_MODEL, OLLAMA_URL, OLLAMA_OPTIONS, OLLAMA_KEEP_ALIVE
    from cache import cache_llm

    print(f"\n{C.CYAN}{C.BOLD}Statut des LLMs{C.RESET}\n")
    claude_ok = verifier_claude()
    key_presente = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"  {C.VIOLET}Claude ({CLAUDE_MODEL}){C.RESET}")
    print(f"    Clé API   : {'Présente' if key_presente else f'{C.ROUGE}Manquante{C.RESET}'}")
    print(f"    Statut    : {C.VERT+'Prêt'+C.RESET if claude_ok else C.ROUGE+'Inactif'+C.RESET}")

    ollama_ok = verifier_ollama()
    print(f"\n  {C.CYAN}Ollama ({OLLAMA_MODEL}){C.RESET}")
    print(f"    URL       : {OLLAMA_URL}")
    print(f"    Statut    : {C.VERT+'En ligne'+C.RESET if ollama_ok else C.JAUNE+'Hors ligne'+C.RESET}")
    print(f"    keep_alive: {OLLAMA_KEEP_ALIVE} ({'permanent' if OLLAMA_KEEP_ALIVE == -1 else 'temporaire'})")
    print(f"    Options   : temperature={OLLAMA_OPTIONS.get('temperature')}, "
          f"num_predict={OLLAMA_OPTIONS.get('num_predict')}, "
          f"num_ctx={OLLAMA_OPTIONS.get('num_ctx')}")

    cache_r = cache_llm.rapport()
    print(f"\n  {C.JAUNE}Cache{C.RESET}")
    print(f"    Actif     : {cache_r['actif']}")
    print(f"    Entrées   : {cache_r['entrees']}")
    print()


def mode_bench():
    """Benchmark de vitesse : mesure le temps pour 3 questions type."""
    from llm_router import LLMRouter, precharger_ollama, verifier_ollama
    from monitoring import Chrono

    questions = [
        "Bonjour, comment ça va ?",
        "Qu'est-ce qu'Evoleo ?",
        "Quelles sont les fonctionnalités principales du logiciel ?",
    ]

    print(f"\n{C.CYAN}{C.BOLD}Benchmark de vitesse ChatFR{C.RESET}")
    print(f"{C.GRIS}{'═' * 60}{C.RESET}\n")

    if verifier_ollama():
        print(f"  {C.GRIS}Préchargement Ollama…{C.RESET}")
        precharger_ollama()
        print(f"  {C.VERT}Modèle chargé.{C.RESET}\n")

    router = LLMRouter()
    temps_totaux = []

    for i, question in enumerate(questions, 1):
        chrono = Chrono()
        print(f"  {C.BOLD}Question {i}/{len(questions)}{C.RESET} : {question}")
        chrono.debut("llm")
        resultat = router.generer(question, streaming=False)
        chrono.fin("llm")
        total = chrono.total()
        temps_totaux.append(total)

        if resultat["succes"]:
            couleur_t = C.VERT if total < 3 else C.JAUNE if total < 5 else C.ROUGE
            print(f"  Réponse   : {resultat['texte'][:80]}…")
            print(f"  Source    : {resultat['source']}")
            print(f"  Temps     : {couleur_t}{total:.2f}s{C.RESET}\n")
        else:
            print(f"  {C.ROUGE}Échec : {resultat['erreur']}{C.RESET}\n")

    if temps_totaux:
        moy = sum(temps_totaux) / len(temps_totaux)
        print(f"{C.GRIS}{'─' * 60}{C.RESET}")
        print(f"  Temps moyen : {C.VERT if moy < 5 else C.ROUGE}{moy:.2f}s{C.RESET}")
        print(f"  Objectif    : < 5s {'✓' if moy < 5 else '✗'}\n")


def mode_rag_update():
    try:
        from rag_evoleo import initialiser_rag, SITE_RACINE
    except ImportError:
        print(f"\n{C.ROUGE}Le module rag_evoleo.py est introuvable.{C.RESET}\n")
        return

    forcer = "--force" in sys.argv
    print(f"\n{C.CYAN}{C.BOLD}Mise à jour de l'index RAG{C.RESET}")
    print(f"  Site cible : {SITE_RACINE}")
    print(f"  Mode       : {'Recrawl complet (--force)' if forcer else 'Utilise le cache si présent'}\n")
    index = initialiser_rag(forcer_recrawl=forcer, verbeux=True)
    print(f"\n{C.VERT}Terminé : {index['nb_pages']} pages, {index['nb_chunks']} extraits indexés.{C.RESET}\n")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "--test":
        mode_test()
    elif arg == "--statut":
        mode_statut()
    elif arg == "--bench":
        mode_bench()
    elif arg == "--rag-update":
        mode_rag_update()
    else:
        mode_interactif()
