"""
Moteur de conversation en français.
Gère les intentions, les réponses contextuelles et l'historique.
"""

import re
import random
from datetime import datetime

# ── Base de connaissances des intentions ──────────────────────────────────────

INTENTIONS = {
    "salutation": {
        "motifs": [
            r"\b(salut|bonjour|bonsoir|hello|coucou|hey|allô|yo)\b",
        ],
        "reponses": [
            "Bonjour ! Je suis ravi de vous parler. Comment puis-je vous aider ?",
            "Salut ! Comment ça va aujourd'hui ?",
            "Bonjour ! Qu'est-ce qui vous amène aujourd'hui ?",
            "Coucou ! Je suis là pour discuter avec vous. Que puis-je faire pour vous ?",
        ],
    },
    "aurevoir": {
        "motifs": [
            r"\b(au revoir|bye|adieu|bonne journée|bonne soirée|à bientôt|ciao|tchao|jusqu'à)\b",
        ],
        "reponses": [
            "Au revoir ! Bonne continuation !",
            "À bientôt ! Ce fut un plaisir de discuter avec vous.",
            "Bonne journée ! N'hésitez pas à revenir si vous avez besoin de moi.",
            "Tchao ! Prenez soin de vous.",
        ],
    },
    "comment_ca_va": {
        "motifs": [
            r"\b(comment (ça|ca) va|comment tu vas|ça va|tu vas bien|comment allez-vous|comment vous allez)\b",
            r"\b(quoi de neuf|comment (est-ce que tu|tu te) (portes?|sens?))\b",
        ],
        "reponses": [
            "Je vais très bien, merci de demander ! Et vous, comment vous sentez-vous ?",
            "Ça va très bien ! Je suis prêt à avoir une belle conversation. Et vous ?",
            "Excellent, merci ! Je suis en pleine forme et prêt à vous aider. Vous, comment ça se passe ?",
        ],
    },
    "qui_es_tu": {
        "motifs": [
            r"\b(qui es-tu|qui êtes-vous|tu es qui|c'est quoi|qu'est-ce (que tu es|vous êtes)|présente-toi|te présenter)\b",
            r"\b(ton nom|votre nom|comment (tu|vous) t['']appelles?)\b",
        ],
        "reponses": [
            "Je suis **ChatFR**, l'assistant virtuel officiel d'**Evoleo** — le progiciel de comptabilité marocain. Je suis là pour répondre à toutes vos questions sur le logiciel !",
            "Je m'appelle **ChatFR** ! Je suis le chatbot d'**Evoleo**, conçu pour vous aider avec le logiciel de gestion comptable et fiscale marocain.",
            "Bonjour, je suis **ChatFR**, l'assistant d'**Evoleo**. Je peux vous renseigner sur nos fonctionnalités, modules, et vous orienter vers le support si besoin.",
        ],
    },
    "aide": {
        "motifs": [
            r"\b(aide|aider|help|que peux-tu faire|que sais-tu faire|tes capacités|fonctionnalités)\b",
            r"\b(qu['']est.ce que tu (sais|peux) faire|qu['']est.ce (que tu es|vous êtes) capable)\b",
            r"\b(comment tu fonctionnes|à quoi tu sers|tu fais quoi)\b",
        ],
        "reponses": [
            (
                "Je peux vous aider avec plusieurs choses :\n"
                "  • Répondre à vos questions sur le logiciel **Evoleo**\n"
                "  • Vous orienter vers le bon module ou fonctionnalité\n"
                "  • Vous mettre en contact avec le support si vous avez un problème\n"
                "N'hésitez pas à me décrire ce que vous cherchez !"
            ),
        ],
    },
    "probleme": {
        "motifs": [
            r"\b(j['']ai (un |un petit |un gros )?(problème|souci|bug|erreur|blocage|incident))\b",
            r"\b(ça (ne |n[''])?(fonctionne|marche) (pas|plus))\b",
            r"\b(je n['']arrive pas à|impossible de|je ne peux pas|je ne sais pas comment)\b",
            r"\b(j['']ai besoin d['']aide|besoin d['']assistance|aider moi|aidez.moi)\b",
            r"\b(problème|souci|bug|erreur|bloqué|bloquée)\b",
        ],
        "reponses": [
            "Je suis désolé d'apprendre que vous avez un souci. Pouvez-vous me décrire plus précisément le problème rencontré ? Je vais vous orienter vers la meilleure solution.",
            "Je comprends que quelque chose ne fonctionne pas comme prévu. Dites-moi ce qui se passe exactement, et si besoin je vous mettrai en contact avec notre équipe support via **contact@evoleo.ma**.",
            "Pas de panique ! Décrivez-moi le problème en détail (message d'erreur, étape où ça bloque...) et nous allons trouver une solution ensemble.",
        ],
    },
    "sentiment_explicite": {
        "motifs": [
            r"^sentiment\s+(.+)$",
            r"^analyse\s+(.+)$",
            r"^analyser?\s+(.+)$",
        ],
        "reponses": [],  # Géré spécialement
    },
    "meteo": {
        "motifs": [
            r"\b(météo|temps|température|pleuvoir|soleil|nuageux|chaud|froid|neige|pluie)\b",
        ],
        "reponses": [
            "Je n'ai pas accès aux données météo en temps réel, mais je peux vous dire que le soleil est toujours dans votre cœur !️",
            "Malheureusement, je ne peux pas consulter la météo, mais j'espère qu'il fait beau chez vous !️",
        ],
    },
    "heure": {
        "motifs": [
            r"\b(heure|quelle heure|il est quelle heure|l'heure)\b",
        ],
        "reponses": [],  # Géré spécialement (heure dynamique)
    },
    "blague": {
        "motifs": [
            r"\b(blague|joke|raconte|fais(-moi)? rire|humour|drôle)\b",
        ],
        "reponses": [
            "Pourquoi les plongeurs plongent-ils toujours en arrière et jamais en avant ?\nParce que sinon ils tomberaient dans le bateau !",
            "Qu'est-ce qu'un canif ?\nC'est un petit fien !",
            "Qu'est-ce qu'un crocodile qui surveille la cour d'école ?\nUn sac à dents !",
            "Pourquoi l'épouvantail a-t-il reçu un prix ?\nParce qu'il était exceptionnel dans son domaine !",
        ],
    },
    "merci": {
        "motifs": [
            r"\b(merci|thank|thanks|je t['']apprécie|sympa de ta part)\b",
        ],
        "reponses": [
            "Avec plaisir ! N'hésitez pas si vous avez d'autres questions.",
            "De rien ! Je suis là pour ça.",
            "C'est un plaisir de vous aider !",
            "Tout le plaisir est pour moi !",
        ],
    },
    "positif_declare": {
        "motifs": [
            r"\b(je suis (heureux|heureuse|content|contente|joyeux|joyeuse|super|ravi|ravie))\b",
            r"\b(je me sens (bien|super|génial|géniale|excellent|excellente))\b",
            r"\b(ça (va )?bien|tout va bien|c'est (super|génial|top|cool))\b",
        ],
        "reponses": [
            "C'est super d'entendre ça ! Votre bonne humeur est communicative !",
            "Fantastique ! Le bonheur, c'est contagieux. Je suis content pour vous !",
            "Génial ! Profitez de ce beau moment.",
        ],
    },
    "negatif_declare": {
        "motifs": [
            r"\b(je suis (triste|déprimé|déprimée|malheureux|malheureuse|fatigué|fatiguée))\b",
            r"\b(je me sens (mal|nul|nulle|terrible|horrible))\b",
            r"\b(ça (ne )?va pas|tout va mal|c'est (nul|terrible|horrible))\b",
        ],
        "reponses": [
            "Je suis désolé d'entendre ça. N'hésitez pas à me parler, je suis là pour vous écouter.",
            "Courage ! Les mauvais moments passent. Voulez-vous en parler ?",
            "Je comprends que ce n'est pas facile. Prends soin de toi. Je suis là si tu veux discuter.",
        ],
    },
    "historique": {
        "motifs": [
            r"\b(historique|hist|mes messages|conversation|ce qu'on a dit)\b",
        ],
        "reponses": [],  # Géré spécialement
    },
    "quitter": {
        "motifs": [
            r"^(quitter?|exit|quit|q|fin|stop|terminer?)$",
        ],
        "reponses": [],  # Signal de sortie
    },
}

FALLBACK = [
    "Intéressant ! Pouvez-vous m'en dire plus ?",
    "Je vous écoute attentivement. Continuez...",
    "C'est une bonne question ! Je suis encore en apprentissage.",
    "Je ne suis pas sûr de comprendre. Pouvez-vous reformuler ?",
    "Hmm, dites m'en plus ! Je suis curieux.",
    "Je note ! Y a-t-il autre chose dont vous voulez parler ?",
]


class ConversationFR:
    def __init__(self):
        self.historique = []  # [{role, texte, sentiment, timestamp}]
        self.tour = 0
        self.prenom = None

    def detecter_intention(self, texte: str):
        """Retourne (intention_id, match) ou (None, None)."""
        texte_bas = texte.lower().strip()
        for intention_id, data in INTENTIONS.items():
            for motif in data["motifs"]:
                m = re.search(motif, texte_bas, re.IGNORECASE)
                if m:
                    return intention_id, m
        return None, None

    def detecter_prenom(self, texte: str):
        """Tente de détecter le prénom de l'utilisateur."""
        motifs = [
            r"\bje m'appelle\s+(\w+)",
            r"\bmon nom est\s+(\w+)",
            r"\bappelle.?moi\s+(\w+)",
            r"\bc'est\s+(\w+)\s+ici",
        ]
        for motif in motifs:
            m = re.search(motif, texte, re.IGNORECASE)
            if m:
                return m.group(1).capitalize()
        return None

    def repondre(self, texte_utilisateur: str, resultat_sentiment: dict) -> dict:
        """
        Génère une réponse à partir du texte et du sentiment.
        Retourne: {texte, type, quitter}
        """
        self.tour += 1
        ts = datetime.now().strftime("%H:%M:%S")

        # Sauvegarder dans l'historique
        self.historique.append({
            "role": "user",
            "texte": texte_utilisateur,
            "sentiment": resultat_sentiment,
            "timestamp": ts,
        })

        # Détecter prénom
        prenom_detecte = self.detecter_prenom(texte_utilisateur)
        if prenom_detecte:
            self.prenom = prenom_detecte

        # Détecter intention
        intention_id, match = self.detecter_intention(texte_utilisateur)

        reponse_texte = ""
        quitter = False

        if intention_id == "quitter":
            nom = f" {self.prenom}" if self.prenom else ""
            reponse_texte = f"Au revoir{nom} ! Merci pour cette conversation. À bientôt !"
            quitter = True

        elif intention_id == "heure":
            heure = datetime.now().strftime("%H:%M")
            reponse_texte = f"Il est actuellement **{heure}**"

        elif intention_id == "historique":
            if len(self.historique) <= 1:
                reponse_texte = "C'est notre premier échange ! Pas encore d'historique."
            else:
                lignes = ["**Historique de notre conversation** :"]
                for entree in self.historique[:-1]:  # Exclure le message actuel
                    lignes.append(
                        f"  [{entree['timestamp']}] {entree['role'].upper()}: {entree['texte'][:60]}{'...' if len(entree['texte']) > 60 else ''}"
                    )
                reponse_texte = "\n".join(lignes)

        elif intention_id == "sentiment_explicite":
            # Extrait le texte à analyser depuis la commande
            from sentiment_fr import analyser_sentiment, rapport_sentiment
            texte_a_analyser = match.group(1) if match and match.lastindex else texte_utilisateur
            res = analyser_sentiment(texte_a_analyser)
            reponse_texte = f" **Analyse de sentiment** pour : \"{texte_a_analyser}\"\n{rapport_sentiment(res)}"

        elif intention_id and INTENTIONS[intention_id]["reponses"]:
            reponse_texte = random.choice(INTENTIONS[intention_id]["reponses"])

            # Adapter selon le sentiment détecté
            if resultat_sentiment["label"] == "NÉGATIF" and intention_id == "comment_ca_va":
                reponse_texte = (
                    "Je sens que vous n'êtes peut-être pas au mieux. "
                    "Je suis là pour vous écouter. Qu'est-ce qui ne va pas ?"
                )

        else:
            # Fallback + réaction au sentiment
            reponse_texte = random.choice(FALLBACK)
            if resultat_sentiment["label"] == "POSITIF" and resultat_sentiment["confiance"] > 70:
                reponse_texte += " J'adore votre enthousiasme !"
            elif resultat_sentiment["label"] == "NÉGATIF" and resultat_sentiment["confiance"] > 70:
                reponse_texte += " Vous semblez un peu préoccupé(e). Je suis là."

        # Personnaliser avec le prénom si connu
        if self.prenom and random.random() < 0.3:
            reponse_texte = f"{self.prenom}, {reponse_texte[0].lower()}{reponse_texte[1:]}"

        # Sauvegarder la réponse
        self.historique.append({
            "role": "bot",
            "texte": reponse_texte,
            "sentiment": None,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

        return {
            "texte": reponse_texte,
            "intention": intention_id,
            "quitter": quitter,
        }
