"""
Moteur d'analyse de sentiments pour le français.
Basé sur un lexique French + règles linguistiques (négation, intensificateurs).
"""

import re

# ── Lexique de sentiments français ────────────────────────────────────────────
POSITIF = {
    # Bonheur / joie
    "heureux": 0.8, "heureuse": 0.8, "joyeux": 0.8, "joyeuse": 0.8,
    "content": 0.7, "contente": 0.7, "ravi": 0.8, "ravie": 0.8,
    "enchanté": 0.8, "enchantée": 0.8, "épanoui": 0.7, "épanouie": 0.7,
    "radieux": 0.8, "radieuse": 0.8, "euphorique": 0.9, "extatique": 0.9,
    # Satisfaction
    "satisfait": 0.7, "satisfaite": 0.7, "bien": 0.5, "super": 0.8,
    "excellent": 0.9, "excellente": 0.9, "parfait": 0.9, "parfaite": 0.9,
    "magnifique": 0.9, "magnifiques": 0.9, "merveilleux": 0.9, "merveilleuse": 0.9,
    "formidable": 0.8, "fantastique": 0.9, "génial": 0.8, "géniale": 0.8,
    "incroyable": 0.8, "extraordinaire": 0.9, "remarquable": 0.8,
    "agréable": 0.6, "plaisant": 0.6, "plaisante": 0.6, "sympa": 0.6,
    "cool": 0.6, "top": 0.7, "nickel": 0.7, "impeccable": 0.7,
    # Amour / affection
    "amour": 0.8, "aimer": 0.7, "adorer": 0.8, "apprécier": 0.6,
    "chéri": 0.7, "chérie": 0.7, "adorable": 0.8, "mignon": 0.7, "mignonne": 0.7,
    # Succès
    "réussi": 0.7, "réussie": 0.7, "succès": 0.7, "victoire": 0.8,
    "bravo": 0.8, "félicitations": 0.9, "chapeau": 0.7,
    # Espoir / optimisme
    "espoir": 0.6, "optimiste": 0.7, "confiant": 0.6, "confiante": 0.6,
    "positif": 0.6, "positive": 0.6,
    # Émerveillement / admiration
    "émerveillé": 0.8, "émerveillée": 0.8, "émerveillement": 0.8,
    "ébloui": 0.8, "éblouie": 0.8, "fasciné": 0.7, "fascinée": 0.7,
    "impressionné": 0.7, "impressionnée": 0.7, "admiratif": 0.7, "admirative": 0.7,
    "stupéfait": 0.6, "stupéfaite": 0.6, "bouche bée": 0.7,
    # Gratitude / reconnaissance
    "reconnaissant": 0.7, "reconnaissante": 0.7, "touché": 0.6, "touchée": 0.6,
    "ému": 0.6, "émue": 0.6, "comblé": 0.8, "comblée": 0.8,
    # Fierté
    "fier": 0.7, "fière": 0.7, "fierté": 0.7, "valorisé": 0.6, "valorisée": 0.6,
    "accompli": 0.6, "accomplie": 0.6,
    # Soulagement / sérénité
    "soulagé": 0.6, "soulagée": 0.6, "soulagement": 0.6,
    "serein": 0.6, "sereine": 0.6, "apaisé": 0.6, "apaisée": 0.6,
    "tranquille": 0.5, "détendu": 0.5, "détendue": 0.5, "rassuré": 0.6, "rassurée": 0.6,
    # Excitation / enthousiasme
    "excité": 0.7, "excitée": 0.7, "impatient": 0.5, "impatiente": 0.5,
    "enthousiaste": 0.8, "motivé": 0.7, "motivée": 0.7, "inspiré": 0.7, "inspirée": 0.7,
    # Amusement
    "amusé": 0.6, "amusée": 0.6, "hilare": 0.7, "ravi de rire": 0.6,
    # Expressions courantes
    "va bien": 0.6, "tout va bien": 0.7, "ça va": 0.4,
}

NEGATIF = {
    # Tristesse
    "triste": -0.7, "tristes": -0.7, "malheureux": -0.8, "malheureuse": -0.8,
    "déprimé": -0.8, "déprimée": -0.8, "abattu": -0.7, "abattue": -0.7,
    "mélancolique": -0.6, "nostalgique": -0.4, "chagrin": -0.7, "désespéré": -0.9,
    # Colère
    "énervé": -0.7, "énervée": -0.7, "furieux": -0.9, "furieuse": -0.9,
    "irrité": -0.6, "irritée": -0.6, "agacé": -0.6, "agacée": -0.6,
    "fâché": -0.7, "fâchée": -0.7, "en colère": -0.8, "haineux": -0.9,
    # Peur / anxiété
    "peur": -0.6, "anxieux": -0.7, "anxieuse": -0.7, "stressé": -0.7,
    "stressée": -0.7, "inquiet": -0.6, "inquiète": -0.6, "effrayé": -0.8,
    "effrayée": -0.8, "angoissé": -0.8, "angoissée": -0.8,
    # Dégoût / rejet
    "nul": -0.8, "nulle": -0.8, "mauvais": -0.7, "mauvaise": -0.7,
    "horrible": -0.9, "affreux": -0.9, "affreuse": -0.9, "désagréable": -0.7,
    "détestable": -0.9, "odieux": -0.8, "odieuse": -0.8, "insupportable": -0.8,
    "catastrophique": -0.9, "terrible": -0.8, "atroce": -0.9, "abominable": -0.9,
    "dégoûtant": -0.8, "dégoûtante": -0.8, "répugnant": -0.8,
    # Déception
    "déçu": -0.7, "déçue": -0.7, "décevant": -0.7, "décevante": -0.7,
    "raté": -0.7, "ratée": -0.7, "échec": -0.7,
    "c' est nul": -0.8, "c'est nul": -0.8,
    # Fatigue
    "fatigué": -0.5, "fatiguée": -0.5, "épuisé": -0.7, "épuisée": -0.7,
    "las": -0.5, "lasse": -0.5,
    # Autres négatifs
    "problème": -0.5, "difficile": -0.4, "difficiles": -0.4,
    "douloureux": -0.7, "douloureuse": -0.7, "souffrance": -0.8,
    "pas bien": -0.6, "négatif": -0.5, "négative": -0.5,
    # Accablement / découragement
    "accablé": -0.8, "accablée": -0.8, "accablement": -0.8,
    "découragé": -0.7, "découragée": -0.7, "submergé": -0.7, "submergée": -0.7,
    "dépassé": -0.6, "dépassée": -0.6, "épuisement": -0.7, "vidé": -0.6, "vidée": -0.6,
    # Perplexité / confusion
    "perplexe": -0.4, "déconcerté": -0.5, "déconcertée": -0.5,
    "désorienté": -0.5, "désorientée": -0.5, "confus": -0.4, "confuse": -0.4,
    "déstabilisé": -0.5, "déstabilisée": -0.5,
    # Ennui
    "ennuyé": -0.5, "ennuyée": -0.5, "ennui": -0.5, "ennuyeux": -0.5, "ennuyeuse": -0.5,
    "ennuie": -0.5, "ennuies": -0.5, "ennuient": -0.5,
    "blasé": -0.4, "blasée": -0.4, "lassé": -0.5, "lassée": -0.5,
    # Jalousie / envie
    "jaloux": -0.6, "jalouse": -0.6, "jalousie": -0.6, "envieux": -0.5, "envieuse": -0.5,
    # Honte / culpabilité
    "honte": -0.7, "honteux": -0.7, "honteuse": -0.7, "gêné": -0.5, "gênée": -0.5,
    "coupable": -0.6, "culpabilité": -0.6, "humilié": -0.8, "humiliée": -0.8,
    "embarrassé": -0.5, "embarrassée": -0.5,
    # Frustration
    "frustré": -0.6, "frustrée": -0.6, "frustration": -0.6,
    "exaspéré": -0.7, "exaspérée": -0.7, "contrarié": -0.5, "contrariée": -0.5,
    # Solitude / abandon
    "seul": -0.5, "seule": -0.5, "solitude": -0.6, "abandonné": -0.7, "abandonnée": -0.7,
    "délaissé": -0.6, "délaissée": -0.6, "rejeté": -0.7, "rejetée": -0.7,
    # Méfiance / amertume
    "méfiant": -0.4, "méfiante": -0.4, "amer": -0.6, "amère": -0.6, "amertume": -0.6,
    "rancunier": -0.5, "rancunière": -0.5,
}

# Intensificateurs (multiplient le score)
INTENSIFICATEURS = {
    "très": 1.5, "vraiment": 1.4, "tellement": 1.5, "extrêmement": 1.8,
    "absolument": 1.6, "totalement": 1.5, "complètement": 1.5, "trop": 1.4,
    "fort": 1.3, "bien": 1.2, "si": 1.3, "tout": 1.2, "particulièrement": 1.4,
    "terriblement": 1.5, "incroyablement": 1.6, "super": 1.4, "hyper": 1.5,
    "ultra": 1.5, "vraiment": 1.4, "franchement": 1.3, "carrément": 1.4,
}

# Atténuateurs (réduisent le score)
ATTENUATEURS = {
    "un peu": 0.5, "assez": 0.7, "plutôt": 0.7, "légèrement": 0.4,
    "relativement": 0.6, "parfois": 0.5, "presque": 0.7, "à peine": 0.3,
}

# Mots de négation (inversent le score)
NEGATIONS = {
    "ne", "pas", "n'", "jamais", "aucun", "aucune", "ni", "non",
    "plus", "guère", "nullement", "rien",
}


def normaliser(texte: str) -> str:
    """Minuscule + suppression ponctuation + gestion apostrophes françaises."""
    texte = texte.lower().strip()
    # Séparer les apostrophes (c'est c' est, j'aime j' aime)
    texte = re.sub(r"([a-zàéèêëîïôùûüç])[''']([a-zàéèêëîïôùûüç])", r"\1' \2", texte)
    texte = re.sub(r"[!?.,;:]{2,}", " ", texte)
    texte = re.sub(r"[!?.,;:]", " ", texte)
    texte = re.sub(r"\s+", " ", texte)
    return texte


def analyser_sentiment(texte: str) -> dict:
    """
    Analyse le sentiment d'un texte français.
    Retourne: {score, label, confiance, mots_clés}
    """
    texte_norm = normaliser(texte)
    tokens = texte_norm.split()
    
    scores = []
    mots_cles = []
    
    i = 0
    while i < len(tokens):
        token = tokens[i]
        
        # Vérifier bigrammes (ex: "pas bien", "en colère")
        bigramme = f"{tokens[i]} {tokens[i+1]}" if i + 1 < len(tokens) else ""
        
        # Score de base du mot
        score_mot = None
        mot_trouve = None
        
        if bigramme in POSITIF:
            score_mot = POSITIF[bigramme]
            mot_trouve = bigramme
            i += 2
        elif bigramme in NEGATIF:
            score_mot = NEGATIF[bigramme]
            mot_trouve = bigramme
            i += 2
        elif token in POSITIF:
            score_mot = POSITIF[token]
            mot_trouve = token
            i += 1
        elif token in NEGATIF:
            score_mot = NEGATIF[token]
            mot_trouve = token
            i += 1
        else:
            i += 1
            continue
        
        # Appliquer intensificateur (mot précédent)
        intensif = 1.0
        if i - 2 >= 0:
            prev = tokens[i - 2]
            bigramme_prev = f"{tokens[i-3]} {tokens[i-2]}" if i - 3 >= 0 else ""
            if prev in INTENSIFICATEURS:
                intensif = INTENSIFICATEURS[prev]
            elif bigramme_prev in ATTENUATEURS:
                intensif = ATTENUATEURS[bigramme_prev]
            elif prev in ATTENUATEURS:
                intensif = ATTENUATEURS[prev]
        
        score_mot *= intensif
        
        # Vérifier négation (fenêtre de 3 mots avant)
        fenetre = tokens[max(0, i - len(mot_trouve.split()) - 3): i - len(mot_trouve.split())]
        if any(neg in fenetre for neg in NEGATIONS):
            score_mot = -score_mot * 0.8  # Inverser avec légère atténuation
            mots_cles.append(f"(neg) {mot_trouve}")
        else:
            mots_cles.append(mot_trouve)
        
        scores.append(score_mot)
    
    # Score final
    if not scores:
        score_final = 0.0
    else:
        score_final = sum(scores) / (len(scores) ** 0.5)  # Normalisation douce
        score_final = max(-1.0, min(1.0, score_final))
    
    # Label et confiance
    if score_final >= 0.15:
        label = "POSITIF"
        emoji = ""
        confiance = min(score_final + 0.3, 1.0)
    elif score_final <= -0.15:
        label = "NÉGATIF"
        emoji = ""
        confiance = min(abs(score_final) + 0.3, 1.0)
    else:
        label = "NEUTRE"
        emoji = ""
        confiance = 0.5 + abs(score_final)
    
    return {
        "score": round(score_final, 3),
        "label": label,
        "emoji": emoji,
        "confiance": round(confiance * 100),
        "mots_cles": mots_cles,
        "texte_analyse": texte,
    }


def rapport_sentiment(resultat: dict) -> str:
    """Génère un rapport lisible du sentiment."""
    lignes = [
        f"  Sentiment : {resultat['label']}",
        f"  Score     : {resultat['score']:+.3f}  (de -1.0 à +1.0)",
        f"  Confiance : {resultat['confiance']}%",
    ]
    if resultat["mots_cles"]:
        lignes.append(f"  Mots-clés : {', '.join(resultat['mots_cles'])}")
    return "\n".join(lignes)
