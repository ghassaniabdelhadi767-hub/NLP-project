"""
RAG Evoleo — Extraction automatique du contenu du site evoleo.ma
=================================================================

Ce module permet au chatbot de répondre avec des informations à jour et
spécifiques à Evoleo (progiciel de comptabilité marocain), sans avoir à
copier/coller manuellement le contenu du site dans le code.

Fonctionnement en deux temps :

1. CRAWL (une fois, ou périodiquement) : `initialiser_rag()` parcourt
   automatiquement le site evoleo.ma en suivant les liens internes,
   extrait le texte propre de chaque page, et sauvegarde tout dans un
   index JSON sur disque (rag_index_evoleo.json).

2. RECHERCHE (à chaque question) : `construire_system_prompt_rag(question)`
   cherche dans l'index les passages les plus pertinents par rapport à la
   question de l'utilisateur (recherche par mots-clés, sans dépendance
   lourde type embeddings/ML), et les injecte dans le system prompt
   envoyé à Claude/Ollama pour que la réponse s'appuie sur le contenu réel
   du site plutôt que sur les connaissances générales du modèle.

Usage typique (déjà câblé dans llm_router.py) :

    from rag_evoleo import initialiser_rag, construire_system_prompt_rag

    initialiser_rag()  # à lancer une fois (ou via main.py --rag-update)
    prompt = construire_system_prompt_rag("Quel est le prix du logiciel ?")
"""

import os
import re
import json
import time
from collections import Counter
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

try:
    from config import RAG_KNOWLEDGE_BOOST
except ImportError:
    RAG_KNOWLEDGE_BOOST = 2.5  # Priorité du contenu knowledge/ par rapport au contenu crawlé

# ── Configuration ─────────────────────────────────────────────────────────────

SITE_RACINE = os.environ.get("RAG_SITE_URL", "https://www.evoleo.ma/")
DOMAINE_AUTORISE = urlparse(SITE_RACINE).netloc  # ex: "www.evoleo.ma"

# Fichier d'index sur disque (à côté de ce module)
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_index_evoleo.json")

# Dossier de connaissances internes curées à la main (.md), prioritaire sur le
# contenu crawlé automatiquement sur le site. Toujours relu depuis le disque
# (fichiers petits, pas besoin de cache) : les modifications de knowledge/
# sont prises en compte au prochain démarrage du chatbot, sans recrawl.
KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")

# Limites du crawl pour rester raisonnable (site vitrine, pas besoin de tout)
MAX_PAGES = int(os.environ.get("RAG_MAX_PAGES", "60"))
TIMEOUT_SEC = 10
DELAI_ENTRE_REQUETES_SEC = 0.5  # politesse envers le serveur du site

# Extensions de fichiers à ignorer pendant le crawl (pas du contenu HTML)
EXTENSIONS_IGNOREES = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".css", ".js", ".zip", ".rar", ".mp4", ".mp3", ".woff", ".woff2",
    ".ttf", ".eot", ".xml", ".doc", ".docx", ".xls", ".xlsx",
)

# Mots vides français à exclure de la recherche par mots-clés (peu informatifs)
MOTS_VIDES = {
    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "où",
    "est", "sont", "à", "au", "aux", "ce", "ces", "cette", "cet", "dans",
    "pour", "par", "sur", "avec", "sans", "qui", "que", "quoi", "quel",
    "quelle", "quels", "quelles", "comment", "pourquoi", "quand", "se",
    "sa", "son", "ses", "leur", "leurs", "nous", "vous", "ils", "elles",
    "il", "elle", "je", "tu", "on", "ne", "pas", "plus", "très", "en",
    "d", "l", "j", "n", "s", "c", "qu", "vos", "votre", "notre", "nos",
} | {
    # Mots vides anglais : le dossier knowledge/ est rédigé en anglais, ces
    # mots seraient sinon comptés comme mots-clés (bruit, faux positifs).
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "to",
    "and", "or", "in", "on", "at", "as", "for", "with", "by", "from", "that",
    "this", "these", "those", "it", "its", "can", "not", "no", "but", "if",
    "when", "what", "which", "who", "do", "does", "did", "we", "you", "i",
}

HEADERS_REQUETE = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; ChatFR-RAG-Bot/1.0; "
        "+usage interne pour assistant conversationnel)"
    )
}


# ── Étape 1 : Crawl du site ────────────────────────────────────────────────────

def _est_url_valide(url: str) -> bool:
    """Vérifie qu'une URL appartient au même domaine et n'est pas un fichier binaire."""
    parsed = urlparse(url)
    if parsed.netloc and parsed.netloc != DOMAINE_AUTORISE:
        return False
    if parsed.scheme not in ("http", "https", ""):
        return False
    chemin_bas = parsed.path.lower()
    if any(chemin_bas.endswith(ext) for ext in EXTENSIONS_IGNOREES):
        return False
    return True


def _nettoyer_url(url: str) -> str:
    """Retire les ancres (#section) et paramètres de tracking pour éviter les doublons."""
    parsed = urlparse(url)
    url_propre = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return url_propre.rstrip("/")


def _extraire_texte_page(html: str) -> dict:
    """
    Extrait le titre et le texte principal d'une page HTML, en ignorant
    les menus de navigation, footers, scripts et styles (bruit non
    informatif pour le RAG).
    """
    soup = BeautifulSoup(html, "html.parser")

    # Titre de la page
    titre = ""
    if soup.title and soup.title.string:
        titre = soup.title.string.strip()
    elif soup.find("h1"):
        titre = soup.find("h1").get_text(strip=True)

    # Retirer les éléments qui ne sont jamais du contenu utile
    for balise in soup(["script", "style", "noscript", "svg", "iframe"]):
        balise.decompose()
    for balise in soup.select("nav, header, footer, .menu, .navbar, .widget-area"):
        balise.decompose()

    # Préférer le contenu principal s'il est identifiable (structure WordPress
    # classique), sinon retomber sur tout le <body>.
    conteneur = (
        soup.find("main")
        or soup.find("article")
        or soup.select_one("#content, .entry-content, .site-content")
        or soup.body
        or soup
    )

    texte = conteneur.get_text(separator=" ", strip=True) if conteneur else ""
    texte = re.sub(r"\s+", " ", texte).strip()

    return {"titre": titre, "texte": texte}


def _extraire_liens(html: str, url_courante: str) -> set:
    """Extrait tous les liens internes valides d'une page."""
    soup = BeautifulSoup(html, "html.parser")
    liens = set()
    for balise_a in soup.find_all("a", href=True):
        url_absolue = urljoin(url_courante, balise_a["href"])
        if _est_url_valide(url_absolue):
            liens.add(_nettoyer_url(url_absolue))
    return liens


def crawler_site(url_depart: str = SITE_RACINE, max_pages: int = MAX_PAGES, verbeux: bool = True) -> list:
    """
    Parcourt le site en largeur (BFS) en suivant les liens internes,
    jusqu'à max_pages pages ou épuisement des liens trouvés.

    Retourne une liste de dicts : [{url, titre, texte}, ...]
    """
    url_depart = _nettoyer_url(url_depart)
    a_visiter = [url_depart]
    visitees = set()
    pages = []

    while a_visiter and len(visitees) < max_pages:
        url = a_visiter.pop(0)
        if url in visitees:
            continue
        visitees.add(url)

        try:
            reponse = requests.get(url, headers=HEADERS_REQUETE, timeout=TIMEOUT_SEC)
            if not reponse.ok or "text/html" not in reponse.headers.get("Content-Type", ""):
                continue
        except requests.exceptions.RequestException as e:
            if verbeux:
                print(f"  [RAG] Erreur sur {url} : {e}")
            continue

        contenu = _extraire_texte_page(reponse.text)
        if contenu["texte"]:
            pages.append({"url": url, "titre": contenu["titre"], "texte": contenu["texte"]})
            if verbeux:
                print(f"  [RAG] Page indexée ({len(pages)}/{max_pages}) : {url}")

        # Découvrir de nouveaux liens à visiter
        nouveaux_liens = _extraire_liens(reponse.text, url)
        for lien in nouveaux_liens:
            if lien not in visitees and lien not in a_visiter:
                a_visiter.append(lien)

        time.sleep(DELAI_ENTRE_REQUETES_SEC)

    return pages


# ── Étape 2 : Construction de l'index ──────────────────────────────────────────

def _decouper_en_paragraphes(texte: str, taille_max_mots: int = 120) -> list:
    """
    Découpe un long texte de page en paragraphes/chunks plus courts, pour que
    la recherche renvoie des passages ciblés plutôt que des pages entières.
    """
    mots = texte.split()
    chunks = []
    for i in range(0, len(mots), taille_max_mots):
        chunk = " ".join(mots[i : i + taille_max_mots])
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks or [texte]


def _normaliser_mot(mot: str) -> str:
    """
    Réduit un mot à une racine approximative pour que le pluriel matche le
    singulier (ex: "contacts" -> "contact"). Sans cette étape, la recherche
    par mots-clés est une correspondance EXACTE : "contacts" dans la question
    de l'utilisateur ne matchera jamais "contact" dans l'index, même si c'est
    visiblement le même mot — ce qui faisait manquer des chunks pertinents
    (ex: la page Contact du site n'était jamais retrouvée).

    Reste volontairement simple (pas un vrai stemmer linguistique) : on ne
    retire qu'un "s" ou "x" final si le mot est assez long pour que ce ne
    soit pas un mot court à 1 lettre qui finit par s/x.
    """
    if len(mot) > 3 and mot[-1] in ("s", "x") and not mot[-2:].isdigit():
        return mot[:-1]
    return mot


def _tokeniser(texte: str) -> list:
    """Découpe un texte en mots-clés normalisés (minuscules, sans ponctuation, sans mots vides, sans pluriel)."""
    texte = texte.lower()
    mots = re.findall(r"[a-zàâäéèêëïîôöùûüç0-9]+", texte)
    return [_normaliser_mot(m) for m in mots if m not in MOTS_VIDES and len(m) > 1]


def construire_index(pages: list) -> dict:
    """
    Construit l'index de recherche à partir des pages crawlées : découpe
    chaque page en chunks, et précalcule les mots-clés de chaque chunk
    pour une recherche rapide ensuite.
    """
    chunks_index = []
    for page in pages:
        for chunk in _decouper_en_paragraphes(page["texte"]):
            chunks_index.append({
                "url": page["url"],
                "titre": page["titre"],
                "texte": chunk,
                "mots_cles": _tokeniser(chunk + " " + page["titre"]),
                "source": "web",
            })

    return {
        "site": SITE_RACINE,
        "genere_le": time.strftime("%Y-%m-%d %H:%M:%S"),
        "nb_pages": len(pages),
        "nb_chunks": len(chunks_index),
        "chunks": chunks_index,
    }


# ── Étape 1bis : Connaissances internes (dossier knowledge/) ──────────────────
#
# Contenu curé à la main (.md), prioritaire sur le contenu crawlé : c'est la
# source la plus fiable, donc on lui donne un score boosté dans rechercher()
# (voir RAG_KNOWLEDGE_BOOST). Chaque fichier .md est découpé en sections par
# titre "## " — c'est la granularité naturelle de ces fichiers (un fait/une
# réponse par section), bien plus précise qu'un découpage par nombre de mots.

def _decouper_markdown_en_sections(contenu: str, chemin_relatif: str) -> list:
    """
    Découpe un fichier markdown en sections d'après ses titres "## ".
    Le titre "# " (s'il existe) sert de préfixe de contexte à chaque section.
    Retourne une liste de dicts {url, titre, texte}.
    """
    titre_h1 = ""
    sections = []  # [(titre_section, [lignes_corps]), ...]
    titre_section = None
    corps: list = []

    for ligne in contenu.split("\n"):
        if ligne.startswith("# ") and not titre_h1:
            titre_h1 = ligne[2:].strip()
            continue
        if ligne.startswith("## "):
            if titre_section is not None:
                sections.append((titre_section, corps))
            titre_section = ligne[3:].strip()
            corps = []
            continue
        if titre_section is not None:
            corps.append(ligne)
    if titre_section is not None:
        sections.append((titre_section, corps))

    chunks = []
    for sous_titre, lignes_corps in sections:
        texte = "\n".join(lignes_corps).strip()
        texte = re.sub(r"\n{3,}", "\n\n", texte)
        if not texte:
            continue
        titre_complet = f"{titre_h1} — {sous_titre}" if titre_h1 else sous_titre
        chunks.append({
            "url": f"knowledge/{chemin_relatif}#{sous_titre}",
            "titre": titre_complet,
            "texte": texte,
        })
    return chunks


def _charger_chunks_knowledge(repertoire: str = KNOWLEDGE_DIR) -> list:
    """
    Parcourt récursivement le dossier knowledge/, découpe chaque fichier .md
    en sections, et retourne une liste de chunks prêts à être fusionnés dans
    l'index (avec mots_cles précalculés et source="knowledge").
    Retourne [] si le dossier n'existe pas — le RAG continue de fonctionner
    avec le contenu web crawlé uniquement (knowledge/ est un bonus, pas une
    dépendance obligatoire).
    """
    if not os.path.isdir(repertoire):
        return []

    chunks = []
    for racine, _dirs, fichiers in sorted(os.walk(repertoire)):
        for nom in sorted(fichiers):
            if not nom.lower().endswith(".md"):
                continue
            chemin_complet = os.path.join(racine, nom)
            chemin_relatif = os.path.relpath(chemin_complet, repertoire).replace(os.sep, "/")
            try:
                with open(chemin_complet, "r", encoding="utf-8") as f:
                    contenu = f.read()
            except OSError:
                continue

            for chunk in _decouper_markdown_en_sections(contenu, chemin_relatif):
                chunk["mots_cles"] = _tokeniser(chunk["texte"] + " " + chunk["titre"])
                chunk["source"] = "knowledge"
                chunks.append(chunk)

    return chunks


def _fusionner_knowledge(index: dict) -> dict:
    """
    Recharge les chunks de knowledge/ depuis le disque et les fusionne dans
    l'index, en remplaçant tout chunk "knowledge" déjà présent (idempotent :
    on peut appeler cette fonction plusieurs fois sans dupliquer).
    Les chunks knowledge/ sont placés en tête de liste et reçoivent un score
    boosté dans rechercher() — c'est la source prioritaire demandée.
    """
    chunks_knowledge = _charger_chunks_knowledge()
    chunks_autres = [c for c in index.get("chunks", []) if c.get("source") != "knowledge"]

    index["chunks"] = chunks_knowledge + chunks_autres
    index["nb_chunks_knowledge"] = len(chunks_knowledge)
    index["nb_chunks_web"] = len(chunks_autres)
    index["nb_chunks"] = len(index["chunks"])
    index.pop("_occurrences_cache", None)  # invalidé : les fréquences IDF changent après fusion
    return index


def sauvegarder_index(index: dict, chemin: str = INDEX_PATH):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def charger_index(chemin: str = INDEX_PATH) -> Optional[dict]:
    if not os.path.exists(chemin):
        return None
    try:
        with open(chemin, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ── Étape 3 : Recherche dans l'index ───────────────────────────────────────────

def _occurrences_globales(index: dict) -> Counter:
    """
    Calcule (et met en cache sur l'objet index lui-même) la fréquence de
    chaque mot-clé dans tout l'index. Avant, ce calcul tournait en entier
    à CHAQUE question alors qu'il ne dépend que de l'index, pas de la
    question — gaspillage de temps qui grandit avec la taille de l'index.
    """
    cache = index.get("_occurrences_cache")
    if cache is not None:
        return cache
    occurrences = Counter()
    for chunk in index["chunks"]:
        occurrences.update(set(chunk["mots_cles"]))
    index["_occurrences_cache"] = occurrences
    return occurrences


def rechercher(question: str, index: dict, top_k: int = 3) -> list:
    """
    Recherche les chunks les plus pertinents pour une question, par
    correspondance de mots-clés (score = nombre de mots-clés communs,
    pondéré par leur rareté pour favoriser les termes spécifiques).
    """
    if not index or not index.get("chunks"):
        return []

    mots_question = set(_tokeniser(question))
    if not mots_question:
        return []

    # Fréquence de chaque mot-clé dans l'ensemble de l'index (pour calculer
    # une pondération simple type IDF : un mot rare est plus discriminant).
    # Mis en cache via _occurrences_globales() : ne se recalcule qu'une fois
    # par index chargé, pas à chaque question.
    toutes_occurrences = _occurrences_globales(index)
    nb_chunks_total = max(len(index["chunks"]), 1)

    resultats = []
    for chunk in index["chunks"]:
        mots_chunk = set(chunk["mots_cles"])
        communs = mots_question & mots_chunk
        if not communs:
            continue
        score = sum(
            1.0 / (1 + toutes_occurrences.get(mot, 1)) * nb_chunks_total
            for mot in communs
        )
        # Priorité au contenu knowledge/ (curé à la main) sur le contenu web crawlé
        if chunk.get("source") == "knowledge":
            score *= RAG_KNOWLEDGE_BOOST
        # Léger bonus si le titre de la page contient aussi un mot recherché
        if mots_question & set(_tokeniser(chunk["titre"])):
            score *= 1.3
        resultats.append((score, chunk))

    resultats.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in resultats[:top_k]]


# ── API publique utilisée par llm_router.py ────────────────────────────────────

_INDEX_CACHE = None  # Évite de relire le fichier JSON à chaque question


def initialiser_rag(
    forcer_recrawl: bool = False,
    max_pages: int = MAX_PAGES,
    verbeux: bool = True,
    autoriser_crawl: bool = True,
) -> Optional[dict]:
    """
    Prépare l'index RAG : le recharge depuis le disque s'il existe déjà,
    ou lance un crawl complet du site sinon (ou si forcer_recrawl=True).
    Dans tous les cas, le dossier knowledge/ (contenu curé à la main) est
    fusionné en priorité dans l'index — y compris si aucun crawl web n'a
    encore été fait : knowledge/ seul suffit à activer le RAG.

    autoriser_crawl=False empêche tout crawl réseau : si aucun index web
    n'est présent sur disque, la fonction retourne un index ne contenant
    que knowledge/ (ou None si knowledge/ est vide aussi) plutôt que de
    bloquer l'appelant pendant potentiellement plusieurs minutes. Utile
    pour un chargement rapide au démarrage du chatbot (voir main.py,
    mode_interactif). Pour ajouter le contenu du site, utilisez
    `python3 main.py --rag-update`.
    """
    global _INDEX_CACHE

    if not forcer_recrawl:
        index_existant = charger_index()
        if index_existant:
            index_existant = _fusionner_knowledge(index_existant)
            _INDEX_CACHE = index_existant
            if verbeux:
                print(
                    f"  [RAG] Index chargé : {index_existant['nb_pages']} pages web "
                    f"({index_existant['nb_chunks_web']} extraits) + "
                    f"{index_existant['nb_chunks_knowledge']} extraits knowledge/ "
                    f"prioritaires (web généré le {index_existant['genere_le']})"
                )
            return index_existant

    if not autoriser_crawl:
        index_minimal = _fusionner_knowledge({
            "site": SITE_RACINE,
            "genere_le": None,
            "nb_pages": 0,
            "chunks": [],
        })
        if not index_minimal["nb_chunks"]:
            if verbeux:
                print(
                    "  [RAG] Aucun index trouvé (ni web, ni knowledge/). Le chatbot "
                    "démarre sans contexte Evoleo. Lancez `python3 main.py "
                    "--rag-update` pour construire l'index (crawl du site), ou "
                    "ajoutez des fichiers .md dans knowledge/."
                )
            return None
        _INDEX_CACHE = index_minimal
        if verbeux:
            print(
                f"  [RAG] Aucun index web sur disque. Le chatbot démarre avec "
                f"{index_minimal['nb_chunks_knowledge']} extraits knowledge/ "
                f"uniquement. Lancez `python3 main.py --rag-update` pour ajouter "
                f"le contenu du site evoleo.ma."
            )
        return index_minimal

    if verbeux:
        print(f"  [RAG] Crawl du site {SITE_RACINE} en cours (max {max_pages} pages)...")
    pages = crawler_site(SITE_RACINE, max_pages=max_pages, verbeux=verbeux)
    index = construire_index(pages)
    sauvegarder_index(index)  # cache disque = contenu web uniquement (knowledge/ refusionné à chaud)
    index = _fusionner_knowledge(index)
    _INDEX_CACHE = index

    if verbeux:
        print(
            f"  [RAG] Index sauvegardé : {index['nb_pages']} pages web "
            f"({index['nb_chunks_web']} extraits) + "
            f"{index['nb_chunks_knowledge']} extraits knowledge/ prioritaires."
        )

    return index


def construire_system_prompt_rag(question: str, top_k: int = 3) -> str:
    """
    Retourne le system prompt à envoyer au LLM, enrichi avec les passages
    les plus pertinents pour la question posée — knowledge/ (curé à la main)
    en priorité, puis le contenu crawlé sur le site officiel evoleo.ma.

    Si l'index n'est pas encore chargé, tente de le charger depuis le
    disque (sans recrawl, pour ne pas ralentir une réponse utilisateur),
    fusionné avec knowledge/. Si aucun index n'est disponible, retourne un
    system prompt de base sans contexte RAG (le chatbot continue de
    fonctionner normalement).
    """
    global _INDEX_CACHE

    base_prompt = (
        "Tu es ChatFR, l'assistant conversationnel officiel d'Evoleo, "
        "éditeur du progiciel de comptabilité Evoleo destiné aux professionnels "
        "marocains du chiffre. Tu réponds exclusivement en français, de façon "
        "claire, précise et chaleureuse. "
        "Sois très concis : 1 à 3 phrases maximum, sauf si l'utilisateur demande "
        "explicitement plus de détails. Évite les listes à puces, préfère un "
        "style conversationnel direct. "
        "Le prix, les licences et les modalités de déploiement ne sont pas "
        "publiés : si on te le demande, invite la personne à contacter "
        "contact@evoleo.ma plutôt que d'inventer un chiffre. "
        "Si l'utilisateur signale un problème ou une difficulté avec le logiciel, "
        "réponds avec empathie, demande plus de détails sur le problème rencontré, "
        "et propose de le mettre en contact avec le support Evoleo via "
        "contact@evoleo.ma ou le numéro affiché sur evoleo.ma."
    )

    if _INDEX_CACHE is None:
        _INDEX_CACHE = charger_index()
        if _INDEX_CACHE:
            _INDEX_CACHE = _fusionner_knowledge(_INDEX_CACHE)
        else:
            # Aucun index web : knowledge/ seul peut suffire à activer le RAG.
            _INDEX_CACHE = _fusionner_knowledge({"chunks": []})

    if not _INDEX_CACHE or not _INDEX_CACHE.get("chunks"):
        # Pas d'index disponible : le chatbot répond sans contexte spécifique.
        return base_prompt

    passages = rechercher(question, _INDEX_CACHE, top_k=top_k)
    if not passages:
        return base_prompt

    parties_contexte = []
    for p in passages:
        if p.get("source") == "knowledge":
            etiquette = f"[Base de connaissances interne vérifiée : {p['titre']}]"
        else:
            etiquette = f"[Source site web : {p['titre'] or p['url']}]"
        parties_contexte.append(f"{etiquette}\n{p['texte']}")
    contexte = "\n\n".join(parties_contexte)

    return (
        f"{base_prompt}\n\n"
        "Voici des extraits pertinents pour répondre à la question de "
        "l'utilisateur (base de connaissances interne en priorité, puis site "
        "officiel evoleo.ma). Utilise ces informations en priorité si elles "
        "sont pertinentes ; si elles ne répondent pas à la question, réponds "
        "avec tes connaissances générales sans l'inventer comme venant "
        "d'Evoleo.\n\n"
        f"{contexte}"
    )


# ── Exécution en ligne de commande (mise à jour manuelle de l'index) ──────────

if __name__ == "__main__":
    import sys

    forcer = "--force" in sys.argv
    initialiser_rag(forcer_recrawl=forcer)