"""ÉTAPE 1 — Pré-traitement (Chapitre 2 du cours + §4.1 de l'article).

Ordre exact du pipeline (chaque étape est tracée pour la visualisation) :

    1.1 Nettoyage            : balises HTML, URL, e-mails, en-têtes CNN/DailyMail,
                               emojis (emoji.demojize), contractions (contractions.fix),
                               espaces inutiles (" ".join(text.split()))
    1.2 Segmentation         : sentence tokenization (nltk.sent_tokenize / Punkt)
    1.3 Tokenisation         : word tokenization (nltk.word_tokenize, style Penn Treebank)
    1.4 Normalisation        : lowercasing + suppression ponctuation (string.punctuation)
    1.5 Stopwords            : suppression (nltk.corpus.stopwords 'english')
    1.6 Stemming             : PorterStemmer (article §4.1)  — comparé à la
        Lemmatisation        : spaCy lemmatizer (alternative vue en cours)
    1.7 Filtrage             : phrases de moins de 5 mots supprimées (article §4.1)
    1.8 Analyse linguistique : POS tagging + analyse en dépendances (spaCy) — visualisation
    1.9 Word Cloud           : fréquences des tokens normalisés

Deux « vues » sont produites pour chaque phrase :
  * ``paper_tokens`` : stopwords supprimés + stems → représentations classiques
                        (One-hot, BoW, TF-IDF) exactement comme dans l'article ;
  * ``model_tokens`` : minuscules, ponctuation supprimée, stopwords CONSERVÉS → entrée des
                        réseaux récurrents (skip-thought, bi-encodeur). Un GRU modélise
                        l'ordre des mots : supprimer « not », « no », « the »… détruit la
                        syntaxe que les décodeurs doivent régénérer.
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from functools import lru_cache

import contractions
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import (TreebankWordTokenizer, WhitespaceTokenizer, WordPunctTokenizer,
                           sent_tokenize, word_tokenize)

for _res, _path in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                    ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(_path)
    except LookupError:  # pragma: no cover
        nltk.download(_res, quiet=True)

STOPWORDS = set(stopwords.words("english"))
PUNCT = set(string.punctuation) | {"``", "''", "--", "...", "’", "‘", "“", "”", "—", "–"}
_stemmer = PorterStemmer()


@lru_cache(maxsize=1)
def spacy_nlp():
    import spacy
    try:
        return spacy.load("en_core_web_sm")
    except OSError:  # modèle absent (1re exécution, Mac ou Windows) → téléchargement automatique
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


# --------------------------------------------------------------------- 1.1 nettoyage
_RE_HTML = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_MAIL = re.compile(r"\S+@\S+\.\S+")
_RE_CNN = re.compile(r"^.{0,80}?\(CNN\)\s*(--|—)?\s*")
_RE_DM_HEADER = re.compile(
    r"^(By \. .*?\. )?(PUBLISHED: \. .*?\| \. )?(UPDATED: \. .*?\d{4} \. )?", re.S)
_RE_DM_BYLINE = re.compile(r"^By \. [^.]{1,60} \. (and [^.]{1,60} \. )?")
_RE_LAST_UPDATED = re.compile(r"Last updated at .*? \d{4} \. ?")
# phrases « éditoriales » sans information (crédits, renvois, réseaux sociaux)
_RE_BOILER = re.compile(
    r"contributed to this (report|story)|follow (him|her|us|@\w+) on twitter|"
    r"click here|scroll down for video|read more:|e-?mail to a friend|share this article|"
    r"^\s*(cnn|ap|reuters)\s*'?s? [^.]{0,80}(reporting|contributed)|all rights reserved|"
    r"the associated press contributed|getty images|^\s*photos?:", re.I)


def clean_text(text: str, trace: dict | None = None) -> str:
    steps = [("original", text)]
    t = _RE_HTML.sub(" ", text)
    steps.append(("balises HTML supprimées", t))
    t = _RE_URL.sub(" ", t)
    t = _RE_MAIL.sub(" ", t)
    steps.append(("URL / e-mails supprimés", t))
    t = _RE_CNN.sub("", t)
    t = _RE_DM_HEADER.sub("", t)
    t = _RE_DM_BYLINE.sub("", t)
    t = _RE_LAST_UPDATED.sub("", t)
    steps.append(("en-têtes CNN / Daily Mail supprimés", t))
    t = emoji.demojize(t, delimiters=(" ", " "))
    steps.append(("emojis → texte (emoji.demojize)", t))
    t = contractions.fix(t)
    steps.append(("contractions développées (contractions.fix)", t))
    t = t.replace(" . ", ". ") if t.count(" . ") > 3 else t   # style Daily Mail " . "
    t = " ".join(t.split())
    steps.append(("espaces inutiles supprimés", t))
    if trace is not None:
        trace["cleaning"] = steps
    return t


# ------------------------------------------------------- 1.2 / 1.3 tokenisation
def segment(text: str) -> list[str]:
    return [s.strip() for s in sent_tokenize(text) if s.strip()]


def compare_tokenizers(sentence: str) -> dict[str, list[str]]:
    """Toutes les méthodes de tokenisation vues au Chapitre 2."""
    out = {
        "str.split()": sentence.split(),
        "nltk.word_tokenize": word_tokenize(sentence),
        "TreebankWordTokenizer": TreebankWordTokenizer().tokenize(sentence),
        "WordPunctTokenizer": WordPunctTokenizer().tokenize(sentence),
        "WhitespaceTokenizer": WhitespaceTokenizer().tokenize(sentence),
    }
    try:
        out["spaCy"] = [t.text for t in spacy_nlp()(sentence)]
    except Exception:
        pass
    return out


def compare_segmenters(text: str) -> dict[str, list[str]]:
    out = {
        "str.split('.')": [s.strip() for s in text.split(".") if s.strip()],
        "nltk.sent_tokenize": sent_tokenize(text),
    }
    try:
        out["spaCy doc.sents"] = [s.text for s in spacy_nlp()(text).sents]
    except Exception:
        pass
    return out


# ------------------------------------------------- 1.4 → 1.6 normalisation
def normalize_tokens(tokens: list[str]) -> list[str]:
    """lowercasing + suppression ponctuation (garde les nombres et mots)."""
    out = []
    for t in tokens:
        t = t.lower()
        if t in PUNCT or all(c in string.punctuation for c in t):
            continue
        t = t.strip(string.punctuation + "’‘“”")
        if t:
            out.append(t)
    return out


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem(tokens: list[str]) -> list[str]:
    return [_stemmer.stem(t) for t in tokens]


def lemmatize(sentence: str) -> list[str]:
    doc = spacy_nlp()(sentence)
    return [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]


@dataclass
class Sentence:
    idx: int                      # position dans le document nettoyé
    text: str
    tokens: list[str]             # word_tokenize brut
    model_tokens: list[str]       # vue « réseau »
    paper_tokens: list[str]       # vue « article » (stopwords supprimés + stems)


@dataclass
class Document:
    raw: str
    clean: str
    sentences: list[Sentence]
    dropped: list[str] = field(default_factory=list)   # phrases < 5 mots
    summary: str = ""
    trace: dict = field(default_factory=dict)

    @property
    def texts(self) -> list[str]:
        return [s.text for s in self.sentences]

    @property
    def n_words(self) -> int:
        return sum(len(s.model_tokens) for s in self.sentences)


def preprocess(text: str, summary: str = "", min_words: int = 5, max_sentences: int = 40,
               max_len: int = 40, keep_trace: bool = False, drop_boilerplate: bool = False) -> Document:
    trace: dict = {} if keep_trace else None
    clean = clean_text(text, trace)
    sents = segment(clean)
    kept, dropped = [], []
    for s in sents:
        if drop_boilerplate and _RE_BOILER.search(s):
            dropped.append(s)
            continue
        toks = word_tokenize(s)
        norm = normalize_tokens(toks)
        if len(norm) < min_words:
            dropped.append(s)
            continue
        kept.append(Sentence(len(kept), s, toks, norm[:max_len], stem(remove_stopwords(norm))))
        if len(kept) >= max_sentences:
            break
    doc = Document(text, clean, kept, dropped, summary, trace or {})
    if keep_trace and kept:
        _detailed_trace(doc)
    return doc


def _detailed_trace(doc: Document) -> None:
    """Trace pédagogique détaillée sur la 1ère phrase + statistiques du document."""
    s0 = doc.sentences[0]
    toks = s0.tokens
    low = [t.lower() for t in toks]
    nopunct = normalize_tokens(toks)
    nostop = remove_stopwords(nopunct)
    doc.trace["segmenters"] = compare_segmenters(doc.clean[:1200])
    doc.trace["tokenizers"] = compare_tokenizers(s0.text)
    doc.trace["normalization"] = [
        ("1.3 word_tokenize", toks),
        ("1.4a lowercasing", low),
        ("1.4b sans ponctuation", nopunct),
        ("1.5 sans stopwords", nostop),
        ("1.6a PorterStemmer", stem(nostop)),
        ("1.6b lemmatisation spaCy", [l for l in lemmatize(s0.text)
                                      if l not in STOPWORDS and l not in PUNCT]),
    ]
    words = sorted({w for s in doc.sentences for w in remove_stopwords(s.model_tokens)})[:400]
    doc.trace["stem_vs_lemma"] = _stem_vs_lemma(words)
    nlp = spacy_nlp()
    sp = nlp(s0.text)
    doc.trace["pos"] = [(t.text, t.pos_, t.tag_, t.dep_, t.head.text) for t in sp]
    doc.trace["entities"] = [(e.text, e.label_) for e in nlp(doc.clean[:3000]).ents]
    try:
        from spacy import displacy
        doc.trace["dep_svg"] = displacy.render(sp, style="dep", jupyter=False,
                                               options={"compact": True, "distance": 95})
    except Exception:
        pass
    doc.trace["stats"] = {
        "caractères bruts": len(doc.raw),
        "caractères nettoyés": len(doc.clean),
        "phrases segmentées": len(doc.sentences) + len(doc.dropped),
        "phrases supprimées (<5 mots)": len(doc.dropped),
        "phrases conservées": len(doc.sentences),
        "tokens (vue réseau)": doc.n_words,
        "tokens (vue article)": sum(len(s.paper_tokens) for s in doc.sentences),
    }


def _stem_vs_lemma(words: list[str]) -> list[tuple[str, str, str]]:
    nlp = spacy_nlp()
    rows = []
    for w in words:
        st = _stemmer.stem(w)
        lm = nlp(w)[0].lemma_.lower()
        if st != w or lm != w:
            rows.append((w, st, lm))
    return rows[:25]


def word_frequencies(doc: Document) -> dict[str, int]:
    from collections import Counter
    c = Counter()
    for s in doc.sentences:
        c.update(remove_stopwords(s.model_tokens))
    return dict(c.most_common(150))
