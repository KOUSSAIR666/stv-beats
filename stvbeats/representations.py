"""ÉTAPE 2 — Représentations vectorielles (Chapitre 3 du cours).

Implémentations « from scratch » qui suivent EXACTEMENT les étapes des diapositives :

    One-hot   : vocabulaire → indexation → vecteur binaire de taille |V|
    BoW       : vocabulaire → indexation → comptage des occurrences
    TF-IDF    : TF(w,d) = nb d'occurrences ; IDF(w) = ln((1+N)/(1+DF(w))) + 1
    Word2Vec  : CBOW et Skip-gram (étapes 1→9 : one-hot, paires, forward, softmax,
                cross-entropy, backpropagation, mise à jour, extraction de W1[i])
    Cosinus   : sim(a,b) = a·b / (‖a‖‖b‖)

Puis la progression vers STV-BEATS :
    mot (one-hot, sparse)  →  mot (embedding dense, CBOW)  →  PHRASE (skip-thought)
Skip-thought « étend le modèle skip-gram des mots aux phrases » (§4.2.1) :
au lieu de prédire les mots voisins d'un mot, il prédit les PHRASES voisines d'une phrase.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


# ---------------------------------------------------------------- vocabulaire
def build_vocabulary(docs: list[list[str]]) -> dict[str, int]:
    """Étapes 1 + 2 : mots uniques (ordre d'apparition) → index."""
    vocab: dict[str, int] = {}
    for d in docs:
        for w in d:
            w = w.lower()
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def one_hot(docs: list[list[str]], vocab: dict[str, int] | None = None):
    vocab = vocab or build_vocabulary(docs)
    out = []
    for d in docs:
        m = np.zeros((len(d), len(vocab)), dtype=int)
        for i, w in enumerate(d):
            m[i, vocab[w.lower()]] = 1
        out.append(m)
    return vocab, out


def bag_of_words(docs: list[list[str]], vocab: dict[str, int] | None = None):
    vocab = vocab or build_vocabulary(docs)
    m = np.zeros((len(docs), len(vocab)), dtype=int)
    for i, d in enumerate(docs):
        for w in d:
            if w.lower() in vocab:
                m[i, vocab[w.lower()]] += 1
    return vocab, m


def tf_idf(docs: list[list[str]], vocab: dict[str, int] | None = None):
    """Formule exacte du cours (= TfidfVectorizer(smooth_idf=True, norm=None))."""
    vocab, tf = bag_of_words(docs, vocab)
    n = len(docs)
    df = (tf > 0).sum(axis=0)
    idf = np.log((1 + n) / (1 + df)) + 1
    return vocab, tf, idf, tf * idf


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def cosine_matrix(x: np.ndarray) -> np.ndarray:
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x @ x.T


# --------------------------------------------------- Word2Vec from scratch
def context_pairs(sentence: list[str], window: int, mode: str = "cbow"):
    """Étape 2/3 : fenêtre glissante W[i-window:i] + W[i+1:i+window+1]."""
    pairs = []
    for i, w in enumerate(sentence):
        ctx = sentence[max(0, i - window):i] + sentence[i + 1:i + window + 1]
        if not ctx:
            continue
        if mode == "cbow":
            pairs.append((ctx, w))                 # contexte → cible
        else:
            pairs.append((w, ctx))                 # cible → contexte (skip-gram)
    return pairs


class Word2VecScratch:
    """Réseau à une couche cachée : W1 ∈ R^{V×N} (embeddings), W2 ∈ R^{N×V}."""

    def __init__(self, sentences: list[list[str]], dim: int = 10, window: int = 2,
                 mode: str = "cbow", lr: float = 0.05, seed: int = 0):
        self.mode, self.window, self.lr = mode, window, lr
        self.vocab = build_vocabulary(sentences)
        self.inv = {i: w for w, i in self.vocab.items()}
        V = len(self.vocab)
        rng = np.random.default_rng(seed)
        self.W1 = rng.uniform(-0.5, 0.5, (V, dim)) / dim
        self.W2 = rng.uniform(-0.5, 0.5, (dim, V)) / dim
        self.sentences = [[w.lower() for w in s] for s in sentences]
        self.losses: list[float] = []

    def _onehot(self, w: str) -> np.ndarray:
        x = np.zeros(len(self.vocab))
        x[self.vocab[w]] = 1
        return x

    @staticmethod
    def _softmax(u):
        e = np.exp(u - u.max())
        return e / e.sum()

    def train(self, epochs: int = 200):
        for _ in range(epochs):
            loss = 0.0
            for s in self.sentences:
                for a, b in context_pairs(s, self.window, self.mode):
                    if self.mode == "cbow":
                        c = np.mean([self._onehot(w) for w in a], axis=0)   # moyenne one-hot
                        h = c @ self.W1                                      # h = cᵀW1
                        y = self._softmax(h @ self.W2)                       # ŷ = softmax(hᵀW2)
                        t = self._onehot(b)
                        loss += -np.log(y[self.vocab[b]] + 1e-12)            # cross-entropy
                        e = y - t                                            # erreur
                        self.W2 -= self.lr * np.outer(h, e)                  # ∂L/∂W2 = h⊗e
                        self.W1 -= self.lr * np.outer(c, self.W2 @ e)        # ∂L/∂W1 = c⊗(W2e)
                    else:
                        t = self._onehot(a)
                        h = t @ self.W1
                        y = self._softmax(h @ self.W2)
                        E = sum(y - self._onehot(c) for c in b)              # somme des erreurs
                        loss += -sum(np.log(y[self.vocab[c]] + 1e-12) for c in b)
                        self.W2 -= self.lr * np.outer(h, E)
                        self.W1 -= self.lr * np.outer(t, self.W2 @ E)
            self.losses.append(loss)
        return self

    def embedding(self, w: str) -> np.ndarray:            # Étape 9 : W1[i]
        return self.W1[self.vocab[w.lower()]]


# ------------------------------------------- Vocabulaire des modèles neuronaux
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"


class Vocab:
    def __init__(self, counter: Counter, size: int):
        specials = [PAD, UNK, BOS, EOS]
        words = [w for w, _ in counter.most_common(size - len(specials))]
        self.itos = specials + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, toks: list[str], bos=False, eos=False, max_len=None) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in toks]
        if max_len:
            ids = ids[:max_len]
        return ([2] if bos else []) + ids + ([3] if eos else [])

    def decode(self, ids) -> list[str]:
        out = []
        for i in ids:
            if i == 3:
                break
            if i > 3:
                out.append(self.itos[i])
            elif i == 1:
                out.append(UNK)
        return out

    @classmethod
    def from_docs(cls, docs, size):
        c = Counter()
        for d in docs:
            for s in d.sentences:
                c.update(s.model_tokens)
            c.update(d.summary_tokens if hasattr(d, "summary_tokens") else [])
        return cls(c, size)

    def state(self):
        return {"itos": self.itos}

    @classmethod
    def from_state(cls, st):
        v = cls.__new__(cls)
        v.itos = st["itos"]
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        return v


def train_cbow_gensim(sentences: list[list[str]], dim: int, window: int, seed: int = 42):
    """Word2Vec CBOW (sg=0) sur le corpus complet → utilisé pour l'expansion de vocabulaire
    de skip-thought (§4.2.1 : « RNN encoder space mapped with CBOW word vectors »)."""
    from gensim.models import Word2Vec
    return Word2Vec(sentences, vector_size=dim, window=window, sg=0, min_count=2,
                    workers=4, seed=seed, epochs=5)


# ---------------------------------------------------------------------------------------------
# Sauvegarde PORTABLE des vecteurs CBOW (Mac / Windows / Linux, NumPy 1.x ou 2.x).
# Le pickle natif de gensim (``Word2Vec.save``) dépend de la version de NumPy : un modèle
# sauvegardé sous Colab (NumPy 2) ne se relit pas avec NumPy 1.26. Seuls les vecteurs (``.wv``)
# servent au pipeline : on les stocke au format binaire word2vec standard.
CBOW_FILE = "cbow_vectors.bin"


class CBOWVectors:
    """Enveloppe minimale exposant ``.wv`` comme un ``gensim.models.Word2Vec``."""

    def __init__(self, kv):
        self.wv = kv


def save_cbow(w2v, folder) -> None:
    from pathlib import Path
    w2v.wv.save_word2vec_format(str(Path(folder) / CBOW_FILE), binary=True)


def load_cbow(folder) -> CBOWVectors:
    from pathlib import Path
    from gensim.models import KeyedVectors
    folder = Path(folder)
    if (folder / CBOW_FILE).exists():
        return CBOWVectors(KeyedVectors.load_word2vec_format(str(folder / CBOW_FILE), binary=True))
    legacy = folder / "cbow.w2v"                      # ancien format pickle gensim (même NumPy)
    if legacy.exists():
        from gensim.models import Word2Vec
        return CBOWVectors(Word2Vec.load(str(legacy)).wv)
    raise FileNotFoundError(folder / CBOW_FILE)


def has_cbow(folder) -> bool:
    from pathlib import Path
    return (Path(folder) / CBOW_FILE).exists() or (Path(folder) / "cbow.w2v").exists()
