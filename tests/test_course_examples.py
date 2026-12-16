"""Vérifie que les implémentations reproduisent les exemples chiffrés du cours et de l'article."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stvbeats.extractive import novelty  # noqa: E402
from stvbeats.evaluation import rouge  # noqa: E402
from stvbeats.preprocessing import normalize_tokens, preprocess, remove_stopwords, stem  # noqa: E402
from stvbeats.representations import (Word2VecScratch, bag_of_words, build_vocabulary,  # noqa: E402
                                      context_pairs, one_hot, tf_idf)
from stvbeats.skipflow import calibrate_delta  # noqa: E402

D = [["NLP", "analyzes", "text"], ["ML", "improves", "NLP", "NLP"], ["Text", "data", "needs", "preprocessing"]]


def test_vocabulary_indexing():                       # Chap. 3, diapo 5
    v = build_vocabulary(D)
    assert v["nlp"] == 0 and v["analyzes"] == 1 and v["text"] == 2 and len(v) == 8


def test_one_hot():
    v, oh = one_hot(D[:1])
    assert oh[0].sum() == 3 and (oh[0].sum(1) == 1).all()


def test_bag_of_words():                              # Chap. 3, diapo 10
    v, m = bag_of_words(D)
    assert m[1, v["nlp"]] == 2 and m[2, v["text"]] == 1


def test_tfidf_matches_slides():                      # Chap. 3, diapos 16-17
    v, tf, idf, m = tf_idf(D)
    assert round(idf[v["nlp"]], 3) == 1.288 or round(idf[v["nlp"]], 3) == 1.287
    assert round(idf[v["analyzes"]], 3) == 1.693
    assert abs(m[1, v["nlp"]] - 2 * idf[v["nlp"]]) < 1e-9


def test_sklearn_equivalence():
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [" ".join(d).lower() for d in D]
    sk = TfidfVectorizer(smooth_idf=True, norm=None, token_pattern=r"\S+").fit(docs)
    v, tf, idf, m = tf_idf(D)
    for w, i in v.items():
        assert abs(sk.idf_[sk.vocabulary_[w]] - idf[i]) < 1e-9


def test_context_window():                            # Chap. 3, diapos 22-27
    s = ["Text", "data", "needs", "preprocessing", "operations"]
    pairs = dict((t, c) for c, t in context_pairs(s, 2, "cbow"))
    assert pairs["needs"] == ["Text", "data", "preprocessing", "operations"]


def test_word2vec_scratch_learns():
    corpus = [["text", "data", "needs", "preprocessing", "operations"]] * 3
    for mode in ("cbow", "skipgram"):
        w = Word2VecScratch(corpus, dim=6, mode=mode).train(60)
        assert w.losses[-1] < w.losses[0]


def test_preprocessing_chain():                       # Chap. 2
    toks = normalize_tokens(["How", "are", "you", "doing", "today", "?"])
    assert toks == ["how", "are", "you", "doing", "today"]
    assert remove_stopwords(toks) == ["today"]
    assert stem(["studies"]) == ["studi"]


def test_short_sentences_removed():                   # Article §4.1
    d = preprocess("This is short. This sentence clearly has more than five words in it.")
    assert len(d.sentences) == 1 and len(d.dropped) == 1


def test_delta_one_makes_novelty_constant():          # bug de l'article, δ = 1
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 5))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    nov, _ = novelty(sim, rng.random(10), delta=1.0)
    assert (nov == 1).all()
    nov2, _ = novelty(sim, rng.random(10), delta=calibrate_delta(sim))
    assert (nov2 < 1).any()


def test_rouge():
    r = rouge("the cat sat on the mat", "the cat sat on the mat")
    assert abs(r["rouge-1"][2] - 1) < 1e-9 and abs(r["rouge-l"][2] - 1) < 1e-9
    assert rouge("a b c", "d e f")["rouge-2"][2] == 0
