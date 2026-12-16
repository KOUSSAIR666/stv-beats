"""ÉTAPE 7 — Évaluation ROUGE (Lin, 2004 ; article §5.1).

ROUGE-N  : recouvrement de n-grammes entre résumé système et résumé de référence
           P = |overlap| / |n-grammes système| ; R = |overlap| / |n-grammes référence| ; F1
ROUGE-L  : plus longue sous-séquence commune (LCS)
Tokens : minuscules, alphanumériques, PorterStemmer (comme le package officiel avec -m).
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .preprocessing import _stemmer

PAPER_RESULTS = {  # Tableau 2 de l'article (CNN/Daily Mail)
    "ABS": (35.46, 13.30, 32.65), "PGC": (39.53, 17.28, 36.38), "SummCoder": (41.20, 18.78, 37.96),
    "DEATS": (40.85, 18.08, 37.13), "HH-ATS": (43.16, 20.32, 39.10),
    "STV-BEATS (article)": (45.53, 23.52, 39.10),
}


def rouge_tokens(text: str) -> list[str]:
    return [_stemmer.stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())]


def _ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def _prf(overlap, ns, nr):
    p = overlap / ns if ns else 0.0
    r = overlap / nr if nr else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge(system: str, reference: str) -> dict[str, tuple[float, float, float]]:
    s, r = rouge_tokens(system), rouge_tokens(reference)
    out = {}
    for n in (1, 2):
        sn, rn = _ngrams(s, n), _ngrams(r, n)
        out[f"rouge-{n}"] = _prf(sum((sn & rn).values()), sum(sn.values()), sum(rn.values()))
    out["rouge-l"] = _prf(_lcs(s, r), len(s), len(r))
    return out


def corpus_rouge(pairs: list[tuple[str, str]]) -> dict[str, float]:
    """Moyenne des F1 (×100) sur le corpus."""
    acc = {"rouge-1": [], "rouge-2": [], "rouge-l": []}
    for sys_, ref in pairs:
        for k, v in rouge(sys_, ref).items():
            acc[k].append(v[2])
    return {k: 100 * float(np.mean(v)) if v else 0.0 for k, v in acc.items()}


def official_rouge(pairs: list[tuple[str, str]]) -> dict[str, float] | None:
    """ROUGE avec l'implémentation de référence de Google (``rouge-score``, stemming Porter),
    F1 × 100. ROUGE-Lsum sur phrases séparées par des retours à la ligne, comme dans la
    littérature CNN/Daily Mail. Renvoie None si le paquet n'est pas installé."""
    try:
        from rouge_score import rouge_scorer
        from nltk.tokenize import sent_tokenize
    except ImportError:
        return None
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)
    acc = {"rouge-1": [], "rouge-2": [], "rouge-lsum": []}
    for sys_, ref in pairs:
        r = sc.score("\n".join(sent_tokenize(ref.replace("\n", " "))),
                     "\n".join(sent_tokenize(sys_)))
        acc["rouge-1"].append(r["rouge1"].fmeasure)
        acc["rouge-2"].append(r["rouge2"].fmeasure)
        acc["rouge-lsum"].append(r["rougeLsum"].fmeasure)
    return {k: 100 * float(np.mean(v)) if v else 0.0 for k, v in acc.items()}
