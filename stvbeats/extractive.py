"""ÉTAPE 5 — Scoring et sélection extractive (article §4.2.2, Eq. 3-5).

    SentRev(D, S_i) = 1 − (D · D'_i) / (‖D‖ ‖D'_i‖)                          (Eq. 3)

    SentNov(D, S_i) = 1                    si max_j Sim(S_i,S_j) < δ
                      1                    si max_j Sim > δ et SentRev(S_i) > SentRev(S_k)
                      1 − max_j Sim(S_i,S_j)  sinon,   k = argmax_j Sim(S_i,S_j)    (Eq. 4)

    FinalScore(D, S_i) = α·SentRev + β·SentNov,   α + β = 1                       (Eq. 5)

Sélection : phrases de plus haut score jusqu'à ≈ 1/3 des mots du document (résumé
intermédiaire), puis remise dans l'ordre d'origine.

⚠ Observation (bug de l'article) : avec δ = 1 et une similarité cosinus ≤ 1, la condition
« max Sim < δ » est TOUJOURS vraie (sauf doublon exact) → SentNov ≡ 1 pour toutes les
phrases : le terme de nouveauté ne discrimine plus rien et FinalScore = α·SentRev + β.
Voir ``skipflow.calibrate_delta`` pour la correction proposée.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .representations import cosine_matrix


def _minmax(x: np.ndarray) -> np.ndarray:
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-12 else np.ones_like(x) * 0.5


def relevance(D: np.ndarray, Dp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cos = (Dp @ D) / (np.linalg.norm(Dp, axis=1) * np.linalg.norm(D) + 1e-12)
    raw = 1 - cos
    return raw, _minmax(raw)          # normalisé dans [0, 1] comme indiqué par l'article


def novelty(sim: np.ndarray, rev: np.ndarray, delta: float) -> tuple[np.ndarray, list[str]]:
    n = len(sim)
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    nov, case = np.zeros(n), []
    for i in range(n):
        if n == 1:
            nov[i] = 1.0
            case.append("unique")
            continue
        k = int(np.argmax(s[i]))
        m = s[i, k]
        if m < delta:
            nov[i], c = 1.0, "max Sim < δ"
        elif rev[i] > rev[k]:
            nov[i], c = 1.0, "redondante mais plus pertinente"
        else:
            nov[i], c = 1.0 - m, "redondante → 1 − max Sim"
        case.append(c)
    return nov, case


@dataclass
class ExtractiveResult:
    rev_raw: np.ndarray
    rev: np.ndarray
    nov: np.ndarray
    nov_case: list[str]
    sim: np.ndarray
    score: np.ndarray
    selected: list[int]
    delta: float
    extra: dict = field(default_factory=dict)


def select_by_budget(order: list[int], lengths: list[int], budget: int) -> list[int]:
    chosen, used = [], 0
    for i in order:
        if used >= budget and chosen:
            break
        chosen.append(i)
        used += lengths[i]
    return sorted(chosen)


def stv_beats_extract(Zi: np.ndarray, D: np.ndarray, Dp: np.ndarray, lengths: list[int],
                      alpha: float, beta: float, delta: float, ratio: float = 1 / 3,
                      k: int | None = None) -> ExtractiveResult:
    """Extracteur de l'article (baseline fidèle)."""
    rev_raw, rev = relevance(D, Dp)
    sim = cosine_matrix(Zi)
    nov, case = novelty(sim, rev, delta)
    score = alpha * rev + beta * nov
    order = list(np.argsort(-score, kind="stable"))
    if k is not None:
        sel = sorted(order[:k])
    else:
        sel = select_by_budget(order, lengths, int(ratio * sum(lengths)))
    return ExtractiveResult(rev_raw, rev, nov, case, sim, score, sel, delta)


def lead_k(n: int, k: int = 3) -> list[int]:
    return list(range(min(n, k)))
