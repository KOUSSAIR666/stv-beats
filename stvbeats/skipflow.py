"""★ VALEUR AJOUTÉE — SkipFlow : recycler les décodeurs skip-thought comme oracle de cohérence.

Constat dans l'article
----------------------
1. Les skip-thought vectors sont appris en entraînant deux DÉCODEURS qui prédisent la
   phrase précédente et la phrase suivante. L'article (comme SummCoder) ne garde que
   l'encodeur et JETTE les décodeurs, alors qu'ils ont appris  P(s_j | s_i) :
   « la phrase s_j est-elle une suite naturelle de s_i ? » — un modèle de discours gratuit.
2. L'article reconnaît que les résumés extractifs « manquent de cohésion » (§1), mais
   aucun terme de son score ne mesure l'enchaînement entre phrases sélectionnées.
3. Le seuil de nouveauté δ = 1 rend SentNov constant (= 1) → terme mort (cf. extractive.py).

Contribution (3 briques, aucun ré-entraînement nécessaire)
----------------------------------------------------------
A. δ* auto-calibré : δ* = μ + σ des similarités hors-diagonale du document
   → la nouveauté redevient discriminante, adaptée à chaque document.

B. Matrice de transition narrative (Skip-Thought PMI) :
       T[i, j] = ½ [ log P_next(s_j | h_i) + log P_prev(s_i | h_j) ]   (log-vraisemblance / token)
       T̃[i, j] = T[i, j] − moyenne_i T[i, j]
   La soustraction retire la « banalité » intrinsèque de s_j (une phrase courte et courante
   est probable après n'importe quoi) → mesure de type information mutuelle ponctuelle :
   combien s_i prédit SPÉCIFIQUEMENT s_j.

C. Sélection gloutonne cohérente (Flow-MMR) :
       score(c | Sel) = α·Rev(c) + β·Nov*(c) + γ·Flow(c | Sel)
       Flow(c | Sel)  = max_{s ∈ Sel} T̃[min(s,c), max(s,c)]   (dans l'ordre du texte)
   la 1ère phrase utilise la centralité narrative  Flow(c) = moyenne_j (T̃[c,j] + T̃[j,c]).
   → on préfère les phrases qui forment une CHAÎNE lisible avec celles déjà choisies.

D. Provenance / fidélité du résumé abstractif (voir abstractive.py) : chaque mot généré est
   relié, via l'attention, à la phrase source qui l'a produit ; les mots de contenu absents
   de la source sont signalés comme hallucinations potentielles → score de fidélité.
"""
from __future__ import annotations

import numpy as np
import torch

from .extractive import ExtractiveResult, _minmax, novelty, relevance
from .representations import cosine_matrix
from .skip_thought import SkipThought, _pad


def calibrate_delta(sim: np.ndarray) -> float:
    n = len(sim)
    if n < 3:
        return 1.0
    off = sim[~np.eye(n, dtype=bool)]
    return float(np.clip(off.mean() + off.std(), 0.05, 0.999))


@torch.no_grad()
def transition_matrix(model: SkipThought, vocab, sentences: list[list[str]], device: str,
                      max_len: int = 40, row_norm: bool = False) -> np.ndarray:
    ids = [vocab.encode(s, max_len=max_len) or [1] for s in sentences]
    n = len(ids)
    x = _pad(ids, device)
    lens = torch.tensor([len(i) for i in ids])
    h = model.encode(x, lens)                                   # (n, d)
    tgt = _pad([i + [3] for i in ids], device)                  # cibles avec <eos>
    # toutes les paires (i, j) : i → j
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    I, J = I.ravel(), J.ravel()
    nxt, prv = np.zeros(n * n), np.zeros(n * n)
    B = 512
    for b in range(0, n * n, B):
        ii, jj = torch.tensor(I[b:b + B]), torch.tensor(J[b:b + B])
        nxt[b:b + B] = model.sentence_logprob("next", h[ii], tgt[jj]).cpu().numpy()  # P(s_j|h_i)
        prv[b:b + B] = model.sentence_logprob("prev", h[jj], tgt[ii]).cpu().numpy()  # P(s_i|h_j)
    T = 0.5 * (nxt + prv).reshape(n, n)
    np.fill_diagonal(T, np.nan)
    Tt = T - np.nanmean(T, axis=0, keepdims=True)              # PMI : retire la banalité de s_j
    if row_norm:
        # v2 : retire aussi la « facilité » de s_i (une phrase longue et générique prédit tout)
        Tt = Tt - np.nanmean(Tt, axis=1, keepdims=True)
    Tt = np.nan_to_num(Tt, nan=0.0)
    return Tt


def skipflow_extract(Zi, D, Dp, lengths, T: np.ndarray, alpha: float, beta: float,
                     gamma: float, ratio: float = 1 / 3, k: int | None = None,
                     pos_weight: float = 0.0) -> ExtractiveResult:
    rev_raw, rev = relevance(D, Dp)
    sim = cosine_matrix(Zi)
    delta = calibrate_delta(sim)
    nov, case = novelty(sim, rev, delta)
    n = len(lengths)
    Tn = (T - T.min()) / (T.max() - T.min() + 1e-12) if n > 1 else np.zeros((1, 1))
    centrality = _minmax((Tn.sum(0) + Tn.sum(1)) / max(2 * (n - 1), 1)) if n > 1 else np.ones(1)
    base = alpha * rev + beta * nov
    if pos_weight and n > 1:
        # v2 : prior de position (pyramide inversée de la presse : l'essentiel est au début)
        base = base + pos_weight * (1 - np.arange(n) / (n - 1))
    budget = int(ratio * sum(lengths))
    sel: list[int] = []
    used = 0
    flow_trace = []
    while len(sel) < n:
        cand = [c for c in range(n) if c not in sel]
        if sel:
            flow = np.array([max(Tn[min(s, c), max(s, c)] for s in sel) for c in cand])
        else:
            flow = centrality[cand]
        sc = (1 - gamma) * base[cand] + gamma * flow
        c = cand[int(np.argmax(sc))]
        flow_trace.append({"pick": int(c), "flow": float(flow[cand.index(c)]),
                           "score": float(sc.max())})
        sel.append(c)
        used += lengths[c]
        if k is not None and len(sel) >= k:
            break
        if k is None and used >= budget:
            break
    final = (1 - gamma) * base + gamma * centrality
    res = ExtractiveResult(rev_raw, rev, nov, case, sim, final, sorted(sel), delta)
    res.extra = {"T": T, "centrality": centrality, "flow_trace": flow_trace}
    return res


def lexical_cohesion(sentences: list[list[str]], selected: list[int]) -> float:
    """Métrique INDÉPENDANTE du modèle : recouvrement (Jaccard) des mots de contenu entre
    phrases consécutives du résumé — proxy classique de cohésion lexicale."""
    from .preprocessing import STOPWORDS
    if len(selected) < 2:
        return 0.0
    sets = [{w for w in sentences[i] if w not in STOPWORDS} for i in selected]
    vals = [len(a & b) / max(len(a | b), 1) for a, b in zip(sets, sets[1:])]
    return float(np.mean(vals))
