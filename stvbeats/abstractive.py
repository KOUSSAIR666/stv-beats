"""ÉTAPE 6 — Résumé abstractif par bi-encodeur GRU (article §4.3, Fig. 3, Eq. 6-15 ; DEATS).

Entrée : le résumé extractif intermédiaire (≤ 120 tokens)   Sortie : highlights générés.

Encodeur primaire (Bi-GRU, Eq. 6-8)
    hp_t = [→hp_t ; ←hp_t]           Ci = Cz = tanh(W_k · mean_t(hp_t) + b_k)
Encodeur secondaire (GRU unidirectionnel + poids d'importance, Eq. 9-10)
    µ_t  = σ( W2 tanh(W1 [hi_t, Ci, Co] + b1) + hi_tᵀ Ws Ci − Ciᵀ Wr Co + b2 )
           (saillance du mot, contexte, redondance source ↔ contenu déjà décodé)
    hm_t = (1 − µ_t) ⊙ hm_{t−1} + µ_t ⊙ GRUs(x_t, hm_{t−1})
Décodeur GRU avec attention (Eq. 11-15)
    e_ij = v_aᵀ tanh(W_a hk_{i−1} + U_a hp_j),  a_ij = softmax_j(e_ij),  Cv_i = Σ_j a_ij hp_j
    Décodage par étapes : tous les t pas, Co = C_r = tanh(W_r · mean(hk_1..L) + b_r) (Eq. 13),
    l'encodeur secondaire est recalculé et  hk = GRUd(y, [hk ; hs_m])  (Eq. 14)
    P(y_i | y_<i, x) = softmax(W_z [hk_i ; Cv_i] + b_z)                      (Eq. 15)
Décodage : beam search (taille 4).  Init. uniforme [−0.05, 0.05].

+ Valeur ajoutée : remplacement des <unk> par copie du mot source le plus attendu, et
  provenance (phrase source de chaque mot généré) + score de fidélité.
+ v2 (option ``copy=True``) : mécanisme de copie de type pointer-generator (See et al., 2017)
      P(w) = p_gen · P_vocab(w) + (1 − p_gen) · Σ_{j : x_j = w} a_ij
  avec un vocabulaire étendu aux mots hors vocabulaire de chaque article : le modèle peut
  recopier un nom propre ou un mot rare au lieu d'inventer → moins d'hallucinations, R-2 ↑.
+ v3 : dropout (sur-apprentissage observé après l'époque 5 en v2) et COVERAGE (See et al., 2017) :
      cov_i = Σ_{t<i} a_t  entre dans l'attention  e_ij = vᵀ tanh(W h + U hp_j + w_c cov_ij)
      perte de couverture = Σ_j min(a_ij, cov_ij)  → le décodeur ne relit pas les mêmes mots
      (moins de répétitions). Pénalité de longueur réglable dans le beam search.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import STOPWORDS, _stemmer


class BiEncoderSummarizer(nn.Module):
    def __init__(self, V: int, E: int, H: int, every: int = 5, init: float = 0.05,
                 copy: bool = False, dropout: float = 0.0, coverage: bool = False):
        super().__init__()
        self.H, self.every, self.V, self.copy, self.coverage = H, every, V, copy, coverage
        self.drop = nn.Dropout(dropout)                          # sans paramètre : poids compatibles
        self.emb = nn.Embedding(V, E, padding_idx=0)
        # --- encodeur primaire
        self.primary = nn.GRU(E, H, batch_first=True, bidirectional=True)
        self.W_k = nn.Linear(2 * H, 2 * H)
        self.init_dec = nn.Linear(2 * H, H)
        # --- encodeur secondaire
        self.sec_gru = nn.GRU(E, H, batch_first=True)
        self.W1 = nn.Linear(2 * H + 2 * H + H, H)
        self.W2 = nn.Linear(H, 1)
        # formes bilinéaires hᵀ W C écrites comme (W C)·h (nn.Bilinear est très lent en backward CPU)
        self.Ws = nn.Linear(2 * H, 2 * H, bias=False)
        self.Wr = nn.Linear(H, 2 * H, bias=False)
        self.W_r = nn.Linear(H, H)
        # --- décodeur
        self.dec_cell = nn.GRUCell(E, H)
        self.fuse = nn.Linear(2 * H, H)
        self.W_a = nn.Linear(H, H, bias=False)
        self.U_a = nn.Linear(2 * H, H)
        self.v_a = nn.Linear(H, 1, bias=False)
        self.W_z = nn.Linear(H + 2 * H, V)
        if copy:
            self.w_gen = nn.Linear(H + 2 * H + E, 1)                 # p_gen = σ(w·[hk; Cv; y])
        if coverage:
            self.w_c = nn.Linear(1, H, bias=False)
        for p in self.parameters():
            nn.init.uniform_(p, -init, init)
        if coverage:
            nn.init.zeros_(self.w_c.weight)      # départ identique au modèle sans coverage (reprise v2)

    # ------------------------------------------------------------ encodeurs
    def encode_primary(self, src, mask):
        x = self.drop(self.emb(src))
        lens = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        out, h = self.primary(packed)
        hp, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        m = mask.unsqueeze(-1).float()
        Ci = torch.tanh(self.W_k((hp * m).sum(1) / m.sum(1).clamp(min=1)))       # Eq. 8
        hk0 = torch.tanh(self.init_dec(torch.cat([h[0], h[1]], -1)))             # hk_0 = hp_m
        return x, hp, Ci, hk0

    def secondary_candidates(self, x, mask):
        """GRUs(x_t, ·) : états candidats de l'encodeur secondaire (calculés une seule fois)."""
        lens = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        out, _ = self.sec_gru(packed)
        c, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return c

    def encode_secondary(self, cand, hp, mask, Ci, Co):
        """Eq. 9-10 sous forme de scan parallèle.

        hm_t = (1−µ_t) hm_{t−1} + µ_t c_t  est une récurrence linéaire en hm ; seul l'état final
        hs_m est utilisé par le décodeur, donc  hs_m = Σ_t µ_t Π_{s>t}(1−µ_s) c_t  (calcul en O(1)
        appels au lieu de S pas séquentiels). Les candidats c_t viennent d'un GRU standard.
        """
        S = hp.size(1)
        Ce, Coe = Ci.unsqueeze(1).expand(-1, S, -1), Co.unsqueeze(1).expand(-1, S, -1)
        g = self.W2(torch.tanh(self.W1(torch.cat([hp, Ce, Coe], -1))))
        sal = torch.bmm(hp, self.Ws(Ci).unsqueeze(-1))                           # hi_tᵀ Ws Ci
        red = (Ci * self.Wr(Co)).sum(-1, keepdim=True).unsqueeze(1)              # Ciᵀ Wr Co
        # float32 : en float16, 1 − 1e-6 vaut 1 → log(0) = −inf → NaN dans le scan
        mu = (torch.sigmoid((g + sal - red).float()) * mask.unsqueeze(-1).float()).squeeze(-1)  # Eq. 9
        log_keep = torch.log1p(-mu.clamp(max=1 - 1e-6))
        # Π_{s>t}(1−µ_s) = exp( Σ_{s>t} log(1−µ_s) )
        suffix = torch.flip(torch.cumsum(torch.flip(log_keep, [1]), 1), [1]) - log_keep
        w = mu * torch.exp(suffix)                                               # Eq. 10 déroulée
        hm = torch.bmm(w.unsqueeze(1).to(cand.dtype), cand).squeeze(1)
        return hm, mu

    # ------------------------------------------------------------ décodeur
    def _attend(self, h_prev, hp, Uhp, mask, cov=None):
        pre = self.W_a(h_prev).unsqueeze(1) + Uhp
        if cov is not None:                                       # v3 : coverage
            pre = pre + self.w_c(cov.unsqueeze(-1).to(pre.dtype))
        e = self.v_a(torch.tanh(pre)).squeeze(-1)                                   # Eq. 12
        e = e.float().masked_fill(~mask, -1e9)          # float32 : -1e9 déborde en float16
        a = torch.softmax(e, -1).to(hp.dtype)
        return torch.bmm(a.unsqueeze(1), hp).squeeze(1), a                       # Eq. 11

    def step(self, y_prev, hk, hp, Uhp, mask, hs, fuse_now, src_ext=None, n_ext=0, cov=None):
        """Un pas de décodage. Sans copie : renvoie des logits sur V.
        Avec copie : renvoie des log-probabilités sur le vocabulaire étendu V + n_ext."""
        h_in = torch.tanh(self.fuse(torch.cat([hk, hs], -1))) if fuse_now else hk  # Eq. 14
        Cv, a = self._attend(h_in, hp, Uhp, mask, cov)
        y_in = y_prev.masked_fill(y_prev >= self.V, 1)          # mot copié → <unk> en entrée
        e = self.drop(self.emb(y_in))
        hk = self.dec_cell(e, h_in)
        logits = self.W_z(self.drop(torch.cat([hk, Cv], -1)))                    # Eq. 15
        if not self.copy:
            return logits, hk, a
        p_gen = torch.sigmoid(self.w_gen(torch.cat([hk, Cv, e], -1)).float())      # (B, 1)
        dist = p_gen * torch.softmax(logits.float(), -1)
        if n_ext:
            dist = torch.cat([dist, dist.new_zeros(dist.size(0), n_ext)], -1)
        dist = dist.scatter_add(1, src_ext, (1 - p_gen) * a.float())
        return torch.log(dist + 1e-10), hk, a

    def forward(self, src, tgt_in, src_ext=None, n_ext: int = 0):
        mask = src != 0
        x, hp, Ci, hk = self.encode_primary(src, mask)
        Uhp = self.U_a(hp)
        Co = hk.new_zeros(hk.shape)
        cand = self.secondary_candidates(x, mask)
        hs, _ = self.encode_secondary(cand, hp, mask, Ci, Co)
        if self.copy and src_ext is None:
            src_ext = src
        logits, states = [], []
        cov = torch.zeros(src.shape, device=src.device) if self.coverage else None
        cov_loss = torch.zeros(src.size(0), device=src.device)
        for i in range(tgt_in.size(1)):
            fuse_now = i % self.every == 0
            if fuse_now and states:
                Co = torch.tanh(self.W_r(torch.stack(states, 1).mean(1)))         # Eq. 13
                hs, _ = self.encode_secondary(cand, hp, mask, Ci, Co)
            lg, hk, a = self.step(tgt_in[:, i], hk, hp, Uhp, mask, hs, fuse_now, src_ext, n_ext, cov)
            if self.coverage:
                live = (tgt_in[:, i] != 0).float()
                cov_loss = cov_loss + torch.minimum(a.float(), cov).sum(-1) * live
                cov = cov + a.float()
            logits.append(lg)
            states.append(hk)
        if self.coverage:
            n = (tgt_in != 0).float().sum(1).clamp(min=1)
            return torch.stack(logits, 1), cov_loss / n          # perte de couverture par exemple
        return torch.stack(logits, 1)

    # ---------------------------------------------------------- beam search
    @torch.no_grad()
    def beam_search(self, src_ids: list[int], beam: int = 4, max_len: int = 60, min_len: int = 12,
                    device="cpu", block_ngram: int = 3, src_ext_ids: list[int] | None = None,
                    n_ext: int = 0, len_pen: float = 0.8):
        src = torch.tensor([src_ids], device=device)
        mask = src != 0
        x, hp, Ci, hk = self.encode_primary(src, mask)
        Uhp = self.U_a(hp)
        Co = hk.new_zeros(hk.shape)
        cand = self.secondary_candidates(x, mask)
        hs, mu0 = self.encode_secondary(cand, hp, mask, Ci, Co)
        src_ext = torch.tensor([src_ext_ids or src_ids], device=device)
        rep = lambda t: t.expand(beam, *t.shape[1:]).contiguous()
        cand, hp, Uhp, mask, Ci, hk, hs, src_ext = map(rep, (cand, hp, Uhp, mask, Ci, hk, hs, src_ext))
        seqs = [[2] for _ in range(beam)]
        attn = [[] for _ in range(beam)]
        scores = torch.zeros(beam, device=device)
        scores[1:] = -1e9                                         # 1 seul faisceau au départ
        states = torch.zeros(beam, 0, self.H, device=device)
        cov = torch.zeros(beam, src.size(1), device=device) if self.coverage else None
        finished = []
        for i in range(max_len):
            fuse_now = i % self.every == 0
            if fuse_now and states.size(1):
                Co = torch.tanh(self.W_r(states.mean(1)))
                hs, _ = self.encode_secondary(cand, hp, mask, Ci, Co)
            y = torch.tensor([s[-1] for s in seqs], device=device)
            lg, hk_new, a = self.step(y, hk, hp, Uhp, mask, hs, fuse_now, src_ext, n_ext, cov)
            lp = (lg if self.copy else F.log_softmax(lg, -1)).float().clone()
            lp[:, 0] = lp[:, 2] = -1e9
            if self.copy:
                lp[:, 1] = -1e9                                   # la copie remplace <unk>
            if i < min_len:
                lp[:, 3] = -1e9
            for b in range(beam):                                 # anti-répétition
                s = seqs[b]
                if len(s) >= 1:
                    lp[b, s[-1]] = -1e9
                if block_ngram and len(s) >= block_ngram:
                    prefix = tuple(s[-(block_ngram - 1):])
                    for k in range(1, len(s) - block_ngram + 1):
                        if tuple(s[k:k + block_ngram - 1]) == prefix:
                            lp[b, s[k + block_ngram - 1]] = -1e9
            flat = (scores.unsqueeze(1) + lp).view(-1)
            top = torch.topk(flat, beam * 2)
            new_seqs, new_attn, new_scores, keep = [], [], [], []
            for sc, idx in zip(top.values.tolist(), top.indices.tolist()):
                b, w = divmod(idx, lp.size(1))
                if w == 3:
                    finished.append((sc / (len(seqs[b]) ** len_pen), seqs[b][1:], attn[b]))
                    continue
                new_seqs.append(seqs[b] + [w])
                new_attn.append(attn[b] + [a[b].float().cpu().numpy()])
                new_scores.append(sc)
                keep.append(b)
                if len(new_seqs) == beam:
                    break
            if len(finished) >= beam:
                break
            kb = torch.tensor(keep, device=device)
            seqs, attn = new_seqs, new_attn
            scores = torch.tensor(new_scores, device=device)
            hk, hs = hk_new[kb], hs[kb]
            if cov is not None:
                cov = (cov + a.float())[kb]
            states = torch.cat([states[kb], hk.unsqueeze(1)], 1)
        if not finished:
            finished = [(scores[b].item() / len(seqs[b]) ** len_pen, seqs[b][1:], attn[b])
                        for b in range(len(seqs))]
        best = max(finished, key=lambda f: f[0])
        return best[1], np.array(best[2]) if best[2] else np.zeros((0, len(src_ids))), \
            mu0[0].float().cpu().numpy()


# ---------------------------------------------------------------- entraînement
def _pad(seqs, device):
    L = max(len(s) for s in seqs)
    t = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, :len(s)] = torch.tensor(s)
    return t.to(device)


def make_example(vocab, src_toks: list[str], tgt_toks: list[str], max_tgt: int):
    """(src_ids, tgt_ids, src_ext, tgt_ext, n_oov) — vocabulaire étendu pour la copie :
    chaque mot hors vocabulaire de l'article reçoit un identifiant temporaire V + k."""
    V = len(vocab)
    oov: list[str] = []
    src_ext = []
    for t in src_toks:
        i = vocab.stoi.get(t)
        if i is None:
            if t not in oov:
                oov.append(t)
            i = V + oov.index(t)
        src_ext.append(i)
    tgt_toks = tgt_toks[:max_tgt]
    tgt_ext = [vocab.stoi.get(t, V + oov.index(t) if t in oov else 1) for t in tgt_toks]
    return (vocab.encode(src_toks), vocab.encode(tgt_toks), src_ext, tgt_ext, len(oov))


def _batch_tensors(b, device, copy: bool):
    src = _pad([p[0] for p in b], device)
    tgt = [list(p[3] if copy else p[1]) for p in b]
    tin = _pad([[2] + t for t in tgt], device)
    tout = _pad([t + [3] for t in tgt], device)
    if not copy:
        return src, tin, tout, None, 0
    return src, tin, tout, _pad([p[2] for p in b], device), max(p[4] for p in b)


def _loss(out, tout, copy: bool):
    out = out.float()
    if copy:
        return F.nll_loss(out.reshape(-1, out.size(-1)), tout.reshape(-1), ignore_index=0)
    return F.cross_entropy(out.reshape(-1, out.size(-1)), tout.reshape(-1), ignore_index=0)


def train_abstractive(pairs: list[tuple], V: int, cfg, log=print, device: str | None = None,
                      ckpt=None, init_state: dict | None = None):
    """Entraîne le bi-encodeur. ``pairs`` : sorties de ``make_example``.

    v2 : jeu de validation, meilleur modèle conservé, LR divisé par 2 en cas de plateau,
    arrêt anticipé, checkpoint à chaque époque (reprise), 2 GPU (DataParallel), précision mixte.
    """
    from . import budget
    device = device or cfg.device
    copy = getattr(cfg, "abs_copy", False)
    torch.manual_seed(cfg.seed)
    coverage = getattr(cfg, "abs_coverage", False)
    lam = getattr(cfg, "cov_lambda", 1.0)
    model = BiEncoderSummarizer(V, cfg.abs_emb_dim, cfg.abs_hidden, cfg.secondary_every,
                                cfg.abs_init, copy=copy, dropout=getattr(cfg, "abs_dropout", 0.0),
                                coverage=coverage).to(device)
    if init_state is not None and not (ckpt is not None and ckpt.exists()):
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        log(f"[bi-encodeur] départ depuis le modèle précédent (nouveaux paramètres : {missing or 'aucun'})")
    if cfg.abs_optim == "adagrad":
        opt = torch.optim.Adagrad(model.parameters(), lr=cfg.abs_lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.abs_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    cuda = str(device).startswith("cuda")
    use_amp = cuda and getattr(cfg, "amp", False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(cfg.seed)
    pairs = list(pairs)
    rng.shuffle(pairs)
    n_val = min(4000, int(len(pairs) * getattr(cfg, "abs_val_frac", 0.0))) if len(pairs) >= 200 else 0
    val, train = pairs[:n_val], pairs[n_val:]
    history, start_ep, best_val, bad, ep_time, best_state = [], 0, float("inf"), 0, 0.0, None
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        history, start_ep, best_val, bad = st["history"], st["epoch"], st["best_val"], st["bad"]
        ep_time, best_state = st.get("ep_time", 0.0), st.get("best_state")
        log(f"[bi-encodeur] reprise à l'époque {start_ep + 1}/{cfg.abs_epochs}")
    net = model
    if cuda and getattr(cfg, "multi_gpu", False) and torch.cuda.device_count() >= 2:
        net = nn.DataParallel(model)
        log(f"[bi-encodeur] DataParallel sur {torch.cuda.device_count()} GPU")
    log(f"[bi-encodeur] {len(train)} paires d'entraînement, {len(val)} de validation, "
        f"copie={'oui' if copy else 'non'}, coverage={'oui' if coverage else 'non'}, "
        f"dropout={getattr(cfg, 'abs_dropout', 0.0)}, précision mixte={'oui' if use_amp else 'non'}")
    for ep in range(start_ep, cfg.abs_epochs):
        if bad >= getattr(cfg, "abs_patience", 10 ** 9):
            log(f"[bi-encodeur] arrêt anticipé : pas d'amélioration depuis {bad} époques")
            break
        if ep_time:
            budget.check(ep_time, f"l'époque {ep + 1} du bi-encodeur")
        random.Random(cfg.seed + ep).shuffle(train)
        t0, tot, nb = time.time(), 0.0, 0
        model.train()
        for i in range(0, len(train), cfg.abs_batch):
            src, tin, tout, src_ext, n_ext = _batch_tensors(train[i:i + cfg.abs_batch], device, copy)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = net(src, tin, src_ext, n_ext) if copy else net(src, tin)
            if coverage:
                out, cl = out
                loss = _loss(out, tout, copy) + lam * cl.float().mean()
            else:
                loss = _loss(out, tout, copy)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        tr = tot / max(nb, 1)
        vl = tr
        if val:
            model.eval()
            vt, vn = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(val), cfg.abs_batch):
                    src, tin, tout, src_ext, n_ext = _batch_tensors(val[i:i + cfg.abs_batch], device, copy)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = net(src, tin, src_ext, n_ext) if copy else net(src, tin)
                    if coverage:
                        out = out[0]
                    vt += _loss(out, tout, copy).item()      # sélection sur la seule vraisemblance
                    vn += 1
            vl = vt / max(vn, 1)
        sched.step(vl)
        if vl < best_val - 1e-4:
            best_val, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        history.append(tr)
        ep_time = time.time() - t0
        log(f"[bi-encodeur] époque {ep + 1}/{cfg.abs_epochs} CE={tr:.3f} ppl={np.exp(tr):.1f}"
            + (f" | val CE={vl:.3f} ppl={np.exp(vl):.1f}" if val else "")
            + f" lr={opt.param_groups[0]['lr']:.1e} ({ep_time:.0f}s)")
        if ckpt is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": ep + 1, "history": history,
                        "best_val": best_val, "bad": bad, "ep_time": ep_time,
                        "best_state": best_state}, ckpt)
    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"[bi-encodeur] meilleur modèle conservé (val CE={best_val:.3f})")
    model.eval()
    return model, history


# ------------------------------------------------- génération + provenance
def summarize(model, vocab, src_tokens: list[str], src_sent_ids: list[int], source_vocab: set,
              cfg, device="cpu") -> dict:
    """Génère le résumé abstractif + provenance + fidélité (valeur ajoutée D)."""
    src_tokens = src_tokens[:cfg.abs_max_src] or ["<unk>"]
    ids, _, src_ext, _, n_oov = make_example(vocab, src_tokens, [], 0)
    oov = []
    for t in src_tokens:
        if t not in vocab.stoi and t not in oov:
            oov.append(t)
    out_ids, attn, mu = model.beam_search(ids, cfg.beam_size, cfg.abs_max_tgt,
                                          min_len=getattr(cfg, "abs_min_tgt", 12), device=device,
                                          src_ext_ids=src_ext, n_ext=n_oov,
                                          len_pen=getattr(cfg, "lp_alpha", 0.8))
    V = len(vocab)
    words, prov, support = [], [], []
    src_stems = {_stemmer.stem(w) for w in source_vocab}
    for k, wid in enumerate(out_ids):
        a = attn[k] if k < len(attn) else np.zeros(len(ids))
        j = int(np.argmax(a)) if len(a) else 0
        if wid >= V:
            w = oov[wid - V]                                  # mot recopié de l'article
        else:
            w = vocab.itos[wid] if wid > 3 else (src_tokens[j] if wid == 1 else "")
        if not w:
            continue
        words.append(w)
        prov.append(int(src_sent_ids[j]) if j < len(src_sent_ids) else -1)
        content = w not in STOPWORDS and w.isalpha()
        ok = (not content) or w in source_vocab or _stemmer.stem(w) in src_stems
        support.append(bool(ok))
    content_mask = [w not in STOPWORDS and w.isalpha() for w in words]
    n_content = sum(content_mask)
    faithful = sum(s for s, c in zip(support, content_mask) if c) / max(n_content, 1)
    return {"text": " ".join(words), "tokens": words, "provenance": prov, "supported": support,
            "faithfulness": float(faithful), "attention": attn, "importance_mu": mu,
            "src_tokens": src_tokens}
