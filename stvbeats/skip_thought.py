"""ÉTAPE 3 — Skip-Thought Vectors (Kiros et al., 2015 ; article §4.2.1, Fig. 2).

Encodeur GRU d'une phrase s_i  →  vecteur de pensée h_i
Deux décodeurs GRU conditionnés sur h_i :
    décodeur « prev » reconstruit s_{i-1}
    décodeur « next » reconstruit s_{i+1}
Perte = CE(s_{i-1} | h_i) + CE(s_{i+1} | h_i)        (≈ skip-gram au niveau phrase)

Deux modèles comme dans l'article :
    uni-skip : GRU unidirectionnel                (article 2400 dims)
    bi-skip  : GRU bidirectionnel, concat fwd/bwd  (article 2 × 1200 dims)
    combine-skip = [uni ; bi]                      (article 4800 dims)

Initialisation : matrices récurrentes orthogonales, autres poids U[-0.1, 0.1] ;
optimiseur Adam ; gradient clipping à 10 ; batch 128 (identique à l'article).

Expansion du vocabulaire : régression linéaire  W2V_CBOW → espace d'embedding du RNN,
apprise sur les mots communs, puis appliquée aux mots hors vocabulaire (§4.2.1).

NB : les décodeurs sont jetés par l'article après l'entraînement. Le module
``skipflow`` (valeur ajoutée) les réutilise comme oracle de cohérence narrative.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from .representations import Vocab


def _init_weights(module: nn.Module):
    for name, p in module.named_parameters():
        if "weight_hh" in name:
            for i in range(0, p.shape[0], p.shape[1]):
                nn.init.orthogonal_(p.data[i:i + p.shape[1]])
        elif p.dim() > 1 or "weight" in name:
            nn.init.uniform_(p, -0.1, 0.1)
        else:
            nn.init.zeros_(p)


class SkipThought(nn.Module):
    def __init__(self, vocab_size: int, emb: int, hid: int, bidirectional: bool):
        super().__init__()
        self.bidirectional = bidirectional
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=bidirectional)
        self.out_dim = hid * (2 if bidirectional else 1)
        self.dec_prev = nn.GRU(emb + self.out_dim, self.out_dim, batch_first=True)
        self.dec_next = nn.GRU(emb + self.out_dim, self.out_dim, batch_first=True)
        self.proj = nn.Linear(self.out_dim, vocab_size)
        _init_weights(self)

    # ----------------------------------------------------------------- encodeur
    def encode_embedded(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(x, lengths.clamp(min=1).cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, h = self.enc(packed)
        return torch.cat([h[0], h[1]], dim=-1) if self.bidirectional else h[-1]

    def encode(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.encode_embedded(self.emb(ids), lengths)

    # ---------------------------------------------------------------- décodeurs
    def decode_logits(self, which: str, thought: torch.Tensor, tgt_in: torch.Tensor):
        dec = self.dec_prev if which == "prev" else self.dec_next
        e = self.emb(tgt_in)
        inp = torch.cat([e, thought.unsqueeze(1).expand(-1, e.size(1), -1)], dim=-1)
        out, _ = dec(inp, thought.unsqueeze(0).contiguous())
        return self.proj(out)

    def forward(self, cur, cur_len, prev_in, prev_out, next_in, next_out):
        h = self.encode(cur, cur_len)
        lp = self.decode_logits("prev", h, prev_in)
        ln = self.decode_logits("next", h, next_in)
        loss = F.cross_entropy(lp.reshape(-1, lp.size(-1)), prev_out.reshape(-1), ignore_index=0) \
            + F.cross_entropy(ln.reshape(-1, ln.size(-1)), next_out.reshape(-1), ignore_index=0)
        return loss

    @torch.no_grad()
    def sentence_logprob(self, which: str, thought: torch.Tensor, tgt: torch.Tensor):
        """log P(tgt | thought) moyen par token — utilisé par SkipFlow."""
        bos = torch.full((tgt.size(0), 1), 2, dtype=torch.long, device=tgt.device)
        tgt_in = torch.cat([bos, tgt[:, :-1]], dim=1)
        logits = self.decode_logits(which, thought, tgt_in)
        lp = F.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mask = (tgt != 0).float()
        return (lp * mask).sum(1) / mask.sum(1).clamp(min=1)


# ------------------------------------------------------------------ données
def make_triples(docs, vocab: Vocab, max_len: int):
    triples = []
    for d in docs:
        ids = [vocab.encode(s.model_tokens, max_len=max_len) for s in d.sentences]
        for i in range(1, len(ids) - 1):
            triples.append((ids[i - 1], ids[i], ids[i + 1]))
    return triples


def _pad(seqs, device):
    L = max(len(s) for s in seqs)
    t = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, :len(s)] = torch.tensor(s)
    return t.to(device)


def _batch(triples, device):
    prev, cur, nxt = zip(*triples)
    cur_t = _pad(cur, device)
    cur_len = torch.tensor([len(c) for c in cur])
    prev_in = _pad([[2] + p for p in prev], device)
    prev_out = _pad([p + [3] for p in prev], device)
    next_in = _pad([[2] + n for n in nxt], device)
    next_out = _pad([n + [3] for n in nxt], device)
    return cur_t, cur_len, prev_in, prev_out, next_in, next_out


def train_skip_thought(docs, vocab: Vocab, cfg, bidirectional: bool, log=print,
                       device: str | None = None, triples=None, ckpt=None):
    """Entraîne uni-skip ou bi-skip.

    ``device`` : GPU dédié (ex. « cuda:1 ») pour entraîner uni et bi EN PARALLÈLE sur 2 GPU.
    ``ckpt``   : fichier de reprise, sauvegardé à la fin de chaque époque (Kaggle peut couper).
    """
    from . import budget
    device = device or cfg.device
    torch.manual_seed(cfg.seed)
    hid = cfg.stv_bi_dim if bidirectional else cfg.stv_uni_dim
    model = SkipThought(len(vocab), cfg.stv_emb_dim, hid, bidirectional).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.stv_lr)
    use_amp = str(device).startswith("cuda") and getattr(cfg, "amp", False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    triples = triples if triples is not None else make_triples(docs, vocab, cfg.max_sentence_len)
    history, start_ep, ep_time = [], 0, 0.0
    name = "bi-skip" if bidirectional else "uni-skip"
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        history, start_ep, ep_time = st["history"], st["epoch"], st.get("ep_time", 0.0)
        log(f"[skip-thought:{name}] reprise à l'époque {start_ep + 1}/{cfg.stv_epochs}")
    log(f"[skip-thought:{name}] {len(triples)} triplets (s_i-1, s_i, s_i+1), "
        f"dim={model.out_dim}, device={device}")
    step = len(history) * 50
    for ep in range(start_ep, cfg.stv_epochs):
        if ep_time:
            budget.check(ep_time, f"l'époque {ep + 1} de {name}")
        rng = random.Random(cfg.seed + ep)
        order = list(range(len(triples)))
        rng.shuffle(order)
        # tri approximatif par longueur → batches plus homogènes (plus rapide)
        size = cfg.stv_batch * 50
        batches = []
        for i in range(0, len(order), size):
            ch = sorted(order[i:i + size], key=lambda k: len(triples[k][1]))
            batches += [ch[j:j + cfg.stv_batch] for j in range(0, len(ch), cfg.stv_batch)]
        rng.shuffle(batches)
        t0, run = time.time(), 0.0
        model.train()
        for bidx in batches:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(*_batch([triples[k] for k in bidx], device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.stv_clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
            if step % 50 == 0:
                history.append((step, run / 50))
                run = 0.0
        ep_time = time.time() - t0
        log(f"[skip-thought:{name}] époque {ep + 1}/{cfg.stv_epochs} "
            f"perte={loss.item():.3f} ({ep_time:.0f}s, {len(batches)} batches)")
        if ckpt is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                        "history": history, "ep_time": ep_time}, ckpt)
    model.eval()
    return model, history


def train_uni_bi(docs, vocab: Vocab, cfg, log=print, ckpt_dir=None):
    """uni-skip et bi-skip sont indépendants : avec ≥ 2 GPU on les entraîne en parallèle
    (un modèle par GPU, deux threads — PyTorch libère le GIL pendant les calculs CUDA)."""
    triples = make_triples(docs, vocab, cfg.max_sentence_len)
    ck = (lambda n: ckpt_dir / f"ckpt_{n}.pt") if ckpt_dir is not None else (lambda n: None)
    n_gpu = torch.cuda.device_count() if str(cfg.device).startswith("cuda") else 0
    if cfg.multi_gpu and n_gpu >= 2:
        from concurrent.futures import ThreadPoolExecutor
        log(f"    {n_gpu} GPU : uni-skip sur cuda:0 et bi-skip sur cuda:1 en parallèle")
        with ThreadPoolExecutor(2) as ex:
            fu = ex.submit(train_skip_thought, docs, vocab, cfg, False, log, "cuda:0", triples, ck("uni"))
            fb = ex.submit(train_skip_thought, docs, vocab, cfg, True, log, "cuda:1", triples, ck("bi"))
            uni, hu = fu.result()
            bi, hb = fb.result()
        return uni.to(cfg.device), hu, bi.to(cfg.device), hb
    uni, hu = train_skip_thought(docs, vocab, cfg, False, log, triples=triples, ckpt=ck("uni"))
    bi, hb = train_skip_thought(docs, vocab, cfg, True, log, triples=triples, ckpt=ck("bi"))
    return uni, hu, bi, hb


# ------------------------------------------------ encodeur combiné + expansion
class STVEncoder:
    """combine-skip = [uni-skip ; bi-skip] avec expansion de vocabulaire CBOW."""

    def __init__(self, uni: SkipThought, bi: SkipThought, vocab: Vocab, w2v=None, device="cpu"):
        self.uni, self.bi, self.vocab, self.device = uni, bi, vocab, device
        self.ext_itos = list(vocab.itos)
        self.ext_stoi = dict(vocab.stoi)
        self.ext_emb = {"uni": uni.emb.weight.detach(), "bi": bi.emb.weight.detach()}
        self.expansion_r2 = {}
        if w2v is not None:
            self._expand(w2v)

    def _expand(self, w2v):
        kv = w2v.wv
        common = [w for w in self.vocab.itos[4:] if w in kv]
        oov = [w for w in kv.index_to_key if w not in self.vocab.stoi]
        X = np.stack([kv[w] for w in common])
        Xo = np.stack([kv[w] for w in oov]) if oov else np.zeros((0, X.shape[1]))
        for k, m in (("uni", self.uni), ("bi", self.bi)):
            Y = m.emb.weight.detach().cpu().numpy()[[self.vocab.stoi[w] for w in common]]
            Xb = np.hstack([X, np.ones((len(X), 1))])
            M, *_ = np.linalg.lstsq(Xb, Y, rcond=None)          # W2V → RNN
            pred = Xb @ M
            self.expansion_r2[k] = float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
            mapped = np.hstack([Xo, np.ones((len(Xo), 1))]) @ M
            self.ext_emb[k] = torch.cat([m.emb.weight.detach(),
                                         torch.tensor(mapped, dtype=torch.float32,
                                                      device=m.emb.weight.device)])
        for w in oov:
            self.ext_stoi[w] = len(self.ext_itos)
            self.ext_itos.append(w)
        self.n_expanded = len(oov)

    def ids(self, toks):
        return [self.ext_stoi.get(t, 1) for t in toks] or [1]

    def encode_docs(self, docs_sentences: list[list[list[str]]], batch: int = 1024,
                    dtype=np.float16) -> list[np.ndarray]:
        """Encode les phrases de nombreux documents par gros lots, puis redécoupe par document."""
        flat = [s for d in docs_sentences for s in d]
        out, k = [], 0
        for i in range(0, len(flat), batch * 16):
            out.append(self.encode(flat[i:i + batch * 16], batch).astype(dtype))
        allv = np.concatenate(out) if out else np.zeros((0, self.dim), dtype)
        res = []
        for d in docs_sentences:
            res.append(allv[k:k + len(d)])
            k += len(d)
        return res

    @torch.no_grad()
    def encode(self, sentences: list[list[str]], batch: int = 256) -> np.ndarray:
        outs = []
        for i in range(0, len(sentences), batch):
            chunk = [self.ids(s) for s in sentences[i:i + batch]]
            ids = _pad(chunk, self.device)
            lens = torch.tensor([len(c) for c in chunk])
            parts = []
            for k, m in (("uni", self.uni), ("bi", self.bi)):
                h = m.encode_embedded(F.embedding(ids, self.ext_emb[k]), lens)
                parts.append(F.normalize(h, dim=-1))
            outs.append(torch.cat(parts, -1).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, self.dim))

    @property
    def dim(self):
        return self.uni.out_dim + self.bi.out_dim

    def oov_rate(self, sentences):
        toks = [t for s in sentences for t in s]
        base = sum(t not in self.vocab.stoi for t in toks)
        ext = sum(t not in self.ext_stoi for t in toks)
        n = max(len(toks), 1)
        return base / n, ext / n
