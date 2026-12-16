"""ÉTAPE 4 — Autoencodeur profond LSTM (article §4.2.2, Eq. 1-2).

Entrée  : la séquence des skip-thought vectors d'un document  x = (v_1, …, v_n), v ∈ R^4800
Encodeur: LSTM → dernier état → z = r(W h + s)        (bottleneck, Eq. 1)
Décodeur: z répété n fois → LSTM → y_t = r(W' h'_t + s') (reconstruction, Eq. 2)
Perte   : MSE(y, x)  (rétro-propagation entre la sortie y et l'entrée x)

Le bottleneck D = z(document) est la « représentation intermédiaire » sur laquelle sont
calculés les scores de pertinence et de nouveauté.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, bottleneck: int, pool: str = "last"):
        super().__init__()
        # pool="last" : dernier état (article) ; "mean" : moyenne des états de toutes les phrases.
        # Le dernier état d'un LSTM retient surtout la FIN du document (biais de récence observé) ;
        # la moyenne donne le même poids à chaque phrase.
        self.pool = pool
        self.enc = nn.LSTM(in_dim, hidden, batch_first=True)
        self.to_z = nn.Linear(hidden, bottleneck)
        self.dec = nn.LSTM(bottleneck, hidden, batch_first=True)
        self.out = nn.Linear(hidden, in_dim)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """x : (B, n, d). Avec ``lengths``, séquences de longueurs variables (padding)."""
        if self.pool == "mean":
            T = x.size(1)
            if lengths is None:
                lengths = torch.full((x.size(0),), T, dtype=torch.long)
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                       enforce_sorted=False)
            out, _ = self.enc(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
            m = (torch.arange(T, device=x.device)[None, :] < lengths.to(x.device)[:, None]).float()
            h = (out * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            return torch.tanh(self.to_z(h))
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                  enforce_sorted=False)
        _, (h, _) = self.enc(x)
        return torch.tanh(self.to_z(h[-1]))                    # z = r(Wx + s)

    def forward(self, x, lengths=None):
        z = self.encode(x, lengths)
        rep = z.unsqueeze(1).expand(-1, x.size(1), -1)
        h, _ = self.dec(rep)
        return self.out(h), z                                  # y = g(θ', z)


def train_autoencoder(doc_vectors: list[np.ndarray], cfg, log=print, batch: int = 32):
    torch.manual_seed(cfg.seed)
    d = doc_vectors[0].shape[1]
    model = LSTMAutoencoder(d, cfg.ae_hidden, cfg.ae_bottleneck,
                           getattr(cfg, "ae_pool", "last")).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ae_lr)
    rng = random.Random(cfg.seed)
    # documents complets + versions « une phrase retirée » (comme à l'inférence)
    samples = []
    for v in doc_vectors:
        samples.append(v)
        if len(v) > 2:
            samples.append(np.delete(v, rng.randrange(len(v)), axis=0))
    history = []
    for ep in range(cfg.ae_epochs):
        rng.shuffle(samples)
        tot, nb = 0.0, 0
        for i in range(0, len(samples), batch):
            b = samples[i:i + batch]
            L = max(len(x) for x in b)
            xt = torch.zeros(len(b), L, d)
            for j, x in enumerate(b):
                xt[j, :len(x)] = torch.from_numpy(np.asarray(x, dtype=np.float32))
            lens = torch.tensor([len(x) for x in b])
            xt = xt.to(cfg.device)
            mask = (torch.arange(L)[None, :] < lens[:, None]).to(cfg.device).unsqueeze(-1).float()
            y, _ = model(xt, lens)
            loss = (((y - xt) ** 2) * mask).sum() / (mask.sum() * d)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        history.append(tot / max(nb, 1))
        if ep % max(1, cfg.ae_epochs // 5) == 0 or ep == cfg.ae_epochs - 1:
            log(f"[autoencodeur] époque {ep + 1}/{cfg.ae_epochs} MSE={history[-1]:.5f}")
    model.eval()
    return model, history


@torch.no_grad()
def bottlenecks(model: LSTMAutoencoder, vecs: np.ndarray, device: str):
    """D (document entier), D'_i (document sans la phrase i) et z_i (phrase seule)."""
    x = torch.tensor(vecs, dtype=torch.float32, device=device)
    D = model.encode(x.unsqueeze(0))[0]
    n = len(vecs)
    if n > 1:
        idx = [[j for j in range(n) if j != i] for i in range(n)]
        Dp = model.encode(torch.stack([x[ii] for ii in idx]))
    else:
        Dp = D.unsqueeze(0)
    Zi = model.encode(x.unsqueeze(1))                           # chaque phrase seule
    return D.cpu().numpy(), Dp.cpu().numpy(), Zi.cpu().numpy()
