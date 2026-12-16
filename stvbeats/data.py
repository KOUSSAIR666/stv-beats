"""ÉTAPE 0 — Choix et chargement des données.

Pourquoi CNN/Daily Mail ?
-------------------------
* C'est le corpus d'entraînement de l'article (§5.1, Table 1) : articles de presse
  multi-phrases accompagnés de « highlights » rédigés par des journalistes, qui
  servent de résumé de référence (gold standard) pour ROUGE.
* Texte brut (raw text, Chap. 1) : données non structurées, en anglais, domaine news.
* Taille : 287k articles d'entraînement → on peut en échantillonner une partie.
* Accès libre via Hugging Face (``abisee/cnn_dailymail``, version 3.0.0, non anonymisée).

DUC-2002 / DUC-2004 sont utilisés par l'article pour le test, mais ils sont distribués
par le NIST sous accord de licence : ils ne sont pas téléchargeables automatiquement.
``load_duc()`` permet de les brancher si vous les avez obtenus.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import Config, ROOT

SAMPLE_FILE = ROOT / "data" / "sample_articles.json"

DATA_CHOICE = {
    "corpus": "CNN / Daily Mail (v3.0.0)",
    "type": "Texte brut non structuré (articles de presse en anglais)",
    "tâche NLP": "Résumé automatique (extractif + abstractif) — Chap. 1",
    "entrée": "article (≈ 700-800 mots, ≈ 30 phrases)",
    "sortie de référence": "highlights (3-4 phrases ≈ 55 mots) → gold summary pour ROUGE",
    "justification": [
        "corpus d'entraînement utilisé par l'article STV-BEATS (§5.1)",
        "grand volume → nécessaire pour apprendre skip-thought + bi-encodeur",
        "résumés humains disponibles → évaluation ROUGE-1/2/L possible",
        "accès libre (DUC-2002/2004 nécessitent une licence NIST)",
    ],
}


def _stream_cnn_dm(split: str, n: int, cfg: Config, skip: int = 0) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset, cfg.dataset_version, split=split, streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < skip:
            continue
        out.append({"id": ex["id"], "article": ex["article"], "summary": ex["highlights"]})
        if len(out) >= n:
            break
    return out


def _sample_cnn_dm(split: str, n: int, cfg: Config) -> list[dict]:
    """Échantillon ALÉATOIRE (graine fixe) sur tout le split.

    Le jeu Hugging Face est ordonné : tous les articles CNN d'abord, puis Daily Mail. Prendre
    les n premiers donne donc un corpus 100 % CNN (c'était le cas de notre modèle 20k), alors
    que le jeu de test standard est à ~90 % Daily Mail. Ici on mélange tout le split."""
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset, cfg.dataset_version, split=split)
    ds = ds.shuffle(seed=cfg.seed).select(range(min(n, len(ds))))
    return [{"id": ex["id"], "article": ex["article"], "summary": ex["highlights"]} for ex in ds]


def load_cnn_dm(cfg: Config, use_cache: bool = True, with_val: bool = False):
    """Charge ``n_train`` articles d'entraînement et ``n_test`` articles de test
    (+ ``n_val_tune`` articles de validation si ``with_val``).

    v2 (``random_sample``) : échantillon aléatoire mélangeant CNN et Daily Mail.
    Les données sont mises en cache dans ``data/`` (JSON) pour les exécutions suivantes.
    En l'absence de réseau, bascule sur ``data/sample_articles.json``.
    """
    cfg.ensure_dirs()
    mix = getattr(cfg, "random_sample", False)
    cache = cfg.data_dir / f"cnndm_{cfg.n_train}_{cfg.n_test}{'_mix' if mix else ''}.json"
    if use_cache and cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if not with_val or "val" in d:
            return (d["train"], d["test"], d.get("val", [])) if with_val else (d["train"], d["test"])
    try:
        get = _sample_cnn_dm if mix else _stream_cnn_dm
        train = get("train", cfg.n_train, cfg)
        test = get("test", cfg.n_test, cfg)
        val = get("validation", getattr(cfg, "n_val_tune", 0), cfg) \
            if getattr(cfg, "n_val_tune", 0) else []
        cache.write_text(json.dumps({"train": train, "test": test, "val": val}), encoding="utf-8")
        return (train, test, val) if with_val else (train, test)
    except Exception as e:  # pas de réseau → corpus d'exemple local
        print(f"[data] CNN/DM indisponible ({e!r}) → utilisation de {SAMPLE_FILE.name}")
        samples = load_samples()
        random.Random(cfg.seed).shuffle(samples)
        k = max(1, len(samples) // 5)
        return (samples[k:], samples[:k], samples[:k]) if with_val else (samples[k:], samples[:k])


def load_samples() -> list[dict]:
    return json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))


def load_duc(folder: str | Path) -> list[dict]:
    """Charge un dossier DUC converti en JSON-lines ``{"article":..., "summary":...}``."""
    out = []
    for f in sorted(Path(folder).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def corpus_statistics(docs: Iterable[dict]) -> dict:
    """Analyse exploratoire (EDA) : tailles, compression, distribution."""
    from nltk.tokenize import sent_tokenize

    aw, sw, an, sn = [], [], [], []
    for d in docs:
        aw.append(len(d["article"].split()))
        sw.append(len(d["summary"].split()))
        an.append(len(sent_tokenize(d["article"])))
        sn.append(len(sent_tokenize(d["summary"])))
    aw, sw, an, sn = map(np.array, (aw, sw, an, sn))
    return {
        "n_docs": int(len(aw)),
        "article_words_mean": float(aw.mean()),
        "article_words_median": float(np.median(aw)),
        "article_sents_mean": float(an.mean()),
        "summary_words_mean": float(sw.mean()),
        "summary_sents_mean": float(sn.mean()),
        "compression_ratio": float((sw / np.maximum(aw, 1)).mean()),
        "_article_words": aw.tolist(),
        "_summary_words": sw.tolist(),
    }
