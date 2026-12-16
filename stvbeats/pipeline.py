"""Orchestrateur STV-BEATS : entraînement, inférence tracée pas-à-pas, sauvegarde."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .abstractive import (BiEncoderSummarizer, make_example, summarize as abs_summarize,
                          train_abstractive)
from .autoencoder import LSTMAutoencoder, bottlenecks, train_autoencoder
from .config import LEGACY, V3_TRAIN_KEYS, Config
from .extractive import lead_k, stv_beats_extract
from .preprocessing import Document, normalize_tokens, preprocess, remove_stopwords
from .representations import (Vocab, cosine_matrix, has_cbow, load_cbow, save_cbow, tf_idf,
                              train_cbow_gensim)
from .skip_thought import SkipThought, STVEncoder, train_uni_bi
from .skipflow import lexical_cohesion, skipflow_extract, transition_matrix
from .evaluation import corpus_rouge, official_rouge

from nltk.tokenize import word_tokenize


def summary_tokens(summary: str) -> list[str]:
    return normalize_tokens(word_tokenize(summary.replace("\n", " ")))


def prep(cfg: Config, d: dict, trace=False) -> Document:
    doc = preprocess(d["article"], d.get("summary", ""), cfg.min_sentence_words,
                     cfg.max_sentences, cfg.max_sentence_len, keep_trace=trace,
                     drop_boilerplate=getattr(cfg, "clean_boilerplate", False))
    doc.summary_tokens = summary_tokens(doc.summary)
    return doc


def _prep_one(args):
    cfg, d = args
    return prep(cfg, d)


def prep_many(cfg: Config, raw: list[dict], log=print) -> list[Document]:
    """Pré-traitement sur plusieurs cœurs CPU (Kaggle : 4) — ×3 à ×4 sur 100 000 articles."""
    import os
    n = cfg.n_workers or min(8, os.cpu_count() or 1)
    if n <= 1 or len(raw) < 2000:
        return [prep(cfg, d) for d in raw]
    from multiprocessing import get_context
    log(f"    pré-traitement parallèle sur {n} cœurs …")
    with get_context("spawn").Pool(n) as pool:
        return pool.map(_prep_one, [(cfg, d) for d in raw], chunksize=200)


def tfidf_centroid_rank(doc: Document) -> list[int]:
    """Baseline « cours » : TF-IDF (Chap. 3) + similarité cosinus au centroïde."""
    _, _, _, m = tf_idf([s.paper_tokens or ["_"] for s in doc.sentences])
    c = m.mean(0)
    sims = (m @ c) / (np.linalg.norm(m, axis=1) * np.linalg.norm(c) + 1e-12)
    return list(np.argsort(-sims))


def inference_device(cfg: Config) -> str:
    """Beam search = petits pas séquentiels : sur Apple MPS le CPU est plus rapide, sur CUDA le GPU."""
    return "cpu" if cfg.device == "mps" else cfg.device


class STVBeats:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.history: dict = {}

    @property
    def abs_voc(self) -> Vocab:
        return getattr(self, "abs_vocab", None) or self.vocab

    @property
    def max_src(self) -> int:
        return getattr(self.cfg, "abs_src_v2", 0) or self.cfg.abs_max_src

    # ================================================================ FIT
    def fit(self, train_raw: list[dict], log=print):
        cfg = self.cfg
        cfg.ensure_dirs()
        t0 = time.time()
        log(f"[1] pré-traitement de {len(train_raw)} articles …")
        docs = prep_many(cfg, train_raw, log)
        docs = [d for d in docs if len(d.sentences) >= 3]
        self.vocab = Vocab.from_docs(docs, cfg.vocab_size)
        log(f"    {len(docs)} documents, vocabulaire = {len(self.vocab)} mots")
        # v2 : vocabulaire propre au bi-encodeur (50k, comme l'article) — figé sur disque pour la reprise
        avck = cfg.model_dir / "abs_vocab.json"
        if getattr(cfg, "abs_vocab_size", 0):
            if avck.exists():
                self.abs_vocab = Vocab.from_state(json.loads(avck.read_text(encoding="utf-8")))
            else:
                self.abs_vocab = Vocab.from_docs(docs, cfg.abs_vocab_size)
                avck.write_text(json.dumps(self.abs_vocab.state()), encoding="utf-8")
            log(f"    vocabulaire du bi-encodeur = {len(self.abs_vocab)} mots")

        ck = cfg.model_dir / "stage_skipthought.pt"
        if ck.exists() and has_cbow(cfg.model_dir):
            log(f"[2-3] reprise : skip-thought + CBOW chargés depuis {ck}")
            st = torch.load(ck, map_location="cpu", weights_only=False)
            self.vocab = Vocab.from_state(st["vocab"])
            V = len(self.vocab)
            self.uni = SkipThought(V, cfg.stv_emb_dim, cfg.stv_uni_dim, False)
            self.bi = SkipThought(V, cfg.stv_emb_dim, cfg.stv_bi_dim, True)
            self.uni.load_state_dict(st["uni"]); self.bi.load_state_dict(st["bi"])
            self.uni.to(cfg.device).eval(); self.bi.to(cfg.device).eval()
            self.history.update(st["history"])
            self.w2v = load_cbow(cfg.model_dir)
        else:
            log("[2] Word2Vec CBOW (expansion de vocabulaire) …")
            sents = [s.model_tokens for d in docs for s in d.sentences]
            self.w2v = train_cbow_gensim(sents, cfg.w2v_dim, cfg.w2v_window, cfg.seed)
            log(f"    CBOW : {len(self.w2v.wv)} mots × {cfg.w2v_dim} dims")
            save_cbow(self.w2v, cfg.model_dir)

            log("[3] Skip-thought vectors …")
            # le vocabulaire doit être identique d'une reprise à l'autre
            vck = cfg.model_dir / "vocab.json"
            if vck.exists():
                self.vocab = Vocab.from_state(json.loads(vck.read_text(encoding="utf-8")))
            else:
                vck.write_text(json.dumps(self.vocab.state()), encoding="utf-8")
            self.uni, hu, self.bi, hb = train_uni_bi(docs, self.vocab, cfg, log, cfg.model_dir)
            self.history["uni_skip"], self.history["bi_skip"] = hu, hb
            torch.save({"uni": self.uni.state_dict(), "bi": self.bi.state_dict(),
                        "vocab": self.vocab.state(), "history": dict(self.history)}, ck)
            log(f"    checkpoint → {ck}")
        self.encoder = STVEncoder(self.uni, self.bi, self.vocab, self.w2v, cfg.device)
        log(f"    combine-skip = {self.encoder.dim} dims ; expansion = "
            f"{self.encoder.n_expanded} mots (R² {self.encoder.expansion_r2})")

        log("[4] Autoencodeur LSTM …")
        # float16 : 20 000 documents × 30 phrases × 1024 dims tiennent en ~1,2 Go de RAM
        vecs = self.encoder.encode_docs([[s.model_tokens for s in d.sentences] for d in docs])
        ck_ae = cfg.model_dir / "stage_autoencoder.pt"
        if ck_ae.exists():
            log(f"    reprise : autoencodeur chargé depuis {ck_ae}")
            st = torch.load(ck_ae, map_location="cpu", weights_only=False)
            self.ae = LSTMAutoencoder(self.encoder.dim, cfg.ae_hidden, cfg.ae_bottleneck,
                                      getattr(cfg, "ae_pool", "last"))
            self.ae.load_state_dict(st["ae"]); self.ae.to(cfg.device).eval()
            self.history["autoencoder"] = st["history"]
        else:
            self.ae, self.history["autoencoder"] = train_autoencoder(vecs, cfg, log)
            torch.save({"ae": self.ae.state_dict(), "history": self.history["autoencoder"]}, ck_ae)
            log(f"    checkpoint → {ck_ae}")

        log("[5] Résumés extractifs intermédiaires (entrée du bi-encodeur) …")
        pairs = []
        for d, v in zip(docs, vecs):
            D, Dp, Zi = bottlenecks(self.ae, v.astype(np.float32), cfg.device)
            ex = stv_beats_extract(Zi, D, Dp, [len(s.model_tokens) for s in d.sentences],
                                   cfg.alpha, cfg.beta, cfg.delta, cfg.extract_ratio)
            src = [t for i in ex.selected for t in d.sentences[i].model_tokens][:self.max_src]
            if src and d.summary_tokens:
                pairs.append(make_example(self.abs_voc, src, d.summary_tokens, cfg.abs_max_tgt))
        del vecs

        log(f"[6] Bi-encodeur abstractif sur {len(pairs)} paires …")
        self.abs, self.history["abstractive"] = train_abstractive(
            pairs, len(self.abs_voc), cfg, log, ckpt=cfg.model_dir / "ckpt_abs.pt")
        self.abs_device = inference_device(cfg)
        self.abs.to(self.abs_device)
        log(f"[ok] entraînement terminé en {(time.time() - t0) / 60:.1f} min")
        return self

    # ============================================================ INFERENCE
    def analyze(self, d: dict, trace: bool = False, abstractive: bool = True) -> dict:
        cfg = self.cfg
        doc = prep(cfg, d, trace)
        n = len(doc.sentences)
        out = {"doc": doc}
        if n == 0:
            return out
        lengths = [len(s.model_tokens) for s in doc.sentences]
        vecs = self.encoder.encode([s.model_tokens for s in doc.sentences])
        D, Dp, Zi = bottlenecks(self.ae, vecs, cfg.device)
        T = transition_matrix(self.uni, self.vocab, [s.model_tokens for s in doc.sentences],
                              cfg.device, cfg.max_sentence_len,
                              getattr(cfg, "flow_row_norm", False)) if n > 1 else np.zeros((1, 1))
        out.update(vecs=vecs, D=D, Dp=Dp, Zi=Zi, T=T)
        out["paper"] = stv_beats_extract(Zi, D, Dp, lengths, cfg.alpha, cfg.beta, cfg.delta,
                                         cfg.extract_ratio)
        out["paper_k3"] = stv_beats_extract(Zi, D, Dp, lengths, cfg.alpha, cfg.beta, cfg.delta, k=3)
        pw = getattr(cfg, "pos_weight", 0.0)
        fa = getattr(cfg, "flow_alpha", 0.0) or cfg.alpha
        fb = 1 - fa if getattr(cfg, "flow_alpha", 0.0) else cfg.beta
        out["flow"] = skipflow_extract(Zi, D, Dp, lengths, T, fa, fb, cfg.gamma,
                                       cfg.extract_ratio, pos_weight=pw)
        out["flow_k3"] = skipflow_extract(Zi, D, Dp, lengths, T, fa, fb, cfg.gamma, k=3,
                                          pos_weight=pw)
        # même SkipFlow SANS bonus de position : isole l'apport de la cohérence seule
        out["flow_k3_nopos"] = skipflow_extract(Zi, D, Dp, lengths, T, fa, fb, cfg.gamma, k=3,
                                                pos_weight=0.0)
        out["lead3"] = lead_k(n, 3)
        out["tfidf3"] = sorted(tfidf_centroid_rank(doc)[:3])
        if abstractive:
            source_vocab = {t for s in doc.sentences for t in s.model_tokens}
            for key in ("paper", "flow"):
                sel = out[key].selected
                toks, sids = [], []
                for i in sel:
                    toks += doc.sentences[i].model_tokens
                    sids += [i] * len(doc.sentences[i].model_tokens)
                toks, sids = toks[:self.max_src], sids[:self.max_src]
                out[f"abs_{key}"] = abs_summarize(self.abs, self.abs_voc, toks, sids, source_vocab,
                                                  cfg, self.abs_device)
        return out

    # ============================================================ EXTEND (v3)
    @classmethod
    def extend_from(cls, init_dir, cfg: Config, train_raw: list[dict], log=print, chunk: int = 5000):
        """Prolonge un modèle existant (v2) sur plus d'articles sans tout ré-entraîner.

        skip-thought, CBOW et autoencodeur sont REPRIS tels quels ; les résumés intermédiaires sont
        recalculés sur tous les articles PAR BLOCS (≈ 250 000 articles tiennent en mémoire) ;
        le bi-encodeur repart des poids v2 avec dropout + coverage, checkpoint à chaque époque."""
        from pathlib import Path
        init = Config(device=cfg.device)
        self = cls.load(init, path=Path(init_dir))
        for k in V3_TRAIN_KEYS:                                   # hyper-paramètres v3
            setattr(self.cfg, k, getattr(cfg, k))
        self.cfg.data_dir, self.cfg.model_dir, self.cfg.out_dir = cfg.data_dir, cfg.model_dir, cfg.out_dir
        c = self.cfg
        c.ensure_dirs()
        t0 = time.time()
        log(f"[v3] modèle repris de {init_dir} : skip-thought + autoencodeur conservés")
        pairs = []
        for b in range(0, len(train_raw), chunk):
            docs = [d for d in prep_many(c, train_raw[b:b + chunk], lambda m: None)
                    if len(d.sentences) >= 3]
            vecs = self.encoder.encode_docs([[s.model_tokens for s in d.sentences] for d in docs])
            for d, v in zip(docs, vecs):
                D, Dp, Zi = bottlenecks(self.ae, v.astype(np.float32), c.device)
                ex = stv_beats_extract(Zi, D, Dp, [len(s.model_tokens) for s in d.sentences],
                                       c.alpha, c.beta, c.delta, c.extract_ratio)
                src = [t for i in ex.selected for t in d.sentences[i].model_tokens][:self.max_src]
                if src and d.summary_tokens:
                    e = make_example(self.abs_voc, src, d.summary_tokens, c.abs_max_tgt)
                    pairs.append((np.asarray(e[0], np.int32), np.asarray(e[1], np.int32),
                                  np.asarray(e[2], np.int32), np.asarray(e[3], np.int32), e[4]))
            log(f"    {min(b + chunk, len(train_raw))}/{len(train_raw)} articles → {len(pairs)} paires "
                f"({(time.time() - t0) / 60:.0f} min)")
        init_state = {k: v.detach().cpu() for k, v in self.abs.state_dict().items()}
        log(f"[v3] bi-encodeur sur {len(pairs)} paires (départ : poids v2) …")
        self.abs, h = train_abstractive(pairs, len(self.abs_voc), c, log, ckpt=c.model_dir / "ckpt_abs.pt",
                                        init_state=init_state)
        self.history["abstractive_v3"] = h
        self.abs_device = inference_device(c)
        self.abs.to(self.abs_device)
        log(f"[ok] prolongement terminé en {(time.time() - t0) / 60:.1f} min")
        return self

    def tune_decoding(self, val_raw: list[dict], log=print, n: int = 150) -> dict:
        """v3 : règle la longueur minimale et la pénalité de longueur du beam sur la VALIDATION
        (nos résumés v2 faisaient 36 mots contre 52 pour les références)."""
        from .evaluation import rouge
        cfg = self.cfg
        items = []
        for d in val_raw[:n]:
            r = self.analyze(d, abstractive=False)
            doc = r["doc"]
            if len(doc.sentences) < 3:
                continue
            toks, sids = [], []
            for i in r["flow"].selected:
                toks += doc.sentences[i].model_tokens
                sids += [i] * len(doc.sentences[i].model_tokens)
            items.append((toks[:self.max_src], sids[:self.max_src],
                          {t for s in doc.sentences for t in s.model_tokens}, doc.summary))
        if not items:
            return {}
        old = (cfg.abs_min_tgt, cfg.lp_alpha)
        grid = {}
        for mn in (20, 35, 45):
            for lp in (0.8, 1.0, 1.2, 1.6):
                cfg.abs_min_tgt, cfg.lp_alpha = mn, lp
                sc = [rouge(abs_summarize(self.abs, self.abs_voc, t, si, sv, cfg, self.abs_device)["text"],
                            ref)["rouge-1"][2] for t, si, sv, ref in items]
                grid[(mn, lp)] = 100 * float(np.mean(sc))
        (mn, lp), best = max(grid.items(), key=lambda kv: kv[1])
        cfg.abs_min_tgt, cfg.lp_alpha = mn, lp
        log(f"[réglage décodage] {len(items)} articles de validation → longueur min={mn}, "
            f"pénalité={lp} (ROUGE-1 = {best:.2f} ; avant {grid.get(old, float('nan')):.2f})")
        return {"abs_min_tgt": mn, "lp_alpha": lp, "rouge1_val": best,
                "grid": {f"min={k[0]},lp={k[1]}": v for k, v in grid.items()}}

    def tune_skipflow(self, val_raw: list[dict], log=print) -> dict:
        """v2 : règle γ (cohérence) et le bonus de position de SkipFlow sur des articles de
        VALIDATION (jamais sur le test), en maximisant ROUGE-1 du top-3. Les grandeurs coûteuses
        (Zi, D, D'ᵢ, T) sont calculées une seule fois par article, puis la grille est rapide."""
        from .evaluation import rouge
        feats = []
        for d in val_raw:
            r = self.analyze(d, abstractive=False)
            doc = r["doc"]
            if len(doc.sentences) >= 3:
                feats.append((r, [len(s.model_tokens) for s in doc.sentences], doc))
        if not feats:
            return {}
        cfg, grid = self.cfg, {}
        for al in (0.3, 0.5, 0.7):                       # α pertinence, β = 1 − α nouveauté
            for g in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7):
                for pw in (0.0, 0.15, 0.3, 0.5, 0.8, 1.2, 2.0):
                    sc = []
                    for r, lengths, doc in feats:
                        ex = skipflow_extract(r["Zi"], r["D"], r["Dp"], lengths, r["T"], al,
                                              1 - al, g, k=3, pos_weight=pw)
                        txt = " ".join(doc.sentences[i].text for i in ex.selected)
                        sc.append(rouge(txt, doc.summary)["rouge-1"][2])
                    grid[(al, g, pw)] = 100 * float(np.mean(sc))
        (al, g, pw), best = max(grid.items(), key=lambda kv: kv[1])
        # α/β réglés seulement pour SkipFlow : la variante « article » garde α = β = 0,5
        cfg.flow_alpha, cfg.gamma, cfg.pos_weight = al, g, pw
        log(f"[réglage] {len(feats)} articles de validation → α={al}, γ={g}, bonus position={pw} "
            f"(ROUGE-1 top-3 = {best:.2f})")
        return {"alpha": al, "gamma": g, "pos_weight": pw, "rouge1_val": best,
                "grid": {f"a={k[0]},g={k[1]},pos={k[2]}": v for k, v in grid.items()}}

    def text_of(self, res: dict, key: str) -> str:
        doc = res["doc"]
        v = res[key]
        if isinstance(v, dict):
            return v["text"]
        sel = v.selected if hasattr(v, "selected") else v
        return " ".join(doc.sentences[i].text for i in sel)

    # ============================================================ EVALUATE
    def evaluate(self, test_raw: list[dict], log=print) -> dict:
        systems = {"Lead-3": "lead3", "TF-IDF centroïde (cours)": "tfidf3",
                   "STV-BEATS extractif top-3 (δ=1, article)": "paper_k3",
                   "STV-BEATS + SkipFlow extractif top-3": "flow_k3",
                   "STV-BEATS + SkipFlow sans bonus de position top-3": "flow_k3_nopos",
                   "STV-BEATS intermédiaire 1/3 (article)": "paper",
                   "STV-BEATS + SkipFlow intermédiaire 1/3": "flow",
                   "STV-BEATS abstractif (article)": "abs_paper",
                   "STV-BEATS + SkipFlow abstractif": "abs_flow"}
        pairs = {k: [] for k in systems}
        diag = {"nov_const_paper": [], "nov_const_flow": [], "delta_star": [],
                "cohesion_paper": [], "cohesion_flow": [], "faith_paper": [], "faith_flow": [],
                "len_abs": [], "len_ref": [], "len_inter": [], "len_doc": [],
                "relpos_paper": [], "relpos_flow": []}
        for j, d in enumerate(test_raw):
            r = self.analyze(d)
            doc = r["doc"]
            if len(doc.sentences) < 3:
                continue
            for name, key in systems.items():
                pairs[name].append((self.text_of(r, key), doc.summary))
            toks = [s.model_tokens for s in doc.sentences]
            diag["nov_const_paper"].append(float(np.mean(r["paper"].nov == 1.0)))
            diag["nov_const_flow"].append(float(np.mean(r["flow"].nov == 1.0)))
            diag["delta_star"].append(r["flow"].delta)
            diag["cohesion_paper"].append(lexical_cohesion(toks, r["paper_k3"].selected))
            diag["cohesion_flow"].append(lexical_cohesion(toks, r["flow_k3"].selected))
            diag["faith_paper"].append(r["abs_paper"]["faithfulness"])
            diag["faith_flow"].append(r["abs_flow"]["faithfulness"])
            diag["len_abs"].append(len(r["abs_paper"]["tokens"]))
            diag["len_ref"].append(len(doc.summary_tokens))
            diag["len_inter"].append(sum(len(toks[i]) for i in r["paper"].selected))
            diag["len_doc"].append(doc.n_words)
            n = len(doc.sentences)
            diag["relpos_paper"].append(float(np.mean(r["paper_k3"].selected)) / max(n - 1, 1))
            diag["relpos_flow"].append(float(np.mean(r["flow_k3"].selected)) / max(n - 1, 1))
            if (j + 1) % 20 == 0:
                log(f"    évalué {j + 1}/{len(test_raw)}")
        scores = {name: corpus_rouge(p) for name, p in pairs.items()}
        official = {name: official_rouge(p) for name, p in pairs.items()}
        diag = {k: float(np.mean(v)) for k, v in diag.items() if v}
        res = {"rouge": scores, "diagnostics": diag, "n": len(pairs["Lead-3"])}
        if all(official.values()):
            res["rouge_officiel"] = official
        return res

    # ============================================================ SAVE/LOAD
    def save(self, path=None):
        path = path or self.cfg.model_dir
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"uni": self.uni.state_dict(), "bi": self.bi.state_dict(),
                    "ae": self.ae.state_dict(), "abs": self.abs.state_dict(),
                    "vocab": self.vocab.state(), "abs_vocab": self.abs_voc.state(),
                    "cfg": self.cfg.to_dict(),
                    "history": self.history}, path / "stv_beats.pt")
        save_cbow(self.w2v, path)

    @classmethod
    def load(cls, cfg: Config | None = None, path=None):
        cfg = cfg or Config()
        path = path or cfg.model_dir
        ck = torch.load(path / "stv_beats.pt", map_location="cpu", weights_only=False)
        for k, v in {**LEGACY, **ck["cfg"]}.items():   # ancien modèle → options v2 désactivées
            if k not in ("device", "data_dir", "model_dir", "out_dir", "n_test", "n_train",
                         "multi_gpu", "time_budget_h", "n_workers", "amp") and hasattr(cfg, k):
                setattr(cfg, k, v)
        self = cls(cfg)
        self.history = ck["history"]
        self.vocab = Vocab.from_state(ck["vocab"])
        V = len(self.vocab)
        self.uni = SkipThought(V, cfg.stv_emb_dim, cfg.stv_uni_dim, False)
        self.bi = SkipThought(V, cfg.stv_emb_dim, cfg.stv_bi_dim, True)
        self.uni.load_state_dict(ck["uni"]); self.bi.load_state_dict(ck["bi"])
        self.uni.to(cfg.device).eval(); self.bi.to(cfg.device).eval()
        self.w2v = load_cbow(path)
        self.encoder = STVEncoder(self.uni, self.bi, self.vocab, self.w2v, cfg.device)
        self.ae = LSTMAutoencoder(self.encoder.dim, cfg.ae_hidden, cfg.ae_bottleneck, cfg.ae_pool)
        self.ae.load_state_dict(ck["ae"]); self.ae.to(cfg.device).eval()
        self.abs_device = inference_device(cfg)
        if "abs_vocab" in ck:
            self.abs_vocab = Vocab.from_state(ck["abs_vocab"])
        self.abs = BiEncoderSummarizer(len(self.abs_voc), cfg.abs_emb_dim, cfg.abs_hidden,
                                       cfg.secondary_every, copy=cfg.abs_copy,
                                       dropout=cfg.abs_dropout, coverage=cfg.abs_coverage)
        self.abs.load_state_dict(ck["abs"]); self.abs.to(self.abs_device).eval()
        return self
