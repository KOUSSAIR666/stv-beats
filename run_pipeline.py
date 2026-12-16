"""STV-BEATS — point d'entrée.

    python run_pipeline.py train      # télécharge CNN/DM, entraîne tout, sauvegarde models/
    python run_pipeline.py evaluate   # ROUGE sur le jeu de test → outputs/metrics.json
    python run_pipeline.py report     # rapport visuel pas-à-pas → outputs/report.html
    python run_pipeline.py all        # les trois
Options : --quick (démo ~2 min) | --paper (hyper-paramètres de l'article, GPU requis)
          --kaggle (100 000 articles, 2 GPU, budget 11 h, reprise automatique)
"""
import argparse
import json
import sys
import time

from stvbeats.config import Config
from stvbeats.data import load_cnn_dm

# Windows : une console en cp1252 ne sait pas écrire « → », « δ », « ★ » → pas de plantage
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "evaluate", "report", "all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--kaggle", action="store_true", help="profil Kaggle (2 × T4, 12 h)")
    ap.add_argument("--v3", action="store_true", help="profil v3 : 249 337 articles, dropout, coverage")
    ap.add_argument("--init-from", help="dossier models/ d'un modèle existant à prolonger (v2 → v3)")
    ap.add_argument("--time-budget", type=float, help="heures max avant arrêt propre (reprise ensuite)")
    ap.add_argument("--demo", type=int, default=0, help="index de l'article de test du rapport")
    ap.add_argument("--n-train", type=int, help="nombre d'articles d'entraînement")
    ap.add_argument("--n-test", type=int, help="nombre d'articles de test")
    ap.add_argument("--stv-epochs", type=int)
    ap.add_argument("--ae-epochs", type=int)
    ap.add_argument("--abs-epochs", type=int)
    ap.add_argument("--workdir", help="dossier racine pour data/ models/ outputs/ (ex. Google Drive)")
    a = ap.parse_args()
    cfg = (Config.quick() if a.quick else Config.paper() if a.paper
           else Config.v3() if a.v3 else Config.kaggle() if a.kaggle else Config())
    if a.time_budget is not None:
        cfg.time_budget_h = a.time_budget
    for k in ("n_train", "n_test", "stv_epochs", "ae_epochs", "abs_epochs"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    if a.workdir:
        from pathlib import Path
        w = Path(a.workdir)
        cfg.data_dir, cfg.model_dir, cfg.out_dir = w / "data", w / "models", w / "outputs"
    cfg.ensure_dirs()
    log = lambda m: print(m, flush=True)
    log(f"device={cfg.device}  n_train={cfg.n_train}  n_test={cfg.n_test}")
    train, test, val = load_cnn_dm(cfg, with_val=True)
    log(f"[0] données : {len(train)} train / {len(val)} validation / {len(test)} test")
    from stvbeats.pipeline import STVBeats
    from stvbeats import budget
    budget.start(cfg.time_budget_h)
    if a.stage in ("train", "all"):
        try:
            if a.init_from:
                model = STVBeats.extend_from(a.init_from, cfg, train, log)
            else:
                model = STVBeats(cfg).fit(train, log)
        except budget.BudgetExceeded as e:
            log(f"[pause] {e}")
            log("[pause] checkpoints sauvegardés dans " + str(cfg.model_dir) +
                " : relancez la même commande pour reprendre.")
            (cfg.out_dir / "STATUS.txt").write_text("INTERROMPU — relancer pour reprendre\n", encoding="utf-8")
            return 0
        if val:
            tuned = model.tune_skipflow(val, log)
            tuned["decodage"] = model.tune_decoding(val, log)
            (cfg.out_dir / "tuning.json").write_text(json.dumps(tuned, indent=1), encoding="utf-8")
        model.save()
        cfg = model.cfg
        (cfg.out_dir / "STATUS.txt").write_text("ENTRAÎNEMENT TERMINÉ\n", encoding="utf-8")
    model = STVBeats.load(cfg)
    if a.stage in ("evaluate", "all"):
        t0 = time.time()
        res = model.evaluate(test, log)
        res["seconds"] = time.time() - t0
        (cfg.out_dir / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        for k, v in res["rouge"].items():
            log(f"  {k:45s} R1={v['rouge-1']:.2f} R2={v['rouge-2']:.2f} RL={v['rouge-l']:.2f}")
        for k, v in res.get("rouge_officiel", {}).items():
            log(f"  [officiel] {k:34s} R1={v['rouge-1']:.2f} R2={v['rouge-2']:.2f} RLsum={v['rouge-lsum']:.2f}")
        log(json.dumps(res["diagnostics"], indent=1))
    if a.stage in ("report", "all"):
        from stvbeats.report import build_report
        path = build_report(model, train, test, a.demo, log)
        log(f"[rapport] {path}")


if __name__ == "__main__":
    sys.exit(main())
