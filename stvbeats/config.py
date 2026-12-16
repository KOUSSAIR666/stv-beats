"""Configuration centrale de STV-BEATS.

Deux profils :
  * ``Config()``            -> profil "laptop" (CPU / Apple MPS, quelques minutes)
  * ``Config.paper()``      -> hyper-paramètres exacts de l'article (Tomer & Kumar, 2022)
                               — nécessite un GPU et plusieurs jours d'entraînement.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent


# Valeurs des options v2 pour les modèles entraînés AVANT leur ajout (ex. le modèle 20k livré) :
# un ancien checkpoint sans ces clés est rechargé exactement comme il a été entraîné.
LEGACY = {"clean_boilerplate": False, "ae_pool": "last", "abs_copy": False, "flow_row_norm": False,
          "pos_weight": 0.0, "flow_alpha": 0.0, "abs_src_v2": 0, "abs_vocab_size": 0, "abs_min_tgt": 12,
          "abs_dropout": 0.0, "abs_coverage": False, "lp_alpha": 0.8}
# paramètres d'ENTRAÎNEMENT repris du profil v3 quand on prolonge un modèle existant (--init-from)
V3_TRAIN_KEYS = ("n_train", "n_test", "abs_epochs", "abs_lr", "abs_patience", "abs_batch",
                 "abs_max_tgt", "abs_min_tgt", "abs_dropout", "abs_coverage", "cov_lambda",
                 "lp_alpha", "time_budget_h", "abs_val_frac", "multi_gpu", "amp", "n_workers",
                 "random_sample", "n_val_tune")


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    # ------------------------------------------------------------------ données
    dataset: str = "abisee/cnn_dailymail"     # CNN/Daily Mail (article §5.1)
    dataset_version: str = "3.0.0"
    n_train: int = 20000                      # articles pour l'entraînement
    n_test: int = 600                         # articles pour l'évaluation ROUGE (×2)
    min_sentence_words: int = 5               # §4.1 : phrases < 5 mots supprimées
    max_sentences: int = 40                   # phrases max par document
    max_sentence_len: int = 40                # tokens max par phrase

    # ------------------------------------------------------------- vocabulaire
    vocab_size: int = 20000                   # §4.2.1 : 20 000 mots pour skip-thought
    w2v_dim: int = 100                        # CBOW pour l'expansion du vocabulaire
    w2v_window: int = 5

    # ----------------------------------------------------- skip-thought vectors
    stv_emb_dim: int = 128                    # article: 620
    stv_uni_dim: int = 512                    # article: 2400 (uni-skip)
    stv_bi_dim: int = 256                     # article: 1200 par direction (bi-skip)
    stv_epochs: int = 2
    stv_batch: int = 128                      # article: 128
    stv_lr: float = 1e-3                      # Adam (article)
    stv_clip: float = 10.0                    # gradient clipping à 10 (article)

    # ------------------------------------------------------- LSTM autoencodeur
    ae_hidden: int = 256
    ae_bottleneck: int = 128
    ae_epochs: int = 15
    ae_lr: float = 1e-3

    # ------------------------------------------------------ scoring extractif
    alpha: float = 0.5                        # poids pertinence (Eq. 5)
    beta: float = 0.5                         # poids nouveauté  (Eq. 5)
    delta: float = 1.0                        # seuil de nouveauté de l'article (=1 !)
    extract_ratio: float = 1 / 3              # résumé intermédiaire ≈ 1/3 des mots

    # ---------------------------------------- valeur ajoutée : SkipFlow
    gamma: float = 0.3                        # poids de la cohérence narrative
    delta_auto: bool = True                   # seuil δ* auto-calibré

    # --------------------------------------------- abstractif (bi-encodeur)
    abs_emb_dim: int = 128                    # article: 128
    abs_hidden: int = 256                     # article: 256
    abs_max_src: int = 120                    # article: "token size 120"
    abs_max_tgt: int = 60
    abs_epochs: int = 10
    abs_batch: int = 32
    abs_lr: float = 1e-3                      # article: Adagrad 0.1 (option abs_optim)
    abs_optim: str = "adam"                   # "adam" | "adagrad"
    abs_init: float = 0.05                    # init uniforme [-0.05, 0.05] (article)
    secondary_every: int = 5                  # t : ré-encodage secondaire tous les t pas
    beam_size: int = 4                        # article: beam 4

    # ------------------------------- version améliorée (v2 : Kaggle, 2 GPU, meilleur ROUGE)
    clean_boilerplate: bool = True            # retire « … contributed to this report », etc.
    ae_pool: str = "mean"                     # vecteur du document = moyenne des états (anti-récence)
    abs_copy: bool = True                     # mécanisme de copie (pointer-generator)
    flow_row_norm: bool = True                # SkipFlow : PMI centrée en ligne ET en colonne
    abs_val_frac: float = 0.04                # validation (×2) pour garder le meilleur modèle
    abs_patience: int = 3                     # arrêt anticipé (époques sans amélioration)
    multi_gpu: bool = True                    # utilise tous les GPU visibles (Kaggle : 2 × T4)
    n_workers: int = 0                        # pré-traitement parallèle (0 = auto)
    time_budget_h: float = 0.0                # 0 = illimité ; Kaggle : ~11 h (arrêt propre + reprise)
    flow_alpha: float = 0.0                   # v2 : α de SkipFlow réglé sur la validation (0 = α global)
    pos_weight: float = 0.3                   # SkipFlow v2 : bonus aux phrases du début (presse)
    abs_src_v2: int = 160                     # v2 : l'extrait 1/3 (~174 mots) n'est plus tronqué à 120
    random_sample: bool = True                # v2 : échantillon aléatoire CNN + Daily Mail (pas les n premiers)
    n_val_tune: int = 400                     # v2 : articles de validation pour régler γ et le bonus de position
    abs_vocab_size: int = 50000               # v2 : vocabulaire du bi-encodeur = 50k (comme l'article §5.2)
    abs_min_tgt: int = 20                     # v2 : longueur minimale du résumé généré (mots)
    abs_dropout: float = 0.3                  # v3 : contre le sur-apprentissage (v2 : dès l'époque 5)
    abs_coverage: bool = True                 # v3 : coverage (moins de répétitions)
    cov_lambda: float = 1.0                   # v3 : poids de la perte de couverture (See et al.)
    lp_alpha: float = 1.0                     # v3 : pénalité de longueur du beam (réglée sur la validation)
    amp: bool = True                          # précision mixte sur GPU NVIDIA (≈ ×1,5–2 sur T4)

    # ------------------------------------------------------------------ divers
    seed: int = 42
    device: str = field(default_factory=best_device)
    data_dir: Path = ROOT / "data"
    model_dir: Path = ROOT / "models"
    out_dir: Path = ROOT / "outputs"

    @classmethod
    def paper(cls) -> "Config":
        """Hyper-paramètres tels que décrits dans l'article."""
        return cls(n_train=249_337, stv_emb_dim=620, stv_uni_dim=2400, stv_bi_dim=1200,
                   stv_epochs=10, vocab_size=20000, abs_epochs=30, abs_optim="adagrad",
                   abs_lr=0.1)

    @classmethod
    def kaggle(cls) -> "Config":
        """Profil Kaggle (2 × T4, session de 12 h) : ≈ 8 h d'entraînement pour 100 000 articles, budget 10,5 h."""
        return cls(n_train=100_000, n_test=2000, stv_epochs=3, ae_epochs=10, abs_epochs=20,
                   abs_batch=64, abs_max_tgt=80, time_budget_h=10.5)

    @classmethod
    def v3(cls) -> "Config":
        """Prolongement sur Kaggle : 249 337 articles (l'échelle de l'article), skip-thought et
        autoencodeur repris du modèle v2, bi-encodeur ré-entraîné à partir de ses poids
        (dropout + coverage), puis réglage du décodage. ≈ 7–8 h sur 2 × T4."""
        return cls(n_train=249_337, n_test=2000, ae_epochs=10, abs_epochs=6, abs_lr=5e-4,
                   abs_patience=2, abs_batch=64, abs_max_tgt=80, abs_min_tgt=35,
                   time_budget_h=10.5)

    @classmethod
    def quick(cls) -> "Config":
        """Démo rapide (~3 min) pour vérifier que tout fonctionne."""
        return cls(n_train=600, n_test=30, stv_epochs=1, ae_epochs=5, abs_epochs=4,
                   vocab_size=8000)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.model_dir, self.out_dir):
            p.mkdir(parents=True, exist_ok=True)
