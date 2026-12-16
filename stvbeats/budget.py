"""Budget de temps : arrête proprement l'entraînement AVANT que Kaggle ne coupe la session.

Chaque boucle d'entraînement sauvegarde un checkpoint à la fin de chaque époque, puis appelle
``check(durée_estimée_de_la_prochaine_époque)``. S'il ne reste pas assez de temps, on lève
``BudgetExceeded`` : ``run_pipeline.py`` l'intercepte, et une nouvelle session reprend
exactement là où l'on s'était arrêté (mêmes checkpoints).
"""
from __future__ import annotations

import time

_deadline: float | None = None
MARGIN_S = 20 * 60          # 20 min de marge : sauvegarde + évaluation partielle


class BudgetExceeded(RuntimeError):
    pass


def start(hours: float) -> None:
    global _deadline
    _deadline = time.time() + hours * 3600 if hours and hours > 0 else None


def left() -> float:
    return float("inf") if _deadline is None else _deadline - time.time()


def check(next_step_s: float, what: str = "") -> None:
    """Lève BudgetExceeded si la prochaine étape (durée estimée) dépasserait le budget."""
    if _deadline is not None and left() - MARGIN_S < next_step_s:
        raise BudgetExceeded(f"budget de temps atteint avant {what} "
                             f"(reste {left() / 60:.0f} min) → relancez pour reprendre")
