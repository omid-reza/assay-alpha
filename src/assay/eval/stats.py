"""Small statistics helpers for daily RankIC series."""
from __future__ import annotations

import numpy as np


def t_naive(rank_ic: np.ndarray) -> float:
    """mean / std * sqrt(n): QuantEvolver's "ICIR". Overstated when the targets of consecutive days overlap."""
    x = np.asarray(rank_ic, dtype=float)
    return float(x.mean() / (x.std() + 1e-12) * np.sqrt(len(x))) if len(x) > 1 else float("nan")


def t_nonoverlap(rank_ic: np.ndarray, horizon: int) -> float:
    """Average t-stat over the `horizon` non-overlapping subsamples (every horizon-th day).

    With a horizon-day target, days t and t+1 share horizon-1 days of returns, so the naive t-stat is too
    large by roughly sqrt(horizon). Taking every horizon-th day removes the overlap."""
    x = np.asarray(rank_ic, dtype=float)
    ts = [t_naive(x[k::horizon]) for k in range(max(1, horizon)) if len(x[k::horizon]) > 2]
    return float(np.mean(ts)) if ts else float("nan")