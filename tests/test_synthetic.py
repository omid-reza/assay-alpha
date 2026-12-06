"""Barren and salted markets: structure is preserved, the barren market has no signal, the planted one is found.

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_synthetic.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from assay.data.synthetic import OHLCV, PLANTED_EXPR, build
from assay.eval.xs_eval import Panel, XSConfig, evaluate

T, N = 420, 160


@pytest.fixture(scope="module")
def mats():
    rng = np.random.default_rng(3)
    mkt = rng.normal(0, 0.01, T)
    vol_i = rng.uniform(0.01, 0.04, N)                     # stock-specific volatility (real low-vol effect source)
    rets = mkt[:, None] + rng.normal(0, 1, (T, N)) * vol_i
    close = 10 * np.exp(np.cumsum(rets, axis=0))
    m = {
        "open": close * (1 + rng.normal(0, 0.003, (T, N))),
        "high": close * 1.01, "low": close * 0.99, "close": close,
        "volume": rng.integers(1_000, 50_000, (T, N)).astype(float),
    }
    late = rng.random(N) < 0.2                            # some stocks list later
    for c in OHLCV:
        m[c][:60, late] = np.nan
    m["close"][rng.random((T, N)) < 0.01] = np.nan        # suspensions
    return m


def _write(tmp, out, dates):
    tmp.mkdir(parents=True, exist_ok=True)
    syms = [f"SH{600000 + j}" for j in range(N)]
    for j, s in enumerate(syms):
        pd.DataFrame({c: out[c][:, j] for c in OHLCV}, index=dates).dropna().to_parquet(tmp / f"{s}_1d.parquet")
    pd.DataFrame({"symbol": syms, "start": dates[0], "end": dates[-1]}).to_parquet(
        tmp / "_membership_csi300.parquet", index=False)
    return Panel(tmp)


def test_barren_keeps_trading_days_and_daily_moves(mats):
    out, _ = build(mats, seed=1, ic=0.0)
    valid_in = np.isfinite(mats["close"]) & np.isfinite(mats["open"])
    assert np.array_equal(valid_in, np.isfinite(out["close"]))
    # every day, the synthetic close moves are a reshuffle of the real ones (same stocks trading)
    c_in, c_out = mats["close"], out["close"]
    for t in (100, 250, 400):
        prev_in = pd.DataFrame(c_in).ffill().to_numpy()[t - 1]
        prev_out = pd.DataFrame(c_out).ffill().to_numpy()[t - 1]
        ok = np.isfinite(c_in[t]) & np.isfinite(prev_in)
        np.testing.assert_allclose(np.sort(c_in[t, ok] / prev_in[ok]), np.sort(c_out[t, ok] / prev_out[ok]), rtol=1e-12)


def test_barren_has_no_signal_and_salted_has_the_planted_one(mats, tmp_path):
    dates = pd.bdate_range("2015-01-01", periods=T, name="date")
    cfg = XSConfig(start=str(dates[80].date()), end=str(dates[-1].date()), horizon=1, lag=1,
                   warmup_bars=40, history_days=120, min_symbols=30, min_times=20)
    real = evaluate(PLANTED_EXPR, cfg, _write(tmp_path / "real", mats, dates)).summary["rank_ic_mean"]
    barren_out, _ = build(mats, seed=1, ic=0.0)
    barren = evaluate(PLANTED_EXPR, cfg, _write(tmp_path / "barren", barren_out, dates)).summary["rank_ic_mean"]
    salted_out, info = build(mats, seed=1, ic=0.10)
    salted = evaluate(PLANTED_EXPR, cfg, _write(tmp_path / "salted", salted_out, dates)).summary["rank_ic_mean"]
    expected = 6 / np.pi * np.arcsin(0.10 / 2)             # Spearman of a normal pair with Pearson 0.10
    assert abs(barren) < 0.03, barren                       # the shuffle destroys the stock-specific effect
    assert abs((salted - barren) - expected) < 0.03, (salted, barren, expected)
    assert info["planted_days"] > 0
    assert real != barren                                   # sanity: the inputs really differ