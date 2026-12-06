"""The fast DSL engine must return exactly what QuantEvolver's reference evaluator returns.

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_fast_dsl.py -q
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from quant_evolver.dsl.evaluator import evaluate_expr_series

from assay.eval.dsl_cases import PARITY_EXPRS
from assay.eval.fast_dsl import evaluate_expr_series_fast


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=600, name="date")
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
    df = pd.DataFrame({
        "open": close * (1 + rng.normal(0, 0.005, len(idx))),
        "high": close * 1.01, "low": close * 0.99, "close": close,
        "volume": rng.integers(1_000, 50_000, len(idx)).astype(float),
    }, index=idx)
    df.iloc[100:103, 3] = np.nan          # a few missing bars, dropped by both engines
    return df


@pytest.mark.parametrize("expr", PARITY_EXPRS)
@pytest.mark.parametrize("warmup", [252, 96])
def test_fast_matches_reference(bars, expr, warmup):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = evaluate_expr_series(expr, bars, warmup_bars=warmup)
        fast = evaluate_expr_series_fast(expr, bars, warmup_bars=warmup)
    assert len(ref) == len(fast)
    assert np.array_equal(ref.index.asi8, fast.index.as_unit(ref.index.unit).asi8) if len(ref) else True
    if len(ref):
        np.testing.assert_allclose(fast.to_numpy(), ref.to_numpy(), rtol=1e-9, atol=1e-12)