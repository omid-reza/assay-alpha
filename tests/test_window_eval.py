"""WindowEvaluator must return exactly what xs_eval.evaluate returns.

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_window_eval.py -q
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from assay.eval.dsl_cases import PARITY_EXPRS
from assay.eval.window_eval import WindowEvaluator
from assay.eval.xs_eval import Panel, XSConfig, evaluate
from assay.ledger import Ledger, Window, read_log
from test_ledger import FAST, _write_panel


def _odd_panel(folder):
    """The test_ledger panel plus the awkward cases: a stock listed mid-window (shorter than the warmup),
    one whose data ends before the window, one in the index with no data file, and missing bars."""
    _write_panel(folder)
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2009-01-01", "2011-12-30", name="date")
    extra = {"SZ000901": dates[dates >= "2010-09-01"], "SZ000902": dates[dates <= "2009-12-31"],
             "SZ000903": dates}
    for sym, idx in extra.items():
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
        df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                           "volume": rng.integers(1_000, 10_000, len(idx)).astype(float)}, index=idx)
        if sym == "SZ000903":
            df.iloc[300:310, 3] = np.nan                     # a suspension: ten missing closes
        df.to_parquet(folder / f"{sym}_1d.parquet")
    m = pd.read_parquet(folder / "_membership_csi300.parquet")
    more = pd.DataFrame({"symbol": list(extra) + ["SZ000999"],
                         "start": pd.to_datetime(["2009-01-01"] * 4), "end": pd.to_datetime(["2011-12-30"] * 4)})
    pd.concat([m, more], ignore_index=True).to_parquet(folder / "_membership_csi300.parquet", index=False)
    return folder


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    return Panel(_odd_panel(tmp_path_factory.mktemp("odd")))


def _same(a, b):
    assert a.valid == b.valid and a.error == b.error
    assert a.score == b.score
    assert a.summary == b.summary
    assert a.daily.index.equals(b.daily.index)
    assert np.array_equal(a.daily.to_numpy(), b.daily.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("expr", PARITY_EXPRS)
@pytest.mark.parametrize("universe", ["csi300", None])
def test_identical_to_evaluate(panel, expr, universe):
    cfg = XSConfig(start="2010-03-01", end="2010-12-31", universe=universe, **FAST)
    we = WindowEvaluator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _same(evaluate(expr, cfg, panel), we(expr, cfg, panel))
        _same(evaluate(expr, cfg, panel), we(expr, cfg, panel))      # second call: prepared window reused


def test_windows_are_kept_apart(panel):
    we = WindowEvaluator(max_windows=2)
    expr = "neg(ts_mean(returns(10)))"
    for start, end in [("2010-03-01", "2010-06-30"), ("2010-07-01", "2010-12-31"), ("2010-03-01", "2010-12-31"),
                       ("2010-03-01", "2010-06-30")]:
        cfg = XSConfig(start=start, end=end, **FAST)
        _same(evaluate(expr, cfg, panel), we(expr, cfg, panel))
    assert len(we._windows) == 2


def test_ledger_uses_the_given_evaluator(panel, tmp_path):
    windows = {
        "burned": Window("burned", pd.Timestamp("2010-01-01"), pd.Timestamp("2010-12-31")),
        "gate": Window("gate", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-06-30")),
        "final": Window("final", pd.Timestamp("2011-07-01"), pd.Timestamp("2011-12-30")),
    }
    calls = []

    class Spy(WindowEvaluator):
        def __call__(self, expr, cfg, panel_):
            calls.append(expr)
            return super().__call__(expr, cfg, panel_)

    plain = Ledger(windows, panel, "csi300", FAST, tmp_path / "a.jsonl", "a")
    fast = Ledger(windows, panel, "csi300", FAST, tmp_path / "b.jsonl", "b", evaluator=Spy())
    expr = "neg(ts_mean(returns(10)))"
    ra = plain.evaluate(expr, role="train", start="2010-03-01", end="2010-12-31")
    rb = fast.evaluate(expr, role="train", start="2010-03-01", end="2010-12-31")
    assert calls == [expr] and ra.score == rb.score
    assert read_log(tmp_path / "b.jsonl")["score"].tolist() == [rb.score]