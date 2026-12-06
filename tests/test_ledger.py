"""Tests for the time ledger and the daily evaluator, on a small synthetic panel (no real data needed).

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_ledger.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from assay.eval.xs_eval import Panel, XSConfig, evaluate
from assay.ledger import Ledger, LedgerViolation, Window, read_log

N_SYMBOLS = 40
EXPR = "neg(ts_mean(returns(10)))"
FAST = dict(horizon=5, lag=1, warmup_bars=20, history_days=60, min_symbols=10, min_times=20)
LEAVER = "SH600005"          # leaves the index on 2010-06-30
LEAVE_DATE = pd.Timestamp("2010-06-30")


def _write_panel(folder, cut=None, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2009-01-01", "2011-12-30", name="date")
    for i in range(N_SYMBOLS):
        sym = f"SH{600000 + i}"
        close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                           "volume": rng.integers(1_000, 10_000, len(dates)).astype(float)}, index=dates)
        if cut is not None:
            df = df[df.index <= pd.Timestamp(cut)]
        df.to_parquet(folder / f"{sym}_1d.parquet")
    rows = [(f"SH{600000 + i}", "2009-01-01", "2011-12-30") for i in range(N_SYMBOLS)]
    rows = [(s, a, "2010-06-30" if s == LEAVER else b) for s, a, b in rows]
    m = pd.DataFrame(rows, columns=["symbol", "start", "end"])
    m["start"], m["end"] = pd.to_datetime(m["start"]), pd.to_datetime(m["end"])
    m.to_parquet(folder / "_membership_csi300.parquet", index=False)
    return folder


@pytest.fixture(scope="module")
def panel_dir(tmp_path_factory):
    return _write_panel(tmp_path_factory.mktemp("panel"))


def _ledger(panel_dir, tmp_path, allow_final=False):
    windows = {
        "burned": Window("burned", pd.Timestamp("2010-01-01"), pd.Timestamp("2010-12-31")),
        "gate": Window("gate", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-06-30")),
        "final": Window("final", pd.Timestamp("2011-07-01"), pd.Timestamp("2011-12-30")),
    }
    return Ledger(windows, Panel(panel_dir), "csi300", FAST, tmp_path / "log.jsonl", "test", allow_final)


def test_train_in_burned_is_logged_and_counted(panel_dir, tmp_path):
    led = _ledger(panel_dir, tmp_path)
    res = led.evaluate(EXPR, role="train")
    assert res.valid
    log = read_log(led.log_path)
    assert list(log["status"]) == ["ok"]
    assert led.trials(role="train", window="burned") == 1


def test_train_cannot_score_gate_dates(panel_dir, tmp_path):
    led = _ledger(panel_dir, tmp_path)
    with pytest.raises(LedgerViolation):
        led.evaluate(EXPR, role="train", start="2010-07-01", end="2011-03-31")
    log = read_log(led.log_path)
    assert list(log["status"]) == ["refused"]
    assert led.trials() == 0            # refused requests read no data and are not trials


def test_history_cannot_reach_a_forbidden_window(panel_dir, tmp_path):
    """Warmup history counts as reading: here the gate window sits *before* burned, so training on the
    start of burned would pull gate days in through its 60-day history."""
    windows = {
        "gate": Window("gate", pd.Timestamp("2010-01-01"), pd.Timestamp("2010-03-31")),
        "burned": Window("burned", pd.Timestamp("2010-04-01"), pd.Timestamp("2010-12-31")),
        "final": Window("final", pd.Timestamp("2011-01-01"), pd.Timestamp("2011-12-30")),
    }
    led = Ledger(windows, Panel(panel_dir), "csi300", FAST, tmp_path / "log.jsonl", "test")
    with pytest.raises(LedgerViolation, match="would read window 'gate'"):
        led.evaluate(EXPR, role="train", start="2010-04-01", end="2010-12-31")
    assert led.evaluate(EXPR, role="train", start="2010-07-01", end="2010-12-31").valid  # history stays in burned


def test_gate_and_measure_can_read_gate(panel_dir, tmp_path):
    led = _ledger(panel_dir, tmp_path)
    assert led.evaluate(EXPR, role="gate").valid
    assert led.evaluate(EXPR, role="measure", start="2010-07-01", end="2011-06-30").valid  # burned+gate, adjacent
    assert led.trials(role="measure", window="burned") == 1
    assert led.trials(role="measure", window="gate") == 1


def test_final_is_locked_by_default(panel_dir, tmp_path):
    with pytest.raises(LedgerViolation):
        _ledger(panel_dir, tmp_path).evaluate(EXPR, role="final")
    assert _ledger(panel_dir, tmp_path, allow_final=True).evaluate(EXPR, role="final").valid


def test_no_data_after_end_is_used(panel_dir, tmp_path):
    """Scores must be identical whether or not data after `end` exists on disk."""
    end = "2010-12-31"
    cut_dir = _write_panel(tmp_path / "cut", cut=end)
    cfg = XSConfig(start="2010-01-01", end=end, universe="csi300", **FAST)
    full = evaluate(EXPR, cfg, Panel(panel_dir))
    cut = evaluate(EXPR, cfg, Panel(cut_dir))
    pd.testing.assert_frame_equal(full.daily, cut.daily)


def test_point_in_time_membership(panel_dir):
    cfg = XSConfig(start="2010-01-01", end="2010-12-31", universe="csi300", **FAST)
    daily = evaluate(EXPR, cfg, Panel(panel_dir)).daily
    assert daily.loc[daily.index <= LEAVE_DATE, "n"].max() == N_SYMBOLS
    assert daily.loc[daily.index > LEAVE_DATE, "n"].max() == N_SYMBOLS - 1


def test_lag_shifts_the_target_by_one_day(panel_dir):
    """With lag=1 the target is close(t+1+h)/close(t+1)-1: the last h+1 days of the window have no target."""
    base = dict(FAST, lag=0)
    d0 = evaluate(EXPR, XSConfig(start="2010-01-01", end="2010-12-31", universe=None, **base), Panel(panel_dir)).daily
    d1 = evaluate(EXPR, XSConfig(start="2010-01-01", end="2010-12-31", universe=None, **FAST), Panel(panel_dir)).daily
    assert len(d0) - len(d1) == 1
    assert not d0["rank_ic"].iloc[:-1].equals(d1["rank_ic"])


def test_invalid_expression_is_reported(panel_dir, tmp_path):
    led = _ledger(panel_dir, tmp_path)
    res = led.evaluate("not_an_op(close(5))", role="train")
    assert not res.valid and res.error
    assert read_log(led.log_path)["status"].iloc[-1] == "invalid"