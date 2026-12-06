"""Tests for the miner's reward bridge, on the small synthetic panel used by test_ledger.py.

Run from the project root:
  PYTHONPATH=src python -m pytest tests/test_reward.py -q
"""
from __future__ import annotations

import pandas as pd
import pytest
import yaml

from assay.eval.xs_eval import Panel
from assay.ledger import Ledger, LedgerViolation, Window as LWindow, read_log
from assay.miner.reward import RewardBridge, Window
from test_ledger import FAST, _write_panel

W = Window("2010-03-01", "2010-12-31")      # inside "burned" below


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("reward")
    panel_dir = _write_panel(root / "panel")
    cfg = {"data_dir": str(panel_dir), "log_dir": str(root / "logs"), "universe": "csi300", "eval": FAST,
           "windows": {"burned": {"start": "2010-01-01", "end": "2010-12-31"},
                       "gate": {"start": "2011-01-01", "end": "2011-06-30"},
                       "final": {"start": "2011-07-01", "end": "2011-12-30"}}}
    yml = root / "ledger.yaml"
    yml.write_text(yaml.safe_dump(cfg))
    return yml, panel_dir, root / "logs"


def _logs(log_dir, run_id):
    df = read_log(log_dir)
    return df[df["run_id"].str.startswith(run_id)] if len(df) else df


@pytest.mark.parametrize("workers", [0, 2])
def test_rewards_match_the_ledger_and_duplicates_are_scored_once(setup, workers):
    yml, panel_dir, log_dir = setup
    run_id = f"t-dup-{workers}"
    good = "<expr>neg(ts_mean(returns(10)))</expr>"
    texts = [good, good, "<expr>corr(returns(20), ts_std(returns(10)))</expr>", "no tags", good.replace("10", "20")]
    with RewardBridge(yml, workers=workers, run_id=run_id) as rb:
        rows = rb.score_detailed(texts, [W] * len(texts), ["task0"] * len(texts))
        again = rb.score([good], [W], ["task1"])            # cached: not evaluated or logged again
    assert [r["kind"] for r in rows] == ["ok", "ok", "scalar_in_array_op", "no_tag", "ok"]
    assert rows[2]["reward"] == rows[3]["reward"] == -1.0
    assert rows[0]["reward"] == rows[1]["reward"] == again[0]
    direct = Ledger(
        {n: LWindow(n, pd.Timestamp(w["start"]), pd.Timestamp(w["end"]))
         for n, w in yaml.safe_load(yml.read_text())["windows"].items()},
        Panel(panel_dir), "csi300", FAST, log_dir / "direct.jsonl", "direct",
    ).evaluate("neg(ts_mean(returns(10)))", role="train", start=W.start, end=W.end)
    assert rows[0]["reward"] == pytest.approx(direct.score)
    logs = _logs(log_dir, run_id)
    assert len(logs) == 2                                    # two distinct valid formulas, one window
    assert set(logs["role"]) == {"train"} and set(logs["tag"]) == {"real|task0"}
    assert rb.counts["evaluated"] == 2 and rb.counts["outputs"] == 6 and rb.counts["valid_dsl"] == 4


@pytest.mark.parametrize("workers", [0, 2])
def test_training_can_never_score_the_gate_window(setup, workers):
    yml, _, _ = setup
    with RewardBridge(yml, workers=workers, run_id=f"t-gate-{workers}") as rb:
        with pytest.raises(LedgerViolation):
            rb.score(["<expr>neg(ts_mean(returns(10)))</expr>"], [Window("2011-01-03", "2011-06-30")], ["bad"])


def test_market_is_recorded(setup, tmp_path):
    yml, _, log_dir = setup
    other = _write_panel(tmp_path / "salted_test", seed=7)
    with RewardBridge(yml, market_dir=other, workers=0, run_id="t-market") as rb:
        r_other = rb.score(["<expr>neg(ts_mean(returns(10)))</expr>"], [W], ["task0"])[0]
    with RewardBridge(yml, workers=0, run_id="t-market-real") as rb:
        r_real = rb.score(["<expr>neg(ts_mean(returns(10)))</expr>"], [W], ["task0"])[0]
    assert r_other != r_real                                 # a different market gives a different score
    assert set(_logs(log_dir, "t-market-w")["tag"]) == {"salted_test|task0"}