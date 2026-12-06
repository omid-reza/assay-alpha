"""Checks on the miner's task bank."""
from quant_evolver.dsl.compiler import compile_expr

from assay.miner.tasks import (MONITOR_YEARS, SEEDS, TRAIN_YEARS, build_tasks, read_tasks,
                               volatility_level_calls, write_tasks)


def test_seeds_are_valid_dsl():
    for expr in SEEDS.values():
        compile_expr(expr, warmup_param=252)


def test_no_seed_hands_over_the_planted_signal():
    assert volatility_level_calls("neg(ts_std(returns(20)))") == ["ts_std(returns(20))"]      # the check works
    assert volatility_level_calls("div(ts_mean(returns(60)), ts_std(returns(60)))") == []      # divisor is fine
    assert volatility_level_calls("ts_mean(returns(5)) / ts_std(returns(20))") == []
    assert volatility_level_calls("not a formula (") == []
    for name, expr in SEEDS.items():
        assert not volatility_level_calls(expr), name
        assert "high(" not in expr and "low(" not in expr, name                          # no range-volatility seeds


def test_bank_layout(tmp_path):
    tasks = build_tasks()
    assert len(tasks) == len(SEEDS) * (len(TRAIN_YEARS) + len(MONITOR_YEARS))
    assert len({t.task_id for t in tasks}) == len(tasks)
    assert {t.year for t in tasks if t.split == "train"} == set(TRAIN_YEARS)
    assert {t.year for t in tasks if t.split == "monitor"} == set(MONITOR_YEARS)
    assert all(t.start >= "2010-01-01" and t.end <= "2020-12-31" for t in tasks)     # inside the burned window
    write_tasks(tasks, tmp_path / "bank.jsonl")
    assert read_tasks(tmp_path / "bank.jsonl") == tasks