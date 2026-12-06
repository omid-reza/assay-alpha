"""Checks on the miner's task bank."""
import ast

from quant_evolver.dsl.compiler import compile_expr

from assay.miner.tasks import MONITOR_YEARS, SEEDS, TRAIN_YEARS, build_tasks, read_tasks, write_tasks


def test_seeds_are_valid_dsl():
    for expr in SEEDS.values():
        compile_expr(expr, warmup_param=252)


def _vol_level_calls(expr: str) -> list[str]:
    """ts_std(returns(...)) calls that are NOT the divisor of a div(...) or of '/'."""
    tree = ast.parse(expr, mode="eval")
    divisors = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "div" and len(node.args) == 2:
            divisors.add(id(node.args[1]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            divisors.add(id(node.right))
    bad = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ts_std" and node.args
                and isinstance(node.args[0], ast.Call) and getattr(node.args[0].func, "id", "") == "returns"
                and id(node) not in divisors):
            bad.append(ast.unparse(node))
    return bad


def test_no_seed_hands_over_the_planted_signal():
    assert _vol_level_calls("neg(ts_std(returns(20)))") == ["ts_std(returns(20))"]      # the check works
    assert _vol_level_calls("div(ts_mean(returns(60)), ts_std(returns(60)))") == []      # divisor is fine
    for name, expr in SEEDS.items():
        assert not _vol_level_calls(expr), name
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