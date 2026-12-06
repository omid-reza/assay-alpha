"""Task bank for the alpha miner: (seed formula x one-year window).

A task asks the model to improve one seed formula (QuantEvolver's "seeded_ocd" prompt, unchanged), and
the answer is scored on that task's one-year window through the ledger (role "train").

Seeds: well-known published factor families written in the DSL (reversal, momentum, price-volume,
volume, distance from a moving average or a high, skewness). They are fixed, so runs are reproducible
and no model chooses its own starting points. No seed is a volatility-level signal: the salted market
plants low volatility, neg(ts_std(returns(20))), and a seed from that family would hand the model the
answer (test_tasks.py checks this). ts_std may appear only as a divisor (risk scaling).

Years: 2010-2018 are training tasks; 2019-2020 are held out for monitoring during training. All of them
lie inside the burned window, so the gate and final windows are never touched.

Run as a script to write the bank and score every seed on every year (a baseline for training):
  python -m assay.miner.tasks --out outputs/tasks/task_bank.jsonl \
      --markets real data/synth/salted_ic0.03_s1 --workers 8
"""
from __future__ import annotations

import argparse
import ast
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SEEDS = {
    "reversal_1w": "neg(ts_mean(returns(5)))",
    "reversal_1m": "neg(ts_mean(returns(20)))",
    "momentum_12_1": "sub(ts_mean(returns(240)), ts_mean(returns(20)))",
    "sharpe_momentum_3m": "div(ts_mean(returns(60)), ts_std(returns(60)))",
    "price_volume_corr": "neg(corr(close(20), volume(20)))",
    "volume_surprise": "zscore(last(volume(5)), volume(60))",
    "volume_trend": "log_s(div(ts_mean(volume(5)), ts_mean(volume(60))))",
    "distance_from_mean_3m": "neg(zscore(last(close(60)), close(60)))",
    "vwap_deviation_1m": "div(sub(last(close(1)), vwap(20)), ts_std(close(20)))",
    "skewness_3m": "neg(ts_skew(returns(60)))",
    "near_52w_high": "div(sub(last(close(1)), ts_max(close(240))), ts_max(close(240)))",
}
TRAIN_YEARS = tuple(range(2010, 2019))
MONITOR_YEARS = (2019, 2020)


def volatility_level_calls(expr: str) -> list[str]:
    """The ts_std(returns(...)) calls in `expr` that are not a divisor (of div(...) or '/').

    Such a call makes volatility itself the signal: the family of the salted market's planted signal.
    Returns [] for a formula that does not parse."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return []
    divisors = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "div" and len(node.args) == 2:
            divisors.add(id(node.args[1]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            divisors.add(id(node.right))
    return [ast.unparse(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ts_std" and node.args
            and isinstance(node.args[0], ast.Call) and getattr(node.args[0].func, "id", "") == "returns"
            and id(node) not in divisors]


@dataclass(frozen=True)
class Task:
    task_id: str          # e.g. "momentum_12_1-2014"
    seed_name: str
    seed_expr: str
    year: int
    start: str
    end: str
    split: str            # "train" or "monitor"


def build_tasks(seeds: dict[str, str] = SEEDS, train_years=TRAIN_YEARS,
                monitor_years=MONITOR_YEARS) -> list[Task]:
    tasks = []
    for split, years in (("train", train_years), ("monitor", monitor_years)):
        for year in years:
            for name, expr in seeds.items():
                tasks.append(Task(f"{name}-{year}", name, expr, year, f"{year}-01-01", f"{year}-12-31", split))
    return tasks


def write_tasks(tasks: list[Task], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))


def read_tasks(path: str | Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    import numpy as np

    from assay.miner.reward import RewardBridge, Window

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tasks/task_bank.jsonl")
    ap.add_argument("--ledger", default="configs/ledger.yaml")
    ap.add_argument("--markets", nargs="+", default=["real", "data/synth/salted_ic0.03_s1"],
                    help='"real" (the ledger\'s data_dir) and/or folders of synthetic markets')
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tasks = build_tasks()
    write_tasks(tasks, args.out)
    n_train = sum(t.split == "train" for t in tasks)
    print(f"{len(tasks)} tasks ({n_train} train, {len(tasks) - n_train} monitor) from {len(SEEDS)} seeds "
          f"-> {args.out}")

    t0 = time.time()
    for market in args.markets:
        market_dir = None if market == "real" else market
        with RewardBridge(args.ledger, market_dir=market_dir, market_name="real" if market == "real" else None,
                          workers=args.workers) as rb:
            texts = [f"<expr>{t.seed_expr}</expr>" for t in tasks]
            rewards = rb.score(texts, [Window(t.start, t.end) for t in tasks], [f"seed:{t.task_id}" for t in tasks])
        print(f"\n== seed rewards on {rb.market_name} (training years mean | monitor years mean | worst year) ==")
        for name, expr in SEEDS.items():
            tr = [r for t, r in zip(tasks, rewards) if t.seed_name == name and t.split == "train"]
            mo = [r for t, r in zip(tasks, rewards) if t.seed_name == name and t.split == "monitor"]
            print(f"  {name:24s} {np.mean(tr):+.3f} | {np.mean(mo):+.3f} | {min(tr + mo):+.3f}   {expr}")
        print(f"  all seeds: training-years mean {np.mean([r for t, r in zip(tasks, rewards) if t.split == 'train']):+.3f}")
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()