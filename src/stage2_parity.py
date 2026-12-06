"""Stage 2 checks for the daily evaluator.

Part A (parity): our evaluator in "QuantEvolver mode" (no universe filter, lag 0, warmup 96) must give
exactly the same daily RankIC series as QuantEvolver's evaluate_cross_sectional_expr on the same data.

Part B (preview): the same formulas scored the way Assay will use them: point-in-time CSI 300 members,
5-day return starting the day after the signal.

Usage:
  python scripts/stage2_parity.py --data-dir /scratch/omidreza/assay-alpha/data/cn_daily
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
from quant_evolver.evaluation.cross_sectional_rankic import CrossSectionalConfig, evaluate_cross_sectional_expr
from quant_evolver.evaluation.data import LocalDataConfig

from assay.eval.xs_eval import Panel, XSConfig, evaluate

EXPRS = [
    "neg(ts_mean(returns(20)))",                         # 20-day reversal
    "div(ts_mean(returns(60)), ts_std(returns(60)))",    # 60-day risk-adjusted momentum
    "corr(returns(60), log_arr(volume(60)))",            # price-volume correlation
    "neg(zscore(last(close(120)), close(120)))",         # distance from 120-day mean
    "neg(ts_std(returns(20)))",                          # low volatility
]


def part_a(panel: Panel, data_dir: str, start: str, end: str, n_symbols: int, index: str) -> bool:
    members = set(panel.members(index, start, start))
    syms = [s for s in panel.symbols() if s in members][:n_symbols]
    print(f"\n=== A: parity with QuantEvolver ({len(syms)} symbols, {start} .. {end}) ===")
    their_cfg = CrossSectionalConfig(
        symbols=syms, start_date=start, end_date=end, bar_minutes=1440, horizon_bars=5,
        min_symbols_per_time=8, min_times=20, warmup_days=400, extra_buffer_days=2,
        data=LocalDataConfig(data_dir=data_dir, file_template="{symbol_safe}_1d.parquet"),
    )
    our_cfg = XSConfig(start=start, end=end, horizon=5, lag=0, universe=None, symbols=syms,
                       warmup_bars=96, history_days=402, min_symbols=8, min_times=20)
    all_ok = True
    print(f"{'expr':50s} {'days':>9s} {'mean RIC (theirs / ours)':>28s} {'max|dRIC|':>10s} {'d score':>9s} {'d LS':>9s}  ok")
    for expr in EXPRS:
        t0 = time.time()
        theirs = evaluate_cross_sectional_expr(expr, their_cfg)
        t_theirs = time.time() - t0
        ours = evaluate(expr, our_cfg, panel)
        if theirs.profile is None or not ours.valid:
            print(f"{expr:50s} theirs={theirs.metrics} ours_error={ours.error}")
            all_ok = False
            continue
        t_ric = pd.Series(theirs.profile["rank_ic"], index=pd.to_datetime(theirs.profile["ts"]))
        t_ls = pd.Series(theirs.profile["ls_return"], index=t_ric.index)
        same_days = t_ric.index.equals(ours.daily.index)
        d_ric = float(np.max(np.abs(t_ric.to_numpy() - ours.daily["rank_ic"].to_numpy()))) if same_days else float("inf")
        d_ls = float(np.max(np.abs(t_ls.to_numpy() - ours.daily["ls"].to_numpy()))) if same_days else float("inf")
        d_score = abs(theirs.score - ours.score)
        ok = same_days and d_ric < 1e-10 and d_score < 1e-10 and d_ls < 1e-10
        all_ok &= ok
        means = f"{theirs.metrics['cross_sectional/rank_ic_mean']:+.5f} / {ours.summary['rank_ic_mean']:+.5f}"
        days = f"{len(t_ric)}/{len(ours.daily)}"
        print(f"{expr:50s} {days:>9s} {means:>28s} {d_ric:10.1e} {d_score:9.1e} {d_ls:9.1e}  {'PASS' if ok else 'FAIL'}"
              f"   ({t_theirs:.1f}s / {ours.seconds:.1f}s)")
    return all_ok


def part_b(panel: Panel, start: str, end: str, index: str) -> None:
    print(f"\n=== B: Assay mode preview (point-in-time {index}, lag 1, 5-day return, {start} .. {end}) ===")
    cfg = XSConfig(start=start, end=end, horizon=5, lag=1, universe=index)
    print(f"{'expr':50s} {'mean RIC':>9s} {'t':>7s} {'LS/5d':>8s} {'days':>5s} {'stocks/day':>10s} {'sec':>6s}")
    for expr in EXPRS:
        r = evaluate(expr, cfg, panel)
        if not r.valid:
            print(f"{expr:50s} invalid: {r.error}")
            continue
        s = r.summary
        print(f"{expr:50s} {s['rank_ic_mean']:+9.4f} {s['rank_ic_t']:7.2f} {s['ls_mean']:+8.4f} "
              f"{s['valid_days']:5d} {s['mean_symbols_per_day']:10.1f} {r.seconds:6.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--index", default="csi300")
    ap.add_argument("--parity-start", default="2019-01-01")
    ap.add_argument("--parity-end", default="2019-12-31")
    ap.add_argument("--parity-symbols", type=int, default=60)
    ap.add_argument("--preview-start", default="2016-01-01")
    ap.add_argument("--preview-end", default="2018-12-31")
    ap.add_argument("--skip-preview", action="store_true")
    args = ap.parse_args()

    panel = Panel(args.data_dir)
    print(f"panel: {len(panel.symbols())} stocks, membership tables: {list(panel.membership)}")
    ok = part_a(panel, args.data_dir, args.parity_start, args.parity_end, args.parity_symbols, args.index)
    print(f"\nPARITY: {'PASS' if ok else 'FAIL'}")
    if not args.skip_preview:
        part_b(panel, args.preview_start, args.preview_end, args.index)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()