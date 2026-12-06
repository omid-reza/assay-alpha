"""Stage 2, step 2.7: end-to-end check of the ledger on real data.

  1. train role on the burned window   -> factors are scored and logged
  2. forbidden requests                 -> refused and logged (train on gate dates, final while locked)
  3. measure role on the gate window    -> out-of-sample preview (analysis only)
  4. ledger summary                     -> trial counts per role/window, log location

Usage:
  python scripts/stage2_check.py --config configs/ledger.yaml
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from assay.ledger import Ledger, LedgerViolation, read_log

EXPRS = [
    "neg(ts_mean(returns(20)))",                 # 20-day reversal
    "neg(ts_std(returns(20)))",                  # low volatility
    "corr(returns(60), log_arr(volume(60)))",    # price-volume correlation
]


def t_nonoverlap(rank_ic: np.ndarray, horizon: int) -> float:
    """Average t-stat over the `horizon` non-overlapping subsamples (every horizon-th day)."""
    ts = []
    for k in range(horizon):
        s = rank_ic[k::horizon]
        if len(s) > 2 and s.std() > 0:
            ts.append(s.mean() / s.std() * np.sqrt(len(s)))
    return float(np.mean(ts)) if ts else float("nan")


def show(led: Ledger, role: str, title: str) -> bool:
    print(f"\n=== {title} ===")
    print(f"{'expr':42s} {'mean RIC':>9s} {'t (naive)':>9s} {'t (non-overlap)':>15s} {'LS/5d':>8s} "
          f"{'days':>5s} {'stocks/day':>10s} {'sec':>6s}")
    ok = True
    for expr in EXPRS:
        r = led.evaluate(expr, role=role, tag="stage2-check")
        if not r.valid:
            print(f"{expr:42s} invalid: {r.error}")
            ok = False
            continue
        s = r.summary
        t_no = t_nonoverlap(r.daily["rank_ic"].to_numpy(), s["horizon"])
        print(f"{expr:42s} {s['rank_ic_mean']:+9.4f} {s['rank_ic_t']:9.2f} {t_no:15.2f} {s['ls_mean']:+8.4f} "
              f"{s['valid_days']:5d} {s['mean_symbols_per_day']:10.1f} {r.seconds:6.1f}")
    return ok


def expect_refusal(label: str, fn) -> bool:
    try:
        fn()
    except LedgerViolation as e:
        print(f"  refused as expected: {label}\n    -> {e}")
        return True
    print(f"  NOT refused (bug!): {label}")
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ledger.yaml")
    args = ap.parse_args()

    led = Ledger.from_yaml(args.config, run_id="stage2-check-" + time.strftime("%Y%m%d-%H%M%S"))
    print("windows:", {n: f"{w.start.date()}..{w.end.date()}" for n, w in led.windows.items()})
    print("log:", led.log_path)

    ok = show(led, "train", "1. train role on the burned window (in-sample)")

    print("\n=== 2. forbidden requests ===")
    ok &= expect_refusal("train role scoring gate dates (2021)",
                         lambda: led.evaluate(EXPRS[0], role="train", start="2021-01-01", end="2021-12-31"))
    ok &= expect_refusal("final window while locked",
                         lambda: led.evaluate(EXPRS[0], role="final"))

    ok &= show(led, "measure", "3. measure role on the gate window (out-of-sample preview, analysis only)")

    print("\n=== 4. ledger summary ===")
    print("trials:", led.trial_counts())
    log = read_log(led.log_path)
    print(log.groupby(["role", "status"]).size().to_string())
    print(f"\nSTAGE 2 CHECK: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()