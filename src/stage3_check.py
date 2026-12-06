"""Stage 3 check on real data: fast engine, barren markets, salted market.

  A. fast engine = QuantEvolver's reference, formula by formula, on real stocks
  B. full evaluator, fast vs reference engine: identical daily RankIC, and the speed-up
  C. speed of the Stage 2 factors on the whole burned window
  D. barren markets: no factor should look significant (honest t near 0)
  E. salted market: the planted signal must come back at the planted strength

Usage:
  python scripts/stage3_check.py --real data/cn_daily --synth data/synth
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from quant_evolver.dsl.evaluator import evaluate_expr_series

from assay.data.synthetic import PLANTED_EXPR
from assay.eval.dsl_cases import PARITY_EXPRS
from assay.eval.fast_dsl import SIZE1_TO_FLOAT, evaluate_expr_series_fast
from assay.eval.stats import t_naive, t_nonoverlap
from assay.eval.xs_eval import Panel, XSConfig, evaluate

FACTORS = [
    "neg(ts_mean(returns(20)))",                         # reversal
    "neg(ts_std(returns(20)))",                          # low volatility (the planted formula)
    "corr(returns(60), log_arr(volume(60)))",            # price-volume
    "div(ts_mean(returns(60)), ts_std(returns(60)))",    # momentum
    "zscore(last(close(1)), close(60))",                 # distance from 60-day mean
    "ts_skew(returns(60))",                              # skewness
]
STAGE2 = FACTORS[:3]


def part_a(real: Panel) -> bool:
    print(f"\n=== A. fast engine vs reference, formula by formula (NumPy one-element float(): "
          f"{'allowed' if SIZE1_TO_FLOAT else 'error'}) ===")
    rng = np.random.default_rng(0)
    syms = list(rng.choice(real.members("csi300", "2015-01-01", "2020-12-31"), size=12, replace=False))
    t_ref = t_fast = 0.0
    fails = []
    for expr in PARITY_EXPRS:
        worst = 0.0
        for s in syms:
            b = real.bars(s)
            b = b[b.index >= "2014-01-01"]
            t0 = time.time()
            ref = evaluate_expr_series(expr, b, warmup_bars=252)
            t1 = time.time()
            fast = evaluate_expr_series_fast(expr, b, warmup_bars=252)
            t_ref, t_fast = t_ref + (t1 - t0), t_fast + (time.time() - t1)
            if len(ref) != len(fast) or (len(ref) and not np.array_equal(
                    ref.index.asi8, fast.index.as_unit(ref.index.unit).asi8)):
                worst = float("inf")
                break
            if len(ref):
                worst = max(worst, float(np.max(np.abs(ref.to_numpy() - fast.to_numpy())
                                                / (1 + np.abs(ref.to_numpy())))))
        if not worst < 1e-9:
            fails.append((expr, worst))
    print(f"{len(PARITY_EXPRS) - len(fails)}/{len(PARITY_EXPRS)} formulas identical on {len(syms)} stocks "
          f"(reference {t_ref:.1f}s, fast {t_fast:.1f}s)")
    for expr, w in fails:
        print(f"  FAIL {w:.1e}  {expr}")
    return not fails


def part_b(real: Panel) -> bool:
    print("\n=== B. full evaluator: fast vs reference engine (point-in-time CSI 300, 2019) ===")
    ok = True
    for expr in STAGE2[:2]:
        res = {}
        for engine in ("reference", "fast"):
            cfg = XSConfig(start="2019-01-01", end="2019-12-31", engine=engine)
            res[engine] = evaluate(expr, cfg, real)
        a, b = res["reference"].daily, res["fast"].daily
        same = a.index.equals(b.index)
        d = float(np.max(np.abs(a["rank_ic"].to_numpy() - b["rank_ic"].to_numpy()))) if same else float("inf")
        ok &= same and d < 1e-9
        print(f"{expr:45s} max|dRIC| {d:.1e}  reference {res['reference'].seconds:5.1f}s  "
              f"fast {res['fast'].seconds:5.2f}s  ({res['reference'].seconds / res['fast'].seconds:.0f}x)")
    return ok


def part_c(real: Panel, start: str, end: str) -> None:
    print(f"\n=== C. speed on the burned window {start}..{end} (Stage 2 took 25-67 s per factor) ===")
    for expr in STAGE2:
        r = evaluate(expr, XSConfig(start=start, end=end), real)
        print(f"{expr:45s} {r.seconds:6.1f}s   mean RIC {r.summary['rank_ic_mean']:+.4f}")


def part_d(real: Panel, barren: dict[str, Panel], start: str, end: str) -> bool:
    print(f"\n=== D. barren markets: honest t of each factor ({start}..{end}, 5-day return, lag 1) ===")
    names = ["real"] + list(barren)
    print(f"{'factor':45s} " + " ".join(f"{n:>10s}" for n in names))
    worst = 0.0
    for expr in FACTORS:
        row = []
        for name in names:
            r = evaluate(expr, XSConfig(start=start, end=end), real if name == "real" else barren[name])
            t = t_nonoverlap(r.daily["rank_ic"].to_numpy(), 5)
            row.append(t)
            if name != "real":
                worst = max(worst, abs(t))
        print(f"{expr:45s} " + " ".join(f"{t:10.2f}" for t in row))
    ok = worst < 3.5
    print(f"largest |t| on barren data: {worst:.2f}  (pass if < 3.5)")
    return ok


def part_e(salted_dir: Path, barren: Panel, start: str, end: str) -> bool:
    manifest = json.loads((salted_dir / "_manifest.json").read_text())
    expected = manifest["target_rank_ic"]
    print(f"\n=== E. salted market {salted_dir.name}: planted {manifest['planted_expr']}, "
          f"target rank IC {expected} (calibrated over all days: {manifest['achieved_rank_ic']:.4f}) ===")
    salted = Panel(salted_dir)
    rows = [(PLANTED_EXPR, 1), (PLANTED_EXPR, 5), (FACTORS[0], 5), (FACTORS[3], 5)]
    ok = True
    print(f"{'factor':45s} {'h':>2s} {'salted':>8s} {'barren':>8s} {'diff':>8s} {'t (salted)':>10s}")
    for expr, h in rows:
        cfg = XSConfig(start=start, end=end, horizon=h, lag=1)
        rs, rb = evaluate(expr, cfg, salted), evaluate(expr, cfg, barren)
        ms, mb = rs.summary["rank_ic_mean"], rb.summary["rank_ic_mean"]
        x = rs.daily["rank_ic"].to_numpy()
        t = t_naive(x) if h == 1 else t_nonoverlap(x, h)
        print(f"{expr:45s} {h:2d} {ms:+8.4f} {mb:+8.4f} {ms - mb:+8.4f} {t:10.2f}")
        if expr == PLANTED_EXPR and h == 1:
            ok = abs((ms - mb) - expected) < 0.25 * expected
            print(f"{'':45s}    planted signal recovered: {ms - mb:.4f} vs expected {expected:.4f} "
                  f"-> {'PASS' if ok else 'FAIL'} (within 25%)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, type=Path)
    ap.add_argument("--synth", required=True, type=Path)
    ap.add_argument("--barren", nargs="+", default=["barren_s1", "barren_s2", "barren_s3"])
    ap.add_argument("--salted", default="salted_ic0.03_s1")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2020-12-31")
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    real = Panel(args.real)
    barren = {name: Panel(args.synth / name) for name in args.barren}
    results = {
        "A engine parity": part_a(real),
        "B evaluator parity": part_b(real),
    }
    part_c(real, args.start, args.end)
    results["D barren"] = part_d(real, barren, args.start, args.end)
    results["E salted"] = part_e(args.synth / args.salted, barren[args.barren[0]], args.start, args.end)

    print("\n=== summary ===")
    for k, v in results.items():
        print(f"{k:20s} {'PASS' if v else 'FAIL'}")
    ok = all(results.values())
    print(f"\nSTAGE 3 CHECK: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()