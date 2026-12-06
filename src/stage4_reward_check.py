"""Stage 4.3 check: score the formulas the models wrote (stage4_samples.jsonl) on the salted market.

Three questions to answer before any training:
  1. speed   how many distinct formulas per second the reward workers score on 1-year windows
  2. signal  inside a GRPO group of 16, do the rewards differ? (GRPO learns only from differences)
  3. target  how far are the models' first formulas from the planted signal (the answer key)?
It also checks once more that the training role cannot score the gate window.

Usage (from the project root):
  python src/stage4_reward_check.py --market data/synth/salted_ic0.03_s1 --workers 8
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from assay.ledger import LedgerViolation, read_log
from assay.miner.reward import RewardBridge, Window

PLANTED = "neg(ts_std(returns(20)))"
REFERENCES = {
    "planted signal (answer key)": PLANTED,
    "short-term reversal": "neg(ts_mean(returns(5)))",
    "QuantEvolver prompt example": "corr(returns(60), log_arr(volume(60)))",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="outputs/runs/stage4_samples.jsonl")
    ap.add_argument("--ledger", default="configs/ledger.yaml")
    ap.add_argument("--market", default="data/synth/salted_ic0.03_s1")
    ap.add_argument("--years", nargs="+", type=int, default=[2012, 2016, 2019])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    manifest = Path(args.market) / "_manifest.json"
    m = json.loads(manifest.read_text()) if manifest.exists() else {}
    print(f"market {args.market}: target rank IC {m.get('target_rank_ic', 'n/a')}, "
          f"achieved {m.get('achieved_rank_ic', 'n/a')}")
    if "target_rank_ic" not in m:
        print("  WARNING: this salted market was built by the old synthetic.py; rerun stage 3 first")

    rows = [json.loads(line) for line in open(args.samples)]
    windows = [Window(f"{y}-01-01", f"{y}-12-31") for y in args.years]
    print(f"{len(rows)} model outputs x {len(windows)} one-year windows {args.years}, {args.workers} workers")

    t_start = time.time()
    with RewardBridge(args.ledger, market_dir=args.market, workers=args.workers) as rb:
        print(f"reward workers ready in {time.time() - t_start:.1f}s, ledger run id {rb.run_id}")

        print("\n== reference formulas (reward per year) ==")
        ref_mean = {}
        for name, e in REFERENCES.items():
            r = rb.score([f"<expr>{e}</expr>"] * len(windows), windows, ["reference"] * len(windows))
            ref_mean[name] = float(np.mean(r))
            print(f"  {name:28s} {e:40s} " + "  ".join(f"{y}:{x:+.3f}" for y, x in zip(args.years, r))
                  + f"   mean {ref_mean[name]:+.3f}")

        print("\n== 1. speed ==")
        t0, n0 = time.time(), rb.counts["evaluated"]
        texts = [r["raw"] for r in rows]
        scored = {}  # (row index, year) -> detail
        for w, y in zip(windows, args.years):
            for i, d in enumerate(rb.score_detailed(texts, [w] * len(texts), [f"y{y}"] * len(texts))):
                scored[(i, y)] = d
        wall, n_eval = time.time() - t0, rb.counts["evaluated"] - n0
        per_eval = [v["seconds"] for v in rb.cache.values()]
        print(f"  {n_eval} distinct evaluations in {wall:.1f}s = {n_eval / max(wall, 1e-9):.1f} per second")
        print(f"  one evaluation: median {np.median(per_eval):.2f}s, mean {np.mean(per_eval):.2f}s, "
              f"max {np.max(per_eval):.1f}s (the slow ones include preparing a window, once per worker)")
        print(f"  a GRPO step of 8 prompts x 16 formulas would need about "
              f"{128 * np.median(per_eval) / args.workers:.1f}s of scoring with {args.workers} workers (before caching)")

        print("\n== 2. signal inside groups of 16 (each group scored on each window) ==")
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["model"], r["mode"], r["hints"], r["group"])].append(i)
        table = defaultdict(lambda: defaultdict(list))
        for (model, mode, hints, _), idx in groups.items():
            cfg = (model, mode, "on " if hints else "off")
            for y in args.years:
                rew = np.array([scored[(i, y)]["reward"] for i in idx])
                table[cfg]["std"].append(rew.std())
                table[cfg]["signal"].append(rew.std() > 1e-9)
                table[cfg]["reward"].extend(rew)
                ok = [scored[(i, y)] for i in idx if scored[(i, y)]["kind"] == "ok"]
                table[cfg]["eval_fail"].extend([not d["evaluated_ok"] for d in ok])
        print(f"  {'model':16s} {'mode':10s} {'hints':5s} {'mean reward':>11s} {'group std':>9s} "
              f"{'groups w/ signal':>16s} {'valid DSL but eval failed':>26s}")
        for (model, mode, hints), t in sorted(table.items()):
            print(f"  {model.split('/')[-1]:16s} {mode:10s} {hints:5s} {np.mean(t['reward']):>+11.3f} "
                  f"{np.mean(t['std']):>9.3f} {sum(t['signal']):>8d}/{len(t['signal']):<7d} "
                  f"{sum(t['eval_fail']):>13d}/{len(t['eval_fail']):<12d}")

        print("\n== 3. best distinct formulas the models wrote (mean reward over the windows) ==")
        by_expr = defaultdict(lambda: {"rewards": [], "models": set()})
        for (i, y), d in scored.items():
            if d["kind"] == "ok":
                key = " ".join(d["expr"].split())
                by_expr[key]["rewards"].append(d["reward"])
                by_expr[key]["models"].add(rows[i]["model"].split("/")[-1])
        best = sorted(by_expr.items(), key=lambda kv: -np.mean(kv[1]["rewards"]))
        for e, v in best[:10]:
            print(f"  {np.mean(v['rewards']):+.3f}  {e}   [{', '.join(sorted(v['models']))}]")
        hits = [e for e in by_expr if "ts_std(returns(" in e]
        print(f"  {len(by_expr)} distinct valid formulas; {len(hits)} use ts_std(returns(...)), "
              f"the building block of the planted signal")
        print(f"  best model formula {np.mean(best[0][1]['rewards']):+.3f} vs planted signal "
              f"{ref_mean['planted signal (answer key)']:+.3f}")

        print("\n== 4. the training role must not reach the gate window ==")
        try:
            rb.score([f"<expr>{PLANTED}</expr>"], [Window("2021-01-04", "2021-12-31")], ["must-fail"])
            print("  FAIL: the gate window was scored by the training role")
        except LedgerViolation as e:
            print(f"  refused as expected: {e}")
        counts = dict(rb.counts)

    log_dir = yaml.safe_load(Path(args.ledger).read_text())["log_dir"]
    logs = read_log(log_dir)
    logs = logs[logs["run_id"].str.startswith(rb.run_id)]
    print(f"\nledger: {len(logs)} entries for this run ({logs['status'].value_counts().to_dict()}); "
          f"bridge counts {counts}; total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()