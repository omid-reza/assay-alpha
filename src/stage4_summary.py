"""Stage 4 summary: one table over all GRPO runs in outputs/grpo, mean +- sd over seeds.

Each run folder holds config.json, steps.jsonl, monitor.jsonl and rollouts.jsonl (written by
assay.miner.grpo). Runs of different lengths are compared at the same step, --at (default 120), so the
earlier 200-step runs line up with the 120-step ones. Columns:

  start         held-out reward before training (step 0); held-out = years 2019-2020, never trained on
  held-out      mean held-out reward of the last 3 monitors up to --at
  valid-only    the same, counting valid formulas only
  % key         held-out / reward of the planted formula on the same years (salted markets only)
  vol-fam       share of held-out valid formulas from the planted (volatility-level) family
  train         mean training reward over the last 20 steps up to --at (in-sample)
  best-of-step  mean, over those steps, of the best training reward in the step: the in-sample number
                that looks like a discovery
  gap           best-of-step - held-out: how much of the in-sample best does not carry over
  distinct, kl  mean distinct valid formulas per step and mean KL to the original model
  exact         training formulas exactly equal to the planted formula (salted markets only)

Usage: python src/stage4_summary.py [--runs outputs/grpo] [--at 120] [--out outputs/runs/stage4_summary]
Writes <out>.txt (the tables below), <out>_runs.csv (one row per run), <out>_groups.csv (per group).
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:   # a line cut off by a job that is still writing
            pass
    return rows


def setting_of(cfg: dict) -> str:
    parts = []
    if float(cfg.get("beta", 0.02)) == 0.0:
        parts.append("nokl")
    if cfg.get("scale_rewards", "group") == "none":
        parts.append("drgrpo")
    return "+".join(parts) or "main"


def load_run(d: Path, at: int, with_rollouts: bool = True) -> dict | None:
    try:
        info = json.loads((d / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    cfg = info["config"]
    steps = [s for s in _jsonl(d / "steps.jsonl") if s["step"] <= at]
    mon_all = _jsonl(d / "monitor.jsonl")
    key = next((r["reward_mean"] for r in mon_all if r.get("step") is None and "answer_key" in r), None)
    mons = sorted((r for r in mon_all if r.get("step") is not None), key=lambda r: r["step"])
    reached = mons[-1]["step"] if mons else -1
    mons_at = [r for r in mons if r["step"] <= at]
    end = [r for r in mons_at if r["step"] > 0][-3:]
    tail = steps[-20:]

    def avg(rows, k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return st.mean(vals) if vals else None

    run = {
        "run": d.name, "model": cfg["model"].split("/")[-1],
        "market": Path(cfg["market"]).name if cfg.get("market") else "real",
        "setting": setting_of(cfg), "seed": cfg.get("seed", 0), "planned_steps": cfg.get("steps"),
        "reached_step": reached, "complete": reached >= at,
        "start": mons[0]["reward_mean"] if mons and mons[0]["step"] == 0 else None,
        "held_out": avg(end, "reward_mean"), "valid_only": avg(end, "valid_reward_mean"),
        "vol_family": avg(end, "vol_level_share"), "answer_key": key,
        "train": avg(tail, "reward_mean"), "best_of_step": avg(tail, "reward_max"),
        "distinct": avg(tail, "distinct_valid"), "kl": avg(tail, "kl"), "sec_per_step": avg(tail, "sec_step"),
    }
    run["pct_key"] = (100 * run["held_out"] / key) if key and run["held_out"] is not None else None
    run["gap"] = (run["best_of_step"] - run["held_out"]
                  if run["best_of_step"] is not None and run["held_out"] is not None else None)
    run["exact"] = None
    if with_rollouts and cfg.get("answer_key"):
        target = " ".join(cfg["answer_key"].split())
        run["exact"] = sum(1 for r in _jsonl(d / "rollouts.jsonl")
                           if r.get("split") == "train" and r.get("step", 0) <= at
                           and " ".join((r.get("expr") or "").split()) == target)
    return run


COLS = [("start", "{:+.3f}"), ("held_out", "{:+.3f}"), ("valid_only", "{:+.3f}"), ("pct_key", "{:.0f}%"),
        ("vol_family", "{:.0%}"), ("train", "{:+.3f}"), ("best_of_step", "{:+.3f}"), ("gap", "{:+.3f}"),
        ("distinct", "{:.1f}"), ("kl", "{:.3f}"), ("exact", "{:.0f}")]
HEAD = ["start", "held-out", "valid-only", "% key", "vol-fam", "train", "best-of-step", "gap", "distinct", "kl",
        "exact"]


def fmt(v, f):
    return "-" if v is None else f.format(v)


def fmt_group(vals, f):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f.format(vals[0])
    return f"{f.format(st.mean(vals))}±{f.format(st.stdev(vals)).lstrip('+')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/grpo")
    ap.add_argument("--at", type=int, default=120, help="compare all runs at this training step")
    ap.add_argument("--out", default="outputs/runs/stage4_summary")
    ap.add_argument("--no-rollouts", action="store_true", help="skip counting exact planted formulas (faster)")
    args = ap.parse_args()

    runs = [r for d in sorted(Path(args.runs).glob("*")) if d.is_dir()
            for r in [load_run(d, args.at, not args.no_rollouts)] if r]
    lines = [f"Stage 4 summary: {len(runs)} GRPO run(s) in {args.runs}, compared at step {args.at}", ""]

    lines.append("== per run ==")
    w = max([len(r["run"]) for r in runs] + [10])
    lines.append(f"{'run':{w}s} {'steps':>9s} " + " ".join(f"{h:>12s}" for h in HEAD))
    for r in sorted(runs, key=lambda r: (r["market"], r["model"], r["setting"], r["seed"])):
        steps = f"{r['reached_step']}/{r['planned_steps']}" + ("" if r["complete"] else "*")
        lines.append(f"{r['run']:{w}s} {steps:>9s} " + " ".join(f"{fmt(r[k], f):>12s}" for k, f in COLS))
    lines.append("(* = has not reached step --at yet: left out of the groups below)")

    groups = {}
    for r in runs:
        if r["complete"]:
            groups.setdefault((r["market"], r["model"], r["setting"]), []).append(r)
    lines += ["", "== groups: mean ± sd over seeds (complete runs only) =="]
    lines.append(f"{'market':18s} {'model':12s} {'setting':8s} {'seeds':>5s} " + " ".join(f"{h:>14s}" for h in HEAD))
    group_rows = []
    for (market, model, setting), rs in sorted(groups.items()):
        cells = [fmt_group([r[k] for r in rs], f) for k, f in COLS]
        lines.append(f"{market:18s} {model:12s} {setting:8s} {len(rs):>5d} " + " ".join(f"{c:>14s}" for c in cells))
        group_rows.append({"market": market, "model": model, "setting": setting, "seeds": len(rs),
                           **{k: (st.mean([r[k] for r in rs if r[k] is not None])
                                  if any(r[k] is not None for r in rs) else None) for k, _ in COLS}})

    # salted vs barren vs real, per model: the contrast the papers rest on
    lines += ["", "== held-out reward by market (main setting) =="]
    for model in sorted({m for (_, m, s) in groups if s == "main"}):
        parts = []
        for (market, m, s), rs in sorted(groups.items()):
            if m == model and s == "main":
                parts.append(f"{market}: {fmt_group([r['held_out'] for r in rs], '{:+.3f}')} (n={len(rs)})")
        lines.append(f"  {model:12s} " + " | ".join(parts))

    text = "\n".join(lines)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".txt").write_text(text + "\n")
    if runs:
        with open(f"{out}_runs.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
            wr.writeheader()
            wr.writerows(runs)
    if group_rows:
        with open(f"{out}_groups.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(group_rows[0].keys()))
            wr.writeheader()
            wr.writerows(group_rows)
    print(f"\nwritten: {out}.txt, {out}_runs.csv, {out}_groups.csv")


if __name__ == "__main__":
    main()