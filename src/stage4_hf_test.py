"""Stage 4 smoke test (v3): how often do open models write valid DSL formulas?

For each model, prompt mode (seeded / from scratch) and prompt variant (QuantEvolver's prompt as is /
with our extra type rules), we sample formulas in groups of 16 (one GRPO group) under the training
same sampling settings as v2 (temperature 0.8, top_p 0.95) and report:
  valid     share of formulas that pass the DSL check
  distinct  number of different formulas (low = the model repeats itself)
  mixed     groups that hold both valid and invalid formulas. GRPO learns from differences inside
            a group, so a group where every formula is invalid (all get reward -1) teaches nothing.
  errors    why the invalid ones failed
Every sample is saved to a JSONL file (valid ones can later serve as warm-up training data).

Usage: python src/stage4_hf_test.py Qwen/Qwen3-1.7B Qwen/Qwen3-8B Qwen/Qwen3-14B

Check mode (used by scripts/stage4.sh PARTS=check, one model, before any training on it): only the
training prompt and sampling, a result file, and exit code 3 if too few formulas are valid:
  python src/stage4_hf_test.py meta-llama/Llama-3.2-1B-Instruct --modes seeded_ocd --hints off \
      --temperature 1.0 --top-p 1.0 --top-k 0 --min-valid 0.10 --check-file outputs/runs/model_checks/X.json
"""
import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from assay.miner.prompts import build_messages, chat_text, check

SEEDS = [  # valid seeds; none of them is the signal planted in the salted market
    "neg(ts_mean(returns(20)))",
    "div(ts_mean(returns(60)), ts_std(returns(60)))",
    "neg(corr(close(20), volume(20)))",
    "zscore(last(volume(5)), volume(60))",
]


def generate(model, tokenizer, messages, n, args):
    text = chat_text(tokenizer, messages)
    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to("cuda")
    extra = {} if args.top_k is None else {"top_k": args.top_k}   # None = the model's own default
    with torch.no_grad():
        out = model.generate(**inputs, **extra, max_new_tokens=args.max_new_tokens, do_sample=True,
                             temperature=args.temperature, top_p=args.top_p,
                             num_return_sequences=n, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def run_config(model, tokenizer, mode, hints, args, sink, model_name):
    """Sample args.groups groups of args.group formulas; return one summary row."""
    rows, mixed, seconds = [], 0, 0.0
    for g in range(args.groups):
        seed = SEEDS[g % len(SEEDS)] if mode == "seeded_ocd" else None
        messages = build_messages(mode, seed_expr=seed, hints=hints)
        t0 = time.time()
        texts = generate(model, tokenizer, messages, args.group, args)
        seconds += time.time() - t0
        group_rows = []
        for t in texts:
            expr, kind, msg = check(t)
            group_rows.append(dict(model=model_name, mode=mode, hints=hints, group=g, seed=seed,
                                   expr=expr, kind=kind, error=msg, raw=t))
        n_ok = sum(r["kind"] == "ok" for r in group_rows)
        mixed += 0 < n_ok < len(group_rows)
        rows += group_rows
    for r in rows:
        sink.write(json.dumps(r) + "\n")

    kinds = Counter(r["kind"] for r in rows)
    valid = [r["expr"] for r in rows if r["kind"] == "ok"]
    label = f"{mode:10s} hints={'on ' if hints else 'off'}"
    print(f"\n--- {model_name} | {label} | {len(rows)} samples, {seconds / args.groups:.1f}s per group ---")
    print(f"valid {len(valid)}/{len(rows)} | distinct {len({r['expr'] or r['raw'] for r in rows})} | "
          f"mixed groups {mixed}/{args.groups}")
    print("errors: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common() if k != "ok"))
    for e, c in Counter(valid).most_common(5):
        print(f"  VALID   x{c:<2d} {e}")
    for r in [r for r in rows if r["kind"] != "ok"][:3]:
        shown = r["expr"] or repr(r["raw"].strip()[:80])
        print(f"  invalid [{r['kind']}] {shown}\n          -> {r['error'][:110]}")
    return dict(model=model_name, config=label, valid=len(valid), n=len(rows),
                distinct=len({r["expr"] or r["raw"] for r in rows}), mixed=mixed,
                sec_per_group=seconds / args.groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--groups", type=int, default=4, help="groups per configuration")
    ap.add_argument("--group", type=int, default=16, help="formulas per group (GRPO group size)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--top-k", type=int, default=None, help="0 = off (as in training); default: the model's own")
    ap.add_argument("--out", default="outputs/runs/stage4_samples.jsonl")
    ap.add_argument("--modes", nargs="+", default=["seeded_ocd", "ocd"], choices=["seeded_ocd", "ocd"])
    ap.add_argument("--hints", default="both", choices=["both", "off", "on"])
    ap.add_argument("--min-valid", type=float, default=0.0,
                    help="check mode: exit with code 3 if the first configuration's valid share is below this")
    ap.add_argument("--check-file", default="", help="check mode: write the pass/fail result here (one model)")
    args = ap.parse_args()
    if args.check_file and len(args.models) != 1:
        ap.error("--check-file takes exactly one model")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hint_values = {"both": (False, True), "off": (False,), "on": (True,)}[args.hints]
    loaded = {}

    summary = []
    with open(args.out, "w") as sink:
        for name in args.models:
            t0 = time.time()
            try:  # same loading as v2; a model missing from the cache is skipped, not fatal
                tokenizer = AutoTokenizer.from_pretrained(name)
                model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
            except Exception as exc:
                print(f"\n===== SKIP {name}: {type(exc).__name__}: {str(exc)[:200]} =====")
                continue
            loaded[name] = snapshot_of(name)
            print(f"\n===== {name}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, "
                  f"loaded in {time.time() - t0:.0f}s, revision {getattr(model.config, '_commit_hash', None)}, "
                  f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB =====")
            generate(model, tokenizer, build_messages("ocd"), 2, args)  # warm-up
            for mode in args.modes:
                for hints in hint_values:
                    summary.append(run_config(model, tokenizer, mode, hints, args, sink, name))
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print("\n===== SUMMARY =====")
    print(f"{'model':18s} {'config':26s} {'valid':>9s} {'distinct':>9s} {'mixed':>6s} {'s/group':>8s}")
    for s in summary:
        print(f"{s['model']:18s} {s['config']:26s} {s['valid']:>4d}/{s['n']:<4d} {s['distinct']:>9d} "
              f"{s['mixed']:>3d}/{args.groups:<2d} {s['sec_per_group']:>8.1f}")
    print(f"samples saved to {args.out}")

    if args.check_file or args.min_valid > 0:
        sys.exit(write_check(args, summary, loaded))


def snapshot_of(name: str) -> str | None:
    """The cached snapshot (exact model version) that was loaded, for pinning in the paper."""
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(name, "config.json")
        return Path(p).parent.name if isinstance(p, str) else None
    except Exception:
        return None


def write_check(args, summary, loaded) -> int:
    """Pass/fail on the first configuration (the training one in check mode). 0 = pass, 3 = too few
    valid formulas, 4 = the model could not be loaded."""
    name = args.models[0]
    rows = [s for s in summary if s["model"] == name]
    result = {"model": name, "snapshot": loaded.get(name), "min_valid": args.min_valid,
              "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
              "checked": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not rows:
        result.update({"pass": False, "reason": "model could not be loaded"})
        code = 4
    else:
        r = rows[0]
        rate = r["valid"] / r["n"]
        result.update({"config": r["config"].strip(), "valid": r["valid"], "n": r["n"], "valid_rate": rate,
                       "distinct": r["distinct"], "mixed_groups": r["mixed"], "pass": rate >= args.min_valid})
        code = 0 if result["pass"] else 3
    verdict = "PASS" if result["pass"] else "FAIL"
    print(f"\nCHECK {verdict}: {name} snapshot {result['snapshot']}: "
          + (f"{result['valid']}/{result['n']} valid ({result['valid_rate']:.0%}), need {args.min_valid:.0%}"
             if rows else result["reason"]))
    if args.check_file:
        Path(args.check_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.check_file).write_text(json.dumps(result, indent=2) + "\n")
    return code


if __name__ == "__main__":
    main()