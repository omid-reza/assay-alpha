"""Stage 4 smoke test: load an open model from the local HF cache with transformers and
generate a group of formulas, the way GRPO will (several samples for one prompt)."""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = (
    "Write one stock factor formula in this DSL. Use only: returns(n), close(n), volume(n), "
    "ts_mean, ts_std, corr, neg, div, zscore, last. Answer with the formula only.\n"
    "Example: neg(ts_mean(returns(20)))"
)


def main(model_name: str, group: int = 8) -> None:
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"loaded {model_name}: {n_params:.2f}B params in {time.time() - t0:.0f}s")

    messages = [{"role": "user", "content": PROMPT}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)        # Qwen3: no <think> block
    inputs = tokenizer([text], return_tensors="pt").to("cuda")

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.8,
                             top_p=0.95, num_return_sequences=group)
    texts = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"generated {group} formulas in {time.time() - t0:.1f}s")

    # how many are valid in QuantEvolver's DSL (the miner's first job is to write valid formulas)
    from quant_evolver.dsl.compiler import compile_expr
    valid = 0
    for i, t in enumerate(texts):
        expr = t.strip().strip("`").splitlines()[0].strip() if t.strip() else ""
        try:
            compile_expr(expr, warmup_param=252)
            ok = True
        except Exception:
            ok = False
        valid += ok
        print(f"[{i}] {'VALID  ' if ok else 'invalid'} {expr}")
    print(f"valid: {valid}/{group}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B")