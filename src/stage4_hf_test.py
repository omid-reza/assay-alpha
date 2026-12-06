"""Stage 4 smoke test (v2): QuantEvolver's own prompts on an open model loaded with transformers.

The prompt explains the DSL's type rules with examples and asks for the answer inside <expr></expr>
tags, exactly as QuantEvolver's training does. We try both prompt modes it uses:
  seeded_ocd  "improve this seed formula"
  ocd         "design a formula from scratch"
and report how many samples are valid DSL. The second call per mode is timed after warm-up.
"""
import sys
import time

import torch
from quant_evolver.dsl.compiler import compile_expr, extract_expr
from quant_evolver.rft.prompts import build_rft_messages
from transformers import AutoModelForCausalLM, AutoTokenizer

CTX = dict(bar_minutes=1440, reward_kind="cross_sectional_rankic", horizon_bars=5)


def sample(model, tokenizer, messages, group):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=True, temperature=0.8, top_p=0.95,
                             num_return_sequences=group, pad_token_id=tokenizer.eos_token_id)
    texts = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return texts, time.time() - t0, inputs.input_ids.shape[1]


def report(label, texts, seconds, prompt_tokens):
    valid = 0
    print(f"\n--- {label}: {len(texts)} samples in {seconds:.1f}s (prompt {prompt_tokens} tokens) ---")
    for i, t in enumerate(texts):
        expr = extract_expr(t)
        try:
            compile_expr(expr, warmup_param=252)
            ok = bool(expr)
        except Exception:
            ok = False
        valid += ok
        print(f"[{i:2d}] {'VALID  ' if ok else 'invalid'} {expr if expr else repr(t.strip()[:90])}")
    print(f"valid: {valid}/{len(texts)}")


def main(model_name: str, group: int = 16) -> None:
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda").eval()
    print(f"loaded {model_name}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params "
          f"in {time.time() - t0:.0f}s")

    prompts = {
        "seeded (improve neg(ts_mean(returns(20))))":
            build_rft_messages("seeded_ocd", seed_expr="neg(ts_mean(returns(20)))", **CTX),
        "from scratch": build_rft_messages("ocd", **CTX),
    }
    sample(model, tokenizer, prompts["from scratch"], 2)          # warm-up (CUDA kernels)
    for label, messages in prompts.items():
        report(label, *sample(model, tokenizer, messages, group))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B")