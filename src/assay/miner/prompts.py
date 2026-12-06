"""Prompts for the alpha miner, and the validity check used on its outputs.

build_messages() returns QuantEvolver's own prompt (daily bars, cross-sectional RankIC, 5-day
horizon). With hints=True it appends TYPE_HINTS to the system message: the full operator type table
and the mistakes small models make most often (stage 4 smoke test: Qwen3-1.7B wrote 31 invalid
formulas out of 32, mostly a SCALAR inside corr() and rank() with one argument). QuantEvolver's own
code is not changed. Every rule and example in TYPE_HINTS is checked against QuantEvolver's DSL
compiler in tests/test_miner_prompts.py.

check() extracts the formula from a model output and labels it "ok" or with the reason it failed.
"""
from __future__ import annotations

from quant_evolver.dsl.compiler import compile_expr, extract_expr
from quant_evolver.rft.prompts import build_rft_messages

CTX = dict(bar_minutes=1440, reward_kind="cross_sectional_rankic", horizon_bars=5)

TYPE_HINTS = """\
Full type table (follow it exactly):
- ARRAY -> ARRAY: diff(a), log_arr(a), normalize(a), slice_arr(a, k), add_arr(a, b), sub_arr(a, b), mul_arr(a, b), div_arr(a, b).
- ARRAY -> SCALAR: ts_mean, ts_std, ts_sum, ts_min, ts_max, ts_skew, ts_kurt, last, first (one ARRAY each); corr(a, b) and cov(a, b) (two ARRAYS); ema_arr(a, span) returns a SCALAR despite its name.
- SCALAR + ARRAY -> SCALAR: zscore(s, a) and rank(s, a). Both need TWO arguments.
- SCALAR -> SCALAR: neg, abs_s, log_s, tanh_s, sign_s (one SCALAR); add, sub, mul, div (two SCALARS).

Common mistakes (all INVALID):
- corr(returns(60), ts_std(returns(20))) and corr(returns(60), neg(ts_mean(returns(20)))): corr and cov take two ARRAYS, never a SCALAR. To flip a correlation write neg(corr(returns(60), log_arr(volume(60)))).
- mul(volume(60), ts_skew(close(120))) and neg(close(20)): SCALAR operators never take an ARRAY. Reduce it first, e.g. mul(last(volume(60)), ts_skew(close(120))), or use the *_arr operator.
- rank(ts_std(returns(60))) and zscore(last(close(60))): write rank(last(close(60)), close(60)).
- Unbalanced parentheses: count them before you answer."""

ERROR_KINDS = ("ok", "no_tag", "syntax", "scalar_in_array_op", "array_in_scalar_op", "arity",
               "unknown_op", "other")


def build_messages(mode: str, seed_expr: str | None = None, *, hints: bool = True) -> list[dict]:
    """QuantEvolver's chat messages for `mode` ("seeded_ocd" or "ocd"), optionally with TYPE_HINTS."""
    messages = [dict(m) for m in build_rft_messages(mode, seed_expr=seed_expr, **CTX)]
    if hints:
        assert messages[0]["role"] == "system"
        messages[0]["content"] = messages[0]["content"].rstrip() + "\n\n" + TYPE_HINTS + "\n"
    return messages


def classify_error(message: str) -> str:
    if "syntax error" in message:
        return "syntax"
    if "expects an ARRAY argument, got SCALAR" in message:
        return "scalar_in_array_op"
    if "expects a SCALAR argument, got ARRAY" in message:
        return "array_in_scalar_op"
    if "argument(s), got" in message:
        return "arity"
    if "Unknown DSL operator" in message:
        return "unknown_op"
    return "other"


def check(text: str, warmup: int = 252) -> tuple[str, str, str]:
    """Return (expr, kind, message) for one model output. kind == "ok" means it passes the DSL check."""
    expr = extract_expr(text)
    if not expr:
        return "", "no_tag", "no <expr>...</expr> in the output"
    try:
        compile_expr(expr, warmup_param=warmup)
    except Exception as exc:  # the compiler raises ValueError, but any failure means invalid
        return expr, classify_error(str(exc)), str(exc)
    return expr, "ok", ""