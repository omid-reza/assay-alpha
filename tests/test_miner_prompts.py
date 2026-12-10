"""The extra type rules we add to the miner's prompt must agree with QuantEvolver's DSL compiler."""
import pytest
from quant_evolver.dsl.compiler import compile_expr
from quant_evolver.rft.prompts import build_rft_messages

from assay.miner.prompts import CTX, TEMPLATE_KWARGS, TYPE_HINTS, build_messages, chat_text, check

# Every formula TYPE_HINTS calls INVALID, and the reason check() should give.
HINT_INVALID = {
    "corr(returns(60), ts_std(returns(20)))": "scalar_in_array_op",
    "corr(returns(60), neg(ts_mean(returns(20))))": "scalar_in_array_op",
    "mul(volume(60), ts_skew(close(120)))": "array_in_scalar_op",
    "neg(close(20))": "array_in_scalar_op",
    "rank(ts_std(returns(60)))": "arity",
    "zscore(last(close(60)))": "arity",
}
# Every formula TYPE_HINTS offers as the correct way to write it.
HINT_VALID = [
    "neg(corr(returns(60), log_arr(volume(60))))",
    "mul(last(volume(60)), ts_skew(close(120)))",
    "rank(last(close(60)), close(60))",
]


@pytest.mark.parametrize("expr,kind", HINT_INVALID.items())
def test_hint_invalid_examples_are_invalid(expr, kind):
    assert expr in TYPE_HINTS
    assert check(f"<expr>{expr}</expr>")[1] == kind


@pytest.mark.parametrize("expr", HINT_VALID)
def test_hint_valid_examples_are_valid(expr):
    assert expr in TYPE_HINTS
    compile_expr(expr, warmup_param=252)


@pytest.mark.parametrize("expr", [
    "diff(close(20))", "log_arr(close(20))", "normalize(close(20))", "slice_arr(close(60), 20)",
    "add_arr(close(20), open(20))", "sub_arr(close(20), open(20))",
    "mul_arr(close(20), volume(20))", "div_arr(close(20), volume(20))",
])
def test_type_table_array_to_array(expr):
    # an ARRAY result can feed ts_mean (needs an ARRAY) but not neg (needs a SCALAR)
    compile_expr(f"ts_mean({expr})", warmup_param=252)
    assert check(f"<expr>neg({expr})</expr>")[1] == "array_in_scalar_op"


@pytest.mark.parametrize("expr", [
    "ts_mean(close(20))", "ts_std(close(20))", "ts_sum(close(20))", "ts_min(close(20))",
    "ts_max(close(20))", "ts_skew(close(20))", "ts_kurt(close(20))", "last(close(20))",
    "first(close(20))", "corr(close(20), volume(20))", "cov(close(20), volume(20))",
    "ema_arr(close(20), 5)", "zscore(last(close(20)), close(20))", "rank(last(close(20)), close(20))",
    "neg(last(close(20)))", "add(last(close(20)), 1)", "div(last(close(20)), ts_mean(close(20)))",
])
def test_type_table_scalars(expr):
    # a SCALAR result can feed neg but not ts_mean
    compile_expr(f"neg({expr})", warmup_param=252)
    assert check(f"<expr>ts_mean({expr})</expr>")[1] == "scalar_in_array_op"


def test_check_labels():
    assert check("no tags here") == ("", "no_tag", "no <expr>...</expr> in the output")
    assert check("<expr>corr(returns(60), log_arr(volume(60)))</expr>")[1] == "ok"
    assert check("<expr>rank(corr(returns(60), log_arr(volume(60)))))</expr>")[1] == "syntax"
    assert check("<expr>foo(close(20))</expr>")[1] == "unknown_op"
    assert check("<expr>close(n)</expr>")[1] == "bad_window"
    assert check("<expr>close(60.0)</expr>")[1] == "bad_window"
    assert check("<expr>neg(x)</expr>")[1] == "unsupported"
    assert check("<expr>ts_mean(returns(20)) ** 2</expr>")[1] == "unsupported"
    assert check("<expr>ts_mean(x=returns(20))</expr>")[1] != "ok"


def test_build_messages_only_appends_to_system():
    plain = build_rft_messages("seeded_ocd", seed_expr="neg(ts_mean(returns(20)))", **CTX)
    off = build_messages("seeded_ocd", seed_expr="neg(ts_mean(returns(20)))", hints=False)
    on = build_messages("seeded_ocd", seed_expr="neg(ts_mean(returns(20)))", hints=True)
    assert off == plain
    assert on[1:] == plain[1:]
    assert on[0]["content"].startswith(plain[0]["content"].rstrip())
    assert on[0]["content"].rstrip().endswith(TYPE_HINTS.rstrip())
    assert plain[0]["content"].find("Full type table") == -1  # the original was not modified


class _RecordingTokenizer:
    """Records what reaches apply_chat_template; renders role:content lines."""
    def __init__(self, name):
        self.name_or_path = name
        self.seen = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        self.seen = dict(messages=messages, kwargs=kwargs)
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


def test_chat_text_passes_messages_and_fixed_kwargs():
    msgs = build_messages("seeded_ocd", seed_expr="neg(ts_mean(returns(20)))", hints=False)
    for name in ("Qwen/Qwen3-4B", "google/gemma-3-4b-it"):
        tok = _RecordingTokenizer(name)
        text = chat_text(tok, msgs)
        assert tok.seen["messages"] == msgs and tok.seen["kwargs"] == TEMPLATE_KWARGS
        assert text.endswith("[assistant]")