"""Formulas used to check the fast DSL engine against QuantEvolver's reference evaluator.

They cover every DSL operator plus the edge cases the reference handles in its own way
(non-constant windows, windows longer than the warmup, array results, empty windows, errors)."""

PARITY_EXPRS = [
    # README examples
    "div(ts_mean(returns(60)), ts_std(returns(60)))",
    "neg(zscore(last(close(120)), close(120)))",
    "corr(returns(60), log_arr(volume(60)))",
    "sub(zscore(last(close(60)), close(60)), zscore(last(close(240)), close(240)))",
    "ts_skew(returns(120))",
    "div(sub(last(close(1)), vwap(60)), ts_std(close(60)))",
    # every operator
    "ts_kurt(returns(60))",
    "rank(last(close(1)), close(20))",
    "zscore(last(volume(1)), volume(60))",
    "ema_arr(returns(30), 10)",
    "ts_mean(normalize(volume(40)))",
    "cov(returns(20), returns(40))",
    "corr(high(30), low(30))",
    "ts_max(div_arr(high(20), low(20))) - ts_min(div_arr(high(20), low(20)))",
    "ts_sum(slice_arr(returns(60), 10))",
    "last(diff(close(10)))",
    "first(open(25))",
    "tanh_s(mul(ts_mean(returns(5)), 100))",
    "sign_s(ts_mean(returns(10)))",
    "abs_s(log_s(ts_std(returns(20))))",
    "ts_mean(add_arr(open(10), close(5)))",
    "ts_mean(sub_arr(high(10), low(10))) / last(close(1))",
    "ts_mean(mul_arr(returns(10), log_arr(volume(10))))",
    "corr(log_arr(volume(20)), returns(20)) * 2 + 1",
    "-ts_mean(returns(20))",
    "add(ts_min(low(10)), sub(ts_max(high(10)), 1))",
    "div(ts_std(returns(5)), ts_std(returns(60)))",
    # edge cases
    "close(1)",                                            # one-element array as the result
    "close(5)",                                            # array result: fails on every bar
    "ts_mean(returns(300))",                               # window longer than warmup: falls back
    "ts_mean(close(add(abs_s(sign_s(last(returns(1)))), 3)))",  # non-constant window: falls back
    "unknown_op(close(5))",                                # unknown operator: fails on every bar
    "ts_mean(3)",                                          # array op on a scalar: fails
    "corr(close(1), close(1))",                            # fewer than 2 points: 0
    "normalize(ts_mean(close(5)))",                        # normalize of a scalar: 0
    "zscore(last(close(1)), ts_mean(close(5)))",           # zscore against a scalar
    "div(1, 0)",                                           # constant formula
    "ts_mean(slice_arr(close(10), 0))",                    # slice_arr(x, 0) keeps everything
    "ts_mean(diff(close(1)))",                             # empty window: 0
    "neg(close(1))",                                       # float() of a one-element array
    "ts_mean(returns(0))",                                 # zero window
    "close(-3)",                                           # negative window behaves like 1
]