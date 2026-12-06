"""Fast, vectorized evaluation of QuantEvolver's factor DSL.

QuantEvolver's ``evaluate_expr_series`` walks the formula's syntax tree once per bar in plain Python.
This module evaluates the same formula for all bars of a stock at once with NumPy windows, and returns
the same Series (same index, same values up to floating-point rounding, ~1e-15).

It reproduces the reference semantics exactly, including its quirks:
  * windows: close(w), ..., returns(w) [uses w+1 closes], vwap(w); w <= 0 behaves like 1
  * x / y and div(x, y) divide by |y| + 1e-8; ts_std adds 1e-8; corr returns 0 for flat inputs
  * NaN/inf in the final value become 0.0; a formula that fails on every bar gives an empty Series
  * float() of a one-element array follows the installed NumPy (allowed on NumPy < 2.4, an error later)

Vectorizing needs every window argument to be a constant and every window to fit inside the warmup
(window <= warmup_bars, or w + 1 <= warmup_bars for returns(w)), so that all evaluated bars see full
windows. Anything else falls back to the reference evaluator, so results are always identical.
"""
from __future__ import annotations

import ast
import operator
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from quant_evolver.dsl.evaluator import evaluate_expr_series as reference_expr_series
from scipy import stats as _scipy_stats

REQUIRED = ["open", "high", "low", "close", "volume"]
FIELDS = ("close", "open", "high", "low", "volume")
_ARITH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _size1_float_allowed() -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            float(np.array([1.0]))
            return True
        except TypeError:
            return False


SIZE1_TO_FLOAT = _size1_float_allowed()


class NotVectorizable(Exception):
    """The formula needs per-bar evaluation (non-constant or too-long window): use the reference."""


class _V:
    """A value for every evaluated bar: kind 'c' constant, 's' one number per bar (R,), 'a' a window per bar (R, L)."""

    __slots__ = ("kind", "x")

    def __init__(self, kind: str, x):
        self.kind, self.x = kind, x


def _kind(*vals: _V) -> str:
    kinds = {v.kind for v in vals}
    return "a" if "a" in kinds else ("s" if "s" in kinds else "c")


class _Engine:
    def __init__(self, arrays: dict[str, np.ndarray], s0: int):
        self.arrays, self.s0 = arrays, s0
        self.T = len(arrays["close"])

    # -------------------------------------------------------------- helpers
    def window(self, name: str, n) -> np.ndarray:
        n = max(1, int(n))
        if n > self.s0 + 1:
            raise NotVectorizable(f"window {n} longer than warmup")
        return sliding_window_view(self.arrays[name], n)[self.s0 - n + 1 : self.T - n + 1]

    @staticmethod
    def const_int(v: _V) -> int:
        if v.kind != "c":
            raise NotVectorizable("non-constant window argument")
        return int(v.x)

    @staticmethod
    def scalar(v: _V) -> _V:
        """Reference: float(x)."""
        if v.kind == "c":
            return _V("c", float(v.x))
        if v.kind == "s":
            return v
        if v.x.shape[1] == 1 and SIZE1_TO_FLOAT:
            return _V("s", v.x[:, 0])
        raise TypeError("only length-1 arrays can be converted to scalars")

    @staticmethod
    def array(v: _V) -> np.ndarray:
        """Reference: np.asarray(x) followed by len(x); len() of a scalar raises."""
        if v.kind != "a":
            raise TypeError("len() of unsized object")
        return v.x

    @staticmethod
    def bcast(v: _V, to_2d: bool):
        return v.x[:, None] if (to_2d and v.kind == "s") else v.x

    # -------------------------------------------------------------- tree walk
    def visit(self, node: ast.AST) -> _V:
        if isinstance(node, ast.Constant):
            return _V("c", node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self.visit(node.operand)
            return _V(v.kind, -v.x)
        if isinstance(node, ast.BinOp):
            a, b = self.visit(node.left), self.visit(node.right)
            kind = _kind(a, b)
            two_d = kind == "a"
            if type(node.op) in _ARITH:
                return _V(kind, _ARITH[type(node.op)](self.bcast(a, two_d), self.bcast(b, two_d)))
            if isinstance(node.op, ast.Div):
                if kind == "c":
                    return _V("c", float(a.x) / (abs(float(b.x)) + 1e-8))
                return _V(kind, self.bcast(a, two_d) / (np.abs(self.bcast(b, two_d)) + 1e-8))
            raise ValueError("unsupported operator")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [self.visit(a) for a in node.args]
            return self.call(node.func.id, args)
        raise ValueError(f"Unsupported DSL node: {ast.dump(node)}")

    def call(self, fn: str, args: list[_V]) -> _V:  # noqa: C901 (one branch per DSL operator)
        if fn in FIELDS:
            return _V("a", self.window(fn, self.const_int(args[0])))
        if fn == "returns":
            closes = self.window("close", self.const_int(args[0]) + 1)
            return _V("a", np.diff(closes, axis=1) / (closes[:, :-1] + 1e-8))
        if fn == "vwap":
            w = self.const_int(args[0])
            c, v = self.window("close", w), self.window("volume", w)
            return _V("s", np.sum(c * v, axis=1) / (np.sum(v, axis=1) + 1e-8))
        if fn == "diff":
            return _V("a", np.diff(self.array(args[0]), axis=1))
        if fn == "log_arr":
            return _V(args[0].kind, np.log(np.abs(np.asarray(args[0].x, dtype=float)) + 1e-8))
        if fn == "normalize":
            v = args[0]
            if v.kind == "a":
                a = v.x
                return _V("a", (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8))
            x = np.asarray(v.x, dtype=float)
            out = np.where(np.isfinite(x), 0.0, np.nan)   # (x - mean(x)) / (std(x) + 1e-8) for a scalar
            return _V(v.kind, float(out) if v.kind == "c" else out)
        if fn == "ema_arr":
            a = self.array(args[0])
            span = self.const_int(args[1])
            alpha = 2.0 / (span + 1)
            w = (1 - alpha) ** np.arange(a.shape[1] - 1, -1, -1)
            w /= w.sum() + 1e-8
            return _V("s", a @ w)
        if fn == "slice_arr":
            return _V("a", self.array(args[0])[:, -self.const_int(args[1]):])
        if fn in ("add_arr", "sub_arr", "mul_arr", "div_arr"):
            a, b = self.array(args[0]), self.array(args[1])
            n = min(a.shape[1], b.shape[1])
            a, b = a[:, -n:], b[:, -n:]
            if fn == "add_arr":
                return _V("a", a + b)
            if fn == "sub_arr":
                return _V("a", a - b)
            if fn == "mul_arr":
                return _V("a", a * b)
            return _V("a", a / (np.abs(b) + 1e-8))
        if fn in ("ts_mean", "ts_std", "ts_max", "ts_min", "ts_sum", "ts_skew", "ts_kurt", "last", "first"):
            a = self.array(args[0])
            if a.shape[1] == 0:
                return _V("c", 0.0)
            out = {
                "ts_mean": lambda: a.mean(axis=1),
                "ts_std": lambda: a.std(axis=1) + 1e-8,
                "ts_max": lambda: a.max(axis=1),
                "ts_min": lambda: a.min(axis=1),
                "ts_sum": lambda: a.sum(axis=1),
                "ts_skew": lambda: np.nan_to_num(_scipy_stats.skew(a, axis=1), nan=0.0, posinf=0.0, neginf=0.0),
                "ts_kurt": lambda: np.nan_to_num(_scipy_stats.kurtosis(a, axis=1), nan=0.0, posinf=0.0, neginf=0.0),
                "last": lambda: a[:, -1],
                "first": lambda: a[:, 0],
            }[fn]()
            return _V("s", out)
        if fn in ("corr", "cov"):
            a, b = self.array(args[0]), self.array(args[1])
            n = min(a.shape[1], b.shape[1])
            if n < 2:
                return _V("c", 0.0)
            a, b = a[:, -n:], b[:, -n:]
            da = a - a.mean(axis=1, keepdims=True)
            db = b - b.mean(axis=1, keepdims=True)
            fact = 1.0 / (n - 1)                              # np.cov, ddof=1
            cab = (da * db).sum(axis=1) * fact
            if fn == "cov":
                return _V("s", np.nan_to_num(cab, nan=0.0, posinf=0.0, neginf=0.0))
            sa = np.sqrt((da * da).sum(axis=1) * fact)
            sb = np.sqrt((db * db).sum(axis=1) * fact)
            r = np.clip(cab / sa / sb, -1.0, 1.0)             # np.corrcoef
            r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
            flat = (a.std(axis=1) <= 1e-12) | (b.std(axis=1) <= 1e-12)
            return _V("s", np.where(flat, 0.0, r))
        if fn == "zscore":
            s = self.scalar(args[0])
            v = args[1]
            if v.kind == "a":
                m, sd = v.x.mean(axis=1), v.x.std(axis=1)
            else:
                m = np.asarray(v.x, dtype=float)
                sd = np.where(np.isfinite(m), 0.0, np.nan)
            out = (s.x - m) / (sd + 1e-8)
            kind = _kind(s, v if v.kind != "a" else _V("s", None))
            return _V(kind, float(out) if kind == "c" else out)
        if fn == "rank":
            s = self.scalar(args[0])
            a = self.array(args[1])
            thr = s.x if s.kind == "c" else s.x[:, None]
            return _V("s", (a <= thr).sum(axis=1).astype(float) / float(a.shape[1] + 1))
        if fn in ("neg", "abs_s", "log_s", "tanh_s", "sign_s"):
            s = self.scalar(args[0])
            f = {"neg": np.negative, "abs_s": np.abs, "log_s": lambda x: np.log(np.abs(x) + 1e-8),
                 "tanh_s": np.tanh, "sign_s": np.sign}[fn]
            out = f(s.x)
            return _V(s.kind, float(out) if s.kind == "c" else out)
        if fn in ("add", "sub", "mul", "div"):
            a, b = self.scalar(args[0]), self.scalar(args[1])
            kind = _kind(a, b)
            if fn == "add":
                out = a.x + b.x
            elif fn == "sub":
                out = a.x - b.x
            elif fn == "mul":
                out = a.x * b.x
            else:
                out = a.x / (np.abs(b.x) + 1e-8)
            return _V(kind, float(out) if kind == "c" else out)
        raise ValueError(f"Unknown DSL operator: {fn}")

    def finalize(self, v: _V) -> np.ndarray:
        """Reference: float(_safe_num(value)) per bar."""
        R = self.T - self.s0
        if v.kind == "c":
            x = np.full(R, float(v.x))
        elif v.kind == "s":
            x = np.broadcast_to(np.asarray(v.x, dtype=float), (R,)).copy()
        else:
            x = self.scalar(v).x.astype(float)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _empty() -> pd.Series:
    return pd.Series([], index=pd.DatetimeIndex([]), dtype=float)


def evaluate_expr_series_fast(expr: str, bars: pd.DataFrame, *, warmup_bars: int = 240) -> pd.Series:
    """Drop-in replacement for quant_evolver.dsl.evaluator.evaluate_expr_series."""
    tree = ast.parse(expr.strip(), mode="eval")
    missing = [c for c in REQUIRED if c not in bars]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = bars[REQUIRED].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    s0 = max(0, int(warmup_bars) - 1)
    if s0 >= len(df):
        return _empty()
    engine = _Engine({c: df[c].to_numpy(dtype=float) for c in REQUIRED}, s0)
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = engine.finalize(engine.visit(tree.body))
    except NotVectorizable:
        return reference_expr_series(expr, bars, warmup_bars=warmup_bars)
    except Exception:
        return _empty()          # the reference fails on every bar and returns nothing
    out = pd.Series(values, index=pd.DatetimeIndex(df.index[s0:]), dtype=float)
    return out.replace([np.inf, -np.inf], np.nan).dropna()