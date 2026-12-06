"""A faster drop-in for xs_eval.evaluate when many formulas are scored on the same few windows.

xs_eval.evaluate prepares every stock again for each formula: it slices and cleans the stock's bars,
computes its forward returns, aligns everything into a date x stock table and builds the membership
mask. For a 1-year window that preparation is most of the time. WindowEvaluator prepares each window
once (per process), keeps it, and per formula runs only the formula itself and the scoring.

It returns exactly what xs_eval.evaluate returns (tests/test_window_eval.py checks every formula in
PARITY_EXPRS, with and without the index filter, including the fallback to QuantEvolver's per-bar
evaluator). It is used by the miner's reward (Ledger(evaluator=WindowEvaluator())); the gate and the
measurement code keep using xs_eval.evaluate.
"""
from __future__ import annotations

import ast
import time
import warnings
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from quant_evolver.dsl.compiler import compile_expr

from assay.eval.fast_dsl import REQUIRED, NotVectorizable, _Engine, reference_expr_series
from assay.eval.xs_eval import OHLCV, Panel, XSConfig, XSResult, _invalid, _row_spearman
from assay.eval.xs_eval import evaluate as _evaluate


@dataclass
class _Stock:
    df: pd.DataFrame            # cleaned bars in [start - history_days, end] (what evaluate() feeds the engine)
    arrays: dict                # the same bars as float arrays, one per field
    k: int                      # number of bars before `start`
    pos: np.ndarray             # row in the window calendar of each bar from `start` on


@dataclass
class _Window:
    syms: list
    stocks: list                # _Stock, or None when the stock has no usable data in the window
    cal: pd.DatetimeIndex       # every date in [start, end] on which some stock has a bar
    R: np.ndarray               # forward returns, cal x syms
    mask: np.ndarray | None     # index membership, cal x syms


class WindowEvaluator:
    """Callable with the same signature and result as xs_eval.evaluate(expr, cfg, panel)."""

    def __init__(self, max_windows: int = 32):
        self.max_windows = max_windows
        self._windows: OrderedDict = OrderedDict()

    # ------------------------------------------------------------------ preparation (once per window)
    def _key(self, cfg: XSConfig, panel: Panel) -> tuple:
        return (id(panel), cfg.start, cfg.end, cfg.history_days, cfg.horizon, cfg.lag, cfg.universe,
                tuple(cfg.symbols) if cfg.symbols else None)

    def _prepare(self, cfg: XSConfig, panel: Panel) -> _Window:
        start, end = pd.Timestamp(cfg.start), pd.Timestamp(cfg.end)
        lo = start - pd.Timedelta(days=cfg.history_days)
        if cfg.symbols:
            syms = list(cfg.symbols)
        elif cfg.universe:
            syms = panel.members(cfg.universe, start, end)
        else:
            syms = panel.symbols()

        stocks, rets = [], []
        for sym in syms:
            try:
                b = panel.bars(sym)
                b = b.loc[(b.index >= lo) & (b.index <= end), OHLCV].astype(float)
                b = b.replace([np.inf, -np.inf], np.nan).dropna()
                if b.empty:
                    raise ValueError("no bars")
                c = b["close"]
                r = c.shift(-(cfg.horizon + cfg.lag)) / c.shift(-cfg.lag) - 1.0
                k = int(np.searchsorted(b.index.values, start.to_datetime64(), side="left"))
                if k >= len(b):                     # no bar from `start` on: evaluate() skips the stock
                    raise ValueError("no bars in the window")
                arrays = {c_: b[c_].to_numpy(dtype=float) for c_ in REQUIRED}
                stocks.append(_Stock(df=b, arrays=arrays, k=k, pos=np.empty(0, dtype=np.int64)))
                rets.append(r.iloc[k:])
            except Exception:
                stocks.append(None)
                rets.append(None)

        dates = [r.index.values for r in rets if r is not None]
        cal = pd.DatetimeIndex(np.unique(np.concatenate(dates))) if dates else pd.DatetimeIndex([])
        R = np.full((len(cal), len(syms)), np.nan)
        for j, (st, r) in enumerate(zip(stocks, rets)):
            if st is None:
                continue
            st.pos = np.searchsorted(cal.values, r.index.values)
            v = r.to_numpy(dtype=float)
            R[st.pos, j] = np.where(np.isinf(v), np.nan, v)
        mask = panel.member_mask(cfg.universe, cal, syms).to_numpy() if cfg.universe and len(cal) else None
        return _Window(syms=syms, stocks=stocks, cal=cal, R=R, mask=mask)

    def _window(self, cfg: XSConfig, panel: Panel) -> _Window:
        key = self._key(cfg, panel)
        if key in self._windows:
            self._windows.move_to_end(key)
            return self._windows[key]
        w = self._prepare(cfg, panel)
        self._windows[key] = w
        while len(self._windows) > self.max_windows:
            self._windows.popitem(last=False)
        return w

    # ------------------------------------------------------------------ one formula
    def __call__(self, expr: str, cfg: XSConfig, panel: Panel) -> XSResult:
        if cfg.engine != "fast":
            return _evaluate(expr, cfg, panel)
        t0 = time.time()
        try:
            compile_expr(expr, warmup_param=cfg.warmup_bars)
        except Exception as e:
            return _invalid(expr, f"format_error: {e}", t0)
        w = self._window(cfg, panel)
        start = pd.Timestamp(cfg.start)
        s0 = max(0, int(cfg.warmup_bars) - 1)
        try:
            tree = ast.parse(expr.strip(), mode="eval")
        except Exception:
            tree = None

        T, S = len(w.cal), len(w.syms)
        F = np.full((T, S), np.nan)
        present = np.zeros(T, dtype=bool)
        included = np.zeros(S, dtype=bool)
        for j, st in enumerate(w.stocks):
            if st is None or tree is None:
                continue
            n = len(st.df)
            try:
                if s0 >= n:                        # fewer bars than the warmup: no factor values
                    continue
                try:
                    engine = _Engine(st.arrays, s0)
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        values = engine.finalize(engine.visit(tree.body))
                    first = max(s0, st.k)          # factor values from `start` on
                    vals = values[first - s0:]
                    rows = st.pos[first - st.k:]
                except NotVectorizable:            # same fallback as fast_dsl: QuantEvolver's evaluator
                    ser = reference_expr_series(expr, st.df, warmup_bars=cfg.warmup_bars)
                    ser = ser[ser.index >= start]
                    vals = ser.to_numpy(dtype=float)
                    rows = np.searchsorted(w.cal.values, ser.index.values)
            except Exception:
                continue
            if len(vals) == 0:
                continue
            F[rows, j] = np.where(np.isinf(vals), np.nan, vals)
            present[rows] = True
            included[j] = True

        if included.sum() < cfg.min_symbols:
            return _invalid(expr, f"too few symbols with data: {int(included.sum())}", t0)

        dates = w.cal[present]
        Fv = F[present][:, included]
        Rv = w.R[present][:, included]
        if w.mask is not None:
            Fv = np.where(w.mask[present][:, included], Fv, np.nan)

        # ---- from here on: the same scoring as xs_eval.evaluate ----
        rows_out = []
        ric_all, n_all = _row_spearman(Fv, Rv)
        for i in np.flatnonzero((n_all >= cfg.min_symbols) & np.isfinite(ric_all)):
            ok = ~np.isnan(Fv[i]) & ~np.isnan(Rv[i])
            xs, ys = Fv[i, ok], Rv[i, ok]
            n = int(n_all[i])
            q = max(1, int(n * cfg.ls_frac))
            order = np.argsort(xs, kind="quicksort")
            ls = float(ys[order[-q:]].mean() - ys[order[:q]].mean())
            rows_out.append((dates[i], float(ric_all[i]), ls, n))

        daily = pd.DataFrame(rows_out, columns=["date", "rank_ic", "ls", "n"]).set_index("date")
        if len(daily) < cfg.min_times:
            return _invalid(expr, f"too few valid days: {len(daily)}", t0)

        arr = daily["rank_ic"].to_numpy()
        ls_arr = daily["ls"].to_numpy()
        mean_ric, std_ric = float(np.mean(arr)), float(np.std(arr))
        icir = mean_ric / (std_ric + 1e-8) * np.sqrt(len(arr))
        score = float(np.clip(mean_ric * 5.0 + 0.02 * np.tanh(icir), -1.0, 1.0))
        summary = {
            "rank_ic_mean": mean_ric,
            "rank_ic_std": std_ric,
            "rank_ic_t": float(icir),
            "ls_mean": float(np.mean(ls_arr)),
            "ls_t": float(np.mean(ls_arr) / (np.std(ls_arr) + 1e-8) * np.sqrt(len(ls_arr))),
            "valid_days": int(len(arr)),
            "symbols_used": int(included.sum()),
            "mean_symbols_per_day": float(daily["n"].mean()),
            **{k: v for k, v in asdict(cfg).items() if k != "symbols"},
        }
        return XSResult(expr=expr, valid=True, score=score, summary=summary, daily=daily,
                        seconds=time.time() - t0)