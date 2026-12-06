"""Cross-sectional factor evaluation on a daily stock panel.

Factor values come from QuantEvolver's own DSL (``evaluate_expr_series``), so a formula means
exactly what it means inside QuantEvolver. The cross-sectional scoring is ours, so that we can:

  * keep only the stocks that were index members on each day (point-in-time universe),
  * put an execution lag between the signal and the return it is scored against,
  * return the full daily RankIC series (the acceptance gate needs it, not just a mean),
  * never read data after ``cfg.end`` (windows cannot leak into each other).

With ``universe=None, lag=0, warmup_bars=96`` this reproduces QuantEvolver's
``evaluate_cross_sectional_expr`` exactly; ``scripts/stage2_parity.py`` checks that.

Scoring at day t (one row of the daily series):
  factor f_i(t)      computed from bars up to and including day t
  target r_i(t)      close(t + lag + horizon) / close(t + lag) - 1   (per stock, on its trading days)
  rank_ic(t)         Spearman correlation of f(t) and r(t) across the stocks valid on day t
  ls(t)              mean target of the top 20% by factor minus the bottom 20%

Note: with horizon > 1 the daily targets overlap, so consecutive rank_ic values are correlated and
``rank_ic_t`` (QuantEvolver's "ICIR") overstates significance. The gate will handle that separately.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from quant_evolver.dsl.compiler import compile_expr
from quant_evolver.dsl.evaluator import evaluate_expr_series

OHLCV = ["open", "high", "low", "close", "volume"]
SUFFIX = "_1d.parquet"


@dataclass
class XSConfig:
    start: str
    end: str                      # inclusive; nothing after this date is read
    horizon: int = 5              # holding period in trading days
    lag: int = 1                  # trading days between signal and entry (0 = trade at the signal's close)
    universe: str | None = "csi300"   # point-in-time membership filter; None = no filter
    symbols: list[str] | None = None  # candidate stocks; None = all members of `universe` in the window
    warmup_bars: int = 252        # bars before the first factor value (QuantEvolver uses 96 for non-5-min bars)
    history_days: int = 420       # calendar days loaded before `start` for warmup
    min_symbols: int = 30         # skip days with fewer valid stocks
    min_times: int = 20           # minimum valid days for a valid result
    ls_frac: float = 0.2          # long-short quantile


@dataclass
class XSResult:
    expr: str
    valid: bool
    score: float
    summary: dict = field(default_factory=dict)
    daily: pd.DataFrame = field(default_factory=pd.DataFrame)   # index: date; columns: rank_ic, ls, n
    error: str | None = None
    seconds: float = 0.0


class Panel:
    """Daily bars stored as one parquet per stock ({SYMBOL}_1d.parquet) plus membership tables."""

    def __init__(self, data_dir: str | Path, cache: bool = True):
        self.data_dir = Path(data_dir)
        self.cache = cache
        self._bars: dict[str, pd.DataFrame] = {}
        self.membership: dict[str, pd.DataFrame] = {}
        for p in sorted(self.data_dir.glob("_membership_*.parquet")):
            m = pd.read_parquet(p)
            m["start"] = pd.to_datetime(m["start"])
            m["end"] = pd.to_datetime(m["end"])
            self.membership[p.stem.removeprefix("_membership_")] = m

    def symbols(self) -> list[str]:
        return sorted(p.name[: -len(SUFFIX)] for p in self.data_dir.glob(f"*{SUFFIX}"))

    def bars(self, symbol: str) -> pd.DataFrame:
        if symbol in self._bars:
            return self._bars[symbol]
        df = pd.read_parquet(self.data_dir / f"{symbol}{SUFFIX}")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        if self.cache:
            self._bars[symbol] = df
        return df

    def members(self, index: str, start, end) -> list[str]:
        """Stocks that were in `index` at any time in [start, end]."""
        m = self.membership[index]
        sel = m[(m["start"] <= pd.Timestamp(end)) & (m["end"] >= pd.Timestamp(start))]
        return sorted(sel["symbol"].unique())

    def member_mask(self, index: str, dates: pd.DatetimeIndex, symbols) -> pd.DataFrame:
        """Boolean [dates x symbols]: True where the stock was an index member on that day."""
        mask = pd.DataFrame(False, index=dates, columns=list(symbols))
        m = self.membership[index]
        for row in m[m["symbol"].isin(mask.columns)].itertuples(index=False):
            inside = (dates >= row.start) & (dates <= row.end)
            mask.loc[inside, row.symbol] = True
        return mask


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Same as QuantEvolver's _spearman_corr: Pearson correlation of average ranks."""
    xr = x.rank(method="average")
    yr = y.rank(method="average")
    if float(xr.std(ddof=0)) <= 1e-12 or float(yr.std(ddof=0)) <= 1e-12:
        return float("nan")
    return float(xr.corr(yr))


def _invalid(expr: str, error: str, t0: float) -> XSResult:
    return XSResult(expr=expr, valid=False, score=-1.0, error=error, seconds=time.time() - t0)


def evaluate(expr: str, cfg: XSConfig, panel: Panel) -> XSResult:
    t0 = time.time()
    try:
        compile_expr(expr, warmup_param=cfg.warmup_bars)   # same format check QuantEvolver uses
    except Exception as e:
        return _invalid(expr, f"format_error: {e}", t0)

    start, end = pd.Timestamp(cfg.start), pd.Timestamp(cfg.end)
    lo = start - pd.Timedelta(days=cfg.history_days)
    if cfg.symbols:
        syms = list(cfg.symbols)
    elif cfg.universe:
        syms = panel.members(cfg.universe, start, end)
    else:
        syms = panel.symbols()

    fac: dict[str, pd.Series] = {}
    fwd: dict[str, pd.Series] = {}
    for sym in syms:
        try:
            b = panel.bars(sym)
            b = b.loc[(b.index >= lo) & (b.index <= end), OHLCV].astype(float)
            b = b.replace([np.inf, -np.inf], np.nan).dropna()
            if b.empty:
                continue
            f = evaluate_expr_series(expr, b, warmup_bars=cfg.warmup_bars)
            f = f[f.index >= start]
            c = b["close"]
            r = c.shift(-(cfg.horizon + cfg.lag)) / c.shift(-cfg.lag) - 1.0
            r = r[r.index >= start]
            if f.empty or r.empty:
                continue
            fac[sym] = f.astype(float)
            fwd[sym] = r.astype(float)
        except Exception:
            continue

    if len(fac) < cfg.min_symbols:
        return _invalid(expr, f"too few symbols with data: {len(fac)}", t0)

    F = pd.DataFrame(fac).replace([np.inf, -np.inf], np.nan)
    R = pd.DataFrame(fwd).replace([np.inf, -np.inf], np.nan)
    common = F.index.intersection(R.index)
    cols = [c for c in F.columns if c in R.columns]
    F, R = F.loc[common, cols], R.loc[common, cols]
    if cfg.universe:
        F = F.where(panel.member_mask(cfg.universe, F.index, cols))

    rows = []
    Fv, Rv = F.to_numpy(), R.to_numpy()
    for i, ts in enumerate(F.index):
        x, y = Fv[i], Rv[i]
        ok = ~np.isnan(x) & ~np.isnan(y)
        n = int(ok.sum())
        if n < cfg.min_symbols:
            continue
        xs, ys = x[ok], y[ok]
        ric = _spearman(pd.Series(xs), pd.Series(ys))
        if not np.isfinite(ric):
            continue
        q = max(1, int(n * cfg.ls_frac))
        order = np.argsort(xs, kind="quicksort")
        ls = float(ys[order[-q:]].mean() - ys[order[:q]].mean())
        rows.append((ts, ric, ls, n))

    daily = pd.DataFrame(rows, columns=["date", "rank_ic", "ls", "n"]).set_index("date")
    if len(daily) < cfg.min_times:
        return _invalid(expr, f"too few valid days: {len(daily)}", t0)

    arr = daily["rank_ic"].to_numpy()
    ls_arr = daily["ls"].to_numpy()
    mean_ric, std_ric = float(np.mean(arr)), float(np.std(arr))
    icir = mean_ric / (std_ric + 1e-8) * np.sqrt(len(arr))        # QuantEvolver's "ICIR" (a t-statistic)
    score = float(np.clip(mean_ric * 5.0 + 0.02 * np.tanh(icir), -1.0, 1.0))  # QuantEvolver's reward
    summary = {
        "rank_ic_mean": mean_ric,
        "rank_ic_std": std_ric,
        "rank_ic_t": float(icir),
        "ls_mean": float(np.mean(ls_arr)),
        "ls_t": float(np.mean(ls_arr) / (np.std(ls_arr) + 1e-8) * np.sqrt(len(ls_arr))),
        "valid_days": int(len(arr)),
        "symbols_used": int(len(cols)),
        "mean_symbols_per_day": float(daily["n"].mean()),
        **{k: v for k, v in asdict(cfg).items() if k != "symbols"},
    }
    return XSResult(expr=expr, valid=True, score=score, summary=summary, daily=daily, seconds=time.time() - t0)