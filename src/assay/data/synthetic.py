"""Synthetic markets with a known truth, built from the real daily panel.

barren  Each day, the daily moves of all stocks trading that day are shuffled between those stocks, and each
        stock's price path is rebuilt from the moves it receives:
            move    = (open, high, low, close) / previous close      (taken from a randomly chosen stock)
            new bar = previous synthetic close * move
        Market-wide behaviour (crashes, rallies, how spread out returns are on each day) is kept, but a stock's
        next move is a random draw from the next day's cross-section, so nothing in its past can predict it
        relative to other stocks. Every factor's true RankIC is zero.
        Volume is each stock's real volume, which carries no information about the synthetic prices.

salted  The same shuffle (same seed, same draws) plus one planted signal of known strength. Each day a stock's
        close-to-close move gets an extra
            beta_d * z_i(k-2)
        where z_i(k-2) is the cross-sectional normal score of g_i computed on the salted path two trading days
        earlier, and g is the DSL formula   neg(ts_std(returns(20)))   (low volatility).
        beta_d = ic * sd_d / sqrt(1 - ic^2), with sd_d the cross-sectional std of that day's base moves, so that
        corr(z_i(k-2), move_i(k)) = ic. In evaluator terms: the factor at day t predicts the return from
        close t+1 to close t+2 (lag 1, horizon 1) with Pearson correlation `ic`.

Both keep the real calendar, trading days, suspensions, index membership and the first bar of every stock.

Usage:
  python -m assay.data.synthetic --src data/cn_daily --out data/synth/barren_s1 --seed 1
  python -m assay.data.synthetic --src data/cn_daily --out data/synth/salted_ic0.03_s1 --seed 1 --ic 0.03
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OHLCV = ["open", "high", "low", "close", "volume"]
SUFFIX = "_1d.parquet"
PLANTED_EXPR = "neg(ts_std(returns(20)))"
G_WINDOW = 20


def load_matrices(src: Path) -> tuple[pd.DatetimeIndex, list[str], dict[str, np.ndarray]]:
    files = sorted(src.glob(f"*{SUFFIX}"))
    symbols = [f.name[: -len(SUFFIX)] for f in files]
    frames = [pd.read_parquet(f, columns=OHLCV) for f in files]
    dates = pd.DatetimeIndex(sorted(set().union(*[set(f.index) for f in frames])), name="date")
    mats = {c: np.full((len(dates), len(symbols)), np.nan) for c in OHLCV}
    for j, df in enumerate(frames):
        rows = dates.get_indexer(pd.DatetimeIndex(df.index))
        for c in OHLCV:
            mats[c][rows, j] = df[c].to_numpy(dtype=float)
    return dates, symbols, mats


def normal_scores(x: np.ndarray) -> np.ndarray:
    r = stats.rankdata(x, method="average")
    return stats.norm.ppf((r - 0.5) / len(x))


def build(mats: dict[str, np.ndarray], seed: int, ic: float) -> tuple[dict[str, np.ndarray], dict]:
    O, H, L, C, V = (mats[c] for c in OHLCV)
    T, N = C.shape
    rng = np.random.default_rng(seed)
    out = {c: np.full((T, N), np.nan) for c in ["open", "high", "low", "close"]}
    prev_real = np.full(N, np.nan)
    prev_syn = np.full(N, np.nan)
    buf = np.full((N, G_WINDOW + 1), np.nan)   # last G_WINDOW+1 salted closes per stock
    cnt = np.zeros(N, dtype=int)
    zq = np.full((N, 2), np.nan)               # [z two trading days ago, z one trading day ago]
    betas, planted_days = [], 0
    beta_scale = ic / np.sqrt(1.0 - ic * ic) if ic > 0 else 0.0

    for t in range(T):
        valid = np.isfinite(O[t]) & np.isfinite(H[t]) & np.isfinite(L[t]) & np.isfinite(C[t]) & np.isfinite(V[t])
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        has_prev = np.isfinite(prev_real[idx])
        new, old = idx[~has_prev], idx[has_prev]

        for c, src in (("open", O), ("high", H), ("low", L), ("close", C)):   # first bar: keep the real one
            out[c][t, new] = src[t, new]
        prev_syn[new] = C[t, new]

        if old.size:
            pr = prev_real[old]
            moves = np.vstack([O[t, old] / pr, H[t, old] / pr, L[t, old] / pr, C[t, old] / pr])
            mo, mh, ml, mc = moves[:, rng.permutation(old.size)]
            if ic > 0:
                z = zq[old, 0]
                has_z = np.isfinite(z)
                if has_z.sum() >= 2:
                    beta = beta_scale * float(np.std(mc - 1.0))
                    mc = mc + np.where(has_z, beta * z, 0.0)
                    betas.append(beta)
                    planted_days += 1
                mc = np.maximum(mc, 0.05)
            ps = prev_syn[old]
            out["open"][t, old] = ps * mo
            out["high"][t, old] = ps * np.maximum.reduce([mh, mo, mc])
            out["low"][t, old] = ps * np.minimum.reduce([ml, mo, mc])
            out["close"][t, old] = ps * mc
            prev_syn[old] = ps * mc
        prev_real[idx] = C[t, idx]

        if ic > 0:   # g = neg(ts_std(returns(20))) on the salted path, exactly as the DSL computes it
            buf[idx, :-1] = buf[idx, 1:]
            buf[idx, -1] = out["close"][t, idx]
            cnt[idx] += 1
            zq[idx, 0] = zq[idx, 1]
            zq[idx, 1] = np.nan
            ready = idx[cnt[idx] >= G_WINDOW + 1]
            if ready.size >= 2:
                cl = buf[ready]
                rets = np.diff(cl, axis=1) / (cl[:, :-1] + 1e-8)
                g = -(rets.std(axis=1) + 1e-8)
                zq[ready, 1] = normal_scores(g)

    info = {
        "planted_days": planted_days,
        "beta_mean": float(np.mean(betas)) if betas else 0.0,
        "beta_median": float(np.median(betas)) if betas else 0.0,
    }
    out["volume"] = V
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="real panel (output of qlib_to_parquet)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ic", type=float, default=0.0, help="planted correlation; 0 = barren")
    args = ap.parse_args()
    if not 0.0 <= args.ic < 0.5:
        raise SystemExit("--ic must be in [0, 0.5)")

    t0 = time.time()
    dates, symbols, mats = load_matrices(args.src)
    print(f"loaded {len(symbols)} stocks x {len(dates)} days ({time.time() - t0:.0f}s)", flush=True)
    out, info = build(mats, args.seed, args.ic)
    print(f"built ({time.time() - t0:.0f}s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = 0
    for j, sym in enumerate(symbols):
        df = pd.DataFrame({c: out[c][:, j] for c in OHLCV}, index=dates).dropna()
        if len(df):
            df.to_parquet(args.out / f"{sym}{SUFFIX}")
            rows += len(df)
    for m in args.src.glob("_membership_*.parquet"):
        shutil.copy(m, args.out / m.name)

    manifest = {
        "kind": "salted" if args.ic > 0 else "barren",
        "seed": args.seed,
        "ic": args.ic,
        "planted_expr": PLANTED_EXPR if args.ic > 0 else None,
        "planted_target": "return from close t+1 to close t+2 (lag 1, horizon 1)" if args.ic > 0 else None,
        "source": str(args.src),
        "stocks": len(symbols),
        "days": len(dates),
        "rows": rows,
        **info,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "assay.data.synthetic",
        "seconds": round(time.time() - t0, 1),
    }
    (args.out / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()