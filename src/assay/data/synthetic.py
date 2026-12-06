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
        beta_d = strength * sd_d, with sd_d the cross-sectional std of that day's base moves.

        `strength` is calibrated so that the planted signal has the requested *rank* IC, because that is what
        the evaluator measures. (Setting a Pearson correlation is not enough: daily A-share moves are fat-tailed,
        with +/-10% limit days, so the same Pearson correlation gives a much larger rank IC.) Calibration runs
        the generator up to three times with the same seed and measures, every day, among that day's index
        members: Spearman(z, salted move) - Spearman(z, base move). The mean of this daily lift is matched to
        --ic. In evaluator terms: the factor at day t predicts the return from close t+1 to close t+2
        (lag 1, horizon 1) with rank IC equal to --ic, on average over the days.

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


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(stats.rankdata(a), stats.rankdata(b))[0, 1])


def member_mask(src: Path, dates: pd.DatetimeIndex, symbols: list[str], universe: str) -> np.ndarray | None:
    """Boolean [days x stocks]: index membership on each day (None if the membership table is missing)."""
    path = src / f"_membership_{universe}.parquet"
    if not path.exists():
        return None
    m = pd.read_parquet(path)
    col = {s: j for j, s in enumerate(symbols)}
    mask = np.zeros((len(dates), len(symbols)), dtype=bool)
    for row in m.itertuples(index=False):
        j = col.get(row.symbol)
        if j is not None:
            mask[(dates >= pd.Timestamp(row.start)) & (dates <= pd.Timestamp(row.end)), j] = True
    return mask


def build(mats: dict[str, np.ndarray], seed: int, strength: float,
          members: np.ndarray | None = None, min_lift_stocks: int = 30) -> tuple[dict[str, np.ndarray], dict]:
    """One pass of the generator. strength = 0 gives the barren market.

    info["lift"] is the mean over days of Spearman(z, salted move) - Spearman(z, base move), computed among the
    day's index members (all stocks if `members` is None) that received a planted term."""
    O, H, L, C, V = (mats[c] for c in OHLCV)
    T, N = C.shape
    rng = np.random.default_rng(seed)
    out = {c: np.full((T, N), np.nan) for c in ["open", "high", "low", "close"]}
    prev_real = np.full(N, np.nan)
    prev_syn = np.full(N, np.nan)
    buf = np.full((N, G_WINDOW + 1), np.nan)   # last G_WINDOW+1 salted closes per stock
    cnt = np.zeros(N, dtype=int)
    zq = np.full((N, 2), np.nan)               # [z two trading days ago, z one trading day ago]
    betas, lifts, planted_days = [], [], 0
    plant = strength > 0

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
            if plant:
                z = zq[old, 0]
                has_z = np.isfinite(z)
                if has_z.sum() >= 2:
                    beta = strength * float(np.std(mc - 1.0))
                    base = mc
                    mc = np.maximum(mc + np.where(has_z, beta * z, 0.0), 0.05)
                    betas.append(beta)
                    planted_days += 1
                    sel = has_z if members is None else (has_z & members[t, old])
                    if sel.sum() >= min_lift_stocks:
                        lifts.append(_spearman(z[sel], mc[sel]) - _spearman(z[sel], base[sel]))
            ps = prev_syn[old]
            out["open"][t, old] = ps * mo
            out["high"][t, old] = ps * np.maximum.reduce([mh, mo, mc])
            out["low"][t, old] = ps * np.minimum.reduce([ml, mo, mc])
            out["close"][t, old] = ps * mc
            prev_syn[old] = ps * mc
        prev_real[idx] = C[t, idx]

        if plant:   # g = neg(ts_std(returns(20))) on the salted path, exactly as the DSL computes it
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
        "strength": strength,
        "planted_days": planted_days,
        "lift_days": len(lifts),
        "lift": float(np.mean(lifts)) if lifts else 0.0,
        "beta_mean": float(np.mean(betas)) if betas else 0.0,
        "beta_median": float(np.median(betas)) if betas else 0.0,
    }
    out["volume"] = V
    return out, info


def make_market(mats: dict[str, np.ndarray], seed: int, target_rank_ic: float,
                members: np.ndarray | None = None, max_passes: int = 3, tol: float = 0.02):
    """Barren market (target 0) or salted market calibrated to `target_rank_ic` (rank IC, lag 1, horizon 1)."""
    if target_rank_ic <= 0:
        out, info = build(mats, seed, 0.0, members)
        return out, {**info, "passes": 1}
    strength = target_rank_ic / np.sqrt(1.0 - target_rank_ic ** 2)     # normal-theory starting point
    history = []
    for k in range(1, max_passes + 1):
        out, info = build(mats, seed, strength, members)
        history.append({"strength": strength, "lift": info["lift"]})
        print(f"  calibration pass {k}: strength {strength:.5f} -> rank-IC lift {info['lift']:.5f} "
              f"(target {target_rank_ic})", flush=True)
        if info["lift"] <= 0 or abs(info["lift"] - target_rank_ic) <= tol * target_rank_ic:
            break
        strength *= target_rank_ic / info["lift"]          # the lift is close to linear in strength
    return out, {**info, "passes": len(history), "calibration": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="real panel (output of qlib_to_parquet)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ic", type=float, default=0.0,
                    help="target rank IC of the planted signal (lag 1, horizon 1, among index members); 0 = barren")
    ap.add_argument("--universe", default="csi300", help="index whose members are used for calibration")
    args = ap.parse_args()
    if not 0.0 <= args.ic < 0.5:
        raise SystemExit("--ic must be in [0, 0.5)")

    t0 = time.time()
    dates, symbols, mats = load_matrices(args.src)
    print(f"loaded {len(symbols)} stocks x {len(dates)} days ({time.time() - t0:.0f}s)", flush=True)
    members = member_mask(args.src, dates, symbols, args.universe)
    out, info = make_market(mats, args.seed, args.ic, members)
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
        "target_rank_ic": args.ic,
        "achieved_rank_ic": info["lift"] if args.ic > 0 else 0.0,
        "calibration_universe": args.universe,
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