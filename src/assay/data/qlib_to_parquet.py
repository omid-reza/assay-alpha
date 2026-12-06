"""Convert Qlib-format China A-share daily data into one parquet file per stock.

Source: the community release of chenditc/investment_data (Qlib .bin format).

Output (in --out):
  {SYMBOL}_1d.parquet        one file per stock, DatetimeIndex "date" (midnight),
                             columns open, high, low, close, volume (+ extras)
  _membership_{index}.parquet  point-in-time index membership: symbol, start, end
  _manifest.json             provenance and sanity statistics

Notes on the source fields (Qlib convention):
  open/high/low/close are split- and dividend-adjusted prices (raw price * factor),
  volume is adjusted to match (raw volume / factor), amount is the raw traded value.
  Rows with a missing close or a non-positive volume (suspension days) are dropped.

Usage:
  python -m assay.data.qlib_to_parquet \
      --qlib-dir /scratch/omidreza/assay-alpha/data/raw/qlib_cn \
      --out /scratch/omidreza/assay-alpha/data/cn_daily \
      --index csi300
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
EXTRAS = ["amount", "vwap", "factor", "change"]


def read_calendar(qlib_dir: Path) -> pd.DatetimeIndex:
    days = (qlib_dir / "calendars" / "day.txt").read_text().split()
    return pd.DatetimeIndex(pd.to_datetime(days), name="date")


def read_membership(qlib_dir: Path, index: str) -> pd.DataFrame:
    path = qlib_dir / "instruments" / f"{index}.txt"
    df = pd.read_csv(path, sep="\t", header=None, names=["symbol", "start", "end"], dtype=str)
    df["symbol"] = df["symbol"].str.strip().str.upper()
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    df["index"] = index
    return df


def read_bin(path: Path, calendar: pd.DatetimeIndex) -> pd.Series | None:
    """Qlib .bin layout: float32 [start_index_into_calendar, v0, v1, ...]."""
    raw = np.fromfile(path, dtype="<f4")
    if raw.size < 2:
        return None
    start = int(raw[0])
    values = raw[1:].astype("float64")
    dates = calendar[start : start + len(values)]
    if len(dates) < len(values):  # file runs past the calendar; keep the overlap
        values = values[: len(dates)]
    return pd.Series(values, index=dates)


def load_symbol(qlib_dir: Path, symbol: str, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame | None, str]:
    feat_dir = qlib_dir / "features" / symbol.lower()
    if not feat_dir.is_dir():
        return None, "missing_dir"
    cols: dict[str, pd.Series] = {}
    for field in OHLCV + EXTRAS:
        path = feat_dir / f"{field}.day.bin"
        if path.exists():
            s = read_bin(path, calendar)
            if s is not None:
                cols[field] = s
    if any(f not in cols for f in OHLCV):
        return None, "missing_ohlcv"
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    df = df[df["close"].notna() & df["volume"].notna() & (df["volume"] > 0)]
    if df.empty:
        return None, "empty"
    return df, "ok"


def change_check(df: pd.DataFrame) -> float | None:
    """Median |pct_change(close) - change|; small means the adjusted closes are consistent."""
    if "change" not in df:
        return None
    diff = (df["close"].pct_change() - df["change"]).abs().dropna()
    return float(diff.median()) if len(diff) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qlib-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--index", nargs="+", default=["csi300"], help="Qlib instrument files to take symbols from")
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N symbols (for a quick test)")
    args = ap.parse_args()

    t0 = time.time()
    qlib_dir: Path = args.qlib_dir
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    calendar = read_calendar(qlib_dir)
    memberships = [read_membership(qlib_dir, ix) for ix in args.index]
    for m in memberships:
        ix = m["index"].iloc[0]
        m.drop(columns="index").to_parquet(out / f"_membership_{ix}.parquet", index=False)

    symbols = sorted(set(pd.concat(memberships)["symbol"]))
    if args.limit:
        symbols = symbols[: args.limit]

    status: dict[str, list[str]] = {}
    checks: list[float] = []
    first_dates, last_dates, n_rows = [], [], 0
    for i, sym in enumerate(symbols, 1):
        df, st = load_symbol(qlib_dir, sym, calendar)
        status.setdefault(st, []).append(sym)
        if df is not None:
            df.to_parquet(out / f"{sym}_1d.parquet")
            c = change_check(df)
            if c is not None:
                checks.append(c)
            first_dates.append(df.index.min())
            last_dates.append(df.index.max())
            n_rows += len(df)
        if i % 100 == 0 or i == len(symbols):
            print(f"[{i}/{len(symbols)}] ok={len(status.get('ok', []))} ({time.time() - t0:.0f}s)", flush=True)

    release_file = qlib_dir.parent / "RELEASE.txt"
    manifest = {
        "source_dir": str(qlib_dir),
        "release": release_file.read_text().strip() if release_file.exists() else None,
        "indices": args.index,
        "calendar": [str(calendar.min().date()), str(calendar.max().date()), int(len(calendar))],
        "n_symbols_requested": len(symbols),
        "status_counts": {k: len(v) for k, v in status.items()},
        "not_written": {k: v for k, v in status.items() if k != "ok"},
        "rows_written": int(n_rows),
        "first_date": str(min(first_dates).date()) if first_dates else None,
        "last_date": str(max(last_dates).date()) if last_dates else None,
        "change_check_median_of_medians": float(np.median(checks)) if checks else None,
        "change_check_worst": float(np.max(checks)) if checks else None,
        "fields": OHLCV + EXTRAS,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "assay.data.qlib_to_parquet",
        "seconds": round(time.time() - t0, 1),
    }
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "not_written"}, indent=2))


if __name__ == "__main__":
    main()