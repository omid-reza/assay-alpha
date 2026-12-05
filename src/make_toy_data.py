# Random-walk 1-minute bars with no signal: a mini "barren" market
# usage: python scripts/make_toy_data.py [seed] [symbol]
import sys
from pathlib import Path
import numpy as np
import pandas as pd

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
symbol = sys.argv[2] if len(sys.argv) > 2 else "ASSET"

rng = np.random.default_rng(seed)
idx = pd.date_range("2024-01-01", "2024-02-01", freq="1min", inclusive="left")
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0005, len(idx))))
open_ = np.r_[close[0], close[:-1]]
wick = np.abs(rng.normal(0, 0.0003, len(idx))) * close
df = pd.DataFrame({
    "open": open_,
    "high": np.maximum(open_, close) + wick,
    "low": np.minimum(open_, close) - wick,
    "close": close,
    "volume": rng.integers(100, 1000, len(idx)).astype(float),
}, index=idx)

data_dir = Path("/scratch/omidreza/assay-alpha/data")
data_dir.mkdir(parents=True, exist_ok=True)
out = data_dir / f"{symbol}_1m.parquet"
df.to_parquet(out)
print(f"wrote {out}", df.shape, df.index.min(), df.index.max())