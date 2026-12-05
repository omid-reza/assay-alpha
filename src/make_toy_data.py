# Random-walk 1-minute bars with no signal: a mini "barren" market
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(0)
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
Path("/scratch/omidreza/assay-alpha/data").mkdir(exist_ok=True)
df.to_parquet("/scratch/omidreza/assay-alpha/data/ASSET_1m.parquet")
print(df.shape, df.index.min(), df.index.max())
