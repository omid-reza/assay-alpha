#!/bin/bash
#SBATCH -J stage1-followup
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH -t 0-00:20:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage1_followup_%j.out

cd /scratch/omidreza/assay-alpha
source scripts/env.sh

QE=src/third-party/QuantEvolver
R=outputs/runs
DATA=/scratch/omidreza/assay-alpha/data
F='div(ts_mean(returns(60)), ts_std(returns(60)))'
OPTS="--data-dir $DATA --bar-minutes 5 --start-date 2024-01-01 --end-date 2024-02-01"

{
echo "== E: where does hdf5's numexpr come from? =="
echo "EBPYTHONPREFIXES=$EBPYTHONPREFIXES"
echo "PYTHONPATH=$PYTHONPATH"
module list 2>&1
python -c "import sys; print('hdf5 paths on sys.path:', [p for p in sys.path if 'hdf5' in p])"
grep -n "module load\|EBPYTHONPREFIXES\|PYTHONPATH" scripts/env.sh

echo "== D1: are ASSET and NOISE1 the same data? =="
md5sum $DATA/*.parquet
python - <<'EOF'
import numpy as np, pandas as pd
d = "/scratch/omidreza/assay-alpha/data"
a = pd.read_parquet(f"{d}/ASSET_1m.parquet")["close"]
n = pd.read_parquet(f"{d}/NOISE1_1m.parquet")["close"]
ra, rn = np.log(a).diff().dropna(), np.log(n).diff().dropna()
print("corr(ASSET, NOISE1 returns) =", round(float(np.corrcoef(ra, rn)[0, 1]), 4))
print("first closes ASSET :", a.iloc[:3].round(4).tolist())
print("first closes NOISE1:", n.iloc[:3].round(4).tolist())
EOF

echo "== D2: is there a cache in the evaluator? =="
grep -rn --include='*.py' -iE "cache|lru_cache|joblib|memo" $QE/quant_evolver | head -20

echo "== D3: repeat evaluations =="
for i in 1 2; do quantevolver rft-eval-expr "$F" --symbol NOISE1 $OPTS; done
quantevolver rft-eval-expr "neg($F)" --symbol NOISE1 $OPTS
quantevolver rft-eval-expr "$F" --symbol ASSET $OPTS

echo "== D4: how score is computed =="
grep -rn --include='*.py' "direction_acc" $QE/quant_evolver | head -10
sed -n '130,170p' $QE/quant_evolver/cli.py
} 2>&1 | tee "$R/stage1_followup.txt"