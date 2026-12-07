#!/bin/bash
#SBATCH -J stage1
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage1_%j.out

# Stage 1 (CPU only, no GPU needed):
#   toy data  -> data/ASSET_1m.parquet, then one evaluation of a formula on it
#   seeds     -> validate the seed candidates and build outputs/runs/task_bank.yaml
#   checks    task bank windows, rft dry-run, evaluator capabilities, score sanity
#   followup  data / cache / repeatability checks
# No "set -e" on purpose: every check should run even if an earlier one fails.
# Measured: ~5 min.

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONUNBUFFERED=1

QE=src/third-party/QuantEvolver
R=outputs/runs
DATA=/scratch/omidreza/assay-alpha/data
F='div(ts_mean(returns(60)), ts_std(returns(60)))'
OPTS="--data-dir $DATA --bar-minutes 5 --start-date 2024-01-01 --end-date 2024-02-01"

mkdir -p "$R"

echo "== 1.toy: make toy data =="
python src/make_toy_data.py

echo "== 1.toy: evaluate one formula on the toy data =="
quantevolver rft-eval-expr "$F" --symbol ASSET $OPTS

echo "== 1.seed: validate seeds + build task bank =="
quantevolver validate-seeds /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/examples/seed_candidates.yaml \
  -o /scratch/omidreza/assay-alpha/outputs/runs/seed_evaluations.yaml

quantevolver build-task-bank /scratch/omidreza/assay-alpha/outputs/runs/seed_evaluations.yaml \
  -c /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/configs/example_seed_pipeline.yaml \
  -o /scratch/omidreza/assay-alpha/outputs/runs/task_bank.yaml

{
echo "== 0: environment =="
python -c "import numpy, pandas; print('numpy', numpy.__version__, '| pandas', pandas.__version__)"

echo "== 5b: task bank (first 60 lines) =="
head -60 "$R/task_bank.yaml"
echo "== 5b: windows and symbols =="
grep -nE "start|end|window|symbol" "$R/task_bank.yaml" | head -30

echo "== 6a: prepare-task-bank help =="
quantevolver prepare-task-bank --help

echo "== 6b: rft-launch dry run =="
quantevolver rft-launch "$QE/configs/example_rft_pure_verl.yaml" --dry-run --print-command

echo "== 7: eval-expr help =="
quantevolver rft-eval-expr --help
echo "== 7: multi-stock / daily support =="
grep -rniE --include='*.py' "cross|rank_ic|universe|symbols|daily|1440" "$QE/quant_evolver/evaluation" | head -40

echo "== A: what is score =="
grep -rn --include='*.py' "'score'\|\"score\"" "$QE/quant_evolver" | head -20

echo "== B: flipped sign =="
quantevolver rft-eval-expr "neg($F)" --symbol ASSET $OPTS

echo "== C: three noise seeds =="
for s in 1 2 3; do
  python src/make_toy_data.py "$s" "NOISE$s"
  quantevolver rft-eval-expr "$F" --symbol "NOISE$s" $OPTS
done
} 2>&1 | tee "$R/stage1_report.txt"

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
