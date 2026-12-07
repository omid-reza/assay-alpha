#!/bin/bash
#SBATCH -J stage3
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=24GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage3_%j.out

# Stage 3 (CPU only, no GPU needed):
#   3.1-3.3 build the synthetic markets (3 barren seeds + 1 salted) from the real panel
#   3.4     unit tests (ledger, fast engine, synthetic markets), then the check on real data
# Measured: ~3.5 min.

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1

ROOT=/scratch/omidreza/assay-alpha
REAL=$ROOT/data/cn_daily
SYNTH=$ROOT/data/synth
R=outputs/runs
mkdir -p "$R" "$SYNTH"

{
echo "== 3.2: barren markets =="
for s in 1 2 3; do
  python -m assay.data.synthetic --src "$REAL" --out "$SYNTH/barren_s$s" --seed $s
done

echo "== 3.3: salted market (planted low volatility, ic 0.03) =="
python -m assay.data.synthetic --src "$REAL" --out "$SYNTH/salted_ic0.03_s1" --seed 1 --ic 0.03

echo "== 3.4a: unit tests =="
python -m pytest tests -q -p no:cacheprovider -o addopts=""

echo "== 3.4b: check on real data =="
python src/stage3_check.py --real "$REAL" --synth "$SYNTH"
} 2>&1 | tee "$R/stage3.txt"
