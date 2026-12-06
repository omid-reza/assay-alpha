#!/bin/bash
#SBATCH -J stage2-check
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH -t 0-01:00:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage2_check_%j.out

# Stage 2, steps 2.6-2.7:
#   2.6 ledger + evaluator tests (synthetic data, no real data needed)
#   2.7 end-to-end check on real data through the ledger

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH

R=outputs/runs
mkdir -p "$R"

{
echo "== 2.6: ledger tests =="
python -m pytest tests/test_ledger.py -q -p no:cacheprovider -o addopts=""

echo "== 2.7: end-to-end check =="
python src/stage2_check.py --config configs/ledger.yaml
} 2>&1 | tee "$R/stage2_check.txt"