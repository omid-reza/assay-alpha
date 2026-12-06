#!/bin/bash
#SBATCH -J stage4r
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=9
#SBATCH --mem=32GB
#SBATCH -t 0-00:45:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4r_%j.out

# Stage 4.3 (CPU only, no GPU needed):
#   a) unit tests: ledger, cached evaluator (must equal xs_eval.evaluate), miner prompts, reward bridge
#   b) score the formulas the models wrote (outputs/runs/stage4_samples.jsonl) on the salted market,
#      through the ledger (role "train", 1-year windows inside the burned window), with 8 workers

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per reward worker

R=outputs/runs
mkdir -p "$R"

{
echo "== 4.3a: unit tests =="
python -m pytest tests/test_ledger.py tests/test_window_eval.py tests/test_miner_prompts.py tests/test_reward.py -q -p no:cacheprovider -o addopts=""

echo "== 4.3b: score the models' formulas on the salted market =="
python src/stage4_reward_check.py --market data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_reward.txt"