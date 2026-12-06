#!/bin/bash
#SBATCH -J stage4t
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=9
#SBATCH --mem=32GB
#SBATCH -t 0-00:45:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4t_%j.out

# Stage 4.4 (CPU only): build the task bank (11 seeds x years 2010-2020) and score every seed on every
# year, on the real market and on the salted market (baseline before any training).

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

R=outputs/runs
mkdir -p "$R" outputs/tasks

{
echo "== 4.4a: unit tests =="
python -m pytest tests/test_tasks.py -q -p no:cacheprovider -o addopts=""

echo "== 4.4b: task bank + seed baselines =="
python -m assay.miner.tasks --out outputs/tasks/task_bank.jsonl \
    --markets real data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_tasks.txt"