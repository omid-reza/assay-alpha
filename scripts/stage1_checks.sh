#!/bin/sh
#SBATCH -J stage1-checks
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 0-00:30:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage1_checks_%j.out

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
QE=src/third-party/QuantEvolver
R=outputs/runs
F='div(ts_mean(returns(60)), ts_std(returns(60)))'
OPTS="--data-dir $(pwd)/data --bar-minutes 5 --start-date 2024-01-01 --end-date 2024-02-01"

{
echo "== 5b: task bank (first 60 lines) =="
head -60 $R/task_bank.yaml
echo "== 5b: windows and symbols =="
grep -nE "start|end|window|symbol" $R/task_bank.yaml | head -30

echo "== 6a: prepare-task-bank help =="
quantevolver prepare-task-bank --help

echo "== 6b: rft-launch dry run =="
quantevolver rft-launch $QE/configs/example_rft_pure_verl.yaml --dry-run --print-command

echo "== 7: eval-expr help =="
quantevolver rft-eval-expr --help
echo "== 7: multi-stock / daily support =="
grep -rniE "cross|rank_ic|universe|symbols|daily|1440" $QE/quant_evolver/evaluation | head -40

echo "== A: what is score =="
grep -rn "'score'\|\"score\"" $QE/quant_evolver | head -20

echo "== B: flipped sign =="
quantevolver rft-eval-expr "neg($F)" --symbol ASSET $OPTS

echo "== C: three noise seeds =="
for s in 1 2 3; do
  python scripts/make_toy_data.py $s NOISE$s
  quantevolver rft-eval-expr "$F" --symbol NOISE$s $OPTS
done
} 2>&1 | tee $R/stage1_report.txt
