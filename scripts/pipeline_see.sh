#!/bin/sh
#SBATCH -J test-toy
#SBATCH --mem=40GB
#SBATCH -t 0-01:59:00
#SBATCH --mail-type=NONE
#SBATCH --chdir=../src/
#SBATCH -o ../outputs/slurm_logs/test_toy_%j.out
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1

source ../scripts/env.sh


quantevolver rft-eval-expr 'div(ts_mean(returns(60)), ts_std(returns(60)))' \
  --symbol ASSET --data-dir "/scratch/omidreza/assay-alpha/data" --bar-minutes 5 \
  --start-date 2024-01-01 --end-date 2024-02-01
