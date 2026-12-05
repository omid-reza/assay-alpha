#!/bin/sh
#SBATCH -J assay-env
#SBATCH --mem=40GB
#SBATCH -t 0-01:59:00
#SBATCH --mail-type=NONE
#SBATCH --chdir=../src/
#SBATCH -o ../outputs/slurm_logs/install_env_%j.out
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1

source ../scripts/env.sh
#python -m pip install -e '../src/third-party/QuantEvolver[backtest,dev]'
cd /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/
python -m pytest tests -q
