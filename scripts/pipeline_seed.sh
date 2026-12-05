#!/bin/sh
#SBATCH -J pip-seed
#SBATCH --mem=40GB
#SBATCH -t 0-01:59:00
#SBATCH --mail-type=NONE
#SBATCH --chdir=../src/
#SBATCH -o ../outputs/slurm_logs/pipeline_seed_%j.out
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1

source ../scripts/env.sh


quantevolver validate-seeds /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/examples/seed_candidates.yaml \
  -o /scratch/omidreza/assay-alpha/outputs/runs/seed_evaluations.yaml

quantevolver build-task-bank /scratch/omidreza/assay-alpha/outputs/runs/seed_evaluations.yaml \
  -c /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/configs/example_seed_pipeline.yaml \
  -o /scratch/omidreza/assay-alpha/outputs/runs/task_bank.yaml