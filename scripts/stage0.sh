#!/bin/bash
#SBATCH -J stage0-env
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=24GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage0_env_%j.out

# Stage 0 (CPU only, no GPU needed): (re)build the Python environment at $ENV_DIR
# (default /scratch/omidreza/assay_env), including QuantEvolver (scripts/install_env.sh) and its tests.
# WARNING: this deletes the existing environment first; do not run it while other stage jobs are running.
# Measured: ~45 min, peak memory ~13 GB.

cd /scratch/omidreza/assay-alpha
export PYTHONUNBUFFERED=1

source scripts/env.sh --create
