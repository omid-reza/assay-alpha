#!/bin/bash
#SBATCH -J stage4-env
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
#SBATCH -t 0-01:00:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4_model_%j.out
cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_LOGGING_LEVEL=INFO
nvidia-smi
python src/stage4_hf_test.py Qwen/Qwen3-1.7B Qwen/Qwen3-8B Qwen/Qwen3-14B 2>&1 | tee outputs/runs/stage4_models.txt