#!/bin/bash
#SBATCH -J stage4g
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1       # use the same GPU line as scripts/stage4_env.sh if yours differs
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4g_%j.out

# Stage 4.5: first GRPO run on the salted market (planted signal: neg(ts_std(returns(20)))).
# Default: Qwen3-1.7B, 40 steps (a debugging run of the whole loop). For the real run:
#   sbatch --time=0-08:00:00 scripts/stage4_grpo.sh Qwen/Qwen3-8B 200

MODEL=${1:-Qwen/Qwen3-1.7B}
STEPS=${2:-40}

cd /scratch/omidreza/assay-alpha
source scripts/env.sh --create
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

R=outputs/runs
mkdir -p "$R"
TAG=$(basename "$MODEL")-${STEPS}steps

{
echo "== 4.5a: unit tests (GRPO loop on a tiny CPU model) =="
python -m pytest tests/test_grpo.py -q -p no:cacheprovider -o addopts=""

echo "== 4.5b: GRPO on the salted market: $MODEL, $STEPS steps =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m assay.miner.grpo --model "$MODEL" --steps "$STEPS" \
    --market data/synth/salted_ic0.03_s1 --answer-key "neg(ts_std(returns(20)))" \
    --workers $((SLURM_CPUS_PER_TASK - 2))
} 2>&1 | tee "$R/stage4_grpo_${TAG}.txt"