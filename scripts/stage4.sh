#!/bin/bash
#SBATCH -J stage4
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4_%j.out

# Stage 4 (needs one H100: model tests and GRPO; steps 4.3-4.4 are CPU only):
#   env     package versions, GPU check, smoke test of Qwen3-1.7B
#   models  how often Qwen3-1.7B/8B/14B write valid DSL formulas -> outputs/runs/stage4_samples.jsonl
#   4.3     unit tests, then score the models' formulas on the salted market through the ledger
#   4.4     build the task bank (11 seeds x years 2010-2020) -> outputs/tasks/task_bank.jsonl,
#           and score every seed on every year (real + salted market), baseline before training
#   4.5     GRPO on the salted market (planted signal: neg(ts_std(returns(20))))
# Measured: ~20 min before GRPO; GRPO itself has not been timed yet.
# GRPO default: Qwen3-1.7B, 40 steps (a debugging run of the whole loop). For the real run:
#   sbatch --time=0-08:00:00 scripts/stage4.sh Qwen/Qwen3-8B 200
# Needs the environment from scripts/stage0.sh and the salted market from scripts/stage3.sh.

MODEL=${1:-Qwen/Qwen3-1.7B}
STEPS=${2:-40}
set --   # clear the job arguments so scripts/env.sh does not see them as its own

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_LOGGING_LEVEL=INFO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per reward worker
export TOKENIZERS_PARALLELISM=false

R=outputs/runs
mkdir -p "$R" outputs/tasks
TAG=$(basename "$MODEL")-${STEPS}steps

echo "== env: GPU + packages + Qwen3-1.7B smoke test =="
nvidia-smi
python - <<'EOF'
import importlib
for m in ["torch", "transformers", "peft", "trl", "accelerate", "vllm"]:
    try:
        mod = importlib.import_module(m); print(f"{m:13s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:13s} MISSING ({type(e).__name__}: {e})")
import torch
print("cuda:", torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))
EOF
python src/stage4_hf_test.py Qwen/Qwen3-1.7B

echo "== models: Qwen3-1.7B / 8B / 14B =="
nvidia-smi
python src/stage4_hf_test.py Qwen/Qwen3-1.7B Qwen/Qwen3-8B Qwen/Qwen3-14B 2>&1 | tee "$R/stage4_models.txt"

{
echo "== 4.3a: unit tests =="
python -m pytest tests/test_ledger.py tests/test_window_eval.py tests/test_miner_prompts.py tests/test_reward.py -q -p no:cacheprovider -o addopts=""

echo "== 4.3b: score the models' formulas on the salted market =="
python src/stage4_reward_check.py --market data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_reward.txt"

{
echo "== 4.4a: unit tests =="
python -m pytest tests/test_tasks.py -q -p no:cacheprovider -o addopts=""

echo "== 4.4b: task bank + seed baselines =="
python -m assay.miner.tasks --out outputs/tasks/task_bank.jsonl \
    --markets real data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_tasks.txt"

{
echo "== 4.5a: unit tests (GRPO loop on a tiny CPU model) =="
python -m pytest tests/test_grpo.py -q -p no:cacheprovider -o addopts=""

echo "== 4.5b: GRPO on the salted market: $MODEL, $STEPS steps =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m assay.miner.grpo --model "$MODEL" --steps "$STEPS" \
    --market data/synth/salted_ic0.03_s1 --answer-key "neg(ts_std(returns(20)))" \
    --workers $((SLURM_CPUS_PER_TASK - 2))
} 2>&1 | tee "$R/stage4_grpo_${TAG}.txt"
