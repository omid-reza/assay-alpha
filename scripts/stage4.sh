#!/bin/bash
#SBATCH -J stage4
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4_%j.out

# Stage 4 (needs one H100: model tests and GRPO; parts reward and tasks are CPU only). Parts:
#   env     package versions, GPU check, smoke test of Qwen3-1.7B
#   models  how often Qwen3-1.7B/8B/14B write valid DSL formulas -> outputs/runs/stage4_samples.jsonl
#   reward  (4.3) unit tests, then score the models' formulas on the salted market through the ledger
#   tasks   (4.4) build the task bank (11 seeds x years 2010-2020) -> outputs/tasks/task_bank.jsonl,
#           and score every seed on every year (real + salted market), baseline before training
#   check   (only when named in PARTS; not part of "all") can MODEL write valid DSL formulas with the
#           training prompt and sampling? Writes outputs/runs/model_checks/<model>.json and exits with an
#           error if fewer than MIN_VALID (default 10%) are valid, so no training is started on it
#   grpo    (4.5/4.6) GRPO on a market: a synthetic market folder (default: salted, planted signal
#           neg(ts_std(returns(20)))), or "real" for the real CSI300 data (training years only)
#
# Usage:  sbatch scripts/stage4.sh [MODEL] [STEPS] [MARKET] [extra GRPO options...]
#         PARTS="grpo" sbatch ...     runs only the listed parts (env models reward tasks grpo; default: all)
# Examples:
#   sbatch scripts/stage4.sh                         # all parts; GRPO = Qwen3-1.7B, 40 steps, salted market
#   PARTS=grpo sbatch --time=0-08:00:00 scripts/stage4.sh Qwen/Qwen3-8B 200 data/synth/barren_s1 --seed 1
#   PARTS=grpo sbatch scripts/stage4.sh Qwen/Qwen3-8B 120 real
#   bash scripts/stage4_caller.sh --submit           # the whole stage: prep + all GRPO runs + summary
# Measured: ~20 min before GRPO; GRPO with Qwen3-1.7B ~20 s per step on one H100.
# Needs the environment from scripts/stage0.sh and the synthetic markets from scripts/stage3.sh.

MODEL=${1:-Qwen/Qwen3-1.7B}
STEPS=${2:-40}
MARKET=${3:-data/synth/salted_ic0.03_s1}
EXTRA=("${@:4}")          # extra options for assay.miner.grpo, e.g. --seed 1 --run-name X --beta 0
PARTS=${PARTS:-all}
set --   # clear the job arguments so scripts/env.sh does not see them as its own

want() { [[ " $PARTS " == *" all "* || " $PARTS " == *" $1 "* ]]; }

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_LOGGING_LEVEL=INFO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per reward worker
export TOKENIZERS_PARALLELISM=false

R=outputs/runs
mkdir -p "$R" outputs/tasks
echo "== stage 4 | parts: $PARTS | model $MODEL | steps $STEPS | market $MARKET | extra: ${EXTRA[*]:-none}"

if want env; then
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
fi

if want models; then
echo "== models: Qwen3-1.7B / 8B / 14B =="
nvidia-smi
python src/stage4_hf_test.py Qwen/Qwen3-1.7B Qwen/Qwen3-8B Qwen/Qwen3-14B 2>&1 | tee "$R/stage4_models.txt"
fi

if want reward; then
{
echo "== 4.3a: unit tests =="
python -m pytest tests/test_ledger.py tests/test_window_eval.py tests/test_miner_prompts.py tests/test_reward.py -q -p no:cacheprovider -o addopts=""

echo "== 4.3b: score the models' formulas on the salted market =="
python src/stage4_reward_check.py --market data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_reward.txt"
fi

if want tasks; then
{
echo "== 4.4a: unit tests =="
python -m pytest tests/test_tasks.py -q -p no:cacheprovider -o addopts=""

echo "== 4.4b: task bank + seed baselines =="
python -m assay.miner.tasks --out outputs/tasks/task_bank.jsonl \
    --markets real data/synth/salted_ic0.03_s1 --workers 8
} 2>&1 | tee "$R/stage4_tasks.txt"
fi

if [[ " $PARTS " == *" check "* ]]; then
echo "== check: can $MODEL write valid DSL formulas? (training prompt and sampling) =="
mkdir -p outputs/runs/model_checks
CK=outputs/runs/model_checks/$(basename "$MODEL")
python src/stage4_hf_test.py "$MODEL" --modes seeded_ocd --hints off --groups 4 \
    --temperature 1.0 --top-p 1.0 --top-k 0 --min-valid "${MIN_VALID:-0.10}" \
    --check-file "$CK.json" --out "${CK}_samples.jsonl" 2>&1 | tee "$CK.txt"
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ]; then
    echo "== check FAILED for $MODEL (exit $status): no training on this model"
    exit "$status"
fi
fi

if want grpo; then
MARKET_ARG=$MARKET; MARKET_NAME=$(basename "$MARKET")
if [ "$MARKET" = real ]; then MARKET_ARG=""; MARKET_NAME=real; fi   # "" = the ledger's real data
ANSWER=()
case "$MARKET_NAME" in
    salted*) ANSWER=(--answer-key "neg(ts_std(returns(20)))") ;;   # scored on the held-out years as a reference
esac
TAG=$(basename "$MODEL")-${MARKET_NAME}-${STEPS}steps-job${SLURM_JOB_ID:-local}
{
echo "== 4.5a: unit tests (GRPO loop on a tiny CPU model) =="
python -m pytest tests/test_grpo.py -q -p no:cacheprovider -o addopts=""

echo "== 4.5b: GRPO: $MODEL, $STEPS steps, market $MARKET ${EXTRA[*]} =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m assay.miner.grpo --model "$MODEL" --steps "$STEPS" --market "$MARKET_ARG" "${ANSWER[@]}" \
    --workers $(( ${SLURM_CPUS_PER_TASK:-10} - 2 )) "${EXTRA[@]}"
} 2>&1 | tee "$R/stage4_grpo_${TAG}.txt"
fi