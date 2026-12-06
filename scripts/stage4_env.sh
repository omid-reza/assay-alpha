#!/bin/bash
#SBATCH -J stage4-env
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH -t 0-00:30:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4_env_%j.out

source scripts/env.sh
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi
python - <<'EOF'
import importlib
for m in ["torch", "transformers", "vllm", "verl", "ray", "peft", "flash_attn"]:
    try:
        mod = importlib.import_module(m); print(f"{m:13s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:13s} MISSING ({type(e).__name__}: {e})")
import torch
print("cuda:", torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))
EOF
python - <<'EOF'
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-1.7B", gpu_memory_utilization=0.5, max_model_len=2048)
out = llm.generate(["Write one stock factor formula using ts_mean and returns:"],
                   SamplingParams(max_tokens=80, temperature=0.7))
print("vLLM OK ->", out[0].outputs[0].text[:300])
EOF