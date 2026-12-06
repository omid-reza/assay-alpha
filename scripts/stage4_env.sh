#!/bin/bash
#SBATCH -J stage4-env
#SBATCH --account=def-yassine
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH -t 0-00:30:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage4_env_%j.out
cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_LOGGING_LEVEL=INFO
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