#!/bin/bash
#SBATCH -J stage2-convert
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH -t 0-01:00:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage2_convert_%j.out

# Stage 2, steps 2.4-2.5:
#   2.4 convert the Qlib data to one parquet per stock (+ point-in-time membership, manifest)
#   2.5 check our evaluator against QuantEvolver (parity), then a preview in Assay mode

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH

ROOT=/scratch/omidreza/assay-alpha
R=outputs/runs
mkdir -p "$R"

{
echo "== 2.4: convert =="
python -m assay.data.qlib_to_parquet \
  --qlib-dir "$ROOT/data/raw/qlib_cn" \
  --out "$ROOT/data/cn_daily" \
  --index csi300

echo "== 2.5: parity + preview =="
python src/stage2_parity.py --data-dir "$ROOT/data/cn_daily"
} 2>&1 | tee "$R/stage2_convert.txt"