#!/bin/bash
#SBATCH -J stage2
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH -t 0-02:50:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage2_%j.out

# Stage 2 (CPU only, no GPU needed):
#   inspect  look at the raw Qlib data and the QuantEvolver DSL entry points
#   2.4      convert the Qlib data to one parquet per stock (+ point-in-time membership, manifest)
#   2.5      check our evaluator against QuantEvolver (parity), then a preview in Assay mode
#   2.6      ledger + evaluator tests (synthetic data, no real data needed)
#   2.7      end-to-end check on real data through the ledger
# Measured: ~5 min.

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
export PYTHONPATH=/scratch/omidreza/assay-alpha/src:$PYTHONPATH
export PYTHONUNBUFFERED=1

ROOT=/scratch/omidreza/assay-alpha
R=outputs/runs
Q=data/raw/qlib_cn
QE=src/third-party/QuantEvolver/quant_evolver
mkdir -p "$R"

{
echo "== layout =="; ls $Q; du -sh $Q
echo "== release =="; cat data/raw/RELEASE.txt
echo "== calendar =="; head -3 $Q/calendars/day.txt; tail -3 $Q/calendars/day.txt; wc -l < $Q/calendars/day.txt
echo "== instrument files =="; ls $Q/instruments
echo "== csi300 membership =="
head -5 $Q/instruments/csi300.txt
echo "lines: $(wc -l < $Q/instruments/csi300.txt)"
echo "unique symbols: $(cut -f1 $Q/instruments/csi300.txt | sort -u | wc -l)"
echo "== fields for one stock =="
ls $Q/features | head -3
ls $Q/features/$(ls $Q/features | head -1)

echo "== decode one stock =="
python - <<'EOF'
import numpy as np
from pathlib import Path
Q = Path("/scratch/omidreza/assay-alpha/data/raw/qlib_cn")
cal = (Q / "calendars/day.txt").read_text().split()
feats = Q / "features"
sym = "sh600519" if (feats / "sh600519").exists() else sorted(p.name for p in feats.iterdir())[0]
print("symbol:", sym)
for f in sorted((feats / sym).glob("*.day.bin")):
    a = np.fromfile(f, dtype="<f4")
    start, vals = int(a[0]), a[1:]
    print(f"{f.name:20s} start={cal[start]} n={len(vals)} last3={vals[-3:]}")
EOF

echo "== DSL entry points =="
grep -rn --include='*.py' -E "def (evaluate_expr|evaluate_expr_series)\(" $QE
grep -n "class CrossSectionalConfig" -A 14 $QE/evaluation/cross_sectional_rankic.py
grep -n "class LocalDataConfig" -A 10 $QE/evaluation/data.py
grep -rn --include='*.py' -E "\"(delay|ts_delay|ref|shift|rank|cs_rank)\"" $QE/dsl | head -20
} 2>&1 | tee "$R/stage2_inspect.txt"

{
echo "== 2.4: convert =="
python -m assay.data.qlib_to_parquet \
  --qlib-dir "$ROOT/data/raw/qlib_cn" \
  --out "$ROOT/data/cn_daily" \
  --index csi300

echo "== 2.5: parity + preview =="
python src/stage2_parity.py --data-dir "$ROOT/data/cn_daily"
} 2>&1 | tee "$R/stage2_convert.txt"

{
echo "== 2.6: ledger tests =="
python -m pytest tests/test_ledger.py -q -p no:cacheprovider -o addopts=""

echo "== 2.7: end-to-end check =="
python src/stage2_check.py --config configs/ledger.yaml
} 2>&1 | tee "$R/stage2_check.txt"
