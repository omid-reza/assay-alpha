#!/bin/bash
#SBATCH -J stage2-inspect
#SBATCH --account=def-yassine
#SBATCH --cpus-per-task=4
#SBATCH --mem=10GB
#SBATCH -t 0-00:30:00
#SBATCH --chdir=/scratch/omidreza/assay-alpha
#SBATCH -o /scratch/omidreza/assay-alpha/outputs/slurm_logs/stage2_inspect_%j.out

cd /scratch/omidreza/assay-alpha
source scripts/env.sh
Q=data/raw/qlib_cn
QE=src/third-party/QuantEvolver/quant_evolver
mkdir -p outputs/runs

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
} 2>&1 | tee outputs/runs/stage2_inspect.txt