#!/bin/bash
# Stage 4 caller: submits a set of GRPO runs, one Slurm job per run. Each job runs only the GRPO part
# of scripts/stage4.sh (PARTS=grpo), so the model tests and the task bank are not redone or overwritten.
# Run all of scripts/stage4.sh once first: it builds the task bank these runs read.
#
#   bash scripts/stage4_caller.sh                    show the plan only; nothing is submitted
#   bash scripts/stage4_caller.sh --submit           submit it
#
# Default plan: 4 model sizes x 2 markets (salted = planted signal, barren = no signal), seed 0, 200 steps:
#   Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Qwen3-14B  x  salted_ic0.03_s1, barren_s1
# Options:
#   --models "Qwen/Qwen3-8B Qwen/Qwen3-14B"     choose the models
#   --markets "data/synth/barren_s1"            choose the markets
#   --steps 200                                 GRPO steps per run
#   --seeds "0 1 2"                             one run per seed (for error bars)
#   --with-ablations                            add two variants of the main model (8B): no KL penalty,
#                                               and advantages without dividing by the group's std
#   --submit                                    actually submit
#
# Run it on a login node. Before submitting it checks that each model is fully in the Hugging Face
# cache (compute nodes are offline), that each market folder exists and that the task bank exists,
# and skips anything missing with the reason. Wall time is set per model from the measured speed
# (1.7B: about 20 s per step on one H100; larger sizes scaled up) plus a safety margin.
# Every submitted job is recorded in outputs/runs/stage4_jobs.tsv.

set -uo pipefail
ROOT=${ASSAY_ROOT:-/scratch/omidreza/assay-alpha}
cd "$ROOT" || { echo "cannot cd to $ROOT"; exit 1; }

MODELS="Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B"
MARKETS="data/synth/salted_ic0.03_s1 data/synth/barren_s1"
STEPS=200
SEEDS="0"
ABLATIONS=0
SUBMIT=0
MAIN_MODEL="Qwen/Qwen3-8B"          # the ablations run on this model only

while [ $# -gt 0 ]; do
    case "$1" in
        --models)          MODELS="$2"; shift 2 ;;
        --markets)         MARKETS="$2"; shift 2 ;;
        --steps)           STEPS="$2"; shift 2 ;;
        --seeds)           SEEDS="$2"; shift 2 ;;
        --with-ablations)  ABLATIONS=1; shift ;;
        --submit)          SUBMIT=1; shift ;;
        -h|--help)         sed -n '2,27p' "$0"; exit 0 ;;
        *)                 echo "unknown option: $1 (see --help)"; exit 1 ;;
    esac
done

# settings: "name|extra options for assay.miner.grpo"; "main" = the defaults (lr 2e-5, KL beta 0.02,
# advantages divided by the group's std)
SETTINGS=("main|")
if [ "$ABLATIONS" = 1 ]; then
    SETTINGS+=("nokl|--beta 0" "drgrpo|--scale-rewards none")
fi

# seconds per GRPO step on one H100 (1.7B measured, the rest estimated) and host memory per model
resources() {
    case "$1" in
        *-1.7B) SEC_PER_STEP=25;  MEM=64GB ;;
        *-4B)   SEC_PER_STEP=40;  MEM=64GB ;;
        *-8B)   SEC_PER_STEP=65;  MEM=80GB ;;
        *-14B)  SEC_PER_STEP=110; MEM=96GB ;;
        *)      SEC_PER_STEP=120; MEM=96GB ;;
    esac
}
walltime() {    # steps x seconds per step x 1.5 (monitoring + margin) + 1 hour, rounded up to hours
    local secs=$(( $1 * $2 * 3 / 2 + 3600 ))
    local h=$(( (secs + 3599) / 3600 ))
    printf "%d-%02d:00:00" $(( h / 24 )) $(( h % 24 ))
}

source scripts/env.sh >/dev/null 2>&1
model_cached() {   # 0 = config and every weight file are in the cache, 1 = missing, 2 = incomplete
    python - "$1" <<'EOF' 2>/dev/null
import json, sys
from huggingface_hub import try_to_load_from_cache
repo = sys.argv[1]
has = lambda f: isinstance(try_to_load_from_cache(repo, f), str)
if not has("config.json"):
    sys.exit(1)
index = try_to_load_from_cache(repo, "model.safetensors.index.json")
if isinstance(index, str):
    shards = set(json.load(open(index))["weight_map"].values())
    sys.exit(0 if all(has(s) for s in shards) else 2)
sys.exit(0 if has("model.safetensors") else 2)
EOF
}

if [ ! -s outputs/tasks/task_bank.jsonl ]; then
    echo "task bank missing: run  PARTS=tasks sbatch scripts/stage4.sh  (or all of stage4.sh) first"; exit 1
fi

STAMP=$(date +%Y%m%d-%H%M)
JOBS_FILE=outputs/runs/stage4_jobs.tsv
mkdir -p outputs/runs
[ -f "$JOBS_FILE" ] || printf "submitted\tjob_id\tjob_name\tmodel\tmarket\tsetting\tseed\tsteps\ttime\trun_name\n" > "$JOBS_FILE"

n_jobs=0; gpu_hours=0
printf "\n%-6s %-34s %-16s %-24s %-7s %-5s %-11s %s\n" "" "job name" "model" "market" "setting" "seed" "wall time" "extra"
for model in $MODELS; do
    resources "$model"
    TIME=$(walltime "$STEPS" "$SEC_PER_STEP")
    model_cached "$model"; status=$?
    if [ $status -ne 0 ]; then
        reason=$([ $status -eq 1 ] && echo "not in the HF cache" || echo "only partly downloaded")
        echo "SKIP   $model: $reason. Download it on a login node:"
        echo "         python -c \"from huggingface_hub import snapshot_download as d; d('$model')\""
        continue
    fi
    short=$(basename "$model" | sed 's/^Qwen3-//')
    for setting in "${SETTINGS[@]}"; do
        name=${setting%%|*}
        extra=${setting#*|}
        if [ "$name" != main ] && [ "$model" != "$MAIN_MODEL" ]; then continue; fi
        for market in $MARKETS; do
            if ! compgen -G "$market/*_1d.parquet" >/dev/null; then
                echo "SKIP   $market: no market data there"; continue
            fi
            mshort=$(basename "$market" | cut -d_ -f1)
            for seed in $SEEDS; do
                job="s4-${short}-${mshort}-${name}-s${seed}"
                run="$(basename "$model")-$(basename "$market")-s${seed}-${name}-${STAMP}"
                # shellcheck disable=SC2086  # $extra is split into separate options on purpose
                cmd=(sbatch --parsable --export=ALL,PARTS=grpo -J "$job" --time="$TIME" --mem="$MEM"
                     scripts/stage4.sh "$model" "$STEPS" "$market" --seed "$seed" --run-name "$run" $extra)
                if [ "$SUBMIT" = 1 ]; then
                    jid=$("${cmd[@]}" | cut -d';' -f1)
                    if [ -z "$jid" ]; then echo "FAILED to submit $job"; continue; fi
                    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "$jid" "$job" "$model" \
                        "$market" "$name" "$seed" "$STEPS" "$TIME" "$run" >> "$JOBS_FILE"
                    tag="job $jid"
                else
                    tag="plan"
                fi
                printf "%-6s %-34s %-16s %-24s %-7s %-5s %-11s %s\n" "$tag" "$job" "$(basename "$model")" \
                    "$(basename "$market")" "$name" "$seed" "$TIME" "$extra"
                n_jobs=$((n_jobs + 1))
                h=${TIME#*-}; h=${h%%:*}; d=${TIME%%-*}
                gpu_hours=$(( gpu_hours + 10#$d * 24 + 10#$h ))
            done
        done
    done
done

echo
echo "$n_jobs job(s), at most $gpu_hours GPU-hours requested."
if [ "$SUBMIT" = 1 ]; then
    echo "Submitted. Recorded in $JOBS_FILE. Watch them with:  squeue -u \$USER"
    echo "Logs: outputs/runs/stage4_grpo_<model>-<market>-<steps>steps-job<id>.txt"
else
    echo "Nothing submitted. Add --submit to submit this plan."
fi