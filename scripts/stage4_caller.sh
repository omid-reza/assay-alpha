#!/bin/bash
# Stage 4 caller: the whole of stage 4 from one command, as Slurm jobs.
#
#   1. prep     one job with the stage-4 checks (env, model tests, reward check, task bank). Only when the
#               task bank is missing, or with --redo-prep. Every training job waits for it to succeed.
#   2. check    one short job per model that has not passed yet: can it write valid DSL formulas with the
#               training prompt and sampling (at least --min-valid of them)? Its training jobs wait for it,
#               and Slurm cancels them if the check fails. Results: outputs/runs/model_checks/<model>.json
#   3. grpo     one job per model x market x seed (x setting). A run that already reached --steps, or whose
#               job is already in the queue, is skipped, so you can run the caller again to fill gaps.
#   4. summary  a small CPU job that starts after all training jobs have ended and writes
#               outputs/runs/stage4_summary.txt (+ _runs.csv, _groups.csv): every run in one table,
#               mean ± sd over seeds, all compared at step --steps.
#
#   bash scripts/stage4_caller.sh               show the plan only; nothing is submitted
#   bash scripts/stage4_caller.sh --submit      submit it
#
# Default grid: Qwen and Gemma, two small models each (4B at most)
#   qwen   Qwen3-1.7B, Qwen3-4B
#   gemma  gemma-3-1b-it (text only), gemma-3-4b-it (image+text; trained on text, LoRA on the language
#          model only). Same release, knowledge cutoff August 2024. Gated: accept the license on huggingface.co
#   x markets  salted (planted signal), barren (no signal), real (CSI300; training years only)
#   x seeds    0 1 2, 120 steps each. Earlier runs that reached 120 steps count as done.
# Options:
#   --family "qwen gemma" (default; or just qwen, or just gemma)   --models "Qwen/Qwen3-4B ..." (overrides --family)
#   --markets "barren real"                   (salted | barren | real | a market folder)
#   --seeds "0 1 2"   --steps 120             --with-ablations   (Qwen3-4B only: no KL; Dr. GRPO advantages)
#   --min-valid 0.10  --recheck               (run the model checks again, even those already passed or failed)
#   --redo-prep       --no-summary            --submit
# Gemma models are gated: accept the license on each model's page on huggingface.co, run
# `hf auth login` once on a login node, then download them (see the SKIP lines in the plan).
# Run the caller on a login node. Every submitted job is recorded in outputs/runs/stage4_jobs.tsv.

set -uo pipefail
ROOT=${ASSAY_ROOT:-/scratch/omidreza/assay-alpha}
ACCOUNT=def-yassine
cd "$ROOT" || { echo "cannot cd to $ROOT"; exit 1; }

QWEN="Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
GEMMA="google/gemma-3-1b-it google/gemma-3-4b-it"
FAMILY="qwen gemma"
MODELS=""
MARKETS="salted barren real"
SEEDS="0 1 2"
STEPS=120
MIN_VALID=0.10
ABLATIONS=0
RECHECK=0
REDO_PREP=0
SUMMARY=1
SUBMIT=0
MAIN_MODEL="Qwen/Qwen3-4B"          # the ablations run on this model only

while [ $# -gt 0 ]; do
    case "$1" in
        --family)          FAMILY="$2"; shift 2 ;;
        --models)          MODELS="$2"; shift 2 ;;
        --markets)         MARKETS="$2"; shift 2 ;;
        --seeds)           SEEDS="$2"; shift 2 ;;
        --steps)           STEPS="$2"; shift 2 ;;
        --min-valid)       MIN_VALID="$2"; shift 2 ;;
        --with-ablations)  ABLATIONS=1; shift ;;
        --recheck)         RECHECK=1; shift ;;
        --redo-prep)       REDO_PREP=1; shift ;;
        --no-summary)      SUMMARY=0; shift ;;
        --submit)          SUBMIT=1; shift ;;
        -h|--help)         sed -n '2,/^set -uo/p' "$0" | sed '$d'; exit 0 ;;
        *)                 echo "unknown option: $1 (see --help)"; exit 1 ;;
    esac
done
if [ -z "$MODELS" ]; then
    [ "$FAMILY" = all ] && FAMILY="qwen gemma"
    for fam in ${FAMILY//,/ }; do
        case "$fam" in
            qwen)  MODELS="$MODELS $QWEN" ;;
            gemma) MODELS="$MODELS $GEMMA" ;;
            *)     echo "unknown family: $fam (qwen, gemma or all)"; exit 1 ;;
        esac
    done
fi

market_path() {    # short name -> what stage4.sh takes
    case "$1" in
        salted) echo data/synth/salted_ic0.03_s1 ;;
        barren) echo data/synth/barren_s1 ;;
        *)      echo "$1" ;;                        # "real" or any folder
    esac
}
market_name() { [ "$1" = real ] && echo real || basename "$1"; }

short_name() {     # for job names: Qwen3-1.7B -> 1.7B (as before), gemma-3-4b-it -> gemma4B
    local m; m=$(basename "$1")
    case "$m" in
        Qwen3-*)  echo "${m#Qwen3-}" ;;
        gemma-*)  echo "gemma$(grep -oiE '[0-9.]+b' <<< "$m" | tail -1 | tr b B)" ;;
        *)        echo "$m" ;;
    esac
}

# settings: "name|extra options for assay.miner.grpo"; "main" = the defaults (lr 2e-5, KL beta 0.02,
# advantages divided by the group's std)
SETTINGS=("main|")
[ "$ABLATIONS" = 1 ] && SETTINGS+=("nokl|--beta 0" "drgrpo|--scale-rewards none")

# seconds per GRPO step on one H100 (measured: Qwen3-1.7B ~20 s, Qwen3-8B ~50 s; others estimated
# from their size) and host memory, by the size in the model name
resources() {
    case "$(basename "$1" | tr 'A-Z' 'a-z')" in        # lower case: gemma-3-4b-it, Qwen3-4B
        *-1b*|*-1.7b*)  SEC_PER_STEP=20;  MEM=64GB ;;
        *-3b*|*-4b*)    SEC_PER_STEP=32;  MEM=64GB ;;
        *-8b*)          SEC_PER_STEP=50;  MEM=80GB ;;
        *-13b*|*-14b*)  SEC_PER_STEP=90;  MEM=96GB ;;
        *)              SEC_PER_STEP=120; MEM=96GB ;;
    esac
}
walltime() {    # steps x seconds per step x 1.5 (monitoring + margin) + 1 hour, rounded up to hours
    local secs=$(( $1 * $2 * 3 / 2 + 3600 ))
    local h=$(( (secs + 3599) / 3600 ))
    printf "%d-%02d:00:00" $(( h / 24 )) $(( h % 24 ))
}

source scripts/env.sh >/dev/null 2>&1
export PYTHONPATH=$ROOT/src:${PYTHONPATH:-}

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

check_status() {   # prints "pass <rate>", "fail <rate or reason>" or "none" for a model's last check
    python - "outputs/runs/model_checks/$(basename "$1").json" <<'EOF' 2>/dev/null || echo none
import json, sys
r = json.load(open(sys.argv[1]))
what = f"{r['valid_rate']:.0%}" if "valid_rate" in r else r.get("reason", "?").replace(" ", "_")
print(("pass " if r["pass"] else "fail ") + what)
EOF
}

run_done() {       # model-name market-name seed setting -> 0 if a run of that kind reached STEPS
    python - "$@" "$STEPS" <<'EOF' 2>/dev/null
import glob, json, sys
model, market, seed, setting, steps = sys.argv[1:6]
for d in glob.glob(f"outputs/grpo/{model}-{market}-s{seed}-{setting}-*"):
    try:
        rows = [json.loads(l) for l in open(f"{d}/monitor.jsonl") if l.strip()]
    except (OSError, json.JSONDecodeError):
        continue
    if max((r["step"] for r in rows if r.get("step") is not None), default=-1) >= int(steps):
        sys.exit(0)
sys.exit(1)
EOF
}

QUEUED=$(command -v squeue >/dev/null && squeue -u "$USER" -h -o "%j" 2>/dev/null || true)
in_queue() { grep -qx "$1" <<< "$QUEUED"; }
queue_id() { squeue -u "$USER" -h -n "$1" -o "%i" 2>/dev/null | head -1; }

STAMP=$(date +%Y%m%d-%H%M)
JOBS_FILE=outputs/runs/stage4_jobs.tsv
mkdir -p outputs/runs outputs/slurm_logs
[ -f "$JOBS_FILE" ] || printf "submitted\tjob_id\tjob_name\tmodel\tmarket\tsetting\tseed\tsteps\ttime\trun_name\n" > "$JOBS_FILE"
record() { printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "$@" >> "$JOBS_FILE"; }

# ------------------------------------------------------------------ 1. prep
PREP_ID=""
if [ "$REDO_PREP" = 1 ] || [ ! -s outputs/tasks/task_bank.jsonl ]; then
    why=$([ "$REDO_PREP" = 1 ] && echo "--redo-prep" || echo "task bank missing")
    if in_queue s4-prep; then
        PREP_ID=$(queue_id s4-prep); echo "prep:  already in the queue (job $PREP_ID)"
    elif [ "$SUBMIT" = 1 ]; then
        PREP_ID=$(sbatch --parsable -J s4-prep --time=0-01:00:00 \
                  "--export=ALL,PARTS=env models reward tasks" scripts/stage4.sh | cut -d';' -f1)
        echo "prep:  job $PREP_ID ($why): env, models, reward, tasks"
        record "$PREP_ID" s4-prep - - prep - - 0-01:00:00 -
    else
        echo "prep:  would submit ($why): env, models, reward, tasks"
    fi
else
    echo "prep:  done already (task bank found), skipped. Use --redo-prep to run it again."
fi

# ------------------------------------------------------------------ 2-3. per model: check, then GRPO grid
printf "\n%-10s %-34s %-22s %-18s %-7s %-4s %-11s %s\n" "status" "job name" "model" "market" "setting" "seed" "wall time" "extra"
GRPO_IDS=(); n_new=0; n_skip=0; gpu_hours=0
for model in $MODELS; do
    mfull=$(basename "$model"); short=$(short_name "$model")
    resources "$model"
    TIME=$(walltime "$STEPS" "$SEC_PER_STEP")
    model_cached "$model"; status=$?
    if [ $status -ne 0 ]; then
        reason=$([ $status -eq 1 ] && echo "not in the HF cache" || echo "only partly downloaded")
        gated=$([[ "$model" == google/gemma-* ]] && echo " (gated: accept the license on huggingface.co and run 'hf auth login' first)")
        echo "SKIP       $model: $reason$gated. Download it on a login node:  HF_HUB_OFFLINE=0 hf download $model"
        continue
    fi

    # --- check: can this model write valid formulas?
    CHECK_ID=""
    read -r ck_state ck_info <<< "$(check_status "$model")"
    if [ "$RECHECK" = 0 ] && [ "$ck_state" = pass ]; then
        echo "check      $mfull: passed earlier ($ck_info valid)"
    elif [ "$RECHECK" = 0 ] && [ "$ck_state" = fail ]; then
        echo "SKIP       $mfull: failed its check earlier ($ck_info valid, need $MIN_VALID). Use --recheck to try again."
        continue
    elif in_queue "s4-check-$short"; then
        CHECK_ID=$(queue_id "s4-check-$short"); echo "check      $mfull: already in the queue (job $CHECK_ID)"
    elif [ "$SUBMIT" = 1 ]; then
        dep=(); [ -n "$PREP_ID" ] && dep=(--dependency=afterok:"$PREP_ID")
        CHECK_ID=$(sbatch --parsable -J "s4-check-$short" --time=0-00:30:00 --mem="$MEM" "${dep[@]}" \
                   "--export=ALL,PARTS=check,MIN_VALID=$MIN_VALID" scripts/stage4.sh "$model" | cut -d';' -f1)
        echo "check      $mfull: job $CHECK_ID (needs >= $MIN_VALID valid; its training jobs wait for it)"
        record "$CHECK_ID" "s4-check-$short" "$model" - check - - 0-00:30:00 -
    else
        echo "check      $mfull: would run first (needs >= $MIN_VALID valid formulas)"
    fi
    DEPS=(); dep_ids=()
    [ -n "$PREP_ID" ] && dep_ids+=("$PREP_ID")
    [ -n "$CHECK_ID" ] && dep_ids+=("$CHECK_ID")
    [ "${#dep_ids[@]}" -gt 0 ] && DEPS=(--dependency=afterok:"$(IFS=:; echo "${dep_ids[*]}")" --kill-on-invalid-dep=yes)

    # --- GRPO runs
    for setting in "${SETTINGS[@]}"; do
        name=${setting%%|*}; extra=${setting#*|}
        if [ "$name" != main ] && [ "$model" != "$MAIN_MODEL" ]; then continue; fi
        for m in $MARKETS; do
            market=$(market_path "$m"); mname=$(market_name "$market")
            if [ "$market" != real ] && ! compgen -G "$market/*_1d.parquet" >/dev/null; then
                echo "SKIP       $market: no market data there"; continue
            fi
            for seed in $SEEDS; do
                job="s4-${short}-${mname%%_*}-${name}-s${seed}"
                row=$(printf "%-34s %-22s %-18s %-7s %-4s %-11s %s" "$job" "$mfull" "$mname" "$name" "$seed" "$TIME" "$extra")
                if run_done "$mfull" "$mname" "$seed" "$name"; then
                    echo "done       $row"; n_skip=$((n_skip + 1)); continue
                fi
                if in_queue "$job"; then
                    echo "queued     $row"; n_skip=$((n_skip + 1)); GRPO_IDS+=("$(queue_id "$job")"); continue
                fi
                run="${mfull}-${mname}-s${seed}-${name}-${STAMP}"
                # shellcheck disable=SC2086  # $extra is split into separate options on purpose
                cmd=(sbatch --parsable --export=ALL,PARTS=grpo -J "$job" --time="$TIME" --mem="$MEM" "${DEPS[@]}"
                     scripts/stage4.sh "$model" "$STEPS" "$market" --seed "$seed" --run-name "$run" $extra)
                if [ "$SUBMIT" = 1 ]; then
                    jid=$("${cmd[@]}" | cut -d';' -f1)
                    if [ -z "$jid" ]; then echo "FAILED     $row"; continue; fi
                    GRPO_IDS+=("$jid")
                    record "$jid" "$job" "$model" "$market" "$name" "$seed" "$STEPS" "$TIME" "$run"
                    printf "%-10s %s\n" "job $jid" "$row"
                else
                    echo "plan       $row"
                fi
                n_new=$((n_new + 1))
                h=${TIME#*-}; h=${h%%:*}; d=${TIME%%-*}
                gpu_hours=$(( gpu_hours + 10#$d * 24 + 10#$h ))
            done
        done
    done
done

# ------------------------------------------------------------------ 4. summary
echo
SUMMARY_CMD="python src/stage4_summary.py --at $STEPS"
if [ "$SUMMARY" = 1 ] && { [ "${#GRPO_IDS[@]}" -gt 0 ] || [ "$n_new" -gt 0 ]; }; then
    dep=$(IFS=:; echo "${GRPO_IDS[*]}")
    if [ "$SUBMIT" = 1 ]; then
        sid=$(sbatch --parsable -J s4-summary --account="$ACCOUNT" --time=0-00:30:00 --mem=8GB --cpus-per-task=1 \
              --chdir="$ROOT" -o "$ROOT/outputs/slurm_logs/stage4_summary_%j.out" --dependency=afterany:"$dep" \
              --wrap "source scripts/env.sh >/dev/null 2>&1; export PYTHONPATH=$ROOT/src:\$PYTHONPATH; $SUMMARY_CMD" \
              | cut -d';' -f1)
        echo "summary: job $sid, starts when the ${#GRPO_IDS[@]} training job(s) have ended -> outputs/runs/stage4_summary.txt"
        record "$sid" s4-summary - - summary - - 0-00:30:00 -
    else
        echo "summary: would run after the training jobs -> outputs/runs/stage4_summary.txt"
    fi
elif [ "$SUMMARY" = 1 ]; then
    echo "summary: nothing to wait for. Run it now:  $SUMMARY_CMD"
fi

echo
echo "$n_new new GRPO job(s), $n_skip skipped (done or queued); at most $gpu_hours GPU-hours requested."
if [ "$SUBMIT" = 1 ]; then
    echo "Recorded in $JOBS_FILE. Watch:  squeue -u \$USER   (a model whose check fails has its jobs cancelled)"
else
    echo "Nothing submitted. Add --submit to submit this plan."
fi