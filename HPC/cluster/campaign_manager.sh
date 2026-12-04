#!/bin/bash
# Campaign manager: feeds a multi-seed campaign to Slurm under the per-user job cap
# (300 submitted jobs; each array task counts as one). Runs as a small Slurm job itself.
#
# For each manifest line "<tier> <preset> <regime> <iters> [train_market.py args...]"
# (in order) it submits
#   - a training array (HPC/cluster/train_array.sh, seeds from ARRAY) into REVPAR_CKPT_ROOT
#   - an evaluation job (HPC/cluster/eval_config.sh) that starts after the array ends
# while (our queued + running tasks) stays below MAXQ. When everything has been
# submitted and has finished, it runs up to REPAIR_ROUNDS repair passes: seeds without
# final/ are resubmitted (they resume from latest/; logged in repairs.txt) and their
# configuration re-evaluated. Then it writes DONE and exits.
#
# All state lives in HPC/campaign/<CAMPAIGN>/ (submitted.txt, repairs.txt, manager.log),
# so the manager can be restarted at any time and continues where it stopped. Near the
# 2-day limit it resubmits itself.
#
# Start (from the repo root on Hypatia):
#   sbatch HPC/cluster/campaign_manager.sh
# Test settings: sbatch --export=ALL,CAMPAIGN=test,MANIFEST=...,ARRAY=0-1,ITERS_OVERRIDE=2 ...
#SBATCH --job-name=revpar-campaign
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1024
#SBATCH --time=2-00:00:00
#SBATCH -o HPC/logs/%x_%j.out

set -uo pipefail
CAMPAIGN=${CAMPAIGN:-hpc30}
MANIFEST=${MANIFEST:-HPC/cluster/campaign_${CAMPAIGN}.txt}
ROOT=${REVPAR_CKPT_ROOT:-$HOME/RevPAR-Opti-ALL/checkpoints_${CAMPAIGN}}
OUT=${CAMPAIGN_OUT:-HPC/results/${CAMPAIGN}}
ARRAY=${ARRAY:-0-29}
MAXQ=${MAXQ:-280}
REPAIR_ROUNDS=${REPAIR_ROUNDS:-2}
SLEEP=${SLEEP:-120}
STATE=HPC/campaign/${CAMPAIGN}
mkdir -p "$STATE" HPC/logs "$ROOT"
START=$(date +%s)
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATE/manager.log"; }

seeds_of() {  # expand "0-29" or "0-1,5" into a list
  local s out=() a b
  for s in ${1//,/ }; do
    if [[ $s == *-* ]]; then a=${s%-*}; b=${s#*-}; for ((i=a; i<=b; i++)); do out+=("$i"); done
    else out+=("$s"); fi
  done
  echo "${out[@]}"
}
NSEEDS=$(seeds_of "$ARRAY" | wc -w)
queued() { squeue -u "$USER" -h -r | wc -l; }
ours_active() {  # this campaign's own training and evaluation jobs still queued or running
  local ids
  ids=$(awk '{for (i = 5; i <= 6; i++) if ($i ~ /^[0-9]+$/) print $i}' "$STATE/submitted.txt" "$STATE/repairs.txt" 2>/dev/null | sort -u | paste -sd,)
  [ -z "$ids" ] && { echo 0; return; }
  squeue -h -r -j "$ids" 2>/dev/null | wc -l
}
run_dir() { [ "$3" -eq 0 ] && echo "$ROOT/$1_$2" || echo "$ROOT/$1_$2_s$3"; }
missing_seeds() {  # seeds of ARRAY without final/
  local p=$1 r=$2 s miss=()
  for s in $(seeds_of "$ARRAY"); do [ -d "$(run_dir "$p" "$r" "$s")/final" ] || miss+=("$s"); done
  local IFS=,; echo "${miss[*]}"
}

submit() {  # preset regime iters array_spec logfile [extra train args] -> appends to logfile
  local p=$1 r=$2 it=$3 spec=$4 arr ev extra=${6:-}
  it=${ITERS_OVERRIDE:-$it}
  # shellcheck disable=SC2086  # extra args are split on purpose
  # TRAIN_SBATCH_ARGS: extra sbatch options for training arrays, e.g. "-p short,medium,long --time=24:00:00"
  arr=$(sbatch --parsable ${TRAIN_SBATCH_ARGS:-} --array="$spec" --export=ALL,REVPAR_CKPT_ROOT="$ROOT" \
        HPC/cluster/train_array.sh "$p" "$r" "$it" $extra) || { log "SUBMIT FAILED train $p $r"; return 1; }
  arr=${arr%%;*}
  ev=$(sbatch --parsable --dependency=afterany:"$arr" \
        --export=ALL,REVPAR_CKPT_ROOT="$ROOT",CAMPAIGN_OUT="$OUT" \
        HPC/cluster/eval_config.sh "$p" "$r") || { log "SUBMIT FAILED eval $p $r"; ev=none; }
  ev=${ev%%;*}
  echo "$p $r $it $spec $arr $ev $(date -u +%FT%TZ)" >> "$5"
  log "submitted $p $r seeds=$spec iters=$it train=$arr eval=$ev"
}

wait_for_room() {  # need $1 free job slots
  while [ $(( $(queued) + $1 )) -gt "$MAXQ" ]; do sleep "$SLEEP"; self_resubmit_if_late; done
}
self_resubmit_if_late() {
  if [ $(( $(date +%s) - START )) -gt $(( 47 * 3600 )) ]; then
    log "near the time limit: resubmitting the manager"
    sbatch --export=ALL HPC/cluster/campaign_manager.sh && exit 0
  fi
}

log "manager start: campaign=$CAMPAIGN manifest=$MANIFEST root=$ROOT out=$OUT array=$ARRAY maxq=$MAXQ"
touch "$STATE/submitted.txt" "$STATE/repairs.txt"

# Pass 1: submit every configuration once, in manifest order
while read -r tier preset regime iters extra; do
  iters=${iters%$'\r'}; regime=${regime%$'\r'}; extra=${extra%$'\r'}   # tolerate CRLF manifests
  [[ -z "${tier:-}" || "$tier" == \#* ]] && continue
  grep -q "^$preset $regime " "$STATE/submitted.txt" && continue
  miss=$(missing_seeds "$preset" "$regime")
  if [ -z "$miss" ]; then
    echo "$preset $regime ${ITERS_OVERRIDE:-$iters} - done-before - $(date -u +%FT%TZ)" >> "$STATE/submitted.txt"
    log "already complete: $preset $regime"; continue
  fi
  wait_for_room $(( NSEEDS + 1 ))
  submit "$preset" "$regime" "$iters" "$miss" "$STATE/submitted.txt" "$extra"
done < "$MANIFEST"
log "pass 1 complete: every configuration submitted"

# Repair passes: after all our jobs finish, resubmit seeds without final/
for round in $(seq 1 "$REPAIR_ROUNDS"); do
  while [ "$(ours_active)" -gt 0 ]; do sleep "$SLEEP"; self_resubmit_if_late; done
  n=0
  while read -r tier preset regime iters extra; do
    iters=${iters%$'\r'}; regime=${regime%$'\r'}; extra=${extra%$'\r'}
    [[ -z "${tier:-}" || "$tier" == \#* ]] && continue
    miss=$(missing_seeds "$preset" "$regime")
    [ -z "$miss" ] && continue
    n=$((n + 1))
    wait_for_room $(( $(echo "${miss//,/ }" | wc -w) + 1 ))
    submit "$preset" "$regime" "$iters" "$miss" "$STATE/repairs.txt" "$extra"
  done < "$MANIFEST"
  log "repair round $round: $n configuration(s) resubmitted"
  [ "$n" -eq 0 ] && break
done
while [ "$(ours_active)" -gt 0 ]; do sleep "$SLEEP"; self_resubmit_if_late; done
log "campaign finished"; date -u +%FT%TZ > "$STATE/DONE"
