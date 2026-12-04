#!/bin/bash
# Unattended §16 pipeline for one algorithm ("space" of scripts/tune.py):
#   stage 1 (HPC/cluster/tune/<space>_stage1.txt, committed beforehand)
#   -> stage 2 (tune.py stage2) -> selection + stage-3 manifest (tune.py manifest)
#   -> 30 seeds on the 6 base cells (campaign_manager.sh, CAMPAIGN=algo_<space>)
#   -> fixed-customer evaluation against the §15 planner (crn_eval.sh --agents-only).
# A small 1-CPU job on the 'long' partition; training jobs go to any of PARTS, where Slurm
# starts them first (each partition has its own per-user CPU limit). Start from the repo root:
#   sbatch --export=ALL,SPACE=sac,LABEL=SAC HPC/cluster/tune_pipeline.sh
# Restart-safe: finished steps are skipped, and a stage whose array is still queued is waited
# for, not resubmitted. Progress: HPC/campaign/pipeline_<space>/pipeline.log; DONE at the end.
#SBATCH --job-name=revpar-pipeline
#SBATCH -p long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2048
#SBATCH --time=20-00:00:00
#SBATCH -o HPC/logs/%x_%j.out

set -uo pipefail
SPACE=${SPACE:?set SPACE} LABEL=${LABEL:?set LABEL}
PARTS=${PARTS:-short,medium,long} TIME=${TIME:-24:00:00} REGIMES=${REGIMES:-lagged,blind}
MAXQ=${MAXQ:-120} POLL=${POLL:-300}
STATE=HPC/campaign/pipeline_${SPACE}
RUNS=HPC/results/tune/${SPACE}/runs
mkdir -p "$STATE" HPC/logs
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATE/pipeline.log"; }
queued() { squeue -h -j "$1" 2>/dev/null | grep -q .; }
wait_job() { while queued "$1"; do sleep "$POLL"; done; }

missing_idx() {  # comma list of task indices (0-based trial lines) without a results file
  grep -vE '^\s*(#|$)' "$1" | awk -v d="$RUNS" '
    { f = d "/" $1 "_s" $2 ".csv"; if (system("test -f " f) != 0) m = m (m == "" ? "" : ",") NR - 1 }
    END { print m }'
}

run_stage() {  # trial file: submit missing trials, wait, one repair pass
  local f=$1 rec jid idx pass
  rec=$(grep "^$f " "$STATE/jobs.txt" 2>/dev/null | tail -1 | cut -d' ' -f2)
  if [ -n "$rec" ] && queued "$rec"; then log "waiting for $f (job $rec, submitted earlier)"; wait_job "$rec"; fi
  for pass in 1 2; do
    idx=$(missing_idx "$f")
    [ -z "$idx" ] && { log "$f complete"; return 0; }
    jid=$(sbatch --parsable -p "$PARTS" --time="$TIME" --array="$idx" \
          HPC/cluster/tune_array.sh "$SPACE" "$f") || { log "SUBMIT FAILED $f"; sleep "$POLL"; continue; }
    jid=${jid%%;*}
    echo "$f $jid" >> "$STATE/jobs.txt"
    log "submitted $f tasks $idx as job $jid (pass $pass)"
    wait_job "$jid"
  done
  idx=$(missing_idx "$f")
  [ -z "$idx" ] || log "WARNING: $f still missing tasks $idx after repair; continuing with what exists"
}

log "pipeline start: space=$SPACE label=$LABEL parts=$PARTS time=$TIME regimes=$REGIMES"

# Stage 1
S1=HPC/cluster/tune/${SPACE}_stage1.txt
[ -f "$S1" ] || { log "missing $S1"; exit 2; }
run_stage "$S1"

# Stage 2
S2=HPC/cluster/tune/${SPACE}_stage2.txt
[ -f "$S2" ] || python scripts/tune.py stage2 --space "$SPACE" | tee -a "$STATE/pipeline.log"
run_stage "$S2"

# Selection and stage-3 manifest
MAN=HPC/cluster/campaign_algo_${SPACE}.txt
[ -f "$MAN" ] || python scripts/tune.py manifest --space "$SPACE" --regimes "$REGIMES" | tee -a "$STATE/pipeline.log"
[ -f "$MAN" ] || { log "no stage-3 manifest (selection failed)"; exit 3; }

# Stage 3: 30 seeds through the campaign manager (it handles the job cap and repairs)
export CAMPAIGN=algo_${SPACE} MANIFEST=$MAN MAXQ
export REVPAR_CKPT_ROOT=$HOME/RevPAR-Opti-ALL/checkpoints_algos/${SPACE}
export CAMPAIGN_OUT=HPC/results/algos/${SPACE}
export TRAIN_SBATCH_ARGS="-p $PARTS --time=$TIME"
if [ ! -f "HPC/campaign/$CAMPAIGN/DONE" ]; then
  if [ ! -f "$STATE/manager_started" ]; then   # the manager resubmits itself; started once
    jid=$(sbatch --parsable --export=ALL HPC/cluster/campaign_manager.sh) && touch "$STATE/manager_started"
    log "stage 3 manager submitted (job $jid)"
  fi
  while [ ! -f "HPC/campaign/$CAMPAIGN/DONE" ]; do sleep "$POLL"; done
fi
log "stage 3 complete"

# Fixed-customer evaluation of the new agents (first 6 markets = the base cells)
if [ ! -f "$STATE/crn_done" ]; then
  export CKPT_ROOT=$REVPAR_CKPT_ROOT CRN_OUT=HPC/results/crn_algos/${SPACE} AGENTS_ONLY=1 LABEL
  jid=$(sbatch --parsable --export=ALL --array=0-5 HPC/cluster/crn_eval.sh) && log "crn evaluation job $jid"
  wait_job "${jid%%;*}"
  touch "$STATE/crn_done"
fi
date -u +%FT%TZ > "$STATE/DONE"
log "pipeline finished"
