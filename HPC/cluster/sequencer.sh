#!/bin/bash
# One task at a time (author, 2026-10-24): runs the steps of HPC/cluster/sequence.txt in order.
# Each step is one of
#   wait <file>[,<file>...]     until every marker file exists (a pipeline's or campaign's DONE)
#   waitjob <jobid>             until the job (all its array tasks) has left the queue
#   drained <campaign>[,...]    until the campaign manager(s) submitted everything and no training or
#                               tuning task of ours waits in the queue (the next task starts in the tail)
#   release <jobid>             scontrol release of a held job
#   run <shell command>         e.g. an sbatch of the next pipeline
# The index of the next step is kept in HPC/campaign/sequencer/next, so the sequencer can be
# stopped and resubmitted at any time and continues where it was; edit sequence.txt to reorder
# steps that have not run yet. Progress: HPC/campaign/sequencer/log.
#   cd ~/RevPAR-Opti-ALL && sbatch HPC/cluster/sequencer.sh
#SBATCH --job-name=revpar-seq
#SBATCH -p long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=512
#SBATCH --time=25-00:00:00
#SBATCH -o HPC/logs/%x_%j.out

set -uo pipefail
STATE=HPC/campaign/sequencer
mkdir -p "$STATE"
[ -f "$STATE/next" ] || echo 0 > "$STATE/next"
POLL=${POLL:-600}
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATE/log"; }
log "sequencer start (job ${SLURM_JOB_ID:-local})"

while true; do
  mapfile -t STEPS < <(grep -vE '^\s*(#|$)' HPC/cluster/sequence.txt)
  i=$(cat "$STATE/next")
  [ "$i" -ge "${#STEPS[@]}" ] && { log "all steps done"; break; }
  step=${STEPS[$i]%$'\r'}
  kind=${step%% *}; arg=${step#* }
  case "$kind" in
    wait)
      ok=1
      for f in ${arg//,/ }; do [ -f "$f" ] || ok=0; done
      if [ "$ok" -eq 0 ]; then sleep "$POLL"; continue; fi
      log "step $i done: $step" ;;
    drained)
      # the campaign(s) submitted everything and none of their training tasks waits in the queue:
      # the next task may start and soak up the slots this one no longer needs
      ok=1
      for c in ${arg//,/ }; do grep -q "pass 1 complete" "HPC/campaign/$c/manager.log" 2>/dev/null || ok=0; done
      pend=$(squeue -u "$USER" -h -r -t PD -o "%j" | grep -cE "^revpar-(train|tune)$")
      if [ "$ok" -eq 0 ] || [ "$pend" -gt 0 ]; then sleep "$POLL"; continue; fi
      log "step $i done: $step (all submitted, none waiting)" ;;
    waitjob)
      if squeue -h -j "$arg" 2>/dev/null | grep -q .; then sleep "$POLL"; continue; fi
      log "step $i done: $step (job left the queue)" ;;
    release)
      if scontrol release $arg; then log "step $i: released $arg"
      else log "step $i: release $arg failed (already running or gone?); continuing"; fi ;;
    run)
      if out=$(bash -c "$arg" 2>&1); then log "step $i: ran: $arg -> $out"
      else log "step $i: FAILED: $arg -> $out; retrying in $POLL s"; sleep "$POLL"; continue; fi ;;
    *) log "step $i: unknown step '$step'; stopping"; exit 2 ;;
  esac
  echo $((i + 1)) > "$STATE/next"
done
