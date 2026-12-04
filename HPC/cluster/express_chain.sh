#!/bin/bash
# Feeds the express partition (1 submitted job per user) one bundle after another (author, 2026-10-28).
# Reads HPC/cluster/express_queue.txt on every pass (lines: <name> <task file> <cpus per task>), so
# bundles can be appended or reordered while this runs; never edit THIS file while it runs.
# A bundle is finished when HPC/campaign/express/<name>.done exists; one that ends without it
# (time limit or a failed task) is resubmitted, at most 3 times, then skipped and logged.
#   cd ~/RevPAR-Opti-ALL && sbatch HPC/cluster/express_chain.sh
#SBATCH --job-name=revpar-xchain
#SBATCH -p long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=512
#SBATCH --time=20-00:00:00
#SBATCH -o HPC/logs/%x_%j.out

set -uo pipefail
STATE=HPC/campaign/express
QUEUE=HPC/cluster/express_queue.txt
POLL=${POLL:-120}
mkdir -p "$STATE"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$STATE/chain.log"; }
log "chain start"
while true; do
    if squeue -u "$USER" -h -p express | grep -q .; then sleep "$POLL"; continue; fi
    next=""
    while read -r name tasks per; do
        [[ -z "${name:-}" || "$name" == \#* ]] && continue
        [ -f "$STATE/$name.done" ] && continue
        tries=$(grep -c "^$name " "$STATE/submitted.txt" 2>/dev/null || true)
        if [ "${tries:-0}" -ge 3 ]; then
            grep -q "^$name$" "$STATE/skipped.txt" 2>/dev/null || { echo "$name" >> "$STATE/skipped.txt"; log "skipped $name after 3 tries"; }
            continue
        fi
        next="$name $tasks ${per%$'\r'}"; break
    done < "$QUEUE"
    if [ -z "$next" ]; then sleep "$POLL"; continue; fi
    read -r name tasks per <<< "$next"
    if jid=$(sbatch --parsable HPC/cluster/express_bundle.sh "$name" "$tasks" "$per" 2>&1); then
        echo "$name $jid $(date -u +%FT%TZ)" >> "$STATE/submitted.txt"; log "submitted $name ($tasks, $per CPUs/task) as $jid"
    else
        log "submit failed for $name: $jid"
    fi
    sleep "$POLL"
done
