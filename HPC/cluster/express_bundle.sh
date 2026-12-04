#!/bin/bash
# One job on the express partition (1 job per user, up to 20 CPUs, up to 1 day) that runs the lines
# of a task file in parallel, PER CPUs each (author, 2026-10-28: express is a separate channel for
# offline learning §16.7, the LSTM baseline §17.4 and the robustness evaluations §18).
#   cd ~/RevPAR-Opti-ALL && sbatch HPC/cluster/express_bundle.sh <name> <task file> <cpus per task>
# Each task line is a shell command run from the repo root. Tasks must be idempotent (finished work
# skipped), so a bundle stopped by the time limit is simply resubmitted (HPC/cluster/express_chain.sh).
# Every task that uses Ray gets its own Ray temp dir, CPU count and object-store size, so the Ray
# instances sharing the node never attach to each other.
# Output: HPC/logs/express/<name>/<line>.log; HPC/campaign/express/<name>.done when every task exited 0.
#SBATCH --job-name=revpar-express
#SBATCH -p express
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=2048
#SBATCH --time=23:50:00
#SBATCH -o HPC/logs/%x_%j.out

set -uo pipefail
NAME=$1 TASKS=$2 PER=${3:-4}
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAY_DEDUP_LOGS=0 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
SLOTS=$(( SLURM_CPUS_PER_TASK / PER ))
LOGS=HPC/logs/express/$NAME
mkdir -p "$LOGS" HPC/campaign/express
_node_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
_task_mb=$(( PER * ${SLURM_MEM_PER_CPU:-2048} ))
OBJ=$(awk -v a="$_task_mb" -v n="$_node_kb" 'BEGIN {printf "%.6f", a * 1024 * 0.25 / n}')
echo "=== $NAME: $(grep -cvE '^\s*(#|$)' "$TASKS") tasks, $SLOTS at a time x $PER CPUs on $(hostname) [$(date -u +%FT%TZ)] ==="

run_task() {   # line number, command
    local i=$1 cmd=$2
    ( export SLURM_CPUS_PER_TASK=$PER RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}_$i" \
             RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=$OBJ
      bash -c "$cmd" > "$LOGS/$i.log" 2>&1
      rc=$?
      rm -rf "/tmp/ray_${SLURM_JOB_ID}_$i"
      echo "$i rc=$rc [$(date -u +%FT%TZ)]" >> "$LOGS/status.txt"
      exit $rc )
}

fail=0 i=0
while IFS= read -r cmd; do
    [[ -z "${cmd// }" || "$cmd" == \#* ]] && continue
    i=$((i + 1))
    while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do wait -n || fail=$((fail + 1)); done
    run_task "$i" "$cmd" &
    sleep 2                                  # stagger Ray startups
done < "$TASKS"
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=$((fail + 1)); done
echo "=== $NAME done: $i tasks, $fail failed [$(date -u +%FT%TZ)] ==="
[ "$fail" -eq 0 ] && date -u +%FT%TZ > "HPC/campaign/express/$NAME.done"
exit 0
