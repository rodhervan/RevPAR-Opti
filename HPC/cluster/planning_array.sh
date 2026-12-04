#!/bin/bash
# Fair planning policies (pre-registration §17.1): one Slurm array task per line of
# HPC/cluster/planning_tasks.txt (a market, a policy and a block of nights), 1 CPU each.
#   cd ~/RevPAR-Opti-ALL && n=$(grep -cvE '^\s*(#|$)' HPC/cluster/planning_tasks.txt)
#   sbatch --array=0-$((n-1)) HPC/cluster/planning_array.sh
# Output: HPC/results/crn_planning/<preset>/parts/*.csv (merge with planning_eval.py --merge).
# Re-submitting is safe: finished nights are skipped.
#SBATCH --job-name=revpar-plan
#SBATCH -p short,medium,long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3072
#SBATCH --time=12:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
TASK_FILE=${TASK_FILE:-HPC/cluster/planning_tasks.txt}
mapfile -t TASKS < <(grep -vE '^\s*(#|$)' "$TASK_FILE")
read -r PRESET POLICY INFO CHUNK CHUNKS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "=== ${PRESET} ${POLICY} ${INFO} block ${CHUNK}/${CHUNKS} on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/planning_eval.py --presets "$PRESET" --policies "$POLICY" --infos "$INFO" \
    --chunk "$CHUNK" --chunks "$CHUNKS" --workers 1 ${NIGHTS:+--nights $NIGHTS}
echo "=== done [$(date -u +%FT%TZ)] ==="
