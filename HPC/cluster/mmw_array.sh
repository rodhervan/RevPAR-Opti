#!/bin/bash
# MMW optimality gap of SAA50-3p (pre-registration section 29, advisor item O3.3): one task per line of
# HPC/cluster/mmw_tasks.txt (a market and a block of its 30 fixed decision days), 1 CPU each. Needs the SAA50-3p
# price paths in HPC/results/crn_planning/<preset>/ (submit after the SAA50-3p arrays). Re-submitting is safe:
# finished days are skipped.
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-35 HPC/cluster/mmw_array.sh
# Output: HPC/results/mmw/<preset>/parts/c<chunk>.csv (report with scripts/mmw_gap.py --report).
#SBATCH --job-name=revpar-mmw
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3072
#SBATCH --time=30:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mapfile -t TASKS < <(grep -vE '^\s*(#|$)' HPC/cluster/mmw_tasks.txt)
read -r PRESET CHUNK CHUNKS <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "=== mmw ${PRESET} block ${CHUNK}/${CHUNKS} on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/mmw_gap.py --preset "$PRESET" --chunk "$CHUNK" --chunks "$CHUNKS"
echo "=== done [$(date -u +%FT%TZ)] ==="
