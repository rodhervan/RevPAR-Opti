#!/bin/bash
# Exact upper estimate of the SAA50-3p optimality gap (pre-registration section 29, addition of 2026-11-29, advisor
# item O3.3): scripts/mmw_exact.py, one task per (market, decision day), the first 10 of the 30 fixed days of each of
# the six markets; the ten replications of a day run in parallel. Needs HPC/results/crn_planning/<preset>/ (SAA50-3p
# paths). Re-submitting is safe: finished days are skipped.
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-59 HPC/cluster/mmw_exact_array.sh
# Output: HPC/results/mmw_exact/<preset>/d<k>.csv (report with scripts/mmw_exact.py --report).
#SBATCH --job-name=revpar-mmwx
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2048
#SBATCH --time=24:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
CELLS=(v2_tight_R1_kall v2_medium_R1_kall v2_loose_R1_kall v2_tight_R0_kall v2_medium_R0_kall v2_loose_R0_kall)
PRESET=${CELLS[$(( SLURM_ARRAY_TASK_ID / 10 ))]}
INDEX=$(( SLURM_ARRAY_TASK_ID % 10 ))
echo "=== mmw exact ${PRESET} day ${INDEX} on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/mmw_exact.py --preset "$PRESET" --index "$INDEX" --workers "$SLURM_CPUS_PER_TASK"
echo "=== done [$(date -u +%FT%TZ)] ==="
