#!/bin/bash
# Wider logged histories for offline learning (pre-registration section 29, addition of 2026-11-29, advisor item R6):
# as offline_data_array.sh, with the manager's deviation at sd 50 and 80 USD instead of 20, in the informed and the
# uninformed 100-room markets. One array task per (market, sd).
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-3 HPC/cluster/offline_wide_array.sh
# Output: data/offline_sd<sd>/<preset>/part_*.parquet and HPC/results/crn_planning/<preset>/parts/historial_sd<sd>_c*.csv
#SBATCH --job-name=revpar-offdata
#SBATCH -p short,medium,long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048
#SBATCH --time=06:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CELLS=(v2_medium_R1_kall v2_medium_R0_kall)
SDS=(50 80)
PRESET=${CELLS[$(( SLURM_ARRAY_TASK_ID / 2 ))]}
SD=${SDS[$(( SLURM_ARRAY_TASK_ID % 2 ))]}
export REVPAR_OFFLINE_NOISE=$SD REVPAR_OFFLINE_DATA=$PWD/data/offline_sd$SD
echo "=== ${PRESET} sd ${SD} on $(hostname) [$(date -u +%FT%TZ)] ==="
for start in $(seq 60000 100 60900); do
  python scripts/offline_data.py --preset "$PRESET" --start "$start" --count 100 --workers "$SLURM_CPUS_PER_TASK"
done
for start in 70000 70100; do
  python scripts/offline_data.py --preset "$PRESET" --test --start "$start" --count 100 --workers "$SLURM_CPUS_PER_TASK"
done
echo "=== done [$(date -u +%FT%TZ)] ==="
