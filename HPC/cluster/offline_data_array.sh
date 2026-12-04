#!/bin/bash
# Logged history for offline learning (pre-registration §16.7): one Slurm array task per market,
# 1,000 history nights (60000-60999) in blocks of 100, then the behaviour policy on the test
# nights 70000-70199. Fair DLP takes about 18 s per night per CPU: about 45 min per task.
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-5 --nice=10000 HPC/cluster/offline_data_array.sh
# Output: data/offline/<preset>/part_*.parquet and HPC/results/crn_planning/<preset>/parts/historial_c*.csv
# Re-submitting is safe: finished blocks are skipped.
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
CELLS=(v2_medium_R1_kall v2_loose_R1_kall v2_tight_R1_kall v2_medium_R0_kall v2_loose_R0_kall v2_tight_R0_kall)
PRESET=${CELLS[$SLURM_ARRAY_TASK_ID]}
echo "=== ${PRESET} on $(hostname) [$(date -u +%FT%TZ)] ==="
for start in $(seq 60000 100 60900); do
  python scripts/offline_data.py --preset "$PRESET" --start "$start" --count 100 --workers "$SLURM_CPUS_PER_TASK"
done
for start in 70000 70100; do
  python scripts/offline_data.py --preset "$PRESET" --test --start "$start" --count 100 --workers "$SLURM_CPUS_PER_TASK"
done
echo "=== done [$(date -u +%FT%TZ)] ==="
