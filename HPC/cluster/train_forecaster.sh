#!/bin/bash
# Train the standalone LSTM demand forecasters (pre-registration 17.4): one array task per market.
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-5 HPC/cluster/train_forecaster.sh
# Writes data/forecasters/<market key>.pt and report_<preset>.csv (read by DLP-LSTM / SAA-LSTM).
#SBATCH --job-name=revpar-fcast
#SBATCH -p short,medium,long
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4096
#SBATCH --time=04:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
CELLS=(v2_medium_R1_kall v2_loose_R1_kall v2_tight_R1_kall v2_medium_R0_kall v2_loose_R0_kall v2_tight_R0_kall)
P=${CELLS[$SLURM_ARRAY_TASK_ID]}
echo "=== forecaster ${P} on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/train_forecaster.py --presets "$P"
echo "=== done [$(date -u +%FT%TZ)] ==="
