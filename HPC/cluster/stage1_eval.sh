#!/bin/bash
# Stage 1 frozen re-run, evaluation (pre-registration §27): one array task per elasticity.
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-4 --dependency=afterany:<train array> HPC/cluster/stage1_eval.sh
# Output: data/results/stage1/{step_c,episodes}_<e>.csv
#SBATCH --job-name=revpar-stage1-eval
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4096
#SBATCH --time=06:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
ELASTICITIES=(-0.4 -0.8 -1.2 -1.6 -2.0)
EPS=${ELASTICITIES[$SLURM_ARRAY_TASK_ID]}
echo "=== stage 1 eval eps ${EPS} on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/stage1_eval.py --eps "$EPS" --ckpt-root "${CKPT_ROOT:-$HOME/RevPAR-Opti-ALL/checkpoints_stage1}"
echo "=== done [$(date -u +%FT%TZ)] ==="
