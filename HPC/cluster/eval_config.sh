#!/bin/bash
# Evaluate every finished seed of one campaign configuration (scripts/campaign_eval.py).
# Submitted by campaign_manager.sh after each training array (afterany dependency);
# safe to re-run any time (incremental). From the repo root on Hypatia:
#   sbatch --export=ALL,REVPAR_CKPT_ROOT=$HOME/RevPAR-Opti-ALL/checkpoints_hpc30 HPC/cluster/eval_config.sh <preset> <regime>
# Evaluation only loads RLModules (no Ray cluster), one process, ~1-3 min per seed.
#SBATCH --job-name=revpar-eval
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4096
#SBATCH --time=08:00:00
#SBATCH -o HPC/logs/%x_%j.out

set -euo pipefail
[ $# -ge 2 ] || { echo "usage: sbatch $0 <preset> <regime>"; exit 2; }
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
python scripts/campaign_eval.py --root "${REVPAR_CKPT_ROOT:?set REVPAR_CKPT_ROOT}" \
    --preset "$1" --regime "$2" --out "${CAMPAIGN_OUT:-HPC/results/hpc30}"
