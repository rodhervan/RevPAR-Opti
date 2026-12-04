#!/bin/bash
# Dummy end-to-end test: 3-task job array (seeds 0-2), each runs the env
# diagnostics and a 2-iteration RLlib PPO run of scripts/train_market.py.
# Submit FROM THE REPO ROOT on Hypatia (log paths are relative to it):
#   cd ~/RevPAR-Opti-ALL && mkdir -p HPC/logs && sbatch HPC/cluster/smoke_test.sh
#SBATCH --job-name=revpar-smoke
#SBATCH -p short
#SBATCH --array=0-2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:30:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
source HPC/cluster/ray_slurm_env.sh   # python env + Ray-under-Slurm fixes

# Keep dummy checkpoints out of checkpoints_market/ (a finished final/ there
# would make the real run of that preset/seed skip itself).
export REVPAR_CKPT_ROOT="$HOME/smoke_runs/${SLURM_ARRAY_JOB_ID}"
SEED=$(( ${SEED_OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "=== task ${SLURM_ARRAY_TASK_ID} seed ${SEED} on $(hostname) [$(date -u +%FT%TZ)] ==="
python HPC/cluster/smoke_check.py
python scripts/train_market.py --preset memoryless --regime lagged --seed "$SEED" \
    --iters 2 --workers $(( SLURM_CPUS_PER_TASK - 1 )) --save-every 1
echo "=== done seed ${SEED} [$(date -u +%FT%TZ)] ==="
