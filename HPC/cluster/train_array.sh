#!/bin/bash
# Multi-seed training: one Slurm array task per seed, each a scripts/train_market.py run.
# Submit FROM THE REPO ROOT on Hypatia; arguments after the script go to it:
#   cd ~/RevPAR-Opti-ALL && mkdir -p HPC/logs
#   sbatch --array=0-29 HPC/cluster/train_array.sh <preset> <regime> [iters] [extra train_market args...]
#   sbatch --array=0-29%20 ...          # at most 20 tasks at once (20 x 5 = 100 CPUs)
#   sbatch --export=ALL,SEED_OFFSET=100 --array=0-29 ...               # seeds 100-129
#   sbatch --export=ALL,REVPAR_CKPT_ROOT=$HOME/scratch_ckpts ...        # write elsewhere
# Seed = SEED_OFFSET + SLURM_ARRAY_TASK_ID. Re-submitting is safe: finished runs
# (final/ exists) skip themselves, interrupted ones resume from latest/.
# Resources: 1 driver/learner + 4 env runners = 5 CPUs, 2 GB each. short = max 2 days,
# 120 CPUs per user (24 tasks of 5 run concurrently; the rest wait in the queue).
# Measured 2026-10-09: ~10.5 s/iter (150 iters ~27 min; v2_family 300 iters ~1 h), peak
# memory ~3 GB. The 6 h default leaves room; never let pre-registered runs hit the limit
# (a resumed run is valid but not bit-identical to an uninterrupted one).
#SBATCH --job-name=revpar-train
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=2048
#SBATCH --time=06:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
[ $# -ge 2 ] || { echo "usage: sbatch --array=0-29 $0 <preset> <regime> [iters] [extra args]"; exit 2; }
PRESET=$1 REGIME=$2 ITERS=${3:-150}
shift $(( $# >= 3 ? 3 : 2 ))
source HPC/cluster/ray_slurm_env.sh   # python env + Ray-under-Slurm fixes

SEED=$(( ${SEED_OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "=== ${PRESET} / ${REGIME} / seed ${SEED} / ${ITERS} iters on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/train_market.py --preset "$PRESET" --regime "$REGIME" --seed "$SEED" \
    --iters "$ITERS" --workers $(( SLURM_CPUS_PER_TASK - 1 )) "$@"
echo "=== done seed ${SEED} [$(date -u +%FT%TZ)] ==="
