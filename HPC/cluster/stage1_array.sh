#!/bin/bash
# Stage 1 frozen re-run (pre-registration §27): PPO on the single-hotel calibrated environment, 5 elasticities x 30
# seeds = 150 array tasks. Task i -> elasticity ELASTICITIES[i / 30], seed i % 30. Submit from the repo root:
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-149 HPC/cluster/stage1_array.sh
# Checkpoints: $REVPAR_CKPT_ROOT (default ~/RevPAR-Opti-ALL/checkpoints_stage1)/eps_<e>_s<seed>/{best,final}.
# Settings are those of scripts/train_calibrated.py (the 2026-08-21 Step C runs), 150 iterations. Re-submitting is
# safe: runs with final/ skip themselves.
#SBATCH --job-name=revpar-stage1
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=2048
#SBATCH --time=04:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
source HPC/cluster/ray_slurm_env.sh   # python env + Ray-under-Slurm fixes
export REVPAR_CKPT_ROOT=${REVPAR_CKPT_ROOT:-$HOME/RevPAR-Opti-ALL/checkpoints_stage1}
ELASTICITIES=(-0.4 -0.8 -1.2 -1.6 -2.0)
EPS=${ELASTICITIES[$(( SLURM_ARRAY_TASK_ID / 30 ))]}
SEED=$(( SLURM_ARRAY_TASK_ID % 30 ))
echo "=== stage 1 eps ${EPS} seed ${SEED} ${ITERS:-150} iters on $(hostname) [$(date -u +%FT%TZ)] ==="
python scripts/train_calibrated.py --elasticity "$EPS" --seed "$SEED" --iters "${ITERS:-150}" \
    --workers $(( SLURM_CPUS_PER_TASK - 1 ))
echo "=== done [$(date -u +%FT%TZ)] ==="
