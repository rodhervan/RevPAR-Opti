#!/bin/bash
# Fixed-customer evaluation + clairvoyant planner for one market (scripts/crn_eval.py,
# pre-registration §15). One array task per preset listed in HPC/cluster/crn_markets.txt:
#   cd ~/RevPAR-Opti-ALL && sbatch --array=0-9 HPC/cluster/crn_eval.sh
# Evaluation only loads RLModules (no Ray cluster); the planner runs nights in parallel.
#SBATCH --job-name=revpar-crn
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048
#SBATCH --time=12:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
module load python/3.11
source "$HOME/envs/revpar/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
mapfile -t MARKETS < <(grep -vE '^\s*(#|$)' "${MARKETS_FILE:-HPC/cluster/crn_markets.txt}")   # §26: MARKETS_FILE
PRESET=${MARKETS[$SLURM_ARRAY_TASK_ID]}
echo "=== crn eval ${PRESET} on $(hostname) [$(date -u +%FT%TZ)] ==="
# §16 (new algorithms against the §15 planner): --export=ALL,CKPT_ROOT=...,CRN_OUT=...,LABEL=PPO-LSTM,AGENTS_ONLY=1
python scripts/crn_eval.py --preset "$PRESET" --ckpt-root "${CKPT_ROOT:-$HOME/RevPAR-Opti-ALL/checkpoints_hpc30}" \
    --out "${CRN_OUT:-HPC/results/crn}" --workers "$SLURM_CPUS_PER_TASK" ${NIGHTS:+--nights $NIGHTS} \
    ${LABEL:+--label "$LABEL"} ${AGENTS_ONLY:+--agents-only} ${FINISHED_ONLY:+--finished-only} ${NO_PLANNER:+--no-planner}
echo "=== done [$(date -u +%FT%TZ)] ==="
