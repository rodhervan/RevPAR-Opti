#!/bin/bash
# Hyperparameter search (pre-registration §16): one Slurm array task per line of a trial
# file written by scripts/tune.py (line N = task N). Each task trains the trial on its cell
# and scores it on the validation nights. Submit FROM THE REPO ROOT on Hypatia:
#   n=$(grep -cvE '^\s*(#|$)' HPC/cluster/tune/ppo_lstm_stage1.txt)
#   sbatch --array=0-$((n-1)) HPC/cluster/tune_array.sh ppo_lstm HPC/cluster/tune/ppo_lstm_stage1.txt
# Checkpoints: checkpoints_tune/tune/<space>/<trial>_s<seed>; results: HPC/results/tune/<space>/runs/.
# Re-submitting is safe: finished trials skip training and evaluation.
#SBATCH --job-name=revpar-tune
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=2048
#SBATCH --time=08:00:00
#SBATCH -o HPC/logs/%x_%A_%a.out

set -euo pipefail
[ $# -eq 2 ] || { echo "usage: sbatch --array=0-N $0 <space> <trial file>"; exit 2; }
SPACE=$1 FILE=$2
source HPC/cluster/ray_slurm_env.sh   # python env + Ray-under-Slurm fixes
export REVPAR_CKPT_ROOT="${REVPAR_CKPT_ROOT:-$HOME/RevPAR-Opti-ALL/checkpoints_tune}"

mapfile -t LINES < <(grep -vE '^\s*(#|$)' "$FILE")
LINE=${LINES[$SLURM_ARRAY_TASK_ID]}
read -r TRIAL SEED PRESET REGIME ARGS <<< "$LINE"
echo "=== ${SPACE} ${TRIAL} seed ${SEED} on $(hostname) [$(date -u +%FT%TZ)]: ${ARGS} ==="
# shellcheck disable=SC2086
python scripts/train_market.py --preset "$PRESET" --regime "$REGIME" --seed "$SEED" \
    --workers $(( SLURM_CPUS_PER_TASK - 1 )) --run-dir "tune/${SPACE}/${TRIAL}_s${SEED}" $ARGS ${ITERS_OVERRIDE:+--iters $ITERS_OVERRIDE}
python scripts/tune.py eval --space "$SPACE" --line "$LINE"
echo "=== done [$(date -u +%FT%TZ)] ==="
