#!/bin/bash
# Releases the Stage 1 re-run (pre-registration §27) once the jobs it depends on have ended: the job-submit cap
# (300 per user, array tasks included) does not leave room to queue 150 tasks while campaign e38 is queued.
#   sbatch --dependency=afterany:<jobs> HPC/cluster/stage1_release.sh
#SBATCH --job-name=revpar-stage1-release
#SBATCH -p short
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=512
#SBATCH --time=00:10:00
#SBATCH -o HPC/logs/%x_%j.out
set -euo pipefail
cd ~/RevPAR-Opti-ALL
T=$(sbatch --parsable --array=0-149 HPC/cluster/stage1_array.sh)
E=$(sbatch --parsable --dependency=afterany:$T --array=0-4 HPC/cluster/stage1_eval.sh)
echo "[$(date -u +%FT%TZ)] stage 1 released: train $T eval $E" | tee -a HPC/logs/stage1_released.txt
