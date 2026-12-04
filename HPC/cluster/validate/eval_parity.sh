#!/bin/bash
# V2 wrapper: sbatch [opts] HPC/cluster/validate/eval_parity.sh <ckpt_dir> <preset> <regime> <out.json>
set -euo pipefail
source HPC/cluster/ray_slurm_env.sh
python HPC/cluster/validate/eval_parity.py "$@"
