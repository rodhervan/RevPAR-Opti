#!/bin/bash
# V1: run the repo's pytest suite on a compute node with the cluster env.
#   cd ~/RevPAR-Opti-ALL && sbatch HPC/cluster/validate/run_tests.sh
#SBATCH --job-name=revpar-pytest
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:30:00
#SBATCH -o HPC/logs/%x_%j.out
set -euo pipefail
source HPC/cluster/ray_slurm_env.sh
python -m pytest -q -p no:cacheprovider tests
