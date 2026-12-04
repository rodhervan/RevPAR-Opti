#!/usr/bin/env bash
# Run ON HYPATIA (login node; it has internet) to build/refresh the Python env.
#   bash ~/RevPAR-Opti-ALL/HPC/cluster/setup_env.sh
# Creates ~/envs/revpar (venv on the python/3.11 module) with CPU-only torch and
# the repo's requirements.txt minus the CUDA wheels, plus `pip install -e .`.
# Jobs must `module load python/3.11` before `source ~/envs/revpar/bin/activate`.
set -euo pipefail
REPO="${REPO:-$HOME/RevPAR-Opti-ALL}"
VENV="${VENV:-$HOME/envs/revpar}"

module load python/3.11
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip wheel

TORCH_VER=$(grep -E '^torch==' "$REPO/requirements.txt" | sed -E 's/torch==([^+]+).*/\1/')
python -m pip install -q "torch==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cpu

# Everything else from requirements.txt except GPU-only / torch-family pins.
grep -vE '^(torch|torchvision|torchaudio|triton|nvidia-|cuda-)' "$REPO/requirements.txt" > "$VENV/requirements-hpc.txt"
python -m pip install -q -r "$VENV/requirements-hpc.txt" pytest   # pytest: validation suite (V1)
python -m pip install -q --no-deps -e "$REPO"

python - <<'PY'
import sys, torch, ray, gymnasium, numpy, pandas, revpar
print("python", sys.version.split()[0], "| torch", torch.__version__, "| ray", ray.__version__,
      "| gymnasium", gymnasium.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
print("env OK:", sys.prefix)
PY
