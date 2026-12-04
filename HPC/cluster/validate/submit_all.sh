#!/bin/bash
# Submit the cluster validation suite (V1-V5; V6 timing comes from V3's progress.csv).
# Run on the Hypatia LOGIN node from the repo root:
#   cd ~/RevPAR-Opti-ALL && bash HPC/cluster/validate/submit_all.sh
# Everything is written under ~/validate/<stamp>/ (never into checkpoints_market/).
# V2 needs the parity checkpoint uploaded first to ~/validate/ckpt/$PARITY_RUN/best
# (see HPC_SETUP.md section 9). Compare with compare_parity.py when all jobs finish.
set -euo pipefail
PRESET=${PRESET:-v2_medium_R1_kall_noisy}
PARITY_RUN=${PARITY_RUN:-${PRESET}_lagged}
V="$HOME/validate/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$V" HPC/logs
T=HPC/cluster/train_array.sh
sub() { sbatch --parsable "$@"; }

j1=$(sub HPC/cluster/validate/run_tests.sh)                                                     # V1 pytest
j2=-
if [ -d "$HOME/validate/ckpt/$PARITY_RUN/best" ]; then                                          # V2 eval parity
  j2=$(sub -J revpar-evalpar -c 2 --mem-per-cpu=2048 -t 00:30:00 -o "HPC/logs/%x_%j.out" \
       HPC/cluster/validate/eval_parity.sh "$HOME/validate/ckpt/$PARITY_RUN/best" "$PRESET" lagged "$V/eval_cluster.json")
fi
j3=$(sub --array=0-1 -t 01:00:00 --export=ALL,REVPAR_CKPT_ROOT="$V/parity" $T "$PRESET" lagged 20)   # V3 train parity
j4=$(sub --array=0 -t 01:00:00 --export=ALL,REVPAR_CKPT_ROOT="$V/parity" $T v2_family lagged 5)       # V3 family
j5=$(sub --array=0 -t 00:02:00 --export=ALL,REVPAR_CKPT_ROOT="$V/resume" $T "$PRESET" lagged 30 --save-every 2)  # V4 killed
j6=$(sub --array=0 -t 00:30:00 --dependency=afterany:$j5 \
     --export=ALL,REVPAR_CKPT_ROOT="$V/resume" $T "$PRESET" lagged 30 --save-every 2)               # V4 resume
j7=$(sub --array=0-29 -t 00:20:00 --export=ALL,REVPAR_CKPT_ROOT="$V/scale" $T "$PRESET" lagged 1)   # V5 scale

printf "pytest=%s evalparity=%s parity=%s family=%s kill=%s resume=%s scale=%s\n" $j1 $j2 $j3 $j4 $j5 $j6 $j7 | tee "$V/jobs.txt"
echo "outputs: $V"
