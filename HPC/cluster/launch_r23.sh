#!/bin/bash
# Pre-registration section 29 (2026-11-27): combined informed market (campaign lrinv, 120 runs, with its
# fixed-customer evaluation), then the tuning ablation (six campaigns of 30 runs, after lrinv's manager ends).
#   bash HPC/cluster/launch_r23.sh
set -euo pipefail
R=$HOME/RevPAR-Opti-ALL
M=$(sbatch --parsable --export=ALL,CAMPAIGN=lrinv,MAXQ=${MAXQ:-200} HPC/cluster/campaign_manager.sh)
E=$(sbatch --parsable --array=0-1 --dependency=afterany:"$M"   --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_lrinv.txt,CKPT_ROOT=$R/checkpoints_lrinv,NO_PLANNER=1   HPC/cluster/crn_eval.sh)
echo "lrinv manager $M, fixed-customer evaluation $E"
for k in lr ent batch mb lam vf; do
  A=$(sbatch --parsable --dependency=afterany:"$M" --export=ALL,CAMPAIGN=abl_$k,MAXQ=${MAXQ:-200} HPC/cluster/campaign_manager.sh)
  echo "abl_$k manager $A"
done
