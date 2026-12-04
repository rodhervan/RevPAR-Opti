#!/bin/bash
# Pre-registration section 29, addition of 2026-11-29 (author: "queue everything"). One task after another:
#   1. the missing blind seed 22 of the combined 150-room market (its run left no best checkpoint and is moved aside),
#      then the fixed-customer evaluation of that market again (it only adds the missing seed);
#   2. exact upper estimate of the SAA50-3p gap (60 tasks of 10 CPUs);
#   3. campaign cross (480 runs) and its fixed-customer evaluation;
#   4. wider offline logs: the histories (4 tasks), then BC and CQL at sd 50 and 80 (240 runs) and their
#      fixed-customer evaluation.
#   bash HPC/cluster/launch_r24.sh
set -euo pipefail
R=$HOME/RevPAR-Opti-ALL
cd "$R"
D=checkpoints_lrinv/v2_loose_R1_kall_lrinv_blind_s22
if [ -d "$D" ] && [ ! -d "$D/best" ]; then mv "$D" checkpoints_lrinv/_no_episodes_v2_loose_R1_kall_lrinv_blind_s22; fi
S=$(sbatch --parsable --array=22 --export=ALL,REVPAR_CKPT_ROOT=$R/checkpoints_lrinv HPC/cluster/train_array.sh v2_loose_R1_kall_lrinv blind 150)
E=$(sbatch --parsable --array=1 --dependency=afterany:"$S" --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_lrinv.txt,CKPT_ROOT=$R/checkpoints_lrinv,NO_PLANNER=1 HPC/cluster/crn_eval.sh)
echo "seed 22 train $S, evaluation $E"
G=$(sbatch --parsable --array=0-59 HPC/cluster/mmw_exact_array.sh)
echo "exact gap array $G"
M=$(sbatch --parsable --dependency=afterany:"$G" --export=ALL,CAMPAIGN=cross,MAXQ=${MAXQ:-200} HPC/cluster/campaign_manager.sh)
CE=$(sbatch --parsable --array=0-7 --dependency=afterany:"$M" --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_cross.txt,CKPT_ROOT=$R/checkpoints_cross,NO_PLANNER=1 HPC/cluster/crn_eval.sh)
echo "cross manager $M, fixed-customer evaluation $CE"
O=$(sbatch --parsable --array=0-3 --dependency=afterany:"$M" HPC/cluster/offline_wide_array.sh)
echo "wider histories $O"
for a in bc cql; do
  for sd in 50 80; do
    L=$(echo "$a" | tr a-z A-Z)
    A=$(sbatch --parsable --dependency=afterok:"$O" --export=ALL,CAMPAIGN=offw_${a}${sd},REVPAR_CKPT_ROOT=$R/checkpoints_algos/${a}_sd${sd},CAMPAIGN_OUT=HPC/results/algos/${a}_sd${sd},MAXQ=${MAXQ:-200} HPC/cluster/campaign_manager.sh)
    V=$(sbatch --parsable --array=0-1 --dependency=afterany:"$A" --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_offw.txt,CKPT_ROOT=$R/checkpoints_algos/${a}_sd${sd},CRN_OUT=HPC/results/crn_algos/${a}_sd${sd},LABEL=$L,AGENTS_ONLY=1 HPC/cluster/crn_eval.sh)
    echo "offw_${a}${sd} manager $A, evaluation $V"
  done
done
