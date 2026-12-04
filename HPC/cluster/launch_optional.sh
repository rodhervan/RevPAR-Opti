#!/bin/bash
# Launch the optional items of pre-registration section 29 (advisor items O6, R4, R1.3). Run from the repo root on
# Hypatia when the required campaigns have room (needs about 90 free job slots of the 300 per-user limit):
#   bash HPC/cluster/launch_optional.sh
# Two campaign managers (negative binomial arrivals, tanh policy), each with its fixed-customer evaluation chained,
# and one planner array (blind DLP, fair DLP and SAA50-3p in the negative binomial markets) at low priority.
set -euo pipefail
R=$HOME/RevPAR-Opti-ALL
M1=$(sbatch --parsable --export=ALL,CAMPAIGN=opt_nb,MAXQ=${MAXQ:-250} HPC/cluster/campaign_manager.sh)
sbatch --parsable --array=0-1 --dependency=afterany:"$M1" \
  --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_opt_nb.txt,CKPT_ROOT=$R/checkpoints_opt_nb,NO_PLANNER=1 \
  HPC/cluster/crn_eval.sh
M2=$(sbatch --parsable --export=ALL,CAMPAIGN=opt_tanh,MAXQ=${MAXQ:-250} HPC/cluster/campaign_manager.sh)
sbatch --parsable --array=0-1 --dependency=afterany:"$M2" \
  --export=ALL,MARKETS_FILE=HPC/cluster/crn_markets_opt_tanh.txt,CKPT_ROOT=$R/checkpoints_opt_tanh,CRN_OUT=HPC/results/crn_opt_tanh,LABEL=PPO-tanh,AGENTS_ONLY=1 \
  HPC/cluster/crn_eval.sh
n=$(grep -cvE '^\s*(#|$)' HPC/cluster/planning_tasks_opt.txt)
sbatch --parsable --nice=100 --time=30:00:00 --array=0-$((n - 1)) \
  --export=ALL,TASK_FILE=HPC/cluster/planning_tasks_opt.txt,NIGHTS=200 HPC/cluster/planning_array.sh
echo "launched: managers $M1 (opt_nb) and $M2 (opt_tanh), planner array of $n tasks"
