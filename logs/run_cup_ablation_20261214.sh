#!/bin/bash
cd /home/acane/Desktop/physical-ai-labs/final
source scripts/sim_env.sh
run() { # name ckpt seed rounds horizon
  log=logs/rollout_$1.log
  echo "[$(date '+%F %T')] start $1"
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$2 --seed $3 --eval_rounds $4 --policy_action_horizon=$5 \
    --headless --enable_cameras > $log 2>&1
  j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
  echo "[$(date '+%F %T')] $1: $(grep 'Final success' $log)"
}
run cup_v8_h1_noTE_seed42 outputs/variants/act_cup_v8_noTE 42 50 1
run cup_v8_te_postfix_seed42 outputs/final/act_cup_v8_te 42 50 1
run cup_v8_h100_noTE_seed42 outputs/variants/act_cup_v8_noTE 42 50 100
run cup_v8_te_test_seed31 outputs/final/act_cup_v8_te 31 100 1
