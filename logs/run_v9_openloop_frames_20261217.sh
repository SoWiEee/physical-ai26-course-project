#!/usr/bin/env bash
# Review follow-up: (1) v9 open loop on seed 42 so Table 8 compares v8 and v9 under the same
# inference strategy; (2) rollout screenshots of v8 and v9 (ensembling) on held-out seed 2029,
# episode 4 (cups 35.9 cm apart; v8 failed, v9 succeeded in the formal runs).
cd "$(dirname "$0")/.." || exit 1
source scripts/sim_env.sh > /dev/null 2>&1
FRAMES=outputs/frames
ts() { date '+%F %T'; }
run() { # script name ckpt seed rounds horizon
  local log=logs/rollout_$2.log
  timeout -s KILL 3h python -u scripts/$1 --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$3 --seed $4 --eval_rounds $5 --policy_action_horizon=$6 \
    --headless --enable_cameras > $log 2>&1
  local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$2.jsonl
  echo "[$(ts)] $2: $(grep 'Final success' $log)"
}
run rollout.py cup_v9_h100_noTE_seed42 outputs/variants/act_cup_v9_noTE 42 50 100
for spec in "cup_v8_te_frames_seed2029 outputs/final/act_cup_v8_te" "cup_v9_te_frames_seed2029 outputs/final/act_cup_v9_te"; do
  set -- $spec; mkdir -p $FRAMES/$1
  DIAG_FRAMES_DIR=$FRAMES/$1 run diag_rollout.py $1 $2 2029 5 1
done
echo "[$(ts)] all done"
