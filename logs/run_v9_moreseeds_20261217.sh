#!/usr/bin/env bash
# Extra held-out seeds 2028/2029 for v9 vs v8 (time ensembling, horizon 1), paired by seed. Sequential GPU jobs.
cd "$(dirname "$0")/.." || exit 1
ts() { date '+%F %T'; }
source scripts/sim_env.sh > /dev/null 2>&1
run() { # name ckpt seed rounds
  local log=logs/rollout_$1.log
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$2 --seed $3 --eval_rounds $4 --policy_action_horizon=1 \
    --headless --enable_cameras > $log 2>&1
  local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
  echo "[$(ts)] $1: $(grep 'Final success' $log)"
}
for s in 2028 2029; do
  run cup_v9_te_seed$s outputs/variants/act_cup_v9_te $s 100
  run cup_v8_te_seed$s outputs/final/act_cup_v8_te $s 100
done
echo "[$(ts)] all done"
