#!/usr/bin/env bash
# v4r open-loop (100-step chunks) on seeds 31/7/2026 under the aligned protocol; runs after
# run_cup_eval_aligned_20261214.sh (one Isaac instance at a time).
cd "$(dirname "$0")/.." || exit 1
while pgrep -f run_cup_eval_aligned_20261214.sh > /dev/null; do sleep 60; done
source scripts/sim_env.sh > /dev/null 2>&1
CK=outputs/train/act_cup_v4r/checkpoints/last/pretrained_model
for s in 31 7 2026; do
  log=logs/rollout_act_cup_v4r_h100_seed$s.log
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$CK --seed $s --eval_rounds 100 --policy_action_horizon=100 \
    --headless --enable_cameras > $log 2>&1
  j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_act_cup_v4r_h100_seed$s.jsonl
  echo "[$(date '+%F %T')] v4r_h100_seed$s: $(grep 'Final success' $log)"
done
