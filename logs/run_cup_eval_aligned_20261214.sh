#!/usr/bin/env bash
# Re-evaluate under the upstream-aligned protocol (commit 60e3e6e: joint damping 10 in rollout,
# re-render after reset, episode-keyed scene factors). Runs after run_cup_retrain_20261214.sh,
# because training (~8.5 GB) and Isaac (~5 GB) do not fit on the 12 GB GPU together.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f run_cup_retrain_20261214.sh > /dev/null; do sleep 60; done
source scripts/sim_env.sh > /dev/null 2>&1
ts() { date '+%F %T'; }
run() { # name ckpt seed rounds horizon
  local log=logs/rollout_$1.log
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$2 --seed $3 --eval_rounds $4 --policy_action_horizon=$5 \
    --headless --enable_cameras > $log 2>&1
  local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
  echo "[$(ts)] $1: $(grep 'Final success' $log)"
}
V8=outputs/final/act_cup_v8_te; V8N=outputs/variants/act_cup_v8_noTE; V4=outputs/variants/act_cup_v4r_te
run cup_v8_aligned_te_seed42 $V8 42 50 1
run cup_v8_aligned_h100_noTE_seed42 $V8N 42 50 100
run cup_v8_aligned_h1_noTE_seed42 $V8N 42 50 1
run cup_v8_aligned_te_seed31 $V8 31 100 1
run cup_v8_aligned_te_seed7 $V8 7 100 1
run cup_v8_aligned_te_seed2026 $V8 2026 100 1
[ -f $V4/config.json ] && { run act_cup_v4r_te_seed7 $V4 7 100 1; run act_cup_v4r_te_seed2026 $V4 2026 100 1; }
echo "[$(ts)] all done"
