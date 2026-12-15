#!/usr/bin/env bash
# Failure classification and rollout screenshots on the corrected starter (seed 2026, ensembling).
# scripts/diag_rollout.py = scripts/rollout.py + per-episode DIAG lines (max lift, final offset)
# and, with DIAG_FRAMES_DIR, env 0's front camera every 150 steps. Runs after the v4 open-loop script.
cd "$(dirname "$0")/.." || exit 1
FRAMES=${FRAMES_ROOT:-/tmp/cup_frames}
while pgrep -f run_cup_eval_v4r_openloop_20261215.sh > /dev/null; do sleep 60; done
source scripts/sim_env.sh > /dev/null 2>&1
for spec in "act_cup_v4r_te_diag_seed2026 outputs/variants/act_cup_v4r_te" "cup_v8_te_diag_seed2026 outputs/final/act_cup_v8_te"; do
  set -- $spec
  mkdir -p $FRAMES/$1
  DIAG_FRAMES_DIR=$FRAMES/$1 python -u scripts/diag_rollout.py --task=eval/cup_stacking_eval.py \
    --policy_type=lerobot-act --policy_checkpoint_path=$2 --seed 2026 --eval_rounds 100 \
    --policy_action_horizon=1 --headless --enable_cameras > logs/rollout_$1.log 2>&1
  j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" logs/rollout_$1.log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
  echo "[$(date '+%F %T')] $1: $(grep 'Final success' logs/rollout_$1.log)"
done
