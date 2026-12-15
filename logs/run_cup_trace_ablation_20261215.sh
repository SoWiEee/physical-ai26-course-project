#!/usr/bin/env bash
# Diagnostic reruns on seed 2026 with gripper traces (DIAG_TRACE) and frames, for the failure
# breakdown, gripper pose analysis and screenshots; then the two missing inference-ablation cells
# on seed 42 (v4 re-plan every step, v8 re-plan every 25 steps). Sequential: one Isaac process at a time.
cd "$(dirname "$0")/.." || exit 1
FRAMES=${FRAMES_ROOT:-/tmp/cup_frames}
source scripts/sim_env.sh > /dev/null 2>&1
ts() { date '+%F %T'; }
run() { # script name ckpt seed rounds horizon
  local log=logs/rollout_$2.log
  python -u scripts/$1 --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$3 --seed $4 --eval_rounds $5 --policy_action_horizon=$6 \
    --headless --enable_cameras > $log 2>&1
  local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$2.jsonl
  echo "[$(ts)] $2: $(grep 'Final success' $log)"
}
V4TE=outputs/variants/act_cup_v4r_te; V8TE=outputs/final/act_cup_v8_te
V4=outputs/train/act_cup_v4r/checkpoints/last/pretrained_model; V8=outputs/variants/act_cup_v8_noTE
for spec in "act_cup_v4r_te_trace_seed2026 $V4TE" "cup_v8_te_trace_seed2026 $V8TE"; do
  set -- $spec; mkdir -p $FRAMES/$1
  DIAG_TRACE=1 DIAG_FRAMES_DIR=$FRAMES/$1 run diag_rollout.py $1 $2 2026 100 1
done
run rollout.py act_cup_v4r_h1_seed42 $V4 42 50 1
run rollout.py cup_v8_aligned_h25_noTE_seed42 $V8 42 50 25
echo "[$(ts)] all done"
