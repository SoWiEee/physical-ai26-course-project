#!/usr/bin/env bash
# v9: long-transport top-up. Record blue-left / pink-right scenes (blue-to-pink distance ~26-40 cm) with the
# longer transport/release timing (220/60 steps; 1/20 -> 12/20 scripted success in logs/smtest_longdist_*.log),
# keeping v8's hover perturbation (p=0.5). Merge with cup_v8, verify, train with steps scaled to the episode
# count (v8: 70k for 284), then evaluate v9 on seeds 42/31/7/2026 and the new held-out seed 2027, plus v8 on
# 2027 for the paired comparison. Sequential: one GPU job at a time.
cd "$(dirname "$0")/.." || exit 1
ts() { date '+%F %T'; }

if [ ! -d datasets/local/cup_v9n ]; then
echo "[$(ts)] record start"
( source scripts/sim_env.sh > /dev/null 2>&1
  CUP_POSE_RANGES='{"blue_cup": {"x": [-0.10, -0.03]}, "pink_cup": {"x": [0.03, 0.10]}}' \
  CUP_TRANSPORT_STEPS=220 CUP_RELEASE_STEPS=60 CUP_XY_NOISE_PROB=0.5 \
  python -u scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 170 --device cuda \
    --enable_cameras --headless --record --use_lerobot_recorder --lerobot_dataset_repo_id local/cup_v9n \
    --seed 1500 > logs/record_cup_v9n.log 2>&1 )
echo "[$(ts)] record done: success $(grep -c 'Episode success' logs/record_cup_v9n.log) fail $(grep -c 'Episode failed' logs/record_cup_v9n.log)"
fi
[ -d datasets/local/cup_v9n ] || { echo "[$(ts)] no cup_v9n dataset, stop"; exit 1; }

# cup_v8's meta/episodes/file_index column still carries its sources' indices (1-3) although the merge wrote a
# single meta file, so a second merge looks for meta/episodes/chunk-000/file-001.parquet and fails. Fix it in a
# hard-linked copy (cup_v8 itself stays byte-identical to the published dataset).
if [ ! -d datasets/local/cup_v8fix ]; then
  cp -al datasets/local/cup_v8 datasets/local/cup_v8fix
  P=datasets/local/cup_v8fix/meta/episodes/chunk-000/file-000.parquet
  uv run --no-sync python -c "import pandas as pd,sys;d=pd.read_parquet(sys.argv[1]);d['meta/episodes/file_index']=0;d.to_parquet(sys.argv[1]+'.new',index=False)" $P
  mv $P.new $P
fi

[ -d datasets/local/cup_v9 ] || uv run --no-sync python scripts/merge_datasets.py local/cup_v9 datasets/local/cup_v8fix datasets/local/cup_v9n > logs/merge_cup_v9.log 2>&1
uv run --no-sync python scripts/store.py ingest --dataset datasets/local/cup_v9 > logs/verify_cup_v9.log 2>&1
uv run --no-sync python scripts/store.py verify --store stores/cup_v9 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl >> logs/verify_cup_v9.log 2>&1
uv run --no-sync python scripts/audit_cup_stacking.py terminal datasets/local/cup_v9 --split-at 284 >> logs/verify_cup_v9.log 2>&1
N=$(python3 -c "import json;print(json.load(open('datasets/local/cup_v9/meta/info.json'))['total_episodes'])")
STEPS=$(( (N * 70000 / 284 + 2500) / 5000 * 5000 ))
echo "[$(ts)] merged cup_v9: $N episodes, training $STEPS steps"

uv run --no-sync lerobot-train --dataset.repo_id=local/cup_v9 --dataset.root=datasets/local/cup_v9 \
  --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
  --policy.push_to_hub=false --wandb.enable=false --seed=1000 \
  --batch_size=16 --steps=$STEPS --save_freq=10000 --num_workers=6 \
  --output_dir=outputs/train/act_cup_v9 > logs/train_act_cup_v9.log 2>&1
SRC=outputs/train/act_cup_v9/checkpoints/last/pretrained_model
[ -f $SRC/model.safetensors ] || { echo "[$(ts)] train FAILED"; exit 1; }
echo "[$(ts)] train done"
V9=outputs/variants/act_cup_v9_te; mkdir -p $V9
for f in $SRC/*; do [ "$(basename $f)" = config.json ] || ln -sfn "$(realpath --relative-to=$V9 $f)" $V9/; done
python3 -c "import json,sys;c=json.load(open(sys.argv[1]));c.update(temporal_ensemble_coeff=0.01,n_action_steps=1);json.dump(c,open(sys.argv[2],'w'),indent=4)" $SRC/config.json $V9/config.json

( source scripts/sim_env.sh > /dev/null 2>&1
  run() { # name ckpt seed rounds
    local log=logs/rollout_$1.log
    python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
      --policy_checkpoint_path=$2 --seed $3 --eval_rounds $4 --policy_action_horizon=1 \
      --headless --enable_cameras > $log 2>&1
    local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
    echo "[$(ts)] $1: $(grep 'Final success' $log)"
  }
  run cup_v9_te_seed42 $V9 42 50
  run cup_v9_te_seed2026 $V9 2026 100
  run cup_v9_te_seed7 $V9 7 100
  run cup_v9_te_seed31 $V9 31 100
  run cup_v9_te_seed2027 $V9 2027 100
  run cup_v8_te_seed2027 outputs/final/act_cup_v8_te 2027 100 )
echo "[$(ts)] all done"
