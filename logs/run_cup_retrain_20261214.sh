#!/usr/bin/env bash
# Retrain v1/v2b/v4 with the original settings and re-evaluate with the post-fix runner
# (num_rerenders_on_reset=5). Everything runs sequentially: training alone uses ~8.5 GB
# and Isaac ~5 GB, which together exceed the 12 GB RTX 4070.
cd "$(dirname "$0")/.." || exit 1
ts() { date '+%F %T'; }

train() { # version
  echo "[$(ts)] train $1 start"
  uv run --no-sync lerobot-train --dataset.repo_id=local/cup_$1 --dataset.root=datasets/local/cup_$1 \
    --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
    --policy.push_to_hub=false --wandb.enable=false --seed=1000 \
    --batch_size=16 --steps=40000 --save_freq=10000 --num_workers=6 \
    --output_dir=outputs/train/act_cup_$1r > logs/train_act_cup_$1r.log 2>&1
  local ok=outputs/train/act_cup_$1r/checkpoints/last/pretrained_model/model.safetensors
  [ -f $ok ] && echo "[$(ts)] train $1 done" || echo "[$(ts)] train $1 FAILED"
  [ -f $ok ]
}

run() { # name ckpt seed rounds horizon [task]
  local log=logs/rollout_$1.log task=${6:-eval/cup_stacking_eval.py}
  python -u scripts/rollout.py --task=$task --policy_type=lerobot-act \
    --policy_checkpoint_path=$2 --seed $3 --eval_rounds $4 --policy_action_horizon=$5 \
    --headless --enable_cameras > $log 2>&1
  local j=$(grep -o "outputs/rollout/[0-9-]*\.jsonl" $log | tail -1); [ -n "$j" ] && cp $j logs/rollout_$1.jsonl
  echo "[$(ts)] $1: $(grep 'Final success' $log)"
}

te_variant() { # version -> outputs/variants/act_cup_<v>r_te (weights linked, TE config)
  local src=outputs/train/act_cup_$1r/checkpoints/last/pretrained_model dst=outputs/variants/act_cup_$1r_te
  mkdir -p $dst
  for f in $src/*; do [ "$(basename $f)" = config.json ] || ln -sfn "$(realpath --relative-to=$dst $f)" $dst/; done
  python3 -c "import json,sys;c=json.load(open(sys.argv[1]));c.update(temporal_ensemble_coeff=0.01,n_action_steps=1);json.dump(c,open(sys.argv[2],'w'),indent=4)" $src/config.json $dst/config.json
}

evals() { # version
  ( source scripts/sim_env.sh > /dev/null 2>&1
    local ck=outputs/train/act_cup_$1r/checkpoints/last/pretrained_model
    case $1 in
      v1)  run act_cup_v1r_h100_seed42 $ck 42 50 100
           run act_cup_v1r_h100_v1dist_seed42 $ck 42 10 100 my_eval/cup_v1_dist_diag.py ;;
      v2b) run act_cup_v2br_h100_seed42 $ck 42 50 100 ;;
      v4)  te_variant v4
           run act_cup_v4r_h100_seed42 $ck 42 50 100
           run act_cup_v4r_h25_seed42 $ck 42 50 25
           run act_cup_v4r_te_seed42 outputs/variants/act_cup_v4r_te 42 50 1
           run act_cup_v4r_te_seed31 outputs/variants/act_cup_v4r_te 31 100 1 ;;
    esac
  )
}

for v in v1 v2b v4; do
  train $v && evals $v
done
echo "[$(ts)] all done"
