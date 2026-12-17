#!/usr/bin/env bash
# Confirm the v9b state-machine release height (CUP_RELEASE_Z=0.175, found on seed 1600) on a fresh seed:
# long-distance scenes (30 each) and the default scene distribution (20 each), old vs new settings.
cd "$(dirname "$0")/.." || exit 1
source scripts/sim_env.sh > /dev/null 2>&1
LONG='{"blue_cup": {"x": [-0.10, -0.03]}, "pink_cup": {"x": [0.03, 0.10]}}'
gen() { # name n env...
  local name=$1 n=$2; shift 2
  env "$@" timeout -s KILL 3600 python -u scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 \
    --num_demos $n --device cuda --enable_cameras --headless --seed 1700 > logs/smab_$name.log 2>&1
  echo "$name: $(grep -c 'Episode success' logs/smab_$name.log)/$n"
}
gen long_old 30 CUP_POSE_RANGES="$LONG" CUP_TRANSPORT_STEPS=220 CUP_RELEASE_STEPS=60
gen long_rz175 30 CUP_POSE_RANGES="$LONG" CUP_TRANSPORT_STEPS=220 CUP_RELEASE_STEPS=60 CUP_RELEASE_Z=0.175
gen default_old 20
gen default_rz175 20 CUP_TRANSPORT_STEPS=220 CUP_RELEASE_STEPS=60 CUP_RELEASE_Z=0.175
