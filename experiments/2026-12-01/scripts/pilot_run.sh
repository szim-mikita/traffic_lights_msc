#!/bin/bash
# Pilot: PCN on the catalogue junction, then paired comparison with fixed-time.
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
PY=./.venv/bin/python
NAME=PCN_pilot_co2_queue_900s_pool8_seed42
$PY -u train_morl.py --environment catalogue --model-name $NAME \
  --reward-components co2 queue_length --num-seconds 900 \
  --scenario-pool 8 --total-timesteps 30000 \
  --initial-episodes 20 --step-episodes 5 --model-updates 50 --batch-size 256 \
  --seed 42
$PY -u compare_morl.py runs/${NAME}_results.json --model-path weights/${NAME}.pt \
  --episodes 20 --seed 100 --num-seconds 900 --prefix ${NAME}_vs_fixed
echo PILOT_DONE
