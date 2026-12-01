#!/bin/bash
# Envelope sweep job: NAME then extra train_morl.py arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
NAME=$1; shift
PY=./.venv/bin/python
$PY -u train_morl.py --algorithm envelope --model-name $NAME \
  --reward-components co2 queue_length --num-seconds 900 --total-timesteps 100000 --seed 42 \
  --actuated-exploration-probability 0 --sumo-backend libsumo --batch-size 64 --learning-starts 1000 "$@"
RESULTS=$(ls -t runs/*/${NAME}_results.json | head -1)
$PY -u compare_morl.py "$RESULTS" --episodes 20 --seed 100 --num-seconds 900 \
  --sumo-backend libsumo --prefix ${NAME}_vs_fixed_time
echo "=== $NAME done"
