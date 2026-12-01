#!/bin/bash
# One long run: train ALGO with SEED (no actuated exploration), then compare
# with the native fixed-time plan on 20 held-out traffic seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
ALGO=$1; SEED=$2
NAME=$(echo "$ALGO" | tr a-z A-Z)_r3_seed${SEED}
PY=./.venv/bin/python
COMMON="--reward-components co2 queue_length --num-seconds 900 --total-timesteps 300000 --seed $SEED --actuated-exploration-probability 0 --sumo-backend libsumo"
if [ "$ALGO" = pcn ]; then
  EXTRA="--scenario-pool 8 --initial-episodes 20 --step-episodes 5 --model-updates 50 --batch-size 256"
else
  EXTRA="--batch-size 64 --learning-starts 1000 --epsilon-start 1.0 --epsilon-end 0.05 --epsilon-decay-steps 100000"
fi
echo "=== $NAME start $(date)"
$PY -u train_morl.py --algorithm $ALGO --model-name $NAME $COMMON $EXTRA
RESULTS=$(ls -t runs/*/${NAME}_results.json | head -1)
$PY -u compare_morl.py "$RESULTS" --episodes 20 --seed 100 --num-seconds 900 \
  --sumo-backend libsumo --prefix ${NAME}_vs_fixed_time
echo "=== $NAME done $(date)"
