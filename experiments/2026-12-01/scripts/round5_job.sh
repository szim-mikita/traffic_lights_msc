#!/bin/bash
# Round 5: improve the dynamic controller. Objectives co2 + queue_length
# (round-3 setup that beat fixed-time), now with the since-green input.
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
TAG=$1; SEED=$2; STEPS=$3; HIDDEN=$4
NAME=ENVELOPE_r5_${TAG}_seed${SEED}
./.venv/bin/python -u train_morl.py --algorithm envelope --model-name $NAME \
  --reward-components co2 queue_length --num-seconds 900 --total-timesteps $STEPS --seed $SEED \
  --actuated-exploration-probability 0 --sumo-backend libsumo --batch-size 128 --learning-starts 1000 \
  --hidden-dim $HIDDEN --epsilon-start 1.0 --epsilon-end 0.05 --epsilon-decay-steps $((STEPS / 3))
RESULTS=$(ls -t runs/*/${NAME}_results.json | head -1)
./.venv/bin/python tools/pareto_front.py "$RESULTS" --seeds 10 --points 11 --sumo-backend libsumo \
  --output-dir runs/round5_pareto
