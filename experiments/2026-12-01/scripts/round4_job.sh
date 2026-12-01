#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
TAG=$1; SEED=$2; shift 2
NAME=ENVELOPE_r4_${TAG}_seed${SEED}
PY=./.venv/bin/python
$PY -u train_morl.py --algorithm envelope --model-name $NAME --reward-components "$@" \
  --num-seconds 900 --total-timesteps 300000 --seed $SEED --actuated-exploration-probability 0 \
  --sumo-backend libsumo --batch-size 64 --learning-starts 1000 \
  --epsilon-start 1.0 --epsilon-end 0.05 --epsilon-decay-steps 100000
RESULTS=$(ls -t runs/*/${NAME}_results.json | head -1)
POINTS=11; [ $# -gt 2 ] && POINTS=21
$PY tools/pareto_front.py "$RESULTS" --seeds 10 --points $POINTS --sumo-backend libsumo \
  --baseline runs/fixed_split_baseline.json --output-dir runs/round4_pareto
