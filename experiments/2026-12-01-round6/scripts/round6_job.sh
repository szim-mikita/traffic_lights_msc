#!/bin/bash
# Round 6 (branch exp/smdp-normalized-history): round-3 setup + SMDP discount,
# reward normalised to ~1 per fixed-time step, 4-step detector history,
# longer exploration (eps 1.0 -> 0.1 over half of training).
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
SEED=$1
NAME=ENVELOPE_r6_smdp_norm_hist_seed${SEED}
./.venv/bin/python -u train_morl.py --algorithm envelope --model-name $NAME \
  --reward-components co2 queue_length --num-seconds 900 --total-timesteps 300000 --seed $SEED \
  --actuated-exploration-probability 0 --sumo-backend libsumo --batch-size 64 --learning-starts 1000 \
  --epsilon-start 1.0 --epsilon-end 0.1 --epsilon-decay-steps 150000 \
  --smdp-discount --observation-history 4 --reward-scales 285000 100
RESULTS=$(ls -t runs/*/${NAME}_results.json | head -1)
./.venv/bin/python tools/pareto_front.py "$RESULTS" --seeds 10 --points 11 --sumo-backend libsumo \
  --output-dir runs/round6_pareto
