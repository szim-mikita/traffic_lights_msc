#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
PY=./.venv/bin/python
echo "=== Envelope $(date)"
$PY -u train_morl.py --algorithm envelope --model-name ENVELOPE_pilot_fixed \
  --reward-components co2 queue_length --num-seconds 900 --total-timesteps 30000 --seed 42 \
  --batch-size 64 --learning-starts 500 --sumo-backend libsumo
# Results are filed under the UTC date at save time.
RESULTS=$(ls -t runs/*/ENVELOPE_pilot_fixed_results.json | head -1)
$PY -u compare_morl.py "$RESULTS" --episodes 20 --seed 100 --num-seconds 900 \
  --prefix ENVELOPE_pilot_fixed_vs_fixed_time --sumo-backend libsumo
echo "PILOT_DONE $(date)"
