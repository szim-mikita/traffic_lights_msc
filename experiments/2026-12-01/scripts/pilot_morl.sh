#!/bin/bash
# Pilot runs on the fixed morl code: PCN and Envelope, then paired comparison
# with the native fixed-time plan on 20 held-out traffic seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
PY=./.venv/bin/python
DAY=$(date -u +%F)
COMMON="--reward-components co2 queue_length --num-seconds 900 --total-timesteps 30000 --seed 42"

echo "=== PCN $(date)"
$PY -u train_morl.py --algorithm pcn --model-name PCN_pilot_fixed $COMMON \
  --scenario-pool 8 --initial-episodes 20 --step-episodes 5 --model-updates 50 --batch-size 256
$PY -u compare_morl.py runs/$DAY/PCN_pilot_fixed_results.json \
  --episodes 20 --seed 100 --num-seconds 900 --prefix PCN_pilot_fixed_vs_fixed_time

echo "=== Envelope $(date)"
$PY -u train_morl.py --algorithm envelope --model-name ENVELOPE_pilot_fixed $COMMON \
  --batch-size 64 --learning-starts 500
$PY -u compare_morl.py runs/$DAY/ENVELOPE_pilot_fixed_results.json \
  --episodes 20 --seed 100 --num-seconds 900 --prefix ENVELOPE_pilot_fixed_vs_fixed_time
echo "PILOT_DONE $(date)"
