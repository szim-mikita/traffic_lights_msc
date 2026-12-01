#!/bin/bash
# Start the full ablation study in the background (keeps the Mac awake).
# Usage:  tools/run_ablation.sh [extra tools/ablation.py arguments]
#   e.g.  tools/run_ablation.sh --seeds 42 43 44 45 46 --parallel 10
# Progress: python tools/watch_runs.py     Log: runs/ablation/ablation.log
# Result:   runs/ablation/summary.md, summary.csv, summary.png
# W&B:      project traffic-lights-morl-ablation (log in once: .venv/bin/wandb login);
#           without a login runs are kept offline -> tools/wandb_sync_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME="${SUMO_HOME:-/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo}"
mkdir -p runs/ablation
nohup caffeinate -i .venv/bin/python -u tools/ablation.py "$@" > runs/ablation/ablation.log 2>&1 < /dev/null &
echo "Ablation started (PID $!). Log: runs/ablation/ablation.log"
echo "Watch: .venv/bin/python tools/watch_runs.py"
