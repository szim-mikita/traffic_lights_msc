#!/bin/bash
# Pause (or resume with --resume) every running training/evaluation process.
# Paused processes keep their full state in memory and continue exactly where
# they stopped. Closing the laptop lid has the same effect (the Mac sleeps);
# only a shutdown, restart or flat battery loses unfinished runs.
#   tools/pause_runs.sh            pause
#   tools/pause_runs.sh --resume   continue
set -euo pipefail
signal=STOP; verb=Paused
if [ "${1:-}" = "--resume" ]; then signal=CONT; verb=Resumed; fi
pids=$(pgrep -f "train_morl.py|pareto_front.py|compare_morl.py|traffic_states.py|fixed_split_baseline.py|tools/ablation.py|bin/sumo " || true)
if [ -z "$pids" ]; then echo "No running experiments found."; exit 0; fi
for pid in $pids; do kill -s "$signal" "$pid" 2>/dev/null && echo "$verb $pid: $(ps -o command= -p "$pid" | cut -c1-90)"; done
