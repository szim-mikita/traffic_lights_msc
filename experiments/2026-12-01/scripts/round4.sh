#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p runs/round4_logs runs/round4_pareto
printf "%s\n" "2obj 42 main_waiting side_max_wait" "2obj 43 main_waiting side_max_wait" "2obj 44 main_waiting side_max_wait" \
  "3obj 42 main_waiting side_max_wait co2" "3obj 43 main_waiting side_max_wait co2" "3obj 44 main_waiting side_max_wait co2" |
  xargs -P 6 -L 1 bash -c './runs/round4_job.sh "$@" > runs/round4_logs/$1_$2.log 2>&1' _
echo done > runs/round4_logs/ALL_DONE
