#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p runs/round5_logs runs/round5_pareto
printf "%s\n" "A300k_h64 42 300000 64" "A300k_h64 43 300000 64" \
  "B1M_h64 42 1000000 64" "B1M_h64 43 1000000 64" \
  "C1M_h256 42 1000000 256" "C1M_h256 43 1000000 256" |
  xargs -P 6 -L 1 bash -c './runs/round5_job.sh "$@" > runs/round5_logs/$1_$2.log 2>&1' _
echo done > runs/round5_logs/ALL_DONE
