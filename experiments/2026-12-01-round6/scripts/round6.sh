#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p runs/round6_logs runs/round6_pareto
printf "%s\n" 42 43 44 45 46 | xargs -P 5 -I{} bash -c './runs/round6_job.sh {} > runs/round6_logs/seed{}.log 2>&1'
echo done > runs/round6_logs/ALL_DONE
