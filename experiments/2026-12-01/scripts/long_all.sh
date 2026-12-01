#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p runs/long_logs
printf "%s\n" "pcn 42" "pcn 43" "pcn 44" "envelope 42" "envelope 43" "envelope 44" |
  xargs -P 6 -L 1 bash -c './runs/long_job.sh $0 $1 > runs/long_logs/$0_$1.log 2>&1'
echo "ALL_DONE $(date)" > runs/long_logs/ALL_DONE
