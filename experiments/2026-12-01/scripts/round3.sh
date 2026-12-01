#!/bin/bash
# Round 3: backlog-aware objectives. PCN and Envelope x 3 seeds, 300k steps.
cd "$(dirname "$0")/.."
mkdir -p runs/round3_logs
sed -e 's/_long_noact_seed/_r3_seed/' runs/long_job.sh > runs/round3_job.sh
sed -i '' 's/--batch-size 64 --learning-starts 1000"/--batch-size 64 --learning-starts 1000 --epsilon-start 1.0 --epsilon-end 0.05 --epsilon-decay-steps 100000"/' runs/round3_job.sh
chmod +x runs/round3_job.sh
printf "%s\n" "pcn 42" "pcn 43" "pcn 44" "envelope 42" "envelope 43" "envelope 44" |
  xargs -P 6 -L 1 bash -c './runs/round3_job.sh $0 $1 > runs/round3_logs/$0_$1.log 2>&1'
echo done > runs/round3_logs/ALL_DONE
