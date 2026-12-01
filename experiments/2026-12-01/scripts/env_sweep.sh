#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p runs/env_sweep_logs
S="--reward-scales 200000 200"
E="--epsilon-start 1.0 --epsilon-end 0.05 --epsilon-decay-steps 30000"
cat > runs/env_sweep_logs/configs.txt <<CFG
ENV_A_baseline
ENV_B_explore $E
ENV_C_scaled $S
ENV_D_explore_scaled $E $S
ENV_E_explore_scaled_g095 $E $S --gamma 0.95
ENV_F_explore_scaled_lr3e4 $E $S --learning-rate 3e-4
CFG
cat runs/env_sweep_logs/configs.txt | xargs -P 6 -L 1 bash -c './runs/env_sweep_job.sh "$0" "$@" > runs/env_sweep_logs/$0.log 2>&1'
echo done > runs/env_sweep_logs/ALL_DONE
