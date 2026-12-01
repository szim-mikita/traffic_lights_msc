#!/bin/bash
# Upload ablation runs that were logged offline (no W&B login at the time).
# Log in once first:  .venv/bin/wandb login
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
runs=(runs/ablation/wandb/offline-run-* runs/ablation/wandb/wandb/offline-run-*)
if [ ${#runs[@]} -eq 0 ]; then echo "No offline runs found."; exit 0; fi
.venv/bin/wandb sync --include-offline "${runs[@]}"
