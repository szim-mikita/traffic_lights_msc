#!/bin/bash
cd "$(dirname "$0")/.."
export SUMO_HOME=/Library/Frameworks/EclipseSUMO.framework/Versions/1.28.0/EclipseSUMO/share/sumo
until [ -f runs/round3_logs/ALL_DONE ]; do sleep 20; done
mkdir -p runs/round3_pareto
for f in $(ls runs/*/*_r3_seed*_results.json); do
  ./.venv/bin/python tools/pareto_front.py "$f" --seeds 10 --points 11 --sumo-backend libsumo \
    --output-dir runs/round3_pareto > runs/round3_pareto/$(basename $f .json).log 2>&1 &
done
wait
echo done > runs/round3_pareto/ALL_DONE
