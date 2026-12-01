# MORL Traffic-Light Control

Multi-objective traffic-light control with SUMO and MORL-Baselines. The current
training adapters support Pareto-Conditioned Networks (PCN), Lorenz-Conditioned
Networks (LCN), and Envelope, all of which accept this environment's continuous
observations and discrete actions.
The action space includes an extra SUMO-actuated action; older checkpoints
trained without it must be retrained before comparison.

## Setup

Install SUMO and its tools, then install the Python dependencies:

```bash
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
export SUMO_HOME=/usr/share/sumo
```

The catalogue MORL environment uses the three included SUMO assets and
generates randomized traffic by default.

For agent-controlled phase changes, the environment enforces a five-second
minimum main-green interval. It holds the initial green for that minimum before
the first switch, applies the catalogue's ordered intergreen sequence, then
holds the selected main green for at least five seconds before the next
decision. This is simulation behavior, not a real-world signal-safety
certification.

### Faster simulation with libsumo (optional)

By default the environment talks to SUMO through TraCI (a separate SUMO
process over a socket). `--sumo-backend libsumo` runs SUMO inside the Python
process instead: same results, roughly 15-25x faster on this junction, but no
SUMO-GUI. Install the libsumo wheel that matches the SUMO version:

```bash
pip install libsumo==1.28.0   # same version as `sumo --version`
python3 train_morl.py --sumo-backend libsumo ...
python3 compare_morl.py runs/<date>/<run>_results.json --sumo-backend libsumo
```

The default can also be set with `export SUMO_BACKEND=libsumo`.

### Following training live

Every training episode's returns and SUMO KPIs are appended to
`runs/live/<model-name>.jsonl`. Watch all runs in a terminal (progress,
recent waiting time and CO2, a sparkline of waiting time per episode and the
fixed-time reference):

```bash
python3 tools/watch_runs.py            # refreshes every 5 s, Ctrl+C to quit
```

To also send these metrics to Weights & Biases, log in once with
`wandb login` and add `--wandb` (optionally `--wandb-project`,
`--wandb-entity`, `--wandb-group`) to `train_morl.py`.

## Train

Train against the catalogue:

```bash
python3 train_morl.py \
  --algorithm pcn \
  --traffic-light-id R3C2_C \
  --model-name PCN_catalogue_run \
  --num-seconds 3600 \
  --reward-components co2 throughput average_speed
```

Select Envelope with `--algorithm envelope`. It uses the same environment,
rewards, seeds, and output format while taking objective weights at evaluation:

```bash
python3 train_morl.py \
  --algorithm envelope \
  --traffic-light-id R3C2_C \
  --model-name Envelope_catalogue_run \
  --num-seconds 3600 \
  --reward-components co2 throughput average_speed
```

By default, Envelope evaluation uses equal objective weights. Set
`--evaluation-weights` to a non-negative weight per selected objective to choose
a different preference.

Select LCN with `--algorithm lcn`. It uses the PCN-style desired-return and
horizon interface. `--lcn-distance-ref` accepts `nondominated` (the default) or
`lambda_lorenz`; the latter requires `--lcn-lambda` between 0 and 1.
`--lcn-cd-threshold` controls its crowding-distance threshold.

PCN rollouts use the linearly decaying epsilon schedule (defaults: 0.2 to 0.02
over `--total-timesteps`); Envelope uses its native epsilon-greedy exploration.
LCN uses its native stochastic policy after its random replay warm-up.
When an algorithm samples a random exploratory action, 75% of selections delegate
one actuated green interval to SUMO and 25% choose a random catalogue phase.
SUMO's actuated program extends greens based on detector gaps; it follows the
catalogue's cyclic phase order and does not guarantee selecting the globally
longest-waiting queue. The exploration mix and algorithm's epsilon schedule are
configurable and logged with each result.

Choose any non-empty ordered subset of these reward objectives with
`--reward-components`:

| Name | Objective |
|---|---|
| `co2` | Minimize CO₂ emissions |
| `throughput` | Maximize vehicles detected |
| `average_speed` | Maximize detector vehicle speed |
| `waiting_time` | Minimize average waiting time on detector lanes |
| `queue_length` | Minimize vehicles moving below 0.1 m/s on detector lanes |
| `time_in_state_penalty` | Penalize staying in one state beyond the configured threshold |

The time-in-state cost is zero until `--state-penalty-threshold` (45 seconds by
default), then follows a bounded sigmoid toward its maximum cost. Its slope is
controlled by `--state-penalty-steepness` (default 0.1; the older
`--state-penalty-growth` flag remains accepted).

Use `--net-file`, `--logic-json-file`, and `--detector-file` to select other
catalogue assets. Set `--no-random-traffic --route-file path/to/routes.rou.xml`
to use fixed routes.

Training saves the model under `weights/` and its configuration and evaluation
returns under `runs/YYYY-MM-DD/`, using the UTC date. Result metadata includes
the algorithm name, shared environment settings, and adapter-specific training
parameters. Common tunables include `--learning-rate`, `--gamma`,
`--batch-size`, `--hidden-dim`, and the epsilon schedule. PCN also uses
`--model-updates`, `--max-buffer-size`, and `--num-points-pf`; Envelope uses
`--buffer-size` and `--learning-starts`; LCN uses the PCN replay settings plus
its three `--lcn-*` options. This records configurations for
comparison; it does not run automated hyperparameter search.
If `--model-name` is omitted, the checkpoint and result use an algorithm-based
name such as `PCN_model`, `LCN_model`, or `ENVELOPE_model`.

## Evaluate and plot

Compare a trained catalogue policy against the network's native fixed-time
program using matched traffic seeds:

```bash
python3 compare_morl.py runs/YYYY-MM-DD/Envelope_catalogue_run_results.json \
  --episodes 20 \
  --seed 100 \
  --num-seconds 900
```

For Envelope, pass `--weights` to evaluate a different preference than the
training result's default evaluation weights.

Plot saved MORL results without rerunning SUMO:

```bash
python3 plot_morl.py runs/YYYY-MM-DD/PCN_catalogue_run_results.json
```

Plots are written to `plots/`. Pass multiple result files to compare runs that
use the same ordered objectives. `plot_morl.py --state-trace` can plot the
per-second signal-state trace produced by `compare_morl.py`.
Pass multiple same-seed trace files after `--state-trace` to plot multiple
learned policies and their shared native SUMO baseline together.

Replace `YYYY-MM-DD` in those commands with the UTC date folder created by the
training run.

## Docker

Build an image with SUMO and the Python dependencies:

```bash
docker build -t traffic-rl-morl .
```

Run the default MORL training command:

```bash
docker run --rm -it -v "$(pwd)":/app -w /app traffic-rl-morl
```

To pass training options, invoke the trainer explicitly:

```bash
docker run --rm -it -v "$(pwd)":/app -w /app traffic-rl-morl \
  python3 train_morl.py --num-seconds 3600
```

## Project files

- `train_morl.py` — MORL training entry point and adapter selection
- `morl_adapters.py` — algorithm adapter registry and PCN/LCN/Envelope integrations
- `compare_morl.py` — matched-seed policy evaluation
- `plot_morl.py` — MORL results and state-trace plots
- `gym_envs/envs/morl_env.py` — catalogue-file MORL environment
- `gym_envs/envs/traffic_lights_parser.py` — catalogue parsing and validation
- `tests/` — MORL environment, trainer, comparison, and plotting tests

To add another compatible algorithm, implement `MORLAdapter` in
`morl_adapters.py` and register it in `ADAPTERS`. The adapter owns algorithm
construction, training, action selection, checkpoint I/O, evaluation,
preference updates, and JSON-safe training metadata; the trainer and comparison
workflow use that contract rather than branching on algorithm-specific APIs.
