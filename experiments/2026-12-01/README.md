# Experiments of 2026-12-01 (branch fix/morl-reward-and-evaluation)

Copied from the git-ignored `runs/` and `weights/` folders so that results can be
inspected and re-evaluated without retraining. All episodes are 900 s on junction
R3C2_C; evaluations use held-out traffic seeds starting at 100.

| Folder | Contents |
|---|---|
| `scripts/` | Shell scripts that launched each round (`pilot_*`, `long_*`, `env_sweep*`, `round3*`, `round4*`, `round5*`) |
| `training_results/` | `train_morl.py` result JSON per run (config, training stats, final evaluation) |
| `weights/` | Trained models (`.tar` Envelope, `.pt` PCN); `model_path` in the result JSON points to `weights/` |
| `comparisons/` | `compare_morl.py` outputs: policy and fixed-time returns/KPIs per seed, paired CSV, signal-state traces |
| `pareto/round3_pareto`, `pareto/round4_pareto` | `tools/pareto_front.py` outputs (JSON + PNG) |
| `traffic_states/` | `tools/traffic_states.py` heatmap and JSON |
| `fixed_split_baseline.json` | `tools/fixed_split_baseline.py`: 35 fixed-time plans with catalogue phases |

Rounds: pilot (PCN/Envelope 30k, actuated exploration) → long_noact (300k, no actuated
exploration) → ENV_A..F (Envelope hyper-parameter sweep) → r3 (insertion backlog
counted) → r4 (main vs side road objectives). Round 5 is added when it finishes.
See `docs/methodology/` for the full write-up.

To re-evaluate a model, copy its weights back to `weights/` and pass the result JSON,
for example `python tools/pareto_front.py experiments/2026-12-01/training_results/ENVELOPE_r3_seed43_results.json --sumo-backend libsumo`.
