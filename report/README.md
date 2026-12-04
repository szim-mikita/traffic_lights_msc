# Thesis report: MORL traffic-signal control

Self-contained collection of the best results for the thesis: figures (English labels),
tables, the scripts that generate every figure and table, and the analysis text in
English and Russian.

| Folder | Contents |
|---|---|
| `text/analysis_en.md` | Analysis and discussion (English), with figure captions |
| `text/analysis_ru.md` | The same analysis in Russian |
| `figures/` | 13 figures, each as PNG (300 dpi) and vector PDF |
| `tables/` | 6 tables, each as CSV, Markdown and LaTeX (`\input{}`-ready) |
| `scripts/` | One script per figure (`figNN_*.py`), `make_tables.py`, `make_all.py`, shared `common.py` |
| `data/` | Compact copies of the experiment outputs the scripts read (see below) |

## Regenerate everything

```bash
pip install numpy pandas matplotlib scipy
python report/scripts/make_all.py
```

No SUMO run is needed: every figure is built from the saved evaluation outputs in `data/`.
Each script's docstring states what it shows and where its numbers come from.

## Figures

| File | Content | New analysis |
|---|---|---|
| fig01_reward_bias | Old vs corrected reward vs SUMO ground truth | |
| fig02_objective_correlation | Waiting / CO2 / throughput collinearity (round 3) | |
| fig03_fixed_time_front | Fixed-time split family: main vs side road, CO2 per plan | |
| fig04_round3_pareto | Round-3 Envelope and PCN policy families vs fixed-time | |
| fig05_round4_main_side | Round-4 policies vs fixed-time front | |
| fig06 / fig06b | Demand-grid heat maps (waiting / CO2) incl. replication on independent seeds | extended |
| fig07_learning_curves | Training curves: stable learning vs collapse | yes |
| fig08_seed_spread | Training-seed spread per configuration | yes |
| fig09_paired_seeds | Paired per-seed comparison + Wilcoxon test | yes |
| fig10_weight_sensitivity | KPIs vs preference weight | yes |
| fig11_demand_imbalance | Gain vs demand imbalance and load | yes |
| fig12_signal_timeline | Signal-state timelines (fixed-time, Envelope, PCN) | yes |

## Data provenance

- `data/pareto/round{3,4,5}_pareto/`, `data/traffic_states/`, `data/fixed_split_baseline.json`,
  `data/comparisons/*_paired.csv`, `data/traces/`, `data/training_results/`: copied from
  `experiments/2026-12-01/` on branch `fix/morl-reward-and-evaluation`.
- `data/pareto/round6_pareto/` and round-6 training results: from `experiments/2026-12-01-round6/`
  on branch `exp/smdp-normalized-history`.
- `data/training_curves.csv.gz`: per-episode training KPIs condensed from the git-ignored
  `runs/live/*.jsonl` logs of both working copies (columns: run, episode, global_step,
  total_timesteps, actions, total_waiting_vehicle_seconds, total_co2_incl_backlog_kg,
  arrived_vehicles, vehicles_remaining, teleports).

The code that produced these outputs (corrected reward, insertion backlog, catalogue-phase
baseline, Pareto and demand-grid evaluation) lives on `fix/morl-reward-and-evaluation`; the
round-6 changes and the ablation runner on `exp/smdp-normalized-history`. The methodology write-up
(HU/EN/RU, LaTeX + PDF) is in `docs/methodology/` on the fix branch.
