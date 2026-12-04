# Thesis report: MORL traffic-signal control

Self-contained collection of the best results for the thesis: figures (English labels),
tables, the scripts that generate every figure and table, and the analysis text in
English and Russian.

| Folder | Contents |
|---|---|
| `text/analysis_en.md` | Analysis and discussion (English), with figure captions |
| `text/analysis_ru.md` | The same analysis in Russian |
| `figures/` | 15 figures, each as PNG (300 dpi) and vector PDF |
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

## Round labels

R1 pilot (30k steps, actuated exploration) - R2 long (300k, no actuated exploration) - R2b Envelope
hyper-parameter sweep - R3 insertion backlog counted (300k, 2x64) - R4 main- vs side-road objectives -
R5A since-green input (300k, 2x64) - R5B 1M steps, 2x64 - R5C 1M steps, 2x256 - R6 SMDP discount +
reward normalisation + observation history. "2x64" = two hidden layers of 64 neurons.

## Figures

| File | Content | New analysis |
|---|---|---|
| fig01_reward_bias | Old vs corrected reward vs SUMO ground truth | |
| fig02_objective_correlation | Waiting / CO2 / throughput collinearity (round 3) | |
| fig03_fixed_time_front | Fixed-time split family: main vs side road, CO2 per plan | |
| fig04b / fig04c | Heat map: every Envelope model x preference weight vs fixed-time (waiting / CO2) | yes |
| fig04_round3_pareto | Round-3 Envelope and PCN policy families relative to fixed-time, with zoom | |
| fig05_round4_main_side | Round-4 policies vs fixed-time front | |
| fig06 / fig06b | Demand-grid heat maps (waiting / CO2) incl. replication on independent seeds | extended |
| fig07_learning_curves | Training curves of all rounds R1-R6 | yes |
| fig08_seed_spread | Every trained model of every round R1-R6 vs fixed-time | yes |
| fig09_paired_seeds | Paired per-seed comparison + Wilcoxon test | yes |
| fig10_weight_sensitivity | KPIs vs preference weight | yes |
| fig11_demand_imbalance | Gain vs demand imbalance and load | yes |
| fig12_signal_timeline | Signal-state timelines (fixed-time, Envelope, PCN) | yes |
| fig13_signal_group_diagram (+ _full) | Signal-group diagram: green/yellow/red of every movement over time, first 300 s (full: 900 s) | yes |
| fig14_junction_topology | Top view of junction R3C2_C from the SUMO network: named signal groups (W/E/N/S + T/R/L, SUMO link index), movements coloured by phase, detectors | yes |
| fig15_day24h_overview, fig15b, fig15c (+ table7) | 24-hour test with a realistic daily demand profile: catalogue-phase fixed-time vs Envelope R3 seed 43 (data: data/day24h, runner: scripts/run_day_24h.py) | yes |
| fig16_day24h_unbalanced_overview, fig16b, fig16c (+ table8) | 24-hour test with unbalanced demand (side road at most 150 veh/h per lane): catalogue-phase fixed-time vs Envelope R3 seed 43 (data: data/day24h_unbalanced) | yes |

## Data provenance

- `data/pareto/round{3,4,5}_pareto/`, `data/traffic_states/`, `data/fixed_split_baseline.json`,
  `data/comparisons/*_paired.csv`, `data/traces/`, `data/training_results/`: copied from
  `experiments/2026-12-01/` on branch `fix/morl-reward-and-evaluation`.
- `data/pareto/round6_pareto/` and round-6 training results: from `experiments/2026-12-01-round6/`
  on branch `exp/smdp-normalized-history`.
- `data/pcn_r1_r2_logs.csv.gz`: PCN per-iteration mean returns parsed from the R1/R2 text logs
  (`pilot_morl.log`, `long_logs/pcn_*.log`).
- `data/training_curves.csv.gz`: per-episode training KPIs condensed from the git-ignored
  `runs/live/*.jsonl` logs of both working copies (columns: run, episode, global_step,
  total_timesteps, actions, total_waiting_vehicle_seconds, total_co2_incl_backlog_kg,
  arrived_vehicles, vehicles_remaining, teleports).

The code that produced these outputs (corrected reward, insertion backlog, catalogue-phase
baseline, Pareto and demand-grid evaluation) lives on `fix/morl-reward-and-evaluation`; the
round-6 changes and the ablation runner on `exp/smdp-normalized-history`. The methodology write-up
(HU/EN/RU, LaTeX + PDF) is in `docs/methodology/` on the fix branch.

`data/network/` holds a copy of the SUMO network and detector files (sumo_files/AI_agens_konyvtar/) used by fig14.
