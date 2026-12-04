# Multi-objective reinforcement learning for traffic-signal control: results and analysis

*Thesis report material. Figures: `report/figures/`, tables: `report/tables/`, generating scripts: `report/scripts/`. All numbers below come from those files; nothing is quoted from memory.*

## 1. Experimental setup

**Junction and simulator.** A single signalised junction (`R3C2_C`) of the catalogue network (`sumo_files/AI_agens_konyvtar/`) is simulated in SUMO (libsumo backend, results identical to TraCI). One episode is 900 s of simulated time.

**Demand.** Each of the 8 incoming lanes draws a constant flow between 100 and 600 veh/h at the start of every episode. Arrivals are random (Poisson-like), and turning directions are random. Demand is constant within an episode: there are no peaks or ramps.

**Actions.** The agent selects one of the 12 green states of the catalogue. A change of green applies the catalogue's ordered intergreen sequence (yellow and red-yellow, 5–7 s), and every green is held for at least 5 s. The extra "SUMO-actuated" action was used only in the pilot round (see §3.1).

**Observation.** Only quantities that a real controller can measure are observed: per-detector occupancy, vehicle count and mean speed from the induction loops, the current phase and the time spent in it. From round 5 on, the time since each detector lane last had green is added.

**Objectives.** The main configuration uses a 2-dimensional reward vector, both terms to be minimised:

- `co2`: CO₂ emitted on the approach lanes, plus the idling emission of vehicles that are waiting to enter the network (the *insertion backlog*);
- `queue_length`: the number of halted vehicles, again including the insertion backlog.

Both terms are summed per simulated second (§2). Round 4 tested a conflicting pair instead: main-road waiting vs. the longest individual side-road wait.

**Algorithms.** We used two MORL algorithms from MORL-Baselines:

- **Envelope Q-learning**: a single network conditioned on the preference weight vector *w*;
- **Pareto-Conditioned Networks (PCN)**: conditioned on a desired return and horizon.

**Evaluation protocol.** The evaluation is designed so that the result does not depend on the reward definition:

- Every controller is evaluated on *held-out traffic seeds* (100–119, and 200–204 for the replication), which are never used in training. All controllers see exactly the same traffic on a given seed, so the comparisons are paired.
- Performance is reported in SUMO KPIs that are independent of the reward: total waiting time including the backlog (veh·s), CO₂ including the backlog (kg), vehicles arrived, and throughput (veh/h).
- A *training seed* (42–46) fixes one training run: network initialisation, exploration and the order of training episodes. Different training seeds of the same configuration are independent repetitions.

**Baselines.**

1. *Native fixed-time*: the network's own SUMO program 0, a two-phase plan with 42/41 s greens and 3+1 s intergreens.
2. *Catalogue-phase fixed-time*: the same plan rebuilt from the agent's own two catalogue greens and the catalogue intergreens. This is the fairest comparison, because the controller has exactly the same means as the agent. It is used from round 5 on.

Fig. 3 additionally shows a family of 35 fixed-time splits (main green 10–90 s × side green 10–55 s).

## 2. Methodological corrections made before the reported results

An earlier code review found conceptual errors that made the first results invalid. They were fixed on branch `fix/morl-reward-and-evaluation`. The full write-up is in `docs/methodology/` on that branch.

1. **Reward aggregation (Fig. 1).** The original return was a per-action average, so it scaled with the number of decisions instead of the true cost. On one seed it ranked "always switch" as the best queue policy, while SUMO measured the largest queue for it (27.1 vs. 14.4 vehicles for fixed-time). The reward is now a per-second sum, and its ranking agrees with the SUMO measurement.
2. **Transitions** (yellow and red-yellow seconds) were not measured at all. They are now measured.
3. **Insertion backlog.** Vehicles that could not enter a blocked approach were invisible to both objectives. "Never serve one approach" therefore looked cheap, and Envelope learned exactly that policy (rounds 2 and 2b). Counting the backlog was the single change that made learning work (round 3).
4. **Fair baseline.** The fixed-time plan uses only the agent's catalogue phases (baseline 2 above).
5. **Other fixes.** Conflicting "G" movements in catalogue greens were removed, seeding was made reproducible, a separate evaluation environment was introduced, and the Envelope discount was changed from γ = 1 to 0.99.

Results of rounds 1–2 were obtained before fix 3. Their KPIs are therefore not comparable with those of rounds 3–6 and are reported only qualitatively (Table 1).

## 3. Results

### 3.1 Overview of the rounds (Table 1, Fig. 8)

The experiments were run in successive *rounds* (R1–R6), each changing one thing. The same labels are used in all figures and tables. "2x64" / "2x256" denotes the width of the two hidden layers of the Envelope Q-network (64 or 256 neurons per layer); "300k" / "1M" is the number of environment steps. A model is identified by round and training seed, e.g. "Envelope R5C seed 43". Fig. 8 shows the outcome of every trained model of every round on one scale, and Fig. 7 the training curves of all rounds.

| Round | Setting | Outcome |
|---|---|---|
| 1 | Pilot | PCN chose the SUMO-actuated action 94 % of the time, which inherited the exploration bias (75 % of exploratory actions were actuated); about 2× the fixed-time waiting. |
| 2 | 300k steps, no actuated exploration | PCN switched too often (71–85 phase changes in 900 s). Envelope never switched. |
| 2b | Six Envelope hyper-parameter variants | All six still got stuck. This showed that the cause lay in the objective, not in the hyper-parameters. |
| 3 | Insertion backlog counted | First configuration in which learned policies beat fixed-time. |
| 4 | Main- vs side-road objectives | Envelope learned only the two extreme policies. |
| 5 | Since-green input, longer training, larger network | 5A: no gain. 5B (1M steps, 64 units): collapse. 5C (1M steps, 256 units): one seed at parity with fixed-time. |
| 6 | Semi-Markov discount, reward normalisation, 4-step observation history, longer exploration | No improvement; 2 of 5 seeds collapsed. |

### 3.2 The efficiency objectives are almost collinear (Fig. 2)

Across all 63 round-3 preference points, total waiting and CO₂ correlate with r = +0.993, and waiting and arrived vehicles with r = −0.938.

On this junction a policy that reduces waiting also reduces CO₂ and serves more vehicles. The "Pareto front" of the CO₂ + queue problem is therefore essentially one-dimensional, and the preference weight mostly selects *how good* a policy is, not *which trade-off* it makes. This is a substantive finding for the thesis: the choice of objectives decides whether multi-objective RL has anything to offer. Throughput, waiting and CO₂ are better reported as KPIs than used as competing objectives.

### 3.3 A genuine trade-off exists between road users (Fig. 3, Fig. 5, Table 4)

The fixed-time split family shows a real conflict between the two road users:

- Giving the main road more green reduces main-road waiting by two orders of magnitude (from about 125 000 to about 1 100 veh·s).
- In the same direction, the longest side-road wait rises from about 45 s to about 690 s.

The native 42/41 s split sits near the knee of this front. CO₂ (Fig. 3, right) is minimal in a band of balanced plans, roughly 30/30 to 42/41 s.

When Envelope was trained on exactly this objective pair (round 4, Fig. 5), however, it found only the two extremes:

- "always main road": about 200 veh·s of main-road waiting, but about 850 s of side-road starvation;
- "always side road": a side-road wait of about 15–30 s, but more than 200 000 veh·s on the main road.

Every learned point lies above and to the right of the fixed-time front. Two explanations are consistent with the data:

- a useful *cyclic* policy is hard to reach by ε-greedy exploration over 12 actions;
- `side_max_wait` is a sparse signal that improves only when the longest-waiting vehicle finally departs.

### 3.4 Best result: Envelope, round 3 (Fig. 4, Table 2)

With the CO₂ + queue objectives and the backlog counted, two of the three Envelope training seeds produce policies that dominate the native fixed-time program. The comparison uses 10 held-out traffic seeds, and the best preference is w = [0, 1], i.e. queue only.

| | Waiting (veh·s) | CO₂ (kg) | Arrived |
|---|---|---|---|
| Native fixed-time | 17 334 | 49.2 | 640 |
| Envelope R3 seed 43 | 14 539 (−16.1 %) | 47.0 (−4.4 %) | 658 |
| Envelope R3 seed 42 | 15 118 (−12.8 %) | 46.8 (−4.8 %) | 652 |
| Envelope R3 seed 44 | 21 908 (+26.4 %) | 57.3 (+16.5 %) | 642 |

For seeds 42 and 43, 6 of the 11 evaluated preferences are not dominated by fixed-time. Because the two objectives are collinear (§3.2), the policy family lies on a line, so Fig. 4 is drawn relative to fixed-time (fixed-time = origin) with a zoom around it, and Fig. 4b condenses all rounds into one heat map (model × preference weight). In that heat map only 12 of 154 model–preference combinations beat fixed-time, all of them R3 seeds 42/43 with w_CO₂ ≤ 0.5. PCN is far worse on every seed: its best points need 2.0–2.7× the fixed-time waiting. A plausible reason is that PCN was trained on 8 fixed traffic scenarios and does not generalise to new demand.

### 3.5 The result is preference- and seed-dependent (Fig. 9, Fig. 10, Table 5)

Fig. 10 shows that the learned family is not smooth. Waiting increases steadily with the CO₂ weight, and individual models can switch abruptly between a good cyclic policy and a stuck one. For example, R5 1M/256 seed 43 is at parity at w_CO₂ = 0.1 but collapses at w_CO₂ = 0 (≈ 180 000 veh·s).

At the *default* preference w = [0.5, 0.5], the round-3 models are worse than the native fixed-time on 20 paired traffic seeds (Fig. 9, two-sided Wilcoxon signed-rank test):

| Model | Median waiting change | Seeds where RL is better | p |
|---|---|---|---|
| Envelope R3 seed 43 | +15.8 % | 4/20 | 0.030 |
| Envelope R3 seed 42 | +13.5 % | 5/20 | 0.083 |
| Envelope R3 seed 44 | +159 % | 0/20 | < 0.001 |
| PCN R3 seed 43 | +136 % | 1/20 | < 0.001 |

The improvement in §3.4 therefore holds only for a *selected* preference. That preference was chosen on the same 10 seeds on which it is reported (see §4).

### 3.6 Where the adaptive controller pays off: demand states (Fig. 6, Fig. 11, Table 3)

On a 4 × 4 grid of constant demand states, each with 5 seeds, the round-3 model (seed 43, w = [0, 1]) is compared with the catalogue-phase fixed-time plan. It is better in 11 of 16 states. Crucially, the *same* 11/16 holds on an independent seed set (200–204), so this pattern replicates:

| Demand situation (main/side, veh/h/lane) | Waiting change |
|---|---|
| Strong side road + weak main road (150/400, 150/550) | −50 % to −72 % |
| Strong main road + weak side road (450–600/100) | −29 % to −63 % |
| Balanced medium or high demand | roughly parity (−13 % to +2 %) |
| Light demand (150/100, 150/250) | worse, +27 % to +98 % (small in absolute terms: about 3 200 → 6 300 veh·s) |

CO₂ follows the same pattern with smaller amplitude (Fig. 6b).

Fig. 11 re-plots the same data against the side-road share of the demand. The gains concentrate where demand is unbalanced, i.e. where the fixed 42/41 s split is mistuned. Losses occur at light load, where the agent switches unnecessarily and pays for intergreens. This is the clearest evidence that the learned controller *adapts*. It is not uniformly better than fixed-time, but it is better exactly where adaptivity should matter.

The round-5 models (1M steps, 256 units) are slightly closer to fixed-time on average (10 held-out seeds). On the grid, however, they generalise worse: 7/16 states for seed 43 and 4/16 for seed 42.

### 3.7 What the controllers do (Fig. 12)

On traffic seed 100 the controllers behave very differently:

- **Native fixed-time:** a rigid 42/41 s cycle with two greens.
- **Round-3 Envelope:** essentially the same two greens (the main-road green `rrrGGGGrrrrGGGG` and the side-road green `GGgrrrrrGGgrrrr`) with variable green lengths (≈ 35–55 s), i.e. an adaptive two-phase controller.
- **PCN:** 30 phase changes in 600 s across 8 different greens. A large share of its time is spent in intergreens, after which it locks into one green.

### 3.8 Training is unstable (Fig. 7, Fig. 8)

The learning curves show the main obstacle:

- **Round 3 (300k steps):** all three seeds improve and then plateau.
- **Round 5, 1M steps, 64 units:** both seeds collapse. Seed 42 collapses at about 280k steps. Seed 43 reaches near-fixed-time training performance at about 400k steps and collapses at about 600k. Neither recovers, so the best intermediate model is lost.
- **Round 5, 256 units:** training stays stable over 1M steps, which suggests that network capacity matters.
- **Round 6 (semi-Markov discount, reward normalisation, observation history, longer exploration):** 2 of 5 seeds diverge into a stuck-phase policy within the first 50–60k steps.

Fig. 7 now covers all rounds. R1 and R2 are available only for PCN (Envelope printed no per-episode values), and R1, R2 and R2b were measured without the insertion backlog, so their level is compared with the fixed-time value under the same old KPI. The R2b sweep shows the stuck-policy problem directly: all six Envelope configurations converge within about 20k steps to the same flat level, i.e. the same never-switching policy. In R4, the 2-objective runs collapse after about 30–70k steps and the 3-objective runs after about 150–200k steps.

Fig. 8 summarises the outcome per trained model for all rounds R1–R6. Only R3 Envelope (2 of 3 seeds) is below fixed-time parity; R5C seed 43 is at parity. With identical configurations, the best-to-fixed-time waiting ratio varies between 0.84 and 1.26 (round 3), 1.02 and 1.52 (round 5C), and 1.10 and 4.0 (round 6). Conclusions about a configuration therefore require several training seeds. A single run, as is common in the traffic-RL literature, is not sufficient.

### 3.9 24-hour test with a realistic daily profile (Fig. 15, Table 7)

To see how the best controller behaves over a whole day, one 86 400 s simulation was run with a time-varying demand: a night lull (30-60 veh/h per lane), a morning rush hour at 08:00 (main road up to 600 veh/h per lane, inbound west approach heavier) and an evening rush hour at 17:00 (east approach heavier), side road up to 420 veh/h per lane (Fig. 15A). All three controllers received exactly the same 50 058 vehicles (traffic seed 2024): the native fixed-time program, the same plan restricted to catalogue phases, and Envelope R3 seed 43 with w = [0, 1]. The runner is `scripts/run_day_24h.py` (needs the code of branch `fix/morl-reward-and-evaluation`); it was run on the supervisor's machine.

Result over the day (waiting incl. insertion backlog): native 424 veh·h, catalogue 811 veh·h, Envelope 723 veh·h; CO2 incl. idling backlog 4.0 t, 6.2 t and 5.8 t (Fig. 15C, Table 7). The learned controller is therefore 11 % better than the like-for-like catalogue fixed-time plan (27 % better in the morning peak, 15 % around midday, 11 % in the evening peak), but 71 % worse than the native program. Two findings explain this:

Fig. 15, 15b, 15c and Table 7 compare Envelope only with the catalogue-phase fixed-time plan, which uses exactly the same phases and intergreen transitions as the agent (like-for-like); the native run is kept in `data/day24h/` and discussed below. Against this baseline Envelope waits 17 % less between 06:00 and 20:00 (CO2 −12 %), but is worse at night: +239 % between 00:00 and 06:00 and +94 % between 20:00 and 24:00, on small absolute values (39 vs 12 and 30 vs 16 veh·h).

* **Intergreen lost time.** The catalogue transitions (yellow, all-red, red-amber) last 5-7 s, the native ones 3-4 s. The native plan spends 7.8 % of the day in intergreen, the catalogue plan 12.6 % and Envelope 14.1 % (it also switches more often, up to 100 times per hour, Fig. 15F). In the saturated peaks this lost capacity dominates, so the agent's action set is handicapped against the native plan before any learning happens.
* **Green split and night behaviour.** Envelope gives the main road (6 approach lanes) green only 28 % of the day, against 47 % for native. At night, with demand below the 100 veh/h training minimum, it holds the side road green for about two minutes while main-road vehicles queue (Fig. 15B, night window): waiting between 00:00 and 05:00 is 32 veh·h against 6 veh·h for native. This is out-of-distribution behaviour, not a property of the traffic.

In all three runs queues exceed the approach capacity during both rush hours (large insertion backlog, side-road maximum waits above 1000 s), so this profile is at the upper edge of what the junction can carry. The native run reports 12 collisions (catalogue 0, Envelope 2), which should be checked before the native numbers are used in the thesis.

### 3.10 24-hour test with unbalanced demand (Fig. 16, Table 8)

The second daily profile keeps the main-road rush hours (up to 600 veh/h per lane at 08:00 and 17:00) but gives the side road no rush hour: it stays at or below 150 veh/h per lane all day, so the main/side difference is largest at the peaks (Fig. 16A; 45 087 vehicles, seed 2024, `run_day_24h.py --scenario unbalanced`). The junction is not saturated in this scenario: queues stay below about 20 vehicles.

Between 06:00 and 20:00 Envelope R3 seed 43 (w = [0, 1]) waits 24 % less than the catalogue-phase fixed-time plan (116 vs 152 veh·h; CO2 −10 %), with the largest gains in the rush hours (−26 % 06:00-10:00, −28 % 16:00-20:00). In these hours it is also 9 % better than the native fixed-time program (128 veh·h), which it never beat in the balanced profile. At night, however, it keeps a queue of 6-8 vehicles where fixed-time has 1-2 (+251 % between 00:00 and 06:00, +110 % between 20:00 and 24:00), so over the whole day it ends 4 % worse than catalogue fixed-time (185 vs 178 veh·h, CO2 +4 %) and 23 % worse than native (150 veh·h). This confirms Section 3.6: the learned controller pays off when demand is unbalanced and inside its training range, and fails at the low night demand it never saw. A simple night fallback to fixed-time (or training with demand down to ~30 veh/h) would turn the daytime gain into a daily gain.

## 4. Threats to validity

1. **Preference selection.** The best preference was selected on the same 10 evaluation seeds on which it is reported. The demand-grid replication on seeds 200–204 is independent and confirms the pattern. The headline −16 % should nevertheless be re-estimated with a validation/test split of traffic seeds.
2. **Few training seeds.** There are 2–5 seeds per configuration, and the spread between seeds is larger than most differences between configurations.
3. **Two baselines.** Rounds 3–4 were evaluated against the native program (17 334 veh·s), rounds 5–6 against the catalogue-phase plan (18 408 veh·s). Ratios are computed against the baseline of the same evaluation and are not interchangeable.
4. **Rounds 1–2** were measured before the insertion backlog was counted and are not quantitatively comparable.
5. **Constant demand within an episode** favours fixed-time control. Time-varying demand (peaks, ramps) would be the more realistic test for an adaptive controller.
6. **Single junction, simulated detectors and the SUMO emission model.** The CO₂ figures follow SUMO's default emission class and are relative, not absolute, estimates.
7. **Training curves** (Fig. 7) include ε-greedy exploration and random demand, so they are higher than greedy evaluations. The fixed-time line in Fig. 7 is indicative only.

## 5. Conclusions

1. After the methodological corrections, an Envelope MORL controller that sees only loop-detector data can beat a fixed-time plan built from the same phases. The best result is −16 % waiting and −4 % CO₂ on held-out traffic. The gain is concentrated in unbalanced demand states, and it replicates on independent seeds.
2. The gain is not robust. It depends on the training seed, on the evaluation preference and on the demand level, and training can collapse catastrophically.
3. With CO₂ and queue as objectives, MORL has no real trade-off to learn, because the objectives are collinear. A conflicting pair (main vs. side road) produces a real front for fixed-time control, but the current exploration finds only its extremes.
4. PCN did not generalise beyond its training scenarios in any round.

## 6. Recommended next steps

- **Checkpoint selection on validation seeds** and a separate test-seed report; this addresses both the collapse and the selection bias.
- **At least 5 training seeds** per configuration, reported as median and inter-quartile range. The ablation runner `tools/run_ablation.sh` on branch `exp/smdp-normalized-history` already does this.
- **Time-varying demand scenarios**, where adaptive control is expected to pay off.
- **Better exploration for the conflicting objectives.** Options are seeding the replay buffer with fixed-time episodes or a denser side-road objective (penalise every side-road vehicle waiting longer than 60 s).

## 7. Figure and table list

| File | Caption |
|---|---|
| fig01_reward_bias | The original per-action-average reward ranked "always switch" best although SUMO measured the largest queue for it; the per-second sum restores the correct ranking (one traffic seed). |
| fig02_objective_correlation | Waiting, CO₂ and throughput of all round-3 policies are almost collinear (r = 0.993 and −0.938). |
| fig03_fixed_time_front | Fixed-time plans built from catalogue phases: main- vs side-road trade-off (left) and CO₂ per plan (right). |
| fig04b_pareto_all_rounds | Heat map: change in waiting vs fixed-time for every trained Envelope model (R3, R5A–C, R6) at every preference weight; only 12 of 154 cells (all R3 seeds 42/43, w_CO₂ ≤ 0.5) are better than fixed-time. |
| fig04c_pareto_all_rounds_co2 | The same heat map for CO₂. |
| fig04_round3_pareto | Round-3 policy families relative to native fixed-time (origin), full view and zoom: Envelope seeds 42 and 43 dominate it at queue-weighted preferences; PCN does not. |
| fig05_round4_main_side | Round 4: Envelope with main-/side-road objectives learns only the two extremes, all dominated by the fixed-time front. |
| fig06 / fig06b | Relative waiting / CO₂ vs fixed-time across 16 demand states, including the replication on independent seeds. |
| fig07_learning_curves | Training curves of all rounds R1–R6: steady learning (R3, R5C) vs collapse (R4, R5B, R6) and the stuck policy of R2b. |
| fig08_seed_spread | Waiting relative to fixed-time for every trained model of every round R1–R6: only R3 Envelope beats fixed-time, with a large spread between training seeds. |
| fig09_paired_seeds | Paired per-seed comparison at the default preference, with the Wilcoxon test. |
| fig10_weight_sensitivity | KPIs vs preference weight for single models. |
| fig11_demand_imbalance | Gain vs side-road demand share and vs load. |
| fig12_signal_timeline | Signal-state timelines of fixed-time, Envelope and PCN. |
| fig13_signal_group_diagram | Signal-group (phase-change) diagram over time: for every movement of R3C2_C, when it is green, yellow, red-amber or red, for fixed-time, Envelope R3 seed 43 and PCN R3 seed 43 (first 300 s; `_full` = 900 s). Fixed-time and Envelope both make 6 phase changes in 300 s, but Envelope gives the side road longer greens and adapts the lengths; PCN makes 19 and often switches after a few seconds. |
| fig14_junction_topology | Top view of the simulated junction R3C2_C drawn from the SUMO network: every signal group is named <approach>-<movement> (W/E = main road, 3 lanes; N/S = side road, 1 lane; T/R/L = through/right/left) with its SUMO link index, movements are coloured by the fixed-time phase that serves them (A = main-road green, B = side-road green; the N/S left turns are permissive), and the induction-loop detectors are marked. |
| fig15_day24h_overview | 24-hour test: demand profile, queue, hourly waiting of both controllers (log scale), CO2 rate, hourly reward and phase changes for catalogue-phase fixed-time and Envelope R3 seed 43 (w = [0, 1]). |
| fig15b_day24h_signals | 24-hour test: signal states and queues in three 10-minute windows (night, morning peak, evening peak). |
| fig15c_day24h_cumulative | 24-hour test: cumulative waiting and CO2 over the day. |
| table7_day24h | 24-hour test: hourly waiting and CO2 of the three controllers. |
| fig16_day24h_unbalanced_overview, fig16b, fig16c | 24-hour test with unbalanced demand (main-road rush hours, side road at most 150 veh/h per lane): same panels as Fig. 15. |
| table8_day24h_unbalanced | Unbalanced 24-hour test: hourly waiting and CO2 of catalogue-phase fixed-time and Envelope. |
| table1–table6 | Rounds overview, best models, demand grid, fixed-time front, paired statistics, hyper-parameters (CSV / Markdown / LaTeX). |
