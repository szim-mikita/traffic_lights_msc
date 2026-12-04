"""Fig. 7 - Learning curves of every round R1-R6 (NEW).

Per-episode SUMO waiting during training, rolling median over 50 episodes
(PCN R1/R2: per-iteration mean return, rolling median over 10 iterations).

Sources:
* R2b-R6: runs/live/*.jsonl, condensed to data/training_curves.csv.gz.
* R1/R2 PCN: text training logs (pilot_morl.log, long_logs/pcn_*.log), condensed to
  data/pcn_r1_r2_logs.csv.gz; waiting = -10 x queue return (reward scale 10).
  Envelope R1/R2 printed no per-episode values, so they have no curve.

R1, R2 and R2b were run BEFORE the insertion backlog was counted, so their
waiting excludes vehicles that could not enter (not comparable in level with
R3-R6). Training values include epsilon-greedy exploration and random demand;
the fixed-time line is the evaluation level of the catalogue-phase plan
(indicative only).
"""
import gzip

import numpy as np
import pandas as pd

from common import CATALOGUE_FIXED_WAIT, DATA, FIXED, ROUNDS, SERIES, plain_log, plt, save, training_curves

OLD_NATIVE_FIXED_WAIT = 11241.0  # native fixed-time, KPI without insertion backlog (rounds 1-2)
live = training_curves()
with gzip.open(DATA / "pcn_r1_r2_logs.csv.gz", "rt") as handle:
    pcn = pd.read_csv(handle)
pcn["total_waiting_vehicle_seconds"] = -10 * pcn.queue_return_mean


def from_live(prefix):
    return [(r, live[live.run == r].sort_values("global_step")) for r in sorted(live.run.unique()) if r.startswith(prefix)]


def from_pcn(prefix):
    return [(r, pcn[pcn.run == r].sort_values("global_step")) for r in sorted(pcn.run.unique()) if r.startswith(prefix)]


panels = [
    ("R1", "PCN (Envelope: no per-episode log)", from_pcn("PCN_pilot"), 10, True),
    ("R2", "PCN (Envelope: no per-episode log)", from_pcn("PCN_long"), 10, True),
    ("R2b", "Envelope, 6 configurations", from_live("ENV_"), 50, True),
    ("R3", "Envelope", from_live("ENVELOPE_r3"), 50, False),
    ("R3", "PCN", from_live("PCN_r3"), 50, False),
    ("R4", "Envelope, 2 and 3 objectives", from_live("ENVELOPE_r4"), 50, False),
    ("R5A", "Envelope", from_live("ENVELOPE_r5_A"), 50, False),
    ("R5B", "Envelope", from_live("ENVELOPE_r5_B"), 50, False),
    ("R5C", "Envelope", from_live("ENVELOPE_r5_C"), 50, False),
    ("R6", "Envelope", from_live("ENVELOPE_r6"), 50, False),
]
fig, axes = plt.subplots(4, 3, figsize=(13, 13), sharey=True)
for ax, (rnd, algo, runs, window, old_kpi) in zip(axes.flat, panels):
    for i, (run, d) in enumerate(runs):
        y = d.total_waiting_vehicle_seconds.rolling(window, min_periods=max(3, window // 5)).median() / 1000
        if run.startswith("ENV_"):
            label = run[4:].split("_", 1)[0] + " " + run.split("_", 2)[2].replace("_", " ")
        elif "seed" in run:
            label = ("2-obj " if "2obj" in run else "3-obj " if "3obj" in run else "") + "seed " + run.rsplit("seed", 1)[1]
        else:
            label = "single run"
        ax.plot(d.global_step / 1000, y, color=SERIES[i % len(SERIES)], lw=1.3, label=label)
    if old_kpi:
        ax.axhline(OLD_NATIVE_FIXED_WAIT / 1000, color=FIXED, ls=":", lw=1, label="fixed-time, same old KPI (eval.)")
    else:
        ax.axhline(CATALOGUE_FIXED_WAIT / 1000, color=FIXED, ls="--", lw=1, label="fixed-time level (eval.)")
    plain_log(ax, "y")
    ax.set_ylim(3, 900)
    ax.set_title(f"{ROUNDS[rnd]}\n{algo}" + ("  [pre-backlog KPI]" if old_kpi else ""), fontsize=8.5)
    ax.set_xlabel("Environment steps (10$^3$)")
    ax.legend(ncol=3 if len(runs) > 4 else 2, fontsize=6.1, loc="upper right")
for ax in axes.flat[len(panels):]:
    ax.set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("Waiting per training episode\n(10$^3$ veh·s, rolling median, log)")
fig.suptitle("Training curves of all rounds: R3 learns steadily, R5B and R6 collapse, R5C (2x256) stays stable",
             fontsize=11)
fig.tight_layout()
save(fig, "fig07_learning_curves")
