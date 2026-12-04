"""Fig. 8 - Training-seed variability across rounds (NEW).

Best preference point per trained model (mean of 10 held-out traffic seeds),
expressed as a ratio to the fixed-time baseline of that evaluation (native
program for round 3, catalogue-phase plan for rounds 5-6). < 1 = better.
"""
import numpy as np

from common import FIXED, SERIES, best_point, load_json, model_name, pareto_files, plt, save

groups = [
    ("R3 Envelope\n300k/64", "round3", "ENVELOPE_r3"),
    ("R3 PCN\n300k/64", "round3", "PCN_r3"),
    ("R5 Envelope\n300k/64", "round5", "ENVELOPE_r5_A300k"),
    ("R5 Envelope\n1M/64", "round5", "ENVELOPE_r5_B1M"),
    ("R5 Envelope\n1M/256", "round5", "ENVELOPE_r5_C1M"),
    ("R6 Envelope\nSMDP+norm+hist", "round6", "ENVELOPE_r6"),
]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, (label, rnd, prefix) in enumerate(groups):
    ratios = []
    for path in pareto_files(rnd):
        if path.name.startswith(prefix):
            front = load_json(path)
            ratios.append(best_point(front)["kpis"]["total_waiting_vehicle_seconds"]
                          / front["fixed_time"]["kpis"]["total_waiting_vehicle_seconds"])
    jitter = np.linspace(-0.12, 0.12, len(ratios)) if len(ratios) > 1 else [0]
    ax.scatter(i + np.asarray(jitter), ratios, s=40, color=SERIES[0 if "Envelope" in label else 1],
               edgecolor="white", linewidth=0.6, zorder=3)
    ax.plot([i - 0.25, i + 0.25], [np.median(ratios)] * 2, color=FIXED, lw=1.5)
ax.axhline(1, color=FIXED, ls="--", lw=1)
ax.text(len(groups) - 0.5, 1.02, "fixed-time parity", ha="right", va="bottom", fontsize=7.5, color=FIXED)
ax.set_yscale("log")
ax.minorticks_off()
ax.set_yticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
ax.set_ylabel("Best waiting / fixed-time waiting (log)")
ax.set_title("One dot per trained model (training seed); bar = median. Same configuration, very different outcomes")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig08_seed_spread")
