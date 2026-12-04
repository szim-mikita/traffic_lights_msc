"""Fig. 8 - Outcome of every trained model in every round R1-R6 (NEW).

One marker per trained model (training seed or configuration): its waiting time
divided by the fixed-time waiting of the SAME evaluation (< 1 = better than
fixed-time). Bar = median per round.

* R1, R2, R2b: compare_morl.py at the single training preference, 20 held-out
  traffic seeds, native fixed-time; KPI WITHOUT insertion backlog (hollow markers).
* R3-R6: best preference of the Pareto evaluation, 10 held-out traffic seeds;
  KPI with insertion backlog; native fixed-time (R3, R4) or catalogue-phase
  fixed-time (R5, R6). R4 was trained on main/side-road objectives; its total
  waiting is shown for comparability.
"""
import numpy as np
import pandas as pd

from common import DATA, FIXED, SERIES, best_point, load_json, pareto_files, plt, save


def paired_ratio(name):
    df = pd.read_csv(DATA / "comparisons" / f"{name}_vs_fixed_time_paired.csv")
    fx = df[df.policy.str.contains("fixed")].kpi_total_waiting_vehicle_seconds.mean()
    rl = df[~df.policy.str.contains("fixed")].kpi_total_waiting_vehicle_seconds.mean()
    return rl / fx


def pareto_ratios(rnd, prefix):
    out = []
    for path in pareto_files(rnd):
        if path.name.startswith(prefix):
            front = load_json(path)
            out.append(best_point(front)["kpis"]["total_waiting_vehicle_seconds"]
                       / front["fixed_time"]["kpis"]["total_waiting_vehicle_seconds"])
    return out


groups = [  # (label, algorithm, ratios, pre-backlog KPI)
    ("R1 pilot\n30k", "Envelope", [paired_ratio("ENVELOPE_pilot_fixed")], True),
    ("R1 pilot\n30k", "PCN", [paired_ratio("PCN_pilot_fixed")], True),
    ("R2 long\n300k", "Envelope", [paired_ratio(f"ENVELOPE_long_noact_seed{s}") for s in (42, 43, 44)], True),
    ("R2 long\n300k", "PCN", [paired_ratio(f"PCN_long_noact_seed{s}") for s in (42, 43, 44)], True),
    ("R2b sweep\n6 configs", "Envelope", [paired_ratio(n) for n in ("ENV_A_baseline", "ENV_B_explore", "ENV_C_scaled",
                                                                       "ENV_D_explore_scaled", "ENV_E_explore_scaled_g095",
                                                                       "ENV_F_explore_scaled_lr3e4")], True),
    ("R3 backlog\n300k, 2x64", "Envelope", pareto_ratios("round3", "ENVELOPE_r3"), False),
    ("R3 backlog\n300k, 2x64", "PCN", pareto_ratios("round3", "PCN_r3"), False),
    ("R4 main/side\n2-obj", "Envelope", pareto_ratios("round4", "ENVELOPE_r4_2obj"), False),
    ("R4 main/side\n3-obj", "Envelope", pareto_ratios("round4", "ENVELOPE_r4_3obj"), False),
    ("R5A since-green\n300k, 2x64", "Envelope", pareto_ratios("round5", "ENVELOPE_r5_A"), False),
    ("R5B\n1M, 2x64", "Envelope", pareto_ratios("round5", "ENVELOPE_r5_B"), False),
    ("R5C\n1M, 2x256", "Envelope", pareto_ratios("round5", "ENVELOPE_r5_C"), False),
    ("R6 SMDP+norm\n+history", "Envelope", pareto_ratios("round6", "ENVELOPE_r6"), False),
]
labels = list(dict.fromkeys(g[0] for g in groups))
fig, ax = plt.subplots(figsize=(12.5, 5.0))
for label, algo, ratios, old in groups:
    x = labels.index(label) + (-0.17 if algo == "Envelope" else 0.17) * (label.startswith(("R1", "R2 ", "R3")))
    color = SERIES[0] if algo == "Envelope" else SERIES[1]
    marker = "o" if algo == "Envelope" else "s"
    jitter = np.linspace(-0.08, 0.08, len(ratios)) if len(ratios) > 1 else np.zeros(1)
    ax.scatter(x + jitter, ratios, s=42, marker=marker, zorder=3, linewidth=1.4,
               facecolor="white" if old else color, edgecolor=color)
    ax.plot([x - 0.13, x + 0.13], [np.median(ratios)] * 2, color=FIXED, lw=1.4)
ax.axhline(1, color=FIXED, ls="--", lw=1)
ax.axvspan(-0.5, 2.5, color="#efefef", lw=0, zorder=0)
ax.text(1, 2.7, "before insertion backlog was counted\n(KPI without backlog)", ha="center", va="top", fontsize=7.5, color="#666666")
ax.text(len(labels) - 0.5, 1.03, "fixed-time parity", ha="right", va="bottom", fontsize=7.5)
ax.set_yscale("log")
ax.minorticks_off()
ax.set_yticks([0.75, 1, 1.5, 2, 3, 4], ["0.75", "1", "1.5", "2", "3", "4"])
ax.set_ylim(0.7, 5)
ax.set_xlim(-0.5, len(labels) - 0.5)
ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
ax.set_ylabel("Waiting / fixed-time waiting (log)")
ax.grid(axis="x", visible=False)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=SERIES[0], label="Envelope (one marker per trained model)"),
                   Line2D([], [], marker="s", ls="", color=SERIES[1], label="PCN"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=SERIES[0], label="pre-backlog KPI"),
                   Line2D([], [], color=FIXED, label="median of the round")],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, ncol=4)
ax.set_title("All rounds R1-R6: only R3 Envelope (2 of 3 seeds) beats fixed-time; same settings give very different outcomes")
fig.tight_layout()
save(fig, "fig08_seed_spread")
