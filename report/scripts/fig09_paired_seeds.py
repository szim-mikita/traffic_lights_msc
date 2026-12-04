"""Fig. 9 - Paired per-seed comparison with significance test (NEW).

Round-3 models at their default evaluation preference (Envelope w = [0.5, 0.5],
PCN mean replayed return) vs the native fixed-time program on the SAME 20
held-out traffic seeds (100-119). Points below the diagonal: RL better on that
seed. p = two-sided Wilcoxon signed-rank test on the paired differences.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import DATA, FIXED, SERIES, fmt_p, plt, save

runs = ["ENVELOPE_r3_seed42", "ENVELOPE_r3_seed43", "ENVELOPE_r3_seed44", "PCN_r3_seed43"]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, kpi, label, scale in ((axes[0], "kpi_total_waiting_vehicle_seconds", "Total waiting incl. backlog (10$^3$ veh·s)", 1000),
                              (axes[1], "kpi_total_co2_incl_backlog_g", "CO$_2$ incl. backlog (kg)", 1000)):
    lim = 0
    for i, run in enumerate(runs):
        df = pd.read_csv(DATA / "comparisons" / f"{run}_vs_fixed_time_paired.csv")
        fixed = df[df.policy.str.contains("fixed")].set_index("seed")[kpi]
        rl = df[~df.policy.str.contains("fixed")].set_index("seed")[kpi]
        fixed, rl = fixed.loc[rl.index] / scale, rl / scale
        p = wilcoxon(rl, fixed).pvalue
        med = 100 * np.median(rl / fixed - 1)
        name = run.replace("ENVELOPE_r3_", "Envelope ").replace("PCN_r3_", "PCN ").replace("seed", "seed ")
        ax.scatter(fixed, rl, s=22, color=SERIES[i], edgecolor="white", linewidth=0.5,
                   label=f"{name}: median {med:+.0f}%, {fmt_p(p)}")
        lim = max(lim, fixed.max(), rl.max())
    ax.plot([0, lim * 1.05], [0, lim * 1.05], color=FIXED, lw=1, ls="--")
    ax.set_xlim(0, lim * 1.05)
    ax.set_ylim(0, lim * 1.05)
    ax.set_xlabel(f"Fixed-time (native): {label}")
    ax.set_ylabel(f"Learned policy: {label}")
    ax.legend(fontsize=6.8, loc="lower right")
axes[0].set_title("Waiting: one point per traffic seed")
axes[1].set_title("CO$_2$: one point per traffic seed")
fig.suptitle("Round 3 at the default preference (Envelope w = [0.5, 0.5]) vs native fixed-time, 20 paired traffic seeds (below diagonal = RL better)", fontsize=10)
fig.tight_layout()
save(fig, "fig09_paired_seeds")
