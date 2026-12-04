"""Fig. 1 - Why the original reward was wrong (reward aggregation bias).

Numbers were measured with SUMO on one traffic seed (seed 1, 900 s) with
``tools/sanity_check_reward.py`` on branch ``fix/morl-reward-and-evaluation``
before and after the reward-aggregation fix (see docs/methodology). They are
measurements, entered here as constants because the check is not a saved run.
"""
from common import FIXED, SERIES, plt, save

policies = ["always switch", "never switch", "fixed-time"]
old_return = [234.5, 363.2, 258.2]     # -(queue return), per-action average (old)
sumo_queue = [27.1, 20.2, 14.4]        # mean halted vehicles measured in SUMO
new_return = [2336.6, 1570.7, 644.6]   # -(queue return), per-second sum (fixed)
colors = [SERIES[1], SERIES[6], FIXED]

fig, axes = plt.subplots(1, 3, figsize=(9, 3.0), sharex=True)
panels = [
    (old_return, "Old reward: per-action average\n(cost, lower = ranked better)"),
    (sumo_queue, "SUMO ground truth\nmean queue (vehicles)"),
    (new_return, "Corrected reward: per-second sum\n(cost, lower = better)"),
]
for ax, (values, title) in zip(axes, panels):
    bars = ax.bar(policies, values, color=colors, width=0.6)
    best = min(range(3), key=lambda i: values[i])
    bars[best].set_edgecolor("black")
    bars[best].set_linewidth(1.8)
    ax.set_title(title)
    ax.tick_params(axis="x", labelsize=8, rotation=15)
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(values):
        ax.annotate(f"{v:,.0f}" if v > 100 else f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=7.5,
                    xytext=(0, 2), textcoords="offset points")
fig.suptitle("Queue objective on one traffic seed: the old reward ranked 'always switch' best "
             "(outlined bar = ranked best)", fontsize=9.5)
fig.tight_layout()
save(fig, "fig01_reward_bias")
