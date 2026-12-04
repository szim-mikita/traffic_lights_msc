"""Fig. 7 - Learning curves: stable learning vs. catastrophic collapse (NEW).

Per-episode SUMO KPIs logged during training (runs/live/*.jsonl, condensed to
data/training_curves.csv.gz). Training episodes use random demand and
epsilon-greedy exploration, so values are higher than greedy evaluation; the
fixed-time line is an indicative level, not a matched comparison.
Curves = rolling median over 50 episodes.
"""
from common import CATALOGUE_FIXED_WAIT, FIXED, SERIES, plain_log, plt, save, training_curves

df = training_curves()
groups = [
    ("Round 3 (300k steps, 64 units)", "ENVELOPE_r3_seed"),
    ("Round 5 (1M steps, 64 units)", "ENVELOPE_r5_B1M_h64_seed"),
    ("Round 5 (1M steps, 256 units)", "ENVELOPE_r5_C1M_h256_seed"),
    ("Round 6 (SMDP + normalisation + history)", "ENVELOPE_r6_smdp_norm_hist_seed"),
]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharey=True)
for ax, (title, prefix) in zip(axes.flat, groups):
    runs = sorted(r for r in df.run.unique() if r.startswith(prefix))
    for i, run in enumerate(runs):
        d = df[df.run == run].sort_values("global_step")
        y = d.total_waiting_vehicle_seconds.rolling(50, min_periods=10).median() / 1000
        ax.plot(d.global_step / 1000, y, color=SERIES[i], lw=1.6, label=f"seed {run.rsplit('seed', 1)[1]}")
    ax.axhline(CATALOGUE_FIXED_WAIT / 1000, color=FIXED, ls="--", lw=1, label="fixed-time level (eval.)")
    plain_log(ax, "y")
    ax.set_title(title)
    ax.set_xlabel("Environment steps (10$^3$)")
    ax.set_ylim(15, 900)
    ax.legend(ncol=3, fontsize=7, loc="upper right")
for ax in axes[:, 0]:
    ax.set_ylabel("Waiting per training episode\n(10$^3$ veh·s, rolling median, log)")
fig.suptitle("Training stability: several seeds learn, then collapse into a 'stuck phase' policy", fontsize=10)
fig.tight_layout()
save(fig, "fig07_learning_curves")
