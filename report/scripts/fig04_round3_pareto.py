"""Fig. 4 - Round 3 policy families (objectives: CO2 + queue, insertion backlog counted).

Envelope: 11 preference weights; PCN: its stored desired returns. Each point is a
mean over 10 held-out traffic seeds (100-109); star = native fixed-time program.
"""
from common import FIXED, SERIES, load_json, model_name, pareto_files, plain_log, plt, pretty, save

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, algo in zip(axes, ("ENVELOPE", "PCN")):
    paths = [p for p in pareto_files("round3") if p.name.startswith(algo)]
    for i, path in enumerate(paths):
        front = load_json(path)
        pts = sorted(front["points"], key=lambda p: p["kpis"]["total_waiting_vehicle_seconds"])
        x = [p["kpis"]["total_waiting_vehicle_seconds"] / 1000 for p in pts]
        y = [p["kpis"]["total_co2_incl_backlog_g"] / 1000 for p in pts]
        ax.plot(x, y, "o", color=SERIES[i], label=pretty(model_name(path)), alpha=0.9,
                markeredgecolor="white", markeredgewidth=0.5)
    fx = front["fixed_time"]["kpis"]
    ax.scatter(fx["total_waiting_vehicle_seconds"] / 1000, fx["total_co2_incl_backlog_g"] / 1000, marker="*",
               s=220, color=FIXED, zorder=5, label="fixed-time (native)")
    ax.axvline(fx["total_waiting_vehicle_seconds"] / 1000, color=FIXED, lw=0.8, ls=":")
    ax.axhline(fx["total_co2_incl_backlog_g"] / 1000, color=FIXED, lw=0.8, ls=":")
    plain_log(ax, "x")
    ax.set_xlabel("Total waiting incl. backlog (10$^3$ veh·s, log)")
    ax.set_title("Envelope MOQ-learning" if algo == "ENVELOPE" else "Pareto-Conditioned Networks")
    ax.legend(loc="upper left")
axes[0].set_ylabel("CO$_2$ incl. backlog (kg)")
fig.suptitle("Round 3: points below-left of the dotted cross dominate fixed-time", fontsize=10)
fig.tight_layout()
save(fig, "fig04_round3_pareto")
