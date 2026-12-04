"""Fig. 4b - Policy families of every Pareto-evaluated round (R3, R5A-C, R6) (NEW).

Waiting vs CO2 (both incl. insertion backlog), every evaluated preference of every
trained model, mean over 10 held-out traffic seeds (100-109). Star = fixed-time of
that evaluation (native program for R3, catalogue-phase plan for R5/R6). Points
below-left of the dotted cross dominate fixed-time. R4 uses different objectives
and is shown in Fig. 5.
"""
from common import FIXED, ROUNDS, SERIES, load_json, pareto_files, plain_log, plt, save

panels = [
    ("R3", "Envelope", "round3", "ENVELOPE_r3", "native"),
    ("R3", "PCN", "round3", "PCN_r3", "native"),
    ("R5A", "Envelope", "round5", "ENVELOPE_r5_A", "catalogue phases"),
    ("R5B", "Envelope", "round5", "ENVELOPE_r5_B", "catalogue phases"),
    ("R5C", "Envelope", "round5", "ENVELOPE_r5_C", "catalogue phases"),
    ("R6", "Envelope", "round6", "ENVELOPE_r6", "catalogue phases"),
]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
for ax, (rnd, algo, folder, prefix, base) in zip(axes.flat, panels):
    paths = [p for p in pareto_files(folder) if p.name.startswith(prefix)]
    for i, path in enumerate(paths):
        front = load_json(path)
        ax.scatter([p["kpis"]["total_waiting_vehicle_seconds"] / 1000 for p in front["points"]],
                   [p["kpis"]["total_co2_incl_backlog_g"] / 1000 for p in front["points"]],
                   s=20, color=SERIES[i], edgecolor="white", linewidth=0.5,
                   label=f"seed {path.name.split('seed')[1].split('_')[0]}")
    fx = front["fixed_time"]["kpis"]
    x0, y0 = fx["total_waiting_vehicle_seconds"] / 1000, fx["total_co2_incl_backlog_g"] / 1000
    ax.scatter(x0, y0, marker="*", s=200, color=FIXED, zorder=5, label=f"fixed-time ({base})")
    ax.axvline(x0, color=FIXED, lw=0.8, ls=":")
    ax.axhline(y0, color=FIXED, lw=0.8, ls=":")
    plain_log(ax, "x", subs=(1, 2, 5))
    plain_log(ax, "y", subs=(1, 2, 5))
    ax.set_title(f"{ROUNDS[rnd]}\n{algo}", fontsize=9)
    ax.legend(fontsize=6.8, loc="upper left")
for ax in axes[1]:
    ax.set_xlabel("Total waiting incl. backlog (10$^3$ veh·s, log)")
for ax in axes[:, 0]:
    ax.set_ylabel("CO$_2$ incl. backlog (kg, log)")
fig.suptitle("Policy families of all Pareto-evaluated rounds (each point = one preference, 10 traffic seeds)", fontsize=11)
fig.tight_layout()
save(fig, "fig04b_pareto_all_rounds")
