"""Fig. 2 - Waiting, CO2 and throughput are almost collinear (round 3 policies).

Every Envelope/PCN preference point of round 3 plus the fixed-time plan, each a
mean over 10 held-out traffic seeds. Shows that 'waiting vs CO2' is not a real
trade-off on this junction.
"""
import numpy as np

from common import FIXED, SERIES, load_json, pareto_files, plt, save

w, c, a, algo = [], [], [], []
for path in pareto_files("round3"):
    front = load_json(path)
    for p in front["points"]:
        k = p["kpis"]
        w.append(k["total_waiting_vehicle_seconds"] / 1000)
        c.append(k["total_co2_incl_backlog_g"] / 1000)
        a.append(k["arrived_vehicles"])
        algo.append("PCN" if path.name.startswith("PCN") else "Envelope")
fixed = load_json(pareto_files("round3")[0])["fixed_time"]["kpis"]
w, c, a, algo = map(np.asarray, (w, c, a, algo))

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
for ax, y, ylabel, fy in ((axes[0], c, "CO$_2$ incl. backlog (kg)", fixed["total_co2_incl_backlog_g"] / 1000),
                          (axes[1], a, "Vehicles arrived in 900 s", fixed["arrived_vehicles"])):
    for name, color in (("Envelope", SERIES[0]), ("PCN", SERIES[1])):
        m = algo == name
        ax.scatter(w[m], y[m], s=18, color=color, label=f"{name} preference points", alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    ax.scatter(fixed["total_waiting_vehicle_seconds"] / 1000, fy, marker="*", s=180, color=FIXED,
               label="fixed-time (native)", zorder=5)
    r = np.corrcoef(w, y)[0, 1]
    ax.set_title(f"Pearson r = {r:+.3f} (n = {len(w)})")
    ax.set_xlabel("Total waiting incl. backlog (10$^3$ veh·s)")
    ax.set_ylabel(ylabel)
axes[0].legend(loc="lower right")
fig.suptitle("Round 3: efficiency objectives move together - one-dimensional 'front'", fontsize=10)
fig.tight_layout()
save(fig, "fig02_objective_correlation")
