"""Fig. 5 - Round 4 (main-road waiting vs longest side-road wait) against the fixed-time front.

Envelope with 2 objectives (main_waiting, side_max_wait) and 3 objectives (+CO2),
3 training seeds each; fixed-time front from catalogue-phase plans (Fig. 3).
"""
from common import DATA, FIXED, SERIES, load_json, pareto_files, plain_log, plt, save

plans = load_json(DATA / "fixed_split_baseline.json")["all_plans"]
front = sorted((p for p in plans if p["non_dominated"]), key=lambda p: p["kpis"]["main_waiting_vehicle_seconds"])
native = next(p for p in plans if p["main_green_s"] == 42 and p["side_green_s"] == 41)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot([p["kpis"]["main_waiting_vehicle_seconds"] for p in front],
        [p["kpis"]["side_max_wait_s"] for p in front], "-", color=FIXED, lw=1.2,
        label="fixed-time front (catalogue phases)")
for label, prefix, color, marker in (("Envelope 2 objectives", "ENVELOPE_r4_2obj", SERIES[0], "o"),
                                     ("Envelope 3 objectives (+CO$_2$)", "ENVELOPE_r4_3obj", SERIES[1], "s")):
    xs, ys = [], []
    for path in pareto_files("round4"):
        if path.name.startswith(prefix):
            for p in load_json(path)["points"]:
                xs.append(p["kpis"]["main_waiting_vehicle_seconds"])
                ys.append(p["kpis"]["side_max_wait_s"])
    ax.scatter(xs, ys, s=22, color=color, marker=marker, label=f"{label} (3 seeds, all weights)",
               edgecolor="white", linewidth=0.5, alpha=0.9)
ax.scatter(native["kpis"]["main_waiting_vehicle_seconds"], native["kpis"]["side_max_wait_s"], marker="*",
           s=220, color=FIXED, zorder=5, label="fixed-time 42/41 s")
plain_log(ax, "x", subs=(1, 3))
ax.set_xlabel("Main-road waiting incl. backlog (veh·s, log)")
ax.set_ylabel("Longest side-road wait (s)")
ax.set_title("Round 4: the learned policies collapse to the two extremes")
ax.legend(loc="lower left", fontsize=7.5)
fig.tight_layout()
save(fig, "fig05_round4_main_side")
