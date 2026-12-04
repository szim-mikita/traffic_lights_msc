"""Fig. 10 - Sensitivity to the preference weight (NEW).

KPIs of single Envelope models as a function of the CO2 weight w_co2
(w_queue = 1 - w_co2). Shows that the 'policy family' is not smooth: neighbouring
weights can switch between a good cyclic policy and a stuck one.
"""
from common import FIXED, SERIES, load_json, model_name, pareto_files, plain_log, plt, pretty, save

models = [p for p in pareto_files("round3") if p.name.startswith("ENVELOPE")]
models += [p for p in pareto_files("round5") if "C1M" in p.name]
models += [p for p in pareto_files("round6") if "seed46" in p.name or "seed42" in p.name]
kpis = [("total_waiting_vehicle_seconds", "Total waiting (10$^3$ veh·s, log)", 1000, True),
        ("total_co2_incl_backlog_g", "CO$_2$ incl. backlog (kg, log)", 1000, True),
        ("arrived_vehicles", "Vehicles arrived in 900 s", 1, False)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for i, path in enumerate(models):
    front = load_json(path)
    pts = sorted(front["points"], key=lambda p: float(p["label"].split("[")[1].split(",")[0]))
    w = [float(p["label"].split("[")[1].split(",")[0]) for p in pts]
    for ax, (k, label, scale, log) in zip(axes, kpis):
        ax.plot(w, [p["kpis"][k] / scale for p in pts], "o-", ms=3.5, lw=1.4, color=SERIES[i],
                label=pretty(model_name(path)))
for ax, (k, label, scale, log) in zip(axes, kpis):
    for rnd, ls, name in (("round3", ":", "fixed-time (native)"), ("round5", "--", "fixed-time (catalogue)")):
        ft = load_json(pareto_files(rnd)[0])["fixed_time"]["kpis"][k] / scale
        ax.axhline(ft, color=FIXED, ls=ls, lw=1, label=name)
    if log:
        plain_log(ax, "y")
    ax.set_xlabel("Preference weight on CO$_2$ ($w_{CO_2}$ = 1 - $w_{queue}$)")
    ax.set_ylabel(label)
axes[0].legend(fontsize=6.8, loc="upper left")
fig.suptitle("One trained Envelope model per line, evaluated at 11 preferences (10 traffic seeds each)", fontsize=10)
fig.tight_layout()
save(fig, "fig10_weight_sensitivity")
