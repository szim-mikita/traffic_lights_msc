"""Fig. 4 - Round 3 policy families relative to the native fixed-time program.

Envelope (11 preference weights per trained model, connected from w_CO2 = 1 to 0)
and PCN (stored target returns). x/y = change of total waiting / CO2 (both incl.
insertion backlog) vs native fixed-time, mean over 10 held-out traffic seeds
(100-109). The fixed-time plan is the origin; the shaded quadrant = better than
fixed-time in both objectives. Right panel zooms into the region around fixed-time.
"""
import numpy as np

from common import FIXED, SERIES, load_json, pareto_files, plt, save


def rel(front):
    fx = front["fixed_time"]["kpis"]
    pts = front["points"]
    if pts[0]["label"].startswith("w="):
        pts = sorted(pts, key=lambda p: -float(p["label"].split("[")[1].split(",")[0]))
    x = np.array([100 * (p["kpis"]["total_waiting_vehicle_seconds"] / fx["total_waiting_vehicle_seconds"] - 1) for p in pts])
    y = np.array([100 * (p["kpis"]["total_co2_incl_backlog_g"] / fx["total_co2_incl_backlog_g"] - 1) for p in pts])
    return x, y


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, zoom in zip(axes, (False, True)):
    for algo, marker, offset in (("ENVELOPE", "o", 0), ("PCN", "s", 3)):
        for i, path in enumerate(p for p in pareto_files("round3") if p.name.startswith(algo)):
            x, y = rel(load_json(path))
            seed = path.name.split("seed")[1].split("_")[0]
            name = "Envelope" if algo == "ENVELOPE" else "PCN"
            ax.plot(x, y, "-", color=SERIES[i + offset], lw=1, alpha=0.6)
            ax.scatter(x, y, s=24, marker=marker, color=SERIES[i + offset], edgecolor="white", linewidth=0.5,
                       zorder=3, label=f"{name} seed {seed} (best {x.min():+.0f}% / {y.min():+.0f}%)")
    lo, hi = ((-25, 30) if zoom else (-30, 270))
    ylo, yhi = ((-10, 20) if zoom else (-15, 140))
    ax.fill_between([lo, 0], ylo, 0, color="#cce3fd", alpha=0.5, lw=0)
    ax.axhline(0, color=FIXED, lw=0.8)
    ax.axvline(0, color=FIXED, lw=0.8)
    ax.scatter(0, 0, marker="*", s=220, color=FIXED, zorder=5, label="fixed-time (native)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("Total waiting vs fixed-time (%)")
    ax.set_ylabel("CO$_2$ vs fixed-time (%)")
axes[0].set_title("All points (Envelope circles, PCN squares)")
axes[1].set_title("Zoom around fixed-time (shaded = better in both)")
axes[0].legend(fontsize=6.6, loc="upper left")
axes[1].annotate("w$_{CO_2}$ = 0 (queue only)", xy=(-16, -4.4), xytext=(-22, 10), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
axes[1].annotate("w$_{CO_2}$ rising", xy=(20, 10), xytext=(5, 15), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
fig.suptitle("Round 3: Envelope seeds 42 and 43 beat fixed-time at queue-weighted preferences; PCN does not",
             fontsize=10)
fig.tight_layout()
save(fig, "fig04_round3_pareto")
