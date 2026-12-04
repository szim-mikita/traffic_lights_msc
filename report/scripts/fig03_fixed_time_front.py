"""Fig. 3 - Fixed-time plans built from catalogue phases: main vs side road trade-off.

35 two-phase fixed-time plans (main green 10-90 s x side green 10-55 s) using only
the phases and intergreens available to the agent; 10 traffic seeds each.
"""
from common import DATA, FIXED, MUTED, SERIES, load_json, plain_log, plt, save

plans = load_json(DATA / "fixed_split_baseline.json")["all_plans"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axes[0]
ax.scatter([p["kpis"]["main_waiting_vehicle_seconds"] for p in plans],
           [p["kpis"]["side_max_wait_s"] for p in plans], s=16, color=MUTED, label="all 35 plans")
front = sorted((p for p in plans if p["non_dominated"]), key=lambda p: p["kpis"]["main_waiting_vehicle_seconds"])
ax.plot([p["kpis"]["main_waiting_vehicle_seconds"] for p in front],
        [p["kpis"]["side_max_wait_s"] for p in front], "o-", color=SERIES[0], ms=4,
        label="non-dominated plans")
native = next(p for p in plans if p["main_green_s"] == 42 and p["side_green_s"] == 41)
ax.scatter(native["kpis"]["main_waiting_vehicle_seconds"], native["kpis"]["side_max_wait_s"], marker="*",
           s=200, color=FIXED, zorder=5, label="native split 42/41 s")
plain_log(ax, "x", subs=(1, 3))
ax.set_xlabel("Main-road waiting (veh·s, log)")
ax.set_ylabel("Longest side-road wait (s)")
ax.set_title("Objective space: a genuine trade-off")
ax.legend(loc="upper right")

ax = axes[1]
mains = sorted({p["main_green_s"] for p in plans})
sides = sorted({p["side_green_s"] for p in plans})
import numpy as np  # noqa: E402
grid = np.full((len(sides), len(mains)), np.nan)
for p in plans:
    grid[sides.index(p["side_green_s"]), mains.index(p["main_green_s"])] = p["kpis"]["total_co2_incl_backlog_g"] / 1000
im = ax.imshow(grid, origin="lower", cmap="Blues", aspect="auto")
ax.set_xticks(range(len(mains)), mains)
ax.set_yticks(range(len(sides)), sides)
ax.set_xlabel("Main-road green (s)")
ax.set_ylabel("Side-road green (s)")
ax.set_title("CO$_2$ incl. backlog (kg) per plan")
ax.grid(False)
for (i, j), v in np.ndenumerate(grid):
    if not np.isnan(v):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                color="white" if (v - np.nanmin(grid)) / (np.nanmax(grid) - np.nanmin(grid)) > 0.5 else "#191919")
fig.colorbar(im, ax=ax, shrink=0.85)
fig.tight_layout()
save(fig, "fig03_fixed_time_front")
