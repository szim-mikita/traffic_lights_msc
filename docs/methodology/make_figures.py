"""Build the figures of the methodology report from saved run outputs.

Run from the repository root after the evaluation tools have written their
outputs under runs/. Numbers of the reward-bias figure were measured with
tools/sanity_check_reward.py (seed 1, 900 s) before and after the fix.
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# 1) Reward bias: what the old per-action averaged return said vs. SUMO.
policies = ["always switch", "never switch", "fixed-time"]
old_queue_return = [-234.5, -363.2, -258.2]      # normalized_average, seed 1
true_queue = [27.1, 20.2, 14.4]                    # mean halted vehicles
new_queue_return = [-2336.6, -1570.7, -644.6]     # scaled_sum, seed 1
colors = ["#bf3989", "#8250df", "#1f6feb"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, values, title in (
    (axes[0], [-v for v in old_queue_return], "Old return (per-action average)\n−queue return, lower = 'better'"),
    (axes[1], true_queue, "SUMO measurement\nmean halted vehicles"),
    (axes[2], [-v for v in new_queue_return], "New return (per-second sum)\n−queue return, lower = better"),
):
    ax.bar(policies, values, color=colors)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    best = int(np.argmin(values))
    ax.get_children()[best].set_edgecolor("black")
    ax.get_children()[best].set_linewidth(2)
fig.suptitle("Queue objective, one traffic seed: the old return ranked 'always switch' best", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "reward_bias.png", dpi=200)
plt.close(fig)

# 2) Objective correlation from the round-3 evaluation (69 policy points).
waits, co2s, arrived = [], [], []
for path in sorted((ROOT / "runs" / "round3_pareto").glob("*_pareto_front.json")):
    data = json.loads(path.read_text())
    for point in data["points"] + [{"kpis": data["fixed_time"]["kpis"]}]:
        k = point["kpis"]
        waits.append(k["total_waiting_vehicle_seconds"])
        co2s.append(k["total_co2_incl_backlog_g"] / 1000)
        arrived.append(k["arrived_vehicles"])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].scatter(waits, co2s, s=12, color="#1f6feb")
axes[0].set_xlabel("Total waiting (vehicle·s)")
axes[0].set_ylabel("CO2 (kg)")
axes[0].set_title(f"r = {np.corrcoef(waits, co2s)[0, 1]:.3f}", fontsize=9)
axes[1].scatter(waits, arrived, s=12, color="#2da44e")
axes[1].set_xlabel("Total waiting (vehicle·s)")
axes[1].set_ylabel("Vehicles through")
axes[1].set_title(f"r = {np.corrcoef(waits, arrived)[0, 1]:.3f}", fontsize=9)
for ax in axes:
    ax.grid(alpha=0.3)
fig.suptitle("Round 3: waiting, CO2 and throughput move together (69 policies, 10 seeds each)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "objective_correlation.png", dpi=200)
plt.close(fig)

# 3) Fixed-time front with catalogue phases (main vs side road).
baseline = json.loads((ROOT / "runs" / "fixed_split_baseline.json").read_text())
plans = baseline["all_plans"]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
xs = [p["kpis"]["main_waiting_vehicle_seconds"] for p in plans]
ys = [p["kpis"]["side_max_wait_s"] for p in plans]
front = [p for p in plans if p["non_dominated"]]
ax.scatter(xs, ys, s=14, color="#9aa5b1", label="all 35 plans")
front.sort(key=lambda p: p["kpis"]["main_waiting_vehicle_seconds"])
ax.plot([p["kpis"]["main_waiting_vehicle_seconds"] for p in front],
        [p["kpis"]["side_max_wait_s"] for p in front], "s-", color="#d1242f", ms=4,
        label="non-dominated plans")
native = next(p for p in plans if p["main_green_s"] == 42 and p["side_green_s"] == 41)
ax.scatter(native["kpis"]["main_waiting_vehicle_seconds"], native["kpis"]["side_max_wait_s"],
           marker="*", s=250, color="#d1242f", zorder=5, label="native split 42/41 s")
ax.set_xscale("log")
ax.set_xlabel("Main-road waiting (vehicle·s, log scale)")
ax.set_ylabel("Longest side-road wait (s)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)
ax.set_title("Fixed-time plans with catalogue phases (10 seeds)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fixed_time_front.png", dpi=200)
plt.close(fig)

# 4) Copy the evaluation figures produced by the tools.
for source, name in (
    ("runs/round3_pareto/round3_all_fronts.png", "round3_fronts.png"),
    ("runs/round4_pareto/round4_vs_catalogue_fixed.png", "round4_fronts.png"),
    ("runs/traffic_states/traffic_states.png", "traffic_states.png"),
):
    shutil.copy(ROOT / source, OUT / name)
print("figures written to", OUT)

# 5) Seed spread: best point per training seed in rounds 3, 5 and 6.
SMDP = ROOT.parent / "traffic_lights_msc_smdp"
groups = {
    "Round 3\n(co2+queue, backlog)": sorted((ROOT / "runs" / "round3_pareto").glob("ENVELOPE_r3_*_pareto_front.json")),
    "Round 5\n(+since-green)": sorted((ROOT / "runs" / "round5_pareto").glob("ENVELOPE_r5_A300k*_pareto_front.json")),
    "Round 6\n(+SMDP, norm,\nhistory, explore)": sorted((SMDP / "runs" / "round6_pareto").glob("*_pareto_front.json")),
}
if all(groups.values()):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for index, (label, paths) in enumerate(groups.items()):
        bests = []
        for path in paths:
            data = json.loads(path.read_text())
            bests.append(min(p["kpis"]["total_waiting_vehicle_seconds"] for p in data["points"]))
        ax.scatter([index] * len(bests), bests, color="#1f6feb", zorder=3)
        ax.plot([index - 0.25, index + 0.25], [np.mean(bests)] * 2, color="black")
    ax.axhline(17334, color="#d1242f", linestyle=":", label="native fixed-time (round-3 baseline)")
    ax.axhline(18408, color="#d1242f", linestyle="--", label="fixed-time, catalogue phases")
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_yscale("log")
    ax.set_ylabel("Best total waiting per training seed (veh·s, log)")
    ax.set_title("Training-seed spread: one dot per trained model, bar = mean", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "seed_spread.png", dpi=200)
    plt.close(fig)
