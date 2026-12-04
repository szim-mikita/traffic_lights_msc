"""Fig. 11 - Gain of the learned controller vs demand imbalance and load (NEW).

Same demand-grid data as Fig. 6, re-plotted against the side-road share of the
total demand. The fixed 42/41 s plan is tuned for a roughly balanced split;
the RL controller gains most where demand is unbalanced.
"""
import numpy as np

from common import DATA, FIXED, SERIES, load_json, plt, save

FIXED_KEY = "Fixed-time (catalogue phases, 42/41 s)"
series = [
    ("grid_round3_seeds100-104.json", "ENVELOPE_r3_seed43 w=[0.0, 1.0]", "R3 Envelope seed 43 (seeds 100-104)", "o"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r3_seed43 w=[0.0, 1.0]", "R3 Envelope seed 43 (seeds 200-204)", "D"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r5_C1M_h256_seed43 w=[0.1, 0.9]", "R5C (1M, 2x256) seed 43", "s"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r5_C1M_h256_seed42 w=[0.0, 1.0]", "R5C (1M, 2x256) seed 42", "^"),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for i, (file, model, label, marker) in enumerate(series):
    grid = load_json(DATA / "traffic_states" / file)
    share, load, rel = [], [], []
    for key, cell in grid["cells"].items():
        m, s = map(int, key.split("/"))
        # 3 main-road lanes per direction vs 1 side-road lane per approach (per-lane flows)
        share.append(s / (m + s))
        load.append(cell[FIXED_KEY]["throughput_veh_per_h"])
        rel.append(100 * (cell[model]["total_waiting_vehicle_seconds"]
                          / cell[FIXED_KEY]["total_waiting_vehicle_seconds"] - 1))
    share, load, rel = map(np.asarray, (share, load, rel))
    axes[0].scatter(share, rel, s=30, marker=marker, color=SERIES[i], label=label, edgecolor="white", linewidth=0.5)
    axes[1].scatter(load, rel, s=30, marker=marker, color=SERIES[i], label=label, edgecolor="white", linewidth=0.5)
for ax in axes:
    ax.axhline(0, color=FIXED, lw=1, ls="--")
    ax.axhspan(-100, 0, color="#cce3fd", alpha=0.35, lw=0)
    ax.set_ylim(-80, 110)
axes[0].set_xlabel("Side-road share of per-lane demand  s / (m + s)")
axes[1].set_xlabel("Served demand under fixed-time (veh/h)")
axes[0].set_ylabel("Waiting change vs fixed-time (%)")
axes[0].set_title("Gains concentrate at unbalanced demand")
axes[1].set_title("Losses at light load, mixed at saturation")
axes[0].legend(fontsize=7)
fig.tight_layout()
save(fig, "fig11_demand_imbalance")
