"""Fig. 6 - Where does the adaptive controller pay off? Demand-grid heat maps.

16 constant-demand traffic states (main-road x side-road flow per lane), 5 traffic
seeds each. Cell = relative change of the RL policy vs the fixed-time plan
(catalogue phases, 42/41 s): blue = better than fixed-time, red = worse.
Round-3 model evaluated twice on disjoint seed sets (100-104 and 200-204) as a
replication check. Writes one figure for waiting and one for CO2.
"""
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from common import DATA, DIVERGING, load_json, plt, save

FIXED_KEY = "Fixed-time (catalogue phases, 42/41 s)"
PANELS = [
    ("grid_round3_seeds100-104.json", "ENVELOPE_r3_seed43 w=[0.0, 1.0]", "R3 Envelope seed 43\n(traffic seeds 100-104)"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r3_seed43 w=[0.0, 1.0]", "R3 Envelope seed 43\n(replication, seeds 200-204)"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r5_C1M_h256_seed43 w=[0.1, 0.9]", "R5C (1M, 2x256) seed 43\n(seeds 200-204)"),
    ("grid_round5_seeds200-204.json", "ENVELOPE_r5_C1M_h256_seed42 w=[0.0, 1.0]", "R5C (1M, 2x256) seed 42\n(seeds 200-204)"),
]


def relative_grid(grid: dict, model: str, kpi: str) -> np.ndarray:
    mains, sides = grid["main_flows"], grid["side_flows"]
    out = np.zeros((len(sides), len(mains)))
    for i, s in enumerate(sides):
        for j, m in enumerate(mains):
            cell = grid["cells"][f"{m}/{s}"]
            out[i, j] = 100 * (cell[model][kpi] / cell[FIXED_KEY][kpi] - 1)
    return out


for kpi, label, name in (("total_waiting_vehicle_seconds", "total waiting", "fig06_traffic_states_waiting"),
                         ("total_co2_incl_backlog_g", "CO$_2$ incl. backlog", "fig06b_traffic_states_co2")):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    norm = TwoSlopeNorm(vcenter=0, vmin=-80, vmax=80)
    for ax, (file, model, title) in zip(axes, PANELS):
        grid = load_json(DATA / "traffic_states" / file)
        rel = relative_grid(grid, model, kpi)
        im = ax.imshow(np.clip(rel, -80, 80), origin="lower", cmap=DIVERGING, norm=norm)
        ax.set_xticks(range(4), grid["main_flows"])
        ax.set_yticks(range(4), grid["side_flows"])
        ax.set_xlabel("Main-road flow (veh/h/lane)")
        ax.grid(False)
        ax.set_title(f"{title}\nbetter in {int((rel < 0).sum())}/16 states", fontsize=8.5)
        for (i, j), v in np.ndenumerate(rel):
            ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 45 else "#191919")
    axes[0].set_ylabel("Side-road flow (veh/h/lane)")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cbar.set_label(f"Change in {label} vs fixed-time (%)")
    fig.suptitle(f"Relative {label} of the learned controller vs fixed-time across demand states "
                 "(blue = RL better)", fontsize=10)
    save(fig, name)
