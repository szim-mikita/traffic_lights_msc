"""Fig. 4b - Every trained Envelope model of every Pareto-evaluated round at every
preference, relative to fixed-time (NEW, heat map).

Rows = trained models (round + training seed), columns = preference weight on CO2
(w_CO2 = 1 - w_queue). Cell = change of total waiting incl. insertion backlog vs
the fixed-time plan of the same evaluation (native program for R3, catalogue-phase
plan for R5/R6), mean over 10 held-out traffic seeds. Blue = better than
fixed-time, red = worse; colours saturate at -40 % / +150 %, the number gives the
exact value. Waiting and CO2 are almost collinear here (Fig. 2, r = 0.99), so the
CO2 map looks the same; it is written as fig04c. PCN has no weight grid (its
points are target returns) and is shown in Fig. 4.
"""
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from common import DIVERGING, load_json, pareto_files, plt, pretty, save

ROWS = [("round3", "ENVELOPE_r3"), ("round5", "ENVELOPE_r5_A"), ("round5", "ENVELOPE_r5_B"),
        ("round5", "ENVELOPE_r5_C"), ("round6", "ENVELOPE_r6")]
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]


def weight(p):
    return round(float(p["label"].split("[")[1].split(",")[0]), 1)


def build(kpi):
    labels, grid = [], []
    for folder, prefix in ROWS:
        for path in pareto_files(folder):
            if not path.name.startswith(prefix):
                continue
            front = load_json(path)
            ref = front["fixed_time"]["kpis"][kpi]
            row = {weight(p): 100 * (p["kpis"][kpi] / ref - 1) for p in front["points"]}
            grid.append([row.get(w, np.nan) for w in WEIGHTS])
            base = "native" if folder == "round3" else "catalogue"
            labels.append(f"{pretty(path.name.replace('_pareto_front.json', ''))}  [{base}]")
    return labels, np.array(grid)


for kpi, name, title in (("total_waiting_vehicle_seconds", "fig04b_pareto_all_rounds", "total waiting"),
                         ("total_co2_incl_backlog_g", "fig04c_pareto_all_rounds_co2", "CO$_2$")):
    labels, grid = build(kpi)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(labels) + 1.8))
    norm = TwoSlopeNorm(vcenter=0, vmin=-40, vmax=150)
    im = ax.imshow(np.clip(grid, -40, 150), cmap=DIVERGING, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7,
                color="white" if v > 90 or v < -30 else "#191919")
    ax.set_xticks(range(len(WEIGHTS)), [f"{w:.1f}" for w in WEIGHTS])
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Preference weight on CO$_2$  (w$_{CO_2}$ = 1 - w$_{queue}$;  0 = queue only)")
    ax.grid(False)
    # separators between rounds
    prev = None
    for i, lab in enumerate(labels):
        rnd = lab.split()[1]
        if prev is not None and rnd[:2] != prev[:2] or (prev and rnd != prev and rnd.startswith("R5")):
            ax.axhline(i - 0.5, color="white", lw=3)
        prev = rnd
    cbar = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9)
    cbar.set_label(f"Change in {title} vs fixed-time (%)")
    n_better = int((grid < 0).sum())
    ax.set_title(f"Change in {title} vs fixed-time for every trained Envelope model and preference "
                 f"(blue = better; {n_better} of {np.isfinite(grid).sum()} cells)", fontsize=9.5)
    fig.tight_layout()
    save(fig, name)
