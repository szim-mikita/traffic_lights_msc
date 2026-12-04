"""Shared paths, style and data loaders for the thesis report figures.

All figures use English labels only. Every script reads from ``report/data``
(copied, compact experiment outputs) and writes PNG (300 dpi) + PDF to
``report/figures`` so the folder is self-contained and reproducible:

    python report/scripts/make_all.py
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
DATA = REPORT / "data"
FIG = REPORT / "figures"
TAB = REPORT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FIXED = "#191919"          # fixed-time baseline: neutral ink, star marker
MUTED = "#9c9c9c"          # context marks
TEXT2 = "#666666"
DIVERGING = "RdBu_r"       # blue = better than fixed-time, red = worse, white = parity

# Fixed-time baselines used in the different rounds (10 held-out traffic seeds 100-109).
NATIVE_FIXED_WAIT = 17333.7      # native SUMO program 0 (rounds 3-4 Pareto evaluation)
CATALOGUE_FIXED_WAIT = 18408.0   # same plan restricted to catalogue phases (rounds 5-6)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#666666",
    "axes.grid": True,
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 2,
    "lines.markersize": 6,
})


def save(fig, name: str) -> None:
    """Write ``figures/<name>.png`` and ``figures/<name>.pdf``."""
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def load_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def pareto_files(round_name: str) -> list[Path]:
    return sorted((DATA / "pareto" / f"{round_name}_pareto").glob("*_pareto_front.json"))


def model_name(path: Path) -> str:
    return path.name.replace("_pareto_front.json", "")


def best_point(front: dict, kpi: str = "total_waiting_vehicle_seconds") -> dict:
    return min(front["points"], key=lambda p: p["kpis"][kpi])


def training_curves() -> pd.DataFrame:
    with gzip.open(DATA / "training_curves.csv.gz", "rt") as handle:
        return pd.read_csv(handle)


# Short, consistent names of the experimental rounds (used in every figure legend).
ROUNDS = {
    "R1": "R1 pilot: 30k steps, actuated exploration",
    "R2": "R2 long: 300k steps, no actuated exploration",
    "R2b": "R2b Envelope hyper-parameter sweep (100k)",
    "R3": "R3 insertion backlog counted (300k, 2x64)",
    "R4": "R4 main- vs side-road objectives (300k)",
    "R5A": "R5A + since-green input (300k, 2x64)",
    "R5B": "R5B 1M steps, 2x64 hidden units",
    "R5C": "R5C 1M steps, 2x256 hidden units",
    "R6": "R6 SMDP discount + normalisation + history",
}

_PREFIXES = [
    ("r6_smdp_norm_hist_", "R6"), ("r5_C1M_h256_", "R5C"), ("r5_B1M_h64_", "R5B"), ("r5_A300k_h64_", "R5A"),
    ("r4_2obj_", "R4 2-obj"), ("r4_3obj_", "R4 3-obj"), ("r3_", "R3"), ("long_noact_", "R2"), ("pilot_fixed", "R1"),
]


def pretty(model: str) -> str:
    """Short label such as 'Envelope R5C seed 43' for a run name."""
    algo = "PCN" if model.startswith("PCN") else "Envelope"
    if model.startswith("ENV_"):
        return f"Envelope R2b {model[4:].split('_', 1)[0]}"
    for key, tag in _PREFIXES:
        if key in model:
            seed = model.rsplit("seed", 1)[1] if "seed" in model else ""
            return f"{algo} {tag}" + (f" seed {seed}" if seed else "")
    return model


def plain_log(ax, axis: str = "x", subs=(1, 2, 3, 5)) -> None:
    """Log scale with plain tick labels (20, 30, 50 instead of 2x10^1)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fmt = FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    target.set_major_locator(LogLocator(base=10, subs=subs))
    target.set_major_formatter(fmt)
    target.set_minor_formatter(NullFormatter())


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
