"""Fig. 13 - Signal-group diagram (phase-change diagram over time) (NEW).

Classic traffic-engineering signal plan for junction R3C2_C on traffic seed 100:
one row per signal group (approach + movement), time on the x axis. A thick green
bar = protected green (SUMO 'G'), a thick light-green bar = permissive green
('g', must yield), amber = yellow ('y'), orange = red-amber ('u'), a thin red line
= red ('r'). Three controllers are shown one above the other on the same time axis:
the native fixed-time program, the round-3 Envelope (seed 43, w = [0.5, 0.5]) and
the round-3 PCN (seed 43).

Signal groups are taken from the SUMO link indices of R3C2_C
(sumo_files/AI_agens_konyvtar/mega_catalogue_final.net.xml); lanes of one movement
always share a state, so the first link index of each group is plotted. Group names
(W-T, N-L, ...) are the same as in fig14_junction_topology.

Also writes fig13_signal_group_diagram_full (the whole 900 s episode).
"""
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from common import DATA, load_json, plt, save

# (label, link index) - main road first, then side road
GROUPS = [
    ("W-T: W main, through", 12),
    ("W-R: W main, right", 11),
    ("E-T: E main, through", 4),
    ("E-R: E main, right", 3),
    ("N-T: N side, through", 1),
    ("N-R: N side, right", 0),
    ("N-L: N side, left", 2),
    ("S-T: S side, through", 9),
    ("S-R: S side, right", 8),
    ("S-L: S side, left", 10),
]
COLOURS = {
    "G": "#008a17",   # protected green
    "g": "#7fd48b",   # permissive green
    "y": "#f2a600",   # yellow
    "u": "#f47230",   # red-amber
    "r": "#ec4647",   # red
    "s": "#ec4647",
    "o": "#9c9c9c",
    "O": "#9c9c9c",
}

env = load_json(DATA / "traces" / "ENVELOPE_r3_seed43_vs_fixed_time_state_trace.json")["states"]
pcn = load_json(DATA / "traces" / "PCN_r3_seed43_vs_fixed_time_state_trace.json")["states"]
CONTROLLERS = [
    ("Fixed-time (native SUMO program)", next(v for k, v in env.items() if "fixed" in k.lower())),
    ("Envelope R3 seed 43, w = [0.5, 0.5]", env["ENVELOPE"]),
    ("PCN R3 seed 43", pcn["PCN"]),
]


def runs(trace, idx, t_max):
    """Contiguous (start, length, char) runs of one signal group."""
    out, start, cur = [], 0, None
    for s in trace:
        t = s["time"]
        if t >= t_max:
            break
        c = s["state"][idx] if idx < len(s["state"]) else "r"
        if c != cur:
            if cur is not None:
                out.append((start, t - start, cur))
            start, cur = t, c
    out.append((start, t_max - start, cur))
    return out


def phase_changes(trace, t_max):
    """Number of green-to-green phase changes (entries into a transition)."""
    n, prev = 0, None
    for s in trace:
        if s["time"] >= t_max:
            break
        if s["kind"] == "transition" and prev != "transition":
            n += 1
        prev = s["kind"]
    return n


def draw(t_max, name, width):
    fig, axes = plt.subplots(len(CONTROLLERS), 1, figsize=(width, 8.2), sharex=True)
    for ax, (title, trace) in zip(axes, CONTROLLERS):
        for y, (_, idx) in enumerate(GROUPS):
            for start, length, c in runs(trace, idx, t_max):
                if c in "rs":
                    ax.broken_barh([(start, length)], (y - 0.06, 0.12), facecolors=COLOURS["r"], linewidth=0)
                else:
                    ax.broken_barh([(start, length)], (y - 0.34, 0.68), facecolors=COLOURS.get(c, "#666666"),
                                   edgecolor="white", linewidth=0.4)
        ax.axhline(3.5, color="#666666", linewidth=0.6, linestyle=(0, (2, 2)))
        ax.set_yticks(range(len(GROUPS)), [g[0] for g in GROUPS], fontsize=7.5)
        ax.set_ylim(len(GROUPS) - 0.5, -0.5)
        ax.set_xlim(0, t_max)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{title}: {phase_changes(trace, t_max)} phase changes in {t_max} s", loc="left", fontsize=9)
    axes[-1].set_xlabel("Simulation time (s), traffic seed 100")
    handles = [
        Patch(color=COLOURS["G"], label="green (protected)"),
        Patch(color=COLOURS["g"], label="green (permissive, yields)"),
        Patch(color=COLOURS["y"], label="yellow"),
        Patch(color=COLOURS["u"], label="red-amber"),
        Line2D([], [], color=COLOURS["r"], linewidth=2, label="red"),
    ]
    fig.legend(handles=handles, ncol=5, loc="lower center", frameon=False)
    fig.suptitle("Signal-group diagram of junction R3C2_C: when each movement gets green", x=0.02, ha="left",
                 fontsize=10.5)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.92, bottom=0.10, hspace=0.38)
    save(fig, name)


draw(300, "fig13_signal_group_diagram", 10)
draw(900, "fig13_signal_group_diagram_full", 16)
