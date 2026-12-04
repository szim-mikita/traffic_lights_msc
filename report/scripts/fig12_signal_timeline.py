"""Fig. 12 - What the controllers actually do: signal-state timelines (NEW).

Per-second signal state on traffic seed 100 (first 600 s) for the native
fixed-time program, the round-3 Envelope (seed 43, w = [0.5, 0.5]) and the
round-3 PCN (seed 43). Each colour is one green state (SUMO state string in the
legend); grey = intergreen (yellow / all-red) transition. Note: the native program
uses its own state strings; its two greens correspond to the catalogue main-road
(rrrGGGGrrrrGGGG) and side-road (GGgrrrrrGGgrrrr) greens used by the agent.
"""
from collections import Counter

from matplotlib.patches import Patch

from common import DATA, SERIES, load_json, plt, save

T_MAX = 600
env = load_json(DATA / "traces" / "ENVELOPE_r3_seed43_vs_fixed_time_state_trace.json")["states"]
pcn = load_json(DATA / "traces" / "PCN_r3_seed43_vs_fixed_time_state_trace.json")["states"]
rows = [
    ("Fixed-time (native)", next(v for k, v in env.items() if "fixed" in k.lower())),
    ("Envelope R3 seed 43", env["ENVELOPE"]),
    ("PCN R3 seed 43", pcn["PCN"]),
]
greens = Counter(s["state"] for _, tr in rows for s in tr if s["kind"] != "transition" and s["time"] < T_MAX)
palette = {state: SERIES[i % len(SERIES)] for i, (state, _) in enumerate(greens.most_common(len(SERIES)))}


def segments(trace):
    segs, start, cur = [], 0, None
    for s in trace:
        if s["time"] >= T_MAX:
            break
        key = "transition" if s["kind"] == "transition" else s["state"]
        if key != cur:
            if cur is not None:
                segs.append((start, s["time"] - start, cur))
            start, cur = s["time"], key
    segs.append((start, T_MAX - start, cur))
    return segs


fig, ax = plt.subplots(figsize=(10, 3.2))
for y, (label, trace) in enumerate(rows):
    segs = segments(trace)
    for start, width, key in segs:
        ax.broken_barh([(start, width)], (y - 0.35, 0.7), facecolors="#c8c8c8" if key == "transition"
                       else palette.get(key, "#666666"), edgecolor="white", linewidth=0.3)
    switches = sum(1 for _, _, k in segs if k == "transition")
    ax.text(T_MAX + 5, y, f"{switches} phase changes", va="center", fontsize=7.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlim(0, T_MAX)
ax.invert_yaxis()
ax.set_xlabel("Simulation time (s), traffic seed 100")
ax.grid(False)
handles = [Patch(color=c, label=f"green {s}") for s, c in palette.items()] + [Patch(color="#c8c8c8", label="intergreen")]
fig.legend(handles=handles, ncol=3, loc="lower center", prop={"family": "monospace", "size": 6.8})
ax.set_title("Signal timelines: fixed-time cycles, Envelope adapts phase lengths, PCN switches very often")
fig.subplots_adjust(left=0.16, right=0.88, top=0.88, bottom=0.36)
save(fig, "fig12_signal_timeline")
