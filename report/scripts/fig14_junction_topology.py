"""Fig. 14 - Top view of the simulated junction with named signal groups (NEW).

Drawn directly from the SUMO network used in every experiment
(data/network/mega_catalogue_final.net.xml, copied from
sumo_files/AI_agens_konyvtar/): lane shapes, the junction polygon, the movements
through the junction (internal lanes) and the induction-loop detectors.

Every controlled movement is one signal group, named <approach>-<movement>
(W/E = main road, N/S = side road; T = through, R = right, L = left). The link
indices in brackets are the positions in the SUMO state string, e.g. in
'rrrGGGGrrrrGGGG' character 4 is E-T. Colours give the phase that serves the
group in the native fixed-time program: phase A = main-road green (42 s),
phase B = side-road green (41 s). The N/S left turns are permissive ('g'):
they get green in phase B but must yield to the opposing through traffic.
Coordinates are metres relative to the junction centre; approaches continue
to 93 m (main) and 86 m (side) where vehicles are inserted.
"""
import xml.etree.ElementTree as ET

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from common import DATA, SERIES, TEXT2, plt, save

NET = DATA / "network" / "mega_catalogue_final.net.xml"
DET = DATA / "network" / "mega_catalogue_final.detectors.add.xml"
C = np.array([600.0, 600.0])
LANE_W = 3.2
VIEW = 52
PHASE_A, PHASE_B = SERIES[0], SERIES[1]

root = ET.parse(NET).getroot()


def shape(s):
    return np.array([[float(v) for v in p.split(",")] for p in s.split()]) - C


lanes, internal = {}, {}
for edge in root.iter("edge"):
    for lane in edge.iter("lane"):
        (internal if edge.get("function") == "internal" else lanes)[lane.get("id")] = shape(lane.get("shape"))
junction = next(j for j in root.iter("junction") if j.get("id") == "R3C2_C")
links = {int(c.get("linkIndex")): c for c in root.iter("connection") if c.get("tl") == "R3C2_C"}

# signal groups: name -> (link indices, phase colour, signal-head position, label side, permissive?)
GROUPS = {
    "W-R": ([11], PHASE_A, (-11, -12), "below", False),
    "W-T": ([12, 13, 14], PHASE_A, (-26, -12), "below", False),
    "E-R": ([3], PHASE_A, (11, 12), "above", False),
    "E-T": ([4, 5, 6], PHASE_A, (26, 12), "above", False),
    "N-R": ([0], PHASE_B, (-5.5, 17), "left", False),
    "N-T": ([1], PHASE_B, (-5.5, 23), "left", False),
    "N-L": ([2], PHASE_B, (-5.5, 29), "left", True),
    "S-R": ([8], PHASE_B, (5.5, -17), "right", False),
    "S-T": ([9], PHASE_B, (5.5, -23), "right", False),
    "S-L": ([10], PHASE_B, (5.5, -29), "right", True),
}
OFFSET = {"below": (0, -4.2, "center", "top"), "above": (0, 4.2, "center", "bottom"),
          "left": (-3, 0, "right", "center"), "right": (3, 0, "left", "center")}

fig, ax = plt.subplots(figsize=(8.2, 8.2))
ax.set_facecolor("#f4f4f4")

# road surface and lane lines
for lid, pts in lanes.items():
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    d = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
    n = np.array([-d[1], d[0]]) * LANE_W / 2
    ax.add_patch(Polygon([pts[0] + n, pts[-1] + n, pts[-1] - n, pts[0] - n], closed=True,
                         facecolor="#5a5a5a", edgecolor="#5a5a5a", linewidth=0.5, zorder=1))
    ax.plot(*np.array([pts[0] + n, pts[-1] + n]).T, color="white", lw=0.6, ls=(0, (4, 4)), zorder=2)
jshape = shape(junction.get("shape"))
ax.add_patch(Polygon(jshape, closed=True, facecolor="#5a5a5a", edgecolor="none", zorder=1))

# stop lines
for lid in ("e32_main_w_0", "e32_main_w_1", "e32_main_w_2", "e32_main_e_0", "e32_main_e_1", "e32_main_e_2",
            "e32_side_n_0", "e32_side_s_0"):
    p, q = lanes[lid][-2], lanes[lid][-1]
    d = (q - p) / np.hypot(*(q - p))
    n = np.array([-d[1], d[0]]) * LANE_W / 2
    ax.plot(*np.array([q + n, q - n]).T, color="white", lw=2.2, zorder=3)

# movements through the junction
for name, (idx, colour, _, _side, permissive) in GROUPS.items():
    for i in idx:
        via = links[i].get("via")
        pts = internal[via]
        # left turns are split into two internal lanes in SUMO: append the continuation
        if links[i].get("dir") == "l":
            cont = {":R3C2_C_2_0": ":R3C2_C_14_0", ":R3C2_C_9_0": ":R3C2_C_15_0"}[via]
            pts = np.vstack([pts, internal[cont][1:]])
        ax.plot(pts[:, 0], pts[:, 1], color=colour, lw=1.8, ls=(0, (2.5, 1.5)) if permissive else "-", zorder=4)
        tail = pts[-2], pts[-1]
        ax.annotate("", xy=tail[1], xytext=tail[0],
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.4, mutation_scale=9), zorder=5)

# signal heads (one per group, on the kerb before the stop line) and labels
for name, (idx, colour, head, side, permissive) in GROUPS.items():
    ax.scatter(*head, s=60, color=colour, edgecolor="white", linewidth=1.0, zorder=6, marker="s")
    rng = f"{idx[0]}" if len(idx) == 1 else f"{idx[0]}-{idx[-1]}"
    dx, dy, ha, va = OFFSET[side]
    label = f"{name} [{rng}]" + ("\npermissive" if permissive else "")
    ax.text(head[0] + dx, head[1] + dy, label, ha=ha, va=va, fontsize=8, zorder=7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=colour, linewidth=1.1))

# detectors
det_root = ET.parse(DET).getroot()
for loop in det_root.iter("inductionLoop"):
    pts = lanes[loop.get("lane")]
    p, q = pts[0], pts[-1]
    d = (q - p) / np.hypot(*(q - p))
    pos = p + d * float(loop.get("pos"))
    n = np.array([-d[1], d[0]]) * (LANE_W / 2 - 0.4)
    ax.plot(*np.array([pos + n, pos - n]).T, color=SERIES[3], lw=3, solid_capstyle="butt", zorder=3)

# approach names and directions of travel
for txt, xy, rot in (("Main road, west approach (3 lanes)", (-34, -26), 0),
                     ("Main road, east approach (3 lanes)", (34, 26), 0),
                     ("Side road, north approach (1 lane)", (-22, 44), 0),
                     ("Side road, south approach (1 lane)", (22, -44), 0)):
    ax.text(*xy, txt, rotation=rot, ha="center", va="center", fontsize=7.5, color="#333333")
ax.text(0, 0, "R3C2_C", ha="center", va="center", fontsize=7, color="white", zorder=8, fontweight="bold")
ax.annotate("N", xy=(VIEW - 4, VIEW - 2), xytext=(VIEW - 4, VIEW - 11), ha="center", fontsize=10,
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))
ax.plot([-VIEW + 3, -VIEW + 23], [-VIEW + 3, -VIEW + 3], color="#333333", lw=2)
ax.text(-VIEW + 13, -VIEW + 4.5, "20 m", ha="center", fontsize=8)

ax.set_xlim(-VIEW, VIEW)
ax.set_ylim(-VIEW, VIEW)
ax.set_aspect("equal")
ax.grid(False)
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
handles = [
    Line2D([], [], color=PHASE_A, lw=2, label="phase A: main-road green"),
    Line2D([], [], color=PHASE_B, lw=2, label="phase B: side-road green"),
    Line2D([], [], color=PHASE_B, lw=2, ls=(0, (2.5, 1.5)), label="permissive left (yields)"),
    Line2D([], [], color=SERIES[3], lw=3, label="induction-loop detector"),
    Line2D([], [], marker="s", color="none", markerfacecolor=TEXT2, markersize=7, label="signal head: group [SUMO link index]"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8)
ax.set_title("Junction R3C2_C (top view): signal groups, movements and detectors", loc="left")
save(fig, "fig14_junction_topology")
