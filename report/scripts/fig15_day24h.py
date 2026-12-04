"""Fig. 15 - 24-hour test with a realistic daily demand profile (NEW).

Reads report/data/day24h/ written by run_day_24h.py (run on the Mac) and draws
  fig15_day24h_overview   demand, queue, waiting, CO2, reward and green split over the day
  fig15b_day24h_signals   signal-group timelines in three 10-minute windows (night, AM peak, PM peak)
  fig15c_day24h_cumulative cumulative waiting and CO2 (Envelope vs catalogue-phase fixed-time)
and table7_day24h (hourly KPIs, CSV/MD/TEX).
If the per-policy runs were written to sub-folders (day24h/<policy>/), they are merged.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import DATA, FIXED, SERIES, TAB, TEXT2, plt, save

D = DATA / "day24h"
# Baseline: fixed-time plan restricted to the catalogue phases, i.e. the same phases and
# intergreen transitions the agent uses (like-for-like). The native SUMO program was also run
# (data/day24h/native*.csv.gz, summary.json) but is not drawn, see analysis section 3.9.
POLICIES = {  # file stem -> (label, colour, line style)
    "catalogue": ("Fixed-time (catalogue phases)", FIXED, "-"),
    "envelope_w0-1": ("Envelope R3 seed 43, w = [0, 1]", SERIES[0], "-"),
}
APPROACH = {"W": "W main", "E": "E main", "N": "N side", "S": "S side"}
APP_COL = {"W": SERIES[0], "E": SERIES[2], "N": SERIES[1], "S": SERIES[4]}


def find(stem, suffix):
    for p in (D / f"{stem}{suffix}", D / stem / f"{stem}{suffix}"):
        if p.exists():
            return p
    return None


runs, decisions, summary = {}, {}, {}
for stem in POLICIES:
    p = find(stem, ".csv.gz")
    if p is None:
        continue
    runs[stem] = pd.read_csv(p)
    decisions[stem] = pd.read_csv(find(stem, "_decisions.csv.gz"))
    for sp in (D / "summary.json", D / stem / "summary.json"):
        if sp.exists():
            summary.update(json.loads(sp.read_text()))
if not runs:
    raise SystemExit("no day24h data yet - run run_day_24h.py first")
profile = pd.read_csv(next(p for p in (D / "demand_profile.csv", *D.glob("*/demand_profile.csv")) if p.exists()))


def green_kind(state: str) -> str:
    if state[12] in "Gg":      # W-T
        return "main"
    if state[1] in "Gg":       # N-T
        return "side"
    return "transition"


def binned(df, col, minutes, how="mean"):
    b = (df["t"] - 1) // (60 * minutes)
    g = df.groupby(b)[col]
    out = g.mean() if how == "mean" else g.sum()
    out.index = (out.index + 0.5) * minutes / 60
    return out


for stem, df in runs.items():
    df["kind"] = df["state"].map(green_kind)
    df["queue"] = df["waiting"]  # halted vehicles + backlog in that second
    prev = df["kind"].shift()
    df["switch"] = (df["kind"] == "transition") & (prev != "transition")
    decisions[stem]["hour"] = (decisions[stem]["t"] - 1) // 3600

# ------------------------------------------------------------------ overview
fig, axes = plt.subplots(6, 1, figsize=(10, 13), sharex=True,
                         gridspec_kw={"height_ratios": [1.1, 1, 1, 1, 1, 0.9]})
ax = axes[0]
for a, e in (("W", "e32_main_w"), ("E", "e32_main_e"), ("N", "e32_side_n"), ("S", "e32_side_s")):
    ax.plot(profile["time_s"] / 3600, profile[e], color=APP_COL[a], label=f"{APPROACH[a]} (per lane)")
ax.set_ylabel("Demand (veh/h)")
ax.set_title("A. Daily demand profile: night lull, morning and evening rush hour", loc="left")
ax.set_ylim(0, 780)
ax.legend(ncol=4, loc="upper center", fontsize=7.5)

ax = axes[1]
for stem, df in runs.items():
    lab, col, ls = POLICIES[stem]
    ax.plot(binned(df, "queue", 5), color=col, ls=ls, lw=1.4, label=lab)
ax.set_ylabel("Queue (veh, 5-min mean)")
ax.set_title("B. Vehicles waiting at the junction (halted + not yet inserted)", loc="left")
ax.legend(loc="upper left", fontsize=7.5)

ax = axes[2]
base = binned(runs["catalogue"], "waiting", 60, "sum")
for stem, df in runs.items():
    lab, col, ls = POLICIES[stem]
    if stem == "catalogue":
        continue
    w = binned(df, "waiting", 60, "sum")
    ax.plot(w.index, 100 * (w / base - 1), color=col, ls=ls, marker="o", ms=3.5, lw=1.4, label=lab)
ax.axhline(0, color=FIXED, lw=0.8)
ax.set_ylabel("Waiting vs fixed-time (%)")
ax.set_title("C. Hourly total waiting time of Envelope relative to fixed-time (below 0 = better)", loc="left")
ax.legend(loc="upper right", fontsize=7.5)

ax = axes[3]
for stem, df in runs.items():
    lab, col, ls = POLICIES[stem]
    ax.plot(binned(df, "co2_g", 15, "sum") / 1000 * 4, color=col, ls=ls, lw=1.4, label=lab)
ax.set_ylabel("CO2 (kg/h)")
ax.set_title("D. CO2 emission rate (15-min bins, incl. idling of not-yet-inserted vehicles)", loc="left")

ax = axes[4]
for stem, dec in decisions.items():
    lab, col, ls = POLICIES[stem]
    rcols = [c for c in dec.columns if c.startswith("r_")]
    hourly = dec.groupby("hour")[rcols].sum().sum(axis=1)
    ax.plot(hourly.index + 0.5, hourly.values, color=col, ls=ls, marker="o", ms=3.5, lw=1.4, label=lab)
ax.set_ylabel("Reward per hour")
ax.set_title("E. Reward (sum of scaled CO2 and queue objectives per hour; higher = better)", loc="left")

ax = axes[5]
for stem, df in runs.items():
    lab, col, ls = POLICIES[stem]
    sw = binned(df.assign(s=df["switch"].astype(int)), "s", 60, "sum")
    ax.plot(sw.index, sw.values, color=col, ls=ls, marker="o", ms=3.5, lw=1.4, label=lab)
ax.set_ylabel("Phase changes / h")
ax.set_title("F. Phase changes per hour", loc="left")
ax.set_xlabel("Time of day (h)")
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 2))
fig.suptitle("24-hour test: catalogue-phase fixed-time vs best learned controller on a realistic daily profile",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.985))
save(fig, "fig15_day24h_overview")

# ------------------------------------------------------------------ green split + signal windows
WINDOWS = [("Night 03:00-03:10", 3 * 3600), ("Morning peak 08:00-08:10", 8 * 3600),
           ("Evening peak 17:00-17:10", 17 * 3600)]
KIND_COL = {"main": SERIES[0], "side": SERIES[1], "transition": "#c8c8c8"}
fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), gridspec_kw={"height_ratios": [1, 1.1]})
for j, (title, t0) in enumerate(WINDOWS):
    ax = axes[0, j]
    for y, (stem, df) in enumerate(runs.items()):
        seg = df[(df["t"] > t0) & (df["t"] <= t0 + 600)]
        start, cur = None, None
        for t, k in zip(seg["t"], seg["kind"]):
            if k != cur:
                if cur is not None:
                    ax.broken_barh([(start - t0, t - start)], (y - 0.35, 0.7), facecolors=KIND_COL[cur])
                start, cur = t, k
        ax.broken_barh([(start - t0, t0 + 600 - start)], (y - 0.35, 0.7), facecolors=KIND_COL[cur])
    ax.set_yticks(range(len(runs)), [POLICIES[s][0].replace(" (", "\n(").replace(", w", "\nw") for s in runs]
                  if j == 0 else [], fontsize=7)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.set_xlim(0, 600)
    ax.grid(False)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("Seconds into window")
    # queues per approach in the same window, Envelope vs fixed-time
    ax = axes[1, j]
    for stem in ("catalogue", "envelope_w0-1"):
        if stem not in runs:
            continue
        df = runs[stem]
        seg = df[(df["t"] > t0) & (df["t"] <= t0 + 600)]
        main = seg["halt_W"] + seg["halt_E"]
        side = seg["halt_N"] + seg["halt_S"]
        ls = "-" if stem != "catalogue" else ":"
        ax.plot(seg["t"] - t0, main, color=SERIES[0], ls=ls, lw=1.2)
        ax.plot(seg["t"] - t0, side, color=SERIES[1], ls=ls, lw=1.2)
    ax.set_xlim(0, 600)
    ax.set_xlabel("Seconds into window")
    if j == 0:
        ax.set_ylabel("Halted vehicles")
handles = [Patch(color=KIND_COL["main"], label="main-road green"), Patch(color=KIND_COL["side"], label="side-road green"),
           Patch(color=KIND_COL["transition"], label="intergreen"),
           plt.Line2D([], [], color=TEXT2, ls=":", label="queue, fixed-time"),
           plt.Line2D([], [], color=TEXT2, ls="-", label="queue, Envelope"),
           plt.Line2D([], [], color=SERIES[0], label="main-road queue"),
           plt.Line2D([], [], color=SERIES[1], label="side-road queue")]
fig.legend(handles=handles, ncol=7, loc="lower center", fontsize=7.5)
fig.suptitle("Signal states and queues in three 10-minute windows of the 24-hour test", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
save(fig, "fig15b_day24h_signals")

# ------------------------------------------------------------------ cumulative
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, col, title in ((axes[0], "waiting", "Cumulative waiting (veh·h)"),
                       (axes[1], "co2_g", "Cumulative CO2 (t)")):
    for stem, df in runs.items():
        lab, c, ls = POLICIES[stem]
        scale = 3600 if col == "waiting" else 1e6
        ax.plot(df["t"] / 3600, df[col].cumsum() / scale, color=c, ls=ls, lw=1.5, label=lab)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Time of day (h)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
axes[0].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
save(fig, "fig15c_day24h_cumulative")

# ------------------------------------------------------------------ table
rows = []
for h in range(24):
    row = {"hour": f"{h:02d}-{h + 1:02d}"}
    for stem, df in runs.items():
        seg = df[(df["t"] > h * 3600) & (df["t"] <= (h + 1) * 3600)]
        short = {"catalogue": "fixed-time", "envelope_w0-1": "Envelope"}[stem]
        row[f"waiting {short} (veh·h)"] = round(seg["waiting"].sum() / 3600, 1)
        row[f"CO2 {short} (kg)"] = round(seg["co2_g"].sum() / 1000, 1)
    row["Envelope vs fixed-time waiting"] = f"{100 * (row['waiting Envelope (veh·h)'] / row['waiting fixed-time (veh·h)'] - 1):+.0f} %"
    row["Envelope vs fixed-time CO2"] = f"{100 * (row['CO2 Envelope (kg)'] / row['CO2 fixed-time (kg)'] - 1):+.0f} %"
    rows.append(row)
tot = {"hour": "total"}
for k in rows[0]:
    if k != "hour" and not k.startswith("Envelope vs"):
        tot[k] = round(sum(r[k] for r in rows), 1)
tot["Envelope vs fixed-time waiting"] = f"{100 * (tot['waiting Envelope (veh·h)'] / tot['waiting fixed-time (veh·h)'] - 1):+.0f} %"
tot["Envelope vs fixed-time CO2"] = f"{100 * (tot['CO2 Envelope (kg)'] / tot['CO2 fixed-time (kg)'] - 1):+.0f} %"
rows.append(tot)
t7 = pd.DataFrame(rows)
cols = list(t7.columns)
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
md += ["| " + " | ".join(str(v) for v in row) + " |" for row in t7.itertuples(index=False)]
caption = "24-hour test, Envelope R3 seed 43 vs catalogue-phase fixed-time, hourly totals (waiting incl. insertion backlog; CO2 incl. idling backlog)"
t7.to_csv(TAB / "table7_day24h.csv", index=False)
(TAB / "table7_day24h.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n")
esc = lambda v: str(v).replace("%", r"\%").replace("_", r"\_").replace("·", r"$\cdot$")  # noqa: E731
tex = [r"\begin{table}[ht]", r"\centering", r"\scriptsize", rf"\caption{{{caption}}}", r"\label{tab:table7_day24h}",
       r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline", " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
tex += [" & ".join(esc(v) for v in row) + r" \\" for row in t7.itertuples(index=False)]
tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
(TAB / "table7_day24h.tex").write_text("\n".join(tex) + "\n")
print(t7.tail(1).to_string(index=False))
