"""24-hour test with a realistic daily demand profile (NEW experiment).

Runs one full day (86 400 s) of junction R3C2_C with time-varying demand
(night lull, morning and evening rush hour) for
  * the native SUMO fixed-time program (program 0),
  * the same plan restricted to catalogue phases (catalogue fixed-time),
  * the best learned controller: Envelope round 3, seed 43, preference w = [0, 1]
    (and optionally other preferences / checkpoints, see --policy).
Every second it logs demand, queues per approach (incl. insertion backlog),
CO2, arrivals and the signal state; every decision it logs the reward vector.

Run from the repository root (branch fix/morl-reward-and-evaluation):

    python tools/day_24h.py --results experiments/2026-12-01/training_results/ENVELOPE_r3_seed43_results.json \
        --weights experiments/2026-12-01/weights/ENVELOPE_r3_seed43.tar --scenario unbalanced \
        --policy catalogue --out runs/day24h_unbalanced/catalogue

One process per --policy is recommended (they share summary.json otherwise). The thesis
report (branch report/thesis-figures, report/scripts/fig15_day24h.py) plots the output.

Scenarios: --scenario balanced (default, data/day24h) or unbalanced (main road 600 veh/h per
lane at the peaks, side road at most 150 veh/h per lane all day; data/day24h_unbalanced).

Output: <out>/<policy>.csv.gz (per-second log),
<policy>_decisions.csv.gz (per-decision rewards), demand_profile.csv, summary.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("runs") / "day24h"
DAY = 86_400

# Hourly demand factor (0-1) of a typical urban weekday, value at the start of the hour;
# demand is interpolated linearly between hours, so it changes smoothly.
HOURLY = [0.10, 0.07, 0.05, 0.05, 0.08, 0.20, 0.50, 0.90, 1.00, 0.75, 0.60, 0.60,
          0.65, 0.65, 0.62, 0.70, 0.88, 1.00, 0.85, 0.62, 0.45, 0.33, 0.22, 0.14]
MAIN_PEAK = 600     # veh/h per main-road lane at the peak (top of the training range 100-600)
SIDE_PEAK = 420     # veh/h per side-road lane at the peak
FLOOR = 30          # veh/h per lane, minimum at night
SIDE_CAP = 1.0      # cap of the side-road demand factor (1 = side road has rush hours too)


def factor(t: float) -> float:
    h = (t / 3600.0) % 24
    i = int(h)
    return HOURLY[i] + (HOURLY[(i + 1) % 24] - HOURLY[i]) * (h - i)


def direction_bias(edge: str, t: float) -> float:
    """Tidal flow: the west approach (inbound) is heavier in the morning, the east in the evening."""
    h = (t / 3600.0) % 24
    am = np.exp(-0.5 * ((h - 8.0) / 1.3) ** 2)
    pm = np.exp(-0.5 * ((h - 17.0) / 1.5) ** 2)
    if edge == "e32_main_w":
        return 1.0 + 0.0 * am - 0.35 * pm
    if edge == "e32_main_e":
        return 1.0 - 0.35 * am + 0.0 * pm
    if edge == "e32_side_n":
        return 1.0 + 0.10 * am - 0.10 * pm
    if edge == "e32_side_s":
        return 1.0 - 0.10 * am + 0.10 * pm
    return 1.0


def lane_rate(edge: str, t: float) -> float:
    """Arrival rate in veh/h for one incoming lane of ``edge`` at time t."""
    if "main" in edge:
        peak, f = MAIN_PEAK, factor(t)
    else:
        peak = SIDE_PEAK
        # 'unbalanced' scenario: the side road does not have a rush hour of its own,
        # it stays at an off-peak level, so the main/side difference is largest at the peaks
        f = min(factor(t), SIDE_CAP) if SIDE_CAP < 1 else factor(t)
    return max(FLOOR, peak * f * direction_bias(edge, t))


def demand_profile() -> pd.DataFrame:
    rows = []
    for t in range(0, DAY + 1, 300):
        rows.append({"time_s": t, **{e: lane_rate(e, t) for e in
                                      ("e32_main_w", "e32_main_e", "e32_side_n", "e32_side_s")}})
    return pd.DataFrame(rows)


def write_day_routes(env, path: Path, seed: int) -> int:
    """Non-homogeneous Poisson arrivals (thinning) for every incoming lane."""
    rng = random.Random(seed)
    node = env._net.getNode(env.traffic_light_id)
    trips = []
    for edge in node.getIncoming():
        eid = edge.getID()
        if eid.startswith(":"):
            continue
        rmax = max(lane_rate(eid, t) for t in range(0, DAY, 60)) / 3600.0
        for lane in edge.getLanes():
            targets = sorted({c.getToLane().getEdge().getID() for c in lane.getOutgoing()
                              if c.getToLane() is not None
                              and not c.getToLane().getEdge().getID().startswith(":")})
            if not targets:
                continue
            t = rng.expovariate(rmax)
            while t < DAY - 1:
                if rng.random() < lane_rate(eid, t) / 3600.0 / rmax:
                    trips.append((t, eid, lane.getIndex(), rng.choice(targets)))
                t += rng.expovariate(rmax)
    trips.sort()
    root = ET.Element("routes")
    ET.SubElement(root, "vType", {"id": "car", "accel": "0.8", "decel": "4.5", "sigma": "0.5", "length": "5",
                                  "minGap": "2.5", "maxSpeed": "16.67", "guiShape": "passenger"})
    for i, (t, e, li, to) in enumerate(trips):
        ET.SubElement(root, "trip", {"id": f"veh_{i}", "type": "car", "depart": f"{t:.2f}", "from": e,
                                     "to": to, "departLane": str(li)})
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return len(trips)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=Path, default=Path("."), help="repository root with gym_envs/ (default: current directory)")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--duration", type=int, default=DAY, help="seconds to simulate (smoke tests)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--scenario", choices=["balanced", "unbalanced"], default="balanced",
                    help="balanced: side peak 420 veh/h/lane; unbalanced: main peak 600, side capped at 150")
    ap.add_argument("--policy", action="append", default=None,
                    help="native | catalogue | envelope:<w_co2>,<w_queue> (repeatable)")
    args = ap.parse_args()
    global SIDE_PEAK, SIDE_CAP
    if args.scenario == "unbalanced":
        SIDE_PEAK, SIDE_CAP = 250, 0.6   # side road: at most 150 veh/h per lane all day
    policies = args.policy or ["native", "catalogue", "envelope:0,1"]

    sys.path.insert(0, str(args.code.resolve()))
    import compare_morl as cm
    from morl_adapters import get_adapter

    cm.SUMO_BACKEND = "libsumo"
    results = json.loads(args.results.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    demand_profile().to_csv(out / "demand_profile.csv", index=False)

    adapter = get_adapter(results["training"]["algorithm"])
    model = None
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}

    for policy in policies:
        t0 = time.time()
        env = cm.build_env(results, args.duration, (100, 600))
        base = env.unwrapped
        route = out / f"day_routes_seed{args.seed}.rou.xml"
        if not route.exists():
            n = write_day_routes(base, route, args.seed)
            print(f"wrote {n} trips to {route}")
        base.random_traffic = False
        base.route_file = route
        if policy.startswith("envelope") and model is None:
            cfg = adapter.comparison_config(results["training"])
            model = adapter.create_agent(env, cfg)
            adapter.load(model, args.weights)

        # per-second log: wrap the KPI recorder of the environment
        import gym_envs.envs.morl_env as _me
        traci = _me.traci  # the backend the environment uses (libsumo or traci)
        per_sec = []
        orig = base._record_kpis
        approach_edges = {"W": "e32_main_w", "E": "e32_main_e", "N": "e32_side_n", "S": "e32_side_s"}

        def record():
            prev = dict(base.episode_kpis)
            orig()
            k = base.episode_kpis
            row = {"t": base.current_step,
                   "state": traci.trafficlight.getRedYellowGreenState(base.traffic_light_id),
                   "waiting": k["total_waiting_vehicle_seconds"] - prev["total_waiting_vehicle_seconds"],
                   "backlog": k["backlog_vehicle_seconds"] - prev["backlog_vehicle_seconds"],
                   "co2_g": k["total_co2_incl_backlog_g"] - prev["total_co2_incl_backlog_g"],
                   "arrived": k["arrived_vehicles"] - prev["arrived_vehicles"],
                   "departed": k["departed_vehicles"] - prev["departed_vehicles"]}
            for a, e in approach_edges.items():
                row[f"halt_{a}"] = sum(traci.lane.getLastStepHaltingNumber(f"{e}_{i}")
                                       for i in range(traci.edge.getLaneNumber(e)))
                row[f"veh_{a}"] = traci.edge.getLastStepVehicleNumber(e)
            row["pending"] = len(traci.simulation.getPendingVehicles())
            per_sec.append(row)

        base._record_kpis = record
        decisions = []
        obs, _ = env.reset(seed=args.seed)
        if policy == "native":
            base.activate_fixed_time_program("0")
        elif policy == "catalogue":
            base.activate_catalogue_fixed_time(base.native_plan("0"))
        if policy.startswith("envelope"):
            w = [float(x) for x in policy.split(":")[1].split(",")]
            pref = {"weights": np.asarray(w, dtype=np.float32)}
        done = False
        while not done:
            if policy.startswith("envelope"):
                action = adapter.select_action(model, obs, pref)
                obs, r, term, trunc, info = env.step(action)
            else:
                obs, r, term, trunc, info = base.step_fixed_time()
                action = -1
            decisions.append({"t": base.current_step, "action": int(action),
                              "elapsed": info["elapsed_seconds"],
                              **{f"r_{c}": float(v) for c, v in zip(base.reward_components, r)}})
            done = bool(term or trunc)
        kpis = dict(base.episode_kpis)
        env.close()
        name = policy.replace(":", "_w").replace(",", "-")
        pd.DataFrame(per_sec).to_csv(out / f"{name}.csv.gz", index=False)
        pd.DataFrame(decisions).to_csv(out / f"{name}_decisions.csv.gz", index=False)
        summary[name] = {"kpis": kpis, "reward_sum": {c: float(sum(d[f"r_{c}"] for d in decisions))
                                                      for c in base.reward_components},
                         "decisions": len(decisions), "wall_s": round(time.time() - t0, 1)}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(policy, "done in", round(time.time() - t0), "s:",
              {k: round(v) for k, v in kpis.items() if isinstance(v, (int, float))})


if __name__ == "__main__":
    main()
