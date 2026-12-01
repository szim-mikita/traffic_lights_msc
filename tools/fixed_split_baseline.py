"""Fixed-time baseline family using only the agent's catalogue phases.

The native SUMO program's two greens are matched to catalogue states, then
run as fixed-time cycles over a grid of main/side green times, with the
catalogue's own intergreens. Every plan therefore uses exactly the phases and
transitions the agent can use. The non-dominated plans (main-road waiting vs
longest side-road wait) form the fixed-time front a learned policy has to beat.

Usage:
    python tools/fixed_split_baseline.py --seeds 10 --sumo-backend libsumo
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gym_envs.envs.morl_env import TrafficMORLEnv  # noqa: E402

ASSETS = ROOT / "sumo_files" / "AI_agens_konyvtar"
MAIN_GREENS = (10, 20, 30, 42, 55, 70, 90)
SIDE_GREENS = (10, 20, 30, 41, 55)


def non_dominated(points):
    points = np.asarray(points)
    return [
        not any(np.all(q <= p) and np.any(q < p) for q in points) for p in points
    ]


def run(env, plan, seed):
    env.reset(seed=seed)
    env.activate_catalogue_fixed_time(plan)
    done, info = False, {}
    while not done:
        _, _, terminated, truncated, info = env.step_fixed_time()
        done = terminated or truncated
    return info["episode_kpis"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=900)
    parser.add_argument("--sumo-backend", choices=("traci", "libsumo"), default="traci")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs" / "fixed_split_baseline.json"
    )
    args = parser.parse_args()

    env = TrafficMORLEnv(
        ASSETS / "mega_catalogue_final.net.xml",
        ASSETS / "traffic_lights.json",
        ASSETS / "mega_catalogue_final.detectors.add.xml",
        simulation_time=args.num_seconds,
        reward_components=("main_waiting", "side_max_wait"),
        sumo_backend=args.sumo_backend,
    )
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    try:
        native = env.native_plan()
        (main_state, native_main), (side_state, native_side) = native
        print(
            f"native greens as catalogue states: main {env.agent.states[main_state]} "
            f"({native_main} s), side {env.agent.states[side_state]} ({native_side} s)"
        )
        rows = []
        for main_green in MAIN_GREENS:
            for side_green in SIDE_GREENS:
                plan = [(main_state, main_green), (side_state, side_green)]
                kpis = [run(env, plan, seed) for seed in seeds]
                mean = {k: float(np.mean([e[k] for e in kpis])) for k in kpis[0]}
                rows.append(
                    {"main_green_s": main_green, "side_green_s": side_green, "kpis": mean}
                )
    finally:
        env.close()

    front = non_dominated(
        [
            (r["kpis"]["main_waiting_vehicle_seconds"], r["kpis"]["side_max_wait_s"])
            for r in rows
        ]
    )
    for row, on_front in zip(rows, front):
        row["non_dominated"] = bool(on_front)
    for row in rows:
        if row["non_dominated"]:
            k = row["kpis"]
            print(
                f"front: main {row['main_green_s']:3d}s / side {row['side_green_s']:3d}s: "
                f"main waiting {k['main_waiting_vehicle_seconds']:8.0f} veh·s, "
                f"longest side wait {k['side_max_wait_s']:5.0f} s, "
                f"CO2 {k['total_co2_incl_backlog_g'] / 1000:6.1f} kg, "
                f"{k['throughput_veh_per_h']:5.0f} veh/h"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"seeds": seeds, "native_plan": native, "splits": [r for r in rows if r["non_dominated"]],
             "all_plans": rows},
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
