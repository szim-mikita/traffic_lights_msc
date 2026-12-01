"""Fixed-time baseline family: two-phase plans with different main/side splits.

The native SUMO program is a single fixed-time point. A fair baseline for a
main-road vs side-road front is the whole family of fixed-time plans, from
side-road-friendly to main-road-friendly splits. This script picks the
catalogue green that serves only the main road and the one that serves only
the side road, cycles them with the catalogue intergreens at several splits,
and records the SUMO KPIs on held-out traffic seeds.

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
SPLITS = [(10, 40), (15, 35), (20, 30), (25, 25), (30, 20), (35, 15), (40, 15), (50, 10), (60, 10)]


def served(env, state, lanes):
    """Number of signal links of `lanes` that are green in `state`."""
    links = [
        connection.getTLLinkIndex()
        for edge in env._net.getNode(env.traffic_light_id).getIncoming()
        for lane in edge.getLanes()
        if lane.getID() in lanes
        for connection in lane.getOutgoing()
        if connection.getTLLinkIndex() >= 0
    ]
    return sum(state[i] in "gG" for i in links if i < len(state))


def pick_phases(env):
    main, side = set(env._main_lanes), set(env._side_lanes)
    states = env.agent.states
    main_phase = max(
        (i for i in states if served(env, states[i], side) == 0),
        key=lambda i: served(env, states[i], main),
    )
    side_phase = max(
        (i for i in states if served(env, states[i], main) == 0),
        key=lambda i: served(env, states[i], side),
    )
    return main_phase, side_phase


def run(env, main_phase, side_phase, main_green, side_green, seed):
    env.reset(seed=seed)
    done, info = False, {}
    while not done:
        for action, green in ((main_phase, main_green), (side_phase, side_green)):
            start = env.current_step
            while not done and env.current_step - start < green:
                _, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            if done:
                break
    return info["episode_kpis"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=100)
    parser.add_argument("--num-seconds", type=int, default=900)
    parser.add_argument("--sumo-backend", choices=("traci", "libsumo"), default="traci")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "fixed_split_baseline.json")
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
        main_phase, side_phase = pick_phases(env)
        print(f"main-road green: {env.agent.states[main_phase]}  "
              f"side-road green: {env.agent.states[side_phase]}")
        rows = []
        for main_green, side_green in SPLITS:
            kpis = [run(env, main_phase, side_phase, main_green, side_green, s) for s in seeds]
            mean = {name: float(np.mean([k[name] for k in kpis])) for name in kpis[0]}
            rows.append({"main_green_s": main_green, "side_green_s": side_green, "kpis": mean})
            print(f"main {main_green:3d}s / side {side_green:3d}s: "
                  f"main waiting {mean['main_waiting_vehicle_seconds']:8.0f} veh·s, "
                  f"longest side wait {mean['side_max_wait_s']:5.0f} s, "
                  f"CO2 {mean['total_co2_incl_backlog_g'] / 1000:6.1f} kg, "
                  f"{mean['throughput_veh_per_h']:5.0f} veh/h")
    finally:
        env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"seeds": seeds, "splits": rows}, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
