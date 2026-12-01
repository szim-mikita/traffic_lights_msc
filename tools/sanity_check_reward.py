"""Check in real SUMO that reward returns rank policies like the traffic KPIs do.

Runs three fixed policies on the same generated-traffic seeds:
``always_switch`` (cycles through the catalogue states), ``never_switch``
(keeps state 0) and the network's native fixed-time program. For every seed
it prints the episode return of each objective next to the KPIs that SUMO
measures every second. With a correct reward, a policy with a lower total
waiting time and CO2 also has a higher (less negative) return.

Usage:
    python tools/sanity_check_reward.py --seeds 1 2 3 --num-seconds 900
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gym_envs.envs.morl_env import TrafficMORLEnv  # noqa: E402

ASSETS = ROOT / "sumo_files" / "AI_agens_konyvtar"
COMPONENTS = ("co2", "queue_length")
KPI_FOR_COMPONENT = {
    "co2": "total_co2_incl_backlog_g",
    "queue_length": "total_waiting_vehicle_seconds",
}


def run(
    policy: str, seed: int, num_seconds: int, sumo_backend: str = "traci"
) -> tuple[np.ndarray, dict]:
    env = TrafficMORLEnv(
        ASSETS / "mega_catalogue_final.net.xml",
        ASSETS / "traffic_lights.json",
        ASSETS / "mega_catalogue_final.detectors.add.xml",
        simulation_time=num_seconds,
        reward_components=COMPONENTS,
        sumo_backend=sumo_backend,
    )
    try:
        env.reset(seed=seed)
        if policy == "fixed_time":
            env.activate_fixed_time_program("0")
        total = np.zeros(len(COMPONENTS))
        done, action, info = False, 0, {}
        while not done:
            if policy == "fixed_time":
                _, reward, terminated, truncated, info = env.step_fixed_time()
            else:
                if policy == "always_switch":
                    action = (action + 1) % env.action_space.phase_count
                _, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        return total, info["episode_kpis"]
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--num-seconds", type=int, default=900)
    parser.add_argument("--sumo-backend", choices=("traci", "libsumo"), default="traci")
    args = parser.parse_args()

    policies = ("always_switch", "never_switch", "fixed_time")
    disagreements = 0
    for seed in args.seeds:
        results = {
            policy: run(policy, seed, args.num_seconds, args.sumo_backend)
            for policy in policies
        }
        print(f"seed {seed}")
        for policy, (ret, kpis) in results.items():
            print(
                f"  {policy:14s} return co2={ret[0]:9.2f} queue={ret[1]:9.2f} | "
                f"CO2={kpis['total_co2_incl_backlog_g']:9.0f} g  wait={kpis['total_waiting_vehicle_seconds']:7.0f} veh*s  "
                f"arrived={kpis['arrived_vehicles']:4.0f}  teleports={kpis['teleports']:.0f}  "
                f"collisions={kpis['collisions']:.0f}"
            )
        for index, component in enumerate(COMPONENTS):
            kpi = KPI_FOR_COMPONENT[component]
            by_return = sorted(policies, key=lambda p: -results[p][0][index])
            by_kpi = sorted(policies, key=lambda p: results[p][1][kpi])
            agrees = by_return == by_kpi
            disagreements += not agrees
            print(
                f"  {component:13s} ranking by return {by_return} vs KPI {by_kpi}: "
                f"{'OK' if agrees else 'MISMATCH'}"
            )
    print("PASS" if disagreements == 0 else f"FAIL ({disagreements} mismatches)")
    return 0 if disagreements == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
