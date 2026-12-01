"""Compare a trained MORL policy with the catalogue's native fixed-time plan."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import mo_gymnasium
import numpy as np

from gym_envs.envs.morl_env import DEFAULT_SUMO_BACKEND, SUMO_BACKENDS, TrafficMORLEnv
from morl_adapters import MORLAdapter, get_adapter
from train_morl import CATALOGUE_SUMO_DIR

# SUMO backend for every environment this script builds (see --sumo-backend).
SUMO_BACKEND = DEFAULT_SUMO_BACKEND
# Fixed-time baseline: "catalogue" runs the native program's greens and
# durations with only catalogue phases and intergreens (what the agent can
# use); "native" runs the network's own SUMO program unchanged.
BASELINE = "catalogue"
BASELINE_LABELS = {
    "catalogue": "Fixed-time, catalogue phases (native splits)",
    "native": "Native SUMO fixed-time",
}

# KPIs measured directly in SUMO every simulated second. They are independent
# of the reward definition and of action length, so they are the fair basis for
# comparing a learned policy with the fixed-time plan.
COMPARISON_KPIS = (
    "mean_queue_vehicles",
    "total_waiting_vehicle_seconds",
    "total_co2_g",
    "total_co2_incl_backlog_g",
    "backlog_vehicle_seconds",
    "arrived_vehicles",
    "teleports",
    "collisions",
    "vehicles_remaining",
)


def comparison_objectives(components: tuple[str, ...]) -> tuple[str, ...]:
    """Return objectives available to both the learned and native policies."""
    shared = tuple(
        component for component in components if component != "time_in_state_penalty"
    )
    if not shared:
        raise ValueError(
            "The native fixed-time comparison requires at least one objective "
            "other than time_in_state_penalty."
        )
    return shared


def build_env(
    results: dict,
    simulation_time: int,
    flow_range: tuple[int, int],
    reward_components: tuple[str, ...] | None = None,
) -> gym.Env:
    environment = results["environment"]
    all_components = tuple(environment["reward_components"])
    components = reward_components or all_components
    component_indices = [all_components.index(component) for component in components]
    base_env = TrafficMORLEnv(
        net_file=CATALOGUE_SUMO_DIR / "mega_catalogue_final.net.xml",
        logic_json_file=CATALOGUE_SUMO_DIR / "traffic_lights.json",
        detector_file=CATALOGUE_SUMO_DIR / "mega_catalogue_final.detectors.add.xml",
        traffic_light_id=environment.get("traffic_light_id", "R3C2_C"),
        simulation_time=simulation_time,
        flow_range=flow_range,
        reward_components=components,
        reward_normalization=environment["reward_normalization"],
        reward_scales=[environment["reward_scales"][index] for index in component_indices],
        min_green_time=environment.get("min_green_time", 5),
        state_penalty_threshold=environment.get("state_penalty_threshold", 45.0),
        state_penalty_growth=environment.get("state_penalty_steepness", 0.1),
        actuated_max_green_time=environment.get("actuated_max_green_time", 60),
        # Results written before this option existed did not measure transitions.
        measure_during_transition=bool(
            environment.get("measure_during_transition", False)
        ),
        sumo_backend=SUMO_BACKEND,
        # Results written before this option existed ignored the backlog.
        count_insertion_backlog=bool(
            environment.get("count_insertion_backlog", False)
        ),
        # Results written before the since-green input existed lack this key.
        observe_since_green=bool(environment.get("observe_since_green", False)),
        observation_history=int(environment.get("observation_history", 1) or 1),
    )
    return mo_gymnasium.wrappers.MORecordEpisodeStatistics(
        gym.wrappers.FlattenObservation(base_env)
    )


def run_episode(
    results: dict,
    model: Any | None,
    adapter: MORLAdapter,
    seed: int,
    simulation_time: int,
    flow_range: tuple[int, int],
    preference: dict[str, Any],
    max_return: np.ndarray,
    program_id: str,
    capture_trace: bool = False,
    reward_components: tuple[str, ...] | None = None,
) -> tuple[
    np.ndarray, int, list[dict[str, int | str]] | None, dict[str, float]
]:
    env = build_env(results, simulation_time, flow_range, reward_components)
    try:
        base_env = env.unwrapped
        base_env.record_signal_trace = capture_trace
        observation, _ = env.reset(seed=seed)
        if model is None:
            if BASELINE == "native":
                base_env.activate_fixed_time_program(program_id)
            else:
                base_env.activate_catalogue_fixed_time(base_env.native_plan(program_id))

        episode_return = np.zeros(len(base_env.reward_components), dtype=np.float64)
        elapsed_seconds = 0
        remaining_preference = preference
        done = False
        kpis: dict[str, float] = {}
        while not done:
            if model is None:
                observation, reward, terminated, truncated, info = (
                    env.unwrapped.step_fixed_time()
                )
            else:
                action = adapter.select_action(
                    model, observation, remaining_preference
                )
                observation, reward, terminated, truncated, info = env.step(action)
                remaining_preference = adapter.advance_preference(
                    remaining_preference, reward, max_return
                )
            episode_return += reward
            elapsed_seconds += info["elapsed_seconds"]
            done = bool(terminated or truncated)
            if done:
                kpis = info.get("episode_kpis", dict(base_env.episode_kpis))
        trace = list(base_env.signal_trace) if capture_trace else None
        return episode_return, elapsed_seconds, trace, kpis
    finally:
        env.close()


def compare(
    results_path: Path,
    episodes: int,
    first_seed: int,
    simulation_time: int | None,
    flow_range: tuple[int, int] | None,
    desired_horizon: int | None,
    output_dir: Path,
    prefix: str | None,
    program_id: str = "0",
    model_path: Path | None = None,
    trace_seed: int | None = None,
    weights: list[float] | None = None,
) -> tuple[Path, Path, Path, Path]:
    with results_path.open(encoding="utf-8") as file:
        results = json.load(file)

    training = results["training"]
    environment = results["environment"]
    adapter = get_adapter(training.get("algorithm", "pcn"))
    prefix = prefix or f"{adapter.name.upper()}_vs_native_fixed_time"
    simulation_time = (
        simulation_time or environment.get("simulation_time") or 60
    )
    flow_range = tuple(
        flow_range or environment.get("flow_range") or (100, 600)
    )
    components = tuple(results["environment"]["reward_components"])
    shared_components = comparison_objectives(components)
    shared_indices = [components.index(component) for component in shared_components]
    max_return = np.asarray(training["max_return"], dtype=np.float32)
    checkpoint = model_path or (Path(__file__).resolve().parent / results["model_path"])

    model_env = build_env(results, simulation_time, flow_range)
    try:
        model_config = adapter.comparison_config(training)
        if "scaling_factor" in model_config:
            model_config["scaling_factor"] = np.asarray(
                model_config["scaling_factor"], dtype=np.float32
            )
        model = adapter.create_agent(model_env, model_config)
        adapter.load(model, checkpoint)
    finally:
        model_env.close()

    preference = adapter.evaluation_preference(
        training,
        results["evaluation"],
        desired_horizon,
        weights,
    )
    seeds = list(range(first_seed, first_seed + episodes))
    trace_seed = first_seed if trace_seed is None else trace_seed
    if trace_seed not in seeds:
        raise ValueError("trace_seed must be one of the evaluated episode seeds.")
    native_returns = []
    policy_returns = []
    policy_durations = []
    native_durations = []
    policy_trace = None
    native_trace = None
    policy_kpis = []
    native_kpis = []
    for seed in seeds:
        capture_trace = seed == trace_seed
        episode_return, duration, trace, kpis = run_episode(
            results,
            model,
            adapter,
            seed,
            simulation_time,
            flow_range,
            preference,
            max_return,
            program_id,
            capture_trace=capture_trace,
        )
        policy_returns.append(episode_return.tolist())
        policy_durations.append(duration)
        policy_kpis.append(kpis)
        if capture_trace:
            policy_trace = trace
        episode_return, duration, trace, kpis = run_episode(
            results,
            None,
            adapter,
            seed,
            simulation_time,
            flow_range,
            preference,
            max_return,
            program_id,
            capture_trace=capture_trace,
            reward_components=shared_components,
        )
        native_returns.append(episode_return.tolist())
        native_durations.append(duration)
        native_kpis.append(kpis)
        if capture_trace:
            native_trace = trace

    output_dir.mkdir(parents=True, exist_ok=True)
    policy_name = adapter.name.upper()
    policy_path = output_dir / f"{prefix}_{adapter.name}_results.json"
    native_path = output_dir / f"{prefix}_native_fixed_time_results.json"
    csv_path = output_dir / f"{prefix}_paired.csv"
    trace_path = output_dir / f"{prefix}_state_trace.json"
    comparison_environment = dict(environment)
    comparison_environment["reward_components"] = list(shared_components)
    comparison_environment["reward_scales"] = [
        environment["reward_scales"][index] for index in shared_indices
    ]
    shared = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": comparison_environment,
        "comparison": {
            "source_results": str(results_path),
            "seeds": seeds,
            "trace_seed": trace_seed,
            "simulation_time": simulation_time,
            "flow_range": list(flow_range),
            "preference": {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in preference.items()
            },
            "algorithm": adapter.name,
            "policy_objectives": list(components),
            "shared_objectives": list(shared_components),
            "desired_horizon_steps": (
                float(preference["desired_horizon"])
                if "desired_horizon" in preference
                else None
            ),
        },
    }
    policy_result = {
        **shared,
        "policy": policy_name,
        "model_path": str(checkpoint),
        "policy_objectives": list(components),
        "evaluation": {
            "episodes": episodes,
            "seeds": seeds,
            "returns": [
                [episode[index] for index in shared_indices]
                for episode in policy_returns
            ],
            "full_policy_returns": policy_returns,
            "additional_objective_returns": {
                component: [
                    episode[index] for episode in policy_returns
                ]
                for index, component in enumerate(components)
                if component not in shared_components
            },
            "elapsed_seconds": policy_durations,
            "kpis": policy_kpis,
        },
    }
    native_result = {
        **shared,
        "policy": f"{BASELINE_LABELS[BASELINE]} (program {program_id})",
        "baseline": BASELINE,
        "evaluation": {
            "episodes": episodes,
            "seeds": seeds,
            "returns": native_returns,
            "elapsed_seconds": native_durations,
            "kpis": native_kpis,
        },
    }
    policy_path.write_text(
        json.dumps(policy_result, indent=2) + "\n", encoding="utf-8"
    )
    native_path.write_text(
        json.dumps(native_result, indent=2) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        additional_components = [
            component for component in components if component not in shared_components
        ]
        writer.writerow(
            [
                "seed",
                "policy",
                *shared_components,
                *additional_components,
                *[f"kpi_{name}" for name in COMPARISON_KPIS],
            ]
        )
        for index, seed in enumerate(seeds):
            writer.writerow(
                [
                    seed,
                    policy_name,
                    *[policy_returns[index][i] for i in shared_indices],
                    *[
                        policy_returns[index][components.index(component)]
                        for component in additional_components
                    ],
                    *[policy_kpis[index].get(name, "") for name in COMPARISON_KPIS],
                ]
            )
            writer.writerow(
                [
                    seed,
                    BASELINE_LABELS[BASELINE],
                    *native_returns[index],
                    *["" for _ in additional_components],
                    *[native_kpis[index].get(name, "") for name in COMPARISON_KPIS],
                ]
            )
    trace_result = {
        "seed": trace_seed,
        "simulation_time": simulation_time,
        "traffic_light_id": environment.get("traffic_light_id", "R3C2_C"),
        "states": {
            policy_name: policy_trace,
            f"{BASELINE_LABELS[BASELINE]} (program {program_id})": native_trace,
        },
    }
    trace_path.write_text(
        json.dumps(trace_result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Algorithm: {policy_name}")
    print(
        "Evaluation preference: "
        + json.dumps(
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in preference.items()
            }
        )
    )
    print(f"Compared objectives: {', '.join(shared_components)}")
    for component in additional_components:
        values = [episode[components.index(component)] for episode in policy_returns]
        print(
            f"{policy_name}-only objective {component}: "
            f"mean return {float(np.mean(values)):.4f}"
        )
    print(f"Mean SUMO KPIs over paired seeds ({policy_name} | fixed-time):")
    for name in COMPARISON_KPIS:
        policy_mean = float(np.mean([e.get(name, np.nan) for e in policy_kpis]))
        native_mean = float(np.mean([e.get(name, np.nan) for e in native_kpis]))
        print(f"  {name:32s} {policy_mean:12.2f} | {native_mean:12.2f}")
    print(f"Saved {policy_name} results: {policy_path}")
    print(f"Saved native fixed-time results: {native_path}")
    print(f"Saved paired returns: {csv_path}")
    print(f"Saved state trace for seed {trace_seed}: {trace_path}")
    return policy_path, native_path, csv_path, trace_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Training result JSON.")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--trace-seed",
        type=int,
        default=None,
        help="Seed to record state trajectories for (defaults to --seed).",
    )
    parser.add_argument(
        "--num-seconds",
        type=int,
        default=None,
        help="Defaults to the training result's episode duration, or 60 seconds.",
    )
    parser.add_argument(
        "--flow-range",
        type=int,
        nargs=2,
        default=None,
        help="Defaults to the training result's traffic range, or 100-600.",
    )
    parser.add_argument(
        "--desired-horizon",
        type=int,
        default=None,
        help="PCN/LCN: defaults to the mean horizon of the saved replay episodes.",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Objective weights for algorithms that select by preference weights.",
    )
    parser.add_argument("--program-id", default="0")
    parser.add_argument(
        "--baseline",
        choices=("catalogue", "native"),
        default="catalogue",
        help=(
            "catalogue (default): the native splits run with only the agent's "
            "catalogue phases and intergreens; native: the SUMO program as is."
        ),
    )
    parser.add_argument(
        "--sumo-backend",
        choices=SUMO_BACKENDS,
        default=DEFAULT_SUMO_BACKEND,
        help="traci (socket, default) or libsumo (in-process, faster).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output filename prefix (defaults to the algorithm name).",
    )
    args = parser.parse_args()
    if (
        args.episodes <= 0
        or (args.num_seconds is not None and args.num_seconds <= 0)
        or (args.desired_horizon is not None and args.desired_horizon <= 0)
    ):
        parser.error("--episodes, --num-seconds, and --desired-horizon must be positive.")
    global SUMO_BACKEND, BASELINE
    SUMO_BACKEND = args.sumo_backend
    BASELINE = args.baseline
    trace_seed = args.trace_seed if args.trace_seed is not None else args.seed
    if not args.seed <= trace_seed < args.seed + args.episodes:
        parser.error("--trace-seed must be included in the evaluated seed range.")
    compare(
        args.results,
        args.episodes,
        args.seed,
        args.num_seconds,
        tuple(args.flow_range) if args.flow_range is not None else None,
        args.desired_horizon,
        args.output_dir,
        args.prefix,
        program_id=args.program_id,
        model_path=args.model_path,
        trace_seed=trace_seed,
        weights=args.weights,
    )


if __name__ == "__main__":
    main()
