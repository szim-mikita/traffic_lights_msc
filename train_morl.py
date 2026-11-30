"""Train a Pareto-conditioned policy on a traffic-control MORL environment."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import mo_gymnasium
import numpy as np
from morl_baselines.multi_policy.pcn.pcn import PCN

from gym_envs.envs.state_traffic_env import (
    MO_REWARD_COMPONENTS,
    MO_REWARD_DEFAULT_SCALES,
    StateTrafficMOEnv,
)
from gym_envs.envs.catalogue_morl_env import (
    REWARD_NORMALIZATIONS,
    CatalogueTrafficMOEnv,
)

# Objectives where larger raw values are better; all others are costs whose
# rewards are non-positive.
BENEFIT_OBJECTIVES = ("throughput", "average_speed")


CATALOGUE_SUMO_DIR = (
    Path(__file__).resolve().parent / "sumo_files" / "AI_agens_konyvtar"
)


class TrainingProgressWrapper(gym.Wrapper):
    """Report each training action interactively or at regular log intervals."""

    def __init__(self, env: gym.Env, total_timesteps: int):
        super().__init__(env)
        self.total_timesteps = total_timesteps
        self.steps = 0
        self.interactive = sys.stdout.isatty()
        self.report_interval = max(1, total_timesteps // 100)

    def step(self, action):
        result = self.env.step(action)
        self.steps += 1
        if self.interactive:
            print(
                f"\rTraining action steps: {self.steps}/{self.total_timesteps}",
                end="",
                flush=True,
            )
        elif (
            self.steps % self.report_interval == 0
            or self.steps >= self.total_timesteps
        ):
            print(f"Training action steps: {self.steps}/{self.total_timesteps}")
        return result

    def finish_progress(self) -> None:
        if self.interactive and self.steps:
            print()


class TrafficPCN(PCN):
    """PCN that skips the library's per-iteration evaluation and saves under one name.

    ``PCN.train`` evaluates ``num_points_pf`` episodes after nearly every
    iteration even when logging is off, which dominated SUMO run time, and it
    checkpoints to ``weights/PCN_model.pt`` regardless of the run name.
    """

    model_name = "PCN_model"
    _skip_training_evaluation = False

    def train(self, *args, **kwargs):
        self._skip_training_evaluation = not self.log
        try:
            return super().train(*args, **kwargs)
        finally:
            self._skip_training_evaluation = False

    def evaluate(self, env, max_return, n=10):
        if self._skip_training_evaluation:
            return [], np.empty((0, self.reward_dim)), np.empty(0)
        return super().evaluate(env, max_return, n=n)

    def save(self, filename: str | None = None, save_dir: str = "weights"):
        return super().save(filename=filename or self.model_name, save_dir=save_dir)


def default_pcn_settings(
    reward_components, simulation_time: int, min_action_seconds: int = 5
):
    """Scale-aware PCN defaults for per-second summed, scaled rewards.

    With ``scaled_sum`` each objective contributes roughly O(1) per simulated
    second, so returns are O(simulation_time) and the horizon is at most
    ``simulation_time / min_action_seconds`` actions.
    """
    dim = len(reward_components)
    horizon = max(1.0, simulation_time / min_action_seconds)
    scaling_factor = [1.0 / simulation_time] * dim + [1.0 / horizon]
    max_return = [
        10.0 * simulation_time if name in BENEFIT_OBJECTIVES else 0.0
        for name in reward_components
    ]
    ref_point = [
        0.0 if name in BENEFIT_OBJECTIVES else -100.0 * simulation_time
        for name in reward_components
    ]
    return scaling_factor, max_return, ref_point


def run_train(
    env: gym.Env,
    total_timesteps: int,
    scaling_factor: np.ndarray,
    max_return: np.ndarray,
    ref_point: np.ndarray,
    initial_episodes: int,
    step_episodes: int,
    model_updates: int,
    batch_size: int,
    hidden_dim: int,
    learning_rate: float,
    gamma: float,
    seed: int,
    model_name: str = "PCN_model",
    results_dir: str | Path = "runs",
    eval_episodes: int = 10,
) -> PCN:
    """Train PCN, saving its policy and a compact training/evaluation record."""
    if initial_episodes < 4:
        raise ValueError("PCN requires at least four initial episodes.")

    reward_dim = env.unwrapped.reward_space.shape[0]
    if scaling_factor.shape != (reward_dim + 1,):
        raise ValueError(
            "PCN scaling_factor must contain one value per reward objective plus one "
            f"for the desired horizon (expected {reward_dim + 1}, got {scaling_factor.size})."
        )
    if max_return.shape != (reward_dim,) or ref_point.shape != (reward_dim,):
        raise ValueError(f"max_return and ref_point must each contain {reward_dim} values.")

    # PCN resets the environment without a seed, so seed it once here: this
    # fixes the whole sequence of generated traffic and random actions.
    env.reset(seed=seed)
    env.action_space.seed(seed)
    progress_env = TrainingProgressWrapper(env, total_timesteps)
    TrafficPCN.model_name = model_name
    agent = TrafficPCN(
        env=progress_env,
        scaling_factor=scaling_factor,
        learning_rate=learning_rate,
        gamma=gamma,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        log=False,
        seed=seed,
    )
    try:
        agent.train(
            total_timesteps=total_timesteps,
            eval_env=env,
            ref_point=ref_point,
            num_er_episodes=initial_episodes,
            num_step_episodes=step_episodes,
            num_model_updates=model_updates,
            max_return=max_return,
        )
    finally:
        progress_env.finish_progress()
    agent.save(filename=model_name)
    # Only one TraCI connection can be open, so the final evaluation reuses the
    # training env on its own RNG stream. Held-out traffic is evaluated
    # separately by compare_morl.py.
    env.reset(seed=seed + 1_000_003)
    eval_episodes = min(eval_episodes, len(agent.experience_replay))
    replay_horizons = [
        len(episode[2]) for episode in agent._nlargest(eval_episodes)
    ]
    evaluated_returns, replay_returns, return_distances = agent.evaluate(
        env, max_return, n=eval_episodes
    )
    results_path = Path(results_dir) / f"{model_name}_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(Path("weights") / f"{model_name}.pt"),
        "environment": {
            "class": type(env.unwrapped).__name__,
            "traffic_light_id": getattr(env.unwrapped, "traffic_light_id", None),
            "simulation_time": getattr(env.unwrapped, "simulation_time", None),
            "flow_range": (
                list(env.unwrapped.flow_range)
                if hasattr(env.unwrapped, "flow_range")
                else None
            ),
            "reward_components": list(env.unwrapped.reward_components),
            "reward_normalization": env.unwrapped.reward_normalization,
            "reward_scales": env.unwrapped.reward_scales.tolist(),
            "measure_during_transition": getattr(
                env.unwrapped, "measure_during_transition", None
            ),
            "scenario_seeds": (
                list(env.unwrapped.scenario_seeds)
                if getattr(env.unwrapped, "scenario_seeds", None)
                else None
            ),
        },
        "training": {
            "total_timesteps": total_timesteps,
            "seed": seed,
            "scaling_factor": scaling_factor.tolist(),
            "max_return": max_return.tolist(),
            "ref_point": ref_point.tolist(),
            "initial_episodes": initial_episodes,
            "step_episodes": step_episodes,
            "model_updates": model_updates,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "gamma": gamma,
        },
        "evaluation": {
            "episodes": len(evaluated_returns),
            "returns": np.asarray(evaluated_returns).tolist(),
            "replay_returns": np.asarray(replay_returns).tolist(),
            "replay_horizons": replay_horizons,
            "return_distances": np.asarray(return_distances).tolist(),
        },
    }
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved PCN model to weights/{model_name}.pt")
    print(f"Saved training results to {results_path}")
    return agent


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--traffic-scale", type=float, default=1.0)
    parser.add_argument("--sumo-config", type=Path, default=None)
    parser.add_argument(
        "--environment",
        choices=("state", "catalogue"),
        default="catalogue",
        help="Use the catalogue-file MORL env (default) or the legacy state env.",
    )
    parser.add_argument(
        "--net-file",
        type=Path,
        default=CATALOGUE_SUMO_DIR / "mega_catalogue_final.net.xml",
    )
    parser.add_argument(
        "--logic-json-file",
        type=Path,
        default=CATALOGUE_SUMO_DIR / "traffic_lights.json",
    )
    parser.add_argument(
        "--detector-file",
        type=Path,
        default=CATALOGUE_SUMO_DIR / "mega_catalogue_final.detectors.add.xml",
    )
    parser.add_argument("--traffic-light-id", default=None)
    parser.add_argument("--route-file", type=Path, default=None)
    parser.add_argument(
        "--random-traffic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--flow-range", type=int, nargs=2, default=(100, 600))
    parser.add_argument(
        "--scenario-pool",
        type=int,
        default=0,
        help=(
            "Train on this many fixed generated-traffic scenarios (0 = fresh "
            "random traffic every episode). PCN assumes near-deterministic "
            "returns, so a fixed pool keeps its return targets meaningful."
        ),
    )
    parser.add_argument(
        "--measure-during-transition",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reward-components",
        nargs="+",
        choices=MO_REWARD_COMPONENTS,
        default=["co2", "time_in_state_penalty"],
    )
    parser.add_argument(
        "--reward-normalization",
        choices=REWARD_NORMALIZATIONS,
        default="scaled_sum",
    )
    parser.add_argument("--reward-scales", type=float, nargs="+", default=None)
    parser.add_argument("--state-penalty-threshold", type=float, default=45.0)
    parser.add_argument("--state-penalty-growth", type=float, default=0.1)
    parser.add_argument("--initial-episodes", type=int, default=4)
    parser.add_argument("--step-episodes", type=int, default=1)
    parser.add_argument("--model-updates", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--model-name", default="PCN_model")
    parser.add_argument("--results-dir", type=Path, default=Path("runs"))
    parser.add_argument("--scaling-factor", type=float, nargs="+", default=None)
    parser.add_argument("--max-return", type=float, nargs="+", default=None)
    parser.add_argument("--ref-point", type=float, nargs="+", default=None)
    parser.add_argument("--render-mode", choices=["console", "gui"], default="console")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    reward_dim = len(args.reward_components)
    reward_scales = args.reward_scales
    if reward_scales is not None and len(reward_scales) != reward_dim:
        raise ValueError(
            f"--reward-scales needs {reward_dim} values for the selected objectives."
        )
    reward_scales = reward_scales or [
        MO_REWARD_DEFAULT_SCALES[name] for name in args.reward_components
    ]
    default_scaling, default_max_return, default_ref_point = default_pcn_settings(
        args.reward_components, args.num_seconds
    )
    scaling_factor = args.scaling_factor or default_scaling
    max_return = args.max_return or default_max_return
    ref_point = args.ref_point or default_ref_point
    for name, values in (
        ("--scaling-factor", scaling_factor),
        ("--max-return", max_return),
        ("--ref-point", ref_point),
    ):
        expected = reward_dim + 1 if name == "--scaling-factor" else reward_dim
        if len(values) != expected:
            raise ValueError(f"{name} needs {expected} values for the selected objectives.")

    if args.scenario_pool < 0:
        raise ValueError("--scenario-pool must be non-negative.")
    scenario_seeds = (
        np.random.default_rng(args.seed)
        .integers(1, 2**31 - 1, size=args.scenario_pool)
        .tolist()
        if args.scenario_pool
        else None
    )

    def make_catalogue_env():
        return CatalogueTrafficMOEnv(
            net_file=args.net_file,
            logic_json_file=args.logic_json_file,
            detector_file=args.detector_file,
            traffic_light_id=args.traffic_light_id,
            route_file=args.route_file,
            render_mode=args.render_mode,
            simulation_time=args.num_seconds,
            random_traffic=args.random_traffic,
            flow_range=args.flow_range,
            reward_components=args.reward_components,
            reward_normalization=args.reward_normalization,
            reward_scales=reward_scales,
            state_penalty_threshold=args.state_penalty_threshold,
            state_penalty_growth=args.state_penalty_growth,
            measure_during_transition=args.measure_during_transition,
            scenario_seeds=scenario_seeds,
        )

    if args.environment == "catalogue":
        if args.sumo_config is not None:
            raise ValueError("--sumo-config applies only to --environment state.")
        base_env = make_catalogue_env()
    else:
        base_env = StateTrafficMOEnv(
            render_mode=args.render_mode,
            simulation_time=args.num_seconds,
            traffic_scale=args.traffic_scale,
            sumo_config=args.sumo_config,
            reward_components=args.reward_components,
            reward_normalization=args.reward_normalization,
            reward_scales=reward_scales,
            state_penalty_threshold=args.state_penalty_threshold,
            state_penalty_growth=args.state_penalty_growth,
        )
    env = mo_gymnasium.wrappers.MORecordEpisodeStatistics(
        gym.wrappers.FlattenObservation(base_env)
    )

    try:
        run_train(
            env=env,
            total_timesteps=args.total_timesteps,
            scaling_factor=np.asarray(scaling_factor, dtype=np.float32),
            max_return=np.asarray(max_return, dtype=np.float32),
            ref_point=np.asarray(ref_point, dtype=np.float32),
            initial_episodes=args.initial_episodes,
            step_episodes=args.step_episodes,
            model_updates=args.model_updates,
            batch_size=args.batch_size,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            seed=args.seed,
            model_name=args.model_name,
            results_dir=args.results_dir,
            eval_episodes=args.eval_episodes,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
