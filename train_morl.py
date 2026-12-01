"""Train a registered MORL-Baselines policy on the traffic-control environment."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import mo_gymnasium
import numpy as np

from gym_envs.envs.morl_env import (
    DEFAULT_SUMO_BACKEND,
    MO_REWARD_COMPONENTS,
    MO_REWARD_DEFAULT_SCALES,
    REWARD_NORMALIZATIONS,
    SUMO_BACKENDS,
    ExplorationActionSpace,
    TrafficMORLEnv,
)
from morl_adapters import ADAPTERS, ExploratoryPCN, get_adapter


CATALOGUE_SUMO_DIR = (
    Path(__file__).resolve().parent / "sumo_files" / "AI_agens_konyvtar"
)

# Objectives where larger raw values are better; all others are costs whose
# rewards are non-positive.
BENEFIT_OBJECTIVES = ("throughput", "average_speed")

# Return-conditioned methods use undiscounted returns; value-based Envelope
# needs gamma < 1 over hundreds of actions.
DEFAULT_GAMMA = {"pcn": 1.0, "lcn": 1.0, "envelope": 0.99}


def default_morl_settings(
    reward_components, simulation_time: int, min_action_seconds: int = 5
):
    """Scale-aware defaults for per-second summed, scaled rewards.

    With ``scaled_sum`` each objective contributes roughly O(1) per simulated
    second, so returns are O(simulation_time) and an episode has at most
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


class TrainingProgressWrapper(gym.Wrapper):
    """Report each training action interactively or at regular log intervals."""

    def __init__(self, env: gym.Env, total_timesteps: int):
        super().__init__(env)
        self.total_timesteps = total_timesteps
        self.steps = 0
        self.interactive = sys.stdout.isatty()
        self.report_interval = max(1, total_timesteps // 100)

    @property
    def evaluation_env(self) -> gym.Env:
        return self.env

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


class EpisodeLogWrapper(gym.Wrapper):
    """Record every training episode's return and SUMO KPIs as it finishes.

    Each episode becomes one JSON line (read by ``tools/watch_runs.py`` for a
    live terminal view) and, when a Weights & Biases run is given, one
    ``wandb.log`` call. This is independent of MORL-Baselines' own logging,
    which would also switch on its costly in-training evaluation rollouts.
    """

    def __init__(
        self,
        env: gym.Env,
        log_path: Path | None,
        wandb_run=None,
        total_timesteps: int | None = None,
    ):
        super().__init__(env)
        self.total_timesteps = total_timesteps
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")
        self.wandb_run = wandb_run
        self.components = list(env.unwrapped.reward_components)
        self.global_step = 0
        self.episode = 0
        self._return = np.zeros(len(self.components))
        self._actions = 0
        self._start = time.time()

    def reset(self, **kwargs):
        self._return = np.zeros(len(self.components))
        self._actions = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.global_step += 1
        self._actions += 1
        self._return += np.asarray(reward, dtype=np.float64)
        if terminated or truncated:
            self.episode += 1
            record = {
                "episode": self.episode,
                "global_step": self.global_step,
                "total_timesteps": self.total_timesteps,
                "wall_seconds": round(time.time() - self._start, 1),
                "actions": self._actions,
                "return": dict(zip(self.components, self._return.tolist())),
                "kpis": info.get("episode_kpis", {}),
            }
            if self.log_path:
                with self.log_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record) + "\n")
            if self.wandb_run is not None:
                metrics = {
                    "episode": self.episode,
                    "episode/actions": self._actions,
                    **{f"return/{k}": v for k, v in record["return"].items()},
                    **{f"kpi/{k}": v for k, v in record["kpis"].items()},
                }
                self.wandb_run.log(metrics, step=self.global_step)
        return observation, reward, terminated, truncated, info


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
    algorithm: str = "pcn",
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.02,
    epsilon_decay_steps: int | None = None,
    actuated_exploration_probability: float = 0.75,
    max_buffer_size: int = 100,
    num_points_pf: int = 100,
    num_eval_weights_for_eval: int = 50,
    buffer_size: int = 100_000,
    learning_starts: int = 100,
    evaluation_weights: list[float] | None = None,
    evaluation_episodes: int = 10,
    lcn_distance_ref: str = "nondominated",
    lcn_lambda: float | None = None,
    lcn_cd_threshold: float = 0.2,
    smdp_discount: bool = False,
    live_log_path: Path | None = None,
    wandb_run=None,
) -> Any:
    """Train a registered MORL algorithm and save its configuration and results."""
    algorithm = algorithm.lower()
    adapter = get_adapter(algorithm)
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive.")
    if algorithm in {"pcn", "lcn"} and initial_episodes < 4:
        raise ValueError(f"{algorithm.upper()} requires at least four initial episodes.")
    if algorithm == "lcn":
        if lcn_distance_ref not in {"nondominated", "lambda_lorenz"}:
            raise ValueError(
                "lcn_distance_ref must be 'nondominated' or 'lambda_lorenz'."
            )
        if lcn_distance_ref == "lambda_lorenz":
            if lcn_lambda is None:
                raise ValueError(
                    "lcn_lambda is required when lcn_distance_ref is 'lambda_lorenz'."
                )
            if not 0.0 <= lcn_lambda <= 1.0:
                raise ValueError("lcn_lambda must be between 0 and 1.")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("epsilon values must satisfy 0 <= end <= start <= 1.")
    if not 0.0 <= actuated_exploration_probability <= 1.0:
        raise ValueError(
            "actuated_exploration_probability must be between 0 and 1."
        )
    if epsilon_decay_steps is None:
        epsilon_decay_steps = max(1, total_timesteps)
    if epsilon_decay_steps <= 0:
        raise ValueError("epsilon_decay_steps must be positive.")
    if (
        max_buffer_size <= 0
        or buffer_size <= 0
        or learning_starts < 0
        or num_points_pf <= 0
        or num_eval_weights_for_eval <= 0
        or evaluation_episodes <= 0
    ):
        raise ValueError("Buffer sizes and evaluation counts must be positive.")

    reward_dim = env.unwrapped.reward_space.shape[0]
    if algorithm in {"pcn", "lcn"} and scaling_factor.shape != (reward_dim + 1,):
        raise ValueError(
            "PCN scaling_factor must contain one value per reward objective plus one "
            f"for the desired horizon (expected {reward_dim + 1}, got {scaling_factor.size})."
        )
    if algorithm in {"pcn", "lcn"} and max_return.shape != (reward_dim,):
        raise ValueError(
            f"max_return must contain {reward_dim} values for {algorithm.upper()}."
        )
    if ref_point.shape != (reward_dim,):
        raise ValueError(f"ref_point must contain {reward_dim} values.")
    if evaluation_weights is None:
        evaluation_weights = [1.0 / reward_dim] * reward_dim
    if len(evaluation_weights) != reward_dim:
        raise ValueError(
            f"evaluation_weights must contain {reward_dim} values."
        )
    if (
        not np.all(np.isfinite(evaluation_weights))
        or np.any(np.asarray(evaluation_weights) < 0)
        or sum(evaluation_weights) <= 0
    ):
        raise ValueError("evaluation_weights must be finite, non-negative, and non-zero.")

    progress_env = TrainingProgressWrapper(
        EpisodeLogWrapper(env, live_log_path, wandb_run, total_timesteps),
        total_timesteps,
    )
    if isinstance(progress_env.action_space, ExplorationActionSpace):
        progress_env.action_space.set_actuated_probability(
            actuated_exploration_probability
        )
        progress_env.action_space.reset_sample_counts()
    progress_env.action_space.seed(seed)
    # The algorithms reset the environment without a seed, so seed it once
    # here: this fixes the whole sequence of generated traffic.
    env.reset(seed=seed)
    config = {
        "total_timesteps": total_timesteps,
        "scaling_factor": scaling_factor,
        "max_return": max_return,
        "seed": seed,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "initial_episodes": initial_episodes,
        "step_episodes": step_episodes,
        "model_updates": model_updates,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "epsilon_decay_steps": epsilon_decay_steps,
        "max_buffer_size": max_buffer_size,
        "buffer_size": buffer_size,
        "learning_starts": learning_starts,
        "num_points_pf": num_points_pf,
        "num_eval_weights_for_eval": num_eval_weights_for_eval,
        "evaluation_weights": evaluation_weights,
        "evaluation_episodes": evaluation_episodes,
        "lcn_distance_ref": lcn_distance_ref,
        "lcn_lambda": lcn_lambda,
        "lcn_cd_threshold": lcn_cd_threshold,
        "smdp_discount": smdp_discount,
        "smdp_base_seconds": float(getattr(env.unwrapped, "min_green_time", 5)),
    }
    agent = adapter.create_agent(progress_env, config)
    try:
        adapter.train(agent, progress_env, config, ref_point, max_return)
    finally:
        progress_env.finish_progress()
    relative_model_path = adapter.save(agent, model_name)
    # Final evaluation on its own RNG stream. Held-out traffic is evaluated
    # separately by compare_morl.py.
    env.reset(seed=seed + 1_000_003)
    evaluation = adapter.evaluate(agent, env, config, max_return)
    created_at = datetime.now(timezone.utc)
    results_path = (
        Path(results_dir)
        / created_at.date().isoformat()
        / f"{model_name}_results.json"
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)
    action_space = progress_env.action_space
    training = {
        "algorithm": adapter.name,
        "total_timesteps": total_timesteps,
        "seed": seed,
        "ref_point": ref_point.tolist(),
        "max_return": max_return.tolist(),
        **adapter.metadata(config),
    }
    if isinstance(agent, ExploratoryPCN):
        training.update(
            {
                "epsilon_schedule_steps": agent.epsilon_schedule_steps,
                "epsilon_exploration_actions": agent.epsilon_exploration_actions,
                "policy_actions": agent.policy_actions,
            }
        )
    if isinstance(action_space, ExplorationActionSpace):
        training.update(
            {
                "actuated_exploration_probability": (
                    action_space.actuated_probability
                ),
                "random_phase_exploration_probability": (
                    1.0 - action_space.actuated_probability
                ),
                "actuated_exploration_actions": action_space.actuated_samples,
                "random_phase_exploration_actions": (
                    action_space.random_phase_samples
                ),
            }
        )
    results = {
        "created_at_utc": created_at.isoformat(),
        "model_path": str(relative_model_path),
        "environment": {
            "class": type(env.unwrapped).__name__,
            "traffic_light_id": getattr(env.unwrapped, "traffic_light_id", None),
            "simulation_time": getattr(env.unwrapped, "simulation_time", None),
            "random_traffic": getattr(env.unwrapped, "random_traffic", None),
            "sumo_backend": getattr(env.unwrapped, "sumo_backend", None),
            "count_insertion_backlog": getattr(
                env.unwrapped, "count_insertion_backlog", None
            ),
            "observe_since_green": getattr(env.unwrapped, "observe_since_green", None),
            "observation_history": getattr(env.unwrapped, "observation_history", 1),
            "route_file": (
                str(env.unwrapped.route_file)
                if getattr(env.unwrapped, "route_file", None) is not None
                else None
            ),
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
            "min_green_time": getattr(env.unwrapped, "min_green_time", None),
            "state_penalty_threshold": getattr(
                env.unwrapped, "state_penalty_threshold", None
            ),
            "state_penalty_steepness": getattr(
                env.unwrapped, "state_penalty_growth", None
            ),
            "actuated_max_green_time": getattr(
                env.unwrapped, "actuated_max_green_time", None
            ),
        },
        "training": training,
        "evaluation": evaluation,
    }
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {adapter.name} model to {relative_model_path}")
    print(f"Saved training results to {results_path}")
    return agent


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm",
        choices=tuple(ADAPTERS),
        default="pcn",
        help="Registered MORL-Baselines algorithm adapter to train.",
    )
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--num-seconds", type=int, default=3600)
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
            "random traffic every episode). PCN/LCN assume near-deterministic "
            "returns, so a fixed pool keeps their return targets meaningful."
        ),
    )
    parser.add_argument(
        "--count-insertion-backlog",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Count vehicles that cannot enter full approach lanes as queued and "
            "idling. Without it, blocking an approach hides its demand."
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
    parser.add_argument(
        "--state-penalty-steepness",
        "--state-penalty-growth",
        dest="state_penalty_growth",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--actuated-exploration-probability", type=float, default=0.75
    )
    parser.add_argument("--actuated-max-green-time", type=int, default=60)
    parser.add_argument("--initial-episodes", type=int, default=4)
    parser.add_argument("--step-episodes", type=int, default=1)
    parser.add_argument("--model-updates", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Defaults to 1.0 for PCN/LCN and 0.99 for Envelope.",
    )
    parser.add_argument("--epsilon-start", type=float, default=0.2)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--epsilon-decay-steps", type=int, default=None)
    parser.add_argument("--max-buffer-size", type=int, default=100)
    parser.add_argument("--num-points-pf", type=int, default=100)
    parser.add_argument("--num-eval-weights-for-eval", type=int, default=50)
    parser.add_argument(
        "--lcn-distance-ref",
        choices=("nondominated", "lambda_lorenz"),
        default="nondominated",
    )
    parser.add_argument("--lcn-lambda", type=float, default=None)
    parser.add_argument("--lcn-cd-threshold", type=float, default=0.2)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=100)
    parser.add_argument("--evaluation-episodes", type=int, default=10)
    parser.add_argument("--evaluation-weights", type=float, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-name",
        default=None,
        help="Checkpoint/result base name (defaults to <ALGORITHM>_model).",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("runs"))
    parser.add_argument("--scaling-factor", type=float, nargs="+", default=None)
    parser.add_argument("--max-return", type=float, nargs="+", default=None)
    parser.add_argument("--ref-point", type=float, nargs="+", default=None)
    parser.add_argument("--render-mode", choices=["console", "gui"], default="console")
    parser.add_argument(
        "--live-log-dir",
        type=Path,
        default=Path("runs/live"),
        help="Per-episode JSON lines for tools/watch_runs.py ('' to disable).",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Log every training episode's returns and SUMO KPIs to W&B.",
    )
    parser.add_argument(
        "--smdp-discount",
        action="store_true",
        help="Envelope: discount by elapsed time, gamma ** (seconds / min green).",
    )
    parser.add_argument(
        "--observe-since-green",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed the time since each detector lane last had green.",
    )
    parser.add_argument(
        "--observation-history",
        type=int,
        default=1,
        help="Also feed the detector features of the previous k-1 actions.",
    )
    parser.add_argument("--wandb-project", default="traffic-lights-morl")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-tags", nargs="+", default=None)
    parser.add_argument("--wandb-job-type", default="train")
    parser.add_argument("--wandb-notes", default=None)
    parser.add_argument(
        "--sumo-backend",
        choices=SUMO_BACKENDS,
        default=DEFAULT_SUMO_BACKEND,
        help=(
            "traci: separate SUMO process over a socket (works with the GUI); "
            "libsumo: SUMO inside this process, much faster, no GUI. "
            "Default from the SUMO_BACKEND environment variable, else traci."
        ),
    )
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
    default_scaling, default_max_return, default_ref_point = default_morl_settings(
        args.reward_components, args.num_seconds
    )
    scaling_factor = args.scaling_factor or default_scaling
    max_return = args.max_return or default_max_return
    ref_point = args.ref_point or default_ref_point
    gamma = args.gamma if args.gamma is not None else DEFAULT_GAMMA[args.algorithm]
    if args.scenario_pool < 0:
        raise ValueError("--scenario-pool must be non-negative.")
    scenario_seeds = (
        np.random.default_rng(args.seed)
        .integers(1, 2**31 - 1, size=args.scenario_pool)
        .tolist()
        if args.scenario_pool
        else None
    )
    for name, values in (
        ("--scaling-factor", scaling_factor),
        ("--max-return", max_return),
        ("--ref-point", ref_point),
    ):
        expected = reward_dim + 1 if name == "--scaling-factor" else reward_dim
        if len(values) != expected:
            raise ValueError(f"{name} needs {expected} values for the selected objectives.")

    base_env = TrafficMORLEnv(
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
        actuated_exploration_probability=args.actuated_exploration_probability,
        actuated_max_green_time=args.actuated_max_green_time,
        measure_during_transition=args.measure_during_transition,
        scenario_seeds=scenario_seeds,
        sumo_backend=args.sumo_backend,
        count_insertion_backlog=args.count_insertion_backlog,
        observation_history=args.observation_history,
        observe_since_green=args.observe_since_green,
    )
    env = mo_gymnasium.wrappers.MORecordEpisodeStatistics(
        gym.wrappers.FlattenObservation(base_env)
    )
    model_name = args.model_name or f"{args.algorithm.upper()}_model"
    live_log_path = (
        Path(args.live_log_dir) / f"{model_name}.jsonl"
        if str(args.live_log_dir)
        else None
    )
    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            name=model_name,
            job_type=args.wandb_job_type,
            tags=args.wandb_tags,
            notes=args.wandb_notes,
            config={
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in vars(args).items()
            },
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
            gamma=gamma,
            seed=args.seed,
            model_name=model_name,
            results_dir=args.results_dir,
            algorithm=args.algorithm,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay_steps=args.epsilon_decay_steps,
            actuated_exploration_probability=(
                args.actuated_exploration_probability
            ),
            max_buffer_size=args.max_buffer_size,
            num_points_pf=args.num_points_pf,
            num_eval_weights_for_eval=args.num_eval_weights_for_eval,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            evaluation_weights=args.evaluation_weights,
            evaluation_episodes=args.evaluation_episodes,
            lcn_distance_ref=args.lcn_distance_ref,
            lcn_lambda=args.lcn_lambda,
            lcn_cd_threshold=args.lcn_cd_threshold,
            smdp_discount=args.smdp_discount,
            live_log_path=live_log_path,
            wandb_run=wandb_run,
        )
    finally:
        env.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
