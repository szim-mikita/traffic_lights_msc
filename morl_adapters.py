"""Adapters for MORL-Baselines algorithms supported by this project."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from morl_baselines.multi_policy.envelope.envelope import Envelope
from morl_baselines.multi_policy.lcn.lcn import LCN
from morl_baselines.multi_policy.pcn.pcn import PCN


WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class _NonClosingGymWrapper(gym.Wrapper):
    """Keep the caller-owned environment open when an algorithm closes its env."""

    def close(self) -> None:
        pass


def _epsilon_at_step(
    step: int, epsilon_start: float, epsilon_end: float, decay_steps: int
) -> float:
    fraction = min(step / decay_steps, 1.0)
    return epsilon_start + fraction * (epsilon_end - epsilon_start)


def _evaluation_env(env: gym.Env) -> gym.Env:
    """Unwrap the progress counter for algorithm-managed evaluation rollouts."""
    return getattr(env, "evaluation_env", env)


class _SkipTrainingEvaluationMixin:
    """Skip the library's in-training evaluation rollouts when logging is off.

    PCN evaluates ``num_points_pf`` episodes after nearly every iteration and
    LCN every 1% of training, and both write extra checkpoints, even with
    ``log=False`` when the results are discarded. On SUMO this dominated run
    time. The final evaluation after training is unaffected.
    """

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

    def save(self, *args, **kwargs):
        if self._skip_training_evaluation:
            return None
        return super().save(*args, **kwargs)


class ExploratoryPCN(_SkipTrainingEvaluationMixin, PCN):
    """PCN with scheduled epsilon exploration during policy rollouts."""

    def __init__(
        self,
        epsilon_start: float,
        epsilon_end: float,
        epsilon_decay_steps: int,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon_schedule_steps = 0
        self.epsilon_exploration_actions = 0
        self.policy_actions = 0

    def _act(self, obs, desired_return, desired_horizon, eval_mode=False):
        if eval_mode:
            return super()._act(obs, desired_return, desired_horizon, eval_mode)

        if self.epsilon_schedule_steps == 0:
            self.epsilon_schedule_steps = self.global_step
        epsilon = _epsilon_at_step(
            self.epsilon_schedule_steps,
            self.epsilon_start,
            self.epsilon_end,
            self.epsilon_decay_steps,
        )
        self.epsilon_schedule_steps += 1
        if self.np_random.random() < epsilon:
            self.epsilon_exploration_actions += 1
            return self.env.action_space.sample()
        self.policy_actions += 1
        return super()._act(obs, desired_return, desired_horizon, eval_mode)


class ElapsedTimeRecorder(gym.Wrapper):
    """Remember how many simulated seconds the last action took."""

    last_elapsed_seconds = None

    def step(self, action):
        result = self.env.step(action)
        self.last_elapsed_seconds = result[4].get("elapsed_seconds")
        return result


class SMDPEnvelope(Envelope):
    """Envelope with semi-Markov discounting: gamma ** (elapsed / base_seconds).

    Actions last 5 s (stay) or 8-12 s (switch), so a fixed per-decision gamma
    discounts the future after a switch less per second than after a stay.
    The library's target is r + (1 - done) * gamma * Q'; storing
    done' = 1 - (1 - done) * gamma ** (elapsed / base - 1) in the replay
    buffer turns it into r + (1 - done) * gamma ** (elapsed / base) * Q'.
    """

    def __init__(self, *args, base_seconds: float = 5.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_seconds = float(base_seconds)
        add = self.replay_buffer.add

        def add_with_duration(obs, action, reward, next_obs, done, *rest, **kw):
            elapsed = getattr(self.env, "last_elapsed_seconds", None) or self.base_seconds
            extra = self.gamma ** (elapsed / self.base_seconds - 1.0)
            effective_done = 1.0 - (1.0 - float(done)) * extra
            return add(obs, action, reward, next_obs, effective_done, *rest, **kw)

        self.replay_buffer.add = add_with_duration


class QuietLCN(_SkipTrainingEvaluationMixin, LCN):
    """LCN without in-training evaluation rollouts and intermediate checkpoints."""


def replay_horizons(agent: Any, n: int) -> list[int]:
    """Lengths (in actions) of the replay episodes PCN/LCN evaluate."""
    n = min(n, len(agent.experience_replay))
    return [len(episode[2]) for episode in agent._nlargest(n)]


class MORLAdapter(ABC):
    """Algorithm-specific operations used by training and comparison workflows."""

    name: str
    checkpoint_suffix: str

    @abstractmethod
    def create_agent(self, env: gym.Env, config: dict[str, Any]) -> Any:
        raise NotImplementedError

    @abstractmethod
    def train(
        self,
        agent: Any,
        env: gym.Env,
        config: dict[str, Any],
        ref_point: np.ndarray,
        max_return: np.ndarray,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def select_action(self, agent: Any, observation, preference: dict[str, Any]) -> int:
        raise NotImplementedError

    @abstractmethod
    def save(self, agent: Any, model_name: str) -> Path:
        raise NotImplementedError

    @abstractmethod
    def load(self, agent: Any, checkpoint: Path) -> None:
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self, agent: Any, env: gym.Env, config: dict[str, Any], max_return: np.ndarray
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def evaluation_preference(
        self,
        training: dict[str, Any],
        evaluation: dict[str, Any],
        desired_horizon: int,
        weights: list[float] | None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def advance_preference(
        self,
        preference: dict[str, Any],
        reward: np.ndarray,
        max_return: np.ndarray,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def comparison_config(self, training: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def metadata(self, config: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class PCNAdapter(MORLAdapter):
    name = "pcn"
    checkpoint_suffix = ".pt"

    def create_agent(self, env: gym.Env, config: dict[str, Any]) -> ExploratoryPCN:
        return ExploratoryPCN(
            env=env,
            scaling_factor=config["scaling_factor"],
            learning_rate=config["learning_rate"],
            gamma=config["gamma"],
            batch_size=config["batch_size"],
            hidden_dim=config["hidden_dim"],
            log=False,
            seed=config["seed"],
            epsilon_start=config["epsilon_start"],
            epsilon_end=config["epsilon_end"],
            epsilon_decay_steps=config["epsilon_decay_steps"],
        )

    def train(
        self,
        agent: ExploratoryPCN,
        env: gym.Env,
        config: dict[str, Any],
        ref_point: np.ndarray,
        max_return: np.ndarray,
    ) -> None:
        agent.train(
            total_timesteps=config["total_timesteps"],
            eval_env=_evaluation_env(env),
            ref_point=ref_point,
            num_er_episodes=config["initial_episodes"],
            num_step_episodes=config["step_episodes"],
            num_model_updates=config["model_updates"],
            max_return=max_return,
            max_buffer_size=config["max_buffer_size"],
            num_points_pf=config["num_points_pf"],
            num_eval_weights_for_eval=config["num_eval_weights_for_eval"],
        )

    def select_action(
        self, agent: ExploratoryPCN, observation, preference: dict[str, Any]
    ) -> int:
        return agent._act(
            observation,
            preference["desired_return"],
            preference["desired_horizon"],
            eval_mode=True,
        )

    def save(self, agent: ExploratoryPCN, model_name: str) -> Path:
        agent.save(filename=model_name, save_dir=str(WEIGHTS_DIR))
        return Path("weights") / f"{model_name}{self.checkpoint_suffix}"

    def load(self, agent: ExploratoryPCN, checkpoint: Path) -> None:
        agent.load(str(checkpoint))

    def evaluate(
        self,
        agent: ExploratoryPCN,
        env: gym.Env,
        config: dict[str, Any],
        max_return: np.ndarray,
    ) -> dict[str, Any]:
        horizons = replay_horizons(agent, config["evaluation_episodes"])
        returns, replay_returns, distances = agent.evaluate(
            env, max_return, n=config["evaluation_episodes"]
        )
        return {
            "episodes": len(returns),
            "returns": np.asarray(returns).tolist(),
            "replay_returns": np.asarray(replay_returns).tolist(),
            "replay_horizons": horizons,
            "return_distances": np.asarray(distances).tolist(),
        }

    def evaluation_preference(
        self,
        training: dict[str, Any],
        evaluation: dict[str, Any],
        desired_horizon: int,
        weights: list[float] | None,
    ) -> dict[str, Any]:
        if weights is not None:
            raise ValueError("PCN evaluation uses desired returns, not objective weights.")
        replay_returns = np.asarray(evaluation["replay_returns"], dtype=np.float32)
        if replay_returns.ndim != 2 or replay_returns.shape[0] == 0:
            raise ValueError("PCN results need non-empty replay_returns.")
        if desired_horizon is None:
            horizons = evaluation.get("replay_horizons")
            if not horizons:
                raise ValueError(
                    "The results file has no replay_horizons; pass --desired-horizon."
                )
            desired_horizon = int(round(float(np.mean(horizons))))
        return {
            "desired_return": replay_returns.mean(axis=0),
            "desired_horizon": desired_horizon,
        }

    def advance_preference(
        self,
        preference: dict[str, Any],
        reward: np.ndarray,
        max_return: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "desired_return": np.clip(
                preference["desired_return"] - reward, None, max_return
            ),
            "desired_horizon": np.float32(
                max(preference["desired_horizon"] - 1, 1.0)
            ),
        }

    def comparison_config(self, training: dict[str, Any]) -> dict[str, Any]:
        config = dict(training)
        config.setdefault("epsilon_start", 0.2)
        config.setdefault("epsilon_end", 0.02)
        config.setdefault(
            "epsilon_decay_steps", max(1, int(training["total_timesteps"]))
        )
        return config

    def metadata(self, config: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "scaling_factor",
            "learning_rate",
            "gamma",
            "batch_size",
            "hidden_dim",
            "epsilon_start",
            "epsilon_end",
            "epsilon_decay_steps",
            "initial_episodes",
            "step_episodes",
            "model_updates",
            "max_buffer_size",
            "num_points_pf",
            "num_eval_weights_for_eval",
        )
        return {
            key: (
                config[key].tolist()
                if isinstance(config[key], np.ndarray)
                else config[key]
            )
            for key in keys
        }


class LCNAdapter(PCNAdapter):
    """Lorenz-conditioned network using the PCN-compatible training contract."""

    name = "lcn"

    def create_agent(self, env: gym.Env, config: dict[str, Any]) -> LCN:
        return QuietLCN(
            env=_NonClosingGymWrapper(env),
            scaling_factor=config["scaling_factor"],
            learning_rate=config["learning_rate"],
            gamma=config["gamma"],
            batch_size=config["batch_size"],
            hidden_dim=config["hidden_dim"],
            distance_ref=config["lcn_distance_ref"],
            lcn_lambda=config["lcn_lambda"],
            log=False,
            seed=config["seed"],
        )

    def train(
        self,
        agent: LCN,
        env: gym.Env,
        config: dict[str, Any],
        ref_point: np.ndarray,
        max_return: np.ndarray,
    ) -> None:
        agent.train(
            total_timesteps=config["total_timesteps"],
            eval_env=_evaluation_env(env),
            ref_point=ref_point,
            num_er_episodes=config["initial_episodes"],
            num_step_episodes=config["step_episodes"],
            num_model_updates=config["model_updates"],
            max_return=max_return,
            max_buffer_size=config["max_buffer_size"],
            num_points_pf=config["num_points_pf"],
            num_eval_weights_for_eval=config["num_eval_weights_for_eval"],
            cd_threshold=config["lcn_cd_threshold"],
        )

    def select_action(
        self, agent: LCN, observation, preference: dict[str, Any]
    ) -> int:
        agent.desired_return = preference["desired_return"]
        agent.desired_horizon = preference["desired_horizon"]
        return agent.eval(observation)

    def save(self, agent: LCN, model_name: str) -> Path:
        agent.save(filename=model_name, save_dir=str(WEIGHTS_DIR))
        return Path("weights") / f"{model_name}{self.checkpoint_suffix}"

    def load(self, agent: LCN, checkpoint: Path) -> None:
        agent.load(str(checkpoint))

    def comparison_config(self, training: dict[str, Any]) -> dict[str, Any]:
        config = dict(training)
        config.setdefault("lcn_distance_ref", "nondominated")
        config.setdefault("lcn_lambda", None)
        return config

    def metadata(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "scaling_factor": config["scaling_factor"].tolist(),
            "learning_rate": config["learning_rate"],
            "gamma": config["gamma"],
            "batch_size": config["batch_size"],
            "hidden_dim": config["hidden_dim"],
            "initial_episodes": config["initial_episodes"],
            "step_episodes": config["step_episodes"],
            "model_updates": config["model_updates"],
            "max_buffer_size": config["max_buffer_size"],
            "num_points_pf": config["num_points_pf"],
            "num_eval_weights_for_eval": config["num_eval_weights_for_eval"],
            "lcn_distance_ref": config["lcn_distance_ref"],
            "lcn_lambda": config["lcn_lambda"],
            "lcn_cd_threshold": config["lcn_cd_threshold"],
        }


class EnvelopeAdapter(MORLAdapter):
    name = "envelope"
    checkpoint_suffix = ".tar"

    def create_agent(self, env: gym.Env, config: dict[str, Any]) -> Envelope:
        smdp = config.get("smdp_discount", False)
        cls = SMDPEnvelope if smdp else Envelope
        extra = {"base_seconds": config.get("smdp_base_seconds", 5.0)} if smdp else {}
        return cls(
            env=ElapsedTimeRecorder(env) if smdp else env,
            **extra,
            learning_rate=config["learning_rate"],
            initial_epsilon=config["epsilon_start"],
            final_epsilon=config["epsilon_end"],
            epsilon_decay_steps=config["epsilon_decay_steps"],
            buffer_size=config["buffer_size"],
            batch_size=config["batch_size"],
            learning_starts=config["learning_starts"],
            gamma=config["gamma"],
            net_arch=[config["hidden_dim"], config["hidden_dim"]],
            log=False,
            seed=config["seed"],
        )

    def train(
        self,
        agent: Envelope,
        env: gym.Env,
        config: dict[str, Any],
        ref_point: np.ndarray,
        max_return: np.ndarray,
    ) -> None:
        del max_return
        agent.train(
            total_timesteps=config["total_timesteps"],
            eval_env=_evaluation_env(env),
            ref_point=ref_point,
            num_eval_weights_for_eval=config["num_eval_weights_for_eval"],
        )

    def select_action(
        self, agent: Envelope, observation, preference: dict[str, Any]
    ) -> int:
        return agent.eval(observation, preference["weights"])

    def save(self, agent: Envelope, model_name: str) -> Path:
        agent.save(
            save_replay_buffer=False,
            save_dir=str(WEIGHTS_DIR),
            filename=model_name,
        )
        return Path("weights") / f"{model_name}{self.checkpoint_suffix}"

    def load(self, agent: Envelope, checkpoint: Path) -> None:
        agent.load(str(checkpoint), load_replay_buffer=False)

    def evaluate(
        self,
        agent: Envelope,
        env: gym.Env,
        config: dict[str, Any],
        max_return: np.ndarray,
    ) -> dict[str, Any]:
        del max_return
        weights = np.asarray(config["evaluation_weights"], dtype=np.float32)
        returns = []
        for episode in range(config["evaluation_episodes"]):
            observation, _ = env.reset(seed=config["seed"] + episode)
            episode_return = np.zeros(agent.reward_dim, dtype=np.float64)
            done = False
            while not done:
                action = self.select_action(
                    agent, observation, {"weights": weights}
                )
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += reward
                done = bool(terminated or truncated)
            returns.append(episode_return.tolist())
        return {"episodes": len(returns), "returns": returns}

    def evaluation_preference(
        self,
        training: dict[str, Any],
        evaluation: dict[str, Any],
        desired_horizon: int,
        weights: list[float] | None,
    ) -> dict[str, Any]:
        del desired_horizon
        preference = weights or training.get("evaluation_weights")
        if preference is None:
            reward_dim = len(evaluation["returns"][0])
            preference = [1.0 / reward_dim] * reward_dim
        preference_array = np.asarray(preference, dtype=np.float32)
        if (
            preference_array.ndim != 1
            or not np.all(np.isfinite(preference_array))
            or np.any(preference_array < 0)
            or preference_array.sum() <= 0
        ):
            raise ValueError("Envelope weights must be finite, non-negative, and non-zero.")
        preference_array /= preference_array.sum()
        return {"weights": preference_array}

    def advance_preference(
        self,
        preference: dict[str, Any],
        reward: np.ndarray,
        max_return: np.ndarray,
    ) -> dict[str, Any]:
        del reward, max_return
        return preference

    def comparison_config(self, training: dict[str, Any]) -> dict[str, Any]:
        config = dict(training)
        config.setdefault("epsilon_start", 0.01)
        config.setdefault("epsilon_end", 0.01)
        config.setdefault("epsilon_decay_steps", config["total_timesteps"])
        config.setdefault("buffer_size", 1_000_000)
        config.setdefault("learning_starts", 100)
        return config

    def metadata(self, config: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "learning_rate",
            "gamma",
            "batch_size",
            "hidden_dim",
            "epsilon_start",
            "epsilon_end",
            "epsilon_decay_steps",
            "buffer_size",
            "learning_starts",
            "num_eval_weights_for_eval",
            "evaluation_weights",
        )
        metadata = {key: config[key] for key in keys}
        metadata["smdp_discount"] = bool(config.get("smdp_discount", False))
        metadata["smdp_base_seconds"] = config.get("smdp_base_seconds", 5.0)
        return metadata


ADAPTERS: dict[str, MORLAdapter] = {
    adapter.name: adapter
    for adapter in (PCNAdapter(), LCNAdapter(), EnvelopeAdapter())
}


def get_adapter(name: str) -> MORLAdapter:
    try:
        return ADAPTERS[name.lower()]
    except KeyError as error:
        raise ValueError(
            f"Unknown MORL algorithm {name!r}; choose from {', '.join(ADAPTERS)}."
        ) from error
