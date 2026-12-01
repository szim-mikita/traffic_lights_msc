import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_envs.envs.morl_env import ExplorationActionSpace
from morl_adapters import _epsilon_at_step, _evaluation_env
import train_morl


class StubMORLEnv(gym.Env):
    def __init__(self):
        self.action_space = ExplorationActionSpace(2)
        self.observation_space = spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        self.reward_space = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)
        self.reward_components = ("co2", "queue_length")
        self.reward_normalization = "normalized_average"
        self.reward_scales = np.asarray([10_000.0, 10.0], dtype=np.float32)

    def step(self, action):
        return action, 0.0, False, False, {}


class FakeAdapter:
    name = "pcn"

    def create_agent(self, _env, _config):
        return object()

    def train(self, _agent, _env, _config, _ref_point, _max_return):
        pass

    def save(self, _agent, model_name):
        return Path("weights") / f"{model_name}.pt"

    def evaluate(self, _agent, _env, _config, _max_return):
        returns = [[-1.0, -0.5], [-1.0, -0.5]]
        return {
            "episodes": len(returns),
            "returns": returns,
            "replay_returns": [[-0.8, -0.4], [-0.8, -0.4]],
            "return_distances": [0.2, 0.2],
        }

    def metadata(self, _config):
        return {
            "scaling_factor": [1.0, 1.0, 1.0],
            "learning_rate": 1e-3,
            "gamma": 1.0,
            "batch_size": 8,
            "hidden_dim": 16,
            "epsilon_start": 0.25,
            "epsilon_end": 0.05,
            "epsilon_decay_steps": 12,
            "initial_episodes": 4,
            "step_episodes": 1,
            "model_updates": 1,
            "max_buffer_size": 100,
            "num_points_pf": 100,
            "num_eval_weights_for_eval": 50,
            "epsilon_schedule_steps": 8,
            "epsilon_exploration_actions": 3,
            "policy_actions": 5,
        }


class TrainMORLTests(unittest.TestCase):
    def test_lcn_lambda_is_required_and_bounded_for_lambda_lorenz(self):
        train_args = {
            "env": StubMORLEnv(),
            "total_timesteps": 16,
            "scaling_factor": np.ones(3, dtype=np.float32),
            "max_return": np.ones(2, dtype=np.float32),
            "ref_point": -np.ones(2, dtype=np.float32),
            "initial_episodes": 4,
            "step_episodes": 1,
            "model_updates": 1,
            "batch_size": 8,
            "hidden_dim": 16,
            "learning_rate": 1e-3,
            "gamma": 1.0,
            "seed": 7,
            "model_name": "lcn_test",
            "algorithm": "lcn",
            "lcn_distance_ref": "lambda_lorenz",
        }

        with self.assertRaisesRegex(ValueError, "lcn_lambda is required"):
            train_morl.run_train(**train_args)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            train_morl.run_train(**train_args, lcn_lambda=1.1)

    def test_default_settings_match_scaled_sum_returns(self):
        scaling, max_return, ref_point = train_morl.default_morl_settings(
            ("co2", "throughput"), simulation_time=900
        )
        self.assertEqual(len(scaling), 3)
        self.assertAlmostEqual(scaling[0], 1 / 900)
        self.assertAlmostEqual(scaling[-1], 1 / 180)
        self.assertEqual(max_return, [0.0, 9000.0])
        self.assertEqual(ref_point, [-90000.0, 0.0])
        self.assertEqual(train_morl.DEFAULT_GAMMA["envelope"], 0.99)

    def test_episode_log_writes_one_json_line_per_episode(self):
        class TwoStepEnv(StubMORLEnv):
            def reset(self, seed=None, options=None):
                self.t = 0
                return np.zeros(1, dtype=np.float32), {}

            def step(self, action):
                self.t += 1
                done = self.t == 2
                info = {"episode_kpis": {"total_waiting_vehicle_seconds": 5.0}} if done else {}
                return np.zeros(1, dtype=np.float32), np.asarray([-1.0, -2.0]), False, done, info

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "live" / "run.jsonl"
            env = train_morl.EpisodeLogWrapper(TwoStepEnv(), path, total_timesteps=4)
            for _ in range(2):
                env.reset()
                env.step(0)
                env.step(0)
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["episode"] for r in records], [1, 2])
        self.assertEqual(records[1]["global_step"], 4)
        self.assertEqual(records[0]["return"], {"co2": -2.0, "queue_length": -4.0})
        self.assertEqual(records[0]["kpis"]["total_waiting_vehicle_seconds"], 5.0)

    def test_epsilon_schedule_decays_linearly_and_clamps_at_end(self):
        self.assertEqual(_epsilon_at_step(0, 0.2, 0.02, 10), 0.2)
        self.assertAlmostEqual(_epsilon_at_step(5, 0.2, 0.02, 10), 0.11)
        self.assertAlmostEqual(
            _epsilon_at_step(20, 0.2, 0.02, 10), 0.02
        )

    def test_training_progress_counts_actions_and_preserves_step_result(self):
        env = StubMORLEnv()
        progress_env = train_morl.TrainingProgressWrapper(env, total_timesteps=2)
        progress_env.interactive = False
        self.assertIs(progress_env.evaluation_env, env)
        self.assertIs(_evaluation_env(progress_env), env)
        output = io.StringIO()

        with redirect_stdout(output):
            result = progress_env.step(1)

        self.assertEqual(result[0], 1)
        self.assertFalse(result[2])
        self.assertEqual(progress_env.steps, 1)
        self.assertIn("Training action steps: 1/2", output.getvalue())

    def test_run_train_saves_model_and_evaluation_results(self):
        env = StubMORLEnv()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(train_morl, "get_adapter", return_value=FakeAdapter()):
                train_morl.run_train(
                    env=env,
                    total_timesteps=16,
                    scaling_factor=np.ones(3, dtype=np.float32),
                    max_return=np.ones(2, dtype=np.float32),
                    ref_point=-np.ones(2, dtype=np.float32),
                    initial_episodes=4,
                    step_episodes=1,
                    model_updates=1,
                    batch_size=8,
                    hidden_dim=16,
                    learning_rate=1e-3,
                    gamma=1.0,
                    seed=7,
                    model_name="catalogue_test",
                    results_dir=directory,
                    epsilon_start=0.25,
                    epsilon_end=0.05,
                    epsilon_decay_steps=12,
                )

            date_folder = datetime.now(timezone.utc).date().isoformat()
            results_path = (
                Path(directory) / date_folder / "catalogue_test_results.json"
            )
            results = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(
                results["environment"]["reward_components"],
                ["co2", "queue_length"],
            )
            self.assertEqual(results["evaluation"]["episodes"], 2)
            self.assertEqual(results["evaluation"]["returns"][0], [-1.0, -0.5])
            self.assertEqual(results["training"]["algorithm"], "pcn")
            self.assertEqual(results["training"]["epsilon_start"], 0.25)
            self.assertEqual(results["training"]["epsilon_end"], 0.05)
            self.assertEqual(results["training"]["epsilon_decay_steps"], 12)
            self.assertEqual(results["training"]["epsilon_schedule_steps"], 8)
            self.assertEqual(
                results["training"]["random_phase_exploration_probability"],
                0.25,
            )


if __name__ == "__main__":
    unittest.main()
