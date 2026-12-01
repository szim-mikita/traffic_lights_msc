import unittest

import gymnasium as gym
import numpy as np

import train_morl
from morl_adapters import (
    EnvelopeAdapter,
    LCNAdapter,
    PCNAdapter,
    _NonClosingGymWrapper,
    get_adapter,
)


class MORLAdapterTests(unittest.TestCase):
    def test_non_closing_wrapper_preserves_caller_owned_environment(self):
        class CloseTrackingEnv(gym.Env):
            closed = False

            def close(self):
                self.closed = True

        env = CloseTrackingEnv()

        _NonClosingGymWrapper(env).close()

        self.assertFalse(env.closed)

    def test_registered_algorithms_have_separate_adapter_implementations(self):
        self.assertIsInstance(get_adapter("pcn"), PCNAdapter)
        self.assertIsInstance(get_adapter("envelope"), EnvelopeAdapter)
        self.assertIsInstance(get_adapter("lcn"), LCNAdapter)
        with self.assertRaisesRegex(ValueError, "Unknown MORL algorithm"):
            get_adapter("unsupported")

    def test_envelope_comparison_preference_uses_normalized_weights(self):
        adapter = EnvelopeAdapter()

        preference = adapter.evaluation_preference(
            training={"evaluation_weights": [3.0, 1.0]},
            evaluation={"returns": [[1.0, 2.0]]},
            desired_horizon=7,
            weights=None,
        )

        np.testing.assert_allclose(preference["weights"], [0.75, 0.25])

    def test_envelope_comparison_weights_override_saved_defaults(self):
        adapter = EnvelopeAdapter()

        preference = adapter.evaluation_preference(
            training={"evaluation_weights": [0.9, 0.1]},
            evaluation={"returns": [[1.0, 2.0]]},
            desired_horizon=7,
            weights=[1.0, 3.0],
        )

        np.testing.assert_allclose(preference["weights"], [0.25, 0.75])

    def test_pcn_preference_comes_from_replay_returns(self):
        adapter = PCNAdapter()

        preference = adapter.evaluation_preference(
            training={},
            evaluation={
                "replay_returns": [[-2.0, -1.0], [-4.0, -3.0]]
            },
            desired_horizon=5,
            weights=None,
        )

        np.testing.assert_allclose(preference["desired_return"], [-3.0, -2.0])
        self.assertEqual(preference["desired_horizon"], 5)

    def test_lcn_comparison_action_updates_agent_preference_fields(self):
        adapter = LCNAdapter()

        class FakeLCN:
            def eval(self, observation):
                return int(observation[0])

        agent = FakeLCN()
        preference = {
            "desired_return": np.asarray([-1.0, -2.0]),
            "desired_horizon": 4.0,
        }

        action = adapter.select_action(agent, np.asarray([3]), preference)

        self.assertEqual(action, 3)
        np.testing.assert_array_equal(agent.desired_return, [-1.0, -2.0])
        self.assertEqual(agent.desired_horizon, 4.0)

    def test_lcn_training_evaluation_does_not_use_progress_counter(self):
        base_env = gym.Env()
        progress_env = train_morl.TrainingProgressWrapper(base_env, 10)

        class FakeLCN:
            def train(self, **kwargs):
                self.train_kwargs = kwargs

        agent = FakeLCN()
        config = {
            "total_timesteps": 10,
            "initial_episodes": 4,
            "step_episodes": 1,
            "model_updates": 1,
            "max_buffer_size": 10,
            "num_points_pf": 5,
            "num_eval_weights_for_eval": 2,
            "lcn_cd_threshold": 0.2,
        }

        LCNAdapter().train(
            agent, progress_env, config, np.zeros(2), np.ones(2)
        )

        self.assertIs(agent.train_kwargs["eval_env"], base_env)
        self.assertIs(agent.train_kwargs["eval_env"], progress_env.env)


if __name__ == "__main__":
    unittest.main()



class SMDPDiscountTests(unittest.TestCase):
    def test_stored_done_turns_gamma_into_gamma_to_the_elapsed_time(self):
        import morl_adapters
        from gymnasium import spaces

        class Stub(gym.Env):
            observation_space = spaces.Box(0, 1, shape=(2,), dtype=np.float32)
            action_space = spaces.Discrete(2)
            reward_space = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)

        recorder = morl_adapters.ElapsedTimeRecorder(Stub())
        agent = morl_adapters.SMDPEnvelope(env=recorder, gamma=0.99, log=False, per=False)
        recorder.last_elapsed_seconds = 12
        obs = np.zeros(2, dtype=np.float32)
        agent.replay_buffer.add(obs, 0, np.zeros(2), obs, False)
        recorder.last_elapsed_seconds = 5
        agent.replay_buffer.add(obs, 0, np.zeros(2), obs, False)
        recorder.last_elapsed_seconds = 5
        agent.replay_buffer.add(obs, 0, np.zeros(2), obs, True)
        dones = agent.replay_buffer.dones[:3, 0]
        self.assertAlmostEqual((1 - dones[0]) * 0.99, 0.99 ** (12 / 5), places=5)
        self.assertAlmostEqual(dones[1], 0.0, places=6)
        self.assertAlmostEqual(dones[2], 1.0, places=6)
