import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import mo_gymnasium
import numpy as np
from morl_baselines.multi_policy.pcn.pcn import PCN

from gym_envs.envs import morl_env


SUMO_ASSETS = Path(__file__).resolve().parents[1] / "sumo_files" / "AI_agens_konyvtar"


class TrafficMORLEnvTests(unittest.TestCase):
    def _make_env(self, **kwargs):
        simulation_time = kwargs.pop("simulation_time", 60)
        with patch.object(morl_env.sumolib, "checkBinary", return_value="sumo"):
            return morl_env.TrafficMORLEnv(
                net_file=SUMO_ASSETS / "mega_catalogue_final.net.xml",
                logic_json_file=SUMO_ASSETS / "traffic_lights.json",
                detector_file=SUMO_ASSETS / "mega_catalogue_final.detectors.add.xml",
                traffic_light_id="R3C2_C",
                simulation_time=simulation_time,
                **kwargs,
            )

    def test_catalogue_builds_discrete_morl_agent_and_random_routes(self):
        env = self._make_env()
        try:
            self.assertEqual(env.action_space.n, 13)
            self.assertEqual(env.observation_space["occupancy"].shape, (8,))
            self.assertEqual(env.reward_space.shape, (2,))
            self.assertEqual(env.agent.jid, "R3C2_C")
            self.assertEqual(
                env._actuated_program_logic.type,
                morl_env.traci.constants.TRAFFICLIGHT_TYPE_ACTUATED,
            )

            route_file = env.generate_random_traffic(
                flow_range=(600, 600), duration=60, seed=7
            )
            trips = ET.parse(route_file).getroot().findall("trip")
            self.assertGreater(len(trips), 0)
            self.assertTrue(all(trip.get("departLane") is not None for trip in trips))

            wrapped_env = mo_gymnasium.wrappers.MORecordEpisodeStatistics(
                gym.wrappers.FlattenObservation(env)
            )
            agent = PCN(
                env=wrapped_env,
                scaling_factor=np.ones(3, dtype=np.float32),
                log=False,
                seed=7,
            )
            self.assertEqual(agent.action_dim, 13)
            self.assertEqual(agent.reward_dim, 2)
            # 12-way one-hot phase + timer + 4 x 8 detector features
            # (occupancy, flow, speed, time since the lane's last green)
            self.assertEqual(wrapped_env.observation_space.shape, (45,))
        finally:
            env.close()

    def test_exploration_action_space_uses_actuated_and_random_phase_mix(self):
        action_space = morl_env.ExplorationActionSpace(
            phase_count=4, actuated_probability=0.75
        )
        action_space.seed(23)

        actions = [action_space.sample() for _ in range(10_000)]

        self.assertAlmostEqual(
            action_space.actuated_samples / len(actions),
            0.75,
            delta=0.03,
        )
        self.assertEqual(action_space.random_phase_samples, 10_000 - action_space.actuated_samples)
        self.assertTrue(all(action in range(4) for action in actions if action != 4))

    def test_reset_and_step_return_gymnasium_morl_values(self):
        env = self._make_env(
            reward_components=("co2", "time_in_state_penalty"),
            reward_normalization="average",
        )
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight,
                "setRedYellowGreenState",
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
        ):
            try:
                observation, reset_info = env.reset(seed=3)
                self.assertEqual(reset_info["traffic_light_id"], "R3C2_C")
                self.assertTrue(env.observation_space.contains(observation))

                with patch.object(
                    env.agent,
                    "collect_measurements",
                    return_value={
                        "co2": -100.0,
                        "throughput": 1.0,
                        "average_speed": 5.0,
                        "waiting_time": -2.0,
                        "queue_length": -1.0,
                    },
                ):
                    observation, reward, terminated, truncated, info = env.step(1)

                self.assertTrue(env.observation_space.contains(observation))
                self.assertEqual(reward.shape, (2,))
                self.assertTrue(np.all(np.isfinite(reward)))
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertEqual(
                    info["elapsed_seconds"],
                    5
                    + sum(
                        duration
                        for duration, _ in env.agent.transitions[(0, 1)]
                    )
                    + 5,
                )
                # Transition seconds are part of the action's cost by default.
                self.assertEqual(info["measured_seconds"], info["elapsed_seconds"])
                self.assertEqual(env.agent.current_logic_idx, 1)
            finally:
                env.close()

    def test_state_penalty_stays_finite_for_long_phases(self):
        env = self._make_env(
            reward_components=("time_in_state_penalty",),
            reward_normalization="average",
        )
        try:
            env.agent.phase_timer = 100_000

            reward = env._reward_for_metrics(
                {
                    "co2": 0.0,
                    "throughput": 0.0,
                    "average_speed": 0.0,
                    "waiting_time": 0.0,
                    "queue_length": 0.0,
                }
            )

            self.assertTrue(np.all(np.isfinite(reward)))
            self.assertEqual(reward.tolist(), [-morl_env.MAX_STATE_PENALTY])
        finally:
            env.close()

    def test_state_penalty_is_sigmoid_shaped_and_saturating(self):
        env = self._make_env(
            reward_components=("time_in_state_penalty",),
            reward_normalization="average",
        )
        try:
            metrics = {
                "co2": 0.0,
                "throughput": 0.0,
                "average_speed": 0.0,
                "waiting_time": 0.0,
                "queue_length": 0.0,
            }
            costs = []
            for phase_timer in (45, 55, 65, 75):
                env.agent.phase_timer = phase_timer
                costs.append(-env._reward_for_metrics(metrics)[0])

            self.assertEqual(costs[0], 0.0)
            self.assertGreater(costs[1], costs[0])
            self.assertGreater(costs[2], costs[1])
            self.assertGreater(costs[3], costs[2])
            self.assertLess(costs[3] - costs[2], costs[2] - costs[1])
        finally:
            env.close()

    def test_step_does_not_exceed_episode_time_limit(self):
        env = self._make_env(simulation_time=8)
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight,
                "setRedYellowGreenState",
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
            patch.object(
                env.agent,
                "collect_measurements",
                return_value={
                    "co2": -100.0,
                    "throughput": 1.0,
                    "average_speed": 5.0,
                    "waiting_time": -2.0,
                    "queue_length": -1.0,
                },
            ),
        ):
            try:
                env.reset(seed=5)
                _, _, terminated, truncated, _ = env.step(0)
                self.assertFalse(terminated or truncated)
                _, _, terminated, truncated, info = env.step(0)

                # The horizon is a time-limit truncation, not a terminal state.
                self.assertFalse(terminated)
                self.assertTrue(truncated)
                self.assertIn("episode_kpis", info)
                self.assertEqual(info["elapsed_seconds"], 3)
                self.assertEqual(env.current_step, 8)
            finally:
                env.close()

    def test_terminal_transition_still_returns_measured_reward(self):
        env = self._make_env(simulation_time=2, min_green_time=1)
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight,
                "setRedYellowGreenState",
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
            patch.object(
                env.agent,
                "collect_measurements",
                return_value={
                    "co2": -100.0,
                    "throughput": 1.0,
                    "average_speed": 5.0,
                    "waiting_time": -2.0,
                    "queue_length": -1.0,
                },
            ),
        ):
            try:
                env.reset(seed=6)
                _, reward, terminated, truncated, info = env.step(1)

                self.assertTrue(truncated)
                self.assertEqual(info["elapsed_seconds"], 2)
                self.assertEqual(info["measured_seconds"], 2)
                self.assertTrue(np.all(np.isfinite(reward)))
                self.assertTrue(env.agent.is_transitioning)
            finally:
                env.close()

    def test_fixed_time_program_uses_native_signal_without_agent_overrides(self):
        env = self._make_env(reward_components=("co2", "queue_length"))
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight,
                "setRedYellowGreenState",
            ) as set_state,
            patch.object(
                morl_env.traci.trafficlight, "setProgram"
            ) as set_program,
            patch.object(
                morl_env.traci.trafficlight,
                "getProgram",
                return_value="0",
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
            patch.object(
                env.agent,
                "collect_measurements",
                return_value={
                    "co2": -100.0,
                    "throughput": 1.0,
                    "average_speed": 5.0,
                    "waiting_time": -2.0,
                    "queue_length": -1.0,
                },
            ),
        ):
            try:
                env.reset(seed=9)
                env.activate_fixed_time_program()
                self.assertEqual(
                    env._fixed_program_phase_kinds,
                    {
                        0: "main",
                        1: "transition",
                        2: "main",
                        3: "transition",
                        4: "transition",
                    },
                )
                _, reward, terminated, truncated, info = env.step_fixed_time()

                set_program.assert_called_once_with("R3C2_C", "0")
                self.assertEqual(set_state.call_count, 1)
                self.assertEqual(reward.shape, (2,))
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info["signal_program"], "0")
                self.assertEqual(info["elapsed_seconds"], 5)
                self.assertEqual(env.current_step, 5)
            finally:
                env.close()

    def test_actuated_action_hands_control_back_at_next_catalogue_green(self):
        env = self._make_env(
            reward_components=("co2", "queue_length"),
            reward_normalization="average",
        )
        start_phase = env._actuated_main_phase_indices[0]
        transition_phase = next(
            index
            for index, (source, target, is_main) in env._actuated_phase_metadata.items()
            if source == 0 and target == 1 and not is_main
        )
        target_phase = env._actuated_main_phase_indices[1]
        metrics = {
            "co2": -100.0,
            "throughput": 1.0,
            "average_speed": 5.0,
            "waiting_time": -2.0,
            "queue_length": -1.0,
        }
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight, "setRedYellowGreenState"
            ) as set_state,
            patch.object(morl_env.traci.trafficlight, "setProgramLogic") as set_logic,
            patch.object(morl_env.traci.trafficlight, "setProgram") as set_program,
            patch.object(morl_env.traci.trafficlight, "setPhase") as set_phase,
            patch.object(
                morl_env.traci.trafficlight,
                "getPhase",
                side_effect=(start_phase, transition_phase, target_phase),
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
            patch.object(env.agent, "collect_measurements", return_value=metrics),
        ):
            try:
                env.reset(seed=11)
                observation, reward, terminated, truncated, info = env.step(
                    env.actuated_action
                )

                set_logic.assert_called_once_with(
                    "R3C2_C", env._actuated_program_logic
                )
                set_program.assert_called_once_with(
                    "R3C2_C", env._actuated_program_id
                )
                set_phase.assert_called_once_with("R3C2_C", start_phase)
                self.assertEqual(set_state.call_count, 2)
                self.assertEqual(int(np.argmax(observation["phase"])), 1)
                self.assertEqual(env.agent.phase_timer, 1)
                self.assertEqual(info["control_mode"], "sumo_actuated")
                self.assertEqual(info["elapsed_seconds"], 3)
                self.assertEqual(info["measured_seconds"], 3)
                self.assertEqual(reward.shape, (2,))
                self.assertFalse(terminated)
                self.assertFalse(truncated)
            finally:
                env.close()

    def test_signal_trace_records_actual_state_each_simulation_second(self):
        env = self._make_env(reward_components=("co2", "queue_length"))
        env.record_signal_trace = True
        main_state = env.agent.states[0]
        transition_state = env.agent.transitions[(0, 1)][0][1]
        target_state = env.agent.states[1]

        def signal_for_time():
            if env.current_step <= env.min_green_time:
                return main_state
            if env.current_step <= env.min_green_time + sum(
                duration for duration, _ in env.agent.transitions[(0, 1)]
            ):
                return transition_state
            return target_state

        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(
                morl_env.traci.trafficlight,
                "setRedYellowGreenState",
            ),
            patch.object(
                morl_env.traci.trafficlight, "setProgram"
            ),
            patch.object(
                morl_env.traci.trafficlight,
                "getRedYellowGreenState",
                side_effect=lambda _jid: signal_for_time(),
            ),
            patch.object(
                morl_env.traci.trafficlight,
                "getProgram",
                return_value="0",
            ),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation,
                "getMinExpectedNumber",
                return_value=1,
            ),
            patch.object(
                env.agent,
                "collect_measurements",
                return_value={
                    "co2": -100.0,
                    "throughput": 1.0,
                    "average_speed": 5.0,
                    "waiting_time": -2.0,
                    "queue_length": -1.0,
                },
            ),
            patch.object(
                morl_env.traci.lane,
                "getCO2Emission",
                return_value=0.0,
            ),
            patch.object(
                morl_env.traci.lane,
                "getLastStepHaltingNumber",
                return_value=0,
            ),
            patch.object(
                morl_env.traci.lane,
                "getLastStepVehicleIDs",
                return_value=[],
            ),
            patch.object(
                morl_env.traci.inductionloop,
                "getLastStepVehicleNumber",
                return_value=0,
            ),
            patch.object(
                morl_env.traci.inductionloop,
                "getLastStepMeanSpeed",
                return_value=0.0,
            ),
            patch.object(
                morl_env.traci.inductionloop,
                "getLastStepOccupancy",
                return_value=0.0,
            ),
        ):
            try:
                env.reset(seed=10)
                env.step(1)

                self.assertEqual(
                    [(point["time"], point["kind"]) for point in env.signal_trace],
                    [
                        (0, "main"),
                        (1, "main"),
                        (2, "main"),
                        (3, "main"),
                        (4, "main"),
                        (5, "main"),
                        (6, "transition"),
                        (7, "transition"),
                        (8, "transition"),
                        (9, "transition"),
                        (10, "main"),
                        (11, "main"),
                        (12, "main"),
                        (13, "main"),
                        (14, "main"),
                    ],
                )
            finally:
                env.close()

    def test_scaled_sum_return_is_total_cost_independent_of_action_count(self):
        env = self._make_env(
            reward_components=("co2", "queue_length"), simulation_time=60
        )
        metrics = {
            "co2": -100.0,
            "throughput": 1.0,
            "average_speed": 5.0,
            "waiting_time": -2.0,
            "queue_length": -1.0,
        }
        with (
            patch.object(morl_env.traci, "start"),
            patch.object(morl_env.traci, "close"),
            patch.object(morl_env.traci, "load"),
            patch.object(morl_env.traci.trafficlight, "setRedYellowGreenState"),
            patch.object(morl_env.traci, "simulationStep"),
            patch.object(morl_env.TrafficMORLEnv, "_record_kpis"),
            patch.object(
                morl_env.traci.simulation, "getMinExpectedNumber", return_value=1
            ),
            patch.object(env.agent, "collect_measurements", return_value=metrics),
        ):
            try:
                returns = {}
                for policy in ("stay", "switch"):
                    env.reset(seed=1)
                    total, done, action = np.zeros(2), False, 0
                    while not done:
                        if policy == "switch":
                            action = (action + 1) % env.action_space.phase_count
                        _, reward, terminated, truncated, _ = env.step(action)
                        total += reward
                        done = terminated or truncated
                    returns[policy] = total
                expected = np.asarray([-100.0 * 60 / 10_000.0, -1.0 * 60 / 10.0])
                # Same per-second cost gives the same return, however many actions.
                np.testing.assert_allclose(returns["stay"], expected, rtol=1e-5)
                np.testing.assert_allclose(returns["switch"], expected, rtol=1e-5)
            finally:
                env.close()

    def test_catalogue_has_no_conflicting_priority_greens(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "fix_conflicting_greens",
            Path(__file__).resolve().parents[1] / "tools" / "fix_conflicting_greens.py",
        )
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        net = morl_env.sumolib.net.readNet(
            str(SUMO_ASSETS / "mega_catalogue_final.net.xml"), withInternal=True
        )
        node, connections = tool.tls_connections(net, "R3C2_C")
        program = morl_env.load_traffic_light_program(
            SUMO_ASSETS / "traffic_lights.json", "R3C2_C"
        )
        states = list(program.states.values()) + [
            state for seq in program.transition_sequences.values() for _, state in seq
        ]
        for state in states:
            fixed, unresolved = tool.fix_state(state, node, connections)
            self.assertEqual(fixed, state)
            self.assertEqual(unresolved, [])

    def test_insertion_backlog_counts_as_queued_and_idling(self):
        env = self._make_env(reward_components=("co2", "queue_length"))
        lanes = env.agent.incoming_lanes
        try:
            with (
                patch.object(morl_env.traci.inductionloop, "getLastStepVehicleNumber", return_value=0),
                patch.object(morl_env.traci.inductionloop, "getLastStepMeanSpeed", return_value=0.0),
                patch.object(morl_env.traci.inductionloop, "getLastStepOccupancy", return_value=0.0),
                patch.object(morl_env.traci.lane, "getLastStepVehicleIDs", return_value=[]),
                patch.object(morl_env.traci.lane, "getMaxSpeed", return_value=13.9),
                patch.object(morl_env.traci.lane, "getCO2Emission", return_value=0.0),
                patch.object(morl_env.traci.lane, "getLastStepHaltingNumber", return_value=1),
                patch.object(
                    morl_env.traci.simulation,
                    "getPendingVehicles",
                    return_value=["a", "b", "c"],
                ),
                patch.object(
                    morl_env.traci.vehicle,
                    "getRoute",
                    side_effect=lambda v: (
                        [lanes[0].rsplit("_", 1)[0], "x"] if v != "c" else ["elsewhere"]
                    ),
                ),
            ):
                env.current_step = 0
                backlog = sum(env._update_insertion_backlog().values())
                metrics = env.agent.collect_measurements(backlog)
            self.assertEqual(backlog, 2)
            self.assertEqual(metrics["queue_length"], -(len(lanes) + 2))
            self.assertAlmostEqual(metrics["co2"], -2 * morl_env.IDLE_CO2_MG_PER_S)
        finally:
            env.close()

    def test_main_and_side_road_are_split_by_edge_priority(self):
        env = self._make_env(reward_components=("main_waiting", "side_max_wait"))
        try:
            self.assertEqual(env._main_edges, {"e32_main_e", "e32_main_w"})
            self.assertEqual(env._side_edges, {"e32_side_n", "e32_side_s"})
            self.assertEqual(len(env._main_lanes), 6)
            self.assertEqual(len(env._side_lanes), 2)
            self.assertEqual(env.observation_space["since_green"].shape, (8,))
            self.assertTrue(all(env._detector_links))
        finally:
            env.close()

    def test_observation_history_stacks_previous_detector_features(self):
        env = self._make_env(reward_components=("co2", "queue_length"), observation_history=3)
        try:
            self.assertEqual(env.observation_space["history"].shape, (2 * 3 * 8,))
            env._history.clear()
            first = env._observation()
            self.assertEqual(first["history"].shape, (48,))
            self.assertFalse(first["history"].any())
            env.agent.steps_measured = 1
            env.agent.detector_flow[:] = 2.0
            env._observation()
            third = env._observation()
            # oldest first: [zeros from the first call, flow 2.0 from the second]
            self.assertEqual(float(third["history"][24 + 8]), 2.0)
        finally:
            env.close()

    def test_sumo_backend_is_selectable_and_defaults_to_traci(self):
        import traci as traci_module

        try:
            self.assertIs(morl_env.set_sumo_backend("traci"), traci_module)
            with self.assertRaises(ValueError):
                morl_env.set_sumo_backend("unknown")
            with self.assertRaises(ValueError):
                self._make_env(render_mode="gui", sumo_backend="libsumo")
        finally:
            morl_env.set_sumo_backend("traci")

    def test_gui_mode_starts_sumo_without_manual_play(self):
        env = self._make_env(render_mode="gui")
        try:
            args = env._sumo_args(Path("/tmp/routes.rou.xml"), 60, 7)
            self.assertIn("--start", args)
            self.assertIn(str(env._runtime_detector_file), args)
            runtime_detector = ET.parse(env._runtime_detector_file).getroot()
            self.assertTrue(
                all(
                    Path(detector.get("file")).parent
                    == Path(env._temporary_sumo_dir.name)
                    for detector in runtime_detector
                    if detector.tag == "inductionLoop"
                )
            )

            headless_env = self._make_env(render_mode="console")
            try:
                headless_args = headless_env._sumo_args(
                    Path("/tmp/routes.rou.xml"), 60, 7
                )
                self.assertNotIn("--start", headless_args)
            finally:
                headless_env.close()
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
