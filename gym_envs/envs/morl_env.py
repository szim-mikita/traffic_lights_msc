"""MORL traffic control using catalogue SUMO assets and generated traffic."""

from __future__ import annotations

import json
import os
import random
import tempfile
import warnings
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import numpy as np
import sumolib
import traci
from gymnasium import spaces

from .traffic_lights_parser import load_traffic_light_program

MO_REWARD_COMPONENTS = (
    "co2",
    "throughput",
    "average_speed",
    "waiting_time",
    "queue_length",
    "time_in_state_penalty",
    "main_waiting",
    "side_max_wait",
)

MO_REWARD_DEFAULT_SCALES = {
    "co2": 10_000.0,
    "throughput": 1.0,
    "average_speed": 13.89,
    "waiting_time": 60.0,
    "queue_length": 10.0,
    "time_in_state_penalty": 1.0,
    "main_waiting": 10.0,
    "side_max_wait": 60.0,
}

# Main-road vs side-road objectives. Approaches with the highest SUMO edge
# priority at the junction are the main road, all others the side road.
#   main_waiting:  -(halted + not-yet-inserted vehicles on main approaches)
#                  per second; its episode sum is the main road's total waiting.
#   side_max_wait: -(longest current wait of any side-road vehicle, s) per
#                  second, counting time spent unable to enter as waiting; its
#                  episode sum grows quickly when the side road is starved.
JUNCTION_OBJECTIVES = ("main_waiting", "side_max_wait")

MAX_STATE_PENALTY = 100.0

# CO2 of a stopped passenger car in SUMO's default emission model (HBEFA),
# measured on this network: median 1521 mg/s over 3153 halted vehicle-seconds.
IDLE_CO2_MG_PER_S = 1521.0

# SUMO connection backend. ``traci`` talks to a separate SUMO process over a
# socket (needed for sumo-gui); ``libsumo`` runs SUMO inside this Python
# process with the same API and is much faster. All SUMO calls in this module
# go through the module-level name ``traci``, which ``set_sumo_backend``
# rebinds. Only one simulation can be open at a time either way.
SUMO_BACKENDS = ("traci", "libsumo")
DEFAULT_SUMO_BACKEND = os.environ.get("SUMO_BACKEND", "traci")
_traci_module = traci


def set_sumo_backend(name: str):
    """Select the module used for all SUMO calls and return it."""
    global traci
    if name not in SUMO_BACKENDS:
        raise ValueError(f"sumo_backend must be one of {', '.join(SUMO_BACKENDS)}.")
    if name == "libsumo":
        try:
            import libsumo
        except ImportError as error:
            raise ImportError(
                "sumo_backend='libsumo' needs the libsumo package matching the "
                "installed SUMO version (pip install libsumo==<SUMO version>)."
            ) from error
        traci = libsumo
    else:
        traci = _traci_module
    return traci

# How the per-second objective values of one action interval become its reward.
# ``scaled_sum`` (default) and ``sum`` add up every simulated second, so the
# episode return equals the episode's total cost whatever the number or length
# of actions. The averaging modes are kept only to reproduce old runs: they make
# the return depend on the number of actions and reward frequent switching.
REWARD_NORMALIZATIONS = ("scaled_sum", "sum", "average", "normalized_average")
AVERAGING_NORMALIZATIONS = ("average", "normalized_average")

EPISODE_KPI_NAMES = (
    "simulated_seconds",
    "total_waiting_vehicle_seconds",
    "mean_queue_vehicles",
    "total_co2_g",
    "arrived_vehicles",
    "departed_vehicles",
    "teleports",
    "collisions",
    "vehicles_remaining",
    "backlog_vehicle_seconds",
    "total_co2_incl_backlog_g",
    "main_waiting_vehicle_seconds",
    "side_waiting_vehicle_seconds",
    "side_max_wait_s",
    "mean_speed_mps",
    "throughput_veh_per_h",
)


class ExplorationActionSpace(spaces.Discrete):
    """Discrete phase actions plus a detector-actuated exploration action."""

    def __init__(
        self, phase_count: int, actuated_probability: float = 0.75
    ) -> None:
        super().__init__(phase_count + 1)
        self.phase_count = phase_count
        self.set_actuated_probability(actuated_probability)
        self.actuated_samples = 0
        self.random_phase_samples = 0

    def set_actuated_probability(self, probability: float) -> None:
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("actuated_probability must be between 0 and 1.")
        self.actuated_probability = float(probability)

    def sample(self, mask=None, probability=None):
        if mask is not None or probability is not None:
            return super().sample(mask=mask, probability=probability)
        if self.np_random.random() < self.actuated_probability:
            self.actuated_samples += 1
            return self.phase_count
        self.random_phase_samples += 1
        return int(self.np_random.integers(self.phase_count))

    def reset_sample_counts(self) -> None:
        self.actuated_samples = 0
        self.random_phase_samples = 0


class TrafficAgent:
    """Per-junction controller and measurement state, adapted to catalogue phases."""

    def __init__(
        self,
        junction_id: str,
        states: dict[int, str],
        transitions: dict[tuple[int, int], list[tuple[int, str]]],
        detectors: Sequence[str],
        incoming_lanes: Sequence[str],
        measure_during_transition: bool = False,
    ):
        self.jid = junction_id
        self.states = states
        self.transitions = transitions
        self.detectors = list(detectors)
        self.incoming_lanes = list(incoming_lanes)
        self.measure_during_transition = measure_during_transition
        self.action_space = spaces.Discrete(len(states))
        detector_count = max(1, len(self.detectors))
        self.observation_space = spaces.Dict(
            OrderedDict(
                [
                    (
                        "phase",
                        spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(len(states),),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "phase_timer",
                        spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
                    ),
                    (
                        "occupancy",
                        spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(detector_count,),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "flow",
                        spaces.Box(
                            low=0.0,
                            high=np.inf,
                            shape=(detector_count,),
                            dtype=np.float32,
                        ),
                    ),
                    (
                        "speed",
                        spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(detector_count,),
                            dtype=np.float32,
                        ),
                    ),
                ]
            )
        )
        self._state_positions = {
            index: position for position, index in enumerate(sorted(states))
        }
        self.reset_logic()
        self.reset_step_metrics()
        self.reset_episode_measurements()

    def reset_episode_measurements(self) -> None:
        """Forget vehicles seen on the approaches (call at every episode start)."""
        self._previous_lane_vehicles: set[str] = set()

    def reset_logic(self) -> None:
        self.current_logic_idx = min(self.states)
        self.target_logic_idx = self.current_logic_idx
        self.transition_queue: list[tuple[int, str]] = []
        self.transition_cursor = 0
        self.transition_steps_remaining = 0
        self.is_transitioning = False
        self.phase_timer = 0

    def reset_step_metrics(self) -> None:
        self.steps_measured = 0
        self.detector_flow = np.zeros(len(self.detectors), dtype=np.float64)
        self.detector_occupancy = np.zeros(len(self.detectors), dtype=np.float64)
        self.detector_speed = np.zeros(len(self.detectors), dtype=np.float64)
        self._last_metrics = {
            "co2": 0.0,
            "throughput": 0.0,
            "average_speed": 0.0,
            "waiting_time": 0.0,
            "queue_length": 0.0,
        }

    def set_target_phase(self, target_idx: int) -> None:
        if target_idx == self.current_logic_idx:
            self.target_logic_idx = target_idx
            return
        key = (self.current_logic_idx, target_idx)
        if key not in self.transitions:
            raise ValueError(
                f"Invalid transition from state {self.current_logic_idx} to {target_idx}."
            )
        self.target_logic_idx = target_idx
        self.phase_timer = 0
        self.transition_queue = self.transitions[key]
        self.transition_cursor = 0
        self.transition_steps_remaining = 0
        self.is_transitioning = True

    def update_logic(self) -> bool:
        """Advance one simulated second and return whether it is transition time."""
        if not self.is_transitioning:
            traci.trafficlight.setRedYellowGreenState(
                self.jid, self.states[self.current_logic_idx]
            )
            self.phase_timer += 1
            return False

        if self.transition_steps_remaining:
            self.transition_steps_remaining -= 1
            return True

        if self.transition_cursor < len(self.transition_queue):
            duration, state = self.transition_queue[self.transition_cursor]
            traci.trafficlight.setRedYellowGreenState(self.jid, state)
            self.transition_cursor += 1
            self.transition_steps_remaining = duration - 1
            return True

        self.is_transitioning = False
        self.current_logic_idx = self.target_logic_idx
        self.phase_timer = 0
        traci.trafficlight.setRedYellowGreenState(
            self.jid, self.states[self.current_logic_idx]
        )
        self.phase_timer += 1
        return False

    def collect_measurements(self, backlog_vehicles: int = 0) -> dict[str, float]:
        """Per-second objective values for this junction.

        ``backlog_vehicles`` are vehicles that should already be driving on
        the approaches but could not be inserted because the lanes are full.
        They count as halted vehicles (queue) idling in place (CO2); without
        this, blocking an approach hides its demand and looks cheap.
        """
        vehicle_counts = []
        speeds = []
        occupancy = []
        halting = []
        for detector in self.detectors:
            count = traci.inductionloop.getLastStepVehicleNumber(detector)
            speed = max(0.0, traci.inductionloop.getLastStepMeanSpeed(detector))
            vehicle_counts.append(count)
            speeds.append(speed)
            occupancy.append(
                traci.inductionloop.getLastStepOccupancy(detector) / 100.0
            )
            halting.append(count if speed < 0.1 and count > 0 else 0)

        lane_vehicle_ids = [
            vehicle_id
            for lane in self.incoming_lanes
            for vehicle_id in traci.lane.getLastStepVehicleIDs(lane)
        ]
        current_lane_vehicles = set(lane_vehicle_ids)
        # Vehicles that were on an approach lane and have left it entered the
        # junction: each served vehicle is counted exactly once.
        served_vehicles = len(self._previous_lane_vehicles - current_lane_vehicles)
        self._previous_lane_vehicles = current_lane_vehicles
        if lane_vehicle_ids:
            average_speed = float(
                np.mean([traci.vehicle.getSpeed(v) for v in lane_vehicle_ids])
            )
        elif self.incoming_lanes:
            # Empty approaches are free-flowing, not the worst possible state.
            average_speed = float(
                np.mean([traci.lane.getMaxSpeed(lane) for lane in self.incoming_lanes])
            )
        else:
            average_speed = 0.0
        self._last_metrics = {
            "co2": -sum(
                traci.lane.getCO2Emission(lane) for lane in self.incoming_lanes
            )
            - IDLE_CO2_MG_PER_S * backlog_vehicles,
            "throughput": float(served_vehicles),
            "average_speed": average_speed,
            "waiting_time": -(
                float(
                    np.mean(
                        [
                            traci.vehicle.getWaitingTime(vehicle_id)
                            for vehicle_id in lane_vehicle_ids
                        ]
                    )
                )
                if lane_vehicle_ids
                else 0.0
            ),
            "queue_length": -float(
                sum(
                    traci.lane.getLastStepHaltingNumber(lane)
                    for lane in self.incoming_lanes
                )
                + backlog_vehicles
            ),
        }
        self.steps_measured += 1
        if self.detectors:
            self.detector_flow += vehicle_counts
            self.detector_speed += speeds
            self.detector_occupancy += occupancy
        return self._last_metrics.copy()

    def get_observation(self) -> dict[str, np.ndarray]:
        detector_count = len(self.detectors)
        flow = np.zeros(detector_count, dtype=np.float32)
        speed = np.zeros(detector_count, dtype=np.float32)
        occupancy = np.zeros(detector_count, dtype=np.float32)
        if self.steps_measured and detector_count:
            flow = (self.detector_flow / self.steps_measured).astype(np.float32)
            speed = np.minimum(
                self.detector_speed / self.steps_measured / 14.0, 1.0
            ).astype(np.float32)
            occupancy = (
                self.detector_occupancy / self.steps_measured
            ).astype(np.float32)
        if not detector_count:
            flow = speed = occupancy = np.zeros(1, dtype=np.float32)
        phase = np.zeros(len(self.states), dtype=np.float32)
        phase[self._state_positions[self.current_logic_idx]] = 1.0
        return {
            "phase": phase,
            "phase_timer": np.asarray(
                [min(self.phase_timer / 120.0, 1.0)], dtype=np.float32
            ),
            "occupancy": occupancy,
            "flow": flow,
            "speed": speed,
        }


class TrafficMORLEnv(gym.Env):
    """Single-policy MORL environment for a junction in a SUMO catalogue network.

    The SUMO inputs are the network, traffic-light catalogue, and detector
    additional file. A ``TrafficAgent`` is created for each catalogue light
    present in the network;
    ``traffic_light_id`` selects the discrete action/reward interface exposed
    to single-agent MORL algorithms such as PCN.
    """

    metadata = {"render_modes": ["console", "gui"]}

    def __init__(
        self,
        net_file: str | Path,
        logic_json_file: str | Path,
        detector_file: str | Path,
        traffic_light_id: str | None = None,
        route_file: str | Path | None = None,
        render_mode: str = "console",
        simulation_time: int = 3600,
        random_traffic: bool = True,
        flow_range: tuple[int, int] = (100, 600),
        min_green_time: int = 5,
        measure_during_transition: bool = True,
        reward_components: Sequence[str] = ("co2", "time_in_state_penalty"),
        reward_normalization: str = "scaled_sum",
        reward_scales: Sequence[float] | None = None,
        state_penalty_threshold: float = 45.0,
        state_penalty_growth: float = 0.1,
        actuated_exploration_probability: float = 0.75,
        actuated_max_green_time: int = 60,
        scenario_seeds: Sequence[int] | None = None,
        sumo_backend: str | None = None,
        count_insertion_backlog: bool = True,
        observe_since_green: bool = True,
        observation_history: int = 1,
    ):
        super().__init__()
        self.sumo_backend = sumo_backend or DEFAULT_SUMO_BACKEND
        if self.sumo_backend == "libsumo" and render_mode == "gui":
            raise ValueError("render_mode='gui' needs sumo_backend='traci'.")
        set_sumo_backend(self.sumo_backend)
        if render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}.")
        if simulation_time <= 0 or min_green_time <= 0:
            raise ValueError("simulation_time and min_green_time must be positive.")
        if reward_normalization not in REWARD_NORMALIZATIONS:
            raise ValueError(
                f"reward_normalization must be one of {', '.join(REWARD_NORMALIZATIONS)}."
            )
        if reward_normalization in AVERAGING_NORMALIZATIONS:
            warnings.warn(
                f"reward_normalization={reward_normalization!r} averages over each "
                "action interval, so episode returns depend on the number of "
                "actions and favour frequent switching. Use 'scaled_sum'.",
                stacklevel=2,
            )
        if not measure_during_transition:
            warnings.warn(
                "measure_during_transition=False hides the cost of yellow/red "
                "transition seconds from the reward.",
                stacklevel=2,
            )
        if not reward_components or len(set(reward_components)) != len(reward_components):
            raise ValueError("reward_components must be non-empty and unique.")
        unknown = set(reward_components) - set(MO_REWARD_COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown reward components: {sorted(unknown)}. "
                f"Choose from: {', '.join(MO_REWARD_COMPONENTS)}."
            )
        if not np.isfinite(state_penalty_threshold) or state_penalty_threshold < 0:
            raise ValueError("state_penalty_threshold must be finite and non-negative.")
        if not np.isfinite(state_penalty_growth) or state_penalty_growth <= 0:
            raise ValueError("state_penalty_growth must be finite and positive.")
        if actuated_max_green_time < min_green_time:
            raise ValueError(
                "actuated_max_green_time must be at least min_green_time."
            )

        self.net_file = Path(net_file).resolve()
        self.logic_json_file = Path(logic_json_file).resolve()
        self.detector_file = Path(detector_file).resolve()
        for path in (self.net_file, self.logic_json_file, self.detector_file):
            if not path.is_file():
                raise FileNotFoundError(f"SUMO input file not found: {path}")
        self._temporary_sumo_dir = tempfile.TemporaryDirectory(
            prefix="catalogue_sumo_"
        )
        self._runtime_detector_file = self._make_runtime_detector_file()

        self.render_mode = render_mode
        self.simulation_time = int(simulation_time)
        self.time_limit = self.simulation_time
        self.random_traffic = random_traffic
        self.flow_range = tuple(map(int, flow_range))
        self.scenario_seeds = (
            tuple(int(seed) for seed in scenario_seeds) if scenario_seeds else None
        )
        self.current_traffic_seed: int | None = None
        self.count_insertion_backlog = bool(count_insertion_backlog)
        self._backlog_now = 0
        self._junction_now = {name: 0.0 for name in JUNCTION_OBJECTIVES}
        self._pending_since: dict[str, int] = {}
        self._insertion_wait: dict[str, int] = {}
        self.episode_kpis: dict[str, float] = {}
        if (
            len(self.flow_range) != 2
            or self.flow_range[0] <= 0
            or self.flow_range[1] < self.flow_range[0]
        ):
            raise ValueError("flow_range must be a positive (minimum, maximum) pair.")
        self.min_green_time = int(min_green_time)
        self.actuated_max_green_time = int(actuated_max_green_time)
        self.measure_during_transition = measure_during_transition
        self._fixed_time_program_active = False
        self._fixed_program_phase_kinds: dict[int, str] = {}
        self.record_signal_trace = False
        self.signal_trace: list[dict[str, int | str]] = []
        self.reward_components = tuple(reward_components)
        self.reward_normalization = reward_normalization
        if reward_scales is None:
            reward_scales = [
                MO_REWARD_DEFAULT_SCALES[name] for name in self.reward_components
            ]
        self.reward_scales = np.asarray(reward_scales, dtype=np.float32)
        if self.reward_scales.shape != (len(self.reward_components),):
            raise ValueError(
                "reward_scales must contain exactly one value per selected reward component."
            )
        if not np.all(np.isfinite(self.reward_scales)) or np.any(self.reward_scales <= 0):
            raise ValueError("reward_scales must contain positive finite values.")
        self.state_penalty_threshold = float(state_penalty_threshold)
        self.state_penalty_growth = float(state_penalty_growth)

        program = load_traffic_light_program(
            self.logic_json_file, traffic_light_id=traffic_light_id
        )
        self.traffic_light_id = program.traffic_light_id
        logic_ids = sorted(program.states)
        self.logic_to_action = {
            logic_id: action for action, logic_id in enumerate(logic_ids)
        }
        states = {
            self.logic_to_action[logic_id]: program.states[logic_id]
            for logic_id in logic_ids
        }
        transitions = {
            (
                self.logic_to_action[from_logic],
                self.logic_to_action[to_logic],
            ): sequence
            for (from_logic, to_logic), sequence in program.transition_sequences.items()
        }
        self._catalogue_main_signal_states = set(states.values())
        self._catalogue_transition_signal_states = {
            state
            for sequence in transitions.values()
            for _, state in sequence
        }

        self._net = sumolib.net.readNet(str(self.net_file))
        self.agents: dict[str, TrafficAgent] = {}
        self._incoming_lanes: dict[str, list[str]] = {}
        detector_lanes = {
            detector.get("id"): detector.get("lane")
            for detector in ET.parse(self.detector_file).getroot()
            if detector.tag == "inductionLoop"
        }
        all_catalogue_lights = self._read_catalogue_light_ids()
        for jid in all_catalogue_lights:
            node = self._net.getNode(jid)
            if node is None:
                if jid == self.traffic_light_id:
                    raise ValueError(
                        f"Traffic light {jid!r} is not a junction in {self.net_file}."
                    )
                continue
            incoming_lanes = sorted(
                lane.getID()
                for edge in node.getIncoming()
                if not edge.getID().startswith(":")
                for lane in edge.getLanes()
            )
            self._incoming_lanes[jid] = incoming_lanes
            if jid == self.traffic_light_id:
                agent_states = states
                agent_transitions = transitions
            else:
                other = load_traffic_light_program(
                    self.logic_json_file, traffic_light_id=jid
                )
                other_ids = sorted(other.states)
                mapping = {state_id: index for index, state_id in enumerate(other_ids)}
                agent_states = {
                    mapping[state_id]: other.states[state_id] for state_id in other_ids
                }
                agent_transitions = {
                    (mapping[source], mapping[target]): sequence
                    for (source, target), sequence in other.transition_sequences.items()
                }
            self.agents[jid] = TrafficAgent(
                jid,
                agent_states,
                agent_transitions,
                sorted(
                    detector_id
                    for detector_id, lane_id in detector_lanes.items()
                    if lane_id in incoming_lanes
                ),
                incoming_lanes,
                measure_during_transition=measure_during_transition,
            )

        self.agent = self.agents[self.traffic_light_id]
        self.actuated_action = len(self.agent.states)
        self.action_space = ExplorationActionSpace(
            len(self.agent.states), actuated_exploration_probability
        )
        self._actuated_program_id = "morl_actuated_exploration"
        (
            self._actuated_program_logic,
            self._actuated_main_phase_indices,
            self._actuated_phase_metadata,
        ) = self._build_actuated_program()
        self._setup_approach_groups()
        # Network input: only what a real controller has. Loop-detector
        # occupancy, counts and speeds, its own phase and phase timer, and the
        # time since each detector's lane last had green (models trained before
        # that input existed need observe_since_green=False).
        self.observe_since_green = bool(observe_since_green)
        # observation_history = k > 1 adds the detector features of the
        # previous k-1 actions, so the policy can see trends (a real
        # controller can keep this history).
        if int(observation_history) < 1:
            raise ValueError("observation_history must be at least 1.")
        self.observation_history = int(observation_history)
        self.observation_space = self.agent.observation_space if not self.observe_since_green else spaces.Dict(
            OrderedDict(
                [
                    *self.agent.observation_space.spaces.items(),
                    (
                        "since_green",
                        spaces.Box(
                            low=0.0,
                            high=1.0,
                            shape=(max(1, len(self.agent.detectors)),),
                            dtype=np.float32,
                        ),
                    ),
                ]
            )
        )
        if self.observation_history > 1:
            detector_count = max(1, len(self.agent.detectors))
            self._history_size = 3 * detector_count
            self.observation_space = spaces.Dict(
                OrderedDict(
                    [
                        *self.observation_space.spaces.items(),
                        (
                            "history",
                            spaces.Box(
                                low=0.0,
                                high=np.inf,
                                shape=((self.observation_history - 1) * self._history_size,),
                                dtype=np.float32,
                            ),
                        ),
                    ]
                )
            )
        self._history = deque(maxlen=max(1, self.observation_history - 1))
        self.reward_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.reward_components),),
            dtype=np.float32,
        )
        self.route_file = Path(route_file).resolve() if route_file else None
        if not self.random_traffic and self.route_file is None:
            raise ValueError(
                "route_file is required when random_traffic is disabled."
            )
        if (
            not self.random_traffic
            and self.route_file is not None
            and not self.route_file.is_file()
        ):
            raise FileNotFoundError(f"Route file not found: {self.route_file}")
        self._temporary_route_file: Path | None = None
        self.is_running = False
        self.current_step = 0
        self.time_in_state = 0
        self.sumo_binary = sumolib.checkBinary(
            "sumo-gui" if render_mode == "gui" else "sumo"
        )

    def _build_actuated_program(self):
        """Build a SUMO actuated cycle from catalogue greens and intergreens."""
        phases = []
        main_phase_indices = {}
        phase_metadata = {}
        state_indices = sorted(self.agent.states)
        for position, state_idx in enumerate(state_indices):
            next_idx = state_indices[(position + 1) % len(state_indices)]
            main_phase_indices[state_idx] = len(phases)
            phase_metadata[len(phases)] = (state_idx, state_idx, True)
            phases.append(
                # Positional arguments: libsumo's Phase takes no keywords.
                traci.trafficlight.Phase(
                    self.min_green_time,
                    self.agent.states[state_idx],
                    self.min_green_time,
                    self.actuated_max_green_time,
                )
            )
            transition = self.agent.transitions.get((state_idx, next_idx))
            if transition is None:
                raise ValueError(
                    "SUMO actuated exploration requires catalogue transitions "
                    f"from state {state_idx} to {next_idx}."
                )
            for duration, signal_state in transition:
                phase_metadata[len(phases)] = (state_idx, next_idx, False)
                phases.append(
                    # Fixed-length intergreen: minDur = maxDur = duration. libsumo
                    # does not default them to the duration, and an actuated
                    # program would otherwise cut the yellow/red short.
                    traci.trafficlight.Phase(duration, signal_state, duration, duration)
                )

        logic = traci.trafficlight.Logic(
            self._actuated_program_id,
            traci.constants.TRAFFICLIGHT_TYPE_ACTUATED,
            0,
            phases,
        )
        # Set after construction: libsumo's Logic ignores a subParameter argument.
        logic.subParameter = {
            "max-gap": "3",
            "detector-gap": "2",
            "passing-time": "2",
        }
        return logic, main_phase_indices, phase_metadata

    def _read_catalogue_light_ids(self) -> list[str]:
        with self.logic_json_file.open(encoding="utf-8") as file:
            light_ids = list(json.load(file))
        if self.traffic_light_id not in light_ids:
            raise ValueError(
                f"Traffic light {self.traffic_light_id!r} is absent from the catalogue."
            )
        return light_ids

    def _make_runtime_detector_file(self) -> Path:
        """Keep SUMO detector outputs out of the checked-in asset directory."""
        tree = ET.parse(self.detector_file)
        runtime_dir = Path(self._temporary_sumo_dir.name)
        for detector in tree.getroot():
            output_file = detector.get("file")
            if output_file:
                detector.set("file", str(runtime_dir / Path(output_file).name))
        runtime_file = runtime_dir / self.detector_file.name
        tree.write(runtime_file, encoding="utf-8", xml_declaration=True)
        return runtime_file

    def _make_route_file(self) -> Path:
        if self.route_file is not None:
            return self.route_file
        descriptor, filename = tempfile.mkstemp(suffix=".rou.xml", prefix="catalogue_")
        os.close(descriptor)
        self._temporary_route_file = Path(filename)
        return self._temporary_route_file

    def generate_random_traffic(
        self,
        flow_range: tuple[int, int] | None = None,
        duration: int | None = None,
        seed: int | None = None,
        group_flows: dict[str, int] | None = None,
    ) -> Path:
        """Write randomized per-incoming-lane trips for the selected junction.

        ``group_flows`` ({"main": veh/h, "side": veh/h}) fixes the per-lane
        rate of the main-road or side-road lanes instead of drawing it.
        """
        min_flow, max_flow = (int(value) for value in (flow_range or self.flow_range))
        if min_flow <= 0 or max_flow < min_flow:
            raise ValueError("flow_range must be a positive (minimum, maximum) pair.")
        duration = int(duration or self.simulation_time)
        rng = random.Random(seed)
        node = self._net.getNode(self.traffic_light_id)
        trips = []
        for incoming_edge in node.getIncoming():
            edge_id = incoming_edge.getID()
            if edge_id.startswith(":"):
                continue
            for lane in incoming_edge.getLanes():
                targets = {
                    connection.getToLane().getEdge().getID()
                    for connection in lane.getOutgoing()
                    if connection.getToLane() is not None
                    and not connection.getToLane().getEdge().getID().startswith(":")
                }
                if not targets:
                    continue
                flow = rng.randint(min_flow, max_flow)
                group = "main" if edge_id in self._main_edges else "side"
                if group_flows and group in group_flows:
                    flow = int(group_flows[group])
                # Poisson arrivals: exponential headways at the drawn hourly rate.
                rate = flow / 3600.0
                depart = rng.expovariate(rate)
                while depart < duration - 1.0:
                    trips.append(
                        (
                            depart,
                            edge_id,
                            lane.getIndex(),
                            rng.choice(sorted(targets)),
                        )
                    )
                    depart += rng.expovariate(rate)
        trips.sort(key=lambda trip: trip[0])
        routes = ET.Element("routes")
        ET.SubElement(
            routes,
            "vType",
            {
                "id": "car",
                "accel": "0.8",
                "decel": "4.5",
                "sigma": "0.5",
                "length": "5",
                "minGap": "2.5",
                "maxSpeed": "16.67",
                "guiShape": "passenger",
            },
        )
        for index, (depart, from_edge, lane_index, to_edge) in enumerate(trips):
            ET.SubElement(
                routes,
                "trip",
                {
                    "id": f"veh_{index}",
                    "type": "car",
                    "depart": f"{depart:.2f}",
                    "from": from_edge,
                    "to": to_edge,
                    "departLane": str(lane_index),
                },
            )
        route_path = self._make_route_file()
        route_path.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(routes).write(route_path, encoding="utf-8", xml_declaration=True)
        return route_path

    def _sumo_args(self, route_file: Path, duration: int, seed: int) -> list[str]:
        args = [
            "-n",
            str(self.net_file),
            "-r",
            str(route_file),
            "-a",
            str(self._runtime_detector_file),
            "--end",
            str(duration),
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--waiting-time-memory",
            "10000",
            "--ignore-route-errors",
            "true",
            "--no-warnings",
            "true",
            "--xml-validation",
            "never",
            "--collision.check-junctions",
            "true",
            "--collision.action",
            "warn",
        ]
        if self.render_mode == "gui":
            args.append("--start")
        return args

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        duration = int(options.get("traffic_duration", self.simulation_time))
        if duration <= 0:
            raise ValueError("traffic_duration must be positive.")
        self.time_limit = duration
        flow_range = tuple(options.get("flow_range", self.flow_range))
        if self.scenario_seeds:
            # A fixed pool of traffic scenarios: the same seed always gives the
            # same demand and SUMO randomness, so returns are reproducible.
            traffic_seed = self.scenario_seeds[
                int(self.np_random.integers(len(self.scenario_seeds)))
            ]
            sumo_seed = traffic_seed
        else:
            traffic_seed = int(self.np_random.integers(1, 2**31 - 1))
            sumo_seed = int(self.np_random.integers(1, 2**31 - 1))
        self.current_traffic_seed = traffic_seed
        if self.random_traffic:
            route_file = self.generate_random_traffic(
                flow_range=flow_range,
                duration=duration,
                seed=traffic_seed,
                group_flows=options.get("group_flows"),
            )
        elif self.route_file is not None:
            route_file = self.route_file
        else:
            raise ValueError(
                "route_file is required when random_traffic is disabled."
            )

        sumo_args = self._sumo_args(route_file, duration, sumo_seed)
        if self.is_running:
            traci.load(sumo_args)
        else:
            traci.start([self.sumo_binary, *sumo_args])
            self.is_running = True
        self.current_step = 0
        self.time_in_state = 0
        self.agent.reset_logic()
        self._fixed_time_program_active = False
        self.signal_trace = []
        for agent in self.agents.values():
            agent.reset_step_metrics()
            agent.reset_episode_measurements()
        self.episode_kpis = {name: 0.0 for name in EPISODE_KPI_NAMES}
        self._backlog_now = 0
        self._history.clear()
        self._junction_now = {name: 0.0 for name in JUNCTION_OBJECTIVES}
        self._pending_since: dict[str, int] = {}
        self._insertion_wait: dict[str, int] = {}
        self._first_edge = {}  # vehicle IDs repeat across generated episodes
        self._since_green = np.zeros(max(1, len(self.agent.detectors)))
        self._speed_sum = 0.0
        traci.trafficlight.setRedYellowGreenState(
            self.traffic_light_id,
            self.agent.states[self.agent.current_logic_idx],
        )
        self._record_signal_state()
        return self._observation(), {
            "traffic_light_id": self.traffic_light_id,
            "traffic_seed": traffic_seed,
            "ready": True,
        }

    def _step_seconds(
        self,
        seconds: int,
        include_transition_measurements: bool,
        update_signal: bool = True,
    ) -> tuple[np.ndarray, int]:
        reward_sum = np.zeros(len(self.reward_components), dtype=np.float64)
        measured_seconds = 0
        for _ in range(seconds):
            transitioning = self.agent.update_logic() if update_signal else False
            traci.simulationStep()
            self.current_step += 1
            self.time_in_state = self.agent.phase_timer
            self._record_signal_state()
            self._record_kpis()
            if include_transition_measurements or not transitioning:
                metrics = self.agent.collect_measurements(self._backlog_now)
                reward_sum += self._reward_for_metrics(metrics)
                measured_seconds += 1
        return reward_sum, measured_seconds

    def _record_kpis(self) -> None:
        """Accumulate reward-independent traffic KPIs for every simulated second.

        Learned policies and the fixed-time baseline are judged on these
        values, so comparisons do not depend on the reward definition or on
        how long each action lasts.
        """
        lanes = self.agent.incoming_lanes
        halting_by_lane = {
            lane: traci.lane.getLastStepHaltingNumber(lane) for lane in lanes
        }
        halting = sum(halting_by_lane.values())
        backlog_by_edge = self._update_insertion_backlog()
        backlog = sum(backlog_by_edge.values())
        self._backlog_now = backlog if self.count_insertion_backlog else 0
        counted = backlog_by_edge if self.count_insertion_backlog else {}

        main_waiting = sum(halting_by_lane[lane] for lane in self._main_lanes) + sum(
            counted.get(edge, 0) for edge in self._main_edges
        )
        side_waiting = sum(halting_by_lane[lane] for lane in self._side_lanes) + sum(
            counted.get(edge, 0) for edge in self._side_edges
        )
        side_waits = [
            traci.vehicle.getAccumulatedWaitingTime(vehicle)
            + self._insertion_wait.get(vehicle, 0)
            for lane in self._side_lanes
            for vehicle in traci.lane.getLastStepVehicleIDs(lane)
        ]
        if self.count_insertion_backlog:
            side_waits += [
                self.current_step - since
                for vehicle, since in self._pending_since.items()
                if self._first_edge.get(vehicle) in self._side_edges
            ]
        side_max_wait = max(side_waits, default=0.0)
        self._junction_now = {
            "main_waiting": -float(main_waiting),
            "side_max_wait": -float(side_max_wait),
        }
        self._update_since_green()

        kpis = self.episode_kpis
        kpis["simulated_seconds"] += 1
        # Vehicles stuck before insertion are waiting too, whatever the reward.
        kpis["total_waiting_vehicle_seconds"] += halting + backlog
        kpis["backlog_vehicle_seconds"] += backlog
        kpis["main_waiting_vehicle_seconds"] += sum(
            halting_by_lane[lane] for lane in self._main_lanes
        ) + sum(backlog_by_edge.get(edge, 0) for edge in self._main_edges)
        kpis["side_waiting_vehicle_seconds"] += sum(
            halting_by_lane[lane] for lane in self._side_lanes
        ) + sum(backlog_by_edge.get(edge, 0) for edge in self._side_edges)
        kpis["side_max_wait_s"] = max(kpis["side_max_wait_s"], side_max_wait)
        lane_vehicles = sum(traci.lane.getLastStepVehicleNumber(lane) for lane in lanes)
        if lane_vehicles:
            self._speed_sum += sum(
                traci.lane.getLastStepMeanSpeed(lane)
                * traci.lane.getLastStepVehicleNumber(lane)
                for lane in lanes
            ) / lane_vehicles
        else:
            self._speed_sum += float(
                np.mean([traci.lane.getMaxSpeed(lane) for lane in lanes])
            )
        kpis["mean_speed_mps"] = self._speed_sum / kpis["simulated_seconds"]
        kpis["mean_queue_vehicles"] = (
            kpis["total_waiting_vehicle_seconds"] / kpis["simulated_seconds"]
        )
        lane_co2_g = sum(traci.lane.getCO2Emission(lane) for lane in lanes) / 1000.0
        kpis["total_co2_g"] += lane_co2_g
        kpis["total_co2_incl_backlog_g"] += (
            lane_co2_g + IDLE_CO2_MG_PER_S * backlog / 1000.0
        )
        kpis["arrived_vehicles"] += traci.simulation.getArrivedNumber()
        kpis["departed_vehicles"] += traci.simulation.getDepartedNumber()
        kpis["teleports"] += traci.simulation.getStartingTeleportNumber()
        kpis["collisions"] += traci.simulation.getCollidingVehiclesNumber()
        kpis["vehicles_remaining"] = traci.simulation.getMinExpectedNumber()
        kpis["throughput_veh_per_h"] = (
            kpis["arrived_vehicles"] * 3600.0 / kpis["simulated_seconds"]
        )

    def _setup_approach_groups(self) -> None:
        """Split the approaches into main road (highest priority) and side road."""
        node = self._net.getNode(self.traffic_light_id)
        edges = [e for e in node.getIncoming() if not e.getID().startswith(":")]
        top = max(edge.getPriority() for edge in edges)
        self._main_edges = {e.getID() for e in edges if e.getPriority() == top}
        self._side_edges = {e.getID() for e in edges} - self._main_edges
        self._incoming_edges = self._main_edges | self._side_edges
        lane_edge = {lane: lane.rsplit("_", 1)[0] for lane in self.agent.incoming_lanes}
        self._main_lanes = [l for l, e in lane_edge.items() if e in self._main_edges]
        self._side_lanes = [l for l, e in lane_edge.items() if e in self._side_edges]
        self._first_edge: dict[str, str] = {}
        self._since_green = np.zeros(max(1, len(self.agent.detectors)))
        self._speed_sum = 0.0
        # Signal indices of each detector's lane, for the since-green input.
        lane_links = {}
        for edge in edges:
            for lane in edge.getLanes():
                lane_links[lane.getID()] = [
                    c.getTLLinkIndex()
                    for c in lane.getOutgoing()
                    if c.getTLLinkIndex() >= 0
                ]
        detector_lanes = {
            detector.get("id"): detector.get("lane")
            for detector in ET.parse(self.detector_file).getroot()
            if detector.tag == "inductionLoop"
        }
        self._detector_links = [
            lane_links.get(detector_lanes.get(detector), [])
            for detector in self.agent.detectors
        ]

    def _update_insertion_backlog(self) -> dict[str, int]:
        """Count vehicles per approach edge that SUMO could not insert yet.

        Also tracks how long each has been waiting to enter, so that the
        side-road starvation objective sees the full wait.
        """
        pending = set(traci.simulation.getPendingVehicles())
        for vehicle in list(self._pending_since):
            if vehicle not in pending:  # inserted: keep its waiting-to-enter time
                self._insertion_wait[vehicle] = (
                    self.current_step - self._pending_since.pop(vehicle)
                )
        counts: dict[str, int] = {}
        for vehicle in pending:
            if vehicle not in self._first_edge:
                route = traci.vehicle.getRoute(vehicle)
                self._first_edge[vehicle] = route[0] if route else ""
            edge = self._first_edge[vehicle]
            if edge in self._incoming_edges:
                counts[edge] = counts.get(edge, 0) + 1
                self._pending_since.setdefault(vehicle, self.current_step)
        return counts

    def _update_since_green(self) -> None:
        state = traci.trafficlight.getRedYellowGreenState(self.traffic_light_id)
        for index, links in enumerate(self._detector_links):
            green = any(i < len(state) and state[i] in "gG" for i in links)
            self._since_green[index] = 0.0 if green else self._since_green[index] + 1

    def _observation(self) -> dict[str, np.ndarray]:
        observation = self.agent.get_observation()
        if self.observe_since_green:
            observation["since_green"] = np.minimum(
                self._since_green / 120.0, 1.0
            ).astype(np.float32)
        if self.observation_history > 1:
            current = np.concatenate(
                [observation["occupancy"], observation["flow"], observation["speed"]]
            ).astype(np.float32)
            while len(self._history) < self._history.maxlen:
                self._history.append(np.zeros(self._history_size, dtype=np.float32))
            # Oldest first; the current action's features are the main keys.
            observation["history"] = np.concatenate(list(self._history))
            self._history.append(current)
        return observation

    def _finalise_reward(
        self, reward_sum: np.ndarray, measured_seconds: int
    ) -> np.ndarray:
        if self.reward_normalization == "scaled_sum":
            reward = reward_sum / self.reward_scales
        elif self.reward_normalization == "sum":
            reward = reward_sum
        else:
            average_reward = reward_sum / measured_seconds
            reward = (
                average_reward / self.reward_scales
                if self.reward_normalization == "normalized_average"
                else average_reward
            )
        return np.asarray(reward, dtype=np.float32)

    def _episode_end(self) -> tuple[bool, bool]:
        """Return (terminated, truncated): the horizon is a time-limit truncation."""
        truncated = self.current_step >= self.time_limit
        terminated = (
            not truncated and traci.simulation.getMinExpectedNumber() <= 0
        )
        return terminated, truncated

    def _step_result(self, reward: np.ndarray, info: dict):
        terminated, truncated = self._episode_end()
        if terminated or truncated:
            info["episode_kpis"] = dict(self.episode_kpis)
        return (
            self._observation(),
            reward,
            bool(terminated),
            bool(truncated),
            info,
        )

    def _record_signal_state(self) -> None:
        if self.record_signal_trace:
            signal_state = traci.trafficlight.getRedYellowGreenState(
                self.traffic_light_id
            )
            if self._fixed_time_program_active:
                phase = traci.trafficlight.getPhase(self.traffic_light_id)
                kind = self._fixed_program_phase_kinds.get(phase, "other")
            elif signal_state in self._catalogue_main_signal_states:
                kind = "main"
            elif signal_state in self._catalogue_transition_signal_states:
                kind = "transition"
            else:
                kind = "other"
            self.signal_trace.append(
                {
                    "time": self.current_step,
                    "state": signal_state,
                    "kind": kind,
                }
            )

    def _reward_for_metrics(self, metrics: dict[str, float]) -> np.ndarray:
        values = {**metrics, **self._junction_now}
        penalty_sigmoid = 1.0 / (
            1.0
            + np.exp(
                -self.state_penalty_growth
                * max(0.0, self.agent.phase_timer - self.state_penalty_threshold)
            )
        )
        values["time_in_state_penalty"] = -MAX_STATE_PENALTY * (
            2.0 * penalty_sigmoid - 1.0
        )
        return np.asarray(
            [values[name] for name in self.reward_components], dtype=np.float64
        )

    def _step_actuated(self):
        """Let SUMO extend the current green, then hand off at the next green."""
        self.agent.reset_step_metrics()
        start_state = self.agent.current_logic_idx
        state_indices = sorted(self.agent.states)
        start_position = state_indices.index(start_state)
        target_state = state_indices[(start_position + 1) % len(state_indices)]
        traci.trafficlight.setProgramLogic(
            self.traffic_light_id, self._actuated_program_logic
        )
        traci.trafficlight.setProgram(
            self.traffic_light_id, self._actuated_program_id
        )
        traci.trafficlight.setPhase(
            self.traffic_light_id, self._actuated_main_phase_indices[start_state]
        )

        reward_sum = np.zeros(len(self.reward_components), dtype=np.float64)
        measured_seconds = 0
        elapsed_seconds = 0
        was_main_phase = True
        reached_target = False
        transition_seconds = sum(
            duration
            for duration, _ in self.agent.transitions[(start_state, target_state)]
        )
        max_action_seconds = (
            self.actuated_max_green_time + transition_seconds + 1
        )
        for _ in range(max_action_seconds):
            if self.current_step >= self.time_limit:
                break
            traci.simulationStep()
            self.current_step += 1
            elapsed_seconds += 1
            phase_index = traci.trafficlight.getPhase(self.traffic_light_id)
            source_state, next_state, is_main = self._actuated_phase_metadata[
                phase_index
            ]
            if is_main:
                if not was_main_phase or self.agent.current_logic_idx != source_state:
                    self.agent.current_logic_idx = source_state
                    self.agent.phase_timer = 1
                else:
                    self.agent.phase_timer += 1
                self.agent.target_logic_idx = source_state
                self.agent.is_transitioning = False
            else:
                self.agent.target_logic_idx = next_state
                self.agent.phase_timer = 0
                self.agent.is_transitioning = True
            was_main_phase = is_main
            self.time_in_state = self.agent.phase_timer
            self._record_signal_state()
            self._record_kpis()
            if self.measure_during_transition or is_main:
                reward_sum += self._reward_for_metrics(
                    self.agent.collect_measurements(self._backlog_now)
                )
                measured_seconds += 1
            if is_main and source_state == target_state:
                reached_target = True
                break
            if traci.simulation.getMinExpectedNumber() <= 0:
                break

        if reached_target:
            self.agent.current_logic_idx = target_state
            self.agent.target_logic_idx = target_state
            self.agent.is_transitioning = False
            self.agent.transition_queue = []
            self.agent.transition_cursor = 0
            self.agent.transition_steps_remaining = 0
            traci.trafficlight.setRedYellowGreenState(
                self.traffic_light_id, self.agent.states[target_state]
            )
        elif (
            self.current_step < self.time_limit
            and traci.simulation.getMinExpectedNumber() > 0
        ):
            raise RuntimeError(
                "SUMO actuated program did not reach its next catalogue green "
                f"within {max_action_seconds} seconds."
            )

        if measured_seconds == 0:
            raise RuntimeError("No simulation seconds were measured for this action.")
        reward = self._finalise_reward(reward_sum, measured_seconds)
        info = {
            "elapsed_seconds": elapsed_seconds,
            "measured_seconds": measured_seconds,
            "traffic_light_id": self.traffic_light_id,
            "control_mode": "sumo_actuated",
            "reward_components": dict(
                zip(self.reward_components, reward.tolist())
            ),
        }
        return self._step_result(reward, info)

    def step(self, action):
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not running; call reset() first.")
        if self.current_step >= self.time_limit:
            raise RuntimeError("Episode is over; call reset() before stepping again.")
        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action!r}; expected an action in "
                f"[0, {self.action_space.n - 1}]."
            )
        if int(action) == self.actuated_action:
            return self._step_actuated()

        self.agent.reset_step_metrics()
        total_reward = np.zeros(len(self.reward_components), dtype=np.float64)
        measured_seconds = 0
        elapsed_seconds = 0
        if (
            int(action) != self.agent.current_logic_idx
            and self.agent.phase_timer < self.min_green_time
        ):
            initial_green_seconds = min(
                self.min_green_time - self.agent.phase_timer,
                self.time_limit - self.current_step,
            )
            initial_reward, initial_measured = self._step_seconds(
                initial_green_seconds,
                include_transition_measurements=True,
            )
            total_reward += initial_reward
            measured_seconds += initial_measured
            elapsed_seconds += initial_green_seconds

        if self.current_step < self.time_limit:
            self.agent.set_target_phase(int(action))
        if self.agent.is_transitioning:
            full_transition_seconds = sum(
                duration for duration, _ in self.agent.transition_queue
            )
            transition_seconds = min(
                full_transition_seconds, self.time_limit - self.current_step
            )
            transition_reward, transition_measured = self._step_seconds(
                transition_seconds,
                include_transition_measurements=(
                    self.measure_during_transition
                    or transition_seconds == self.time_limit - self.current_step
                ),
            )
            total_reward += transition_reward
            measured_seconds += transition_measured
            elapsed_seconds += transition_seconds

        green_seconds = min(
            self.min_green_time, self.time_limit - self.current_step
        )
        if green_seconds:
            green_reward, green_measured = self._step_seconds(
                green_seconds, include_transition_measurements=True
            )
            total_reward += green_reward
            measured_seconds += green_measured
            elapsed_seconds += green_seconds
        if measured_seconds == 0:
            raise RuntimeError("No simulation seconds were measured for this action.")

        reward = self._finalise_reward(total_reward, measured_seconds)
        info = {
            "elapsed_seconds": elapsed_seconds,
            "measured_seconds": measured_seconds,
            "traffic_light_id": self.traffic_light_id,
            "reward_components": dict(
                zip(self.reward_components, reward.tolist())
            ),
        }
        return self._step_result(reward, info)

    def activate_fixed_time_program(self, program_id: str = "0") -> None:
        """Return the selected light to a SUMO-defined signal program."""
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not running; call reset() first.")
        if "time_in_state_penalty" in self.reward_components:
            raise ValueError(
                "The time_in_state_penalty objective is only defined for "
                "agent-controlled phases."
            )
        self._fixed_program_phase_kinds = {}
        for logic in ET.parse(self.net_file).getroot().findall("tlLogic"):
            if (
                logic.get("id") == self.traffic_light_id
                and logic.get("programID") == program_id
            ):
                for phase_index, phase in enumerate(logic.findall("phase")):
                    state = phase.get("state", "")
                    is_transition = (
                        any(signal in state for signal in "yYuU")
                        or not any(signal in state for signal in "gG")
                    )
                    self._fixed_program_phase_kinds[phase_index] = (
                        "transition" if is_transition else "main"
                    )
                break
        if not self._fixed_program_phase_kinds:
            raise ValueError(
                f"Signal program {program_id!r} for {self.traffic_light_id!r} "
                f"was not found in {self.net_file}."
            )
        traci.trafficlight.setProgram(self.traffic_light_id, program_id)
        self._fixed_time_program_active = True
        if self.record_signal_trace:
            self.signal_trace = []
            self._record_signal_state()

    def _used_link_indices(self) -> set[int]:
        node = self._net.getNode(self.traffic_light_id)
        return {
            connection.getTLLinkIndex()
            for edge in node.getIncoming()
            for lane in edge.getLanes()
            for connection in lane.getOutgoing()
            if connection.getTLLinkIndex() >= 0
        }

    def native_plan(self, program_id: str = "0") -> list[tuple[int, int]]:
        """The native program's greens and durations as catalogue states.

        Each native green is matched to the catalogue state that gives green
        to exactly the same signal links (``g``/``G`` both count as green), so
        a fixed-time plan built from it uses only phases the agent can choose.
        """
        used = self._used_link_indices()

        def greens(state):
            return frozenset(i for i in used if i < len(state) and state[i] in "gG")

        catalogue = {greens(state): index for index, state in self.agent.states.items()}
        plan = []
        for logic in ET.parse(self.net_file).getroot().findall("tlLogic"):
            if logic.get("id") != self.traffic_light_id or logic.get("programID") != program_id:
                continue
            for phase in logic.findall("phase"):
                state = phase.get("state", "")
                if any(s in state for s in "yYuU") or not any(s in state for s in "gG"):
                    continue
                key = greens(state)
                if key not in catalogue:
                    raise ValueError(
                        f"Native green {state!r} has no catalogue state with the "
                        "same green links."
                    )
                plan.append((catalogue[key], int(float(phase.get("duration")))))
        if not plan:
            raise ValueError(f"No native program {program_id!r} for {self.traffic_light_id!r}.")
        return plan

    def activate_catalogue_fixed_time(self, plan: Sequence[tuple[int, int]]) -> None:
        """Run a fixed-time cycle that uses only catalogue phases.

        ``plan`` lists (catalogue state, green seconds) in cycle order; the
        catalogue's own intergreen sequences connect consecutive greens, so
        the baseline has exactly the phases and transitions the agent has.
        """
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not running; call reset() first.")
        if "time_in_state_penalty" in self.reward_components:
            raise ValueError(
                "The time_in_state_penalty objective is only defined for "
                "agent-controlled phases."
            )
        phases, kinds = [], {}
        for position, (state_idx, green) in enumerate(plan):
            next_idx = plan[(position + 1) % len(plan)][0]
            kinds[len(phases)] = "main"
            phases.append(
                traci.trafficlight.Phase(
                    green, self.agent.states[state_idx], green, green
                )
            )
            if next_idx == state_idx:
                continue
            for duration, signal_state in self.agent.transitions[(state_idx, next_idx)]:
                kinds[len(phases)] = "transition"
                phases.append(
                    traci.trafficlight.Phase(duration, signal_state, duration, duration)
                )
        program_id = "catalogue_fixed_time"
        logic = traci.trafficlight.Logic(
            program_id, traci.constants.TRAFFICLIGHT_TYPE_STATIC, 0, phases
        )
        traci.trafficlight.setProgramLogic(self.traffic_light_id, logic)
        traci.trafficlight.setProgram(self.traffic_light_id, program_id)
        traci.trafficlight.setPhase(self.traffic_light_id, 0)
        self._fixed_program_phase_kinds = kinds
        self._fixed_time_program_active = True
        if self.record_signal_trace:
            self.signal_trace = []
            self._record_signal_state()

    def step_fixed_time(self):
        """Advance SUMO's active signal program for one action interval."""
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not running; call reset() first.")
        if not self._fixed_time_program_active:
            raise RuntimeError(
                "Activate a SUMO signal program before calling step_fixed_time()."
            )
        if self.current_step >= self.time_limit:
            raise RuntimeError("Episode is over; call reset() before stepping again.")

        self.agent.reset_step_metrics()
        seconds = min(self.min_green_time, self.time_limit - self.current_step)
        reward_sum, measured_seconds = self._step_seconds(
            seconds,
            include_transition_measurements=True,
            update_signal=False,
        )
        reward = self._finalise_reward(reward_sum, measured_seconds)
        info = {
            "elapsed_seconds": seconds,
            "measured_seconds": measured_seconds,
            "traffic_light_id": self.traffic_light_id,
            "signal_program": traci.trafficlight.getProgram(self.traffic_light_id),
            "reward_components": dict(
                zip(self.reward_components, reward.tolist())
            ),
        }
        return self._step_result(reward, info)

    def close(self) -> None:
        if self.is_running:
            traci.close()
            self.is_running = False
        if self._temporary_route_file is not None:
            self._temporary_route_file.unlink(missing_ok=True)
            self._temporary_route_file = None
        self._temporary_sumo_dir.cleanup()
