"""Trajectory-tracking extension of :class:`VkrHoverAviary`.

The drone follows a reference trajectory while keeping the same action space,
physics settings and reward structure as the hover stage. The observation is
the KIN vector plus the current reference position / velocity / phase, so that
a policy can learn tracking without needing an external planner.
"""

import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


class VkrTrajectoryAviary(VkrHoverAviary):
    """Single-drone reference tracking task (circle / figure-eight / line)."""

    def __init__(
        self,
        drone_model: DroneModel = DroneModel.CF2X,
        initial_xyzs=None,
        initial_rpys=None,
        physics: Physics = Physics.PYB_DRAG,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        episode_len_sec: float = 8.0,
        gui: bool = False,
        record: bool = False,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.RPM,
        rpm_range: float = 0.25,
        reward_mode: str = "expanded",
        randomize: bool = False,
        random_init_xy: float = 0.2,
        random_init_z_range=(0.6, 1.4),
        mass_range: float = 0.10,
        kf_range: float = 0.10,
        drag_range: float = 0.30,
        trajectory: str = "circle",
        radius: float = 0.5,
        height: float = 1.0,
        period_sec: float = 8.0,
        loops: int = 1,
        pos_sigma: float = 0.5,
        precision_weight: float = 0.0,
    ):
        if trajectory not in ("circle", "figure8", "line"):
            raise ValueError("trajectory must be 'circle', 'figure8' or 'line'")
        if initial_xyzs is None:
            initial_xyzs = np.array([[radius, 0.0, height]])
        super().__init__(
            drone_model=drone_model,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            episode_len_sec=episode_len_sec,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
            rpm_range=rpm_range,
            reward_mode=reward_mode,
            randomize=randomize,
            random_init_xy=random_init_xy,
            random_init_z_range=random_init_z_range,
            mass_range=mass_range,
            kf_range=kf_range,
            drag_range=drag_range,
            pos_sigma=pos_sigma,
            precision_weight=precision_weight,
        )
        self.TRAJECTORY = trajectory
        self.RADIUS = float(radius)
        self.HEIGHT = float(height)
        self.PERIOD_SEC = float(period_sec)
        self.LOOPS = int(loops)
        self.EPISODE_LEN_SEC = period_sec * loops
        self._reference_pos = np.array([radius, 0.0, height])
        self._reference_vel = np.zeros(3)
        self._reference_phase = 0.0

    ########################################################################
    # Reference trajectory ###################################################
    ########################################################################

    def _reference(self, t):
        """Return target position, target velocity and phase at time ``t``."""
        omega = 2.0 * np.pi / self.PERIOD_SEC
        phase = omega * t
        r = self.RADIUS
        if self.TRAJECTORY == "circle":
            pos = np.array([r * np.cos(phase), r * np.sin(phase), self.HEIGHT])
            vel = np.array([-r * omega * np.sin(phase), r * omega * np.cos(phase), 0.0])
        elif self.TRAJECTORY == "figure8":
            pos = np.array([
                r * np.sin(phase),
                r * np.sin(phase) * np.cos(phase),
                self.HEIGHT,
            ])
            vel = np.array([
                r * omega * np.cos(phase),
                r * omega * (np.cos(phase) ** 2 - np.sin(phase) ** 2),
                0.0,
            ])
        else:  # line along X, back and forth
            s = np.sin(phase)
            pos = np.array([r * s, 0.0, self.HEIGHT])
            vel = np.array([r * omega * np.cos(phase), 0.0, 0.0])
        return pos, vel, phase

    def _updateReference(self):
        t = self.step_counter / self.PYB_FREQ
        pos, vel, phase = self._reference(t)
        self.TARGET_POS = pos
        self._reference_pos = pos
        self._reference_vel = vel
        self._reference_phase = phase

    ########################################################################
    # Observation ############################################################
    ########################################################################

    def _observationSpace(self):
        base_space = super()._observationSpace()
        extra_size = 11  # target xyz (3) + target vel (3) + error (3) + phase sin/cos (2)
        if self.OBS_TYPE != ObservationType.KIN:
            return base_space
        low = np.hstack([
            base_space.low,
            np.tile(-np.inf * np.ones(extra_size), (self.NUM_DRONES, 1)),
        ])
        high = np.hstack([
            base_space.high,
            np.tile(np.inf * np.ones(extra_size), (self.NUM_DRONES, 1)),
        ])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        self._updateReference()
        state = self._getDroneStateVector(0)
        error = state[0:3] - self._reference_pos
        extra = np.hstack([
            self._reference_pos,
            self._reference_vel,
            error,
            np.sin(self._reference_phase),
            np.cos(self._reference_phase),
        ]).reshape(self.NUM_DRONES, -1)
        return np.hstack([obs, extra]).astype(np.float32)

    ########################################################################
    # Reward / termination / info ############################################
    ########################################################################

    def _computeReward(self):
        self._updateReference()
        reward = super()._computeReward()
        # Additional velocity tracking term for the trajectory stage.
        state = self._getDroneStateVector(0)
        velocity_error = np.linalg.norm(state[10:13] - self._reference_vel)
        tracking_penalty = -0.02 * float(velocity_error)
        self.last_reward_components["reward"]["expanded"] += tracking_penalty
        self.last_reward_components["reward"]["trajectory"] = (
            self.last_reward_components["reward"]["expanded"]
        )
        self.last_reward_components["metrics"]["velocity_error"] = float(velocity_error)
        if self.REWARD_MODE in ("expanded", "trajectory"):
            return self.last_reward_components["reward"]["expanded"]
        return reward

    def _computeTerminated(self):
        """No task-specific termination: crashes and the time limit are handled
        by the inherited geofence check and truncation logic."""
        return False

    def _computeInfo(self):
        info = super()._computeInfo()
        rewards = self.last_reward_components.get("reward", {})
        metrics = self.last_reward_components.get("metrics", {})
        info["reward_trajectory"] = rewards.get("trajectory", 0.0)
        info["metric_velocity_error"] = metrics.get("velocity_error", 0.0)
        return info
