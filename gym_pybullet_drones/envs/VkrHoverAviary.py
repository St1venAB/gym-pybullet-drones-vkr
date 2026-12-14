"""Single-drone hover environment for the VKR RL pipeline.

Keeps the configuration used in the previous NIR report (CF2X, KIN observations,
RPM actions, 30 Hz policy / 240 Hz physics, 8 s episodes, drag enabled) and adds:

* an expanded reward with attitude / energy / failure penalties;
* a configurable RPM range (the stock environment uses only +/-5% of hover RPM);
* reward components in ``info`` for logging during PPO training.
"""

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


class VkrHoverAviary(HoverAviary):
    """Hover task inheriting the stock single-drone environment."""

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
        rpm_range: float = 0.05,
        reward_mode: str = "expanded",
        randomize: bool = False,
        random_init_xy: float = 0.2,
        random_init_z_range=(0.6, 1.4),
        mass_range: float = 0.10,
        kf_range: float = 0.10,
        drag_range: float = 0.30,
        pos_sigma: float = 0.5,
        precision_weight: float = 0.0,
        img_res=None,
        img_frame_per_sec=None,
        cam_fov: float = 60.0,
    ):
        """Initialize the VKR hover environment.

        Parameters
        ----------
        rpm_range : float
            Relative range around ``HOVER_RPM`` used for the RPM action.
            The stock code uses 0.05 (+/-5%), which is often too narrow for
            non-trivial manoeuvres. Values around 0.20-0.30 are recommended.
        reward_mode : str
            One of ``"expanded"`` (training reward), ``"nir"`` (reward described
            in the NIR report) or ``"default"`` (stock HoverAviary reward).
            All three are always computed and returned in ``info``.
        randomize : bool
            If True, sample mass / thrust / drag / initial position at every
            reset. Keep False for deterministic evaluation.
        pos_sigma : float
            Width of the Gaussian position reward. The default 0.5 reproduces
            the first experiment; 0.25 makes the reward much steeper near the
            target and is needed for sub-10 cm precision.
        precision_weight : float
            Weight of an extra linear penalty ``-weight * error``. Provides a
            non-vanishing gradient close to the target, where a Gaussian is
            almost flat. Default 0 reproduces the first experiment.
        """
        super().__init__(
            drone_model=drone_model,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
            img_res=img_res,
            img_frame_per_sec=img_frame_per_sec,
            cam_fov=cam_fov,
        )
        self.EPISODE_LEN_SEC = episode_len_sec
        self.RPM_RANGE = float(rpm_range)
        if reward_mode not in ("expanded", "nir", "default"):
            raise ValueError("reward_mode must be 'expanded', 'nir' or 'default'")
        self.REWARD_MODE = reward_mode
        self.last_reward_components = {}

        self.RANDOMIZE = bool(randomize)
        self.RANDOM_INIT_XY = float(random_init_xy)
        self.RANDOM_INIT_Z = tuple(random_init_z_range)
        self.MASS_RANGE = float(mass_range)
        self.KF_RANGE = float(kf_range)
        self.DRAG_RANGE = float(drag_range)
        self.POS_SIGMA = float(pos_sigma)
        self.PRECISION_WEIGHT = float(precision_weight)
        self.BASE_M = float(self.M)
        self.BASE_KF = float(self.KF)
        self.BASE_DRAG_COEFF = np.array(self.DRAG_COEFF, dtype=float).copy()
        self.BASE_INIT_XYZS = np.array(self.INIT_XYZS, dtype=float).copy()

    ########################################################################
    # Domain randomization ###################################################
    ########################################################################

    def reset(self, seed=None, options=None):
        """Reset the environment, optionally sampling new dynamics parameters."""
        first_obs, first_info = super().reset(seed=seed, options=options)
        if not self.RANDOMIZE:
            return first_obs, first_info

        rng = self.np_random
        mass_factor = float(rng.uniform(1.0 - self.MASS_RANGE, 1.0 + self.MASS_RANGE))
        kf_factor = float(rng.uniform(1.0 - self.KF_RANGE, 1.0 + self.KF_RANGE))
        drag_factor = float(rng.uniform(1.0 - self.DRAG_RANGE, 1.0 + self.DRAG_RANGE))

        self.M = self.BASE_M * mass_factor
        self.KF = self.BASE_KF * kf_factor
        self.GRAVITY = self.G * self.M
        self.DRAG_COEFF = self.BASE_DRAG_COEFF * drag_factor
        self.HOVER_RPM = np.sqrt(self.GRAVITY / (4.0 * self.KF))
        self.MAX_RPM = np.sqrt(
            (self.THRUST2WEIGHT_RATIO * self.GRAVITY) / (4.0 * self.KF)
        )

        self.INIT_XYZS = self.BASE_INIT_XYZS.copy()
        self.INIT_XYZS[0, 0:2] += rng.uniform(
            -self.RANDOM_INIT_XY, self.RANDOM_INIT_XY, size=2
        )
        self.INIT_XYZS[0, 2] = float(
            rng.uniform(self.RANDOM_INIT_Z[0], self.RANDOM_INIT_Z[1])
        )

        # Second reset reloads the URDF with the sampled initial position.
        obs, info = super().reset(seed=None, options=options)
        p.changeDynamics(self.DRONE_IDS[0], -1, mass=self.M, physicsClientId=self.CLIENT)
        info["dr_mass_factor"] = mass_factor
        info["dr_kf_factor"] = kf_factor
        info["dr_drag_factor"] = drag_factor
        info["dr_init_x"] = float(self.INIT_XYZS[0, 0])
        info["dr_init_y"] = float(self.INIT_XYZS[0, 1])
        info["dr_init_z"] = float(self.INIT_XYZS[0, 2])
        return obs, info

    ########################################################################
    # Action preprocessing ###################################################
    ########################################################################

    def _preprocessAction(self, action):
        """Map the normalized action to motor RPMs.

        Only ``ActionType.RPM`` is customized; other action types fall back to
        the parent implementation so that baselines remain available.
        """
        if self.ACT_TYPE != ActionType.RPM:
            return super()._preprocessAction(action)
        action = np.asarray(action, dtype=float).reshape(self.NUM_DRONES, 4)
        self.action_buffer.append(action)
        rpm = self.HOVER_RPM * (1.0 + self.RPM_RANGE * action)
        return np.clip(rpm, 0.0, self.MAX_RPM)

    ########################################################################
    # Reward #################################################################
    ########################################################################

    def _isFailure(self, state):
        """Geofence / crash condition (without the time limit)."""
        return bool(
            abs(state[0]) > 1.5
            or abs(state[1]) > 1.5
            or state[2] > 2.0
            or state[2] < 0.02
            or abs(state[7]) > 0.4
            or abs(state[8]) > 0.4
        )

    def _computeRewards(self):
        """Return all reward variants and diagnostic values for the current step."""
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        rpy = state[7:10]
        vel = state[10:13]
        last_rpm = state[16:20]

        error = float(np.linalg.norm(self.TARGET_POS - pos))
        failed = self._isFailure(state)

        # Stock HoverAviary reward: 2 at the target, 0 further than 2 m.
        r_default = float(max(0.0, 2.0 - error**4))

        # Reward described in the NIR report.
        r_nir = float(
            -(pos[0] ** 2 + pos[1] ** 2 + (pos[2] - 1.0) ** 2)
            - 0.01 * abs(vel[2])
            + (0.1 if abs(pos[2] - 1.0) < 0.05 else 0.0)
        )

        # Expanded reward used for training.
        r_pos = 2.0 * float(np.exp(-(error**2) / (self.POS_SIGMA**2)))
        r_precision = -self.PRECISION_WEIGHT * error
        r_vel = -0.01 * float(np.linalg.norm(vel))
        r_att = -0.5 * float(rpy[0] ** 2 + rpy[1] ** 2)
        # Normalize by the actual action range so the penalty stays O(0.05)
        # even when RPM_RANGE is widened from the stock 0.05 to 0.25.
        rpm_delta = (last_rpm - self.HOVER_RPM) / max(self.HOVER_RPM * self.RPM_RANGE, 1.0)
        r_energy = -0.05 * float(np.mean(rpm_delta**2))
        r_bonus = 0.1 if abs(pos[2] - 1.0) < 0.05 else 0.0
        r_failure = -5.0 if failed else 0.0
        r_expanded = (
            r_pos + r_precision + r_vel + r_att + r_energy + r_bonus + r_failure
        )

        components = {
            "reward": {
                "expanded": r_expanded,
                "nir": r_nir,
                "default": r_default,
                "pos": r_pos,
                "precision": r_precision,
                "vel": r_vel,
                "att": r_att,
                "energy": r_energy,
                "bonus": r_bonus,
                "failure": r_failure,
            },
            "metrics": {
                "pos_error": error,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "speed": float(np.linalg.norm(vel)),
                "roll": float(rpy[0]),
                "pitch": float(rpy[1]),
                "rpm_mean": float(np.mean(last_rpm)),
                "rpm_spread": float(np.std(last_rpm)),
                "failed": float(failed),
            },
        }
        return components

    def _computeReward(self):
        """Return the reward selected by ``reward_mode``."""
        components = self._computeRewards()
        self.last_reward_components = components
        return components["reward"][self.REWARD_MODE]

    ########################################################################
    # Termination / info #####################################################
    ########################################################################

    def _computeTruncated(self):
        """Truncate on geofence, crash, tilt or timeout."""
        state = self._getDroneStateVector(0)
        if self._isFailure(state):
            return True
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self):
        """Expose reward components and flight diagnostics to SB3 callbacks."""
        info = {}
        for key, value in self.last_reward_components.get("reward", {}).items():
            info[f"reward_{key}"] = value
        for key, value in self.last_reward_components.get("metrics", {}).items():
            info[f"metric_{key}"] = value
        info["cfg_rpm_range"] = self.RPM_RANGE
        info["cfg_episode_len_sec"] = self.EPISODE_LEN_SEC
        info["cfg_reward_mode"] = self.REWARD_MODE
        info["cfg_pos_sigma"] = self.POS_SIGMA
        info["cfg_precision_weight"] = self.PRECISION_WEIGHT
        return info
