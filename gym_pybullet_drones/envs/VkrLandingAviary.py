"""Landing task with an optional obstacle field.

Extends :class:`VkrHoverAviary` with:

* a landing pad at a configurable position;
* randomly placed spherical obstacles between the start and the pad;
* an augmented KIN observation containing the target and obstacle offsets;
* a shaped landing reward with safe-touchdown and crash conditions.

The action space, physics settings and domain randomization are inherited
from the hover stage, so policies can be transferred between stages.
"""

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.utils.enums import ObservationType


class VkrLandingAviary(VkrHoverAviary):
    """Single-drone precision landing with obstacle avoidance."""

    def __init__(
        self,
        drone_model=None,
        initial_xyzs=None,
        initial_rpys=None,
        physics=None,
        pyb_freq=240,
        ctrl_freq=30,
        episode_len_sec=10.0,
        gui=False,
        record=False,
        obs=None,
        act=None,
        rpm_range=0.25,
        reward_mode="expanded",
        randomize=False,
        random_init_xy=0.2,
        random_init_z_range=(0.8, 1.3),
        mass_range=0.10,
        kf_range=0.10,
        drag_range=0.30,
        pad_xy=(0.0, 0.0),
        pad_z=0.05,
        n_obstacles=3,
        obstacle_radius=0.12,
        obstacle_height=0.45,
        obstacle_zone=0.8,
    ):
        # Resolve defaults lazily to avoid importing enum values twice.
        from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType as Obs, Physics as Phys

        if drone_model is None:
            drone_model = DroneModel.CF2X
        if physics is None:
            physics = Phys.PYB_DRAG
        if obs is None:
            obs = Obs.KIN
        if act is None:
            act = ActionType.RPM

        if initial_xyzs is None:
            initial_xyzs = np.array([[0.0, 0.0, 1.0]])

        # These must exist before super().__init__() calls _observationSpace().
        self.PAD_XY = np.array(pad_xy, dtype=float)
        self.PAD_Z = float(pad_z)
        self.TARGET_POS = np.array([self.PAD_XY[0], self.PAD_XY[1], self.PAD_Z])
        self.N_OBSTACLES = int(n_obstacles)
        self.OBSTACLE_RADIUS = float(obstacle_radius)
        self.OBSTACLE_HEIGHT = float(obstacle_height)
        self.OBSTACLE_ZONE = float(obstacle_zone)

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
        )

        # BaseAviary loads obstacles during reset() when this flag is set.
        self.OBSTACLES = self.N_OBSTACLES > 0
        self.obstacle_positions = []
        self.landed = False
        self.crashed = False

    ########################################################################
    # Obstacles #############################################################
    ########################################################################

    def _addObstacles(self):
        """Sample a fresh obstacle field around the landing pad."""
        self.obstacle_positions = []
        for _ in range(self.N_OBSTACLES):
            angle = self.np_random.uniform(0.0, 2.0 * np.pi)
            radius = self.np_random.uniform(0.25, self.OBSTACLE_ZONE)
            xy = self.PAD_XY + radius * np.array([np.cos(angle), np.sin(angle)])
            pos = np.array([xy[0], xy[1], self.OBSTACLE_HEIGHT / 2.0])
            p.loadURDF(
                "sphere2.urdf",
                pos.tolist(),
                p.getQuaternionFromEuler([0, 0, 0]),
                globalScaling=self.OBSTACLE_RADIUS / 0.5,
                physicsClientId=self.CLIENT,
            )
            self.obstacle_positions.append(pos)

    ########################################################################
    # Observation ############################################################
    ########################################################################

    def _extraObservationSize(self):
        # target offset (3) + per-obstacle offset (3) and radius (1)
        return 3 + self.N_OBSTACLES * 4

    def _observationSpace(self):
        base_space = super()._observationSpace()
        if self.OBS_TYPE != ObservationType.KIN:
            return base_space
        extra = self._extraObservationSize()
        low = np.hstack([
            base_space.low,
            np.tile(-np.inf * np.ones(extra), (self.NUM_DRONES, 1)),
        ])
        high = np.hstack([
            base_space.high,
            np.tile(np.inf * np.ones(extra), (self.NUM_DRONES, 1)),
        ])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        if self.OBS_TYPE != ObservationType.KIN:
            return obs
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        extra = [self.TARGET_POS - pos]
        for obstacle in self.obstacle_positions:
            extra.append(np.hstack([obstacle - pos, self.OBSTACLE_RADIUS]))
        extra = np.hstack(extra).reshape(self.NUM_DRONES, -1)
        return np.hstack([obs, extra]).astype(np.float32)

    ########################################################################
    # Reward #################################################################
    ########################################################################

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        rpy = state[7:10]
        vel = state[10:13]
        last_rpm = state[16:20]

        d_xy = float(np.linalg.norm(pos[:2] - self.PAD_XY))
        altitude_error = float(abs(pos[2] - self.PAD_Z))

        r_xy = 2.0 * float(np.exp(-(d_xy**2) / 0.25))
        r_alt = -0.5 * altitude_error
        r_vel = -0.01 * float(np.linalg.norm(vel))
        r_att = -0.5 * float(rpy[0] ** 2 + rpy[1] ** 2)
        rpm_delta = (last_rpm - self.HOVER_RPM) / max(self.HOVER_RPM * self.RPM_RANGE, 1.0)
        r_energy = -0.05 * float(np.mean(rpm_delta**2))

        r_obstacle = 0.0
        for obstacle in self.obstacle_positions:
            distance = float(np.linalg.norm(pos - obstacle))
            margin = distance - self.OBSTACLE_RADIUS - 0.10
            if margin < 0.0:
                r_obstacle -= 2.0 * min(1.0, -margin / 0.15)

        self.landed = bool(
            d_xy < 0.15
            and altitude_error < 0.04
            and np.linalg.norm(vel) < 0.15
            and abs(rpy[0]) < 0.15
            and abs(rpy[1]) < 0.15
        )
        self.crashed = bool(
            pos[2] < 0.02
            and (np.linalg.norm(vel) > 0.3 or abs(rpy[0]) > 0.3 or abs(rpy[1]) > 0.3)
        )
        r_landed = 10.0 if self.landed else 0.0
        r_crash = -5.0 if self.crashed else 0.0

        r_expanded = (
            r_xy + r_alt + r_vel + r_att + r_energy + r_obstacle + r_landed + r_crash
        )
        r_default = float(max(0.0, 2.0 - d_xy**4))
        r_nir = float(-(d_xy**2 + altitude_error**2) - 0.01 * abs(vel[2]))

        self.last_reward_components = {
            "reward": {
                "expanded": r_expanded,
                "nir": r_nir,
                "default": r_default,
                "pos": r_xy,
                "alt": r_alt,
                "vel": r_vel,
                "att": r_att,
                "energy": r_energy,
                "obstacle": r_obstacle,
                "landed": r_landed,
                "crash": r_crash,
            },
            "metrics": {
                "pos_error": d_xy,
                "altitude_error": altitude_error,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "speed": float(np.linalg.norm(vel)),
                "roll": float(rpy[0]),
                "pitch": float(rpy[1]),
                "rpm_mean": float(np.mean(last_rpm)),
                "rpm_spread": float(np.std(last_rpm)),
                "failed": float(self.crashed),
                "landed": float(self.landed),
            },
        }
        return self.last_reward_components["reward"].get(self.REWARD_MODE, r_expanded)

    ########################################################################
    # Termination / info #####################################################
    ########################################################################

    def _computeTerminated(self):
        return self.landed or self.crashed

    def _computeTruncated(self):
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self):
        info = {}
        for key, value in self.last_reward_components.get("reward", {}).items():
            info[f"reward_{key}"] = value
        for key, value in self.last_reward_components.get("metrics", {}).items():
            info[f"metric_{key}"] = value
        info["cfg_rpm_range"] = self.RPM_RANGE
        info["cfg_episode_len_sec"] = self.EPISODE_LEN_SEC
        info["cfg_reward_mode"] = self.REWARD_MODE
        info["cfg_n_obstacles"] = self.N_OBSTACLES
        return info
