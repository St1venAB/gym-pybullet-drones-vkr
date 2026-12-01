"""Single-drone pursuit task for the VKR RL pipeline.

The drone has to catch a moving target that actively tries to escape, while
avoiding obstacles of two kinds:

* **vertical pillars** - tall cylinders that cannot be flown over, so they have
  to be bypassed horizontally (left/right);
* **full-width walls** - thin slabs that span the whole arena, so they have to
  be bypassed vertically (fly under or over).

The environment keeps the NIR configuration (CF2X, KIN observations, RPM
actions, 30 Hz control / 240 Hz physics, 8 s episodes, drag) and the expanded
reward / domain randomization machinery of :class:`VkrHoverAviary`.

Observation vector (per drone)::

    [ KIN (72) | target offset xyz (3) | target velocity xyz (3) |
      for each obstacle: offset xyz (3), half extents xyz (3), type (1), axis (1) ]
"""

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics

PILLAR = 0.0
WALL = 1.0


class VkrPursuitAviary(VkrHoverAviary):
    """Catch an evading target while avoiding mixed obstacles."""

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
        random_init_z_range=(0.8, 1.2),
        mass_range: float = 0.10,
        kf_range: float = 0.10,
        drag_range: float = 0.30,
        pos_sigma: float = 0.5,
        precision_weight: float = 0.0,
        n_pillars: int = 2,
        n_walls: int = 2,
        target_speed: float = 0.45,
        target_speed_range: float = 0.25,
        target_min_distance: float = 0.9,
        arena_x: float = 1.4,
        arena_y: float = 1.4,
        arena_z=(0.45, 1.55),
        capture_radius: float = 0.28,
        capture_steps: int = 10,
    ):
        # Attributes used by the overridden _observationSpace(), which is called
        # inside BaseAviary.__init__() before this constructor returns.
        self.N_PILLARS = int(n_pillars)
        self.N_WALLS = int(n_walls)
        self.N_OBSTACLES = self.N_PILLARS + self.N_WALLS
        self.obstacle_specs = []
        self.obstacle_bodies = []
        self.target_body = None
        self.target_pos = np.zeros(3)
        self.target_vel = np.zeros(3)
        self.target_speed = float(target_speed)
        self.TARGET_SPEED = float(target_speed)
        self.TARGET_SPEED_RANGE = float(target_speed_range)
        self.TARGET_MIN_DISTANCE = float(target_min_distance)
        self.ARENA_X = float(arena_x)
        self.ARENA_Y = float(arena_y)
        self.ARENA_Z = (float(arena_z[0]), float(arena_z[1]))
        self.CAPTURE_RADIUS = float(capture_radius)
        self.CAPTURE_STEPS = int(capture_steps)
        self.captured = False
        self.collided = False
        self._capture_counter = 0
        self._wander_dir = np.array([1.0, 0.0])
        self._wander_timer = 0.0
        self._min_distance = float("inf")
        self._prev_distance = None

        if initial_xyzs is None:
            # Start near the hover distribution so the transferred hover policy
            # is immediately in-distribution and only has to learn pursuit.
            initial_xyzs = np.array([[0.0, 0.0, 1.0]])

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

        # BaseAviary builds obstacles during reset() only when this flag is set.
        self.OBSTACLES = True

    ########################################################################
    # Obstacles and target ##################################################
    ########################################################################

    def _sample_xy(self, rng, occupied, min_distance, margin=0.0):
        low = np.array([-self.ARENA_X + margin, -self.ARENA_Y + margin])
        high = np.array([self.ARENA_X - margin, self.ARENA_Y - margin])
        candidate = low
        for _ in range(80):
            candidate = rng.uniform(low, high)
            if all(np.linalg.norm(candidate - point) >= min_distance for point in occupied):
                return candidate
        return candidate

    def _addObstacles(self):
        """Create a fresh obstacle field and place the target."""
        rng = self.np_random
        self.obstacle_specs = []
        self.obstacle_bodies = []
        self.target_body = None
        self.captured = False
        self.collided = False
        self._capture_counter = 0
        self._min_distance = float("inf")
        self._prev_distance = None
        self._wander_dir = rng.normal(size=2)
        self._wander_dir /= max(np.linalg.norm(self._wander_dir), 1e-6)
        self._wander_timer = 0.0
        self.target_speed = float(
            self.TARGET_SPEED
            * rng.uniform(1.0 - self.TARGET_SPEED_RANGE, 1.0 + self.TARGET_SPEED_RANGE)
        )

        drone_xy = self.INIT_XYZS[0, 0:2].copy()
        occupied = [drone_xy]

        # Vertical pillars: tall cylinders, bypassed horizontally.
        for _ in range(self.N_PILLARS):
            xy = self._sample_xy(rng, occupied, min_distance=0.55)
            occupied.append(xy)
            radius = float(rng.uniform(0.09, 0.15))
            # Taller than the 2.2 m crash ceiling, so the only way past a
            # pillar is to go around it horizontally.
            height = float(rng.uniform(2.6, 3.0))
            center = np.array([xy[0], xy[1], height / 2.0])
            col = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=radius,
                height=height,
                physicsClientId=self.CLIENT,
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=[0.25, 0.35, 0.85, 1.0],
                physicsClientId=self.CLIENT,
            )
            body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=center.tolist(),
                physicsClientId=self.CLIENT,
            )
            self.obstacle_bodies.append(body)
            self.obstacle_specs.append(
                {
                    "type": PILLAR,
                    "axis": 0.0,
                    "pos": center,
                    "half_extents": np.array([radius, radius, height / 2.0]),
                }
            )

        # Full-width walls: thin slabs, bypassed vertically by flying over/under.
        for _ in range(self.N_WALLS):
            axis = int(rng.integers(0, 2))  # 0: wall spans X, 1: spans Y
            span = self.ARENA_X if axis == 0 else self.ARENA_Y
            center_z = float(rng.uniform(0.95, 1.20))
            half_height = float(rng.uniform(0.18, 0.24))
            # Keep the wall away from the drone's spawn plane, otherwise the
            # episode would start with the drone already inside the slab.
            offset = float(rng.uniform(0.45, 0.95)) * (1.0 if rng.random() > 0.5 else -1.0)
            if axis == 0:
                center = np.array([0.0, offset, center_z])
                half_extents = np.array([span + 0.35, 0.06, half_height])
            else:
                center = np.array([offset, 0.0, center_z])
                half_extents = np.array([0.06, span + 0.35, half_height])
            col = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=half_extents.tolist(),
                physicsClientId=self.CLIENT,
            )
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents.tolist(),
                rgbaColor=[0.85, 0.55, 0.20, 1.0],
                physicsClientId=self.CLIENT,
            )
            body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=center.tolist(),
                physicsClientId=self.CLIENT,
            )
            self.obstacle_bodies.append(body)
            self.obstacle_specs.append(
                {
                    "type": WALL,
                    "axis": float(axis),
                    "pos": center,
                    "half_extents": half_extents,
                }
            )

        self._spawnTarget()

    def _pointBlocked(self, point, margin=0.10):
        """True if ``point`` lies inside (or very close to) any obstacle."""
        for spec in self.obstacle_specs:
            delta = np.abs(np.asarray(point) - spec["pos"])
            if spec["type"] == PILLAR:
                radial = float(np.linalg.norm(np.asarray(point)[0:2] - spec["pos"][0:2]))
                if (
                    delta[2] <= spec["half_extents"][2] + margin
                    and radial <= spec["half_extents"][0] + margin
                ):
                    return True
            elif bool(np.all(delta <= spec["half_extents"] + margin)):
                return True
        return False

    def _spawnTarget(self):
        """Place the evading target away from the drone and the obstacles."""
        rng = self.np_random
        drone = self.INIT_XYZS[0].copy()
        candidate = np.array([0.0, 0.0, 1.0])
        min_distance = max(0.3, self.TARGET_MIN_DISTANCE)
        for _ in range(120):
            xy = self._sample_xy(
                rng, [drone[0:2]], min_distance=max(0.25, min_distance - 0.1), margin=0.15
            )
            z = float(rng.uniform(self.ARENA_Z[0] + 0.35, self.ARENA_Z[1] - 0.15))
            candidate = np.array([xy[0], xy[1], z])
            if (
                np.linalg.norm(candidate - drone) >= min_distance
                and not self._pointBlocked(candidate, margin=0.2)
            ):
                break
        self.target_pos = candidate
        self.target_vel = np.zeros(3)
        if self.target_body is None:
            vis = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=0.12,
                rgbaColor=[0.9, 0.15, 0.15, 1.0],
                physicsClientId=self.CLIENT,
            )
            self.target_body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis,
                basePosition=self.target_pos.tolist(),
                physicsClientId=self.CLIENT,
            )
        else:
            p.resetBasePositionAndOrientation(
                self.target_body,
                self.target_pos.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT,
            )

    ########################################################################
    # Target dynamics #######################################################
    ########################################################################

    def _advanceTarget(self, dt):
        """Integrate a simple evader that runs away from the drone."""
        drone = self._getDroneStateVector(0)[0:3]
        delta = self.target_pos - drone
        distance = float(np.linalg.norm(delta))
        if distance > 1e-6:
            away = delta / distance
        else:
            away = np.array([1.0, 0.0, 0.0])

        # Escape when close, otherwise wander with a slowly rotating heading.
        self._wander_timer -= dt
        if self._wander_timer <= 0.0:
            angle = float(self.np_random.uniform(-0.9, 0.9))
            rot = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            self._wander_dir = rot @ self._wander_dir
            self._wander_dir /= max(np.linalg.norm(self._wander_dir), 1e-6)
            self._wander_timer = float(self.np_random.uniform(0.4, 1.0))

        if distance < 1.2:
            desired = away.copy()
            desired[2] *= 0.3
        else:
            desired = np.array(
                [self._wander_dir[0], self._wander_dir[1], 0.0]
            )
            desired[2] = 0.15 * np.tanh((1.0 - self.target_pos[2]) / 0.4)

        # Keep the target inside the arena and away from the limits.
        for i, bound in ((0, self.ARENA_X), (1, self.ARENA_Y)):
            if self.target_pos[i] > bound - 0.2:
                desired[i] -= 1.5 * (self.target_pos[i] - (bound - 0.2))
            elif self.target_pos[i] < -bound + 0.2:
                desired[i] += 1.5 * (-bound + 0.2 - self.target_pos[i])
        if self.target_pos[2] > self.ARENA_Z[1] - 0.1:
            desired[2] -= 1.0
        elif self.target_pos[2] < self.ARENA_Z[0] + 0.1:
            desired[2] += 1.0

        norm = float(np.linalg.norm(desired))
        if norm > 1e-6:
            desired = desired / norm * self.target_speed

        max_accel = 2.5
        self.target_vel += np.clip(
            desired - self.target_vel, -max_accel * dt, max_accel * dt
        )
        self.target_pos += self.target_vel * dt
        self.target_pos[0] = np.clip(self.target_pos[0], -self.ARENA_X, self.ARENA_X)
        self.target_pos[1] = np.clip(self.target_pos[1], -self.ARENA_Y, self.ARENA_Y)
        self.target_pos[2] = np.clip(self.target_pos[2], self.ARENA_Z[0], self.ARENA_Z[1])
        if self.target_body is not None:
            p.resetBasePositionAndOrientation(
                self.target_body,
                self.target_pos.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.CLIENT,
            )

    def step(self, action):
        """Move the target before the physics substeps of this control step."""
        self._advanceTarget(1.0 / self.CTRL_FREQ)
        return super().step(action)

    ########################################################################
    # Observation ############################################################
    ########################################################################

    def _extraObservationSize(self):
        # target offset (3) + target velocity (3) + per-obstacle 8 features
        return 6 + self.N_OBSTACLES * 8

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
        parts = [self.target_pos - pos, self.target_vel]
        for spec in self.obstacle_specs:
            parts.append(
                np.hstack(
                    [
                        spec["pos"] - pos,
                        spec["half_extents"],
                        np.array([spec["type"], spec["axis"]]),
                    ]
                )
            )
        extra = np.hstack(parts).reshape(self.NUM_DRONES, -1)
        return np.hstack([obs, extra]).astype(np.float32)

    ########################################################################
    # Reward / termination / info ###########################################
    ########################################################################

    def _isFailure(self, state):
        """Only the ground, the arena bounds and a hard tilt count as crashes."""
        return bool(
            abs(state[0]) > self.ARENA_X + 0.45
            or abs(state[1]) > self.ARENA_Y + 0.45
            or state[2] > 2.2
            or state[2] < 0.02
            or abs(state[7]) > 0.6
            or abs(state[8]) > 0.6
        )

    def _checkCollision(self):
        """True if the drone touches any obstacle body."""
        if not self.obstacle_bodies:
            return False
        contacts = p.getContactPoints(
            bodyA=self.DRONE_IDS[0], physicsClientId=self.CLIENT
        )
        obstacles = set(int(body) for body in self.obstacle_bodies)
        for contact in contacts:
            if int(contact[2]) in obstacles:
                return True
        return False

    def _obstacleSurfaceDistance(self, pos, spec):
        """Euclidean distance from ``pos`` to the surface of an obstacle."""
        pos = np.asarray(pos, dtype=float)
        if spec["type"] == PILLAR:
            center = np.asarray(spec["pos"], dtype=float)
            radius = float(spec["half_extents"][0])
            half_h = float(spec["half_extents"][2])
            radial = float(np.linalg.norm(pos[0:2] - center[0:2]))
            horiz = max(0.0, radial - radius)
            if center[2] - half_h <= pos[2] <= center[2] + half_h:
                vert = 0.0
            else:
                vert = min(
                    abs(pos[2] - (center[2] - half_h)),
                    abs(pos[2] - (center[2] + half_h)),
                )
            return float(np.hypot(horiz, vert))
        center = np.asarray(spec["pos"], dtype=float)
        he = np.asarray(spec["half_extents"], dtype=float)
        delta = np.abs(pos - center) - he
        return float(np.linalg.norm(np.clip(delta, 0.0, None)))

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        rpy = state[7:10]
        vel = state[10:13]
        last_rpm = state[16:20]

        distance = float(np.linalg.norm(self.target_pos - pos))
        self._min_distance = min(self._min_distance, distance)
        failed = self._isFailure(state)

        if self.collided or self._checkCollision():
            self.collided = True

        if distance < self.CAPTURE_RADIUS:
            self._capture_counter += 1
        else:
            self._capture_counter = 0
        if self._capture_counter >= self.CAPTURE_STEPS:
            self.captured = True

        # Distance shaping: a wide term pulls the drone across the arena, a
        # narrow term sharpens the final approach.
        r_pos = 2.0 * float(np.exp(-((distance / 0.8) ** 2)))
        r_pos += 1.0 * float(np.exp(-((distance / 0.3) ** 2)))
        r_precision = -self.PRECISION_WEIGHT * distance
        vel_error = float(np.linalg.norm(vel - self.target_vel))
        r_vel = -0.05 * float(np.linalg.norm(vel)) - 0.05 * vel_error
        r_att = -0.5 * float(rpy[0] ** 2 + rpy[1] ** 2)
        rpm_delta = (last_rpm - self.HOVER_RPM) / max(self.HOVER_RPM * self.RPM_RANGE, 1.0)
        r_energy = -0.05 * float(np.mean(rpm_delta**2))

        # Potential-based progress term. The evader moves, so the raw distance
        # is noisy, but the clipped difference still provides a dense learning
        # signal towards the target that a pure Gaussian does not.
        if self._prev_distance is None:
            r_progress = 0.0
        else:
            r_progress = float(np.clip(3.0 * (self._prev_distance - distance), -0.5, 0.5))
        self._prev_distance = distance

        # Radial approach speed: positive while the drone closes the gap. This
        # gives a much stronger gradient than the Gaussian far from the target.
        if distance > 1e-6:
            unit = (self.target_pos - pos) / distance
            r_approach = float(np.clip(0.3 * np.dot(vel, unit), -0.5, 0.5))
        else:
            r_approach = 0.0

        # Distance from the drone to the surface of every obstacle. A smooth
        # proximity penalty makes the policy thread the gaps instead of stopping
        # a safe distance away and never reaching the (moving) target.
        obstacle_distances = [self._obstacleSurfaceDistance(pos, spec) for spec in self.obstacle_specs]
        r_obstacle_prox = 0.0
        for d in obstacle_distances:
            r_obstacle_prox -= 2.0 * float(np.exp(-float(d) / 0.4))
        r_obstacle = -20.0 if self.collided else 0.0
        r_capture = 10.0 if self.captured else 0.0
        r_failure = -5.0 if (failed and not self.collided) else 0.0

        r_expanded = (
            r_pos
            + r_precision
            + r_vel
            + r_att
            + r_energy
            + r_progress
            + r_approach
            + r_obstacle
            + r_obstacle_prox
            + r_capture
            + r_failure
        )

        r_default = float(max(0.0, 2.0 - distance**4))
        r_nir = float(
            -(pos[0] ** 2 + pos[1] ** 2 + (pos[2] - 1.0) ** 2)
            - 0.01 * abs(vel[2])
            + (0.1 if abs(pos[2] - 1.0) < 0.05 else 0.0)
        )

        self.last_reward_components = {
            "reward": {
                "expanded": r_expanded,
                "nir": r_nir,
                "default": r_default,
                "pos": r_pos,
                "precision": r_precision,
                "vel": r_vel,
                "att": r_att,
                "energy": r_energy,
                "progress": r_progress,
                "approach": r_approach,
                "obstacle": r_obstacle,
                "obstacle_prox": r_obstacle_prox,
                "capture": r_capture,
                "failure": r_failure,
            },
            "metrics": {
                "pos_error": distance,
                "min_distance": float(self._min_distance),
                "target_speed": float(np.linalg.norm(self.target_vel)),
                "distance": distance,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "speed": float(np.linalg.norm(vel)),
                "roll": float(rpy[0]),
                "pitch": float(rpy[1]),
                "rpm_mean": float(np.mean(last_rpm)),
                "rpm_spread": float(np.std(last_rpm)),
                "failed": float(failed),
                "collision": float(self.collided),
                "captured": float(self.captured),
            },
        }
        return self.last_reward_components["reward"].get(self.REWARD_MODE, r_expanded)

    def _computeTerminated(self):
        return bool(self.captured or self.collided or self._isFailure(self._getDroneStateVector(0)))

    def _computeTruncated(self):
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self):
        info = super()._computeInfo()
        info["cfg_pursuit"] = 1.0
        info["cfg_n_pillars"] = self.N_PILLARS
        info["cfg_n_walls"] = self.N_WALLS
        info["cfg_target_speed"] = self.target_speed
        info["cfg_target_min_distance"] = self.TARGET_MIN_DISTANCE
        info["cfg_capture_radius"] = self.CAPTURE_RADIUS
        return info
