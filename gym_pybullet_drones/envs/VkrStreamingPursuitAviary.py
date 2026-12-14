"""Streaming pursuit task for the VKR RL pipeline.

The drone follows a target that moves along an endless corridor.  The world is
generated in 5 m chunks ahead of the drone: old chunks are removed, new ones
with obstacle patterns are created.  The target follows the centres of the
gates, so it is always reachable and the drone has to keep moving forward.

This environment is the *privileged* (teacher) version: observations contain
kinematic state, the target offset in the drone frame and a 15-ray lidar fan.
Vision-based variants are built on top of it.
"""

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


class VkrStreamingPursuitAviary(VkrHoverAviary):
    """Catch a target that flies through an endlessly generated corridor."""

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
        random_init_xy: float = 0.0,
        random_init_z_range=(1.2, 1.2),
        mass_range: float = 0.10,
        kf_range: float = 0.10,
        drag_range: float = 0.30,
        chunk_len: float = 5.0,
        pos_sigma: float = 0.5,
        precision_weight: float = 0.0,
        corridor_half_width: float = 3.0,
        ceiling: float = 2.8,
        target_speed: float = 1.1,
        target_speed_range: float = 0.15,
        maneuver_scale: float = 1.0,
        speed_variation: float = 0.20,
        reverse_prob: float = 0.35,
        endless: bool = False,
        capture_radius: float = 0.30,
        capture_steps: int = 8,
        active_behind: float = 10.0,
        active_ahead: float = 25.0,
        n_rays: int = 15,
        ray_range: float = 10.0,
        img_res=None,
        img_frame_per_sec=None,
        cam_fov: float = 75.0,
    ):
        # Attributes required before BaseAviary.__init__(), because
        # _observationSpace() and _addObstacles() are called inside it.
        self.CHUNK_LEN = float(chunk_len)
        self.CORRIDOR_HALF = float(corridor_half_width)
        self.CEIL = float(ceiling)
        self.TARGET_SPEED = float(target_speed)
        self.TARGET_SPEED_RANGE = float(target_speed_range)
        self.MANEUVER_SCALE = float(maneuver_scale)
        self.SPEED_VARIATION = float(speed_variation)
        self.REVERSE_PROB = float(reverse_prob)
        self.ENDLESS = bool(endless)
        self.CAPTURE_RADIUS = float(capture_radius)
        self.CAPTURE_STEPS = int(capture_steps)
        self.ACTIVE_BEHIND = float(active_behind)
        self.ACTIVE_AHEAD = float(active_ahead)
        self.N_RAYS = int(n_rays)
        self.RAY_RANGE = float(ray_range)

        self._chunks = []
        self._gates = {}
        self._chunk_pattern = {}
        self._chunk_speed = {}
        self._next_index = 0
        self._episode_seed = 0
        self._target_dir = 1
        self._reverse_remaining = 0.0
        self._last_reverse_chunk = -1
        self._max_target_x = 0.0

        self.obstacle_bodies = []
        self.obstacle_specs = []
        self.target_body = None
        self.target_pos = np.array([3.0, 0.0, 1.2])
        self.target_vel = np.array([float(target_speed), 0.0, 0.0])
        self.captured = False
        self.collided = False
        self._capture_counter = 0
        self._min_distance = float("inf")
        self._prev_distance = None
        self._capture_rewarded = False
        self._lost = False

        if initial_xyzs is None:
            initial_xyzs = np.array([[0.0, 0.0, 1.2]])
        if initial_rpys is None:
            initial_rpys = np.array([[0.0, 0.0, 0.0]])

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
            img_res=img_res,
            img_frame_per_sec=img_frame_per_sec,
            cam_fov=cam_fov,
        )
        self.OBSTACLES = True

    ########################################################################
    # Chunk management ######################################################
    ########################################################################

    def _ensure_chunks_ahead(self, target_x):
        while (not self._chunks) or (self._chunks[-1]["x1"] < target_x):
            self._generate_chunk(self._next_index)
            self._next_index += 1

    def _generate_chunk(self, index):
        rng = np.random.default_rng(self._episode_seed + index * 9973)
        x0 = float(index * self.CHUNK_LEN)
        x1 = x0 + self.CHUNK_LEN

        cycle = ("left", "right", "over", "under", "slalom")
        pattern = "start" if index == 0 else cycle[(index - 1) % len(cycle)]

        if index == 0:
            gate_y, gate_z = 0.0, 1.2
        else:
            prev_y, prev_z = self._gates[index - 1]
            lateral = float(rng.uniform(1.6, 2.5)) * self.MANEUVER_SCALE
            vertical = float(rng.uniform(0.7, 1.1)) * self.MANEUVER_SCALE

            if pattern in ("left", "right", "slalom"):
                if pattern == "left":
                    side = -1.0
                elif pattern == "right":
                    side = 1.0
                else:
                    side = 1.0 if index % 2 == 0 else -1.0
                gate_y = float(np.clip(prev_y + side * lateral, -2.2, 2.2))
                if abs(gate_y - prev_y) < 0.7:
                    gate_y = float(np.clip(prev_y - side * lateral, -2.2, 2.2))
                gate_z = float(np.clip(prev_z + rng.uniform(-0.12, 0.12), 0.8, 1.7))
            else:
                z_side = 1.0 if pattern == "over" else -1.0
                gate_z = float(np.clip(prev_z + z_side * vertical, 0.75, 2.2))
                if abs(gate_z - prev_z) < 0.4:
                    gate_z = float(np.clip(prev_z - z_side * vertical, 0.75, 2.2))
                gate_y = float(np.clip(prev_y + rng.uniform(-0.35, 0.35), -2.2, 2.2))

        self._gates[index] = (gate_y, gate_z)
        self._chunk_pattern[index] = pattern
        self._chunk_speed[index] = float(
            self.TARGET_SPEED
            * rng.uniform(1.0 - self.SPEED_VARIATION, 1.0 + self.SPEED_VARIATION)
        )

        bodies = []
        if index > 0:
            thick = 0.18
            lateral_color = [0.9, 0.45, 0.12, 1.0]
            vertical_color = [0.2, 0.65, 0.85, 1.0]

            def add_box(cx, cy, cz, hx, hy, hz, color):
                if hy <= 0.03 or hz <= 0.03:
                    return
                col = p.createCollisionShape(
                    p.GEOM_BOX, halfExtents=[hx, hy, hz],
                    physicsClientId=self.CLIENT,
                )
                vis = p.createVisualShape(
                    p.GEOM_BOX, halfExtents=[hx, hy, hz],
                    rgbaColor=color, physicsClientId=self.CLIENT,
                )
                body = p.createMultiBody(
                    baseMass=0, baseCollisionShapeIndex=col,
                    baseVisualShapeIndex=vis,
                    basePosition=[cx, cy, cz], physicsClientId=self.CLIENT,
                )
                bodies.append(body)

            def add_lateral_gate(x, gap_y, gap_half):
                y_min, y_max = -self.CORRIDOR_HALF, self.CORRIDOR_HALF
                lo, hi = y_min, gap_y - gap_half
                if hi - lo > 0.05:
                    add_box(x, (lo + hi) / 2.0, self.CEIL / 2.0,
                            thick / 2.0, (hi - lo) / 2.0, self.CEIL / 2.0,
                            lateral_color)
                lo, hi = gap_y + gap_half, y_max
                if hi - lo > 0.05:
                    add_box(x, (lo + hi) / 2.0, self.CEIL / 2.0,
                            thick / 2.0, (hi - lo) / 2.0, self.CEIL / 2.0,
                            lateral_color)

            def add_vertical_gate(x, gap_z, gap_half):
                z_min, z_max = 0.0, self.CEIL
                lo, hi = z_min, gap_z - gap_half
                if hi - lo > 0.05:
                    add_box(x, 0.0, (lo + hi) / 2.0,
                            thick / 2.0, self.CORRIDOR_HALF, (hi - lo) / 2.0,
                            vertical_color)
                lo, hi = gap_z + gap_half, z_max
                if hi - lo > 0.05:
                    add_box(x, 0.0, (lo + hi) / 2.0,
                            thick / 2.0, self.CORRIDOR_HALF, (hi - lo) / 2.0,
                            vertical_color)

            if pattern in ("left", "right", "slalom"):
                xs = (x0 + 2.0, x0 + 3.8) if pattern == "slalom" else (x0 + 3.8,)
                gap_half = 0.9 if pattern == "slalom" else 0.85
                for xp in xs:
                    gap_y, gap_z = self._target_route_at(xp)
                    add_lateral_gate(xp, gap_y, gap_half)
                    self.obstacle_specs.append({
                        "chunk": index,
                        "pattern": pattern,
                        "x": float(xp),
                        "gap_y": float(gap_y),
                        "gap_z": float(gap_z),
                    })
            else:
                xp = x0 + 3.8
                gap_y, gap_z = self._target_route_at(xp)
                add_vertical_gate(xp, gap_z, 0.72)
                self.obstacle_specs.append({
                    "chunk": index,
                    "pattern": pattern,
                    "x": float(xp),
                    "gap_y": float(gap_y),
                    "gap_z": float(gap_z),
                })

        chunk = {
            "index": index,
            "x0": x0,
            "x1": x1,
            "gate_y": gate_y,
            "gate_z": gate_z,
            "pattern": pattern,
            "bodies": bodies,
        }
        self._chunks.append(chunk)
        self.obstacle_bodies.extend(bodies)

    def _remove_old_chunks(self, drone_x):
        keep = []
        for chunk in self._chunks:
            if chunk["x1"] < drone_x - self.ACTIVE_BEHIND:
                for body in chunk["bodies"]:
                    try:
                        p.removeBody(body, physicsClientId=self.CLIENT)
                    except Exception:
                        pass
                self.obstacle_bodies = [
                    b for b in self.obstacle_bodies if b not in chunk["bodies"]
                ]
            else:
                keep.append(chunk)
        self._chunks = keep

    def _target_route_at(self, x):
        if not self._gates:
            return 0.0, 1.2
        idx = int(np.floor(x / self.CHUNK_LEN))
        idx = int(np.clip(idx, 0, max(self._gates.keys())))
        x0 = idx * self.CHUNK_LEN
        t = float(np.clip((x - x0) / self.CHUNK_LEN, 0.0, 1.0))
        s = 3.0 * t * t - 2.0 * t * t * t
        y1, z1 = self._gates[idx]
        y0, z0 = self._gates.get(idx - 1, (y1, z1))
        return float(y0 + (y1 - y0) * s), float(z0 + (z1 - z0) * s)

    def _advance_target(self, dt):
        drone_pos = self._getDroneStateVector(0)[0:3]
        distance = float(np.linalg.norm(self.target_pos - drone_pos))

        chunk_idx = int(np.floor(max(float(self.target_pos[0]), 0.0) / self.CHUNK_LEN))
        base_speed = float(self._chunk_speed.get(chunk_idx, self.target_speed))
        speed = base_speed
        if distance > 4.0:
            speed *= 0.7
        if distance < 1.5:
            speed *= 1.15
        speed = float(np.clip(speed, 0.55, 1.6))

        # Occasionally reverse along the same route.  The target still follows
        # the gate curve, so a reversal is a real change of movement direction
        # that the drone has to react to.
        if self._target_dir > 0 and chunk_idx > self._last_reverse_chunk:
            self._last_reverse_chunk = chunk_idx
            if chunk_idx >= 2 and float(self.np_random.random()) < self.REVERSE_PROB:
                self._target_dir = -1
                self._reverse_remaining = float(
                    self.np_random.uniform(1.5, 3.0) * self.MANEUVER_SCALE
                )

        step = self._target_dir * speed * dt
        if self._target_dir < 0:
            step = max(step, -self._reverse_remaining)
            self._reverse_remaining = max(0.0, self._reverse_remaining + step)
            if self._reverse_remaining <= 1e-6:
                self._target_dir = 1

        new_x = float(np.clip(self.target_pos[0] + step, 0.5, 1e6))
        self._max_target_x = max(self._max_target_x, new_x)
        new_y, new_z = self._target_route_at(new_x)
        old_pos = self.target_pos.copy()
        self.target_pos = np.array([new_x, new_y, new_z], dtype=float)
        self.target_vel = (self.target_pos - old_pos) / max(dt, 1e-6)

        self.target_pos[1] = float(np.clip(
            self.target_pos[1],
            -self.CORRIDOR_HALF + 0.2,
            self.CORRIDOR_HALF - 0.2,
        ))
        self.target_pos[2] = float(np.clip(self.target_pos[2], 0.5, self.CEIL - 0.2))

        if self.target_body is not None:
            p.resetBasePositionAndOrientation(
                self.target_body, self.target_pos.tolist(), [0, 0, 0, 1],
                physicsClientId=self.CLIENT,
            )
        ahead_x = max(new_x, float(self.pos[0, 0]))
        self._ensure_chunks_ahead(ahead_x + self.ACTIVE_AHEAD)

    ########################################################################
    # Obstacles / target ####################################################
    ########################################################################

    def _addObstacles(self):
        # Base landmarks for RGB observations, if any.
        try:
            super()._addObstacles()
        except Exception:
            pass

        self.obstacle_bodies = []
        self.obstacle_specs = []
        self._chunks = []
        self._gates = {}
        self._chunk_pattern = {}
        self._chunk_speed = {}
        self._next_index = 0
        self._target_dir = 1
        self._reverse_remaining = 0.0
        self._last_reverse_chunk = -1
        self._max_target_x = 0.0
        self.captured = False
        self.collided = False
        self._capture_counter = 0
        self._min_distance = float("inf")
        self._prev_distance = None
        self._capture_rewarded = False
        self._lost = False

        rng = self.np_random
        self.target_speed = float(
            self.TARGET_SPEED
            * rng.uniform(1.0 - self.TARGET_SPEED_RANGE, 1.0 + self.TARGET_SPEED_RANGE)
        )

        self._episode_seed = int(rng.integers(0, 2 ** 31))
        self._ensure_chunks_ahead(self.ACTIVE_AHEAD)

        self.target_pos = np.array([3.0, 0.0, 1.2])
        self.target_vel = np.array([self.target_speed, 0.0, 0.0])
        if self.target_body is not None:
            try:
                p.removeBody(self.target_body, physicsClientId=self.CLIENT)
            except Exception:
                pass
            self.target_body = None
        vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.20,
            rgbaColor=[0.95, 0.12, 0.12, 1.0],
            physicsClientId=self.CLIENT,
        )
        self.target_body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis,
            basePosition=self.target_pos.tolist(),
            physicsClientId=self.CLIENT,
        )

    def _spawnTarget(self):
        pass

    ########################################################################
    # Step ##################################################################
    ########################################################################

    def step(self, action):
        drone_x = float(self.pos[0, 0])
        self._ensure_chunks_ahead(drone_x + self.ACTIVE_AHEAD)
        self._remove_old_chunks(drone_x)
        self._advance_target(1.0 / self.CTRL_FREQ)
        return super().step(action)

    ########################################################################
    # Observation ###########################################################
    ########################################################################

    def _extra_observation_size(self):
        return 3 + 3 + self.N_RAYS

    def _observationSpace(self):
        base_space = super()._observationSpace()
        if self.OBS_TYPE != ObservationType.KIN:
            return base_space
        extra = self._extra_observation_size()
        low = np.hstack([
            base_space.low,
            np.tile(-np.inf * np.ones(extra), (self.NUM_DRONES, 1)),
        ])
        high = np.hstack([
            base_space.high,
            np.tile(np.inf * np.ones(extra), (self.NUM_DRONES, 1)),
        ])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _compute_rays(self, pos, yaw):
        c = np.cos(yaw)
        s = np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        rays = []
        for ha in (-60.0, -30.0, 0.0, 30.0, 60.0):
            for va in (-20.0, 0.0, 20.0):
                hr = np.deg2rad(ha)
                vr = np.deg2rad(va)
                body_dir = np.array([
                    np.cos(vr) * np.cos(hr),
                    np.cos(vr) * np.sin(hr),
                    np.sin(vr),
                ])
                world_dir = rz @ body_dir
                start = pos + 0.1 * world_dir
                end = pos + self.RAY_RANGE * world_dir
                result = p.rayTest(
                    start.tolist(), end.tolist(), physicsClientId=self.CLIENT
                )
                fraction = 1.0
                hit = -1
                if result:
                    hit = int(result[0][0])
                    fraction = float(result[0][2])
                if hit == int(self.DRONE_IDS[0]):
                    fraction = 1.0
                if fraction < 0.999:
                    dist = 0.1 + fraction * (self.RAY_RANGE - 0.1)
                else:
                    dist = self.RAY_RANGE
                rays.append(dist / self.RAY_RANGE)
        return np.asarray(rays, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        if self.OBS_TYPE != ObservationType.KIN:
            return obs
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        rpy = state[7:10]
        vel = state[10:13]
        yaw = float(rpy[2])

        obs = np.asarray(obs, dtype=np.float32).copy()
        obs[0, 0:2] = 0.0

        c = np.cos(-yaw)
        s = np.sin(-yaw)
        r_body = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        offset_body = r_body @ (self.target_pos - pos)
        rel_vel_body = r_body @ (self.target_vel - vel)

        rays = self._compute_rays(pos, yaw)
        extra = np.hstack([offset_body, rel_vel_body, rays]).reshape(self.NUM_DRONES, -1)
        return np.hstack([obs, extra]).astype(np.float32)

    ########################################################################
    # Reward / termination / info ###########################################
    ########################################################################

    def _isFailure(self, state):
        return bool(
            abs(state[1]) > self.CORRIDOR_HALF + 0.5
            or state[2] > self.CEIL
            or state[2] < 0.05
            or abs(state[7]) > 0.8
            or abs(state[8]) > 0.8
        )

    def _checkCollision(self):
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

        if distance > 12.0:
            self._lost = True

        r_pos = 2.0 * float(np.exp(-((distance / 0.8) ** 2)))
        r_pos += 1.0 * float(np.exp(-((distance / 0.3) ** 2)))
        r_precision = -0.2 * distance
        vel_error = float(np.linalg.norm(vel - self.target_vel))
        r_vel = -0.05 * float(np.linalg.norm(vel)) - 0.05 * vel_error
        r_att = -0.5 * float(rpy[0] ** 2 + rpy[1] ** 2)
        yaw_err = float(np.arctan2(np.sin(rpy[2]), np.cos(rpy[2])))
        r_yaw = -0.2 * yaw_err * yaw_err
        rpm_delta = (last_rpm - self.HOVER_RPM) / max(self.HOVER_RPM * self.RPM_RANGE, 1.0)
        r_energy = -0.05 * float(np.mean(rpm_delta ** 2))

        if self._prev_distance is None:
            r_progress = 0.0
        else:
            r_progress = float(np.clip(3.0 * (self._prev_distance - distance), -0.5, 0.5))
        self._prev_distance = distance

        if distance > 1e-6:
            unit = (self.target_pos - pos) / distance
            r_approach = float(np.clip(0.3 * np.dot(vel, unit), -0.5, 0.5))
        else:
            r_approach = 0.0

        target_speed_norm = max(float(np.linalg.norm(self.target_vel)), 1e-6)
        r_forward = 0.5 * float(np.clip(
            np.dot(vel, self.target_vel) / target_speed_norm, -1.0, 1.0
        ))
        r_alt = -0.5 * float((pos[2] - 1.2) ** 2)

        rays = self._compute_rays(pos, float(rpy[2]))
        min_ray = float(np.min(rays)) * self.RAY_RANGE if rays.size else self.RAY_RANGE
        r_clearance = 0.0
        if min_ray < 1.0:
            r_clearance = -2.0 * float(np.exp(-min_ray / 0.4))

        r_obstacle = -20.0 if self.collided else 0.0
        r_capture = 10.0 if (self.captured and not self._capture_rewarded) else 0.0
        if r_capture > 0.0:
            self._capture_rewarded = True
        r_lost = -10.0 if self._lost else 0.0
        r_failure = -5.0 if (failed and not self.collided) else 0.0

        r_expanded = (
            r_pos + r_precision + r_vel + r_att + r_yaw + r_energy
            + r_progress + r_approach + r_forward + r_alt
            + r_clearance + r_obstacle + r_capture + r_lost + r_failure
        )

        r_default = float(max(0.0, 2.0 - distance ** 4))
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
                "yaw": r_yaw,
                "energy": r_energy,
                "progress": r_progress,
                "approach": r_approach,
                "forward": r_forward,
                "alt": r_alt,
                "clearance": r_clearance,
                "obstacle": r_obstacle,
                "capture": r_capture,
                "lost": r_lost,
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
                "yaw": float(rpy[2]),
                "rpm_mean": float(np.mean(last_rpm)),
                "rpm_spread": float(np.std(last_rpm)),
                "failed": float(failed),
                "collision": float(self.collided),
                "captured": float(self.captured),
                "lost": float(self._lost),
                "min_ray": float(min_ray),
            },
        }
        return self.last_reward_components["reward"].get(self.REWARD_MODE, r_expanded)

    def _computeTerminated(self):
        state = self._getDroneStateVector(0)
        return bool(
            self.collided
            or self._lost
            or self._isFailure(state)
        )

    def _computeTruncated(self):
        if self.ENDLESS:
            return False
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self):
        info = {}
        for key, value in self.last_reward_components.get("reward", {}).items():
            info[f"reward_{key}"] = value
        for key, value in self.last_reward_components.get("metrics", {}).items():
            info[f"metric_{key}"] = value
        info["cfg_streaming"] = 1.0
        info["cfg_chunk_len"] = self.CHUNK_LEN
        info["cfg_target_speed"] = self.target_speed
        info["cfg_capture_radius"] = self.CAPTURE_RADIUS
        info["cfg_n_rays"] = self.N_RAYS
        info["cfg_maneuver_scale"] = self.MANEUVER_SCALE
        info["cfg_speed_variation"] = self.SPEED_VARIATION
        info["cfg_target_direction"] = float(self._target_dir)
        info["cfg_endless"] = float(self.ENDLESS)
        return info