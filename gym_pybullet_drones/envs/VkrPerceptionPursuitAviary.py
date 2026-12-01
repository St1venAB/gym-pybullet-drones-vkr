"""Camera-based perception pursuit environment.

The policy never sees ground-truth coordinates.  Instead it receives a small
vector built from the onboard camera: a classical red-target detector, a
5x3 depth fan and the usual IMU state.
"""

import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


class VkrPerceptionPursuitAviary(VkrStreamingPursuitAviary):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("obs", ObservationType.RGB)
        kwargs.setdefault("img_res", [128, 96])
        kwargs.setdefault("img_frame_per_sec", 15)
        kwargs.setdefault("cam_fov", 75.0)
        self._perception_dim = 4 + 15 + 15
        super().__init__(*args, **kwargs)
        self.OBS_TYPE = ObservationType.KIN  # we expose a compact vector

    def _observationSpace(self):
        return spaces.Box(
            low=-np.inf, high=np.inf, shape=(1, self._perception_dim), dtype=np.float32
        )

    def _target_detector(self):
        rgb = np.asarray(self.rgb[0], dtype=np.uint8)
        h, w = rgb.shape[0], rgb.shape[1]
        mask = (rgb[:, :, 0] > 150) & (rgb[:, :, 1] < 90) & (rgb[:, :, 2] < 90)
        if not np.any(mask):
            return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ys, xs = np.where(mask)
        cx = float(xs.mean())
        cy = float(ys.mean())
        area = float(mask.sum())
        fov = getattr(self, "CAM_FOV", 75.0)
        bearing = (cx - w / 2.0) / (w / 2.0) * np.tan(np.deg2rad(fov / 2.0))
        elevation = (cy - h / 2.0) / (h / 2.0) * np.tan(np.deg2rad(fov / 2.0))
        size = float(np.sqrt(area) / h)
        return np.array([bearing, elevation, size, 1.0], dtype=np.float32)

    def _depth_fan(self):
        dep = np.asarray(self.dep[0], dtype=np.float32)
        h, w = dep.shape
        near = float(getattr(self, "L", 0.04))
        far = 1000.0
        # Convert PyBullet's non-linear depth buffer to metres.
        denom = far + near - dep * (far - near)
        depth_m = np.where(denom > 1e-9, (2.0 * far * near) / np.clip(denom, 1e-9, None), far)
        cols = 5
        rows = 3
        fan = np.zeros(cols * rows, dtype=np.float32)
        cw = w // cols
        ch = h // rows
        idx = 0
        for r in range(rows):
            for c in range(cols):
                patch = depth_m[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
                d = float(np.min(patch)) if patch.size else far
                d = float(np.clip(d, 0.0, 10.0))
                fan[idx] = d / 10.0
                idx += 1
        return fan

    def _imu_state(self):
        state = self._getDroneStateVector(0)
        rpy = state[7:10]
        vel = state[10:13]
        ang = state[13:16]
        last = state[16:20]
        yaw = float(rpy[2])
        heading_err = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
        return np.hstack([rpy, vel, ang, last, [heading_err, float(state[2])]]).astype(np.float32)

    def _computeObs(self):
        # Trigger the camera capture in the base class.
        super()._computeObs()
        det = self._target_detector()
        fan = self._depth_fan()
        imu = self._imu_state()
        vec = np.hstack([det, fan, imu]).reshape(1, -1).astype(np.float32)
        return vec
