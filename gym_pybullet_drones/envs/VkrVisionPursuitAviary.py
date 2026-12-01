"""End-to-end RGB pursuit environment.

Observation is a dictionary with a camera image and a small IMU vector.  No
ground-truth target or obstacle coordinates are exposed.
"""

import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.utils.enums import ObservationType


class VkrVisionPursuitAviary(VkrStreamingPursuitAviary):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("obs", ObservationType.RGB)
        kwargs.setdefault("img_res", [128, 96])
        kwargs.setdefault("img_frame_per_sec", 15)
        kwargs.setdefault("cam_fov", 75.0)
        super().__init__(*args, **kwargs)

    def _observationSpace(self):
        h, w = int(self.IMG_RES[1]), int(self.IMG_RES[0])
        return spaces.Dict({
            "image": spaces.Box(low=0, high=255, shape=(3, h, w), dtype=np.uint8),
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32),
        })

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
        super()._computeObs()
        rgb = np.asarray(self.rgb[0], dtype=np.uint8)
        # channel-first
        image = np.transpose(rgb[:, :, :3], (2, 0, 1)).copy()
        state = self._imu_state()
        return {"image": image, "state": state}
