"""Hybrid CV+RL observation with a YOLO11 obstacle detector and bypass strategy.

Extends ``VkrPerceptionPursuitAviary`` (37-dim red-target + depth-fan + IMU
observation) with 16 YOLO-derived features describing the nearest obstacle,
its safe aperture and a suggested body-frame avoidance command (53 dims total).

``VkrPidYoloPerceptionPursuitAviary`` additionally injects the bypass command
into the PPO high-level velocity action before DSLPID converts it to RPMs;
``VkrYoloPerceptionPursuitAviary`` (``ActionType.RPM``) exposes the strategy
only through the observation so the learned RPM policy consumes it.
"""

import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import VkrPidGuidedMixin
from gym_pybullet_drones.envs.vkr_yolo_detector import (
    YOLO_OBS_DIM,
    YoloObstacleDetector,
    bypass_strategy,
    estimate_obstacle_distance,
    yolo_obs_vector,
)


def _empty_strategy():
    return {
        "vy_bias": 0.0,
        "vz_bias": 0.0,
        "speed_scale": 1.0,
        "distance_m": 10.0,
        "nearness": 0.0,
        "confidence": 0.0,
    }


class VkrYoloPerceptionPursuitAviary(VkrPerceptionPursuitAviary):
    """53-dim CV+YOLO observation (red target + depth + IMU + obstacle/aperture)."""

    def __init__(self, *args, **kwargs):
        yolo_weights = kwargs.pop("yolo_weights", None)
        yolo_conf = kwargs.pop("yolo_conf", None)
        yolo_iou = kwargs.pop("yolo_iou", None)
        yolo_agnostic = kwargs.pop("yolo_agnostic", None)
        yolo_max_det = kwargs.pop("yolo_max_det", None)
        yolo_device = kwargs.pop("yolo_device", "cpu")
        self.yolo_reward_weight = float(kwargs.pop("yolo_reward_weight", 0.25))
        kwargs.setdefault("img_res", [640, 480])
        kwargs.setdefault("cam_fov", 90.0)
        kwargs.setdefault("img_frame_per_sec", 15)
        kwargs.setdefault("target_distance_ref", 2.2)
        self.detector = YoloObstacleDetector(
            weights=yolo_weights,
            conf=yolo_conf,
            iou=yolo_iou,
            agnostic_nms=yolo_agnostic,
            max_det=yolo_max_det,
            device=yolo_device,
        )
        self.last_yolo = {}
        self.last_strategy = _empty_strategy()
        self._yolo_cache_key = None
        self._yolo_cache = None
        super().__init__(*args, **kwargs)

    def _observationSpace(self):
        return spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(1, self._perception_dim + YOLO_OBS_DIM), dtype=np.float32,
        )

    def _run_yolo(self, rgb, depth_m):
        """Run detection once per captured camera frame (cached between controls)."""
        freq = max(int(getattr(self, "IMG_CAPTURE_FREQ", 1)), 1)
        key = int(self.step_counter) // freq
        if self._yolo_cache_key == key and self._yolo_cache is not None:
            return self._yolo_cache
        det = self.detector.detect(rgb)
        det["distance_m"] = estimate_obstacle_distance(det, depth_m)
        strategy = bypass_strategy(det, depth_m)
        vec = yolo_obs_vector(det, strategy)
        self.last_yolo = det
        self.last_strategy = strategy
        self._yolo_cache_key = key
        self._yolo_cache = (vec, det, strategy)
        return self._yolo_cache

    def _computeObs(self):
        base = super()._computeObs()  # populates self.rgb / self.dep and 37-dim vector
        rgb = np.asarray(self.rgb[0], dtype=np.uint8)
        depth_m = self._depth_buffer_to_meters(np.asarray(self.dep[0], dtype=np.float32))
        yolo_vec, _, _ = self._run_yolo(rgb, depth_m)
        return np.hstack([base, yolo_vec.reshape(1, -1)]).astype(np.float32)

    def _computeReward(self):
        reward = super()._computeReward()
        det = getattr(self, "last_yolo", None) or {}
        strategy = getattr(self, "last_strategy", None) or _empty_strategy()
        vis = float(det.get("visible", 0.0))
        ap_vis = float(det.get("aperture_visible", 0.0))
        near = float(strategy.get("nearness", 0.0))
        align = float(np.hypot(det.get("aperture_ex", 0.0), det.get("aperture_ey", 0.0)))
        # Camera-only shaping: reward detecting the nearest obstacle and lining
        # up its safe aperture; penalize a missed aperture only when close.
        r_yolo = (
            0.20 * vis
            + 0.40 * ap_vis * float(np.exp(-(align ** 2) / 0.35))
            - 0.25 * near * (1.0 - ap_vis) * vis
        )
        r_yolo *= self.yolo_reward_weight
        if hasattr(self, "last_reward_components"):
            self.last_reward_components.setdefault("reward", {})["yolo"] = float(r_yolo)
            m = self.last_reward_components.setdefault("metrics", {})
            m["yolo_visible"] = vis
            m["yolo_class"] = float(det.get("class_id", -1))
            m["yolo_confidence"] = float(det.get("conf", 0.0))
            m["yolo_ap_visible"] = ap_vis
            m["yolo_ap_ex"] = float(det.get("aperture_ex", 0.0))
            m["yolo_ap_ey"] = float(det.get("aperture_ey", 0.0))
            m["yolo_dist_est"] = float(det.get("distance_m", 10.0))
        return float(reward + r_yolo)

    def _computeInfo(self):
        info = super()._computeInfo()
        det = getattr(self, "last_yolo", None) or {}
        strategy = getattr(self, "last_strategy", None) or _empty_strategy()
        info["metric_yolo_visible"] = float(det.get("visible", 0.0))
        info["metric_yolo_class"] = float(det.get("class_id", -1))
        info["metric_yolo_confidence"] = float(det.get("conf", 0.0))
        info["metric_yolo_ap_visible"] = float(det.get("aperture_visible", 0.0))
        info["metric_yolo_ap_ex"] = float(det.get("aperture_ex", 0.0))
        info["metric_yolo_ap_ey"] = float(det.get("aperture_ey", 0.0))
        info["metric_yolo_dist_est"] = float(det.get("distance_m", 10.0))
        info["metric_yolo_bypass_vy"] = float(strategy.get("vy_bias", 0.0))
        info["metric_yolo_bypass_vz"] = float(strategy.get("vz_bias", 0.0))
        info["metric_yolo_speed_scale"] = float(strategy.get("speed_scale", 1.0))
        info["reward_yolo"] = float(self.last_reward_components.get("reward", {}).get("yolo", 0.0))
        return info


class VkrPidYoloPerceptionPursuitAviary(VkrPidGuidedMixin, VkrYoloPerceptionPursuitAviary):
    """PID-guided variant that blends the YOLO bypass command into PPO actions."""

    def __init__(self, *args, **kwargs):
        self.yolo_strategy_weight = float(kwargs.pop("yolo_strategy_weight", 0.35))
        super().__init__(*args, **kwargs)

    def _preprocessAction(self, action):
        strategy = getattr(self, "last_strategy", None) or _empty_strategy()
        w = self.yolo_strategy_weight
        a = np.asarray(action, dtype=float).reshape(self.NUM_DRONES, 4).copy()
        # Only apply when the detector sees an obstacle.
        vis = float(getattr(self, "last_yolo", {}).get("visible", 0.0))
        if vis > 0.5 and w > 0.0:
            a[:, 0] *= float(strategy.get("speed_scale", 1.0))
            a[:, 1] = np.clip(a[:, 1] + w * float(strategy.get("vy_bias", 0.0)), -1.0, 1.0)
            a[:, 2] = np.clip(a[:, 2] + w * float(strategy.get("vz_bias", 0.0)), -1.0, 1.0)
        return super()._preprocessAction(a)
