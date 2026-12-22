"""Camera-based perception pursuit environment.

The policy never sees ground-truth coordinates.  Instead it receives a small
vector built from the onboard camera: a classical red-target detector, a
5x3 depth fan and the usual IMU state.
"""

import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics


def _detect_red_target(rgb: np.ndarray, fov_deg: float = 75.0):
    """Classical CV detector for the red sphere target.

    Returns dict with detection fields (all floats/scalars). No ground-truth.
    """
    h, w = rgb.shape[0], rgb.shape[1]
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    # Strict red mask: target is pure bright red; ignore orange/brown surfaces.
    mask = (r > 150) & (r > 2.4 * g + 10) & (r > 2.4 * b + 10)
    total = float(h * w)
    area = float(mask.sum())
    if area < 4.0:
        mask = (r > 130) & (r > 2.0 * g + 15) & (r > 2.0 * b + 15)
        area = float(mask.sum())
    empty = {
        "visible": 0.0, "cx": 0.0, "cy": 0.0, "ex": 0.0, "ey": 0.0,
        "area_norm": 0.0, "size_norm": 0.0, "bbox_w": 0.0, "bbox_h": 0.0,
        "confidence": 0.0,
    }
    if area < 4.0:
        return empty

    mask_u8 = (mask.astype(np.uint8) * 255)
    # Prefer cv2 connected components when available; fallback to whole-mask stats.
    try:
        import cv2
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        best = None
        best_score = -1.0
        for i in range(1, n):
            x, y, bw, bh, a = stats[i]
            if a < 4:
                continue
            cx_c, cy_c = centroids[i]
            aspect = min(bw, bh) / max(bw, bh, 1)
            fill = a / max(bw * bh, 1)
            # Prefer compact/red blob; penalize huge regions (walls/floor artifacts).
            size_penalty = 0.0 if a <= 0.25 * total else -1.0
            score = 2.0 * fill + 1.0 * aspect + 0.5 * min(a / 200.0, 1.0) + size_penalty
            if score > best_score:
                best_score = score
                best = (float(cx_c), float(cy_c), float(x), float(y), float(bw), float(bh), float(a), float(aspect), float(fill))
        if best is None:
            return empty
        cx, cy, x0, y0, bbox_w, bbox_h, area, aspect, fill = best
    except Exception:
        ys, xs = np.where(mask)
        cx = float(xs.mean()); cy = float(ys.mean())
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox_w = float(x1 - x0 + 1); bbox_h = float(y1 - y0 + 1)
        aspect = min(bbox_w, bbox_h) / max(bbox_w, bbox_h, 1.0)
        fill = area / max(bbox_w * bbox_h, 1.0)

    # Reject implausibly large detections (usually not the sphere).
    if area > 0.35 * total:
        return empty

    ex = (cx - w / 2.0) / (w / 2.0)
    ey = (cy - h / 2.0) / (h / 2.0)
    area_norm = area / total
    size_norm = float(np.sqrt(area) / max(h, 1))
    confidence = float(np.clip(0.45 * aspect + 0.35 * fill + 0.20 * min(area / 50.0, 1.0), 0.0, 1.0))
    return {
        "visible": 1.0,
        "cx": float(cx),
        "cy": float(cy),
        "ex": float(np.clip(ex, -1.5, 1.5)),
        "ey": float(np.clip(ey, -1.5, 1.5)),
        "area_norm": float(area_norm),
        "size_norm": float(size_norm),
        "bbox_w": float(bbox_w) / w,
        "bbox_h": float(bbox_h) / h,
        "confidence": confidence,
    }


def _estimate_distance_m(det: dict, depth_m: np.ndarray, fov_deg: float, target_diameter_m: float = 0.40):
    """Estimate distance to target. Uses depth median on mask area when visible,
    falls back to apparent size geometry."""
    if det["visible"] < 0.5:
        return 10.0, 0.0
    h, w = depth_m.shape
    cx, cy = det["cx"], det["cy"]
    bw = max(det["bbox_w"] * w, 4.0)
    bh = max(det["bbox_h"] * h, 4.0)
    x0 = int(np.clip(cx - bw / 2.0, 0, w - 1))
    x1 = int(np.clip(cx + bw / 2.0, 0, w - 1))
    y0 = int(np.clip(cy - bh / 2.0, 0, h - 1))
    y1 = int(np.clip(cy + bh / 2.0, 0, h - 1))
    patch = depth_m[y0:y1 + 1, x0:x1 + 1]
    dist_depth = 10.0
    depth_conf = 0.0
    if patch.size > 0:
        valid = patch[(patch > 0.05) & (patch < 20.0)]
        if valid.size > 0:
            # Use lower quantile: patch includes background around the sphere.
            dist_depth = float(np.percentile(valid, 25))
            # Depth buffer is noisy on small low-res targets; modest trust.
            depth_conf = float(min(0.45, valid.size / max(patch.size, 1) * 0.6))

    # Apparent-size estimate from blob area (circle-equivalent diameter). More
    # robust than bbox when the projected sphere is partially clipped/blurred.
    f_px = (w / 2.0) / max(np.tan(np.deg2rad(fov_deg / 2.0)), 1e-6)
    area_px = max(float(det.get("area_norm", 0.0)) * h * w, 1.0)
    diam_px = 2.0 * float(np.sqrt(area_px / np.pi))
    bbox_diam = max(det["bbox_h"] * h, det["bbox_w"] * w, 1.0)
    diam_px = max(diam_px, bbox_diam * 0.5)
    dist_size = float(np.clip(f_px * target_diameter_m / max(diam_px, 1.0), 0.1, 20.0))

    # Fuse: prefer depth when confident, else size.
    # Camera image aspect is 1.0 while resolution is 4:3; the sphere blob is
    # horizontally stretched, so use empirically calibrated apparent-size scale.
    dist_size_cal = float(dist_size * 0.42)
    if depth_conf > 0.25:
        dist = 0.35 * dist_depth + 0.65 * dist_size_cal
        conf = 0.5 + 0.5 * depth_conf
    else:
        dist = dist_size_cal
        conf = 0.4 * float(det["confidence"])
    return float(np.clip(dist, 0.1, 20.0)), float(np.clip(conf, 0.0, 1.0))


class VkrPerceptionPursuitAviary(VkrStreamingPursuitAviary):
    """Hybrid CV+RL observation: explicit red-target detection + depth fan + IMU."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("obs", ObservationType.RGB)
        kwargs.setdefault("img_res", [128, 96])
        kwargs.setdefault("img_frame_per_sec", 15)
        kwargs.setdefault("cam_fov", 90.0)
        # [visible, ex, ey, size_norm, dist_norm, conf, hold_err] + depth(15) + imu(15)
        self._perception_dim = 7 + 15 + 15
        self.target_distance_ref = float(kwargs.pop("target_distance_ref", 2.5))
        super().__init__(*args, **kwargs)
        # Keep OBS_TYPE as RGB internally so BaseAviary captures camera frames,
        # but expose compact vector observation space.
        self._vision_obs_type = ObservationType.RGB
        self.last_detection = {}

    def _getDroneImages(self, nth_drone, segmentation: bool = True):
        """Forward-facing camera mounted on the drone front face (nose).

        A gimbal-stabilized orientation (yaw-only, roll/pitch damped) is used for
        the camera to reduce image shake from attitude oscillations, while the
        camera position still follows the drone body.
        """
        if self.IMG_RES is None:
            print("[ERROR] in VkrPerceptionPursuitAviary._getDroneImages(), remember to set self.IMG_RES")
            exit()
        rot_mat = np.array(p.getMatrixFromQuaternion(self.quat[nth_drone, :])).reshape(3, 3)
        # Gimbal-stabilized camera basis: keep yaw, level roll/pitch.
        yaw = float(self.rpy[nth_drone, 2])
        cy, sy = np.cos(yaw), np.sin(yaw)
        cam_rot = np.array([[cy, -sy, 0.0],
                            [sy,  cy, 0.0],
                            [0.0, 0.0, 1.0]], dtype=float)
        # Front-mounted camera: at nose, looking forward (+X body/yaw axis) with slight downward tilt.
        cam_eye = np.array(self.pos[nth_drone, :]) + rot_mat @ np.array([0.10, 0.0, 0.0])
        target = np.array(self.pos[nth_drone, :]) + cam_rot @ np.array([10.0, 0.0, -0.20])
        cam_up = cam_rot @ np.array([0.0, 0.0, 1.0])
        view = p.computeViewMatrix(cameraEyePosition=cam_eye.tolist(),
                                   cameraTargetPosition=target.tolist(),
                                   cameraUpVector=cam_up.tolist(),
                                   physicsClientId=self.CLIENT)
        aspect = float(self.IMG_RES[0]) / max(1.0, float(self.IMG_RES[1]))
        proj = p.computeProjectionMatrixFOV(fov=getattr(self, "CAM_FOV", 90.0),
                                            aspect=aspect,
                                            nearVal=0.05,
                                            farVal=100.0)
        seg_flag = p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX if segmentation else p.ER_NO_SEGMENTATION_MASK
        w, h, rgb, dep, seg = p.getCameraImage(width=self.IMG_RES[0],
                                               height=self.IMG_RES[1],
                                               shadow=1,
                                               viewMatrix=view,
                                               projectionMatrix=proj,
                                               flags=seg_flag,
                                               physicsClientId=self.CLIENT)
        rgb = np.reshape(rgb, (h, w, 4))
        dep = np.reshape(dep, (h, w))
        seg = np.reshape(seg, (h, w))
        return rgb, dep, seg

    def _observationSpace(self):
        return spaces.Box(
            low=-np.inf, high=np.inf, shape=(1, self._perception_dim), dtype=np.float32
        )

    def _depth_buffer_to_meters(self, dep: np.ndarray) -> np.ndarray:
        near = float(getattr(self, "L", 0.04))
        far = 1000.0
        denom = far + near - dep * (far - near)
        depth_m = np.where(denom > 1e-9, (2.0 * far * near) / np.clip(denom, 1e-9, None), far)
        return np.clip(depth_m, 0.0, 20.0).astype(np.float32)

    def _depth_fan(self, depth_m: np.ndarray):
        h, w = depth_m.shape
        cols = 5
        rows = 3
        fan = np.zeros(cols * rows, dtype=np.float32)
        cw = max(w // cols, 1)
        ch = max(h // rows, 1)
        idx = 0
        for r in range(rows):
            for c in range(cols):
                patch = depth_m[r * ch:min((r + 1) * ch, h), c * cw:min((c + 1) * cw, w)]
                d = float(np.min(patch)) if patch.size else 10.0
                fan[idx] = float(np.clip(d, 0.0, 10.0) / 10.0)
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
        # Capture camera (BaseRLAviary behavior for RGB obs type).
        # OBS_TYPE is RGB in this class, so super()._computeObs() captures images.
        super(VkrStreamingPursuitAviary, self)._computeObs()  # BaseRLAviary capture
        rgb = np.asarray(self.rgb[0], dtype=np.uint8)
        dep = np.asarray(self.dep[0], dtype=np.float32)
        depth_m = self._depth_buffer_to_meters(dep)
        det = _detect_red_target(rgb, fov_deg=getattr(self, "CAM_FOV", 75.0))
        dist_m, dist_conf = _estimate_distance_m(det, depth_m, fov_deg=getattr(self, "CAM_FOV", 75.0))
        det["distance_m"] = float(dist_m)
        det["distance_conf"] = float(dist_conf)
        det["distance_error"] = float(dist_m - self.target_distance_ref) if det["visible"] > 0.5 else 0.0
        self.last_detection = det

        visible = float(det["visible"])
        ex = float(det["ex"])
        ey = float(det["ey"])
        size_norm = float(det["size_norm"])
        dist_norm = float(np.clip(dist_m / 10.0, 0.0, 1.0))
        conf = float(det["confidence"]) * (0.5 + 0.5 * dist_conf)
        hold_err = float(np.clip(dist_m - self.target_distance_ref, -5.0, 5.0) / 5.0) if visible > 0.5 else 1.0

        feat = np.array([visible, ex, ey, size_norm, dist_norm, conf, hold_err], dtype=np.float32)
        fan = self._depth_fan(depth_m)
        imu = self._imu_state()
        vec = np.hstack([feat, fan, imu]).reshape(1, -1).astype(np.float32)
        return vec

    def _computeReward(self):
        reward = super()._computeReward()
        det = getattr(self, "last_detection", None)
        if not det:
            return reward
        visible = float(det.get("visible", 0.0))
        ex = float(det.get("ex", 0.0))
        ey = float(det.get("ey", 0.0))
        dist_err = float(det.get("distance_error", 0.0))
        conf = float(det.get("confidence", 0.0))
        # Hybrid CV reward: keep target detected, centered, and at desired distance.
        r_visible = 0.4 * visible - 0.6 * (1.0 - visible)
        r_center = -0.6 * visible * (ex * ex + ey * ey)
        r_hold = -0.15 * visible * abs(dist_err)
        r_detect = r_visible + r_center + r_hold
        reward = float(reward + r_detect)
        # store for info
        if hasattr(self, "last_reward_components"):
            self.last_reward_components.setdefault("reward", {})["vision"] = float(r_detect)
            self.last_reward_components.setdefault("metrics", {})["target_visible"] = float(visible)
            self.last_reward_components.setdefault("metrics", {})["target_ex"] = float(ex)
            self.last_reward_components.setdefault("metrics", {})["target_ey"] = float(ey)
            self.last_reward_components.setdefault("metrics", {})["target_distance_est"] = float(det.get("distance_m", 0.0))
            self.last_reward_components.setdefault("metrics", {})["target_distance_err"] = float(dist_err)
            self.last_reward_components.setdefault("metrics", {})["target_confidence"] = float(conf)
        return reward

    def _computeInfo(self):
        info = super()._computeInfo()
        det = getattr(self, "last_detection", None) or {}
        info["metric_target_visible"] = float(det.get("visible", 0.0))
        info["metric_target_ex"] = float(det.get("ex", 0.0))
        info["metric_target_ey"] = float(det.get("ey", 0.0))
        info["metric_target_distance_est"] = float(det.get("distance_m", 0.0))
        info["metric_target_distance_err"] = float(det.get("distance_error", 0.0))
        info["metric_target_confidence"] = float(det.get("confidence", 0.0))
        info["reward_vision"] = float(self.last_reward_components.get("reward", {}).get("vision", 0.0))
        return info
