"""YOLO11 obstacle detector, post-processing and bypass strategy for VKR.

The detector consumes the onboard nose-camera RGB frame and returns a compact,
ground-truth-free description of the nearest obstacle:

* one of the six obstacle patterns (``left/right/over/under/slalom/portal``);
* the associated safe ``aperture`` box (if visible);
* a suggested bypass command in the drone body frame ``(vy, vz, speed_scale)``.

Inference defaults come from the real-corridor tuning of YOLO11n v3:
``conf=0.35``, ``iou=0.45``, ``agnostic_nms=True``, ``max_det=20``, followed by
"nearest obstacle = largest obstacle bbox area" and aperture association by
proximity to that obstacle.  See ``reports/vkr/YOLO_DATASET.md``.
"""

import os
from pathlib import Path

import numpy as np

YOLO_CLASSES = ["left", "right", "over", "under", "slalom", "portal", "aperture"]
OBSTACLE_CLASSES = YOLO_CLASSES[:6]
APERTURE_ID = len(OBSTACLE_CLASSES)

DEFAULT_YOLO_CONF = 0.35
DEFAULT_YOLO_IOU = 0.45
DEFAULT_YOLO_AGNOSTIC = True
DEFAULT_YOLO_MAX_DET = 20

YOLO_OBS_DIM = 16
"""Observation block appended to the 37-dim CV perception vector:

[0]      obstacle_visible
[1..6]   obstacle class one-hot (left, right, over, under, slalom, portal)
[7]      obstacle confidence
[8]      aperture_visible
[9]      aperture_ex (normalized horizontal image coordinate, clipped to +-1.5)
[10]     aperture_ey (normalized vertical image coordinate, clipped to +-1.5)
[11]     aperture area (w * h, clipped to [0, 1])
[12]     obstacle/aperture distance estimate / 10 m
[13]     bypass vy bias in body frame (negative = corridor -Y / image right)
[14]     bypass vz bias in body frame
[15]     bypass forward speed scale in (0, 1]
"""


def resolve_default_weights():
    """Locate the best locally available YOLO11n checkpoint (v3 > v2 > v1)."""
    override = os.environ.get("VKR_YOLO_WEIGHTS")
    if override:
        return override
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "results" / "vkr" / "yolo11" / f"yolo11n_{tag}" / "weights" / "best.pt"
        for tag in ("v3", "v2", "v1", "v1-2")
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "yolo11n.pt"


def _clamp(v, lo, hi):
    return float(np.clip(float(v), lo, hi))


class YoloObstacleDetector:
    """Wrapper around Ultralytics YOLO11 with corridor-specific post-processing."""

    def __init__(self, weights=None, conf=DEFAULT_YOLO_CONF, iou=DEFAULT_YOLO_IOU,
                 agnostic_nms=DEFAULT_YOLO_AGNOSTIC, max_det=DEFAULT_YOLO_MAX_DET,
                 device="cpu", imgsz=None):
        self.weights = weights or resolve_default_weights()
        self.conf = float(DEFAULT_YOLO_CONF if conf is None else conf)
        self.iou = float(DEFAULT_YOLO_IOU if iou is None else iou)
        self.agnostic_nms = bool(DEFAULT_YOLO_AGNOSTIC if agnostic_nms is None else agnostic_nms)
        self.max_det = int(DEFAULT_YOLO_MAX_DET if max_det is None else max_det)
        self.device = str(device)
        self.imgsz = imgsz
        self.model = None
        self.available = False
        self.load_error = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            self.available = True
        except Exception as exc:  # optional dependency / missing weights
            self.load_error = repr(exc)

    def _predict(self, rgb):
        kwargs = dict(
            conf=self.conf,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        if self.imgsz is not None:
            kwargs["imgsz"] = self.imgsz
        return self.model.predict(rgb, **kwargs)[0]

    def detect(self, rgb):
        """Return nearest-obstacle + aperture description from one RGB frame."""
        out = {
            "available": bool(self.available),
            "visible": 0.0,
            "class_id": -1,
            "pattern": None,
            "conf": 0.0,
            "bbox": (0.5, 0.5, 0.0, 0.0),
            "aperture_visible": 0.0,
            "aperture_bbox": (0.5, 0.5, 0.0, 0.0),
            "aperture_ex": 0.0,
            "aperture_ey": 0.0,
        }
        if not self.available:
            return out

        det = self._predict(rgb)
        names = det.names
        obstacles = []
        apertures = []
        for cls_idx, conf, box in zip(det.boxes.cls, det.boxes.conf, det.boxes.xywhn):
            name = names[int(cls_idx)]
            xc, yc, w, h = [float(v) for v in box.tolist()]
            item = {
                "name": name,
                "conf": float(conf),
                "xc": xc, "yc": yc, "w": w, "h": h,
                "area": w * h,
            }
            if name == "aperture":
                apertures.append(item)
            elif name in OBSTACLE_CLASSES:
                obstacles.append(item)

        if obstacles:
            # Nearest obstacle in the forward camera = largest visible bbox.
            primary = max(obstacles, key=lambda o: (o["area"], o["conf"]))
            out.update({
                "visible": 1.0,
                "class_id": OBSTACLE_CLASSES.index(primary["name"]),
                "pattern": primary["name"],
                "conf": primary["conf"],
                "bbox": (primary["xc"], primary["yc"], primary["w"], primary["h"]),
            })
            # Associate the aperture belonging to that same gate: prefer the
            # largest aperture near the primary obstacle center.
            near = [
                a for a in apertures
                if float(np.hypot(a["xc"] - primary["xc"], a["yc"] - primary["yc"])) <= 0.45
            ]
            pool = near if near else apertures
            if pool:
                ap = max(pool, key=lambda a: (a["area"], a["conf"]))
                if float(np.hypot(ap["xc"] - primary["xc"], ap["yc"] - primary["yc"])) <= 0.55:
                    out.update({
                        "aperture_visible": 1.0,
                        "aperture_bbox": (ap["xc"], ap["yc"], ap["w"], ap["h"]),
                        "aperture_ex": _clamp((ap["xc"] - 0.5) * 2.0, -1.5, 1.5),
                        "aperture_ey": _clamp((ap["yc"] - 0.5) * 2.0, -1.5, 1.5),
                    })
        return out


def estimate_obstacle_distance(det, depth_m=None):
    """Estimate range to the nearest gate from a depth patch, or bbox area."""
    if det.get("visible", 0.0) < 0.5:
        return 10.0
    h, w = (depth_m.shape if depth_m is not None and depth_m.size else (480, 640))
    xc, yc, bw, bh = det.get("aperture_bbox", det.get("bbox", (0.5, 0.5, 0.1, 0.1)))
    if depth_m is not None and depth_m.size:
        cx, cy = xc * w, yc * h
        half_w = max(bw * w * 0.5, 3.0)
        half_h = max(bh * h * 0.5, 3.0)
        x0 = int(np.clip(cx - half_w, 0, w - 1))
        x1 = int(np.clip(cx + half_w, 0, w - 1))
        y0 = int(np.clip(cy - half_h, 0, h - 1))
        y1 = int(np.clip(cy + half_h, 0, h - 1))
        patch = depth_m[y0:y1 + 1, x0:x1 + 1]
        valid = patch[(patch > 0.05) & (patch < 20.0)] if patch.size else None
        if valid is not None and valid.size > 0:
            return _clamp(float(np.percentile(valid, 20)), 0.3, 12.0)
    # Fallback: apparent size of the obstacle gate (calibrated for 640x480 FOV 90).
    area = max(float(det.get("bbox", (0.5, 0.5, 0.0, 0.0))[2])
               * float(det.get("bbox", (0.5, 0.5, 0.0, 0.0))[3]), 0.01)
    return _clamp(2.2 / float(np.sqrt(area)), 1.0, 12.0)


def bypass_strategy(det, depth_m=None):
    """Map a YOLO detection to a body-frame obstacle-avoidance command.

    Camera looks forward (+X body), up (+Z body); in a right-handed frame the
    image +x axis points toward world -Y.  Therefore moving toward an aperture
    at ``aperture_ex > 0`` requires a *negative* body-frame ``vy`` command.
    """
    vy = vz = 0.0
    speed_scale = 1.0
    dist = estimate_obstacle_distance(det, depth_m)
    nearness = _clamp((6.0 - dist) / 4.5, 0.0, 1.0)
    pattern = det.get("pattern")
    if pattern in ("left", "right", "slalom"):
        gain_y, gain_z, speed_cap = 1.0, 0.35, 0.85
    elif pattern in ("over", "under"):
        gain_y, gain_z, speed_cap = 0.25, 1.0, 0.85
    elif pattern == "portal":
        gain_y, gain_z, speed_cap = 0.9, 0.9, 0.70
    else:
        gain_y, gain_z, speed_cap = 0.8, 0.6, 0.90

    if det.get("aperture_visible", 0.0) > 0.5:
        ex = float(det["aperture_ex"])
        ey = float(det["aperture_ey"])
        vy = _clamp(-1.4 * gain_y * ex, -1.0, 1.0)
        vz = _clamp(-1.4 * gain_z * ey, -1.0, 1.0)
        align = float(np.hypot(ex, ey))
        speed_scale = _clamp(
            1.0 - nearness * (1.0 - speed_cap) * (0.4 + 0.6 * min(align, 1.0)),
            0.35, 1.0,
        )
    elif det.get("visible", 0.0) > 0.5:
        # Class fallback when the aperture box is not detected: steer to the
        # canonical side of the pattern.
        fallback = {
            "left": (-0.65, 0.0),
            "right": (0.65, 0.0),
            "over": (0.0, 0.65),
            "under": (0.0, -0.65),
            "slalom": (-0.45, 0.0),
            "portal": (0.0, 0.0),
        }
        vy, vz = fallback.get(pattern, (0.0, 0.0))
        speed_scale = _clamp(1.0 - 0.4 * nearness, 0.5, 1.0)

    return {
        "vy_bias": vy,
        "vz_bias": vz,
        "speed_scale": speed_scale,
        "distance_m": dist,
        "nearness": nearness,
        "confidence": float(det.get("conf", 0.0)) * (1.0 if det.get("aperture_visible", 0.0) > 0.5 else 0.5),
    }


def yolo_obs_vector(det, strategy):
    """Build the 16-dim YOLO observation block for the RL policy."""
    vec = np.zeros(YOLO_OBS_DIM, dtype=np.float32)
    vec[0] = float(det.get("visible", 0.0))
    cid = int(det.get("class_id", -1))
    if 0 <= cid < len(OBSTACLE_CLASSES):
        vec[1 + cid] = 1.0
    vec[7] = float(det.get("conf", 0.0))
    vec[8] = float(det.get("aperture_visible", 0.0))
    vec[9] = float(det.get("aperture_ex", 0.0))
    vec[10] = float(det.get("aperture_ey", 0.0))
    vec[11] = float(det.get("aperture_bbox", (0.5, 0.5, 0.0, 0.0))[2]
                    * det.get("aperture_bbox", (0.5, 0.5, 0.0, 0.0))[3])
    vec[12] = _clamp(float(strategy.get("distance_m", 10.0)) / 10.0, 0.0, 1.0)
    vec[13] = float(strategy.get("vy_bias", 0.0))
    vec[14] = float(strategy.get("vz_bias", 0.0))
    vec[15] = float(strategy.get("speed_scale", 1.0))
    return np.clip(vec, -1.5, 1.5)
