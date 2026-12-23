"""Reproducible real-corridor benchmark for YOLO11 obstacle detectors.

Collects nose-camera frames along the actual streaming corridor (not the
synthetic dataset distribution) and evaluates the tuned post-processing from
``gym_pybullet_drones.envs.vkr_yolo_detector``.

Example:
    py gym_pybullet_drones/examples/vkr_yolo_eval.py \
        --weights results/vkr/yolo11/yolo11n_v3/weights/best.pt
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.envs.vkr_yolo_detector import YoloObstacleDetector, bypass_strategy


def collect_corridor_frames(seed=6, patterns=4, image_size=(640, 480)):
    env = VkrPerceptionPursuitAviary(
        gui=False, record=False, randomize=False,
        img_res=list(image_size), cam_fov=90.0, endless=True,
        target_distance_ref=2.2, portal_offset_z=0.90, portal_offset_y=1.40,
    )
    env.reset(seed=seed)
    # Pre-generate enough downstream chunks so slalom/portal patterns are present.
    env._ensure_chunks_ahead(max(60.0, patterns * float(env.CHUNK_LEN) + 10.0))
    specs = sorted([s for s in env.obstacle_specs if s["chunk"] > 0], key=lambda s: s["x"])
    frames = []
    for s in specs[:patterns]:
        for dist in (1.5, 2.5, 3.5, 5.0):
            for dy, dyaw in ((0.0, 0.0), (0.25, 0.06), (-0.25, -0.06)):
                x = s["x"] - dist
                y = float(np.clip(s.get("gap_y", s.get("hole_y", 0.0)) + dy, -1.8, 1.8))
                z = float(np.clip(s.get("gap_z", s.get("hole_z", 1.2)) + dy * 0.1, 0.9, 1.9))
                quat = p.getQuaternionFromEuler([0.0, 0.0, dyaw], physicsClientId=env.CLIENT)
                env.pos[0] = np.array([x, y, z])
                env.rpy[0] = np.array([0.0, 0.0, dyaw])
                env.quat[0] = np.asarray(quat)
                p.resetBasePositionAndOrientation(
                    env.DRONE_IDS[0], [x, y, z], quat, physicsClientId=env.CLIENT
                )
                rgb, _, _ = env._getDroneImages(0, segmentation=False)
                frames.append({
                    "gt": s["pattern"],
                    "dist": dist,
                    "img": np.asarray(rgb, dtype=np.uint8)[:, :, :3].copy(),
                })
    env.close()
    return frames


def evaluate(frames, detector):
    per = Counter()
    ok = Counter()
    wrong = Counter()
    none = Counter()
    for f in frames:
        det = detector.detect(f["img"])
        _ = bypass_strategy(det)
        gt = f["gt"]
        per[gt] += 1
        if det["visible"] < 0.5:
            none[gt] += 1
        elif det["pattern"] == gt:
            ok[gt] += 1
        else:
            wrong[gt] += 1
    return {
        "total": sum(per.values()),
        "correct": sum(ok.values()),
        "wrong": sum(wrong.values()),
        "none": sum(none.values()),
        "accuracy": round(sum(ok.values()) / max(sum(per.values()), 1), 4),
        "per_class": {
            k: {"ok": ok[k], "wrong": wrong[k], "none": none[k], "total": per[k]}
            for k in sorted(per)
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--agnostic", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--patterns", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    frames = collect_corridor_frames(seed=args.seed, patterns=args.patterns)
    detector = YoloObstacleDetector(
        weights=args.weights, conf=args.conf, iou=args.iou, agnostic_nms=args.agnostic,
    )
    if not detector.available:
        raise RuntimeError(f"YOLO detector unavailable: {detector.load_error}")
    result = evaluate(frames, detector)
    summary = {
        "weights": args.weights,
        "conf": args.conf, "iou": args.iou, "agnostic_nms": args.agnostic,
        "seed": args.seed, "patterns": args.patterns,
        **result,
    }
    print("[YOLO EVAL]", json.dumps(summary, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
