"""Generate a labelled YOLO11 obstacle dataset from the VKR streaming corridor.

Produces 800 images per obstacle pattern (left, right, over, under, slalom,
portal) with exact bounding boxes obtained from PyBullet segmentation and 3D
aperture projection. Output layout is compatible with RoboFlow's YOLOv8/11
upload format (train/valid/test + data.yaml), plus COCO JSON and metadata.

Usage:
    py gym_pybullet_drones/examples/vkr_yolo_dataset.py --per-class 800
    py gym_pybullet_drones/examples/vkr_yolo_dataset.py --per-class 2 --tag test
"""

import argparse
import csv
import json
import os
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image

from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary

CLASSES = ["left", "right", "over", "under", "slalom", "portal", "aperture"]
PATTERNS = CLASSES[:6]
APERTURE_ID = 6


def _mask_for_bodies(seg: np.ndarray, body_ids):
    """Support both `body_id` and `body_id * 1000 + link_index` encodings."""
    ids = np.asarray(sorted(int(b) for b in body_ids), dtype=np.int64)
    direct = np.isin(seg.astype(np.int64), ids)
    scaled = np.isin(
        np.rint(seg.astype(np.float64) / 1000.0).astype(np.int64), ids
    )
    return direct | scaled


def _project_points(points, view, proj, w: int, h: int):
    """Project world points through PyBullet's OpenGL view/projection matrices."""
    # PyBullet returns row-major listings of column-major matrices; transpose
    # both to obtain the standard column-vector OpenGL convention.
    view = np.asarray(view, dtype=float).reshape(4, 4).T
    proj = np.asarray(proj, dtype=float).reshape(4, 4).T
    out = []
    for pt in points:
        cam = view @ np.array([pt[0], pt[1], pt[2], 1.0])
        clip = proj @ cam
        if clip[3] <= 1e-6:
            continue
        ndc = clip[:3] / clip[3]
        x = (ndc[0] + 1.0) * 0.5 * w
        y = (1.0 - ndc[1]) * 0.5 * h
        out.append((float(x), float(y)))
    return out


def _bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0)


def _clip_bbox(box, w: int, h: int):
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(float(w - 1), x0))
    x1 = max(0.0, min(float(w - 1), x1))
    y0 = max(0.0, min(float(h - 1), y0))
    y1 = max(0.0, min(float(h - 1), y1))
    if x1 - x0 < 2.0 or y1 - y0 < 2.0:
        return None
    return (x0, y0, x1, y1)


def _yolo_line(class_id: int, box, w: int, h: int):
    x0, y0, x1, y1 = box
    xc = ((x0 + x1) * 0.5) / w
    yc = ((y0 + y1) * 0.5) / h
    bw = (x1 - x0) / w
    bh = (y1 - y0) / h
    return f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def _coco_bbox(box):
    x0, y0, x1, y1 = box
    return [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]


def _canonical_gate(pattern: str, rng):
    """Sample canonical gate parameters so the six patterns are visually distinct."""
    if pattern == "left":
        gap_y = float(rng.uniform(-1.9, -0.7))
        gap_z = float(rng.uniform(1.0, 1.6))
    elif pattern == "right":
        gap_y = float(rng.uniform(0.7, 1.9))
        gap_z = float(rng.uniform(1.0, 1.6))
    elif pattern == "over":
        gap_y = float(rng.uniform(-0.5, 0.5))
        gap_z = float(rng.uniform(1.75, 2.05))
    elif pattern == "under":
        gap_y = float(rng.uniform(-0.5, 0.5))
        gap_z = float(rng.uniform(0.75, 0.95))
    elif pattern == "slalom":
        gap_y = float(rng.uniform(1.0, 1.8) if rng.random() < 0.5 else rng.uniform(-1.8, -1.0))
        gap_z = float(rng.uniform(1.05, 1.45))
    else:  # portal
        gap_y = float(rng.uniform(1.2, 2.0) if rng.random() < 0.5 else rng.uniform(-2.0, -1.2))
        gap_z = float(rng.uniform(1.7, 2.05) if rng.random() < 0.5 else rng.uniform(0.75, 0.95))
    return gap_y, gap_z


def _aperture_corners(spec, corridor_half: float, ceil: float, portal_radius: float, rng):
    """3D corners of the safe opening for the current obstacle spec."""
    pattern = spec["pattern"]
    x = float(spec["x"])
    if pattern in ("left", "right", "slalom"):
        half = float(spec["gap_half"])
        cy = float(spec["gap_y"])
        return [
            (x, cy - half, 0.12), (x, cy + half, 0.12),
            (x, cy + half, ceil - 0.12), (x, cy - half, ceil - 0.12),
        ]
    if pattern in ("over", "under"):
        half = float(spec["gap_half"])
        cz = float(spec["gap_z"])
        return [
            (x, -corridor_half + 0.10, cz - half),
            (x, corridor_half - 0.10, cz - half),
            (x, corridor_half - 0.10, cz + half),
            (x, -corridor_half + 0.10, cz + half),
        ]
    if pattern == "portal":
        cy = float(spec["hole_y"])
        cz = float(spec["hole_z"])
        r = float(spec.get("hole_radius", portal_radius))
        return [
            (x, cy - r, cz - r), (x, cy + r, cz - r),
            (x, cy + r, cz + r), (x, cy - r, cz + r),
        ]
    return []


class SingleObstacleScene:
    """Reusable PyBullet scene holding exactly one canonical obstacle pattern."""

    def __init__(self, width: int, height: int, fov: float, seed: int):
        self.w, self.h = int(width), int(height)
        self.fov = float(fov)
        self.rng = np.random.default_rng(seed)
        self.env = VkrPerceptionPursuitAviary(
            gui=False,
            record=False,
            randomize=False,
            img_res=[self.w, self.h],
            img_frame_per_sec=15,
            cam_fov=self.fov,
            endless=True,
            episode_len_sec=60.0,
            target_distance_ref=2.2,
            portal_offset_z=0.90,
            portal_offset_y=1.40,
        )
        self.env.reset(seed=seed)
        # Remove all auto-generated chunks and the red target sphere: the dataset
        # must show only the obstacle under consideration.
        for ch in self.env._chunks:
            for body in ch["bodies"]:
                try:
                    p.removeBody(body, physicsClientId=self.env.CLIENT)
                except Exception:
                    pass
        self.env._chunks = []
        self.env.obstacle_bodies = []
        self.env.obstacle_specs = []
        self.env._gates = {}
        self.env._chunk_pattern = {}
        self.env._chunk_speed = {}
        self.env._next_index = 0
        self.env._ensure_chunks_ahead(self.env.ACTIVE_AHEAD)  # chunk 0 (start)
        if self.env.target_body is not None:
            try:
                p.removeBody(self.env.target_body, physicsClientId=self.env.CLIENT)
            except Exception:
                pass
            self.env.target_body = None

    def render_pattern(self, pattern: str, image_index: int):
        rng = self.rng
        # Clear previous obstacle chunk (index >= 1).
        for ch in list(self.env._chunks):
            if ch["index"] < 1:
                continue
            for body in ch["bodies"]:
                try:
                    p.removeBody(body, physicsClientId=self.env.CLIENT)
                except Exception:
                    pass
            self.env.obstacle_bodies = [
                b for b in self.env.obstacle_bodies if b not in ch["bodies"]
            ]
        self.env._chunks = [ch for ch in self.env._chunks if ch["index"] < 1]
        self.env.obstacle_specs = [
            sp for sp in self.env.obstacle_specs if sp["chunk"] < 1
        ]
        self.env._gates = {k: v for k, v in self.env._gates.items() if k < 1}
        for key in list(self.env._chunk_pattern):
            if key >= 1:
                del self.env._chunk_pattern[key]
        for key in list(self.env._chunk_speed):
            if key >= 1:
                del self.env._chunk_speed[key]

        gap_y, gap_z = _canonical_gate(pattern, rng)
        # Constant route before/inside chunk 1 so _target_route_at(xp) returns
        # the exact canonical (gap_y, gap_z) for the visible gate(s).
        self.env._gates[0] = (gap_y, gap_z)
        self.env._gates[1] = (gap_y, gap_z)
        self.env._episode_seed = int(image_index * 7919 + 13)
        self.env._generate_chunk(
            1, pattern_override=pattern, gate_override=(gap_y, gap_z)
        )
        specs = [sp for sp in self.env.obstacle_specs if sp["chunk"] == 1]
        if not specs:
            raise RuntimeError(f"no obstacle specs generated for {pattern}")

        first_x = min(float(sp["x"]) for sp in specs)
        if pattern == "slalom":
            dist = float(rng.uniform(2.2, 6.5))
        else:
            dist = float(rng.uniform(1.8, 8.0))
        primary = min(specs, key=lambda sp: float(sp["x"]))
        aim_y = float(primary.get("gap_y", primary.get("hole_y", 0.0)))
        aim_z = float(primary.get("gap_z", primary.get("hole_z", 1.2)))
        drone_x = first_x - dist
        drone_y = float(np.clip(aim_y + rng.uniform(-0.75, 0.75), -2.3, 2.3))
        drone_z = float(np.clip(
            (aim_z + rng.uniform(-0.45, 0.45)) if pattern in ("over", "under", "portal")
            else rng.uniform(0.9, 1.75), 0.85, 1.90))
        yaw = float(np.clip(np.arctan2(aim_y - drone_y, dist), -0.30, 0.30))
        yaw += float(rng.uniform(-0.12, 0.12))
        roll = float(rng.uniform(-0.05, 0.05))
        pitch = float(rng.uniform(-0.05, 0.05))
        quat = p.getQuaternionFromEuler([roll, pitch, yaw], physicsClientId=self.env.CLIENT)
        pos = np.array([drone_x, drone_y, drone_z], dtype=float)
        self.env.pos[0] = pos
        self.env.rpy[0] = np.array([roll, pitch, yaw], dtype=float)
        self.env.quat[0] = np.asarray(quat, dtype=float)
        p.resetBasePositionAndOrientation(
            self.env.DRONE_IDS[0], pos.tolist(), quat, physicsClientId=self.env.CLIENT
        )

        # Identical camera mount to VkrPerceptionPursuitAviary._getDroneImages.
        rot_mat = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cam_rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        cam_eye = pos + rot_mat @ np.array([0.10, 0.0, 0.0])
        target = pos + cam_rot @ np.array([10.0, 0.0, -0.20])
        cam_up = cam_rot @ np.array([0.0, 0.0, 1.0])
        view = p.computeViewMatrix(
            cameraEyePosition=cam_eye.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=cam_up.tolist(),
            physicsClientId=self.env.CLIENT,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=float(self.w) / max(1.0, float(self.h)),
            nearVal=0.05,
            farVal=100.0,
        )
        seg_flag = p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX
        _, _, rgba, _, seg = p.getCameraImage(
            width=self.w,
            height=self.h,
            shadow=1,
            viewMatrix=view,
            projectionMatrix=proj,
            flags=seg_flag,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.env.CLIENT,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(self.h, self.w, 4)[:, :, :3]
        seg = np.asarray(seg, dtype=np.int64).reshape(self.h, self.w)
        return rgb, seg, view, proj, specs, (drone_x, drone_y, drone_z, yaw)

    def close(self):
        self.env.close()


def build_sample(scene, pattern: str, class_id: int, image_index: int):
    rgb, seg, view, proj, specs, drone_pose = scene.render_pattern(pattern, image_index)
    mask = _mask_for_bodies(seg, scene.env.obstacle_bodies)
    obstacle_box = _clip_bbox(_bbox_from_mask(mask), scene.w, scene.h)
    if obstacle_box is None:
        return None
    coverage = float(mask.sum()) / float(scene.w * scene.h)
    if coverage > 0.90:
        return None

    # Primary spec = nearest gate (for slalom use the first of the two gates).
    primary = min(specs, key=lambda sp: float(sp["x"]))
    corners = _aperture_corners(
        primary,
        scene.env.CORRIDOR_HALF,
        scene.env.CEIL,
        scene.env.PORTAL_RADIUS,
        scene.rng,
    )
    aperture_box = None
    if corners:
        pts = _project_points(corners, view, proj, scene.w, scene.h)
        if len(pts) == 4:
            aperture_box = _clip_bbox(
                (min(q[0] for q in pts), min(q[1] for q in pts),
                 max(q[0] for q in pts), max(q[1] for q in pts)),
                scene.w, scene.h,
            )

    lines = [_yolo_line(class_id, obstacle_box, scene.w, scene.h)]
    boxes = [(class_id, obstacle_box)]
    if aperture_box is not None:
        lines.append(_yolo_line(APERTURE_ID, aperture_box, scene.w, scene.h))
        boxes.append((APERTURE_ID, aperture_box))
    meta = {
        "image_index": int(image_index),
        "pattern": pattern,
        "class_id": int(class_id),
        "coverage": round(coverage, 4),
        "drone": [round(float(v), 4) for v in drone_pose],
        "primary_spec": primary,
        "boxes": boxes,
    }
    return rgb, lines, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=800)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/vkr/yolo_dataset")
    ap.add_argument("--tag", type=str, default="v1")
    ap.add_argument("--splits", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--zip", action="store_true", default=True)
    args = ap.parse_args()

    out = Path(args.out) / args.tag
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "valid", "test"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    scene = SingleObstacleScene(args.width, args.height, args.fov, args.seed)
    rng = np.random.default_rng(args.seed)
    rows = []
    coco_images = []
    coco_annotations = []
    ann_id = 1
    counts = {p: 0 for p in PATTERNS}
    t0 = time.time()
    total = args.per_class * len(PATTERNS)
    made = 0

    for class_id, pattern in enumerate(PATTERNS):
        # Shuffle split assignments per class, keeping the exact requested ratio.
        slots = ["train"] * int(round(args.splits[0] * args.per_class))
        slots += ["valid"] * int(round(args.splits[1] * args.per_class))
        slots += ["test"] * (args.per_class - len(slots))
        rng.shuffle(slots)
        attempts = 0
        while counts[pattern] < args.per_class and attempts < args.per_class * 5:
            idx = made + attempts
            sample = build_sample(scene, pattern, class_id, idx)
            attempts += 1
            if sample is None:
                continue
            rgb, lines, meta = sample
            n = counts[pattern]
            split = slots[n]
            stem = f"{pattern}_{n:05d}"
            img_path = out / split / "images" / f"{stem}.png"
            lbl_path = out / split / "labels" / f"{stem}.txt"
            Image.fromarray(rgb).save(img_path)
            lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            coco_images.append({
                "id": idx + 1,
                "file_name": f"{split}/images/{stem}.png",
                "width": args.width,
                "height": args.height,
            })
            for cid, box in meta["boxes"]:
                x0, y0, x1, y1 = box
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": idx + 1,
                    "category_id": cid,
                    "bbox": _coco_bbox(box),
                    "area": round((x1 - x0) * (y1 - y0), 2),
                    "iscrowd": 0,
                })
                ann_id += 1
            rows.append({
                "file": f"{split}/images/{stem}.png",
                "split": split,
                "pattern": pattern,
                "class_id": class_id,
                "coverage": meta["coverage"],
                "drone_x": meta["drone"][0],
                "drone_y": meta["drone"][1],
                "drone_z": meta["drone"][2],
                "drone_yaw": meta["drone"][3],
                "gap_y": meta["primary_spec"].get("gap_y", meta["primary_spec"].get("hole_y")),
                "gap_z": meta["primary_spec"].get("gap_z", meta["primary_spec"].get("hole_z")),
            })
            counts[pattern] += 1
            made += 1
            if made % 400 == 0:
                elapsed = time.time() - t0
                print(f"[DATASET] {made}/{total} ({elapsed:.0f}s)", flush=True)
        print(f"[DATASET] {pattern}: {counts[pattern]}", flush=True)

    scene.close()
    data_yaml = {
        "path": str(out.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(CLASSES)},
        "nc": len(CLASSES),
    }
    (out / "data.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in data_yaml.items()) + "\n", encoding="utf-8"
    )
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    coco = {
        "info": {"description": "VKR streaming corridor obstacle dataset",
                 "date_created": time.strftime("%Y-%m-%d")},
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": i, "name": name, "supercategory": "obstacle"}
                       for i, name in enumerate(CLASSES)],
    }
    (out / "annotations_coco.json").write_text(
        json.dumps(coco, indent=1), encoding="utf-8"
    )
    summary = {
        "classes": CLASSES,
        "per_class": args.per_class,
        "total_images": len(rows),
        "total_boxes": len(coco_annotations),
        "splits": {s: sum(1 for r in rows if r["split"] == s)
                   for s in ("train", "valid", "test")},
        "resolution": [args.width, args.height],
        "fov": args.fov,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.zip:
        zip_path = out.parent / f"{args.tag}_roboflow_yolov8.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
            for split in ("train", "valid", "test"):
                for sub in ("images", "labels"):
                    for fn in sorted((out / split / sub).iterdir()):
                        zf.write(fn, fn.relative_to(out))
            zf.write(out / "data.yaml", "data.yaml")
        summary["zip"] = str(zip_path)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DATASET] DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
