"""Train YOLO11 on the VKR obstacle dataset and save detection metrics.

Usage:
    py gym_pybullet_drones/examples/vkr_yolo_train.py --data results/vkr/yolo_dataset/v1/data.yaml
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="results/vkr/yolo_dataset/v1/data.yaml")
    ap.add_argument("--weights", type=str, default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--name", type=str, default="yolo11n_v1")
    ap.add_argument("--project", type=str, default="results/vkr/yolo11")
    ap.add_argument("--workers", type=int, default=0,
                    help="0 avoids Windows spawn/pagefile errors (WinError 1455)")
    ap.add_argument("--cache", type=str, default="ram")
    args = ap.parse_args()

    model = YOLO(args.weights)
    t0 = time.time()
    train_result = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        # Horizontal flip would swap left/right classes, so keep it disabled.
        fliplr=0.0,
        flipud=0.0,
        degrees=5.0,
        hsv_h=0.015,
        hsv_s=0.15,
        hsv_v=0.20,
        translate=0.08,
        scale=0.25,
        mosaic=0.8,
        close_mosaic=10,
        patience=12,
        seed=42,
        workers=args.workers,
        cache=args.cache,
        plots=True,
        verbose=False,
    )
    train_sec = round(time.time() - t0, 1)
    weights = Path(train_result.save_dir) / "weights" / "best.pt"

    # Validate on the held-out test split (trained model's default val is valid=960;
    # also explicitly evaluate test split for the final report).
    best = YOLO(str(weights))
    val = best.val(data=args.data, split="val", imgsz=args.imgsz,
                   batch=args.batch, device=args.device, workers=args.workers, verbose=False)
    test = best.val(data=args.data, split="test", imgsz=args.imgsz,
                    batch=args.batch, device=args.device, workers=args.workers, verbose=False)

    def summarize(res):
        names = res.names
        per_class = {}
        for i, name in names.items():
            per_class[name] = {
                "AP50": round(float(res.box.ap50[i]), 4),
                "AP50_95": round(float(res.box.ap[i]), 4),
            }
        return {
            "images": int(res.nt_per_image.sum()),
            "mAP50": round(float(res.results_dict["metrics/mAP50(B)"]), 4),
            "mAP50_95": round(float(res.results_dict["metrics/mAP50-95(B)"]), 4),
            "precision": round(float(res.results_dict["metrics/precision(B)"]), 4),
            "recall": round(float(res.results_dict["metrics/recall(B)"]), 4),
            "per_class": per_class,
            "speed_ms_per_img": {k: round(float(v), 2) for k, v in res.speed.items()},
        }

    summary = {
        "weights": "yolo11n.pt",
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "train_seconds": train_sec,
        "best_weights": str(weights),
        "val": summarize(val),
        "test": summarize(test),
        "results_dir": str(train_result.save_dir),
    }
    out = Path(args.project) / args.name / "detection_metrics.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[YOLO] DONE", json.dumps({
        "val_mAP50": summary["val"]["mAP50"],
        "val_mAP50_95": summary["val"]["mAP50_95"],
        "test_mAP50": summary["test"]["mAP50"],
        "test_mAP50_95": summary["test"]["mAP50_95"],
        "train_seconds": train_sec,
        "metrics_json": str(out),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
