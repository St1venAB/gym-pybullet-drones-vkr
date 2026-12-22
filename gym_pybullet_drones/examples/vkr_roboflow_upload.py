"""Upload the generated VKR obstacle dataset to RoboFlow (YOLOv8/11 format).

Usage:
    $env:ROBOFLOW_API_KEY = "..."
    py gym_pybullet_drones/examples/vkr_roboflow_upload.py
"""

import argparse
import json
import os
from pathlib import Path

from roboflow import Roboflow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=str, default="results/vkr/yolo_dataset/v1_roboflow_yolov8.zip")
    ap.add_argument("--project", type=str, default="vkr-obstacles-yolo11")
    ap.add_argument("--workspace", type=str, default=None,
                    help="optional explicit workspace URL; defaults to account's workspace")
    ap.add_argument("--api-key", type=str, default=None)
    args = ap.parse_args()

    key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY or pass --api-key")
    rf = Roboflow(api_key=key)
    ws = rf.workspace() if args.workspace is None else rf.workspace(args.workspace)
    zip_path = Path(args.zip).resolve()
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    res = ws.upload_dataset(
        dataset_path=str(zip_path),
        project_name=args.project,
        dataset_format="yolov8",
        use_zip_upload=True,
        project_license="MIT",
        wait=True,
        poll_interval=5.0,
        poll_timeout=1800.0,
    )
    print("[ROBOFLOW] workspace:", ws.name, "url:", ws.url)
    print("[ROBOFLOW] project:", args.project)
    print("[ROBOFLOW] uploaded:", res.get("uploaded"),
          "uploadErrors:", len(res.get("uploadErrors", [])),
          "annotationWarnings:", len(res.get("annotationErrors", [])))


if __name__ == "__main__":
    main()
