"""Summarize hybrid-CV metrics from a continuous pursuit CSV.

Example:
    py -m gym_pybullet_drones.examples.vkr_cv_report results/vkr/run/continuous.csv
"""

import argparse
import csv
import json
import os

import numpy as np

CV_FIELDS = (
    "target_visible", "target_ex", "target_ey",
    "target_distance_est", "target_distance_err", "target_confidence",
)


def summarize(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {path}")

    def series(name):
        if name not in rows[0]:
            return None
        return np.asarray([float(r[name]) for r in rows], dtype=float)

    out = {
        "source": path,
        "steps": len(rows),
        "duration_sec": float(rows[-1]["time"]),
        "final_x_m": float(rows[-1]["x"]),
        "captured_rate": float(np.mean([float(r.get("captured", 0)) for r in rows])),
        "collision_rate": float(np.mean([float(r.get("collision", 0)) for r in rows])),
        "lost_rate": float(np.mean([float(r.get("lost", 0)) for r in rows])),
    }
    vis = series("target_visible")
    if vis is not None:
        out["target_visible_rate"] = float(np.mean(vis > 0.5))
    for name in ("target_ex", "target_ey"):
        s = series(name)
        if s is not None:
            out[f"mean_abs_{name}"] = float(np.mean(np.abs(s)))
    ex = series("target_ex")
    ey = series("target_ey")
    if ex is not None and ey is not None:
        out["fov_center_rms"] = float(np.sqrt(np.mean(ex ** 2 + ey ** 2)))
    for name in ("target_distance_est", "target_distance_err", "target_confidence"):
        s = series(name)
        if s is not None:
            out[f"mean_{name}"] = float(np.mean(s))
            out[f"std_{name}"] = float(np.std(s))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="continuous.csv file(s)")
    parser.add_argument("--output", default=None, help="optional summary.json path")
    args = parser.parse_args()
    summaries = [summarize(p) for p in args.csv]
    text = json.dumps(summaries, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
