"""Run streaming pursuit training for several seeds.

Example:
    py -m gym_pybullet_drones.examples.vkr_multiseed_stream --obs kin --seeds 1 2 3 4 5
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = "results/vkr"

SUMMARY_KEYS = (
    "success_rate", "mean_min_distance", "mean_captured_rate",
    "mean_collision_rate", "mean_lost_rate", "mean_reward",
    "mean_reward_default", "mean_reward_nir", "mean_rms_pos_error",
    "mean_target_visible", "mean_target_distance_err", "mean_target_confidence",
    "mean_fov_center_error",
)


def latest_run(output_root, tag):
    matches = sorted(glob.glob(os.path.join(output_root, f"*_{tag}")), key=os.path.getmtime)
    return matches[-1] if matches else None


def run_train(args):
    cmd = [sys.executable, "-m", "gym_pybullet_drones.examples.vkr_train_stream", *args]
    print("[MULTISEED] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def common_args(seed, args):
    return [
        "--obs", args.obs,
        "--control", args.control,
        "--n-envs", str(args.n_envs),
        "--rpm-range", "0.25",
        "--reward-mode", "expanded",
        "--episode-len-sec", "8",
        "--n-epochs", "10",
        "--eval-episodes", str(args.eval_episodes),
        "--vec", args.vec,
        "--device", args.device,
        "--seed", str(seed),
        "--output-root", args.output_root,
        "--target-speed", str(args.target_speed),
        "--maneuver-scale", str(args.maneuver_scale),
        "--speed-variation", str(args.speed_variation),
        "--reverse-prob", str(args.reverse_prob),
        "--lateral-gap-half", str(args.lateral_gap_half),
        "--slalom-gap-half", str(args.slalom_gap_half),
        "--vertical-gap-half", str(args.vertical_gap_half),
        "--vertical-gap-offset", str(args.vertical_gap_offset),
        "--portal-radius", str(args.portal_radius),
        "--portal-offset-y", str(args.portal_offset_y),
        "--portal-offset-z", str(args.portal_offset_z),
        "--target-distance-ref", str(args.target_distance_ref),
        "--timesteps", str(args.timesteps),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", choices=["kin", "perception", "vision"], default="kin")
    parser.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    parser.add_argument("--target-speed", type=float, default=1.1)
    parser.add_argument("--maneuver-scale", type=float, default=1.0)
    parser.add_argument("--speed-variation", type=float, default=0.20)
    parser.add_argument("--reverse-prob", type=float, default=0.35)
    parser.add_argument("--lateral-gap-half", type=float, default=0.60)
    parser.add_argument("--slalom-gap-half", type=float, default=0.65)
    parser.add_argument("--vertical-gap-half", type=float, default=0.42)
    parser.add_argument("--vertical-gap-offset", type=float, default=0.58)
    parser.add_argument("--portal-radius", type=float, default=0.50)
    parser.add_argument("--portal-offset-y", type=float, default=1.20)
    parser.add_argument("--portal-offset-z", type=float, default=0.90)
    parser.add_argument("--target-distance-ref", type=float, default=2.5)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    tag = f"stream_{args.control}_{args.obs}"
    results = []
    for seed in args.seeds:
        run_tag = f"{tag}_s{seed}"
        run_dir = latest_run(args.output_root, run_tag)
        model_path = os.path.join(run_dir, "final_model.zip") if run_dir else None
        summary_path = os.path.join(run_dir, "summary.json") if run_dir else None
        if args.skip_existing and run_dir and os.path.isfile(summary_path):
            print(f"[MULTISEED] seed {seed}: reusing {run_dir}")
            with open(summary_path, encoding="utf-8") as f:
                results.append((seed, json.load(f)))
            continue

        cmd = common_args(seed, args) + ["--tag", run_tag]
        try:
            run_train(cmd)
        except subprocess.CalledProcessError:
            print(f"[MULTISEED] seed {seed}: training failed, skipping")
            continue
        run_dir = latest_run(args.output_root, run_tag)
        summary_path = os.path.join(run_dir, "summary.json") if run_dir else None
        if run_dir and os.path.isfile(summary_path):
            with open(summary_path, encoding="utf-8") as f:
                results.append((seed, json.load(f)))

    if not results:
        print("[MULTISEED] no results")
        return

    per_seed = []
    for seed, summary in results:
        per_seed.append({"seed": seed, **{k: float(summary.get(k, np.nan)) for k in SUMMARY_KEYS}})

    aggregate = {}
    for key in SUMMARY_KEYS:
        values = np.array([row[key] for row in per_seed], dtype=float)
        aggregate[key] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
        }

    out_name = f"stream_{args.control}_{args.obs}_multiseed_summary"
    json_path = os.path.join(args.output_root, out_name + ".json")
    csv_path = os.path.join(args.output_root, out_name + ".csv")
    os.makedirs(args.output_root, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"per_seed": per_seed, "aggregate": aggregate}, f, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", *SUMMARY_KEYS])
        writer.writeheader()
        writer.writerows(per_seed)

    print("[MULTISEED] Aggregate:")
    for key, stats in aggregate.items():
        print(f"  {key}: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    print(f"[MULTISEED] Wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()