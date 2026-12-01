"""Run the three-stage VKR pursuit curriculum for several random seeds.

Stage 1 learns to catch a slow target in an empty arena. Stage 2 introduces
one pillar and one wall with a faster evader. Stage 3 uses the full field
(two pillars + two walls) with the fastest evader.

Example:
    py -m gym_pybullet_drones.examples.vkr_multiseed_pursuit --seeds 1 2 3 4 5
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
    "success_rate",
    "mean_min_distance",
    "mean_captured_rate",
    "mean_collision_rate",
    "mean_reward",
    "mean_reward_default",
    "mean_reward_nir",
)


def latest_run(output_root, tag):
    matches = sorted(
        glob.glob(os.path.join(output_root, f"*_{tag}")),
        key=os.path.getmtime,
    )
    return matches[-1] if matches else None


def run_train(args):
    cmd = [sys.executable, "-m", "gym_pybullet_drones.examples.vkr_train", *args]
    print("[MULTISEED] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def common_args(seed, args):
    return [
        "--task", "pursuit",
        "--n-envs", str(args.n_envs),
        "--rpm-range", "0.25",
        "--randomize",
        "--random-init-xy", "0.15",
        "--reward-mode", "expanded",
        "--episode-len-sec", "8",
        "--n-epochs", "10",
        "--eval-episodes", str(args.eval_episodes),
        "--vec", args.vec,
        "--device", args.device,
        "--seed", str(seed),
        "--output-root", args.output_root,
        # Applies only when a 72-dim hover policy is being transferred into the
        # pursuit observation; no-op for pursuit->pursuit resumes.
        "--transfer-relative", "0.5",
    ]


def stage_args(seed, stage, resume_from, args):
    if stage == 1:
        extra = [
            "--n-pillars", "0",
            "--n-walls", "0",
            "--target-speed", "0.30",
            "--target-speed-range", "0.20",
            "--capture-radius", "0.35",
            "--capture-steps", "5",
            "--timesteps", str(args.stage1_timesteps),
            "--learning-rate", "0.0003",
            "--pos-sigma", "0.5",
            "--precision-weight", "0.0",
            "--eval-freq", "16384",
        ]
    elif stage == 2:
        extra = [
            "--n-pillars", "1",
            "--n-walls", "1",
            "--target-speed", "0.30",
            "--target-speed-range", "0.20",
            "--capture-radius", "0.30",
            "--capture-steps", "8",
            "--timesteps", str(args.stage2_timesteps),
            "--learning-rate", "0.0002",
            "--pos-sigma", "0.4",
            "--precision-weight", "0.1",
            "--eval-freq", "32768",
        ]
    else:
        extra = [
            "--n-pillars", "2",
            "--n-walls", "2",
            "--target-speed", "0.30",
            "--target-speed-range", "0.20",
            "--capture-radius", "0.28",
            "--capture-steps", "10",
            "--timesteps", str(args.stage3_timesteps),
            "--learning-rate", "0.0001",
            "--pos-sigma", "0.3",
            "--precision-weight", "0.2",
            "--eval-freq", "32768",
        ]

    cmd = [
        *common_args(seed, args),
        *extra,
        "--tag", f"pursuit_s{seed}_stage{stage}",
    ]
    if resume_from:
        cmd[0:0] = ["--resume-from", resume_from]
    return cmd


def summarize(rows, output_root):
    per_seed = []
    for seed, summary in rows:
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

    os.makedirs(output_root, exist_ok=True)
    json_path = os.path.join(output_root, "pursuit_multiseed_summary.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"per_seed": per_seed, "aggregate": aggregate}, handle, indent=2)

    csv_path = os.path.join(output_root, "pursuit_multiseed_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", *SUMMARY_KEYS])
        writer.writeheader()
        writer.writerows(per_seed)

    print("[MULTISEED] Aggregate:")
    for key, stats in aggregate.items():
        print(
            f"  {key}: {stats['mean']:.4f} +/- {stats['std']:.4f} "
            f"(min {stats['min']:.4f}, max {stats['max']:.4f})"
        )
    print(f"[MULTISEED] Wrote {json_path} and {csv_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--stage1-timesteps", type=int, default=400_000)
    parser.add_argument("--stage2-timesteps", type=int, default=600_000)
    parser.add_argument("--stage3-timesteps", type=int, default=800_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--stage1-init",
        default=os.path.join(DEFAULT_OUTPUT, "champion_hover.zip"),
        help="Hover policy used to warm-start stage 1 (relative transfer); empty to disable",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse a finished stage-3 run for the same seed instead of retraining it",
    )
    args = parser.parse_args()

    results = []
    for seed in args.seeds:
        final_tag = f"pursuit_s{seed}_stage3"
        final_dir = latest_run(args.output_root, final_tag)
        if args.skip_existing and final_dir and os.path.isfile(os.path.join(final_dir, "summary.json")):
            print(f"[MULTISEED] seed {seed}: reusing {final_dir}")
            with open(os.path.join(final_dir, "summary.json"), encoding="utf-8") as handle:
                results.append((seed, json.load(handle)))
            continue

        resume_from = args.stage1_init if args.stage1_init and os.path.isfile(args.stage1_init) else None
        for stage in (1, 2, 3):
            tag = f"pursuit_s{seed}_stage{stage}"
            stage_dir = latest_run(args.output_root, tag)
            model_path = os.path.join(stage_dir, "final_model.zip") if stage_dir else None
            summary_path = os.path.join(stage_dir, "summary.json") if stage_dir else None

            if stage_dir and os.path.isfile(model_path) and os.path.isfile(summary_path):
                print(f"[MULTISEED] seed {seed}: reusing {tag}")
            else:
                run_train(stage_args(seed, stage, resume_from, args))
                stage_dir = latest_run(args.output_root, tag)
                model_path = os.path.join(stage_dir, "final_model.zip") if stage_dir else None
                summary_path = os.path.join(stage_dir, "summary.json") if stage_dir else None
                if not (stage_dir and os.path.isfile(model_path)):
                    print(f"[MULTISEED] seed {seed}: stage {stage} failed, skipping seed")
                    break
            resume_from = model_path

        if resume_from is None:
            continue
        final_dir = latest_run(args.output_root, final_tag)
        summary_path = os.path.join(final_dir, "summary.json") if final_dir else None
        if not (summary_path and os.path.isfile(summary_path)):
            print(f"[MULTISEED] seed {seed}: final summary missing, skipping")
            continue
        with open(summary_path, encoding="utf-8") as handle:
            results.append((seed, json.load(handle)))

    if results:
        summarize(results, args.output_root)


if __name__ == "__main__":
    main()
