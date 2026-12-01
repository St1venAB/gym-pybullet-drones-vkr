"""Run the two-stage VKR hover curriculum for several random seeds.

Stage 1 learns a broad hover policy (wide Gaussian reward).
Stage 2 fine-tunes it with the sharp reward used by the champion model.
At the end the per-seed summaries are aggregated into one JSON/CSV file.

Example:
    py -m gym_pybullet_drones.examples.vkr_multiseed --seeds 1 2 3 4 5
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
    "mean_rms_pos_error",
    "mean_final_pos_error",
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


def stage1_args(seed, args):
    return [
        "--timesteps", str(args.stage1_timesteps),
        "--n-envs", str(args.n_envs),
        "--rpm-range", "0.25",
        "--randomize",
        "--reward-mode", "expanded",
        "--pos-sigma", "0.5",
        "--precision-weight", "0.0",
        "--learning-rate", "0.0003",
        "--n-epochs", "10",
        "--eval-freq", "65536",
        "--eval-episodes", str(args.eval_episodes),
        "--vec", args.vec,
        "--device", args.device,
        "--seed", str(seed),
        "--output-root", args.output_root,
        "--tag", f"hover_s{seed}_stage1",
    ]


def stage2_args(seed, resume_from, args):
    return [
        "--resume-from", resume_from,
        "--timesteps", str(args.stage2_timesteps),
        "--n-envs", str(args.n_envs),
        "--rpm-range", "0.25",
        "--randomize",
        "--reward-mode", "expanded",
        "--pos-sigma", "0.25",
        "--precision-weight", "0.5",
        "--learning-rate", "0.0001",
        "--n-epochs", "10",
        "--eval-freq", "32768",
        "--eval-episodes", str(args.eval_episodes),
        "--vec", args.vec,
        "--device", args.device,
        "--seed", str(seed),
        "--output-root", args.output_root,
        "--tag", f"hover_s{seed}_stage2",
    ]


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
    json_path = os.path.join(output_root, "multiseed_summary.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({"per_seed": per_seed, "aggregate": aggregate}, handle, indent=2)

    csv_path = os.path.join(output_root, "multiseed_summary.csv")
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
    parser.add_argument("--stage1-timesteps", type=int, default=300_000)
    parser.add_argument("--stage2-timesteps", type=int, default=300_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse a finished stage-2 run for the same seed instead of retraining it",
    )
    parser.add_argument(
        "--seed0-from",
        default=None,
        help="Optional checkpoint to use as the stage-2 starting point for seed 0 "
             "(e.g. results/vkr/champion_hover.zip)",
    )
    args = parser.parse_args()

    results = []
    for seed in args.seeds:
        stage2_tag = f"hover_s{seed}_stage2"
        stage2_dir = latest_run(args.output_root, stage2_tag)
        if args.skip_existing and stage2_dir and os.path.isfile(os.path.join(stage2_dir, "summary.json")):
            print(f"[MULTISEED] seed {seed}: reusing {stage2_dir}")
            with open(os.path.join(stage2_dir, "summary.json"), encoding="utf-8") as handle:
                results.append((seed, json.load(handle)))
            continue

        resume_from = None
        if seed == 0 and args.seed0_from:
            resume_from = args.seed0_from
        else:
            stage1_tag = f"hover_s{seed}_stage1"
            stage1_dir = latest_run(args.output_root, stage1_tag)
            stage1_model = os.path.join(stage1_dir, "final_model.zip") if stage1_dir else None
            if not (stage1_dir and os.path.isfile(stage1_model)):
                run_train(stage1_args(seed, args))
                stage1_dir = latest_run(args.output_root, stage1_tag)
                stage1_model = os.path.join(stage1_dir, "final_model.zip") if stage1_dir else None
            if not (stage1_dir and os.path.isfile(stage1_model)):
                print(f"[MULTISEED] seed {seed}: stage 1 failed, skipping")
                continue
            resume_from = stage1_model

        run_train(stage2_args(seed, resume_from, args))
        stage2_dir = latest_run(args.output_root, stage2_tag)
        summary_path = os.path.join(stage2_dir, "summary.json") if stage2_dir else None
        if not (summary_path and os.path.isfile(summary_path)):
            print(f"[MULTISEED] seed {seed}: stage 2 summary missing, skipping")
            continue
        with open(summary_path, encoding="utf-8") as handle:
            results.append((seed, json.load(handle)))

    if results:
        summarize(results, args.output_root)


if __name__ == "__main__":
    main()
