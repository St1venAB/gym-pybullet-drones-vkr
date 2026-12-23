"""Train the streaming pursuit policy (privileged / perception / vision).

Example:
    py -m gym_pybullet_drones.examples.vkr_train_stream --obs kin --timesteps 200000
"""

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.envs.VkrVisionPursuitAviary import VkrVisionPursuitAviary
from gym_pybullet_drones.envs.VkrYoloPerceptionPursuitAviary import (
    VkrPidYoloPerceptionPursuitAviary,
    VkrYoloPerceptionPursuitAviary,
)
from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import (
    VkrPidStreamingPursuitAviary,
    VkrPidPerceptionPursuitAviary,
    VkrPidVisionPursuitAviary,
)
from gym_pybullet_drones.utils.enums import Physics


METRIC_KEYS = [
    "reward_expanded", "reward_nir", "reward_default", "reward_pos", "reward_precision",
    "reward_vel", "reward_att", "reward_energy", "reward_progress", "reward_approach",
    "reward_capture", "reward_obstacle", "reward_clearance", "reward_forward",
    "metric_pos_error", "metric_distance", "metric_min_distance", "metric_speed",
    "metric_roll", "metric_pitch", "metric_failed", "metric_collision", "metric_captured",
    "metric_lost", "metric_min_ray", "reward_gate",
    "reward_vision", "metric_target_visible", "metric_target_ex", "metric_target_ey",
    "metric_target_distance_est", "metric_target_distance_err", "metric_target_confidence",
    "reward_yolo", "metric_yolo_visible", "metric_yolo_class", "metric_yolo_confidence",
    "metric_yolo_ap_visible", "metric_yolo_ap_ex", "metric_yolo_ap_ey",
    "metric_yolo_dist_est", "metric_yolo_bypass_vy", "metric_yolo_bypass_vz",
    "metric_yolo_speed_scale",
]

VISION_METRIC_KEYS = (
    "metric_target_visible", "metric_target_ex", "metric_target_ey",
    "metric_target_distance_est", "metric_target_distance_err",
    "metric_target_confidence",
)


class RewardComponentsCallback(BaseCallback):
    def __init__(self, keys=METRIC_KEYS, verbose: int = 0):
        super().__init__(verbose)
        self.keys = keys
        self._accum = {key: [] for key in keys}

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for key in self.keys:
                value = info.get(key)
                if value is not None:
                    self._accum[key].append(float(value))
        return True

    def _on_rollout_end(self) -> bool:
        for key, values in self._accum.items():
            if values:
                self.logger.record(f"vkr/{key}", float(np.mean(values)))
            values.clear()
        return True

    def _on_training_start(self) -> None:
        env = self.training_env
        self.logger.record("vkr/observation_space", str(env.observation_space))
        self.logger.record("vkr/action_space", str(env.action_space))


def evaluate_detailed(model, env, n_episodes: int, deterministic: bool = True):
    rows = []
    for episode in range(n_episodes):
        obs, _ = env.reset()
        terminated = False
        truncated = False
        total_reward = 0.0
        components = {key: 0.0 for key in METRIC_KEYS if key.startswith("reward_")}
        length = 0
        last_metrics = {}
        sum_sq_error = 0.0
        min_distance = float("inf")
        vision_sum = {k: 0.0 for k in VISION_METRIC_KEYS}
        vision_n = 0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            length += 1
            for key in components:
                components[key] += float(info.get(key, 0.0))
            for key, value in info.items():
                if key.startswith("metric_"):
                    last_metrics[key] = float(value)
            if "metric_pos_error" in last_metrics:
                sum_sq_error += last_metrics["metric_pos_error"] ** 2
            if "metric_distance" in last_metrics:
                min_distance = min(min_distance, last_metrics["metric_distance"])
            if any(k in info for k in VISION_METRIC_KEYS):
                vision_n += 1
                for key in VISION_METRIC_KEYS:
                    vision_sum[key] += float(info.get(key, 0.0))
        pos_error = last_metrics.get("metric_pos_error", float("inf"))
        rms_pos_error = float(np.sqrt(sum_sq_error / max(length, 1)))
        failed = bool(last_metrics.get("metric_failed", 1.0))
        captured = bool(last_metrics.get("metric_captured", 0.0))
        collision = bool(last_metrics.get("metric_collision", 0.0))
        success = captured and not failed and not collision
        metric_row = {k: float(last_metrics.get(k, np.nan))
                      for k in METRIC_KEYS if k.startswith("metric_")}
        if vision_n:
            metric_row.update({k: vision_sum[k] / vision_n for k in VISION_METRIC_KEYS})
        rows.append({
            "episode": episode,
            "reward": total_reward,
            "length": length,
            "success": int(success),
            "final_pos_error": pos_error,
            "min_distance": min_distance,
            "captured": int(captured),
            "collision": int(collision),
            "rms_pos_error": rms_pos_error,
            "lost": int(bool(last_metrics.get("metric_lost", 0.0))),
            **metric_row,
            **components,
        })
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--rpm-range", type=float, default=0.25)
    parser.add_argument("--reward-mode", choices=["expanded", "nir", "default"], default="expanded")
    parser.add_argument("--episode-len-sec", type=float, default=8.0)
    parser.add_argument("--no-drag", action="store_true")
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--random-init-xy", type=float, default=0.0)
    parser.add_argument("--mass-range", type=float, default=0.10)
    parser.add_argument("--kf-range", type=float, default=0.10)
    parser.add_argument("--drag-range", type=float, default=0.30)
    parser.add_argument("--pos-sigma", type=float, default=0.5)
    parser.add_argument("--precision-weight", type=float, default=0.0)
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default=os.environ.get("VKR_OUTPUT_ROOT", "results/vkr"))
    parser.add_argument("--tag", default=None)
    parser.add_argument("--obs", choices=["kin", "perception", "vision", "yolo"], default="kin")
    parser.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    parser.add_argument("--pid-vx-limit", type=float, default=2.4)
    parser.add_argument("--pid-vy-limit", type=float, default=1.0)
    parser.add_argument("--pid-vz-limit", type=float, default=0.8)
    parser.add_argument("--pid-yaw-rate-limit", type=float, default=0.5)
    parser.add_argument("--pid-max-accel", type=float, default=6.0)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=50000)
    parser.add_argument("--eval-freq", type=int, default=20000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--target-speed", type=float, default=1.1)
    parser.add_argument("--corridor-half-width", type=float, default=3.0)
    parser.add_argument("--chunk-len", type=float, default=5.0)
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
    parser.add_argument("--target-distance-ref", type=float, default=2.5,
                        help="Desired camera-estimated distance to the red target (m)")
    parser.add_argument("--yolo-weights", default=None,
                        help="YOLO11 checkpoint (default: best available v3/v2/v1 in results/vkr/yolo11)")
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--yolo-iou", type=float, default=0.45)
    parser.add_argument("--yolo-agnostic", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True)
    parser.add_argument("--yolo-strategy-weight", type=float, default=0.35,
                        help="Blend weight of YOLO bypass command in PID-guided mode")
    parser.add_argument("--yolo-reward-weight", type=float, default=0.25)
    return parser.parse_args()


def env_class_for(obs, control="rpm"):
    if control == "pid":
        if obs == "yolo":
            return VkrPidYoloPerceptionPursuitAviary
        if obs == "perception":
            return VkrPidPerceptionPursuitAviary
        if obs == "vision":
            return VkrPidVisionPursuitAviary
        return VkrPidStreamingPursuitAviary
    if obs == "yolo":
        return VkrYoloPerceptionPursuitAviary
    if obs == "perception":
        return VkrPerceptionPursuitAviary
    if obs == "vision":
        return VkrVisionPursuitAviary
    return VkrStreamingPursuitAviary


def env_kwargs_for(args):
    kwargs = dict(
        rpm_range=args.rpm_range,
        reward_mode=args.reward_mode,
        episode_len_sec=args.episode_len_sec,
        physics=Physics.PYB if args.no_drag else Physics.PYB_DRAG,
        randomize=args.randomize,
        random_init_xy=args.random_init_xy,
        random_init_z_range=(1.2, 1.2),
        mass_range=args.mass_range,
        kf_range=args.kf_range,
        drag_range=args.drag_range,
        pos_sigma=args.pos_sigma,
        precision_weight=args.precision_weight,
        target_speed=args.target_speed,
        corridor_half_width=args.corridor_half_width,
        chunk_len=args.chunk_len,
        maneuver_scale=args.maneuver_scale,
        speed_variation=args.speed_variation,
        reverse_prob=args.reverse_prob,
        lateral_gap_half=args.lateral_gap_half,
        slalom_gap_half=args.slalom_gap_half,
        vertical_gap_half=args.vertical_gap_half,
        vertical_gap_offset=args.vertical_gap_offset,
        portal_radius=args.portal_radius,
        portal_offset_y=args.portal_offset_y,
        portal_offset_z=args.portal_offset_z,
    )
    if args.obs in ("perception", "yolo"):
        kwargs.update(target_distance_ref=args.target_distance_ref)
    if args.obs == "yolo":
        kwargs.update(img_res=[640, 480], img_frame_per_sec=15, cam_fov=90.0)
        kwargs.update(
            yolo_weights=args.yolo_weights,
            yolo_conf=args.yolo_conf,
            yolo_iou=args.yolo_iou,
            yolo_agnostic=args.yolo_agnostic,
            yolo_reward_weight=args.yolo_reward_weight,
        )
        if args.control == "pid":
            kwargs.update(yolo_strategy_weight=args.yolo_strategy_weight)
    elif args.obs in ("perception", "vision"):
        kwargs.update(img_res=[128, 96], img_frame_per_sec=15, cam_fov=75.0)
    if args.control == "pid":
        kwargs.update(
            pid_vx_limit=args.pid_vx_limit,
            pid_vy_limit=args.pid_vy_limit,
            pid_vz_limit=args.pid_vz_limit,
            pid_yaw_rate_limit=args.pid_yaw_rate_limit,
            pid_max_accel=args.pid_max_accel,
        )
    return kwargs


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    args = parse_args()
    if args.tag is None:
        args.tag = f"stream_{args.control}_{args.obs}"

    run_dir = os.path.join(
        args.output_root,
        datetime.now().strftime("%m.%d.%Y_%H.%M.%S") + "_" + args.tag,
    )
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "monitor"), exist_ok=True)

    env_class = env_class_for(args.obs, args.control)
    env_kwargs = env_kwargs_for(args)
    train_env_kwargs = dict(env_kwargs, randomize=args.randomize)
    eval_env_kwargs = dict(env_kwargs, randomize=False)

    train_env = make_vec_env(
        env_class,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=train_env_kwargs,
        monitor_dir=os.path.join(run_dir, "monitor"),
        vec_env_cls=SubprocVecEnv if args.vec == "subproc" else None,
    )
    eval_env = Monitor(env_class(**eval_env_kwargs))

    config = {
        "args": vars(args),
        "run_dir": run_dir,
        "observation_space": str(train_env.observation_space),
        "action_space": str(train_env.action_space),
        "git_commit": git_commit(),
        "physics": str(eval_env.env.PHYSICS),
        "ctrl_freq": eval_env.env.CTRL_FREQ,
        "pyb_freq": eval_env.env.PYB_FREQ,
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print("[VKR] Config:", json.dumps(config, indent=2))

    policy = "MultiInputPolicy" if args.obs == "vision" else "MlpPolicy"
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

    def new_model():
        return PPO(
            policy,
            train_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            verbose=1,
            tensorboard_log=os.path.join(run_dir, "tb"),
            device=args.device,
        )

    if args.resume_from:
        old_model = PPO.load(args.resume_from, device=args.device)
        model = PPO.load(args.resume_from, env=train_env, device=args.device)
        print(f"[VKR] Resumed from {args.resume_from}")
    else:
        model = new_model()

    print(f"[VKR] Device: {model.device}")

    metrics_callback = RewardComponentsCallback()
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, args.checkpoint_freq // args.n_envs),
        save_path=os.path.join(run_dir, "checkpoints"),
        name_prefix="model",
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(run_dir, "best"),
        log_path=os.path.join(run_dir, "eval"),
        eval_freq=max(1, args.eval_freq // args.n_envs),
        deterministic=True,
        render=False,
        verbose=1,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=[metrics_callback, checkpoint_callback, eval_callback],
        progress_bar=False,
    )
    model.save(os.path.join(run_dir, "final_model.zip"))

    rows = evaluate_detailed(model, eval_env, args.eval_episodes)
    csv_path = os.path.join(run_dir, "eval_episodes.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "std_reward": float(np.std([r["reward"] for r in rows])),
        "mean_length": float(np.mean([r["length"] for r in rows])),
        "mean_final_pos_error": float(np.mean([r["final_pos_error"] for r in rows])),
        "mean_min_distance": float(np.mean([r["min_distance"] for r in rows])),
        "mean_captured_rate": float(np.mean([r["captured"] for r in rows])),
        "mean_collision_rate": float(np.mean([r["collision"] for r in rows])),
        "mean_lost_rate": float(np.mean([r["lost"] for r in rows])),
        "mean_rms_pos_error": float(np.mean([r["rms_pos_error"] for r in rows])),
        "mean_reward_nir": float(np.mean([r["reward_nir"] for r in rows])),
        "mean_reward_default": float(np.mean([r["reward_default"] for r in rows])),
    }
    # Hybrid-CV diagnostics (present only for perception/vision observations).
    for key, field in (
        ("mean_target_visible", "metric_target_visible"),
        ("mean_target_distance_err", "metric_target_distance_err"),
        ("mean_target_confidence", "metric_target_confidence"),
        ("mean_fov_center_error", "metric_target_ex"),
    ):
        values = np.asarray([r.get(field, np.nan) for r in rows], dtype=float)
        if np.all(np.isnan(values)):
            continue
        if key == "mean_fov_center_error":
            ey = np.asarray([r.get("metric_target_ey", np.nan) for r in rows], dtype=float)
            values = values ** 2 + ey ** 2
        summary[key] = float(np.nanmean(values))
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[VKR] Summary:", json.dumps(summary, indent=2))
    print(f"[VKR] Artifacts in {run_dir}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()