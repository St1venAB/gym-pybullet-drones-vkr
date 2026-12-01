"""Train the VKR hover policy with PPO.

Reproduces the setup from the NIR report (CF2X, KIN obs, RPM actions,
30 Hz policy / 240 Hz physics, 8 s episodes, drag enabled) while using the
expanded reward and a configurable RPM range.

Example
-------
py -m gym_pybullet_drones.examples.vkr_train --timesteps 200000 --rpm-range 0.25
"""

import argparse
import csv
import json
import os
from datetime import datetime

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.utils import FloatSchedule

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.utils.enums import Physics


METRIC_KEYS = [
    "reward_expanded",
    "reward_nir",
    "reward_default",
    "reward_pos",
    "reward_precision",
    "reward_vel",
    "reward_att",
    "reward_energy",
    "reward_bonus",
    "reward_failure",
    "reward_alt",
    "reward_obstacle",
    "reward_obstacle_prox",
    "reward_landed",
    "reward_crash",
    "reward_trajectory",
    "reward_progress",
    "reward_approach",
    "reward_capture",
    "metric_pos_error",
    "metric_speed",
    "metric_roll",
    "metric_pitch",
    "metric_rpm_mean",
    "metric_rpm_spread",
    "metric_failed",
    "metric_altitude_error",
    "metric_landed",
    "metric_velocity_error",
    "metric_min_distance",
    "metric_distance",
    "metric_collision",
    "metric_captured",
    "metric_target_speed",
]


class RewardComponentsCallback(BaseCallback):
    """Log mean reward components from ``info`` at the end of each rollout."""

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
        self.logger.record("vkr/observation_shape", str(env.observation_space.shape))
        self.logger.record("vkr/action_shape", str(env.action_space.shape))


def evaluate_detailed(model, env, n_episodes: int, deterministic: bool = True,
                      success_mode: str = "final"):
    """Run deterministic episodes and collect reward components per episode.

    ``success_mode`` selects how the success flag is derived:
    ``"final"`` uses the final position error (hover/landing), ``"tracking"``
    uses the RMS tracking error over the whole episode, and ``"pursuit"``
    requires the evading target to be captured before the episode ends.
    """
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
        sum_vel_error = 0.0
        min_distance = float("inf")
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
            if "metric_velocity_error" in last_metrics:
                sum_vel_error += last_metrics["metric_velocity_error"]
            if "metric_distance" in last_metrics:
                min_distance = min(min_distance, last_metrics["metric_distance"])
            elif "metric_pos_error" in last_metrics:
                min_distance = min(min_distance, last_metrics["metric_pos_error"])
        pos_error = last_metrics.get("metric_pos_error", float("inf"))
        rms_pos_error = float(np.sqrt(sum_sq_error / max(length, 1)))
        mean_vel_error = float(sum_vel_error / max(length, 1))
        failed = bool(last_metrics.get("metric_failed", 1.0))
        if "metric_landed" in last_metrics:
            success = bool(last_metrics["metric_landed"])
        elif success_mode == "pursuit":
            success = bool(last_metrics.get("metric_captured", 0.0)) and not failed
        elif success_mode == "tracking":
            success = rms_pos_error < 0.1 and not failed
        else:
            success = pos_error < 0.1 and not failed
        rows.append(
            {
                "episode": episode,
                "reward": total_reward,
                "length": length,
                "success": int(success),
                "final_pos_error": pos_error,
                "min_distance": min_distance,
                "captured": int(bool(last_metrics.get("metric_captured", 0.0))),
                "collision": int(bool(last_metrics.get("metric_collision", 0.0))),
                "rms_pos_error": rms_pos_error,
                "mean_velocity_error": mean_vel_error,
                **components,
            }
        )
    return rows


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=None,
                        help="Stop early inside an epoch when KL exceeds this value")
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--rpm-range", type=float, default=0.25)
    parser.add_argument("--reward-mode", choices=["expanded", "nir", "default"], default="expanded")
    parser.add_argument("--episode-len-sec", type=float, default=8.0)
    parser.add_argument("--no-drag", action="store_true", help="Use stock PYB physics instead of PYB_DRAG (faster)")
    parser.add_argument("--randomize", action="store_true", help="Enable domain randomization during training")
    parser.add_argument("--random-init-xy", type=float, default=0.2)
    parser.add_argument("--mass-range", type=float, default=0.10)
    parser.add_argument("--kf-range", type=float, default=0.10)
    parser.add_argument("--drag-range", type=float, default=0.30)
    parser.add_argument("--pos-sigma", type=float, default=0.5,
                        help="Width of the Gaussian position reward (0.25 is much sharper than 0.5)")
    parser.add_argument("--precision-weight", type=float, default=0.0,
                        help="Linear error penalty that keeps a gradient near the target")
    parser.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="PyTorch device for PPO (auto uses CUDA when available)")
    parser.add_argument("--task", choices=["hover", "landing", "pursuit"], default="hover")
    parser.add_argument("--pad-x", type=float, default=0.0)
    parser.add_argument("--pad-y", type=float, default=0.0)
    parser.add_argument("--pad-z", type=float, default=0.05)
    parser.add_argument("--n-obstacles", type=int, default=3)
    parser.add_argument("--obstacle-radius", type=float, default=0.12)
    parser.add_argument("--obstacle-zone", type=float, default=0.8)
    parser.add_argument("--n-pillars", type=int, default=2,
                        help="Tall cylinders that have to be bypassed horizontally")
    parser.add_argument("--n-walls", type=int, default=2,
                        help="Full-width walls that have to be bypassed vertically")
    parser.add_argument("--target-speed", type=float, default=0.45)
    parser.add_argument("--target-speed-range", type=float, default=0.25)
    parser.add_argument("--target-min-distance", type=float, default=0.9,
                        help="Minimum spawn distance between the drone and the evader")
    parser.add_argument("--capture-radius", type=float, default=0.28)
    parser.add_argument("--capture-steps", type=int, default=10)
    parser.add_argument("--arena-x", type=float, default=1.4)
    parser.add_argument("--arena-y", type=float, default=1.4)
    parser.add_argument("--trajectory", choices=["none", "circle", "figure8", "line"], default="none")
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--height", type=float, default=1.0)
    parser.add_argument("--period-sec", type=float, default=8.0)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=32768)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default="results/vkr")
    parser.add_argument("--tag", default="hover")
    parser.add_argument("--resume-from", default=None, help="Path to a .zip model to continue training")
    parser.add_argument(
        "--transfer-relative",
        type=float,
        default=0.0,
        help="When resuming hover->pursuit, rewire KIN position feedback into the "
             "target-offset channels with this gain (0 disables; 0.5 works well)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = os.path.join(
        args.output_root,
        datetime.now().strftime("%m.%d.%Y_%H.%M.%S") + "_" + args.tag,
    )
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "monitor"), exist_ok=True)

    env_class = VkrHoverAviary
    env_kwargs = dict(
        rpm_range=args.rpm_range,
        reward_mode=args.reward_mode,
        episode_len_sec=args.episode_len_sec,
        physics=Physics.PYB if args.no_drag else Physics.PYB_DRAG,
    )
    success_mode = "final"
    if args.task == "pursuit":
        from gym_pybullet_drones.envs.VkrPursuitAviary import VkrPursuitAviary

        env_class = VkrPursuitAviary
        env_kwargs.update(
            pos_sigma=args.pos_sigma,
            precision_weight=args.precision_weight,
            n_pillars=args.n_pillars,
            n_walls=args.n_walls,
            target_speed=args.target_speed,
            target_speed_range=args.target_speed_range,
            target_min_distance=args.target_min_distance,
            capture_radius=args.capture_radius,
            capture_steps=args.capture_steps,
            arena_x=args.arena_x,
            arena_y=args.arena_y,
        )
        success_mode = "pursuit"
    elif args.task == "landing":
        from gym_pybullet_drones.envs.VkrLandingAviary import VkrLandingAviary

        env_class = VkrLandingAviary
        env_kwargs.update(
            pad_xy=(args.pad_x, args.pad_y),
            pad_z=args.pad_z,
            n_obstacles=args.n_obstacles,
            obstacle_radius=args.obstacle_radius,
            obstacle_zone=args.obstacle_zone,
        )
    elif args.trajectory != "none":
        from gym_pybullet_drones.envs.VkrTrajectoryAviary import VkrTrajectoryAviary

        env_class = VkrTrajectoryAviary
        env_kwargs.update(
            trajectory=args.trajectory,
            radius=args.radius,
            height=args.height,
            period_sec=args.period_sec,
            loops=args.loops,
            episode_len_sec=args.period_sec * args.loops,
            pos_sigma=args.pos_sigma,
            precision_weight=args.precision_weight,
        )
        success_mode = "tracking"
    else:
        env_kwargs.update(
            pos_sigma=args.pos_sigma,
            precision_weight=args.precision_weight,
        )
    train_env_kwargs = dict(
        env_kwargs,
        randomize=args.randomize,
        random_init_xy=args.random_init_xy,
        mass_range=args.mass_range,
        kf_range=args.kf_range,
        drag_range=args.drag_range,
    )
    # Evaluation is always deterministic: no domain randomization.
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
        "observation_shape": list(train_env.observation_space.shape),
        "action_shape": list(train_env.action_space.shape),
        "hover_rpm": float(eval_env.env.HOVER_RPM),
        "max_rpm": float(eval_env.env.MAX_RPM),
        "physics": str(eval_env.env.PHYSICS),
        "ctrl_freq": eval_env.env.CTRL_FREQ,
        "pyb_freq": eval_env.env.PYB_FREQ,
        "action_buffer_size": eval_env.env.ACTION_BUFFER_SIZE,
    }
    write_json(os.path.join(run_dir, "config.json"), config)
    print("[VKR] Config:", json.dumps(config, indent=2))

    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

    def new_model():
        return PPO(
            "MlpPolicy",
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
        same_shape = (
            old_model.observation_space.shape == train_env.observation_space.shape
            and old_model.action_space.shape == train_env.action_space.shape
        )
        if same_shape:
            model = PPO.load(args.resume_from, env=train_env, device=args.device)
            print(f"[VKR] Resumed from {args.resume_from}")
        else:
            # Curricula change the observation size (hover 72 -> pursuit 78/94/110
            # or adding obstacles). Build a fresh policy and copy every layer that
            # still matches, widening the first layer with zeros so the extra
            # inputs have no effect at the start of fine-tuning.
            model = new_model()
            src = old_model.policy.state_dict()
            dst = model.policy.state_dict()
            copied = 0
            widened = []
            for key, value in dst.items():
                if key not in src:
                    continue
                source = src[key]
                if source.shape == value.shape:
                    value.copy_(source)
                    copied += 1
                elif (
                    value.dim() == 2
                    and source.dim() == 2
                    and source.shape[0] == value.shape[0]
                    and source.shape[1] <= value.shape[1]
                ):
                    value.zero_()
                    value[:, : source.shape[1]] = source
                    copied += 1
                    widened.append(f"{key} {tuple(source.shape)}->{tuple(value.shape)}")
            # Optional behavioural transfer: a pure hover policy observes the
            # absolute position (KIN columns 0:2). In pursuit the same columns
            # still exist, but the useful signal is the target offset, which the
            # environment appends right after the KIN block. Rewiring the first
            # layer turns "hold position P" into "hold the target's position",
            # i.e. it gives the policy an immediate pursuit prior.
            old_dim = int(old_model.observation_space.shape[-1])
            new_dim = int(train_env.observation_space.shape[-1])
            if args.transfer_relative > 0.0 and old_dim == 72 and new_dim >= 78:
                key = "mlp_extractor.policy_net.0.weight"
                if key in dst and src[key].shape[0] == dst[key].shape[0]:
                    w = dst[key]
                    w[:, old_dim : old_dim + 2] = -args.transfer_relative * src[key][:, 0:2]
                    w[:, 0:2] = 0.0
                    print(
                        f"[VKR] Relative transfer: KIN pos xy -> target offset xy "
                        f"(scale {args.transfer_relative})"
                    )
            model.policy.load_state_dict(dst)
            print(
                f"[VKR] Transferred {copied} tensors from {args.resume_from} "
                f"({old_model.observation_space.shape} -> {train_env.observation_space.shape})"
            )
            for line in widened:
                print(f"[VKR]   widened {line}")
        # CLI hyper-parameters must win over the values stored in the .zip,
        # otherwise a resumed run silently keeps the old learning rate / KL cap.
        model.learning_rate = args.learning_rate
        model.lr_schedule = FloatSchedule(args.learning_rate)
        model.n_epochs = args.n_epochs
        model.target_kl = args.target_kl
    else:
        model = new_model()

    print(f"[VKR] Device: {model.device}")

    metrics_callback = RewardComponentsCallback()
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
        callback=[metrics_callback, eval_callback],
        progress_bar=False,
    )
    model.save(os.path.join(run_dir, "final_model.zip"))

    rows = evaluate_detailed(model, eval_env, args.eval_episodes, success_mode=success_mode)
    csv_path = os.path.join(run_dir, "eval_episodes.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_episodes": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "mean_reward": float(np.mean([row["reward"] for row in rows])),
        "std_reward": float(np.std([row["reward"] for row in rows])),
        "mean_length": float(np.mean([row["length"] for row in rows])),
        "mean_final_pos_error": float(np.mean([row["final_pos_error"] for row in rows])),
        "mean_min_distance": float(np.mean([row["min_distance"] for row in rows])),
        "mean_captured_rate": float(np.mean([row["captured"] for row in rows])),
        "mean_collision_rate": float(np.mean([row["collision"] for row in rows])),
        "mean_rms_pos_error": float(np.mean([row["rms_pos_error"] for row in rows])),
        "mean_velocity_error": float(np.mean([row["mean_velocity_error"] for row in rows])),
        "mean_reward_nir": float(np.mean([row["reward_nir"] for row in rows])),
        "mean_reward_default": float(np.mean([row["reward_default"] for row in rows])),
    }
    write_json(os.path.join(run_dir, "summary.json"), summary)
    print("[VKR] Summary:", json.dumps(summary, indent=2))
    print(f"[VKR] Artifacts in {run_dir}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
