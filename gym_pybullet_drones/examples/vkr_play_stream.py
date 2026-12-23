"""Visualize a trained streaming pursuit policy and save flight plots."""

import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
from stable_baselines3 import PPO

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
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.examples.vkr_distill import PerceptionStudent


def env_for(obs, args):
    kwargs = dict(
        gui=bool(args.gui),
        record=bool(args.record),
        rpm_range=0.25,
        reward_mode="expanded",
        randomize=False,
        target_speed=args.target_speed,
        episode_len_sec=max(args.episode_len_sec, args.duration_sec) if args.continuous else args.episode_len_sec,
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
        endless=args.continuous,
    )
    if obs in ("perception", "yolo"):
        kwargs.update(target_distance_ref=args.target_distance_ref)
    if obs == "yolo":
        kwargs.update(
            img_res=[640, 480], img_frame_per_sec=15, cam_fov=90.0,
            yolo_weights=getattr(args, "yolo_weights", None),
            yolo_conf=getattr(args, "yolo_conf", 0.35),
            yolo_iou=getattr(args, "yolo_iou", 0.45),
            yolo_agnostic=getattr(args, "yolo_agnostic", True),
            yolo_reward_weight=getattr(args, "yolo_reward_weight", 0.25),
        )
        if args.control == "pid":
            kwargs.update(yolo_strategy_weight=getattr(args, "yolo_strategy_weight", 0.35))
    if args.control == "pid":
        if obs == "yolo":
            return VkrPidYoloPerceptionPursuitAviary(**kwargs)
        if obs == "perception":
            return VkrPidPerceptionPursuitAviary(**kwargs)
        if obs == "vision":
            return VkrPidVisionPursuitAviary(**kwargs)
        return VkrPidStreamingPursuitAviary(**kwargs)
    if obs == "yolo":
        return VkrYoloPerceptionPursuitAviary(**kwargs)
    if obs == "perception":
        return VkrPerceptionPursuitAviary(**kwargs)
    if obs == "vision":
        return VkrVisionPursuitAviary(**kwargs)
    return VkrStreamingPursuitAviary(**kwargs)


def run_episode(env, model, episode, output_dir, real_time, seed=None, teacher_model=None):
    obs, _ = env.reset(seed=seed)
    rows = []
    total_reward = 0.0
    start = time.time()
    step = 0
    while True:
        if teacher_model is not None:
            action, _ = teacher_model.predict(_kin_obs(env), deterministic=True)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        state = env._getDroneStateVector(0)
        target = np.asarray(env.target_pos, dtype=float)
        rows.append({
            "time": step / env.CTRL_FREQ,
            "x": float(state[0]), "y": float(state[1]), "z": float(state[2]),
            "target_x": float(target[0]), "target_y": float(target[1]), "target_z": float(target[2]),
            "roll": float(state[7]), "pitch": float(state[8]), "yaw": float(state[9]),
            "vx": float(state[10]), "vy": float(state[11]), "vz": float(state[12]),
            "pos_error": float(info.get("metric_pos_error", np.nan)),
            "distance": float(info.get("metric_distance", np.nan)),
            "captured": float(info.get("metric_captured", 0.0)),
            "collision": float(info.get("metric_collision", 0.0)),
            "lost": float(info.get("metric_lost", 0.0)),
            "reward": float(reward),
        })
        total_reward += float(reward)
        if env.GUI:
            yaw = float(state[9])
            pos = state[0:3]
            p.resetDebugVisualizerCamera(
                cameraDistance=4.0,
                cameraYaw=np.degrees(yaw) + 180.0,
                cameraPitch=-25.0,
                cameraTargetPosition=(pos + np.array([0.0, 0.0, 0.5])).tolist(),
                physicsClientId=env.CLIENT,
            )
        if real_time:
            sync(step, start, env.CTRL_TIMESTEP)
        step += 1
        if terminated or truncated:
            break

    final_error = rows[-1]["pos_error"]
    success = bool(rows[-1]["captured"]) and not rows[-1]["collision"] and not rows[-1]["lost"]
    print(f"[VKR] episode {episode}: reward={total_reward:.1f}, steps={step}, "
          f"final_error={final_error:.4f} m, min_error={min(r['pos_error'] for r in rows):.4f} m, "
          f"success={bool(success)}")

    csv_path = os.path.join(output_dir, f"episode_{episode:02d}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    t = np.array([r["time"] for r in rows])
    pos = np.array([[r["x"], r["y"], r["z"]] for r in rows])
    target = np.array([[r["target_x"], r["target_y"], r["target_z"]] for r in rows])
    err = np.array([r["pos_error"] for r in rows])
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label="drone")
    ax.plot(target[:, 0], target[:, 1], target[:, 2], "r--", label="target")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("3D trajectory"); ax.legend()
    ax = fig.add_subplot(2, 2, 2)
    for j, name in enumerate("xyz"):
        ax.plot(t, pos[:, j], label=name)
        ax.plot(t, target[:, j], "--", color=f"C{j}", alpha=0.5)
    ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)")
    ax.set_title("Position vs target"); ax.grid(True); ax.legend()
    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, err); ax.axhline(0.3, color="r", linestyle="--", label="capture radius")
    ax.set_xlabel("time (s)"); ax.set_ylabel("||error|| (m)")
    ax.set_title("Position tracking error"); ax.grid(True); ax.legend()
    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, [r["vx"] for r in rows], label="vx")
    ax.plot(t, [r["distance"] for r in rows], label="distance")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m / m/s")
    ax.set_title("Speed and distance"); ax.grid(True); ax.legend()
    fig.tight_layout()
    path = os.path.join(output_dir, f"flight_ep{episode:02d}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[VKR] Plot saved to {path}")
    return rows, success


def _kin_obs(env):
    """Build the 93-dim kin+ray obs for a perception env (teacher control)."""
    import numpy as _np
    obs12 = _np.zeros((env.NUM_DRONES, 12), dtype=_np.float32)
    for i in range(env.NUM_DRONES):
        obs = env._getDroneStateVector(i)
        obs12[i, :] = _np.hstack([obs[0:3], obs[7:10], obs[10:13], obs[13:16]]).reshape(12,)
    ret = _np.array([obs12[i, :] for i in range(env.NUM_DRONES)]).astype('float32')
    for i in range(env.ACTION_BUFFER_SIZE - 1, -1, -1):
        ret = _np.hstack([ret, _np.array([env.action_buffer[i][j, :] for j in range(env.NUM_DRONES)])])
    state = env._getDroneStateVector(0)
    pos, vel, yaw = state[0:3], state[10:13], float(state[9])
    ret = _np.asarray(ret, dtype=_np.float32).copy()
    ret[0, 0:2] = 0.0
    c, s = _np.cos(-yaw), _np.sin(-yaw)
    r_body = _np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    offset_body = r_body @ (env.target_pos - pos)
    rel_vel_body = r_body @ (env.target_vel - vel)
    rays = env._compute_rays(pos, yaw)
    extra = _np.hstack([offset_body, rel_vel_body, rays]).reshape(1, -1)
    return _np.hstack([ret, extra]).astype(_np.float32)


def run_continuous(env, model, output_dir, duration, real_time, seed=None, teacher_model=None):
    """One uninterrupted flight with no resets and no time truncation."""
    obs, _ = env.reset(seed=seed)
    rows = []
    total_reward = 0.0
    start = time.time()
    step = 0
    while (time.time() - start) < duration:
        if teacher_model is not None:
            action, _ = teacher_model.predict(_kin_obs(env), deterministic=True)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        state = env._getDroneStateVector(0)
        target = np.asarray(env.target_pos, dtype=float)
        row = {
            "time": step / env.CTRL_FREQ,
            "x": float(state[0]), "y": float(state[1]), "z": float(state[2]),
            "target_x": float(target[0]), "target_y": float(target[1]), "target_z": float(target[2]),
            "target_dir": float(info.get("cfg_target_direction", 1.0)),
            "roll": float(state[7]), "pitch": float(state[8]), "yaw": float(state[9]),
            "vx": float(state[10]), "vy": float(state[11]), "vz": float(state[12]),
            "pos_error": float(info.get("metric_pos_error", np.nan)),
            "distance": float(info.get("metric_distance", np.nan)),
            "captured": float(info.get("metric_captured", 0.0)),
            "collision": float(info.get("metric_collision", 0.0)),
            "lost": float(info.get("metric_lost", 0.0)),
            "reward": float(reward),
        }
        for k in ("metric_target_visible", "metric_target_ex", "metric_target_ey",
                  "metric_target_distance_est", "metric_target_distance_err", "metric_target_confidence",
                  "metric_yolo_visible", "metric_yolo_class", "metric_yolo_confidence",
                  "metric_yolo_ap_visible", "metric_yolo_ap_ex", "metric_yolo_ap_ey",
                  "metric_yolo_dist_est", "metric_yolo_bypass_vy", "metric_yolo_bypass_vz",
                  "metric_yolo_speed_scale"):
            if k in info:
                row[k.replace("metric_", "")] = float(info[k])
        rows.append(row)
        total_reward += float(reward)
        if env.GUI:
            yaw = float(state[9])
            pos = state[0:3]
            p.resetDebugVisualizerCamera(
                cameraDistance=4.0,
                cameraYaw=np.degrees(yaw) + 180.0,
                cameraPitch=-25.0,
                cameraTargetPosition=(pos + np.array([0.0, 0.0, 0.5])).tolist(),
                physicsClientId=env.CLIENT,
            )
        if real_time:
            sync(step, start, env.CTRL_TIMESTEP)
        step += 1
        if terminated or truncated:
            print(f"[VKR] Continuous flight stopped early at {step / env.CTRL_FREQ:.1f} s")
            break

    if not rows:
        raise RuntimeError("Continuous flight produced no data")
    last = rows[-1]
    success = bool(last["captured"]) and not last["collision"] and not last["lost"]
    print(
        f"[VKR] continuous flight: duration={last['time']:.1f} s, "
        f"steps={step}, reward={total_reward:.1f}, "
        f"final_error={last['pos_error']:.4f} m, "
        f"min_error={min(r['pos_error'] for r in rows):.4f} m, "
        f"success={success}"
    )

    csv_path = os.path.join(output_dir, "continuous.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    t = np.array([r["time"] for r in rows])
    pos = np.array([[r["x"], r["y"], r["z"]] for r in rows])
    target = np.array([[r["target_x"], r["target_y"], r["target_z"]] for r in rows])
    err = np.array([r["pos_error"] for r in rows])
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label="drone")
    ax.plot(target[:, 0], target[:, 1], target[:, 2], "r--", label="target")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Continuous pursuit trajectory"); ax.legend()
    ax = fig.add_subplot(2, 2, 2)
    for j, name in enumerate("xyz"):
        ax.plot(t, pos[:, j], label=name)
        ax.plot(t, target[:, j], "--", color=f"C{j}", alpha=0.5)
    ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)")
    ax.set_title("Position vs target"); ax.grid(True); ax.legend()
    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, err); ax.axhline(0.3, color="r", linestyle="--", label="capture radius")
    ax.set_xlabel("time (s)"); ax.set_ylabel("||error|| (m)")
    ax.set_title("Position tracking error"); ax.grid(True); ax.legend()
    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, [r["vx"] for r in rows], label="vx")
    ax.plot(t, [r["target_dir"] for r in rows], label="target direction")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m/s / direction")
    ax.set_title("Forward speed and target direction"); ax.grid(True); ax.legend()
    fig.tight_layout()
    path = os.path.join(output_dir, "continuous_flight.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[VKR] Plot saved to {path}")
    return rows, success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--obs", choices=["kin", "perception", "vision", "yolo"], default="kin")
    parser.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--gui", type=int, default=1)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--real-time", type=int, default=1)
    parser.add_argument("--output", default="results/vkr/playback_stream")
    parser.add_argument("--episode-len-sec", type=float, default=8.0)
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
    parser.add_argument("--continuous", action="store_true",
                        help="Fly one uninterrupted flight instead of separate resets")
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--target-distance-ref", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--teacher-model", type=str, default=None,
                        help="Kin teacher PPO model for control; perception env still runs CV/metrics.")
    parser.add_argument("--yolo-weights", default=None)
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--yolo-iou", type=float, default=0.45)
    parser.add_argument("--yolo-agnostic", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True)
    parser.add_argument("--yolo-strategy-weight", type=float, default=0.35)
    parser.add_argument("--yolo-reward-weight", type=float, default=0.25)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    if str(args.model).lower().endswith('.pt'):
        model = PerceptionStudent(args.model, device='cpu')
    else:
        model = PPO.load(args.model)
    teacher_model = PPO.load(args.teacher_model) if args.teacher_model else None
    env = env_for(args.obs, args)
    if args.continuous:
        print(f"[VKR] Loaded {args.model}; one continuous {args.duration_sec:.1f} s flight.")
    else:
        print(f"[VKR] Loaded {args.model}; target {args.episodes} deterministic episode(s).")

    successes = []
    try:
        if args.continuous:
            try:
                rows, success = run_continuous(
                    env, model, args.output, args.duration_sec, bool(args.real_time), seed=args.seed,
                    teacher_model=teacher_model
                )
                successes.append(success)
            except Exception as exc:
                print(f"[VKR] Continuous flight interrupted: {exc}")
        else:
            for episode in range(args.episodes):
                try:
                    rows, success = run_episode(env, model, episode, args.output, bool(args.real_time), seed=(None if args.seed is None else args.seed+episode), teacher_model=teacher_model)
                except Exception as exc:
                    print(f"[VKR] Episode {episode} interrupted: {exc}")
                    break
                successes.append(success)
    finally:
        try:
            env.close()
        except Exception as exc:
            print(f"[VKR] PyBullet shutdown warning: {exc}")

    if successes:
        print(f"[VKR] success rate: {np.mean(successes):.2f} ({int(sum(successes))}/{len(successes)})")
    print(f"[VKR] Artifacts in {args.output}")


if __name__ == "__main__":
    main()