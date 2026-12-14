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
from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import (
    VkrPidStreamingPursuitAviary,
    VkrPidPerceptionPursuitAviary,
    VkrPidVisionPursuitAviary,
)
from gym_pybullet_drones.utils.utils import sync


def env_for(obs, args):
    kwargs = dict(
        gui=bool(args.gui),
        record=bool(args.record),
        rpm_range=0.25,
        reward_mode="expanded",
        randomize=False,
        target_speed=args.target_speed,
        episode_len_sec=args.episode_len_sec,
    )
    if args.control == "pid":
        if obs == "perception":
            return VkrPidPerceptionPursuitAviary(**kwargs)
        if obs == "vision":
            return VkrPidVisionPursuitAviary(**kwargs)
        return VkrPidStreamingPursuitAviary(**kwargs)
    if obs == "perception":
        return VkrPerceptionPursuitAviary(**kwargs)
    if obs == "vision":
        return VkrVisionPursuitAviary(**kwargs)
    return VkrStreamingPursuitAviary(**kwargs)


def run_episode(env, model, episode, output_dir, real_time):
    obs, _ = env.reset()
    rows = []
    total_reward = 0.0
    start = time.time()
    step = 0
    while True:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--obs", choices=["kin", "perception", "vision"], default="kin")
    parser.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--gui", type=int, default=1)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--real-time", type=int, default=1)
    parser.add_argument("--output", default="results/vkr/playback_stream")
    parser.add_argument("--episode-len-sec", type=float, default=8.0)
    parser.add_argument("--target-speed", type=float, default=1.1)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    model = PPO.load(args.model)
    env = env_for(args.obs, args)
    print(f"[VKR] Loaded {args.model}; target {args.episodes} deterministic episode(s).")

    successes = []
    try:
        for episode in range(args.episodes):
            try:
                rows, success = run_episode(env, model, episode, args.output, bool(args.real_time))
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