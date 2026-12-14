"""Fly the streaming corridor with a hand-written PID expert (no RL model).

This is useful for validating the environment/target/camera before training and
for producing a demonstration trajectory.  The policy below is privileged: it
uses the target position and the 15-ray fan from the KIN observation.
"""

import argparse
import csv
import os
import time

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import VkrPidStreamingPursuitAviary
from gym_pybullet_drones.utils.utils import sync


def expert_action(env, obs):
    state = env._getDroneStateVector(0)
    pos = np.asarray(state[0:3], dtype=float)
    yaw = float(state[9])
    world_offset = np.asarray(env.target_pos, dtype=float) - pos

    c, s = np.cos(-yaw), np.sin(-yaw)
    r_body = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    offset = r_body @ world_offset
    target_vel_body = r_body @ np.asarray(env.target_vel, dtype=float)

    rays = np.asarray(obs[0, -env.N_RAYS:], dtype=float)
    if rays.size == env.N_RAYS:
        left = float(np.min(rays[0:6]))
        front = float(np.min(rays[6:9]))
        right = float(np.min(rays[9:15]))
        avoidance = 0.0
        if front < 0.45:
            avoidance = 0.6 * (right - left)
    else:
        avoidance = 0.0

    action = np.array([
        np.clip(target_vel_body[0] / max(env.PID_VX_LIMIT, 1e-6)
                + offset[0] / max(env.PID_VX_LIMIT, 1e-6), -1.0, 1.0),
        np.clip(target_vel_body[1] / max(env.PID_VY_LIMIT, 1e-6)
                + offset[1] / max(env.PID_VY_LIMIT, 1e-6) + avoidance, -1.0, 1.0),
        np.clip(target_vel_body[2] / max(env.PID_VZ_LIMIT, 1e-6)
                + offset[2] / max(env.PID_VZ_LIMIT, 1e-6), -1.0, 1.0),
        0.0,
    ], dtype=np.float32)
    return action.reshape(1, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-len-sec", type=float, default=8.0)
    parser.add_argument("--gui", type=int, default=1)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--real-time", type=int, default=1)
    parser.add_argument("--target-speed", type=float, default=1.1)
    parser.add_argument("--output", default="results/vkr/pid_demo")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    env = VkrPidStreamingPursuitAviary(
        gui=bool(args.gui),
        record=bool(args.record),
        randomize=False,
        episode_len_sec=args.episode_len_sec,
        target_speed=args.target_speed,
    )
    successes = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=100 + episode)
            rows = []
            total_reward = 0.0
            start = time.time()
            step = 0
            while True:
                action = expert_action(env, obs)
                obs, reward, terminated, truncated, info = env.step(action)
                state = env._getDroneStateVector(0)
                rows.append({
                    "time": step / env.CTRL_FREQ,
                    "x": float(state[0]), "y": float(state[1]), "z": float(state[2]),
                    "target_x": float(env.target_pos[0]),
                    "target_y": float(env.target_pos[1]),
                    "target_z": float(env.target_pos[2]),
                    "vx": float(state[10]), "vy": float(state[11]), "vz": float(state[12]),
                    "distance": float(info.get("metric_distance", np.nan)),
                    "min_distance": float(info.get("metric_min_distance", np.nan)),
                    "captured": float(info.get("metric_captured", 0.0)),
                    "collision": float(info.get("metric_collision", 0.0)),
                    "lost": float(info.get("metric_lost", 0.0)),
                    "reward": float(reward),
                })
                total_reward += float(reward)
                if env.GUI:
                    pos = state[0:3]
                    yaw = float(state[9])
                    p.resetDebugVisualizerCamera(
                        cameraDistance=4.0,
                        cameraYaw=np.degrees(yaw) + 180.0,
                        cameraPitch=-25.0,
                        cameraTargetPosition=(pos + np.array([0.0, 0.0, 0.5])).tolist(),
                        physicsClientId=env.CLIENT,
                    )
                if args.real_time:
                    sync(step, start, env.CTRL_TIMESTEP)
                step += 1
                if terminated or truncated:
                    break

            last = rows[-1]
            success = bool(last["captured"]) and not last["collision"] and not last["lost"]
            successes.append(success)
            min_distance = min(float(r["distance"]) for r in rows)
            print(
                f"[PID] episode {episode}: reward={total_reward:.1f}, steps={step}, "
                f"min_distance={min_distance:.3f} m, captured={bool(last['captured'])}, "
                f"collision={bool(last['collision'])}, success={success}"
            )
            path = os.path.join(args.output, f"pid_episode_{episode:02d}.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"[PID] trajectory saved to {path}")
    finally:
        try:
            env.close()
        except Exception as exc:
            print(f"[PID] PyBullet shutdown warning: {exc}")

    if successes:
        print(f"[PID] success rate: {np.mean(successes):.2f} ({int(sum(successes))}/{len(successes)})")
    print(f"[PID] Artifacts in {args.output}")


if __name__ == "__main__":
    main()
