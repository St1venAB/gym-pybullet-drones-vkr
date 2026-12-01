"""Visualize a trained VKR hover policy in PyBullet and save flight plots.

Example:
    py -m gym_pybullet_drones.examples.vkr_play --episodes 3 --record
"""

import argparse
import csv
import os
import time

import matplotlib

matplotlib.use("Agg")  # keep plt.show() in Logger-like helpers non-blocking
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from gym_pybullet_drones.envs.VkrHoverAviary import VkrHoverAviary
from gym_pybullet_drones.envs.VkrPursuitAviary import VkrPursuitAviary
from gym_pybullet_drones.utils.utils import sync

DEFAULT_MODEL = "results/vkr/champion_hover.zip"
DEFAULT_OUTPUT = "results/vkr/playback"


def run_episode(env, model, episode, output_dir, real_time, task="hover"):
    """Run one deterministic episode, return the collected log rows."""
    obs, _ = env.reset()
    # Hover uses a fixed target, pursuit a moving one.
    fixed_target = np.array(getattr(env, "TARGET_POS", [0.0, 0.0, 1.0]), dtype=float)
    rows = []
    total_reward = 0.0
    start = time.time()
    step = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        state = obs[0]
        if hasattr(env, "target_pos"):
            target = np.asarray(env.target_pos, dtype=float)
        else:
            target = fixed_target
        rows.append(
            {
                "time": step / env.CTRL_FREQ,
                "x": float(state[0]),
                "y": float(state[1]),
                "z": float(state[2]),
                "target_x": float(target[0]),
                "target_y": float(target[1]),
                "target_z": float(target[2]),
                "roll": float(state[3]),
                "pitch": float(state[4]),
                "yaw": float(state[5]),
                "vx": float(state[6]),
                "vy": float(state[7]),
                "vz": float(state[8]),
                "a0": float(action[0][0]),
                "a1": float(action[0][1]),
                "a2": float(action[0][2]),
                "a3": float(action[0][3]),
                "pos_error": float(info.get("metric_pos_error", np.nan)),
                "reward": float(reward),
                "failed": float(info.get("metric_failed", 0.0)),
                "captured": float(info.get("metric_captured", 0.0)),
                "collision": float(info.get("metric_collision", 0.0)),
            }
        )
        total_reward += float(reward)
        if real_time:
            sync(step, start, env.CTRL_TIMESTEP)
        step += 1
        if terminated or truncated:
            break

    final_error = rows[-1]["pos_error"]
    if task == "pursuit":
        success = bool(rows[-1]["captured"]) and not rows[-1]["failed"]
    else:
        success = final_error < 0.1 and not rows[-1]["failed"]
    print(
        f"[VKR] episode {episode}: reward={total_reward:.1f}, "
        f"steps={step}, final_error={final_error:.4f} m, "
        f"min_error={min(r['pos_error'] for r in rows):.4f} m, "
        f"success={bool(success)}"
    )

    csv_path = os.path.join(output_dir, f"episode_{episode:02d}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows, success


def save_plots(rows, output_dir, episode):
    """Save a compact overview of the last flown episode."""
    t = np.array([r["time"] for r in rows])
    pos = np.array([[r["x"], r["y"], r["z"]] for r in rows])
    target = np.array([[r["target_x"], r["target_y"], r["target_z"]] for r in rows])
    err = np.array([r["pos_error"] for r in rows])
    rpy = np.array([[r["roll"], r["pitch"], r["yaw"]] for r in rows])
    act = np.array([[r["a0"], r["a1"], r["a2"], r["a3"]] for r in rows])

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label="drone")
    ax.plot(target[:, 0], target[:, 1], target[:, 2], "r--", label="target")
    ax.scatter(*target[0], color="r", marker="x", s=80)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("3D trajectory")
    ax.legend()

    ax = fig.add_subplot(2, 2, 2)
    for j, name in enumerate("xyz"):
        ax.plot(t, pos[:, j], label=name)
        ax.plot(t, target[:, j], "--", color=f"C{j}", alpha=0.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position (m)")
    ax.set_title("Position vs target")
    ax.grid(True)
    ax.legend()

    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, err)
    ax.axhline(0.1, color="r", linestyle="--", label="success threshold")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("||error|| (m)")
    ax.set_title("Position tracking error")
    ax.grid(True)
    ax.legend()

    ax = fig.add_subplot(2, 2, 4)
    for j, name in enumerate(("roll", "pitch", "yaw")):
        ax.plot(t, rpy[:, j], label=name)
    for j in range(4):
        ax.plot(t, act[:, j] * 0.01, alpha=0.4, label=f"action {j} (x0.01)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rad / normalized action")
    ax.set_title("Attitude and motor actions")
    ax.grid(True)
    ax.legend(fontsize=8)

    fig.tight_layout()
    path = os.path.join(output_dir, f"flight_ep{episode:02d}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[VKR] Plot saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--task", choices=["hover", "pursuit"], default="hover")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--gui", type=int, default=1, help="1 = PyBullet GUI window")
    parser.add_argument("--record", type=int, default=0, help="1 = save GUI video via PyBullet")
    parser.add_argument("--real-time", type=int, default=1, help="1 = sync to 30 Hz")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--n-pillars", type=int, default=2)
    parser.add_argument("--n-walls", type=int, default=2)
    parser.add_argument("--target-speed", type=float, default=0.45)
    parser.add_argument("--target-min-distance", type=float, default=0.9)
    parser.add_argument("--capture-radius", type=float, default=0.28)
    parser.add_argument("--capture-steps", type=int, default=10)
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    os.makedirs(args.output, exist_ok=True)

    model = PPO.load(args.model)
    if args.task == "pursuit":
        env = VkrPursuitAviary(
            gui=bool(args.gui),
            record=bool(args.record),
            rpm_range=0.25,
            reward_mode="expanded",
            randomize=False,
            pos_sigma=0.25,
            precision_weight=0.5,
            n_pillars=args.n_pillars,
            n_walls=args.n_walls,
            target_speed=args.target_speed,
            target_min_distance=args.target_min_distance,
            capture_radius=args.capture_radius,
            capture_steps=args.capture_steps,
        )
    else:
        env = VkrHoverAviary(
            gui=bool(args.gui),
            record=bool(args.record),
            rpm_range=0.25,
            reward_mode="expanded",
            randomize=False,
            pos_sigma=0.25,
            precision_weight=0.5,
        )
    print(f"[VKR] Loaded {args.model}; target {args.episodes} deterministic episode(s).")

    successes = []
    try:
        for episode in range(args.episodes):
            try:
                rows, success = run_episode(
                    env, model, episode, args.output, bool(args.real_time), task=args.task
                )
            except Exception as exc:
                # PyBullet GUI may be closed by the user mid-flight.
                print(f"[VKR] Episode {episode} interrupted: {exc}")
                break
            successes.append(success)
            save_plots(rows, args.output, episode)
    finally:
        try:
            env.close()
        except Exception as exc:
            print(f"[VKR] PyBullet shutdown warning: {exc}")

    print(f"[VKR] success rate: {np.mean(successes):.2f} ({int(sum(successes))}/{len(successes)})")
    print(f"[VKR] Artifacts in {args.output}")


if __name__ == "__main__":
    main()
