"""Teacher -> student distillation for the streaming pursuit task.

Commands:
    collect  - collect (image, state, action) shards from a teacher policy
    bc       - train a behavioural-cloning student
    dagger   - one DAgger iteration using a teacher-labelled student rollout
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from stable_baselines3 import PPO

from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.envs.VkrVisionPursuitAviary import VkrVisionPursuitAviary
from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import (
    VkrPidStreamingPursuitAviary,
    VkrPidVisionPursuitAviary,
)
from gym_pybullet_drones.utils.enums import DroneModel


REPO_ROOT = Path(__file__).resolve().parents[2]


def make_envs(seed, target_speed=1.1, control="rpm"):
    teacher_cls = VkrPidStreamingPursuitAviary if control == "pid" else VkrStreamingPursuitAviary
    vision_cls = VkrPidVisionPursuitAviary if control == "pid" else VkrVisionPursuitAviary
    teacher_env = teacher_cls(
        gui=False, record=False, randomize=False, target_speed=target_speed,
    )
    vision_env = vision_cls(
        gui=False, record=False, randomize=False, target_speed=target_speed,
    )
    teacher_env.reset(seed=seed)
    vision_env.reset(seed=seed)
    return teacher_env, vision_env


class StudentNet(nn.Module):
    def __init__(self, img_shape=(3, 96, 128), state_dim=15, action_dim=4):
        super().__init__()
        c, h, w = img_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            conv_out = self.conv(dummy).flatten(1).shape[1]
        self.fc_img = nn.Linear(conv_out, 256)
        self.fc_state = nn.Linear(state_dim, 64)
        self.head = nn.Sequential(
            nn.Linear(256 + 64, 256), nn.ReLU(),
            nn.Linear(256, action_dim), nn.Tanh(),
        )

    def forward(self, image, state):
        x = self.conv(image).flatten(1)
        x = F.relu(self.fc_img(x))
        s = F.relu(self.fc_state(state))
        return self.head(torch.cat([x, s], dim=1))


def cmd_collect(args):
    teacher = PPO.load(args.teacher, device="cpu")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_size = args.shard_size
    images, states, actions = [], [], []
    shard_idx = 0
    total = 0
    seed = args.seed
    ep = 0
    teacher_env, vision_env = make_envs(seed + ep, args.target_speed, getattr(args, "control", "rpm"))
    obs_t, _ = teacher_env.reset(seed=seed + ep)
    obs_v, _ = vision_env.reset(seed=seed + ep)
    while total < args.steps:
        action, _ = teacher.predict(obs_t, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(4)
        # store transition from current observations
        images.append(np.asarray(obs_v["image"], dtype=np.uint8))
        states.append(np.asarray(obs_v["state"], dtype=np.float32))
        actions.append(action)
        # step both environments with the same action
        obs_t, _, term_t, trunc_t, _ = teacher_env.step(action.reshape(1, 4))
        obs_v, _, term_v, trunc_v, _ = vision_env.step(action.reshape(1, 4))
        total += 1
        if term_t or trunc_t or term_v or trunc_v:
            ep += 1
            teacher_env.close()
            vision_env.close()
            teacher_env, vision_env = make_envs(seed + ep, args.target_speed, getattr(args, "control", "rpm"))
            obs_t, _ = teacher_env.reset(seed=seed + ep)
            obs_v, _ = vision_env.reset(seed=seed + ep)
        if len(images) >= shard_size:
            shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
            np.savez_compressed(
                shard_path,
                images=np.stack(images),
                states=np.stack(states),
                actions=np.stack(actions),
            )
            print(f"[DISTILL] saved {shard_path} ({len(images)} samples)")
            images, states, actions = [], [], []
            shard_idx += 1
    if images:
        shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
        np.savez_compressed(
            shard_path,
            images=np.stack(images),
            states=np.stack(states),
            actions=np.stack(actions),
        )
        print(f"[DISTILL] saved {shard_path} ({len(images)} samples)")
    print(f"[DISTILL] collected {total} samples")


def load_dataset(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if not files:
        raise FileNotFoundError(f"no shards in {data_dir}")
    imgs, sts, acts = [], [], []
    for f in files:
        d = np.load(f)
        imgs.append(d["images"])
        sts.append(d["states"])
        acts.append(d["actions"])
    images = np.concatenate(imgs, axis=0).astype(np.float32) / 255.0
    states = np.concatenate(sts, axis=0).astype(np.float32)
    actions = np.concatenate(acts, axis=0).astype(np.float32)
    return images, states, actions


def cmd_bc(args):
    images, states, actions = load_dataset(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = StudentNet(img_shape=tuple(images.shape[1:]), state_dim=states.shape[1], action_dim=actions.shape[1])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ds = TensorDataset(
        torch.from_numpy(images).to(device),
        torch.from_numpy(states).to(device),
        torch.from_numpy(actions).to(device),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    for epoch in range(args.epochs):
        total_loss = 0.0
        for img, st, act in loader:
            pred = model(img, st)
            loss = F.mse_loss(pred, act)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * img.size(0)
        print(f"[BC] epoch {epoch + 1}/{args.epochs} mse={total_loss / len(ds):.6f}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "img_shape": list(images.shape[1:]),
                "state_dim": int(states.shape[1]), "action_dim": int(actions.shape[1])},
               out)
    print(f"[BC] saved {out}")


def cmd_dagger(args):
    # Collect new labelled data using the current student policy, then merge.
    images, states, actions = [], [], []
    student = StudentNet(img_shape=(3, 96, 128), state_dim=15, action_dim=4)
    ckpt = torch.load(args.student, map_location="cpu")
    student.load_state_dict(ckpt["state_dict"])
    student.eval()
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    student.to(device)

    teacher = PPO.load(args.teacher, device="cpu")
    seed = args.seed
    ep = 0
    teacher_env, vision_env = make_envs(seed + ep, args.target_speed, getattr(args, "control", "rpm"))
    obs_t, _ = teacher_env.reset(seed=seed + ep)
    obs_v, _ = vision_env.reset(seed=seed + ep)
    total = 0
    while total < args.steps:
        with torch.no_grad():
            img = torch.from_numpy(obs_v["image"]).unsqueeze(0).float() / 255.0
            st = torch.from_numpy(obs_v["state"]).unsqueeze(0).float()
            student_action = student(img.to(device), st.to(device)).cpu().numpy().reshape(4)
        teacher_action, _ = teacher.predict(obs_t, deterministic=True)
        teacher_action = np.asarray(teacher_action, dtype=np.float32).reshape(4)
        # execute student action in the environment, label with teacher action
        images.append(np.asarray(obs_v["image"], dtype=np.uint8))
        states.append(np.asarray(obs_v["state"], dtype=np.float32))
        actions.append(teacher_action)
        obs_t, _, term_t, trunc_t, _ = teacher_env.step(student_action.reshape(1, 4))
        obs_v, _, term_v, trunc_v, _ = vision_env.step(student_action.reshape(1, 4))
        total += 1
        if term_t or trunc_t or term_v or trunc_v:
            ep += 1
            teacher_env.close()
            vision_env.close()
            teacher_env, vision_env = make_envs(seed + ep, args.target_speed, getattr(args, "control", "rpm"))
            obs_t, _ = teacher_env.reset(seed=seed + ep)
            obs_v, _ = vision_env.reset(seed=seed + ep)
    teacher_env.close()
    vision_env.close()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "dagger_shard.npz",
        images=np.stack(images),
        states=np.stack(states),
        actions=np.stack(actions),
    )
    print(f"[DAGGER] collected {total} labelled samples in {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect")
    p.add_argument("--teacher", required=True)
    p.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=10000)
    p.add_argument("--target-speed", type=float, default=1.1)

    p = sub.add_parser("bc")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    p = sub.add_parser("dagger")
    p.add_argument("--teacher", required=True)
    p.add_argument("--control", choices=["rpm", "pid"], default="rpm")
    p.add_argument("--student", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-speed", type=float, default=1.1)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "collect":
        cmd_collect(args)
    elif args.command == "bc":
        cmd_bc(args)
    elif args.command == "dagger":
        cmd_dagger(args)


if __name__ == "__main__":
    main()