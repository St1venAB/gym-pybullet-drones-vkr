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
from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.envs.VkrPidStreamingPursuitAviary import (
    VkrPidStreamingPursuitAviary,
    VkrPidVisionPursuitAviary,
    VkrPidPerceptionPursuitAviary,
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


class PerceptionStudentNet(nn.Module):
    """MLP that maps the compact CV observation to the teacher's 4-D action."""

    def __init__(self, obs_dim=37, action_dim=4, hidden=(256, 256)):
        super().__init__()
        layers = []
        prev = obs_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers += [nn.Linear(prev, action_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)


class PerceptionStudent:
    """Minimal SB3-like ``predict`` wrapper for use in vkr_play_stream."""

    def __init__(self, path, device="cpu"):
        ckpt = torch.load(path, map_location="cpu")
        self.net = PerceptionStudentNet(
            obs_dim=int(ckpt.get("obs_dim", 37)),
            action_dim=int(ckpt.get("action_dim", 4)),
            hidden=tuple(ckpt.get("hidden", (256, 256))),
        )
        self.net.load_state_dict(ckpt["state_dict"])
        self.device = torch.device(device)
        self.net.to(self.device)
        self.net.eval()

    def predict(self, obs, deterministic=True):
        x = torch.asarray(np.asarray(obs, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            action = self.net(x).cpu().numpy()
        return action, None


def perception_scene_kwargs(args):
    """Common scene parameters for paired teacher/student environments."""
    return dict(
        gui=False, record=False, randomize=False,
        target_speed=args.target_speed,
        maneuver_scale=getattr(args, "maneuver_scale", 1.0),
        speed_variation=getattr(args, "speed_variation", 0.20),
        reverse_prob=getattr(args, "reverse_prob", 0.35),
        lateral_gap_half=getattr(args, "lateral_gap_half", 0.60),
        slalom_gap_half=getattr(args, "slalom_gap_half", 0.65),
        vertical_gap_half=getattr(args, "vertical_gap_half", 0.42),
        vertical_gap_offset=getattr(args, "vertical_gap_offset", 0.65),
        portal_radius=getattr(args, "portal_radius", 0.50),
        portal_offset_y=getattr(args, "portal_offset_y", 1.20),
        portal_offset_z=getattr(args, "portal_offset_z", 0.60),
        episode_len_sec=getattr(args, "episode_len_sec", 8.0),
    )


def make_perception_envs(seed, kwargs, control="pid", target_distance_ref=2.5):
    if control == "pid":
        teacher_cls = VkrPidStreamingPursuitAviary
        student_cls = VkrPidPerceptionPursuitAviary
    else:
        teacher_cls = VkrStreamingPursuitAviary
        student_cls = VkrPerceptionPursuitAviary
    teacher_env = teacher_cls(**dict(kwargs))
    student_env = student_cls(**dict(kwargs, target_distance_ref=target_distance_ref))
    teacher_env.reset(seed=seed)
    student_env.reset(seed=seed)
    return teacher_env, student_env


def cmd_collect_perception(args):
    teacher = PPO.load(args.teacher, device="cpu")
    kwargs = perception_scene_kwargs(args)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_size = args.shard_size
    obs_buf, act_buf = [], []
    shard_idx = 0
    total = 0
    seed = args.seed
    ep = 0
    teacher_env, student_env = make_perception_envs(
        seed + ep, kwargs, args.control,
        target_distance_ref=getattr(args, "target_distance_ref", 2.5))
    obs_t, _ = teacher_env.reset(seed=seed + ep)
    obs_s, _ = student_env.reset(seed=seed + ep)
    while total < args.steps:
        action, _ = teacher.predict(obs_t, deterministic=True)
        action = np.asarray(action, dtype=np.float32).reshape(4)
        obs_buf.append(np.asarray(obs_s, dtype=np.float32).reshape(-1))
        act_buf.append(action)
        obs_t, _, term_t, trunc_t, _ = teacher_env.step(action.reshape(1, 4))
        obs_s, _, term_s, trunc_s, _ = student_env.step(action.reshape(1, 4))
        total += 1
        if term_t or trunc_t or term_s or trunc_s:
            ep += 1
            teacher_env.close()
            student_env.close()
            teacher_env, student_env = make_perception_envs(
        seed + ep, kwargs, args.control,
        target_distance_ref=getattr(args, "target_distance_ref", 2.5))
            obs_t, _ = teacher_env.reset(seed=seed + ep)
            obs_s, _ = student_env.reset(seed=seed + ep)
        if len(obs_buf) >= shard_size:
            path = out_dir / f"shard_{shard_idx:04d}.npz"
            np.savez_compressed(path, obs=np.stack(obs_buf), actions=np.stack(act_buf))
            print(f"[DISTILL-P] saved {path} ({len(obs_buf)} samples)")
            obs_buf, act_buf = [], []
            shard_idx += 1
    if obs_buf:
        path = out_dir / f"shard_{shard_idx:04d}.npz"
        np.savez_compressed(path, obs=np.stack(obs_buf), actions=np.stack(act_buf))
    teacher_env.close()
    student_env.close()
    print(f"[DISTILL-P] collected {total} samples")


def cmd_bc_perception(args):
    files = sorted(glob.glob(os.path.join(args.data, "shard_*.npz")))
    if not files:
        raise FileNotFoundError(f"no shards in {args.data}")
    obs = np.concatenate([np.load(f)["obs"] for f in files]).astype(np.float32)
    acts = np.concatenate([np.load(f)["actions"] for f in files]).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = PerceptionStudentNet(obs_dim=obs.shape[1], action_dim=acts.shape[1],
                                 hidden=tuple(args.hidden)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ds = TensorDataset(torch.from_numpy(obs).to(device), torch.from_numpy(acts).to(device))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    for epoch in range(args.epochs):
        total_loss = 0.0
        for x, y in loader:
            pred = model(x)
            loss = F.mse_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * x.size(0)
        print(f"[BC-P] epoch {epoch + 1}/{args.epochs} mse={total_loss / len(ds):.6f}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "obs_dim": int(obs.shape[1]),
        "action_dim": int(acts.shape[1]),
        "hidden": tuple(args.hidden),
    }, out)
    print(f"[BC-P] saved {out}")


def cmd_dagger_perception(args):
    ckpt = torch.load(args.student, map_location="cpu")
    student = PerceptionStudentNet(
        obs_dim=int(ckpt.get("obs_dim", 37)),
        action_dim=int(ckpt.get("action_dim", 4)),
        hidden=tuple(ckpt.get("hidden", (256, 256))),
    )
    student.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    student.to(device).eval()
    teacher = PPO.load(args.teacher, device="cpu")
    kwargs = perception_scene_kwargs(args)
    obs_buf, act_buf = [], []
    ep = 0
    total = 0
    teacher_env, student_env = make_perception_envs(args.seed + ep, kwargs, args.control,
                                                    target_distance_ref=getattr(args, "target_distance_ref", 2.5))
    obs_t, _ = teacher_env.reset(seed=args.seed + ep)
    obs_s, _ = student_env.reset(seed=args.seed + ep)
    while total < args.steps:
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs_s, dtype=np.float32).reshape(1, -1)).to(device)
            student_action = student(x).cpu().numpy().reshape(1, 4)
        teacher_action, _ = teacher.predict(obs_t, deterministic=True)
        teacher_action = np.asarray(teacher_action, dtype=np.float32).reshape(1, 4)
        obs_buf.append(np.asarray(obs_s, dtype=np.float32).reshape(-1))
        act_buf.append(teacher_action.reshape(4))
        obs_t, _, term_t, trunc_t, _ = teacher_env.step(student_action)
        obs_s, _, term_s, trunc_s, _ = student_env.step(student_action)
        total += 1
        if term_t or trunc_t or term_s or trunc_s:
            ep += 1
            teacher_env.close(); student_env.close()
            teacher_env, student_env = make_perception_envs(args.seed + ep, kwargs, args.control,
                                                            target_distance_ref=getattr(args, "target_distance_ref", 2.5))
            obs_t, _ = teacher_env.reset(seed=args.seed + ep)
            obs_s, _ = student_env.reset(seed=args.seed + ep)
    teacher_env.close(); student_env.close()
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "dagger_shard.npz", obs=np.stack(obs_buf), actions=np.stack(act_buf))
    print(f"[DAGGER-P] collected {total} labelled samples in {out_dir}")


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

    p = sub.add_parser("collect-perception",
                       help="collect (perception obs, teacher action) pairs")
    p.add_argument("--teacher", required=True)
    p.add_argument("--control", choices=["rpm", "pid"], default="pid")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=10000)
    p.add_argument("--target-speed", type=float, default=1.1)
    p.add_argument("--maneuver-scale", type=float, default=1.0)
    p.add_argument("--speed-variation", type=float, default=0.20)
    p.add_argument("--reverse-prob", type=float, default=0.35)
    p.add_argument("--lateral-gap-half", type=float, default=0.60)
    p.add_argument("--slalom-gap-half", type=float, default=0.65)
    p.add_argument("--vertical-gap-half", type=float, default=0.42)
    p.add_argument("--vertical-gap-offset", type=float, default=0.65)
    p.add_argument("--portal-radius", type=float, default=0.50)
    p.add_argument("--portal-offset-y", type=float, default=1.20)
    p.add_argument("--portal-offset-z", type=float, default=0.90)
    p.add_argument("--episode-len-sec", type=float, default=8.0)
    p.add_argument("--target-distance-ref", type=float, default=2.5)

    p = sub.add_parser("bc-perception", help="behavior cloning for the CV student")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, nargs=2, default=[256, 256])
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
    elif args.command == "collect-perception":
        cmd_collect_perception(args)
    elif args.command == "bc-perception":
        cmd_bc_perception(args)
    elif args.command == "dagger-perception":
        cmd_dagger_perception(args)


if __name__ == "__main__":
    main()

