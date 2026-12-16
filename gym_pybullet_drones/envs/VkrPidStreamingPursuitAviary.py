"""PID-guided streaming pursuit environments.

In these environments the learned policy does not output raw motor RPMs.  It
outputs a small, normalized velocity command and a yaw-rate command.  A DSLPID
controller converts that command into RPMs internally.  This is the simplified
training stage: PPO learns *where to go*, while the PID controller learns (well,
implements) *how to fly there*.

The action space is deliberately kept at 4 dimensions, so it is compatible with
the existing RPM training/playback scripts and the kinematic observation has the
same size as the RPM variant.
"""

import numpy as np

from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.envs.VkrStreamingPursuitAviary import VkrStreamingPursuitAviary
from gym_pybullet_drones.envs.VkrVisionPursuitAviary import VkrVisionPursuitAviary
from gym_pybullet_drones.envs.VkrPerceptionPursuitAviary import VkrPerceptionPursuitAviary
from gym_pybullet_drones.utils.enums import ActionType


class VkrPidGuidedMixin:
    """Convert normalized high-level actions into RPMs using DSLPIDControl.

    The parent environment must be created with ``ActionType.VEL`` so that
    BaseRLAviary creates the internal DSLPID controller and the action buffer
    keeps four entries.  The custom pre-processing below replaces the stock
    (very slow) velocity controller with tunable PID velocity targets.
    """

    def __init__(self, *args, **kwargs):
        self.PID_VX_LIMIT = float(kwargs.pop("pid_vx_limit", 2.4))
        self.PID_VY_LIMIT = float(kwargs.pop("pid_vy_limit", 1.0))
        self.PID_VZ_LIMIT = float(kwargs.pop("pid_vz_limit", 0.8))
        self.PID_YAW_RATE_LIMIT = float(kwargs.pop("pid_yaw_rate_limit", 0.5))
        self.PID_BODY_FRAME = bool(kwargs.pop("pid_body_frame", True))
        self.PID_MAX_ACCEL = float(kwargs.pop("pid_max_accel", 6.0))
        self._pid_target_vel = np.zeros((1, 3), dtype=float)
        kwargs["act"] = ActionType.VEL
        super().__init__(*args, **kwargs)

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        # Clear PID internal state (integral terms and previous attitude) at
        # the beginning of each episode.
        self._pid_target_vel = np.zeros((self.NUM_DRONES, 3), dtype=float)
        for ctrl in getattr(self, "ctrl", []):
            ctrl.reset()
        return result

    def _preprocessAction(self, action):
        self.action_buffer.append(action)
        action = np.asarray(action, dtype=float).reshape(self.NUM_DRONES, 4)
        rpm = np.zeros((self.NUM_DRONES, 4), dtype=np.float64)
        dt = float(self.CTRL_TIMESTEP)

        for k in range(self.NUM_DRONES):
            state = self._getDroneStateVector(k)
            pos = np.asarray(state[0:3], dtype=float)
            quat = np.asarray(state[3:7], dtype=float)
            vel = np.asarray(state[10:13], dtype=float)
            ang_vel = np.asarray(state[13:16], dtype=float)
            yaw = float(state[9])

            a = np.clip(action[k], -1.0, 1.0)
            body_vel = np.array([
                a[0] * self.PID_VX_LIMIT,
                a[1] * self.PID_VY_LIMIT,
                a[2] * self.PID_VZ_LIMIT,
            ], dtype=float)
            if self.PID_BODY_FRAME:
                c, s = np.cos(yaw), np.sin(yaw)
                rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                target_vel = rz @ body_vel
            else:
                target_vel = body_vel

            yaw_rate = float(a[3]) * self.PID_YAW_RATE_LIMIT
            target_yaw = float(np.arctan2(np.sin(yaw + yaw_rate * dt), np.cos(yaw + yaw_rate * dt)))

            # Limit the acceleration of the PID velocity setpoint.  Without
            # this, a saturated action produces an abrupt pitch command and
            # trips the attitude failure condition.
            delta = target_vel - self._pid_target_vel[k]
            max_delta = self.PID_MAX_ACCEL * dt
            norm = float(np.linalg.norm(delta))
            if norm > max_delta and norm > 1e-9:
                delta = delta * (max_delta / norm)
            target_vel = self._pid_target_vel[k] + delta
            self._pid_target_vel[k] = target_vel

            rpm_k, _, _ = self.ctrl[k].computeControl(
                control_timestep=dt,
                cur_pos=pos,
                cur_quat=quat,
                cur_vel=vel,
                cur_ang_vel=ang_vel,
                target_pos=pos,
                target_rpy=np.array([0.0, 0.0, target_yaw]),
                target_vel=target_vel,
                target_rpy_rates=np.array([0.0, 0.0, yaw_rate]),
            )
            rpm[k, :] = np.asarray(rpm_k, dtype=float).reshape(4)

        return np.clip(rpm, 0.0, self.MAX_RPM)


class VkrPidStreamingPursuitAviary(VkrPidGuidedMixin, VkrStreamingPursuitAviary):
    """Privileged PID-guided pursuit environment (93-dim KIN observation)."""


class VkrPidPerceptionPursuitAviary(VkrPidGuidedMixin, VkrPerceptionPursuitAviary):
    """Camera-perception PID-guided pursuit environment (34-dim observation)."""


class VkrPidVisionPursuitAviary(VkrPidGuidedMixin, VkrVisionPursuitAviary):
    """End-to-end RGB PID-guided pursuit environment (Dict observation)."""


class VkrPidPerceptionPursuitAviary(VkrPidGuidedMixin, VkrPerceptionPursuitAviary):
    """Hybrid CV+RL PID-guided pursuit: detects red target, holds distance/FOV."""
