from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from .base import Observation
from sim2real.utils.math import matrix_from_quat, quat_conjugate, quat_mul, quat_rotate_inverse_numpy


def _as_steps(name: str, values: Sequence[int]) -> list[int]:
    steps = [int(step) for step in values]
    if not steps:
        raise ValueError(f"{name} must contain at least one step")
    if min(steps) < 0 and name != "future_steps":
        raise ValueError(f"{name} history steps must be non-negative: {steps}")
    return steps


def _clamp_motion_indices(base: int, steps: np.ndarray, length: int) -> np.ndarray:
    return np.clip(base + steps, 0, max(0, int(length) - 1)).astype(np.int64)


class _HistoryBuffer:
    def __init__(self, steps: Sequence[int], dim: int):
        self.steps = _as_steps("history_steps", steps)
        self.buffer = np.zeros((max(self.steps) + 1, int(dim)), dtype=np.float32)

    def reset(self) -> None:
        self.buffer[:] = 0.0

    def append(self, value: np.ndarray) -> None:
        self.buffer = np.roll(self.buffer, 1, axis=0)
        self.buffer[0] = np.asarray(value, dtype=np.float32).reshape(-1)

    def flat(self) -> np.ndarray:
        return self.buffer[self.steps].reshape(-1)


class gmt_tracking_input(Observation):
    """Single-input GMT tracking observation.

    This mirrors the GMT deployment runtime observation order while keeping all
    future/history step lists configurable from the policy yaml.
    """

    def __init__(
        self,
        future_steps: Sequence[int],
        root_angvel_history_steps: Sequence[int],
        projected_gravity_history_steps: Sequence[int],
        joint_pos_history_steps: Sequence[int],
        joint_vel_history_steps: Sequence[int],
        prev_action_steps: int,
        boot_indicator_max: int = 25,
        root_body_name: str = "pelvis",
        joint_names: Sequence[str] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.future_steps = np.asarray(_as_steps("future_steps", future_steps), dtype=np.int64)
        if int(self.future_steps[0]) != 0:
            raise ValueError(f"future_steps[0] must be 0 for GMT tracking input, got {self.future_steps.tolist()}")

        self.root_body_name = str(root_body_name)
        self.joint_names = list(joint_names) if joint_names is not None else list(self.env.policy_joint_names)
        if len(self.joint_names) != int(self.env.num_actions):
            raise ValueError(
                "gmt_tracking_input joint_names must match policy action dim: "
                f"{len(self.joint_names)} != {self.env.num_actions}"
            )

        self.boot_indicator_max = int(boot_indicator_max)
        if self.boot_indicator_max <= 0:
            raise ValueError(f"boot_indicator_max must be positive, got {self.boot_indicator_max}")
        self.boot_value = 0

        self.root_angvel_history = _HistoryBuffer(root_angvel_history_steps, 3)
        self.projected_gravity_history = _HistoryBuffer(projected_gravity_history_steps, 3)
        self.joint_pos_history = _HistoryBuffer(joint_pos_history_steps, len(self.joint_names))
        self.joint_vel_history = _HistoryBuffer(joint_vel_history_steps, len(self.joint_names))

        self.prev_action_steps = int(prev_action_steps)
        if self.prev_action_steps <= 0:
            raise ValueError(f"prev_action_steps must be positive, got {self.prev_action_steps}")
        self.prev_actions = np.zeros((self.prev_action_steps, int(self.env.num_actions)), dtype=np.float32)

        self._cached_motion_layout: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._joint_indices: list[int] = []
        self._root_body_idx = -1
        self._obs = np.zeros((1, self.size), dtype=np.float32)

    @property
    def size(self) -> int:
        n_fut = int(self.future_steps.size)
        n_joints = len(self.joint_names)
        return (
            1
            + (n_fut - 1) * 3
            + n_fut * 6
            + n_fut * n_joints * 2
            + n_fut
            + n_fut * 3
            + len(self.root_angvel_history.steps) * 3
            + len(self.projected_gravity_history.steps) * 3
            + len(self.joint_pos_history.steps) * n_joints
            + len(self.joint_vel_history.steps) * n_joints
            + self.prev_action_steps * int(self.env.num_actions)
        )

    def reset(self) -> None:
        self.boot_value = self.boot_indicator_max
        self.root_angvel_history.reset()
        self.projected_gravity_history.reset()
        self.joint_pos_history.reset()
        self.joint_vel_history.reset()
        self.prev_actions[:] = 0.0
        self._refresh_motion_indices()

    def _refresh_motion_indices(self) -> None:
        joint_names = tuple(self.state_processor.motion_joint_names)
        body_names = tuple(self.state_processor.motion_body_names)
        layout = (joint_names, body_names)
        if self._cached_motion_layout == layout:
            return

        missing_joints = [name for name in self.joint_names if name not in joint_names]
        if missing_joints:
            raise ValueError(f"GMT motion is missing joints: {missing_joints}")
        if self.root_body_name not in body_names:
            raise ValueError(f"GMT motion is missing root body '{self.root_body_name}'")

        self._joint_indices = [joint_names.index(name) for name in self.joint_names]
        self._root_body_idx = body_names.index(self.root_body_name)
        self._cached_motion_layout = layout

    def _motion_reference(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._refresh_motion_indices()
        data = self.state_processor.motion_dataset.get_slice(
            self.state_processor.motion_ids,
            self.state_processor.motion_t,
            self.future_steps,
        )
        ref_joint_pos = data.joint_pos[0][:, self._joint_indices].astype(np.float32, copy=False)
        ref_root_pos = data.body_pos_w[0, :, self._root_body_idx].astype(np.float32, copy=False)
        ref_root_quat = data.body_quat_w[0, :, self._root_body_idx].astype(np.float32, copy=False)
        return ref_joint_pos, ref_root_pos, ref_root_quat

    def _tracking_command(self, ref_root_pos: np.ndarray, ref_root_quat: np.ndarray) -> np.ndarray:
        pos_diff_w = ref_root_pos[1:] - ref_root_pos[0:1]
        if pos_diff_w.shape[0] > 0:
            root0 = np.broadcast_to(ref_root_quat[0], (pos_diff_w.shape[0], 4))
            pos_diff_b = quat_rotate_inverse_numpy(root0, pos_diff_w)
        else:
            pos_diff_b = np.zeros((0, 3), dtype=np.float32)

        robot_root_quat = np.broadcast_to(
            self.state_processor.root_quat_w.reshape(1, 4),
            ref_root_quat.shape,
        )
        rel_quat = quat_mul(quat_conjugate(robot_root_quat), ref_root_quat)
        rel_rot = matrix_from_quat(rel_quat)
        rot6d = rel_rot[:, :, :2].transpose(0, 2, 1).reshape(-1)
        return np.concatenate([pos_diff_b.reshape(-1), rot6d], axis=0).astype(np.float32)

    def _target_joint_pos(self, ref_joint_pos: np.ndarray) -> np.ndarray:
        cur_joint_pos = self.state_processor.joint_pos[self._joint_indices].astype(np.float32)
        joint_delta = ref_joint_pos - cur_joint_pos.reshape(1, -1)
        return np.concatenate([ref_joint_pos.reshape(-1), joint_delta.reshape(-1)], axis=0).astype(np.float32)

    def _target_root_z(self, ref_root_pos: np.ndarray) -> np.ndarray:
        return ref_root_pos[:, 2].astype(np.float32, copy=False)

    def _target_projected_gravity(self, ref_root_quat: np.ndarray) -> np.ndarray:
        gravity_w = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (ref_root_quat.shape[0], 3))
        return quat_rotate_inverse_numpy(ref_root_quat, gravity_w).reshape(-1).astype(np.float32)

    def update(self, data: Dict[str, Any]) -> None:
        self.boot_value = max(self.boot_value - 1, 0)

        ref_joint_pos, ref_root_pos, ref_root_quat = self._motion_reference()

        self.root_angvel_history.append(self.state_processor.root_ang_vel_b)
        gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float32).reshape(1, 3)
        gravity_b = quat_rotate_inverse_numpy(self.state_processor.root_quat_w.reshape(1, 4), gravity_w)[0]
        gravity_b /= np.linalg.norm(gravity_b) + 1e-8
        self.projected_gravity_history.append(gravity_b)
        self.joint_pos_history.append(self.state_processor.joint_pos[self._joint_indices])
        self.joint_vel_history.append(self.state_processor.joint_vel[self._joint_indices])

        self.prev_actions = np.roll(self.prev_actions, 1, axis=0)
        self.prev_actions[0] = np.asarray(data["action"], dtype=np.float32).reshape(-1)

        values = [
            np.array([self.boot_value / self.boot_indicator_max], dtype=np.float32),
            self._tracking_command(ref_root_pos, ref_root_quat),
            self._target_joint_pos(ref_joint_pos),
            self._target_root_z(ref_root_pos),
            self._target_projected_gravity(ref_root_quat),
            self.root_angvel_history.flat(),
            self.projected_gravity_history.flat(),
            self.joint_pos_history.flat(),
            self.joint_vel_history.flat(),
            self.prev_actions.reshape(-1),
        ]
        obs = np.concatenate(values, axis=0).astype(np.float32)
        if obs.size != self.size:
            raise RuntimeError(f"GMT observation size mismatch: got {obs.size}, expected {self.size}")
        self._obs[0, :] = obs

    def compute(self) -> np.ndarray:
        return self._obs
