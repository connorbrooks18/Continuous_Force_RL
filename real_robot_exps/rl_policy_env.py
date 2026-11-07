"""Gym-like real-robot controller for the skrl VIC-harvest policy.

Runs a checkpoint trained in ``apple_pick_sim`` (branch ``feature/rl-skrl-ppo``,
``apple_pick_gym.rl.models.LstmGaussianActor``) on the real Franka FR3 arm through
this repo's existing ``hybrid_controller``/``pro_robot_interface`` stack.

Only [D17] tool-frame checkpoints (v2 / v2b onwards) load: the actor observes start-relative
quantities in the current TCP (= Franka EE) frame, commands its pose delta in that frame, and
its per-axis stiffness acts along the TCP axes (``ControlTargets.gain_frame="ee"``). World-frame
checkpoints (D1-D16, e.g. d8b) are refused by :func:`load_actor_checkpoint`.

[D17m] checkpoints (v2c onwards) also carry a no-advance wall (``action_bounds.max_advance_m``):
the VIC target may not pass the plane through the grasp TCP normal to its +z (into the apple and
the tree) by more than that. The wall comes from the checkpoint's ``meta.json`` like every other
bound, so a wall-trained policy always runs with its wall and a v2b checkpoint runs without one.

Deliberately does **not** import ``apple_pick_gym``/``apple_pick_sim``/``skrl``: the
sim repo's action/obs helper modules transitively import ``warp``/``newton`` (via
``apple_pick_sim.robot.fr3_robot.controllers.batched_action_twists``) even though the
handful of functions we need are pure-tensor math with no simulator dependency, and
this repo's Python environment has neither those GPU packages nor skrl installed.
Everything below is a from-scratch, pure-torch re-implementation of that math, each
piece commented with its exact training-side source so a future change there is easy
to notice and resync. Checkpoint loading also needs no skrl import: skrl's
``Agent.save()`` writes a plain ``{module_name: state_dict()}`` dict of tensors (see
``skrl/agents/torch/base.py::save`` / ``_get_internal_value``), so ``torch.load`` alone
is sufficient.

Usage (smoke test, no field_session needed -- use ``--mock`` before ever touching a
real arm)::

    python -m real_robot_exps.rl_policy_env --checkpoint <ckpt_dir> --steps 200 --mock
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import select
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import yaml

from real_robot_exps.apple_pullto_static import build_position_targets, load_gains_from_config
from real_robot_exps.hybrid_controller import (
    ControlTargets,
    axis_angle_from_quat,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    rotate_wxyz,
)
from real_robot_exps.pro_robot_interface import FrankaInterface, SafetyViolation, StateSnapshot

_ACTION_DIM = 13
_VIC_POSE_ACTION_DIM = 19
_OBS_DIM = 40
# [name, start, width] rows exactly as rl/checkpoint.py records them in meta.json -- the [D17]
# tool-frame actor layout (harvest_obs._ACTOR_TOOL_FIELDS + last_action).
_ACTOR_LAYOUT = [
    ["d_pos_tool", 0, 3],
    ["d_rot_tool", 3, 3],
    ["gravity_tool", 6, 3],
    ["twist_tool", 9, 6],
    ["ft_tool", 15, 6],
    ["target_offset_tool", 21, 6],
    ["last_action", 27, 13],
]
_N_PROPRIO = 27  # obs dims before last_action: the ones a start pose can put out of distribution
_PROPRIO_NAMES = (
    ["d_pos.x", "d_pos.y", "d_pos.z", "d_rot.x", "d_rot.y", "d_rot.z", "gravity.x", "gravity.y", "gravity.z"]
    + ["twist.vx", "twist.vy", "twist.vz", "twist.wx", "twist.wy", "twist.wz"]
    + ["ft.Fx", "ft.Fy", "ft.Fz", "ft.Tx", "ft.Ty", "ft.Tz"]
    + ["tgt_off.x", "tgt_off.y", "tgt_off.z", "tgt_off.rx", "tgt_off.ry", "tgt_off.rz"]
)


# ============================================================================
# Action bounds + post-processing.
# Ported from apple_pick_sim/.claude/worktrees/rl-skrl-ppo/apple_pick_gym/
#   batched_envs/harvest_action.py and rl/action_scaling.py.
# Unbatched (N=1) versions of the sim's (N, D) tensor math.
# ============================================================================


@dataclasses.dataclass(frozen=True)
class HarvestActionBounds:
    """Mirrors ``apple_pick_gym.batched_envs.harvest_action.HarvestActionBounds``.

    Always build via :meth:`from_meta` so values match whatever a given checkpoint
    was actually trained with -- do not hardcode these.
    """

    linear_delta_m: float
    angular_delta_rad: float
    k_lin_min: float
    k_lin_max: float
    k_ang_min: float
    k_ang_max: float
    zeta_min: float
    zeta_max: float
    max_target_pos_offset_m: float | None = None
    max_target_rot_offset_rad: float | None = None
    # [D17m] no-advance wall along the reset grip axis (see clamp_target_advance); None = off (v2b)
    max_advance_m: float | None = None
    # cap on the commanded linear spring force |K_lin * (target - tcp)| (see clamp_commanded_force);
    # None = off (checkpoints before v2d)
    max_commanded_force_n: float | None = None

    def __post_init__(self) -> None:
        if self.max_advance_m is not None and not self.max_advance_m >= 0.0:
            raise ValueError(f"max_advance_m must be >= 0 or None, got {self.max_advance_m}")

    @classmethod
    def from_meta(cls, meta: dict) -> "HarvestActionBounds":
        return cls(**meta["action_bounds"])


def derive_critical_damping(stiffness: torch.Tensor, zeta: torch.Tensor | float) -> torch.Tensor:
    """``D = 2*zeta*sqrt(K)``. See ``harvest_action.derive_critical_damping``."""
    if isinstance(zeta, torch.Tensor):
        zeta_b = zeta.reshape(*([1] * stiffness.dim()))
    else:
        zeta_b = float(zeta)
    return 2.0 * zeta_b * torch.sqrt(torch.clamp(stiffness, min=0.0))


def _clip_norm(vec: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Norm-clamp a ``[D]`` vector to ``max_norm``.

    See ``batched_sim.../batched_action_twists.py::clip_action_tensor`` -- re-implemented
    here to avoid that module's unconditional ``import warp``.
    """
    norm = torch.linalg.norm(vec)
    if norm > max_norm and norm > 0:
        return vec * (max_norm / norm)
    return vec


@dataclasses.dataclass
class SplitHarvestAction:
    delta: torch.Tensor  # [6]: dp(3), drot(3)
    linear_k: torch.Tensor  # [3]
    angular_k: torch.Tensor  # [3]
    zeta: torch.Tensor  # scalar tensor


def split_harvest_action(action: torch.Tensor, bounds: HarvestActionBounds) -> SplitHarvestAction:
    """See ``harvest_action.split_harvest_action``. ``action`` is ``[13]``, already in
    env units (post :meth:`HarvestActionScaler.to_env`)."""
    if action.shape != (_ACTION_DIM,):
        raise ValueError(f"expected action shape ({_ACTION_DIM},), got {tuple(action.shape)}")
    dp = _clip_norm(action[0:3], bounds.linear_delta_m)
    drot = _clip_norm(action[3:6], bounds.angular_delta_rad)
    delta = torch.cat([dp, drot])
    linear_k = torch.clamp(action[6:9], min=bounds.k_lin_min, max=bounds.k_lin_max)
    angular_k = torch.clamp(action[9:12], min=bounds.k_ang_min, max=bounds.k_ang_max)
    zeta = torch.clamp(action[12], min=bounds.zeta_min, max=bounds.zeta_max)
    return SplitHarvestAction(delta=delta, linear_k=linear_k, angular_k=angular_k, zeta=zeta)


class HarvestActionScaler:
    """Maps the policy's ``[-1, 1]^13`` box to env units. See ``rl/action_scaling.py``."""

    def __init__(self, bounds: HarvestActionBounds) -> None:
        b = bounds
        self._delta_scale = torch.tensor([b.linear_delta_m] * 3 + [b.angular_delta_rad] * 3)
        self._log_k_lo = torch.tensor([math.log(b.k_lin_min)] * 3 + [math.log(b.k_ang_min)] * 3)
        self._log_k_hi = torch.tensor([math.log(b.k_lin_max)] * 3 + [math.log(b.k_ang_max)] * 3)
        self._zeta_lo = float(b.zeta_min)
        self._zeta_hi = float(b.zeta_max)

    def to_env(self, u: torch.Tensor) -> torch.Tensor:
        if u.shape != (_ACTION_DIM,):
            raise ValueError(f"expected action shape ({_ACTION_DIM},), got {tuple(u.shape)}")
        u = torch.clamp(u, -1.0, 1.0)
        delta = u[0:6] * self._delta_scale.to(u.dtype)
        lo, hi = self._log_k_lo.to(u.dtype), self._log_k_hi.to(u.dtype)
        k = torch.exp(lo + 0.5 * (u[6:12] + 1.0) * (hi - lo))
        zeta = self._zeta_lo + 0.5 * (u[12] + 1.0) * (self._zeta_hi - self._zeta_lo)
        return torch.cat([delta, k, zeta.reshape(1)])


def integrate_delta_pose(target: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """World-frame incremental rotation onto a ``[7]`` ``(pos, quat_wxyz)`` target.

    See ``harvest_action.integrate_delta_pose``. Built on this repo's existing
    ``hybrid_controller.quat_mul``/``quat_from_angle_axis`` (already wxyz, already
    field-tested) instead of re-deriving quaternion math from scratch.
    """
    pos, quat = target[0:3], target[3:7]
    dp, drot = delta[0:3], delta[3:6]
    pos_new = pos + dp
    angle = torch.linalg.norm(drot)
    if angle > 1e-12:
        delta_q = quat_from_angle_axis(angle, drot / angle)
    else:
        delta_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=target.dtype, device=target.device)
    quat_new = quat_mul(delta_q, quat)
    quat_new = quat_new / torch.linalg.norm(quat_new).clamp_min(1e-9)
    return torch.cat([pos_new, quat_new])


def tool_delta_to_world(delta: torch.Tensor, tcp_quat_wxyz: torch.Tensor) -> torch.Tensor:
    """[D17] Rotate a TCP-frame ``[6]`` ``(dp, drot)`` delta into the base frame. Norm-preserving, so
    the speed cap applied in TCP-frame units holds. See ``harvest_action.tool_delta_to_world``."""
    return torch.cat([rotate_wxyz(tcp_quat_wxyz, delta[0:3]), rotate_wxyz(tcp_quat_wxyz, delta[3:6])])


def _leash_or_cage(
    target: torch.Tensor,
    origin: torch.Tensor,
    *,
    max_pos_offset_m: float | None,
    max_rot_offset_rad: float | None,
) -> torch.Tensor:
    """Shared math for :func:`leash_target_pose` (checkpoint bounds) and
    :func:`cage_target_pose` (real-world backstop). See
    ``harvest_action.leash_target_pose``."""
    out = target.clone()
    if max_pos_offset_m is not None:
        offset = target[0:3] - origin[0:3]
        dist = torch.linalg.norm(offset)
        scale = min(float(max_pos_offset_m) / max(float(dist), 1e-12), 1.0)
        out[0:3] = origin[0:3] + offset * scale
    if max_rot_offset_rad is not None:
        q_origin = origin[3:7]
        rel = quat_mul(target[3:7], quat_conjugate(q_origin))
        aa = axis_angle_from_quat(rel)  # shortest-arc handled internally
        angle = torch.linalg.norm(aa)
        if angle > float(max_rot_offset_rad):
            axis = aa / angle.clamp_min(1e-12)
            angle_t = torch.as_tensor(float(max_rot_offset_rad), dtype=target.dtype, device=target.device)
            rel_new = quat_from_angle_axis(angle_t, axis)
            q_new = quat_mul(rel_new, q_origin)
            out[3:7] = q_new / torch.linalg.norm(q_new).clamp_min(1e-9)
    return out


def leash_target_pose(target: torch.Tensor, tcp: torch.Tensor, bounds: HarvestActionBounds) -> torch.Tensor:
    """Checkpoint-recorded leash (may be unbounded -- some checkpoints train with
    ``max_target_pos_offset_m=None``). See :func:`cage_target_pose` for the
    independent, always-on real-world backstop."""
    return _leash_or_cage(
        target, tcp,
        max_pos_offset_m=bounds.max_target_pos_offset_m,
        max_rot_offset_rad=bounds.max_target_rot_offset_rad,
    )


def grip_axis(tcp_quat_wxyz: torch.Tensor) -> torch.Tensor:
    """[D17m] The TCP's +z (grip / approach axis, into the apple) in the base frame, ``[3]``.
    See ``harvest_action.grip_axis`` (which takes the obs-convention xyzw quat)."""
    return rotate_wxyz(tcp_quat_wxyz, torch.tensor([0.0, 0.0, 1.0], dtype=tcp_quat_wxyz.dtype))


def clamp_target_advance(
    target: torch.Tensor, start_pos: torch.Tensor, axis: torch.Tensor, max_advance_m: float
) -> torch.Tensor:
    """[D17m] Keep the ``[7]`` target from advancing more than ``max_advance_m`` along ``axis``
    (the grip axis at reset, unit) past ``start_pos``: the excess is removed along ``axis``.
    Lateral motion, pulling back and the orientation are untouched. See
    ``harvest_action.clamp_target_advance``."""
    out = target.clone()
    s = torch.dot(target[0:3] - start_pos, axis)
    out[0:3] = target[0:3] - torch.clamp(s - float(max_advance_m), min=0.0) * axis
    return out


def clamp_commanded_force(
    target: torch.Tensor, tcp: torch.Tensor, linear_k: torch.Tensor, max_force_n: float
) -> torch.Tensor:
    """Keep the commanded linear spring force ``K_lin * (target - tcp)`` (K along the TCP axes)
    within ``max_force_n`` in norm, by pulling the target position toward the TCP. Orientation
    is untouched."""
    out = target.clone()
    offset = target[0:3] - tcp[0:3]
    offset_tool = rotate_wxyz(quat_conjugate(tcp[3:7]), offset)
    force = float(torch.linalg.norm(linear_k * offset_tool))
    if force > max_force_n and force > 0.0:
        out[0:3] = tcp[0:3] + offset * (max_force_n / force)
    return out


def cage_target_pose(
    target: torch.Tensor, origin: torch.Tensor, *, max_pos_offset_m: float, max_rot_offset_rad: float
) -> torch.Tensor:
    """Real-world-only hard backstop (no sim equivalent): re-leashes the target to a
    radius around the pose captured at ``reset()``, independent of whatever the
    checkpoint's own leash allows."""
    return _leash_or_cage(target, origin, max_pos_offset_m=max_pos_offset_m, max_rot_offset_rad=max_rot_offset_rad)


def pack_vic_pose_action(
    target: torch.Tensor, linear_k: torch.Tensor, angular_k: torch.Tensor, zeta: torch.Tensor
) -> torch.Tensor:
    """``[target(7), Kp(6), Kd(6)]``. See ``harvest_action.pack_vic_pose_action``."""
    kp = torch.cat([linear_k, angular_k])
    kd = derive_critical_damping(kp, zeta)
    out = torch.cat([target, kp, kd])
    assert out.shape == (_VIC_POSE_ACTION_DIM,)
    return out


# ============================================================================
# Actor network.
# Mirrors apple_pick_gym.rl.models.LstmGaussianActor / _RecurrentTower.
# Deterministic forward only (no sampling / log_std): eval always uses the clamped
# mean -- see rl/eval_vic_harvest.py::RecurrentPolicyRunner.act.
# ============================================================================

_LSTM_HIDDEN = 256
_PRE_MLP: tuple[int, ...] = (256,)
_POST_MLP: tuple[int, ...] = (256, 128)
_MEAN_BOUND = 1.5


def _mlp(in_dim: int, sizes: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    d = in_dim
    for h in sizes:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*layers), d


class _RecurrentTower(nn.Module):
    """Attribute names (``pre``/``lstm``/``post``) must match the training-side
    ``_RecurrentTower`` exactly so a checkpoint's ``policy`` state_dict loads by name."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.pre, d = _mlp(in_dim, _PRE_MLP)
        self.lstm = nn.LSTM(input_size=d, hidden_size=_LSTM_HIDDEN, num_layers=1, batch_first=True)
        self.post, self.out_dim = _mlp(_LSTM_HIDDEN, _POST_MLP)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.pre(x)
        out, (h, c) = self.lstm(feats.unsqueeze(1), (h, c))
        return self.post(out.squeeze(1)), h, c


class HarvestActorNet(nn.Module):
    """Deterministic-eval mirror of ``LstmGaussianActor``. Attribute names
    (``tower.pre``/``tower.lstm``/``tower.post``/``mean_head``) must match the
    training-side module exactly for :func:`load_actor_checkpoint`'s
    ``load_state_dict`` to line up."""

    def __init__(self, obs_dim: int = _OBS_DIM, action_dim: int = _ACTION_DIM) -> None:
        super().__init__()
        self.tower = _RecurrentTower(obs_dim)
        self.mean_head = nn.Linear(self.tower.out_dim, action_dim)

    def initial_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, 1, _LSTM_HIDDEN), torch.zeros(1, 1, _LSTM_HIDDEN)

    def forward(
        self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``obs``: ``[obs_dim]``, already normalized. Returns the bounded mean action
        ``[action_dim]`` (``1.5*tanh(raw/1.5)``) plus the updated LSTM state."""
        feats, h, c = self.tower(obs.unsqueeze(0), h, c)
        raw = self.mean_head(feats).squeeze(0)
        mean = _MEAN_BOUND * torch.tanh(raw / _MEAN_BOUND)
        return mean, h, c


def load_actor_checkpoint(
    checkpoint_dir: str | Path,
) -> tuple[HarvestActorNet, torch.Tensor, torch.Tensor, HarvestActionBounds, int]:
    """Load a skrl checkpoint's actor weights + observation normalization stats onto the
    CPU (checkpoints are trained on GPU) without importing skrl/apple_pick_gym.

    See ``rl/checkpoint.py`` (``agent.pt`` = ``{module_name: state_dict()}``) and
    ``skrl/agents/torch/ppo/ppo_rnn.py`` (registers
    ``checkpoint_modules["observation_preprocessor"]``).
    """
    checkpoint_dir = Path(checkpoint_dir)
    meta = json.loads((checkpoint_dir / "meta.json").read_text())
    if meta.get("actor_layout") != _ACTOR_LAYOUT:
        raise RuntimeError(
            f"{checkpoint_dir}: checkpoint actor_layout {meta.get('actor_layout')} does not match the "
            f"observation build_tool_actor_obs produces {_ACTOR_LAYOUT} -- the training-side "
            "harvest_obs.py layout changed (or this is a world-frame checkpoint); resync build_tool_actor_obs."
        )
    action_frame = meta["config"]["env"].get("action_frame")
    if action_frame != "tool":
        raise RuntimeError(
            f"{checkpoint_dir}: action_frame={action_frame!r}; this controller runs [D17] tool-frame checkpoints only"
        )
    actor_cfg = meta["config"]["actor"]
    expected_actor = {
        "pre_mlp": list(_PRE_MLP), "lstm_hidden": _LSTM_HIDDEN, "lstm_layers": 1,
        "post_mlp": list(_POST_MLP), "mean_bound": _MEAN_BOUND,
    }
    mismatched = {k: (actor_cfg.get(k), v) for k, v in expected_actor.items() if actor_cfg.get(k) != v}
    if mismatched:
        # A different mean_bound would load cleanly and silently change every action.
        raise RuntimeError(f"{checkpoint_dir}: actor config differs from HarvestActorNet (saved, expected): {mismatched}")
    modules = torch.load(checkpoint_dir / "agent.pt", map_location="cpu", weights_only=False)

    net = HarvestActorNet()
    missing, unexpected = net.load_state_dict(modules["policy"], strict=False)
    still_missing = [k for k in missing if k.startswith("tower.") or k.startswith("mean_head.")]
    consumed_any = any(k.startswith("tower.") or k.startswith("mean_head.") for k in modules["policy"])
    if still_missing or not consumed_any:
        raise RuntimeError(
            f"Actor checkpoint at {checkpoint_dir} did not load cleanly: "
            f"missing={still_missing}, unexpected={unexpected}. The training-side "
            "LstmGaussianActor architecture may have changed -- resync HarvestActorNet "
            "with apple_pick_gym/rl/models.py."
        )
    net.eval()

    obs_pp = modules["observation_preprocessor"]
    obs_mean = obs_pp["running_mean"].to(dtype=torch.float32)
    obs_var = obs_pp["running_variance"].to(dtype=torch.float32)
    if obs_mean.shape != (_OBS_DIM,):
        raise RuntimeError(f"expected observation_preprocessor size {_OBS_DIM}, got {tuple(obs_mean.shape)}")

    bounds = HarvestActionBounds.from_meta(meta)
    max_episode_steps = int(meta["config"]["env"]["max_episode_steps"])
    return net, obs_mean, obs_var, bounds, max_episode_steps


class HarvestPolicy:
    """Loads a checkpoint once; holds LSTM state across a rollout. Applies the exact
    training-time normalization (skrl ``RunningStandardScaler``) before the network
    forward pass -- see ``skrl/agents/torch/base.py::RunningStandardScaler._compute``
    (defaults ``epsilon=1e-8``, ``clip_threshold=5.0``, unmodified by this project's
    ``build_agent``)."""

    _EPS = 1e-8
    _CLIP = 5.0

    def __init__(self, checkpoint_dir: str | Path, num_threads: int = 1) -> None:
        """``num_threads``: torch intra-op threads for inference. One is enough for this
        network, and more just spin on cores the 1 kHz comm/compute processes need."""
        torch.set_num_threads(num_threads)
        self.net, self._obs_mean, self._obs_var, self.action_bounds, self.max_episode_steps = (
            load_actor_checkpoint(checkpoint_dir)
        )
        self._h, self._c = self.net.initial_state()

    def reset(self) -> None:
        self._h, self._c = self.net.initial_state()

    def _zscore(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self._obs_mean) / (torch.sqrt(self._obs_var) + self._EPS)

    def _normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self._zscore(obs), min=-self._CLIP, max=self._CLIP)

    def out_of_distribution(self, raw_obs, z_max: float = 3.0) -> list[tuple[str, float, float]]:
        """``(field, value, z)`` for every proprioceptive/F-T dim more than ``z_max`` training
        std devs from the training mean. Beyond 5 the normalizer clips, so the policy can't
        even tell how far off the input is."""
        obs = torch.as_tensor(raw_obs, dtype=torch.float32)
        z = self._zscore(obs)[:_N_PROPRIO]
        return [
            (_PROPRIO_NAMES[i], float(obs[i]), float(z[i])) for i in range(_N_PROPRIO) if abs(float(z[i])) > z_max
        ]

    @torch.no_grad()
    def act(self, raw_obs) -> torch.Tensor:
        """``raw_obs``: ``[40]`` unnormalized actor observation (see
        :func:`build_tool_actor_obs`). Returns ``[13]`` raw action in ``[-1, 1]`` (the
        deterministic policy mean, clamped -- matches ``RecurrentPolicyRunner.act``)."""
        norm_obs = self._normalize(torch.as_tensor(raw_obs, dtype=torch.float32))
        mean, self._h, self._c = self.net(norm_obs, self._h, self._c)
        return mean.clamp(-1.0, 1.0)


# ============================================================================
# Real-robot gym env.
# ============================================================================


_GRAVITY_BASE = (0.0, 0.0, -1.0)


def build_tool_actor_obs(
    snap: StateSnapshot, start_pose: torch.Tensor, target_pose: torch.Tensor, last_env_action: torch.Tensor
) -> torch.Tensor:
    """``[40]`` actor observation in ``harvest_obs._ACTOR_TOOL_FIELDS`` order + ``last_action``,
    see ``harvest_obs.tool_frame_obs``. Poses are ``[7]`` ``(pos, quat_wxyz)`` in the base frame.

    - Everything is start-relative and in the current TCP (= Franka EE) frame, so the sim world's
      base offset is irrelevant and quaternion signs cancel (rotation vectors are shortest-arc).
    - ``ft_tool`` is ``snap.force_torque`` as is: ``-K_F_ext_hat_K``, EE frame, bias-subtracted and
      EMA'd at 1 kHz (alpha 0.05) -- what ``FtSensorConfig.rl_training`` models in the TCP frame.
    - ``last_env_action`` is the previous action in env units (``HarvestActionScaler.to_env``), as the
      sim env stores it (the skrl wrapper scales before ``env.step``).
    """
    q = snap.ee_quat
    q_inv = quat_conjugate(q)

    def to_tool(v: torch.Tensor) -> torch.Tensor:
        return rotate_wxyz(q_inv, v)

    rot_err = axis_angle_from_quat(quat_mul(target_pose[3:7], q_inv))
    gravity = torch.tensor(_GRAVITY_BASE, dtype=q.dtype, device=q.device)
    return torch.cat(
        [
            to_tool(snap.ee_pos - start_pose[0:3]),
            axis_angle_from_quat(quat_mul(quat_conjugate(start_pose[3:7]), q)),
            to_tool(gravity),
            to_tool(snap.ee_linvel),
            to_tool(snap.ee_angvel),
            snap.force_torque,
            to_tool(target_pose[0:3] - snap.ee_pos),
            to_tool(rot_err),
            last_env_action,
        ]
    )


class FrankaVicHarvestEnv(gym.Env):
    """Gym-like real-robot controller for the VIC-harvest policy.

    Builds the exact 40-D tool-frame actor observation each step and turns a policy's raw
    ``[-1, 1]^13`` action into a Cartesian-impedance ``ControlTargets`` command on the
    real Franka arm, through the same post-processing pipeline
    (``HarvestActionScaler`` -> ``split_harvest_action`` -> ``tool_delta_to_world`` ->
    ``integrate_delta_pose`` -> ``leash_target_pose`` -> ``clamp_target_advance`` ([D17m], if the
    checkpoint has a wall) -> ``cage_target_pose`` -> ``pack_vic_pose_action``) the sim training
    env uses, with the gains along the EE axes. No reward and no gripper handling -- those stay
    session-level concerns (mirrors ``field_session``'s separate "grasp" step happening before a
    policy rollout).

    Call :meth:`calibrate_ft_bias` once with the gripper free, then grasp. ``reset()``
    does **not** move the robot: it assumes the arm is already positioned (e.g. by a
    prior grasp step), starts torque mode, and captures the current pose as the episode's
    start (the origin of ``d_pos``/``d_rot``), the integration origin, and the real-world
    safety cage's center.

    On ``terminated=True`` (a ``SafetyViolation`` seen after the action ran), stop calling
    ``step()``. The env does **not** open the gripper or otherwise recover the arm -- that
    is the caller's responsibility, same as the rest of this repo's field code.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: dict,
        action_bounds: HarvestActionBounds,
        max_episode_steps: int,
        *,
        cage_pos_m: float = 0.12,
        cage_rot_rad: float = 0.5,
        control_rate_hz: float = 60.0,  # matches sim training's RuntimeConfig.control_hz
    ) -> None:
        super().__init__()
        self.action_bounds = action_bounds
        self.max_episode_steps = int(max_episode_steps)
        self.cage_pos_m = float(cage_pos_m)
        self.cage_rot_rad = float(cage_rot_rad)
        self.action_scaler = HarvestActionScaler(action_bounds)

        self._config = dict(config)
        self._config["robot"] = dict(self._config.get("robot", {}))  # don't mutate the caller's dict
        self._config["robot"]["control_rate_hz"] = float(control_rate_hz)
        self.gains = load_gains_from_config(self._config, "cpu")

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (_OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (_ACTION_DIM,), dtype=np.float32)

        self.robot: FrankaInterface | None = None
        self._target_pose: torch.Tensor | None = None  # [7] pos, quat_wxyz -- integrated per step
        self._start_pose: torch.Tensor | None = None  # [7] pose at reset() -- origin of d_pos / d_rot
        self._cage_origin: torch.Tensor | None = None  # [7] pose captured at reset()
        self._default_dof_pos: torch.Tensor | None = None
        self._last_action = torch.zeros(_ACTION_DIM)
        self._step_count = 0
        self._snap: StateSnapshot | None = None
        self._ft_calibrated = False

    def set_policy(self, policy: "HarvestPolicy") -> None:
        """Switch to another checkpoint's action contract (bounds, wall, force clamp, episode
        length) on the same robot connection. Call between episodes, before ``reset()``."""
        self.action_bounds = policy.action_bounds
        self.action_scaler = HarvestActionScaler(policy.action_bounds)
        self.max_episode_steps = int(policy.max_episode_steps)

    def _connect(self) -> None:
        if self.robot is None:
            self.robot = FrankaInterface(self._config, device="cpu")

    def connect(self) -> FrankaInterface:
        """The robot connection, opened on first use (also done by ``calibrate_ft_bias``)."""
        self._connect()
        return self.robot

    @property
    def start_pose(self) -> torch.Tensor | None:
        """[7] TCP pos + quat_wxyz captured at the last ``reset()`` (the episode origin)."""
        return self._start_pose

    def _obs(self, snap: StateSnapshot) -> np.ndarray:
        obs = build_tool_actor_obs(snap, self._start_pose, self._target_pose, self._last_action)
        return obs.detach().cpu().numpy().astype(np.float32)

    def calibrate_ft_bias(self) -> list:
        """Zero the F/T reading. Call with the gripper free -- **before** grasping: the
        policy was trained seeing the apple/stem load at episode start, so calibrating
        with the apple held would subtract exactly the signal it needs. The bias persists
        in the comm process for every later ``reset()``."""
        self._connect()
        self.robot.end_control()
        bias = self.robot.calibrate_ft_bias()
        self._ft_calibrated = True
        return bias

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if not self._ft_calibrated:
            raise RuntimeError("call calibrate_ft_bias() with the gripper free before grasping, then reset()")
        self.robot.end_control()  # no-op unless a previous episode left torque mode on
        self.robot.start_torque_mode()
        snap = self.robot.get_state_snapshot()
        self._target_pose = torch.cat([snap.ee_pos, snap.ee_quat]).clone()
        self._cage_origin = self._target_pose.clone()
        self._default_dof_pos = snap.joint_pos.clone()
        # Hold in place with the config gains until the first action arrives.
        self.robot.set_control_targets(
            build_position_targets(self.gains, snap.ee_pos, snap.ee_quat, self._default_dof_pos, "cpu")
        )
        # The comm loop restarts the F/T EMA at 0 (~20 ms time constant); let it settle.
        time.sleep(0.2)
        snap = self.robot.get_state_snapshot()
        self._snap = snap
        # [D17] start, integration origin and first obs share one snapshot (the sim records the
        # start at the reset gather; its hold target sits a median 0.2 mm from the TCP)
        self._start_pose = torch.cat([snap.ee_pos, snap.ee_quat]).clone()
        self._target_pose = self._start_pose.clone()
        self._last_action = torch.zeros(_ACTION_DIM)
        self._step_count = 0
        return self._obs(snap), {}

    def step(self, action):
        """Command ``action`` against the latest known TCP, let it run for one control
        period, then observe -- the sim's order, so the returned obs reflects this action."""
        action_t = torch.as_tensor(action, dtype=torch.float32)
        env_action = self.action_scaler.to_env(action_t)
        split = split_harvest_action(env_action, self.action_bounds)
        # [D17] training rotates the tool-frame delta, and leashes, against the TCP of the last
        # observation (the env's _last_tcp_pose_wxyz) -- self._snap, from before this action runs
        tcp_pose = torch.cat([self._snap.ee_pos, self._snap.ee_quat])
        target = integrate_delta_pose(self._target_pose, tool_delta_to_world(split.delta, tcp_pose[3:7]))
        target = leash_target_pose(target, tcp_pose, self.action_bounds)
        if self.action_bounds.max_commanded_force_n is not None:
            # [D17n] after the leash and before the wall, as in training (commanded K_lin, tool frame)
            target = clamp_commanded_force(target, tcp_pose, split.linear_k, self.action_bounds.max_commanded_force_n)
        if self.action_bounds.max_advance_m is not None:
            # [D17m] last of the training clamps (origin = the reset TCP). The cage below shrinks
            # the target toward that same pose, so it cannot take the target back past the wall.
            target = clamp_target_advance(
                target, self._start_pose[0:3], grip_axis(self._start_pose[3:7]), self.action_bounds.max_advance_m
            )
        target = cage_target_pose(
            target, self._cage_origin, max_pos_offset_m=self.cage_pos_m, max_rot_offset_rad=self.cage_rot_rad
        )
        self._target_pose = target
        vic_action = pack_vic_pose_action(target, split.linear_k, split.angular_k, split.zeta)
        self.robot.set_control_targets(self._build_control_targets(vic_action))

        self.robot.wait_for_policy_step()
        snap = self.robot.get_state_snapshot()
        self._snap = snap
        terminated = False
        info: dict[str, Any] = {
            "vic_action": vic_action.detach().cpu().numpy(),
            "env_action": env_action.detach().cpu().numpy(),
            # [D17m] TCP travel since reset along the reset grip axis (+ = into the tree); the wall
            # bounds the target, compliance can still carry the TCP a little past it
            "tcp_advance_m": float(torch.dot(snap.ee_pos - self._start_pose[0:3], grip_axis(self._start_pose[3:7]))),
            "state": snapshot_record(snap),
        }
        try:
            self.robot.check_safety(snap)
        except SafetyViolation as exc:
            terminated = True
            info["safety_violation"] = str(exc)

        self._last_action = env_action  # env units, as the sim env stores it
        self._step_count += 1
        obs = self._obs(snap)
        truncated = self._step_count >= self.max_episode_steps
        return obs, 0.0, terminated, truncated, info

    def _build_control_targets(self, vic_action: torch.Tensor) -> ControlTargets:
        target_pos = vic_action[0:3]
        target_quat = vic_action[3:7]
        kp = vic_action[7:13]
        kd = vic_action[13:19]
        pos_bounds = torch.full((3,), self.cage_pos_m)
        return ControlTargets(
            target_pos=target_pos,
            target_quat=target_quat,
            target_force=torch.zeros(6),
            sel_matrix=torch.zeros(6),
            task_prop_gains=kp,
            task_deriv_gains=kd,
            force_kp=torch.zeros(6),
            force_di_wrench=torch.zeros(6),
            # No integral: the sim VIC law is pure K/D. A nonzero pose_ki makes the compute
            # process add a per-step-reset sum that stiffens the policy's commanded K.
            pose_ki=torch.zeros(6),
            pose_integral_clamp=self.gains["pose_integral_clamp"],
            pose_integral_reset_on_target=self.gains["pose_integral_reset_on_target"],
            default_dof_pos=self._default_dof_pos,
            kp_null=self.gains["kp_null"],
            kd_null=self.gains["kd_null"],
            pos_bounds=pos_bounds,
            goal_position=self._cage_origin[0:3],
            ctrl_mode="force_only",
            singularity_damping=self.gains["singularity_damping"],
            partial_inertia_decoupling=self.gains["partial_inertia_decoupling"],
            sep_ori=self.gains["sep_ori"],
            gain_frame="ee",  # [D17] per-axis K/D along the TCP axes (sim vic_gain_frame="tool")
        )

    def close(self) -> None:
        if self.robot is not None:
            try:
                end_control_safely(self.robot)
            finally:
                self.robot.shutdown()
                self.robot = None


# ============================================================================
# Rollout + smoke-test CLI.
# ============================================================================


class KeypressStop:
    """``with KeypressStop() as stop:`` -- ``stop()`` is True once any key has been pressed.

    The policy never terminates on its own, so the operator ends a rollout from the keyboard.
    The terminal is put in cbreak mode (keys arrive without Enter; Ctrl-C still raises
    KeyboardInterrupt) and restored on exit, and pending keys are flushed so the stop key
    doesn't answer the next prompt. Without a tty (pipes, tests) ``stop()`` is always False."""

    def __init__(self, stream=None) -> None:
        self._stream = stream if stream is not None else sys.stdin
        self._saved = None
        self.pressed = False

    def __enter__(self) -> "KeypressStop":
        try:
            import termios
            import tty

            if self._stream.isatty():
                self._saved = termios.tcgetattr(self._stream)
                tty.setcbreak(self._stream)
        except (ImportError, OSError, ValueError, AttributeError):
            self._saved = None
        return self

    def __call__(self) -> bool:
        if not self.pressed and self._saved is not None:
            if select.select([self._stream], [], [], 0)[0]:
                self.pressed = True
        return self.pressed

    def __exit__(self, *exc) -> None:
        if self._saved is not None:
            import termios

            termios.tcflush(self._stream, termios.TCIFLUSH)
            termios.tcsetattr(self._stream, termios.TCSADRAIN, self._saved)
            self._saved = None


def snapshot_record(snap: StateSnapshot) -> dict[str, Any]:
    """The robot state worth keeping from one snapshot, as numpy, with both clocks: monotonic
    (orders samples within a run) and wall (lines the data up with the trial video)."""
    return {
        "t_mono": time.monotonic(),
        "t_wall": time.time(),
        "tcp_pos": snap.ee_pos.detach().cpu().numpy(),
        "tcp_quat": snap.ee_quat.detach().cpu().numpy(),
        "force_torque": snap.force_torque.detach().cpu().numpy(),
        "joint_pos": snap.joint_pos.detach().cpu().numpy(),
        "joint_vel": snap.joint_vel.detach().cpu().numpy(),
        "tau_ext": snap.tau_ext_hat_filtered.detach().cpu().numpy(),
    }


def new_rollout_log() -> dict[str, list]:
    return {"obs": [], "action": [], "env_action": [], "vic_action": [], "tcp_advance_m": [], "t": []}


def is_reflex_error(exc: BaseException) -> bool:
    """A libfranka abort (reflex, e.g. ``communication_constraints_violation``) reported by the
    comm process: the arm has already stopped, and it needs ``error_recovery()`` before the next
    motion."""
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("reflex" in msg or "aborted" in msg)


def end_control_safely(robot, say=print) -> None:
    """``robot.end_control()``, except that a reflex that already stopped the arm is reported and
    recovered from instead of raised (it would otherwise skip the release / air-off cleanup)."""
    try:
        robot.end_control()
    except RuntimeError as exc:
        if not is_reflex_error(exc):
            raise
        say(f"!! The arm stopped on a reflex: {exc}")
        try:
            robot.error_recovery()
            say("Reflex cleared (automatic error recovery).")
        except Exception as rec_exc:
            say(f"!! Automatic error recovery failed ({rec_exc}); clear the error in Desk.")


def run_rollout(
    policy: HarvestPolicy,
    env: FrankaVicHarvestEnv,
    obs: np.ndarray,
    steps: int,
    log: dict[str, list],
    *,
    allow_ood: bool = False,
    say=print,
    should_stop=None,
) -> bool:
    """Run the policy from ``obs`` (the observation ``env.reset()`` returned) for up to
    ``steps`` steps, appending to ``log`` as it goes (so an interrupted run keeps what it
    did). ``should_stop()`` (e.g. a :class:`KeypressStop`) is checked before every step;
    when it returns True the rollout ends with the arm holding its last target. Returns
    False, having commanded nothing, if the start pose is out of the training distribution
    and ``allow_ood`` is false."""
    ood = policy.out_of_distribution(obs)
    if ood:
        say("Start pose is outside the training distribution (|z| > 3):")
        for name, value, z in ood:
            say(f"  {name:12s} = {value:+.4f}  (z = {z:+.1f})")
        if not allow_ood:
            say("Refusing to run; reposition the arm or pass --allow-ood.")
            return False
    wall = env.action_bounds.max_advance_m
    if wall is None:
        say("No-advance wall OFF (checkpoint trained without one).")
    else:
        say(f"No-advance wall ON: target held within {1000 * wall:.1f} mm of the grasp plane along TCP +z.")
    policy.reset()
    if should_stop is not None:
        say("Running the policy -- press any key to stop.")
    t0 = time.monotonic()
    for t in range(steps):
        if should_stop is not None and should_stop():
            say(f"stopped by operator after {t} steps")
            log["end_reason"] = "operator"
            break
        action = policy.act(torch.as_tensor(obs, dtype=torch.float32))
        log["obs"].append(obs)
        log["action"].append(action.numpy())
        obs, _reward, terminated, truncated, info = env.step(action.numpy())
        log["env_action"].append(info["env_action"])
        log["vic_action"].append(info["vic_action"])
        log["tcp_advance_m"].append(info["tcp_advance_m"])
        log["t"].append(time.monotonic() - t0)
        for key, value in info.get("state", {}).items():
            log.setdefault(key, []).append(value)
        say(
            f"step {t:4d} action={np.round(action.numpy(), 3)} "
            f"d_pos={np.round(obs[:3], 4)} ft={np.round(obs[15:21], 2)} adv={1000 * info['tcp_advance_m']:+.1f}mm"
        )
        if terminated or truncated:
            say(f"episode ended: terminated={terminated} truncated={truncated} {info.get('safety_violation', '')}")
            log["end_reason"] = f"safety: {info.get('safety_violation', '')}" if terminated else "episode_cap"
            break
    else:
        log["end_reason"] = "step_cap"
    return True


def save_rollout_log(log: dict[str, list], path: str | Path | None, say=print) -> None:
    if path and log["t"]:
        np.savez(path, **{k: np.asarray(v) for k, v in log.items()})
        say(f"wrote {len(log['t'])} steps to {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="checkpoint dir (ckpt_<timestep>/, agent.pt + meta.json)")
    parser.add_argument("--config", default="real_robot_exps/config.yaml")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--mock", action="store_true", help="use mock_pylibfranka instead of the real arm")
    parser.add_argument("--control-rate-hz", type=float, default=60.0)
    parser.add_argument("--cage-pos-m", type=float, default=0.12)
    parser.add_argument("--cage-rot-rad", type=float, default=0.5)
    parser.add_argument(
        "--allow-ood", action="store_true", help="run even if the start pose is outside the training distribution"
    )
    parser.add_argument("--log", help="write per-step obs/action/env_action/vic_action/tcp_advance_m/time to this .npz")
    args = parser.parse_args(argv)

    policy = HarvestPolicy(args.checkpoint)
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.mock:
        config.setdefault("robot", {})["use_mock"] = True

    env = FrankaVicHarvestEnv(
        config,
        policy.action_bounds,
        policy.max_episode_steps,
        cage_pos_m=args.cage_pos_m,
        cage_rot_rad=args.cage_rot_rad,
        control_rate_hz=args.control_rate_hz,
    )
    log = new_rollout_log()
    ran = False
    try:
        if not args.mock:
            input("Gripper free and open, nothing touching it? Enter to calibrate F/T... ")
        print(f"F/T bias: {np.round(env.calibrate_ft_bias(), 3)}")
        if not args.mock:
            input("Now grasp the apple (field_session grasp / gripper_test close). Enter to start the policy... ")
        obs, _ = env.reset()
        with KeypressStop() as stop:
            ran = run_rollout(policy, env, obs, args.steps, log, allow_ood=args.allow_ood, should_stop=stop)
    finally:
        env.close()
        save_rollout_log(log, args.log)
    return 0 if ran else 2


if __name__ == "__main__":
    raise SystemExit(main())
