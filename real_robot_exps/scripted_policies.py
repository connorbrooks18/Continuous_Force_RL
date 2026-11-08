"""Hand-designed baselines with the learned policies' interface (``reset``, ``act``,
``out_of_distribution``, ``action_bounds``, ``max_episode_steps``), so they run through
FrankaVicHarvestEnv's action chain (tool-frame delta, leash, commanded-force clamp, no-advance
wall, cage) exactly like a checkpoint does.

StraightPullPolicy: the paper's "straight pull along gravity" (Table IV), open loop: the target
moves world-down at a fixed speed with fixed (stiff) gains. Down is taken from the observation's
gravity_tool every step, so it stays world-down while the tool rotates.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from real_robot_exps.rl_policy_env import HarvestActionBounds

_GRAVITY_TOOL = slice(6, 9)  # obs fields, see rl_policy_env._ACTOR_LAYOUT


def _u_from_log(value: float, lo: float, hi: float) -> float:
    """Inverse of HarvestActionScaler's log mapping: the raw u in [-1, 1] that gives ``value``."""
    value = min(max(value, lo), hi)
    return 2.0 * (math.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 1.0


@dataclasses.dataclass
class StraightPullPolicy:
    action_bounds: HarvestActionBounds
    max_episode_steps: int
    # the sim baseline (Table IV "straight pull": apple_pick_gym/rl/baselines.py ScriptedStaticRotatePullPolicy
    # with --tilt-deg 0 --pull down; 90.8 % success, 53.6 steps on the 10k test set)
    speed_mm_per_step: float = 1.05
    k_lin: float = 400.0
    k_ang: float = 40.0
    zeta: float = 0.9
    name: str = "straight"

    def __post_init__(self) -> None:
        b = self.action_bounds
        if not 0.0 < self.speed_mm_per_step <= 1000.0 * b.linear_delta_m:
            raise ValueError(f"speed must be in (0, {1000.0 * b.linear_delta_m:g}] mm/step (the checkpoint's delta cap)")
        z = min(max(self.zeta, b.zeta_min), b.zeta_max)
        self._gain_u = torch.tensor(
            [_u_from_log(self.k_lin, b.k_lin_min, b.k_lin_max)] * 3
            + [_u_from_log(self.k_ang, b.k_ang_min, b.k_ang_max)] * 3
            + [2.0 * (z - b.zeta_min) / (b.zeta_max - b.zeta_min) - 1.0],
            dtype=torch.float32,
        )

    def params(self) -> dict:
        return {"type": "straight_pull", "speed_mm_per_step": self.speed_mm_per_step, "k_lin": self.k_lin,
                "k_ang": self.k_ang, "zeta": self.zeta}

    def reset(self) -> None:
        pass

    def out_of_distribution(self, raw_obs, z_max: float = 3.0) -> list:
        return []  # open loop: no training distribution to be outside of

    @torch.no_grad()
    def act(self, raw_obs) -> torch.Tensor:
        obs = torch.as_tensor(np.asarray(raw_obs), dtype=torch.float32)
        down = obs[_GRAVITY_TOOL]
        down = down / down.norm().clamp_min(1e-9)
        u = torch.zeros(13)
        # per-axis scaling is linear_delta_m; along a unit vector this gives exactly the speed asked for
        u[0:3] = down * (self.speed_mm_per_step / 1000.0) / self.action_bounds.linear_delta_m
        u[6:13] = self._gain_u
        return u.clamp(-1.0, 1.0)
