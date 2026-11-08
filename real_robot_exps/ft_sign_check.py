"""F/T sign check before the first policy trial: is ft_tool the plant-on-robot wrench, as in training?

Training's wrist Fz averages positive (Sys-ID +6.8 N): pulling the apple back along -z_tool, the stem
pulls the gripper toward +z_tool. So pushing the gripper by hand toward the tree (+z_tool, the grip
direction) must read Fz > 0 here, exactly as the policy will see it (``snap.force_torque`` is the obs's
ft_tool).

1. Gripper free (nothing held, not touching anything): F/T is calibrated.
2. Torque mode holds the pose (config gains) for ``--seconds``; ft_tool is printed 5x a second.
3. Push the gripper toward the tree, then pull it back, a few N each.

    python -m real_robot_exps.ft_sign_check
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from real_robot_exps.rl_policy_env import HarvestPolicy
from real_robot_exps.rl_policy_session import REPO_ROOT, build_env

DEFAULT_CKPT = Path("~/connor/apple_pick_checkpoints/v2h_ellax_std012_r32_mb16_40m_s2/checkpoints/ckpt_000000768")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="only for the env's action contract")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--config", default=str(REPO_ROOT / "real_robot_exps" / "config.yaml"))
    p.add_argument("--mock", action="store_true")
    p.add_argument("--control-rate-hz", type=float, default=60.0)
    p.add_argument("--cage-pos-m", type=float, default=0.12)
    p.add_argument("--cage-rot-rad", type=float, default=0.5)
    p.add_argument("--max-torque-delta", type=float, default=1.0, help="torque rate limit, Nm per 1 kHz cycle")
    args = p.parse_args(argv)

    env = build_env(args, HarvestPolicy(str(Path(args.checkpoint).expanduser())))
    try:
        input("Gripper free (nothing held, touching nothing), hands off. Enter calibrates F/T and holds the pose: ")
        print(f"F/T bias: {np.round(env.calibrate_ft_bias(), 3)}")
        env.reset()
        robot = env.connect()
        print(f"Holding for {args.seconds:.0f} s. Push the gripper TOWARD the tree (+z_tool), then pull it back.")
        print("Expected: push -> Fz > 0, pull back -> Fz < 0.   Ctrl+C ends early.")
        peak_push, peak_pull = 0.0, 0.0
        t_end = time.monotonic() + args.seconds
        while time.monotonic() < t_end:
            ft = robot.get_state_snapshot().force_torque.numpy()
            peak_push, peak_pull = max(peak_push, ft[2]), min(peak_pull, ft[2])
            print(f"  Fx {ft[0]:+6.2f}  Fy {ft[1]:+6.2f}  Fz {ft[2]:+6.2f} N   |   "
                  f"Tx {ft[3]:+5.2f}  Ty {ft[4]:+5.2f}  Tz {ft[5]:+5.2f} Nm", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        env.close()
    print(f"Fz range seen: {peak_pull:+.1f} .. {peak_push:+.1f} N")
    print("If pushing toward the tree read Fz > 0: the sign matches training. If it read Fz < 0: STOP, do not run the policy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
