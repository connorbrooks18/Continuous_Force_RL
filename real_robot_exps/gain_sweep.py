"""Hold-only gain sweep: which controller gains make the real arm oscillate at ~25 Hz?

With the policy's gains (K_lin ~100, zeta ~1.15, K_ang ~6.3) the 1 kHz loop grows a ~25 Hz
oscillation (test03/test05) that the torque rate limit caps; with the config hold gains it stays
quiet. This sweeps the gains with no policy and no apple, each setting in its own torque session:

  static  hold the pose for --static-s
  move    then move the target back and forth along the tool z axis at about the policy's
          speed (--move-mm amplitude, 60 Hz steps like the policy's), for --move-s

and reports per setting the 15-40 Hz content of the commanded torques and joint velocities
(from the 1 kHz log), the dominant frequency and how often the rate limit binds. Settings run
from the gentlest to the policy's; if one exceeds --abort-tau-nm (25 Hz torque RMS) the sweep
asks before going on. Ctrl+C ends the current setting safely.

Put the gripper in free space (no apple, nothing within ~3 cm along the tool z axis).

    python -m real_robot_exps.gain_sweep
    python -m real_robot_exps.gain_sweep --mock --static-s 1 --move-s 1
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from real_robot_exps.apple_pullto_static import build_position_targets
from real_robot_exps.pro_robot_interface import KHZ_LOG_COLUMNS
from real_robot_exps.rl_policy_env import HarvestPolicy, grip_axis, pack_vic_pose_action
from real_robot_exps.rl_policy_session import REPO_ROOT, build_env

DEFAULT_CKPT = Path("~/connor/apple_pick_checkpoints/v2h_ellax_std012_r32_mb16_40m_s2/checkpoints/ckpt_000000768")
POLICY_ZETA = 1.15
POLICY_K_ANG = 6.3


def settings(args) -> list[dict]:
    """Gentlest first: the config hold gains, then K_lin x D scale x kd_null up to the policy's."""
    out = [{"name": "config hold", "config": True, "kd_null": None}]
    for kd_null, k_lin, d_scale in itertools.product(args.kd_null, args.k_lin, args.d_scale):
        out.append({"name": f"K{k_lin:g} D x{d_scale:g} kd_null {kd_null:g}", "config": False,
                    "k_lin": k_lin, "d_scale": d_scale, "kd_null": kd_null})
    # order by aggressiveness: config first, then K, then D, kd_null 4.47 before 15 at equal K/D
    return out[:1] + sorted(out[1:], key=lambda s: (s["k_lin"], s["d_scale"], s["kd_null"]))


def band_stats(khz: np.ndarray, t0: float, t1: float, limit: float) -> dict:
    from scipy.signal import butter, sosfiltfilt

    cols = list(KHZ_LOG_COLUMNS)
    sel = (khz[:, 0] >= t0) & (khz[:, 0] <= t1)
    if sel.sum() < 200:
        return {}
    tau = khz[:, [cols.index(f"tau_cmd_{j}") for j in range(7)]]
    dq = khz[:, [cols.index(f"dq_{j}") for j in range(7)]]
    sos = butter(4, [15, 40], btype="band", fs=1000, output="sos")
    tau_b, dq_b = sosfiltfilt(sos, tau, axis=0)[sel], sosfiltfilt(sos, dq, axis=0)[sel]
    x = dq[sel][:, 1] - dq[sel][:, 1].mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 0.001)
    keep = freqs >= 5
    return {
        "tau_25hz_rms": float(np.sqrt((tau_b ** 2).mean(0)).max()),
        "dq_25hz_rms": float(np.sqrt((dq_b ** 2).mean(0)).max()),
        "peak_hz": float(freqs[keep][np.argmax(spec[keep])]),
        "limit_bind_pct": float((np.abs(np.diff(tau[sel], axis=0)) >= limit - 1e-6).any(axis=1).mean() * 100),
    }


def run_setting(env, robot, s: dict, args) -> dict:
    """One torque session: static hold, then the target moving along tool z. Returns the 1 kHz log
    and the phase times."""
    gains = dict(env.gains)
    if s["kd_null"] is not None:
        env.gains = gains | {"kd_null": s["kd_null"]}
    try:
        env.reset()  # torque mode, holding the pose with the config gains (0.2 s)
        start = env.start_pose.clone()
        axis = grip_axis(start[3:7])
        period = 1.0 / 60.0

        def send(offset_m: float) -> None:
            target = start.clone()
            target[0:3] = start[0:3] + offset_m * axis
            if s["config"]:
                robot.set_control_targets(build_position_targets(
                    env.gains, target[0:3], target[3:7], env._default_dof_pos, "cpu"))
                return
            k_lin = torch.full((3,), float(s["k_lin"]))
            k_ang = torch.full((3,), POLICY_K_ANG)
            vic = pack_vic_pose_action(target, k_lin, k_ang, torch.tensor(POLICY_ZETA))
            vic[13:16] *= s["d_scale"]  # translational damping only
            robot.set_control_targets(env._build_control_targets(vic))

        t_static = time.monotonic()
        n_static = int(args.static_s * 60)
        for _ in range(n_static):
            send(0.0)
            robot.wait_for_policy_step()
        t_move = time.monotonic()
        # triangle wave along tool -z (out of the tree first) at --move-mm amplitude, ~0.4 mm/step
        amp = args.move_mm / 1000.0
        step = 0.0004
        n_move = int(args.move_s * 60)
        offset, direction = 0.0, -1.0
        for _ in range(n_move):
            offset += direction * step
            if abs(offset) >= amp:
                offset = math.copysign(amp, offset)
                direction = -direction
            send(offset)
            robot.wait_for_policy_step()
        send(0.0)
        t_end = time.monotonic()
    finally:
        env.gains = gains
        robot.end_control()
    return {"khz": robot.last_khz_log, "t_static": t_static, "t_move": t_move, "t_end": t_end,
            "limit": (robot.last_timing or {}).get("max_torque_delta_nm", args.max_torque_delta)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="only for the env's action contract")
    p.add_argument("--k-lin", type=float, nargs="+", default=[50.0, 75.0, 100.0])
    p.add_argument("--d-scale", type=float, nargs="+", default=[0.5, 1.0], help="x 2*zeta*sqrt(K), zeta 1.15")
    p.add_argument("--kd-null", type=float, nargs="+", default=[4.47, 15.0])
    p.add_argument("--static-s", type=float, default=4.0)
    p.add_argument("--move-s", type=float, default=4.0)
    p.add_argument("--move-mm", type=float, default=10.0, help="target excursion along tool z (each way)")
    p.add_argument("--abort-tau-nm", type=float, default=2.0,
                   help="ask before going on once a setting's 25 Hz torque RMS exceeds this (test05: ~4.5)")
    p.add_argument("--out", default=None, help="npz with every setting's 1 kHz log (default ~/policy_eval/gain_sweep_<utc>.npz)")
    p.add_argument("--config", default=str(REPO_ROOT / "real_robot_exps" / "config.yaml"))
    p.add_argument("--mock", action="store_true")
    p.add_argument("--control-rate-hz", type=float, default=60.0)
    p.add_argument("--cage-pos-m", type=float, default=0.12)
    p.add_argument("--cage-rot-rad", type=float, default=0.5)
    p.add_argument("--max-torque-delta", type=float, default=0.2, help="torque rate limit, Nm per 1 kHz cycle")
    args = p.parse_args(argv)

    out = Path(args.out or f"~/policy_eval/gain_sweep_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.npz").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    env = build_env(args, HarvestPolicy(str(Path(args.checkpoint).expanduser())))
    plan = settings(args)
    print(f"{len(plan)} settings x ({args.static_s:g} s static + {args.move_s:g} s moving), "
          f"rate limit {args.max_torque_delta:g} Nm/ms:")
    for s in plan:
        print(f"  {s['name']}")
    rows, saved = [], {}
    try:
        input("\nGripper in free space (no apple, nothing within ~3 cm along tool z), hands off, e-stop in reach. "
              "Enter calibrates F/T and starts: ")
        print(f"F/T bias: {np.round(env.calibrate_ft_bias(), 3)}")
        robot = env.connect()
        for i, s in enumerate(plan):
            print(f"\n[{i + 1}/{len(plan)}] {s['name']} ...", flush=True)
            r = run_setting(env, robot, s, args)  # ends torque mode itself, also on Ctrl+C
            static = band_stats(r["khz"], r["t_static"], r["t_move"], r["limit"]) if r["khz"] is not None else {}
            move = band_stats(r["khz"], r["t_move"], r["t_end"], r["limit"]) if r["khz"] is not None else {}
            rows.append((s["name"], static, move))
            saved[f"s{i:02d}_khz"] = r["khz"] if r["khz"] is not None else np.zeros((0, len(KHZ_LOG_COLUMNS)))
            saved[f"s{i:02d}_times"] = np.array([r["t_static"], r["t_move"], r["t_end"]])
            fmt = lambda b: (f"tau25 {b['tau_25hz_rms']:.2f} Nm  dq25 {b['dq_25hz_rms']:.3f}  "
                             f"peak {b['peak_hz']:4.1f} Hz  limit {b['limit_bind_pct']:3.0f}%") if b else "n/a"
            print(f"  static: {fmt(static)}\n  moving: {fmt(move)}", flush=True)
            worst = max(static.get("tau_25hz_rms", 0.0), move.get("tau_25hz_rms", 0.0))
            if worst > args.abort_tau_nm and i < len(plan) - 1:
                if input(f"  25 Hz torque {worst:.2f} Nm > {args.abort_tau_nm:g}: continue with the next "
                         f"(stiffer) setting? [y/N] ").strip().lower() != "y":
                    break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()
        np.savez(out, names=np.array([s["name"] for s in plan[: len(rows)]]), columns=np.array(KHZ_LOG_COLUMNS),
                 **saved)
        print(f"\n{'setting':28s} {'static tau25 (Nm)':>18s} {'moving tau25 (Nm)':>18s} {'peak Hz':>8s}")
        for name, st, mv in rows:
            print(f"{name:28s} {st.get('tau_25hz_rms', float('nan')):18.2f} {mv.get('tau_25hz_rms', float('nan')):18.2f} "
                  f"{mv.get('peak_hz', float('nan')):8.1f}")
        print(f"1 kHz logs: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
