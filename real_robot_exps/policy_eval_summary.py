"""Summarise a policy_eval_session: per policy success rate, P95 peak wrist force, steps to success.

Aborted attempts are left out (each was redone). Peak force is the largest |F| of the wrist F/T
(tool frame, bias removed) over the policy steps. Steps to success, for detached trials only, are
estimated from the F/T: the step of the peak force, if |F| falls below ``--drop`` x peak within
``--drop-window`` steps after it (detachment releases the load at once). Trials where it doesn't
count as "no clear drop" and are left out of the step statistic, not out of the success rate.

    python -m real_robot_exps.policy_eval_summary ~/policy_eval/lab01
    python -m real_robot_exps.policy_eval_summary ~/policy_eval/lab01 --per-setup --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from real_robot_exps.policy_eval_session import describe_structure


def detach_step(force_torque: np.ndarray, drop: float = 0.5, window: int = 10) -> int | None:
    """1-based policy step of detachment, or None when the force shows no clear drop."""
    if len(force_torque) == 0:
        return None
    f = np.linalg.norm(force_torque[:, :3], axis=1)
    peak = int(np.argmax(f))
    after = f[peak + 1: peak + 1 + window]
    if len(after) and after.min() < drop * f[peak]:
        return peak + 1
    return None


def policy_force(npz_path: str | None) -> np.ndarray:
    if not npz_path or not Path(npz_path).exists():
        return np.zeros((0, 6))
    data = np.load(npz_path)
    if "state_phase" not in data:
        return np.zeros((0, 6))
    return data["state_force_torque"][data["state_phase"] == "policy"]


def load_trials(session: Path, drop: float, window: int) -> list[dict]:
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    trials = []
    for a in manifest["attempts"]:
        if a["outcome"] == "aborted":
            continue
        ft = policy_force(a.get("npz"))
        a = dict(a)
        a["success"] = a["outcome"] == "detached"
        a["steps_to_success"] = detach_step(ft, drop, window) if a["success"] else None
        trials.append(a)
    return trials


def p95(values: list[float]) -> float:
    return float(np.percentile(values, 95)) if values else float("nan")


def summarise(trials: list[dict]) -> dict[str, dict]:
    out = {}
    for policy in sorted({t["policy"] for t in trials}):
        ts = [t for t in trials if t["policy"] == policy]
        peaks = [t["peak_force_n"] for t in ts if t.get("peak_force_n") is not None]
        peaks_succ = [t["peak_force_n"] for t in ts if t["success"] and t.get("peak_force_n") is not None]
        steps = [t["steps_to_success"] for t in ts if t["steps_to_success"] is not None]
        out[policy] = {
            "trials": len(ts),
            "successes": sum(t["success"] for t in ts),
            "success_pct": 100.0 * sum(t["success"] for t in ts) / len(ts),
            "p95_peak_force_n": p95(peaks),
            "p95_peak_force_success_n": p95(peaks_succ),
            "mean_steps_to_success": float(np.mean(steps)) if steps else float("nan"),
            "steps_estimated": len(steps),
            "outcomes": {o: sum(t["outcome"] == o for t in ts) for o in sorted({t["outcome"] for t in ts})},
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="session dir (with manifest.json)")
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--drop-window", type=int, default=10)
    p.add_argument("--per-setup", action="store_true", help="also print successes per setup and policy")
    p.add_argument("--csv", default=None, help="write the per-trial table (with the step estimate) here")
    args = p.parse_args(argv)

    session = Path(args.session).expanduser()
    trials = load_trials(session, args.drop, args.drop_window)
    if not trials:
        print("no completed trials")
        return 1
    summary = summarise(trials)
    print(f"{'Policy':8s} {'Trials':>6s} {'Success (%)':>12s} {'P95 peak |F| (N)':>17s} "
          f"{'  (successes)':>13s} {'Steps to success':>17s}")
    for policy, s in summary.items():
        print(f"{policy:8s} {s['trials']:6d} {s['success_pct']:12.1f} {s['p95_peak_force_n']:17.1f} "
              f"{s['p95_peak_force_success_n']:13.1f} {s['mean_steps_to_success']:11.1f} (n={s['steps_estimated']})")
    for policy, s in summary.items():
        print(f"  {policy}: " + ", ".join(f"{k} {v}" for k, v in s["outcomes"].items()))
    if args.per_setup:
        print("\nsuccesses per setup")
        for setup in sorted({t["setup"] for t in trials}):
            cells = []
            for policy in summary:
                ts = [t for t in trials if t["setup"] == setup and t["policy"] == policy]
                cells.append(f"{policy} {sum(t['success'] for t in ts)}/{len(ts)}")
            info = next(t["setup_info"] for t in trials if t["setup"] == setup)
            print(f"  C{setup:02d} ({describe_structure(info)}): "
                  + "  ".join(cells))
    if args.csv:
        fields = ["setup", "policy", "rep", "outcome", "success", "peak_force_n", "peak_torque_nm",
                  "steps_to_success", "n_steps", "end_reason", "note"]
        with open(args.csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(trials)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
