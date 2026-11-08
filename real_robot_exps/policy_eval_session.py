"""Real-world policy comparison (paper Sec. VIII-D): Sys-ID DR vs Wide DR on the lab proxy.

Arms: Sys-ID DR, Wide DR and a scripted straight pull along gravity (--policies picks a subset).
Every fruiting-system setup (C01..C45: spur id, apple id, primary-spur angle, spur-stem angle;
a repeat of an earlier setup's structure is flagged) gets ``--reps`` trials per
policy, blocked (A A A, B B B, C C C), with the first policy rotating from one setup to the next.

Per setup
  1. enter the setup (or confirm the --setups row) and build it on the proxy
  2. once: switch to manual mode, hand-guide the open gripper around the apple, switch back.
     The joint configuration q0 is the start pose of every trial on this setup.
Per trial
  a. the robot drives back to q0 (not before the first trial: it is already there)
  b. put the apple back between the open fingers; F/T is calibrated with the gripper free
  c. close, confirm the grasp
  d. run the policy until a keypress, a safety stop, a reflex or the step cap
  e. label the outcome (x = aborted: the trial is redone, the attempt is kept)
  f. the gripper opens while torque mode still holds the arm, then torque mode ends

Each trial writes ``Cnn/<policy>_r<rep>[_a<attempt>].npz`` (policy steps plus a 60 Hz state
stream through the hold and the release, tagged by phase), a ``.json`` summary, a ``.mp4``
(drive back to release) and a row in ``trials.csv``. ``manifest.json`` lists every attempt;
rerunning with the same ``--session`` resumes at the first trial not yet done.

    python -m real_robot_exps.policy_eval_session --sysid <ckpt> --wide <ckpt> --session lab01
    python -m real_robot_exps.policy_eval_session --sysid <ckpt> --wide <ckpt> --mock --mock-gripper --no-video
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from real_robot_exps.field_session import Console, Proc, git_state, now_utc, read_json, write_json
from real_robot_exps.pro_robot_interface import KHZ_LOG_COLUMNS
from real_robot_exps.scripted_policies import StraightPullPolicy
from real_robot_exps.rl_policy_env import (
    HarvestPolicy,
    KeypressStop,
    end_control_safely,
    is_reflex_error,
    new_rollout_log,
    run_rollout,
    snapshot_record,
)
from real_robot_exps.rl_policy_session import (
    REPO_ROOT,
    GripperError,
    PolicySession,
    add_run_args,
    build_env,
)

CHECKPOINT_POLICIES = ("sysid", "wide")
POLICY_NAMES = CHECKPOINT_POLICIES + ("straight",)  # straight: scripted pull along gravity (scripted_policies)
OUTCOMES = {
    "d": "detached",
    "n": "not_detached",
    "b": "spur_or_branch_broke",
    "s": "apple_slipped",
    "o": "other",
    "x": "aborted",
}
CSV_FIELDS = (
    "setup", "policy", "rep", "attempt", "outcome", "note", "end_reason", "n_steps", "duration_s",
    "detach_step", "peak_force_n", "peak_force_raw_n", "peak_torque_nm", "start_err_mm", "start_err_deg", "t_start", "npz",
)


def checkpoint_hash(path: Path) -> str:
    """sha256 over every file in the checkpoint dir (agent.pt + meta.json), in name order."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.iterdir() if p.is_file()):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def policy_order(setup_index: int, names: tuple[str, ...] = POLICY_NAMES) -> tuple[str, ...]:
    """Blocked order, rotated by setup so every policy goes first equally often
    (3 policies: C01 sysid-wide-straight, C02 wide-straight-sysid, C03 straight-sysid-wide, ...)."""
    k = (setup_index - 1) % len(names)
    return tuple(names[k:]) + tuple(names[:k])


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


class DetachDetector:
    """Auto-stop on detachment, called as ``should_stop()`` before every policy step.

    Detachment shows on the wrist F/T as a sudden drop (the force then settles at the apple's
    weight plus swing, several N, not zero): the ``smooth``-step mean of |F| falls to at most
    ``1 - drop`` of its maximum over the previous ``window`` steps, that maximum being at least
    ``arm_n``. Tuned on the first 7 lab runs (trial01, test02): it fired 3-7 steps after the
    release in all of them and never before. ``hold_steps`` more policy steps run after it fires
    (training freezes 20 steps after its detach criterion; 0 stops at once)."""

    def __init__(self, log: dict, *, arm_n: float = 5.0, drop: float = 0.45, window: int = 6,
                 smooth: int = 3, hold_steps: int = 0):
        self.log = log
        self.arm_n, self.drop, self.window, self.smooth, self.hold_steps = arm_n, drop, window, smooth, hold_steps
        self.means: list[float] = []
        self.fired_at: int | None = None

    def __call__(self) -> bool:
        ft = self.log.get("force_torque", [])
        while len(self.means) < len(ft):  # one smoothed value per logged step
            t = len(self.means)
            recent = [float(np.linalg.norm(f[:3])) for f in ft[max(0, t - self.smooth + 1): t + 1]]
            self.means.append(sum(recent) / len(recent))
            if self.fired_at is None and t >= 1:
                ref = max(self.means[max(0, t - self.window): t])
                if ref >= self.arm_n and self.means[t] <= (1.0 - self.drop) * ref:
                    self.fired_at = t
                    self.log["detach_step"] = t
        return self.fired_at is not None and len(self.means) - 1 >= self.fired_at + self.hold_steps


class StateSampler:
    """Records ``robot.get_state_snapshot()`` at ``rate_hz`` in a thread, tagged with the
    current ``phase``. Only meaningful in torque mode: outside it the snapshot is not refreshed."""

    def __init__(self, robot, rate_hz: float = 60.0):
        self.robot = robot
        self.period = 1.0 / rate_hz
        self.phase = "hold"
        self.rows: list[tuple[str, dict]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.rows.append((self.phase, snapshot_record(self.robot.get_state_snapshot())))
            except Exception:  # a stopped arm: keep what was recorded
                return
            self._stop.wait(self.period)

    def stop(self) -> list[tuple[str, dict]]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.rows


class EvalSession:
    def __init__(self, args, console: Console | None = None, *, policies: dict, env, video_cmd=None):
        self.args = args
        self.console = console or Console()
        self.policies = policies  # name -> HarvestPolicy
        self.env = env
        self.dir = Path(args.root).expanduser() / args.session
        args.log_dir = str(self.dir)  # PolicySession puts the gripper stack log here
        self.grip = PolicySession(args, self.console, env=env)
        self.manifest_path = self.dir / "manifest.json"
        self.manifest: dict[str, Any] = {}
        self.setups = load_setups(args.setups) if args.setups else []
        self.video_cmd = video_cmd or (lambda stem: [sys.executable, "-m", "real_robot_exps.trial_video", "--out", str(stem)])
        self._video: Proc | None = None
        self._sampler: StateSampler | None = None

    # ------------------------------------------------------------------ bookkeeping

    def open_manifest(self) -> None:
        checkpoints = {
            name: {"path": str(Path(getattr(self.args, name)).expanduser().resolve()),
                   "sha256": checkpoint_hash(Path(getattr(self.args, name)).expanduser())}
            for name in CHECKPOINT_POLICIES if name in self.policies
        }
        scripted = {name: p.params() for name, p in self.policies.items() if hasattr(p, "params")}
        existing = read_json(self.manifest_path)
        if existing is not None:
            for name, ck in checkpoints.items():
                if name in existing["checkpoints"] and existing["checkpoints"][name]["sha256"] != ck["sha256"]:
                    raise RuntimeError(
                        f"session {self.args.session} was run with a different {name} checkpoint "
                        f"({existing['checkpoints'][name]['path']}); use a new --session"
                    )
            for name, params in scripted.items():
                if existing.get("scripted", {}).get(name, params) != params:
                    raise RuntimeError(f"session {self.args.session} ran {name} with {existing['scripted'][name]}, "
                                       f"not {params}; use a new --session")
            existing["checkpoints"] = existing["checkpoints"] | checkpoints
            existing["scripted"] = existing.get("scripted", {}) | scripted
            self.manifest = existing
            self.console.say(f"Resuming session {self.dir} ({len(self.done())} trials done)")
            return
        self.manifest = {
            "created": now_utc(),
            "checkpoints": checkpoints,
            "scripted": scripted,
            "action_bounds": {name: dataclasses.asdict(p.action_bounds) if dataclasses.is_dataclass(p.action_bounds)
                              else str(p.action_bounds) for name, p in self.policies.items()},
            "git": git_state(REPO_ROOT),
            "args": {k: v for k, v in vars(self.args).items()},
            "n_setups": self.args.setups_total,
            "reps": self.args.reps,
            "attempts": [],
        }
        self.save_manifest()
        self.console.say(f"New session {self.dir}")

    def save_manifest(self) -> None:
        write_json(self.manifest_path, self.manifest)

    def done(self) -> set[tuple[int, str, int]]:
        return {(a["setup"], a["policy"], a["rep"]) for a in self.manifest["attempts"] if a["outcome"] != "aborted"}

    def attempts_of(self, setup: int, policy: str, rep: int) -> int:
        return sum(1 for a in self.manifest["attempts"] if (a["setup"], a["policy"], a["rep"]) == (setup, policy, rep))

    def pending(self, setup: int) -> list[tuple[str, int]]:
        done = self.done()
        return [(p, r) for p in self.order(setup) for r in range(1, self.args.reps + 1) if (setup, p, r) not in done]

    def order(self, setup: int) -> tuple[str, ...]:
        return policy_order(setup, tuple(n for n in POLICY_NAMES if n in self.args.policies))

    def setup_dir(self, setup: int) -> Path:
        return self.dir / f"C{setup:02d}"

    # ------------------------------------------------------------------ robot helpers

    @property
    def robot(self):
        return self.env.connect()

    def wait_until_controllable(self) -> None:
        """After a manual-mode switch: an idle control session only starts in execution mode."""
        c = self.console
        while True:
            try:
                self.robot.refresh_state_snapshot()
                return
            except Exception as exc:
                c.say(f"!! The arm does not accept control: {exc}")
                c.say("   Check: execution mode (not manual), user stop released, joints unlocked in Desk.")
                try:
                    self.robot.error_recovery()
                except Exception as rec_exc:
                    c.say(f"   (automatic error recovery failed: {rec_exc})")
                if c.choose("Then:", {"r": "check again", "q": "quit"}, default="r") == "q":
                    raise KeyboardInterrupt

    def hand_guide(self, prompt: str) -> None:
        end_control_safely(self.robot, say=self.console.say)  # hand-guiding needs torque mode off
        self.console.enter(f"Switch to manual mode, {prompt}, switch back to execution mode, hands off")
        self.wait_until_controllable()

    def drive_back(self, q0: list[float]) -> None:
        c = self.console
        while True:
            choice = c.choose("Back to the start pose:",
                              {"d": "drive back now (path clear, hands off)", "h": "hand-guide clear first"}, default="d")
            if choice == "h":
                self.hand_guide("move the arm clear of the plant")
            end_control_safely(self.robot, say=c.say)
            try:
                self.robot.move_to_joint_positions(np.asarray(q0), duration_sec=self.args.drive_back_s)
                return
            except Exception as exc:
                c.say(f"!! drive back failed: {exc}")
                end_control_safely(self.robot, say=c.say)
                try:
                    self.robot.error_recovery()
                except Exception as rec_exc:
                    c.say(f"   (automatic error recovery failed: {rec_exc}; clear it in Desk)")

    def close_gripper(self) -> None:
        """Close and confirm, until the operator accepts the grasp. Calibrates F/T (gripper free) first."""
        c = self.console
        while True:
            c.enter("Put the apple back on its stem, between the OPEN fingers, not touching them; hands off")
            c.say(f"F/T bias (gripper free): {np.round(self.env.calibrate_ft_bias(), 3)}")
            if self.args.no_gripper:
                c.enter("--no-gripper: grasp the apple yourself, then hands off the arm")
            try:
                self.grip.gripper("close")
            except GripperError as exc:
                c.say(f"!! close failed: {exc}")
                if c.choose("What now?", {"g": "restart the gripper controller, then retry", "r": "retry"},
                            default="g") == "g":
                    self.grip.ensure_gripper_stack(force_restart=True)
                continue
            time.sleep(0.0 if self.args.mock_gripper or self.args.no_gripper else 2.0)
            if c.yes("Is the apple within the grasp and held firmly?", default=True):
                return
            self.open_gripper()

    def open_gripper(self) -> None:
        c = self.console
        while True:
            try:
                self.grip.gripper("open")
                return
            except GripperError as exc:
                c.say(f"!! open failed: {exc}. Release it with: {self.grip.manual_release}")
                if c.choose("Then:", {"r": "try again", "c": "it is open, continue"}, default="r") == "c":
                    self.grip.gripper_closed = False
                    return

    def start_video(self, stem: Path) -> None:
        if self.args.no_video:
            return
        try:
            self._video = Proc("video", self.video_cmd(stem), stem.parent / "video.log", cwd=REPO_ROOT)
            time.sleep(1.0)
            if not self._video.alive():
                self.console.say(f"!! video recorder exited (see {stem.parent / 'video.log'}); continuing without video")
                self._video = None
        except Exception as exc:
            self.console.say(f"!! video recorder failed to start ({exc}); continuing without video")
            self._video = None

    def stop_video(self) -> None:
        if self._video is not None:
            self._video.stop(timeout_s=10.0)
            self._video = None

    # ------------------------------------------------------------------ trial

    def setup_info(self, setup: int) -> dict:
        path = self.setup_dir(setup) / "setup.json"
        info = read_json(path)
        c = self.console
        if info is None:
            row = self.setups[setup - 1] if setup <= len(self.setups) else {}
            if row:
                c.say(f"Setup C{setup:02d} from {self.args.setups}: {row}")
            info = dict(row) if row and c.yes("Use it?", default=True) else None
            while True:
                if info is None:
                    info = {"spur_id": self._required("spur id"),
                            "apple_id": self._required("apple id"),
                            "primary_spur_angle_deg": c.number("primary-spur angle", "deg", 0, 90, True),
                            "spur_stem_angle_deg": c.number("spur-stem angle", "deg", 0, 90, True)}
                repeats = self.same_structure(setup, info)
                if not repeats:
                    break
                c.say(f"!! Same structure as {', '.join(repeats)}: {describe_structure(info)}")
                if c.yes("Use it anyway (a repeat of that structure)?", default=False):
                    break
                info = None  # enter it again
            info["notes"] = c.ask("  setup notes (optional): ")
            info["created"] = now_utc()
            write_json(path, info)
        c.say(f"Setup C{setup:02d}: {describe_structure(info)}")
        return info

    def _required(self, label: str) -> str:
        while True:
            value = self.console.ask(f"  {label}: ")
            if value:
                return value
            self.console.say("    required")

    def same_structure(self, setup: int, info: dict) -> list[str]:
        """Other setups of this session with the same spur, apple and both angles."""
        key = structure_key(info)
        out = []
        for other in sorted(self.dir.glob("C*/setup.json")):
            if other.parent.name == f"C{setup:02d}":
                continue
            if structure_key(read_json(other) or {}) == key:
                out.append(other.parent.name)
        return out

    def record_start_pose(self, setup: int, info: dict) -> None:
        self.hand_guide("hand-guide the OPEN gripper around the apple (not touching it)")
        snap = self.robot.get_state_snapshot()
        rec = snapshot_record(snap)
        info.update(q0=rec["joint_pos"].tolist(), start_tcp_pos=rec["tcp_pos"].tolist(),
                    start_tcp_quat=rec["tcp_quat"].tolist(), q0_recorded=now_utc())
        write_json(self.setup_dir(setup) / "setup.json", info)
        self.console.say(f"Start pose recorded: TCP {np.round(rec['tcp_pos'], 4).tolist()} m")

    def run_policy(self, name: str, log: dict) -> bool:
        """True if torque mode is still holding the arm afterwards (no reflex)."""
        c = self.console
        allow_ood = self.args.allow_ood
        while True:
            obs, _ = self.env.reset()
            detach = DetachDetector(log, arm_n=self.args.detach_arm_n, drop=self.args.detach_drop,
                                    hold_steps=self.args.detach_hold_steps)
            auto_stopped = False
            with KeypressStop() as key:
                def stop() -> bool:
                    nonlocal auto_stopped
                    if key():
                        return True
                    # always detect (detach_step bounds the peak force); stop only with auto-stop on
                    if detach() and not self.args.no_auto_stop:
                        auto_stopped = True
                        return True
                    return False

                try:
                    ran = run_rollout(self.policies[name], self.env, obs, self.args.steps or self.env.max_episode_steps,
                                      log, allow_ood=allow_ood, say=self.say_step, should_stop=stop)
                except RuntimeError as exc:
                    if not is_reflex_error(exc):
                        raise
                    c.say(f"!! Policy run ended by a reflex: {exc}")
                    log["end_reason"] = f"reflex: {exc}"
                    return False
            if auto_stopped:
                log["end_reason"] = "auto_detach"  # run_rollout calls every should_stop stop "operator"
                c.say(f"Detachment detected at step {detach.fired_at}: run stopped")
            if ran:
                return True
            choice = c.choose("Start pose refused as out of distribution.",
                              {"a": "run anyway", "s": "skip: record this attempt as aborted"}, default="s")
            if choice == "s":
                log["end_reason"] = "ood_refused"
                return True
            allow_ood = True

    def say_step(self, text: str) -> None:
        if not text.startswith("step ") or self.args.verbose:
            self.console.say(text)

    def run_trial(self, setup: int, info: dict, name: str, rep: int, at_q0: bool) -> dict:
        c = self.console
        attempt = self.attempts_of(setup, name, rep) + 1
        stem = self.setup_dir(setup) / (f"{name}_r{rep}" + (f"_a{attempt}" if attempt > 1 else ""))
        c.banner(f"C{setup:02d}  {name}  rep {rep}/{self.args.reps}" + (f"  (attempt {attempt})" if attempt > 1 else ""))
        log = new_rollout_log()
        record: dict[str, Any] = {"setup": setup, "policy": name, "rep": rep, "attempt": attempt,
                                  "checkpoint": self.manifest["checkpoints"].get(name, {}).get("path", f"scripted:{name}"),
                                  "setup_info": info,
                                  "t_start": now_utc(), "outcome": "aborted", "note": ""}
        rows: list[tuple[str, dict]] = []
        try:
            self.start_video(stem)
            if not at_q0:
                self.drive_back(info["q0"])
            self.close_gripper()
            self.env.set_policy(self.policies[name])
            c.enter(f"Hands off. Run {name} (rep {rep})? Any key stops it")
            holding = self.run_policy(name, log)
            record["start_pose"] = self.env.start_pose.tolist() if self.env.start_pose is not None else None
            if holding:
                self._sampler = StateSampler(self.robot, self.args.state_rate_hz)
            if log.get("end_reason") == "ood_refused":
                record["outcome"] = "aborted"
            else:
                key = c.choose("Outcome?", {k: v.replace("_", " ") for k, v in OUTCOMES.items()},
                               default="d" if log.get("end_reason") == "auto_detach" else None)
                record["outcome"] = OUTCOMES[key]
                record["note"] = c.ask("Note (optional): ") if key != "o" else self._required_note()
            if record["outcome"] == "detached":
                c.enter("Hold the apple; Enter opens the gripper")
            else:
                c.enter("Enter opens the gripper")
            if self._sampler is not None:
                self._sampler.phase = "release"
            self.open_gripper()
            time.sleep(1.0)  # keep recording while the fingers open
        except BaseException as exc:
            record["outcome"] = "aborted"
            log.setdefault("end_reason", f"interrupted: {type(exc).__name__}: {exc}")
            raise
        finally:
            # Ctrl+C is ignored until the trial is saved: a second one while torque mode ends (and the
            # 1 kHz log comes back) lost test04's data. The e-stop is unaffected.
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                c.say("Ending torque mode and saving the trial (Ctrl+C is ignored until saved)...")
                if self._sampler is not None:
                    rows = self._sampler.stop()
                    self._sampler = None
                try:
                    end_control_safely(self.robot, say=c.say)
                except Exception as exc:  # still save what was recorded
                    c.say(f"!! ending torque mode failed: {exc}")
                    log.setdefault("end_reason", f"end_control failed: {exc}")
                record["timing"] = getattr(self.robot, "last_timing", None)
                khz = getattr(self.robot, "last_khz_log", None)
                if khz is not None and len(khz):
                    log["khz"] = khz
                    log["raw_ft_t"] = khz[:, 0]
                    log["raw_ft"] = -khz[:, 1:7]  # obs sign (plant-on-robot), like state_force_torque
                self.say_timing(record["timing"])
                self.stop_video()
                self.save_trial(stem, record, log, rows)
            finally:
                signal.signal(signal.SIGINT, previous)
        return record

    def say_timing(self, t: dict | None) -> None:
        """One line on the 1 kHz loop of the torque session that just ended."""
        if not t or not t.get("cycles"):
            return
        stale = 100.0 * t["stale_torque_cycles"] / t["cycles"]
        self.console.say(
            f"1 kHz loop: {t['cycles']} cycles, mean {t['mean_dt_ms']:.3f} ms, max {t['max_dt_ms']:.2f} ms, "
            f"{t['late_cycles']} late (>1.5 ms), torques reused {stale:.0f}% of cycles, "
            f"compute {t['compute_iterations']} iterations, min success rate {t['min_success_rate']:.3f}, "
            f"rate limit {t.get('max_torque_delta_nm', 0.2):g} Nm/ms")

    def _required_note(self) -> str:
        while True:
            note = self.console.ask("What happened? (required for 'other'): ")
            if note:
                return note

    def save_trial(self, stem: Path, record: dict, log: dict, rows: list[tuple[str, dict]]) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        record["end_reason"] = log.get("end_reason", "")
        record["t_end"] = now_utc()
        n = len(log["t"])
        record["n_steps"] = n
        record["duration_s"] = float(log["t"][-1]) if n else 0.0
        ft = np.asarray(log.get("force_torque", np.zeros((0, 6))))
        # Peaks up to detachment when it was detected: the apple swinging in the fingers afterwards can
        # load the wrist more than the pull did.
        detach = log.get("detach_step")
        record["detach_step"] = detach
        upto = ft[: detach + 1] if detach is not None else ft
        record["peak_force_n"] = float(np.linalg.norm(upto[:, :3], axis=1).max()) if len(upto) else None
        record["peak_torque_nm"] = float(np.linalg.norm(upto[:, 3:6], axis=1).max()) if len(upto) else None
        raw_t, raw = log.get("raw_ft_t"), log.get("raw_ft")
        t_mono = log.get("t_mono", [])
        if raw is not None and len(t_mono):
            t_end = t_mono[detach] if detach is not None else t_mono[-1]
            sel = (raw_t >= t_mono[0] - 1.0 / 60.0) & (raw_t <= t_end)  # the policy phase (first step's period too)
            record["peak_force_raw_n"] = float(np.linalg.norm(raw[sel, :3], axis=1).max()) if sel.any() else None
        start, q = record.get("start_pose"), record["setup_info"]
        if start is not None and "start_tcp_pos" in q:
            record["start_err_mm"] = 1000 * float(np.linalg.norm(np.subtract(start[:3], q["start_tcp_pos"])))
            record["start_err_deg"] = quat_angle_deg(np.asarray(start[3:7]), np.asarray(q["start_tcp_quat"]))
        state_keys = [k for k in ("t_mono", "t_wall", "tcp_pos", "tcp_quat", "force_torque", "joint_pos",
                                  "joint_vel", "tau_ext") if k in log or any(k in r for _, r in rows)]
        arrays: dict[str, Any] = {k: np.asarray(log[k]) for k in
                                  ("obs", "action", "env_action", "vic_action", "tcp_advance_m", "t") if log.get(k)}
        phases = ["policy"] * n + [p for p, _ in rows]
        if raw is not None:
            arrays["raw_ft_t"], arrays["raw_ft"] = np.asarray(raw_t), np.asarray(raw, dtype=np.float32)
        if log.get("khz") is not None:
            arrays["khz_log"] = np.asarray(log["khz"], dtype=np.float64)
            arrays["khz_columns"] = np.asarray(KHZ_LOG_COLUMNS)
        if phases:
            arrays["state_phase"] = np.asarray(phases)
            for k in state_keys:
                arrays[f"state_{k}"] = np.asarray(list(log.get(k, [])) + [r[k] for _, r in rows])
        record["npz"] = str(stem.with_suffix(".npz")) if arrays else None
        if arrays:
            np.savez(stem.with_suffix(".npz"), **arrays)
        if not self.args.no_video and stem.with_suffix(".mp4").exists():
            record["video"] = str(stem.with_suffix(".mp4"))
        write_json(stem.with_suffix(".json"), record)
        self.manifest["attempts"].append(record)
        self.save_manifest()
        csv_path = self.dir / "trials.csv"
        new = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(record)
        self.console.say(f"Saved {stem.name}: {record['outcome']}, {n} steps, peak |F| "
                         f"{record['peak_force_n'] if record['peak_force_n'] is None else round(record['peak_force_n'], 1)} N")

    # ------------------------------------------------------------------ driver

    def run_setup(self, setup: int) -> None:
        c = self.console
        todo = self.pending(setup)
        if not todo:
            return
        c.banner(f"setup C{setup:02d} of {self.args.setups_total}: {len(todo)} trials to go "
                 f"(order {' then '.join(self.order(setup))})")
        info = self.setup_info(setup)
        at_q0 = False
        if "q0" not in info:
            c.enter("Build this setup on the proxy (apple on its stem)")
            self.record_start_pose(setup, info)
            at_q0 = True
        else:
            c.say("Start pose already recorded for this setup; the robot drives back to it.")
        for name, rep in todo:
            while True:
                try:
                    record = self.run_trial(setup, info, name, rep, at_q0)
                except KeyboardInterrupt:  # Ctrl+C ends only this trial; run_trial saved it as aborted
                    c.say("\nTrial interrupted (saved as an aborted attempt).")
                    record = {"outcome": "aborted"}
                at_q0 = False
                if record["outcome"] != "aborted":
                    break
                choice = c.choose("Attempt aborted.", {"r": "retry this trial now", "s": "skip it for now (it stays pending)",
                                                       "q": "quit the session"}, default="r")
                if choice == "q":
                    raise KeyboardInterrupt  # main() ends the session and says how to resume
                if choice == "s":
                    c.say(f"Skipped {name} rep {rep}; it is still pending and comes back on resume.")
                    break

    def run(self) -> int:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.open_manifest()
        self.grip.ensure_gripper_stack()
        try:
            for setup in range(1, self.args.setups_total + 1):
                self.run_setup(setup)
            self.console.say(f"All {self.args.setups_total} setups done. Summary: "
                             f"python -m real_robot_exps.policy_eval_summary {self.dir}")
            return 0
        finally:
            self.stop_video()
            self.env.close()
            released = self.grip.release() if self.grip.gripper_closed else True
            if released:
                self.grip.air_off()
                if self.grip._stack is not None:
                    self.grip._stack.stop()


STRUCTURE_FIELDS = ("spur_id", "apple_id", "primary_spur_angle_deg", "spur_stem_angle_deg")


def structure_key(info: dict) -> tuple:
    """What makes two setups the same structure (ids compared case- and space-insensitively)."""
    norm = lambda v: str(v).strip().lower() if isinstance(v, str) else (float(v) if v is not None else None)
    return tuple(norm(info.get(k)) for k in STRUCTURE_FIELDS)


def describe_structure(info: dict) -> str:
    angle = lambda k: f"{info[k]:g}" if isinstance(info.get(k), (int, float)) else "?"
    return (f"spur {info.get('spur_id', info.get('spur', '?'))}, apple {info.get('apple_id', '?')}, "
            f"primary-spur {angle('primary_spur_angle_deg')} deg, spur-stem {angle('spur_stem_angle_deg')} deg")


def load_setups(path: str) -> list[dict]:
    """CSV with columns spur_id, apple_id, primary_spur_angle_deg, spur_stem_angle_deg; row n is setup Cn."""
    with Path(path).expanduser().open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [{"spur_id": r["spur_id"].strip(), "apple_id": r["apple_id"].strip(),
             "primary_spur_angle_deg": float(r["primary_spur_angle_deg"]),
             "spur_stem_angle_deg": float(r["spur_stem_angle_deg"])} for r in rows]


def build_parser() -> argparse.ArgumentParser:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sysid", required=True, help="Sys-ID DR checkpoint dir")
    p.add_argument("--wide", required=True, help="Wide DR checkpoint dir")
    p.add_argument("--session", default=stamp, help="session name; an existing one is resumed")
    p.add_argument("--root", default="~/policy_eval")
    p.add_argument("--setups-total", type=int, default=45, help="number of setups (C01..Cnn)")
    p.add_argument("--setups", default=None,
                   help="CSV: spur_id, apple_id, primary_spur_angle_deg, spur_stem_angle_deg (row n = Cn)")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--steps", type=int, default=None, help="step cap (default: the checkpoint's episode length)")
    p.add_argument("--drive-back-s", type=float, default=5.0, help="duration of the joint move back to q0")
    p.add_argument("--state-rate-hz", type=float, default=60.0, help="hold/release state sampling rate")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--policies", nargs="+", choices=POLICY_NAMES, default=list(POLICY_NAMES),
                   help="arms to run (default all three: sysid, wide, straight)")
    p.add_argument("--straight-speed-mm", type=float, default=1.05, help="straight pull: target speed, mm per 60 Hz step (sim baseline)")
    p.add_argument("--straight-k-lin", type=float, default=400.0, help="straight pull: translational stiffness (sim baseline)")
    p.add_argument("--straight-k-ang", type=float, default=40.0, help="straight pull: rotational stiffness (sim baseline)")
    p.add_argument("--straight-zeta", type=float, default=0.9, help="straight pull: damping ratio (sim baseline)")
    p.add_argument("--no-auto-stop", action="store_true", help="only a keypress ends a run (no detach detection)")
    p.add_argument("--detach-arm-n", type=float, default=5.0, help="auto-stop: |F| must have reached this first")
    p.add_argument("--detach-drop", type=float, default=0.45, help="auto-stop: fractional |F| drop that means detached")
    p.add_argument("--detach-hold-steps", type=int, default=0, help="auto-stop: policy steps to run after detection")
    p.add_argument("--verbose", action="store_true", help="print every policy step")
    add_run_args(p)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policies = {}
    for name in CHECKPOINT_POLICIES:  # loaded even when not run: sysid's contract is the baseline's too
        try:
            policies[name] = HarvestPolicy(getattr(args, name))
        except RuntimeError as exc:  # rl_policy_env.load_actor_checkpoint's contract checks
            print(f"Refusing {name} checkpoint: {exc}")
            return 2
    sysid = policies["sysid"]
    policies["straight"] = StraightPullPolicy(
        sysid.action_bounds, sysid.max_episode_steps, speed_mm_per_step=args.straight_speed_mm,
        k_lin=args.straight_k_lin, k_ang=args.straight_k_ang, zeta=args.straight_zeta)
    policies = {name: p for name, p in policies.items() if name in args.policies}
    session = EvalSession(args, policies=policies, env=build_env(args, sysid))
    try:
        return session.run()
    except (KeyboardInterrupt, EOFError):
        print(f"\nStopped. Everything recorded is saved; resume with the same --session {args.session}")
        return 130


if __name__ == "__main__":
    sys.exit(main())
