import argparse
import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from real_robot_exps.field_session import Console
from real_robot_exps.policy_eval_session import EvalSession, build_parser, policy_order
from real_robot_exps.pro_robot_interface import StateSnapshot
from real_robot_exps.rl_policy_env import snapshot_record

REFLEX = RuntimeError("libfranka: Move command aborted: motion aborted by reflex! [\"cartesian_reflex\"]")


class ScriptedConsole(Console):
    def __init__(self, answers):
        self.answers = list(answers)
        self.output = []
        super().__init__(input_fn=self._next, print_fn=lambda *a, **k: self.output.append(" ".join(map(str, a))))

    def _next(self, prompt):
        self.output.append(prompt)
        time.sleep(0.01)  # lets the state sampler take a few hold/release samples
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def _snap(q=0.1, fz=None):
    z = torch.zeros
    ft = torch.tensor([3.0, 4.0, 0.0, 0.0, 0.0, 0.5]) if fz is None else torch.tensor([0.0, 0.0, fz, 0.0, 0.0, 0.1])
    return StateSnapshot(torch.tensor([0.4, 0.0, 0.3]), torch.tensor([1.0, 0.0, 0.0, 0.0]), z(3), z(3),
                         ft, torch.full((7,), q), z(7), z(7), z(7), z(7), z(7), z(6, 7), z(7, 7))


class FakeRobot:
    def __init__(self, calls):
        self.calls = calls
        self.refresh_errors = []

    def end_control(self):
        self.calls.append("end_control")

    def error_recovery(self):
        self.calls.append("error_recovery")

    def refresh_state_snapshot(self):
        self.calls.append("refresh")
        if self.refresh_errors:
            raise self.refresh_errors.pop(0)

    def get_state_snapshot(self):
        return _snap()

    def move_to_joint_positions(self, q, duration_sec):
        self.calls.append(("move", tuple(np.round(q, 3)), duration_sec))


class FakeEnv:
    def __init__(self, calls):
        self.calls = calls
        self.robot = FakeRobot(calls)
        self.action_bounds = SimpleNamespace(max_advance_m=0.0)
        self.max_episode_steps = 250
        self.start_pose = None
        self.step_error = None
        self.policy = None
        self.force_profile = None  # per-step |Fz|; default: a constant 5 N
        self._t = 0

    def connect(self):
        return self.robot

    def calibrate_ft_bias(self):
        self.calls.append("calibrate")
        return [0.0] * 6

    def set_policy(self, policy):
        self.policy = policy.name
        self.calls.append(("policy", policy.name))

    def reset(self):
        self._t = 0
        self.calls.append("reset")
        self.start_pose = torch.tensor([0.401, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0])
        return np.zeros(40, dtype=np.float32), {}

    def step(self, action):
        self.calls.append("step")
        if self.step_error is not None:
            raise self.step_error
        fz = None
        if self.force_profile is not None:
            fz = self.force_profile[min(self._t, len(self.force_profile) - 1)]
        self._t += 1
        return np.zeros(40, dtype=np.float32), 0.0, False, False, {
            "vic_action": np.zeros(19), "env_action": np.zeros(13), "tcp_advance_m": 0.0,
            "state": snapshot_record(_snap(fz=fz))}

    def close(self):
        self.calls.append("env_close")


class FakePolicy:
    def __init__(self, name, ood=()):
        self.name = name
        self.ood = list(ood)
        self.action_bounds = SimpleNamespace(max_advance_m=0.0)

    def out_of_distribution(self, obs):
        return self.ood.pop(0) if self.ood else []

    def reset(self):
        pass

    def act(self, obs):
        return torch.zeros(13)


class FakeScripted(FakePolicy):
    def __init__(self):
        super().__init__("straight")

    def params(self):
        return {"type": "straight_pull", "speed_mm_per_step": 1.05, "k_lin": 400.0, "k_ang": 40.0, "zeta": 0.9}


# setup entry (spur id, apple id, primary-spur angle, spur-stem angle, notes), build, hand-guide,
# then per trial: [drive back], place apple, held, run, outcome, note, open
FIRST = ["S1", "A1", "45", "0", "", "", ""]
TRIAL_AT_Q0 = ["", "y", "", "d", "", ""]
TRIAL = [""] + TRIAL_AT_Q0


class EvalSessionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        for name in ("sysid", "wide"):
            (self.tmp / name).mkdir()
            (self.tmp / name / "agent.pt").write_bytes(name.encode())
        sleep = patch("real_robot_exps.policy_eval_session.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def _args(self, **overrides):
        args = build_parser().parse_args([
            "--sysid", str(self.tmp / "sysid"), "--wide", str(self.tmp / "wide"), "--session", "s",
            "--root", str(self.tmp / "runs"), "--setups-total", "1", "--reps", "1", "--steps", "3",
            "--mock-gripper", "--no-video", "--policies", "sysid", "wide",
        ])
        for k, v in overrides.items():
            setattr(args, k, v)
        return args

    def _session(self, answers, *, ood=(), **overrides):
        calls = []
        env = FakeEnv(calls)
        session = EvalSession(self._args(**overrides), ScriptedConsole(answers),
                              policies={"sysid": FakePolicy("sysid", ood), "wide": FakePolicy("wide")}, env=env)
        real = session.grip.gripper

        def gripper(mode):
            calls.append(mode)
            real(mode)

        session.grip.gripper = gripper
        return session, calls

    def _manifest(self):
        return json.loads((self.tmp / "runs" / "s" / "manifest.json").read_text())

    def test_one_setup_runs_both_policies_blocked_and_records_everything(self):
        answers = FIRST + TRIAL_AT_Q0 + ["", "", "y", "", "n", "", ""]
        session, calls = self._session(answers)
        self.assertEqual(session.run(), 0)
        attempts = self._manifest()["attempts"]
        self.assertEqual([(a["policy"], a["outcome"]) for a in attempts], [("sysid", "detached"), ("wide", "not_detached")])
        # hand-guided once; the second trial drives back to the recorded q0
        self.assertEqual(calls.count("refresh"), 1)
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0] == "move"], [("move", (0.1,) * 7, 5.0)])
        self.assertLess(calls.index("calibrate"), calls.index("close"))
        setup = json.loads((self.tmp / "runs" / "s" / "C01" / "setup.json").read_text())
        self.assertEqual((setup["spur_id"], setup["apple_id"], setup["primary_spur_angle_deg"], setup["spur_stem_angle_deg"]),
                         ("S1", "A1", 45.0, 0.0))
        data = np.load(self.tmp / "runs" / "s" / "C01" / "sysid_r1.npz")
        self.assertEqual(data["action"].shape, (3, 13))
        phases = list(data["state_phase"])
        self.assertEqual(phases[:3], ["policy"] * 3)
        self.assertIn("hold", phases)
        self.assertEqual(data["state_force_torque"].shape, (len(phases), 6))
        self.assertAlmostEqual(attempts[0]["peak_force_n"], 5.0, places=5)
        self.assertAlmostEqual(attempts[0]["start_err_mm"], 1.0, places=3)
        self.assertEqual(attempts[0]["end_reason"], "step_cap")
        with (self.tmp / "runs" / "s" / "trials.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_a_repeated_structure_is_flagged_and_can_be_reentered(self):
        # C01 as usual; C02 first typed as the same structure (spur ids compared case-insensitively),
        # refused, then entered as a different one
        c02 = ["s1", "A1", "45", "0", "n", "S2", "A1", "45", "0", "", "", ""]
        session, _ = self._session(FIRST + TRIAL_AT_Q0 + TRIAL + c02 + TRIAL_AT_Q0 + TRIAL, setups_total=2)
        self.assertEqual(session.run(), 0)
        self.assertTrue(any("Same structure as C01" in line for line in session.console.output))
        c02_setup = json.loads((self.tmp / "runs" / "s" / "C02" / "setup.json").read_text())
        self.assertEqual(c02_setup["spur_id"], "S2")

    def test_a_repeat_can_be_kept_on_purpose(self):
        c02 = ["S1", "A1", "45", "0", "y", "", "", ""]
        session, _ = self._session(FIRST + TRIAL_AT_Q0 + TRIAL + c02 + TRIAL_AT_Q0 + TRIAL, setups_total=2)
        self.assertEqual(session.run(), 0)
        self.assertEqual(json.loads((self.tmp / "runs" / "s" / "C02" / "setup.json").read_text())["spur_id"], "S1")

    def test_first_policy_rotates_between_setups(self):
        self.assertEqual(policy_order(1), ("sysid", "wide", "straight"))
        self.assertEqual(policy_order(2), ("wide", "straight", "sysid"))
        self.assertEqual(policy_order(3), ("straight", "sysid", "wide"))
        self.assertEqual(policy_order(4), policy_order(1))
        self.assertEqual(policy_order(2, ("sysid", "wide")), ("wide", "sysid"))

    def test_three_arms_run_blocked_with_the_scripted_baseline_recorded(self):
        session, calls = self._session(FIRST + TRIAL_AT_Q0 + TRIAL + TRIAL, policies=["sysid", "wide", "straight"])
        session.policies["straight"] = FakeScripted()
        self.assertEqual(session.run(), 0)
        m = self._manifest()
        self.assertEqual([a["policy"] for a in m["attempts"]], ["sysid", "wide", "straight"])
        self.assertEqual(m["attempts"][2]["checkpoint"], "scripted:straight")
        self.assertEqual(m["scripted"]["straight"]["k_lin"], 400.0)
        self.assertNotIn("straight", m["checkpoints"])

    def test_resume_picks_up_at_the_next_trial_and_drives_back_first(self):
        session, _ = self._session(FIRST + TRIAL_AT_Q0)  # EOF at the second trial's drive-back prompt
        with self.assertRaises(EOFError):
            session.run()
        attempts = self._manifest()["attempts"]
        self.assertEqual([(a["policy"], a["outcome"]) for a in attempts], [("sysid", "detached"), ("wide", "aborted")])
        session, calls = self._session(TRIAL)
        self.assertEqual(session.run(), 0)
        self.assertNotIn("refresh", calls)  # q0 already recorded: no hand-guiding
        self.assertEqual(calls[1][0], "move")
        self.assertEqual([c for c in calls if isinstance(c, tuple) and c[0] == "policy"], [("policy", "wide")])
        self.assertTrue((self.tmp / "runs" / "s" / "C01" / "wide_r1_a2.npz").exists())

    def test_aborted_outcome_redoes_the_trial_and_keeps_the_attempt(self):
        aborted = ["", "y", "", "x", "", "", ""]  # ..., outcome x, note, open, then Enter = retry
        session, _ = self._session(FIRST + aborted + TRIAL + TRIAL, setups_total=1)
        self.assertEqual(session.run(), 0)
        outcomes = [(a["policy"], a["attempt"], a["outcome"]) for a in self._manifest()["attempts"]]
        self.assertEqual(outcomes, [("sysid", 1, "aborted"), ("sysid", 2, "detached"), ("wide", 1, "detached")])

    def test_skipping_an_aborted_trial_leaves_it_pending(self):
        aborted = ["", "y", "", "x", "", "", "s"]
        session, calls = self._session(FIRST + aborted + TRIAL)
        self.assertEqual(session.run(), 0)
        attempts = [(a["policy"], a["outcome"]) for a in self._manifest()["attempts"]]
        self.assertEqual(attempts, [("sysid", "aborted"), ("wide", "detached")])
        self.assertEqual(session.pending(1), [("sysid", 1)])

    def test_ctrl_c_during_a_trial_aborts_only_that_trial(self):
        session, _ = self._session(FIRST + ["", "y", "", ""] + TRIAL + TRIAL)  # interrupted run, Enter = retry
        session.env.step_error = KeyboardInterrupt()

        real_step = session.env.step

        def step_once(action):
            try:
                return real_step(action)
            finally:
                session.env.step_error = None
        session.env.step = step_once
        self.assertEqual(session.run(), 0)
        outcomes = [(a["policy"], a["attempt"], a["outcome"]) for a in self._manifest()["attempts"]]
        self.assertEqual(outcomes, [("sysid", 1, "aborted"), ("sysid", 2, "detached"), ("wide", 1, "detached")])

    def test_quit_after_an_abort_ends_the_session(self):
        session, _ = self._session(FIRST + ["", "y", "", "x", "", "", "q"])
        with self.assertRaises(KeyboardInterrupt):
            session.run()

    def test_reflex_mid_run_still_asks_for_the_outcome_and_saves(self):
        session, calls = self._session(FIRST + TRIAL_AT_Q0 + TRIAL)
        session.env.step_error = REFLEX
        self.assertEqual(session.run(), 0)
        first = self._manifest()["attempts"][0]
        self.assertTrue(first["end_reason"].startswith("reflex"))
        self.assertEqual(first["outcome"], "detached")
        self.assertEqual(first["n_steps"], 0)

    def test_ood_start_pose_skipped_is_an_aborted_attempt(self):
        skipped = ["", "y", "", "", "", ""]  # place, held, run, OOD -> default skip, open, retry
        session, _ = self._session(FIRST + skipped + TRIAL + TRIAL, ood=[[("d_pos.x", 1.0, 9.0)]])
        self.assertEqual(session.run(), 0)
        first = self._manifest()["attempts"][0]
        self.assertEqual((first["outcome"], first["end_reason"]), ("aborted", "ood_refused"))

    def test_arm_not_in_execution_mode_is_rechecked(self):
        session, calls = self._session(FIRST[:6] + ["", "r"] + TRIAL_AT_Q0 + TRIAL)
        session.env.robot.refresh_errors = [RuntimeError("robot in manual mode")]
        self.assertEqual(session.run(), 0)
        self.assertEqual(calls.count("refresh"), 2)
        self.assertIn("error_recovery", calls)

    def test_a_different_checkpoint_refuses_to_resume(self):
        session, _ = self._session(FIRST + TRIAL_AT_Q0)
        with self.assertRaises(EOFError):
            session.run()
        (self.tmp / "wide" / "agent.pt").write_bytes(b"retrained")
        session, _ = self._session([])
        with self.assertRaisesRegex(RuntimeError, "different wide checkpoint"):
            session.run()

    def test_detachment_stops_the_run_and_bounds_the_peak(self):
        # load up to 8 N, release to 3 N, then the apple swings to 12 N: the swing must not count
        profile = [0.5 * i for i in range(1, 17)] + [3.0, 3.0, 3.0, 12.0, 12.0, 3.0] + [3.0] * 30
        outcome_default = ["", "y", "", "", "", ""]  # Enter at the outcome prompt takes the default
        session, calls = self._session(FIRST + outcome_default + TRIAL, steps=40)
        session.env.force_profile = profile
        session.env.robot.last_khz_log = np.array([[0.0, 0, 0, -20.0] + [0.0] * 25])  # outside the policy phase
        self.assertEqual(session.run(), 0)
        first = self._manifest()["attempts"][0]
        self.assertEqual((first["end_reason"], first["outcome"]), ("auto_detach", "detached"))
        self.assertLess(first["n_steps"], 25)
        self.assertEqual(first["detach_step"], 18)  # release at 16 + smoothing
        self.assertAlmostEqual(first["peak_force_n"], 8.0, places=5)

    def test_no_auto_stop_runs_on_but_still_records_the_detach_step(self):
        profile = [0.5 * i for i in range(1, 17)] + [3.0] * 30
        session, _ = self._session(FIRST + TRIAL_AT_Q0 + TRIAL, steps=40, no_auto_stop=True)
        session.env.force_profile = profile
        self.assertEqual(session.run(), 0)
        first = self._manifest()["attempts"][0]
        self.assertEqual((first["end_reason"], first["n_steps"], first["detach_step"]), ("step_cap", 40, 18))

    def test_raw_ft_is_saved_with_the_obs_sign_and_its_peak_recorded(self):
        session, _ = self._session(FIRST + TRIAL_AT_Q0 + TRIAL)
        t0 = time.monotonic()
        session.env.robot.last_khz_log = np.array([[t0 + 0.01 * i, 0, 0, -float(i)] + [0.0] * 25 for i in range(1000)])
        self.assertEqual(session.run(), 0)
        data = np.load(self.tmp / "runs" / "s" / "C01" / "sysid_r1.npz")
        self.assertEqual(data["raw_ft"].shape, (1000, 6))
        self.assertGreaterEqual(data["raw_ft"][5, 2], 0.0)  # K_F_ext_hat_K negated
        self.assertIsNotNone(self._manifest()["attempts"][0]["peak_force_raw_n"])
        self.assertEqual(data["khz_log"].shape, (1000, 29))
        self.assertEqual(list(data["khz_columns"][:2]), ["t_mono", "ft_raw_fx"])


class DetachDetectorTest(unittest.TestCase):
    def _run(self, forces, **kw):
        from real_robot_exps.policy_eval_session import DetachDetector
        log = {"force_torque": []}
        det = DetachDetector(log, **kw)
        for i, f in enumerate(forces):
            log["force_torque"].append(np.array([0.0, 0.0, f, 0, 0, 0]))
            if det():
                return det.fired_at, i
        return None

    def test_fires_on_a_sudden_drop_after_loading(self):
        self.assertEqual(self._run([1, 2, 3, 4, 5, 6, 7, 8, 3, 3, 3, 3]), (10, 10))  # release at 8 + smoothing

    def test_ignores_jitter_slow_unloading_and_light_loads(self):
        self.assertIsNone(self._run([6, 9, 6, 9, 6, 9, 6, 9, 6, 9]))  # ±3 N per-step jitter
        self.assertIsNone(self._run([8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5, 4, 3.5]))  # gradual
        self.assertIsNone(self._run([1, 2, 3, 4, 1, 1, 1]))  # never reached 5 N

    def test_hold_steps_delay_the_stop(self):
        self.assertEqual(self._run([1, 2, 3, 4, 5, 6, 7, 8] + [3] * 10, hold_steps=5), (10, 15))


class StraightPullPolicyTest(unittest.TestCase):
    def _bounds(self):
        from real_robot_exps.rl_policy_env import HarvestActionBounds
        return HarvestActionBounds(linear_delta_m=0.004, angular_delta_rad=0.01, k_lin_min=20.0, k_lin_max=500.0,
                                   k_ang_min=1.0, k_ang_max=40.0, zeta_min=0.3, zeta_max=2.0,
                                   max_target_pos_offset_m=0.15, max_target_rot_offset_rad=0.5,
                                   max_advance_m=0.0, max_commanded_force_n=30.0)

    def test_pulls_along_live_gravity_at_the_sim_baseline_gains(self):
        from real_robot_exps.rl_policy_env import HarvestActionScaler
        from real_robot_exps.scripted_policies import StraightPullPolicy
        b = self._bounds()
        policy = StraightPullPolicy(b, 250)
        obs = np.zeros(40, dtype=np.float32)
        obs[6:9] = [0.0, -0.6, -0.8]  # world-down seen in the tool frame
        env = HarvestActionScaler(b).to_env(policy.act(obs))
        np.testing.assert_allclose(env[0:3].numpy(), [0.0, -0.00063, -0.00084], atol=1e-7)
        np.testing.assert_allclose(env[3:6].numpy(), 0.0, atol=1e-9)  # no rotation
        np.testing.assert_allclose(env[6:13].numpy(), [400, 400, 400, 40, 40, 40, 0.9], rtol=1e-4)
        np.testing.assert_allclose(policy.act(obs)[6:13].numpy(), [0.861] * 3 + [1.0] * 3 + [-0.294], atol=1e-3)
        obs[6:9] = [0.8, 0.0, -0.6]  # the tool rotated: the pull follows world-down
        np.testing.assert_allclose(HarvestActionScaler(b).to_env(policy.act(obs))[0:3].numpy(), [0.00084, 0, -0.00063], atol=1e-7)

    def test_speed_beyond_the_delta_cap_is_refused(self):
        from real_robot_exps.scripted_policies import StraightPullPolicy
        with self.assertRaises(ValueError):
            StraightPullPolicy(self._bounds(), 250, speed_mm_per_step=5.0)


class SummaryTest(unittest.TestCase):
    def test_detach_step_is_the_peak_followed_by_a_drop(self):
        from real_robot_exps.policy_eval_summary import detach_step
        ramp = np.zeros((8, 6))
        ramp[:, 2] = [1, 5, 10, 20, 2, 2, 2, 2]
        self.assertEqual(detach_step(ramp), 4)
        ramp[:, 2] = [1, 5, 10, 20, 19, 18, 18, 18]  # still loaded: no clear detachment
        self.assertIsNone(detach_step(ramp))

    def test_summary_skips_aborted_attempts(self):
        from real_robot_exps.policy_eval_summary import summarise
        trials = [
            {"policy": "sysid", "outcome": "detached", "success": True, "peak_force_n": 10.0, "steps_to_success": 50},
            {"policy": "sysid", "outcome": "not_detached", "success": False, "peak_force_n": 30.0, "steps_to_success": None},
            {"policy": "wide", "outcome": "detached", "success": True, "peak_force_n": 20.0, "steps_to_success": None},
        ]
        s = summarise(trials)
        self.assertEqual((s["sysid"]["trials"], s["sysid"]["success_pct"]), (2, 50.0))
        self.assertEqual(s["sysid"]["mean_steps_to_success"], 50.0)
        self.assertEqual(s["wide"]["steps_estimated"], 0)

    def test_summary_cli_on_a_recorded_session(self):
        from real_robot_exps import policy_eval_summary
        case = EvalSessionTest("test_one_setup_runs_both_policies_blocked_and_records_everything")
        case.setUp()
        try:
            case.test_one_setup_runs_both_policies_blocked_and_records_everything()
            out = case.tmp / "trials_summary.csv"
            self.assertEqual(policy_eval_summary.main([str(case.tmp / "runs" / "s"), "--per-setup", "--csv", str(out)]), 0)
            with out.open() as stream:
                self.assertEqual([r["policy"] for r in csv.DictReader(stream)], ["sysid", "wide"])
        finally:
            case.doCleanups()
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
