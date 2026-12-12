"""Idle mode: the poll rate slows to a trickle while the GPU is quiet and snaps
back the moment it does work. Pure decision logic plus the env wiring, then the
poll loop itself."""

import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import nvstats_core as core  # noqa: E402


class IdlePolicyTest(unittest.TestCase):
    def policy(self, poll=1.0, idle=10.0, below=5.0, above=15.0, after=120.0):
        return core.IdlePolicy(poll, idle, below, above, after)

    def test_busy_gpu_keeps_the_normal_rate(self):
        p = self.policy()
        self.assertEqual(p.update(0.0, 80.0), 1.0)
        self.assertFalse(p.idle)

    def test_quiet_gpu_slows_after_the_quiet_period(self):
        p = self.policy(after=10.0)
        self.assertEqual(p.update(0.0, 0.0), 1.0)  # quiet starts now
        self.assertEqual(p.update(5.0, 0.0), 1.0)  # not quiet long enough yet
        self.assertEqual(p.update(10.0, 0.0), 10.0)  # quiet long enough -> trickle
        self.assertTrue(p.idle)

    def test_exactly_at_the_quiet_threshold_counts_as_quiet(self):
        p = self.policy(below=5.0, above=15.0, after=10.0)
        self.assertEqual(p.update(0.0, 5.0), 1.0)
        self.assertEqual(p.update(10.0, 5.0), 10.0)  # 5.0 == below -> quiet

    def test_wakes_immediately_above_the_wake_threshold(self):
        p = self.policy(after=10.0)
        p.update(0.0, 0.0)
        p.update(10.0, 0.0)  # idle now
        self.assertTrue(p.idle)
        self.assertEqual(
            p.update(11.0, 16.0), 1.0
        )  # 16 > above(15) -> normal rate at once
        self.assertFalse(p.idle)

    def test_exactly_at_the_wake_threshold_does_not_wake(self):
        p = self.policy(after=0.0, below=5.0, above=15.0)
        p.update(0.0, 0.0)
        self.assertTrue(p.idle)  # after=0 -> idle at once
        self.assertEqual(
            p.update(1.0, 15.0), 10.0
        )  # 15 == above -> hysteresis band, stays trickle

    def test_the_band_between_thresholds_holds_the_current_state(self):
        p = self.policy(after=10.0)
        p.update(0.0, 0.0)
        p.update(10.0, 0.0)  # idle
        self.assertEqual(
            p.update(11.0, 8.0), 10.0
        )  # band (below..above]: stays trickle
        self.assertTrue(p.idle)
        p2 = self.policy()
        p2.update(0.0, 80.0)  # active
        self.assertEqual(p2.update(1.0, 8.0), 1.0)  # band while active: stays normal
        self.assertFalse(p2.idle)

    def test_a_wake_resets_the_quiet_timer(self):
        p = self.policy(after=10.0)
        p.update(0.0, 0.0)  # quiet_since = 0
        p.update(5.0, 80.0)  # wake -> timer resets
        self.assertEqual(p.update(6.0, 0.0), 1.0)  # quiet restarts at 6
        self.assertEqual(p.update(15.0, 0.0), 1.0)  # only 9 s quiet -> not yet
        self.assertEqual(p.update(16.0, 0.0), 10.0)  # 10 s quiet -> trickle

    def test_unknown_utilisation_is_treated_as_busy(self):
        """A GPU we cannot read might be the busy one: fall back to the normal
        rate instead of guessing, so a flaky read can never strand the sampler
        in the trickle."""
        p = self.policy()
        self.assertEqual(p.update(0.0, None), 1.0)
        self.assertFalse(p.idle)
        p.update(0.0, 0.0)
        p.update(10.0, 0.0)  # idle
        self.assertEqual(p.update(11.0, None), 1.0)  # failed read -> back to normal
        self.assertFalse(p.idle)


class IdlePolicyFromEnv(unittest.TestCase):
    def test_defaults_when_unset(self):
        p = core.idle_policy_from_env(1.0, env={})
        self.assertIsNotNone(p)
        self.assertEqual(
            (p.poll, p.idle_seconds, p.below, p.above, p.after),
            (1.0, 10.0, 5.0, 15.0, 120.0),
        )

    def test_zero_disables_idle_mode(self):
        self.assertIsNone(
            core.idle_policy_from_env(1.0, env={"NVSTATS_IDLE_SECONDS": "0"})
        )

    def test_values_are_read(self):
        env = {
            "NVSTATS_IDLE_SECONDS": "30",
            "NVSTATS_IDLE_AFTER_SECONDS": "300",
            "NVSTATS_IDLE_BELOW_PCT": "2",
            "NVSTATS_IDLE_ABOVE_PCT": "20",
        }
        p = core.idle_policy_from_env(0.5, env=env)
        self.assertEqual(
            (p.poll, p.idle_seconds, p.below, p.above, p.after),
            (0.5, 30.0, 2.0, 20.0, 300.0),
        )

    def test_garbage_falls_back_to_the_defaults(self):
        env = {"NVSTATS_IDLE_SECONDS": "slow", "NVSTATS_IDLE_AFTER_SECONDS": ""}
        p = core.idle_policy_from_env(1.0, env=env)
        self.assertEqual(
            (p.idle_seconds, p.below, p.above, p.after), (10.0, 5.0, 15.0, 120.0)
        )

    def test_the_wake_threshold_stays_above_the_quiet_threshold(self):
        env = {"NVSTATS_IDLE_BELOW_PCT": "20", "NVSTATS_IDLE_ABOVE_PCT": "5"}
        p = core.idle_policy_from_env(1.0, env=env)
        self.assertGreater(p.above, p.below)


class ActivityOf(unittest.TestCase):
    def test_takes_the_busiest_accelerator(self):
        self.assertEqual(
            core._activity_of({"gpu": {"util": 40}, "npu": {"util": 10}}), 40.0
        )
        self.assertEqual(
            core._activity_of({"gpu": {"util": 5}, "npu": {"util": 70}}), 70.0
        )

    def test_no_readings_is_none(self):
        self.assertIsNone(core._activity_of({"gpu": {}, "npu": None}))
        self.assertIsNone(core._activity_of({}))


class IdleSampler(unittest.TestCase):
    """The poll loop itself: quiet GPU -> the sample rate visibly drops; activity
    -> it snaps back. Real timing, generous bounds, same style as the Cadence tests."""

    def run_sampler(self, poll, seconds, utils, idle_env):
        calls = {"gpu": 0}
        fed = {"i": 0}

        def fake_gpu():
            calls["gpu"] += 1
            u = utils[min(fed["i"], len(utils) - 1)]
            fed["i"] += 1
            return {"uuid": "u", "backend": "amd", "util": u}

        patches = [
            mock.patch.object(core, "gpu_sample", fake_gpu),
            mock.patch.object(core, "sys_sample", lambda *a, **k: {"cpu": 1.0}),
            mock.patch.object(core, "llm_sample", lambda *a, **k: {"llama": []}),
            mock.patch.object(core, "ollama_ps", lambda *a, **k: []),
            mock.patch.object(core, "gpu_proc_sample", lambda *a, **k: []),
            mock.patch.dict(os.environ, idle_env, clear=False),
        ]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patches])
        s = core.Sampler(poll_seconds=poll)
        s.start()
        time.sleep(seconds)
        s.stop()
        return calls["gpu"], s

    def test_a_quiet_gpu_slows_the_poll_rate(self):
        env = {"NVSTATS_IDLE_SECONDS": "1.0", "NVSTATS_IDLE_AFTER_SECONDS": "0.3"}
        # poll 0.25 s: ~12 samples in 3 s without idle mode; with it, a few fast
        # samples then a ~1/s trickle keeps the total well under that.
        n, s = self.run_sampler(0.25, 3.0, [0], env)
        self.assertLessEqual(n, 9)
        self.assertGreaterEqual(n, 2)
        self.assertTrue(s.idle, "the sampler should be in its trickle at the end")

    def test_activity_snaps_the_poll_rate_back(self):
        env = {"NVSTATS_IDLE_SECONDS": "1.0", "NVSTATS_IDLE_AFTER_SECONDS": "0.3"}
        # quiet for the first three samples, then busy for good
        n, s = self.run_sampler(0.25, 3.0, [0, 0, 0, 90], env)
        self.assertFalse(s.idle, "the sampler should be active at the end")
        # waking around t~1 s leaves ~2 s at the 0.25 s rate: >= 6 samples total
        self.assertGreaterEqual(n, 6)

    def test_disabled_idle_mode_behaves_classically(self):
        env = {"NVSTATS_IDLE_SECONDS": "0"}
        n, s = self.run_sampler(0.25, 2.4, [0], env)
        self.assertFalse(s.idle)
        self.assertGreaterEqual(n, 7)  # ~4/s, like before idle mode existed


if __name__ == "__main__":
    unittest.main()
