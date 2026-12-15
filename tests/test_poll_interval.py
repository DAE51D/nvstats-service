import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import nvstats_core as core  # noqa: E402
import nvstats_tasks as tasks_mod  # noqa: E402


class PollSecondsFromEnv(unittest.TestCase):
    def test_default_when_unset_or_empty(self):
        self.assertEqual(core.poll_seconds_from_env({}), 1.0)
        self.assertEqual(
            core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "  "}), 1.0
        )

    def test_valid_values(self):
        self.assertEqual(
            core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "0.5"}), 0.5
        )
        self.assertEqual(core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "3"}), 3.0)

    def test_clamped(self):
        self.assertEqual(
            core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "0.01"}), 0.25
        )
        self.assertEqual(
            core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "-4"}), 0.25
        )
        self.assertEqual(
            core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": "999"}), 10.0
        )

    def test_garbage_falls_back_to_default(self):
        for bad in ("fast", "1,5", "nan"):
            self.assertEqual(
                core.poll_seconds_from_env({"NVSTATS_POLL_SECONDS": bad}), 1.0, bad
            )


class Cadence(unittest.TestCase):
    """gpu/sys follow the sample interval; the heavy scans stay at once per second."""

    def test_build_tasks_merges_llm_and_gpu_scans_once_per_refresh(self):
        # The merge (Task 2) is where the NPU attach logic now lives: NPU procs
        # arrive marked type ["npu"] and build_tasks picks the flm cards'
        # numbers from there. The heavy SCANS are throttled to ~1/s (the
        # pre-existing cadence contract); build_tasks merges from the cached
        # scan pair and receives the llm buckets WITHOUT the ollama_models
        # inventory (not processes; _sample_once keeps it out of the buckets).
        calls, seen, _ = self.run_sampler(0.25, 2.4)
        self.assertGreaterEqual(calls["tasks"], 2)
        # The scans themselves stay throttled to the heavy cadence.
        self.assertLessEqual(calls["procs"], 5)  # ~1/s, not the ~4/s tick rate
        self.assertTrue(seen["llm"])
        for buckets in seen["llm"]:
            self.assertNotIn("ollama_models", buckets)
        # And every merge got the same inventory-free bucket dict.
        for llm, procs in seen["tasks"]:
            self.assertNotIn("ollama_models", llm)
            self.assertIsInstance(procs, list)

    def run_sampler(self, poll, seconds):
        calls = {"gpu": 0, "sys": 0, "llm": 0, "procs": 0, "tasks": 0}
        seen = {"llm": [], "tasks": []}

        def counted(name, value):
            def fn(*a, **k):
                calls[name] += 1
                return value() if callable(value) else value

            return fn

        def seen_llm(*a, **k):
            calls["llm"] += 1
            out = {"llama": []}
            seen["llm"].append(out)
            return out

        def seen_build(llm, procs):
            calls["tasks"] += 1
            seen["tasks"].append((llm, procs))
            return []

        patches = [
            mock.patch.object(
                core, "gpu_sample", counted("gpu", {"uuid": "u", "backend": "amd"})
            ),
            mock.patch.object(core, "sys_sample", counted("sys", {"cpu": 1.0})),
            mock.patch.object(core, "llm_sample", seen_llm),
            mock.patch.object(core, "ollama_ps", counted("llm", [])),
            mock.patch.object(core, "gpu_proc_sample", counted("procs", [])),
            # build_tasks is imported inside _sample_once (nvstats_tasks
            # imports core's redaction helpers), so patch it on the module.
            mock.patch.object(tasks_mod, "build_tasks", seen_build),
        ]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patches])
        s = core.Sampler(poll_seconds=poll)
        s.start()
        time.sleep(seconds)
        s.stop()
        return calls, seen, s

    def test_default_polls_everything_each_second(self):
        calls, _, _ = self.run_sampler(1.0, 2.4)
        self.assertGreaterEqual(calls["gpu"], 3)
        self.assertEqual(
            calls["procs"], calls["gpu"]
        )  # unchanged behaviour at the default rate

    def test_fast_polling_keeps_heavy_scans_at_one_per_second(self):
        calls, _, _ = self.run_sampler(0.25, 2.4)
        self.assertGreaterEqual(calls["gpu"], 8)  # ~4/s
        self.assertEqual(calls["sys"], calls["gpu"])
        self.assertLessEqual(calls["procs"], 4)  # ~1/s, not ~4/s
        self.assertGreaterEqual(calls["procs"], 2)

    def test_slower_than_a_second_polls_everything_each_time(self):
        calls, _, _ = self.run_sampler(1.5, 3.4)
        self.assertEqual(calls["procs"], calls["gpu"])

    def test_samples_stay_complete_between_heavy_refreshes(self):
        _, _, s = self.run_sampler(0.25, 1.0)
        latest = s.latest()
        for key in ("gpu", "sys", "tasks", "ollama_models", "seq", "ts"):
            self.assertIn(key, latest)
        # Schema 2 removed these cleanly -- no compat shims.
        self.assertNotIn("llm", latest)
        self.assertNotIn("gpu_procs", latest)
        self.assertEqual(latest["schema"], core.SCHEMA)


if __name__ == "__main__":
    unittest.main()
