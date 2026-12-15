import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "service"))

import dbus  # noqa: E402,F401  (import-time dependency of nvstats_service)
import dbus.mainloop.glib  # noqa: E402,F401

import nvstats_core as core  # noqa: E402


class TestEmptySampleShape(unittest.TestCase):
    """EMPTY_SAMPLE is served over D-Bus before the first real sample lands,
    so it must pass the same schema gate as the sampler's real output."""

    def setUp(self):
        import nvstats_service

        self.svc = nvstats_service

    def test_schema_gate(self):
        self.assertEqual(self.svc.EMPTY_SAMPLE["schema"], core.SCHEMA)

    def test_schema2_top_level_keys(self):
        s = self.svc.EMPTY_SAMPLE
        # Schema-2 keys clients expect (onvtop's normalize.ts reads all of
        # these; the schema gate rejects anything without schema == 2).
        self.assertEqual(
            set(s),
            {
                "gpu",
                "npu",
                "sys",
                "tasks",
                "ollama_models",
                "current_user",
                "can_kill_all",
                "schema",
            },
        )

    def test_no_schema1_keys(self):
        s = self.svc.EMPTY_SAMPLE
        self.assertNotIn("llm", s)
        self.assertNotIn("gpu_procs", s)

    def test_values_are_neutral(self):
        s = self.svc.EMPTY_SAMPLE
        self.assertEqual(s["gpu"], {})
        self.assertEqual(s["npu"], {})
        self.assertEqual(s["sys"], {})
        self.assertEqual(s["tasks"], [])
        self.assertEqual(s["ollama_models"], [])
        self.assertEqual(s["current_user"], "")
        self.assertIs(s["can_kill_all"], False)

    def test_json_serializable(self):
        # D-Bus Get() does json.dumps(sampler.latest() or EMPTY_SAMPLE).
        json.dumps(self.svc.EMPTY_SAMPLE)


if __name__ == "__main__":
    unittest.main()
