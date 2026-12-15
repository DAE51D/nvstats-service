import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import nvstats_core as core  # noqa: E402


def proc(pid, vram, argv):
    return {
        "pid": pid,
        "name": argv[0].split("/")[-1],
        "user": "u",
        "unit": None,
        "argv": argv,
        "cmdline": " ".join(argv),
        "type": ["compute"],
        "gpu_pct": 1.0,
        "vram_kb": vram,
        "cpu_pct": 2.0,
        "rss_kb": 3,
    }


SAMPLE = {
    "schema": 1,
    "host": "h",
    "seq": 7,
    "ts": 1.0,
    "version": "x",
    "git_commit": "abc",
    "gpu": {"index": 0, "backend": "nvidia", "util": 5},
    "sys": {"cpu": 1.0},
    "llm": {
        "llama": [proc(1, 10, ["llama-server", "--api-key", "s3cret"])],
        "ollama_models": [{"name": "m"}],
    },
    "gpu_procs": [proc(1, 10, ["llama-server", "--api-key", "s3cret", "--port", "8080"])]
    + [proc(100 + i, 100 + i, ["p"]) for i in range(8)],
}


class RedactTests(unittest.TestCase):
    def test_masks_value_after_secret_flag(self):
        self.assertEqual(
            core.redact_argv(["srv", "--api-key", "abc", "--port", "1"]),
            ["srv", "--api-key", "***", "--port", "1"],
        )

    def test_masks_equals_form(self):
        self.assertEqual(core.redact_argv(["srv", "--token=abc"]), ["srv", "--token=***"])

    def test_flag_without_value_does_not_eat_next_option(self):
        self.assertEqual(
            core.redact_argv(["srv", "--no-auth", "--port", "1"]),
            ["srv", "--no-auth", "--port", "1"],
        )



    def test_owner_keyword_list_covers_every_keyword(self):
        # Owner's list, verbatim: each keyword masks a flag whose name carries
        # it as a case-insensitive substring.
        for keyword in (
            "user",
            "password",
            "token",
            "jwt",
            "key",
            "api",
            "secret",
            "credential",
            "auth",
            "passw",
        ):
            with self.subTest(keyword=keyword):
                self.assertEqual(
                    core.redact_argv(["srv", f"--{keyword}-flag", "v"]),
                    ["srv", f"--{keyword}-flag", "***"],
                )

    def test_keyword_match_is_a_substring_of_the_flag_name(self):
        self.assertEqual(
            core.redact_argv(["srv", "--jwt-secret", "v"]),
            ["srv", "--jwt-secret", "***"],
        )
        self.assertEqual(
            core.redact_argv(["srv", "--Auth", "v"]),
            ["srv", "--Auth", "***"],
        )

    def test_non_secret_flag_value_is_untouched(self):
        self.assertEqual(
            core.redact_argv(["srv", "--temp", "0.7"]),
            ["srv", "--temp", "0.7"],
        )

    def test_redact_value_masks_keyword_bearing_values(self):
        self.assertEqual(core.redact_value("/models/key-8b.gguf"), "***")
        self.assertEqual(core.redact_value("/models/llama.gguf"), "/models/llama.gguf")
        self.assertEqual(core.redact_value(None), None)

    def test_user_flag_is_now_masked(self):
        # `user` joined the list in v2.0.0: a username on a flag counts as
        # sensitive, even though v1.x left it readable.
        self.assertEqual(
            core.redact_argv(["srv", "--user", "alice"]),
            ["srv", "--user", "***"],
        )

class ViewTests(unittest.TestCase):
    def test_minimal_is_small_and_sorted(self):
        v = core.view_minimal(SAMPLE)
        self.assertEqual(set(v), {*core.META_KEYS, "gpu", "sys", "gpu_procs"})
        self.assertEqual(v["sys"], {"cpu": 1.0})
        self.assertEqual(len(v["gpu_procs"]), core.MINIMAL_PROCS)
        vram = [p["vram_kb"] for p in v["gpu_procs"]]
        self.assertEqual(vram, sorted(vram, reverse=True))
        self.assertNotIn("argv", v["gpu_procs"][0])

    def test_minimal_redacts_by_default(self):
        v = core.view_minimal(SAMPLE, max_procs=20)
        llama = next(p for p in v["gpu_procs"] if p["pid"] == 1)
        self.assertNotIn("s3cret", llama["cmdline"])
        raw = core.view_minimal(SAMPLE, redact=False, max_procs=20)
        self.assertIn("s3cret", next(p for p in raw["gpu_procs"] if p["pid"] == 1)["cmdline"])

    def test_full_redaction_covers_llm_and_leaves_input_untouched(self):
        v = core.view_full(SAMPLE, redact=True)
        self.assertNotIn("s3cret", str(v["llm"]["llama"][0]["argv"]))
        self.assertEqual(v["llm"]["ollama_models"], [{"name": "m"}])
        self.assertIn("s3cret", SAMPLE["gpu_procs"][0]["argv"])

    def test_full_without_redaction_is_identity(self):
        self.assertIs(core.view_full(SAMPLE, redact=False), SAMPLE)


class AttachTests(unittest.TestCase):
    def test_llm_card_inherits_gpu_numbers(self):
        llm = {
            "llama": [{"pid": 5, "gpu_pct": None, "vram_kb": None, "type": []}],
            "ollama_models": [],
        }
        procs = [{"pid": 5, "gpu_pct": 3.0, "vram_kb": 99, "type": ["compute"]}]
        core._attach_gpu_to_llm(llm, procs)
        self.assertEqual(llm["llama"][0]["vram_kb"], 99)
        self.assertEqual(llm["llama"][0]["type"], ["compute"])


if __name__ == "__main__":
    unittest.main()
