import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import nvstats_core as core  # noqa: E402
from nvstats_tasks import build_tasks  # noqa: E402


def llm_entry(pid, engine, argv, **over):
    """An llm_sample()-style entry."""
    e = {
        "pid": pid,
        "engine": engine,
        "name": argv[0].split("/")[-1],
        "cmdline": " ".join(argv),
        "argv": argv,
        "rss_kb": 100,
        "threads": 4,
        "cpu_pct": 1.0,
        "gpu_pct": None,
        "vram_kb": None,
        "type": [],
        "user": "u",
        "unit": None,
    }
    e.update(over)
    return e


def gpu_proc(pid, vram, argv, types=None):
    """A gpu_proc_sample()-style entry (the _proc_entry shape)."""
    return {
        "pid": pid,
        "name": argv[0].split("/")[-1],
        "user": "u",
        "unit": None,
        "argv": argv,
        "cmdline": " ".join(argv),
        "type": types if types is not None else ["compute"],
        "gpu_pct": 1.0,
        "vram_kb": vram,
        "cpu_pct": 2.0,
        "rss_kb": 3,
    }


def card(pid, vram, argv, types=None, category="gpu", title=None, color=None):
    """A pre-built task card in the full card shape -- for fixtures that feed
    view_minimal/view_full directly (built cards, deliberately not redacted
    unless build_tasks produced them)."""
    return {
        "pid": pid,
        "process": {
            "name": argv[0].split("/")[-1],
            "user": "u",
            "unit": None,
            "cmdline": " ".join(argv),
            "argv": list(argv),
            "rss_kb": 100,
            "threads": 4,
            "cpu_pct": 2.0,
        },
        "gpu": {"pct": 1.0, "vram_kb": vram, "types": types or ["compute"]},
        "task": {
            "category": category,
            "engine": None,
            "title": title or argv[0].split("/")[-1],
            "model": None,
            "backend": None,
            "port": None,
            "alias": None,
            "flags": {},
        },
        "style": {"color": color},
    }


LLAMA_ARGV = ["llama-server", "--api-key", "s3cret", "--port", "8080"]
LLAMA_ENTRY = llm_entry(1, "llama", LLAMA_ARGV, model="m.gguf", port="8080")

# The fixture sample is built through build_tasks like a real sample is, so
# the redaction-at-construction guarantee is exercised end to end: pid 1 is
# the LLM/llama.cpp server (GPU-scan twin carries the fdinfo numbers, 10 KB),
# pids 100..107 are plain GPU tasks with vram 100..107 KB.
TASKS = build_tasks(
    {"llama": [LLAMA_ENTRY]},
    [gpu_proc(1, 10, LLAMA_ARGV)]
    + [gpu_proc(100 + i, 100 + i, ["p"]) for i in range(8)],
)

SAMPLE = {
    "schema": 2,
    "host": "h",
    "seq": 7,
    "ts": 1.0,
    "version": "x",
    "git_commit": "abc",
    "gpu": {"index": 0, "backend": "nvidia", "util": 5},
    "sys": {"cpu": 1.0},
    "tasks": TASKS,
    "ollama_models": [{"name": "m"}],
}


class RedactTests(unittest.TestCase):
    def test_masks_value_after_secret_flag(self):
        self.assertEqual(
            core.redact_argv(["srv", "--api-key", "abc", "--port", "1"]),
            ["srv", "--api-key", "***", "--port", "1"],
        )

    def test_masks_equals_form(self):
        self.assertEqual(
            core.redact_argv(["srv", "--token=abc"]), ["srv", "--token=***"]
        )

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


class SchemaV2SampleTests(unittest.TestCase):
    def test_schema_is_2(self):
        self.assertEqual(core.SCHEMA, 2)

    def test_minimal_cmdline_max_is_gone(self):
        # The minimal view trims cards, not command lines; nothing may use it.
        self.assertFalse(hasattr(core, "MINIMAL_CMDLINE_MAX"))

    def test_fixture_sample_carries_tasks_and_ollama_models(self):
        # The wire contract Task 4 switches: one tasks array plus a top-level
        # ollama_models inventory; no llm buckets, no gpu_procs.
        self.assertEqual(SAMPLE["schema"], 2)
        self.assertIn("tasks", SAMPLE)
        self.assertIn("ollama_models", SAMPLE)
        self.assertNotIn("llm", SAMPLE)
        self.assertNotIn("gpu_procs", SAMPLE)

    def test_fixture_sample_is_redacted_at_construction(self):
        # build_tasks runs every card through redact_card, so the cleartext
        # secret never exists in a sample.
        self.assertNotIn("s3cret", repr(SAMPLE["tasks"]))
        self.assertIn("--api-key ***", repr(SAMPLE["tasks"]))


class MinimalViewTests(unittest.TestCase):
    def test_minimal_is_small_and_trimmed_to_card_keys(self):
        v = core.view_minimal(SAMPLE)
        self.assertEqual(set(v), {*core.META_KEYS, "gpu", "sys", "tasks"})
        self.assertEqual(v["sys"], {"cpu": 1.0})
        self.assertEqual(len(v["tasks"]), core.MINIMAL_PROCS)
        for c in v["tasks"]:
            self.assertEqual(set(c), {"pid", "process", "gpu", "task", "style"})
            self.assertEqual(set(c["process"]), {"name", "user", "cpu_pct"})
            self.assertEqual(set(c["gpu"]), {"pct", "vram_kb", "types"})
            self.assertEqual(set(c["task"]), {"category", "title"})
            self.assertEqual(set(c["style"]), {"color"})

    def test_minimal_has_no_argv_cmdline_flags_rss_threads(self):
        blob = repr(core.view_minimal(SAMPLE))
        for key in ("argv", "cmdline", "flags", "rss_kb", "threads"):
            self.assertNotIn(key, blob)

    def test_minimal_has_no_llm_or_gpu_procs(self):
        v = core.view_minimal(SAMPLE)
        self.assertNotIn("llm", v)
        self.assertNotIn("gpu_procs", v)

    def test_minimal_ranks_by_vram_desc_top_n(self):
        v = core.view_minimal(SAMPLE)
        self.assertEqual(len(v["tasks"]), core.MINIMAL_PROCS)
        vram = [c["gpu"]["vram_kb"] for c in v["tasks"]]
        self.assertEqual(vram, sorted(vram, reverse=True))
        # Top 5 of the 8 gpu-category cards (the llama card's 10 KB vram
        # loses): 107..103 by vram desc.
        self.assertEqual([c["pid"] for c in v["tasks"]], [107, 106, 105, 104, 103])

    def test_minimal_reserves_two_slots_for_npu_cards(self):
        # NPU tasks often report no vram, so they get their own ranked list
        # with two slots reserved; the rest go to the GPU ranking.
        npu_cards = [
            card(
                90 + i,
                500 + i,
                ["flm"],
                types=["npu"],
                category="llm",
                title=f"FastFlowLM [{i}]",
                color="#ec60a0",
            )
            for i in range(3)
        ]
        gpu_cards = [card(100 + i, 1000 + i, ["p"]) for i in range(6)]
        sample = dict(SAMPLE, tasks=npu_cards + gpu_cards)
        v = core.view_minimal(sample)
        self.assertEqual(len(v["tasks"]), core.MINIMAL_PROCS)
        npu_rows = [c for c in v["tasks"] if c["gpu"]["types"] == ["npu"]]
        # Two NPU slots, highest vram first.
        self.assertEqual([c["pid"] for c in npu_rows], [92, 91])
        gpu_rows = [c for c in v["tasks"] if c["gpu"]["types"] != ["npu"]]
        self.assertEqual([c["pid"] for c in gpu_rows], [105, 104, 103])

    def test_minimal_keeps_npu_section_only_when_present(self):
        sample = dict(
            SAMPLE, npu={"present": True, "readable": False, "reason": "permission"}
        )
        self.assertEqual(core.view_minimal(sample)["npu"]["reason"], "permission")
        sample["npu"] = None
        self.assertNotIn("npu", core.view_minimal(sample))

    def test_minimal_cards_carry_no_secrets(self):
        # The trimmed shape has no argv/cmdline/flags at all, so a cleartext
        # secret in a full-sample card cannot leak through the minimal view.
        secret_card = card(
            1, 10, LLAMA_ARGV, category="llm", title="llama.cpp [m.gguf]"
        )
        v = core.view_minimal(dict(SAMPLE, tasks=[secret_card]))
        self.assertNotIn("s3cret", repr(v))


class FullViewTests(unittest.TestCase):
    def test_full_view_is_identity_without_redaction(self):
        self.assertIs(core.view_full(SAMPLE, redact=False), SAMPLE)

    def test_full_view_redaction_is_a_no_op_on_built_cards(self):
        # Cards are redacted at build time (build_tasks -> redact_card), so a
        # sample straight off the sampler has no cleartext and the defensive
        # second pass changes nothing -- including on the *** mask.
        sample = dict(SAMPLE, tasks=TASKS)
        out = core.view_full(sample, redact=True)
        self.assertEqual(out, sample)

    def test_full_defensive_pass_masks_and_is_idempotent(self):
        # If a card somehow arrives unredacted (an older build path), the view
        # masks it -- and a second pass must not corrupt the mask.
        sample = dict(SAMPLE, tasks=[card(1, 10, LLAMA_ARGV)])
        once = core.view_full(sample, redact=True)
        self.assertNotIn("s3cret", repr(once["tasks"]))
        self.assertIn("***", repr(once["tasks"]))
        twice = core.view_full(once, redact=True)
        self.assertEqual(twice, once)

    def test_full_view_does_not_mutate_input(self):
        sample = dict(SAMPLE, tasks=[card(1, 10, LLAMA_ARGV)])
        core.view_full(sample, redact=True)
        self.assertEqual(sample["tasks"][0]["process"]["argv"][2], "s3cret")


if __name__ == "__main__":
    unittest.main()
