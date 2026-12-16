import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from nvstats_tasks import (
    ENGINE_COLORS,
    ENGINE_LABELS,
    FLAG_ALIASES,
    HARNESS_FLAGS,
    IDENTITY_FLAGS,
    build_tasks,
    cmdline_summary,
    parse_flags,
    redact_card,
    resolve_title,
)

LLAMA = {
    "pid": 10,
    "engine": "llama",
    "name": "llama-server",
    "user": "u",
    "unit": None,
    "cmdline": "llama-server -m m.gguf",
    "argv": ["llama-server", "-m", "m.gguf"],
    "rss_kb": 100,
    "threads": 4,
    "cpu_pct": 1.0,
    "gpu_pct": None,
    "vram_kb": None,
    "type": [],
    "model": "m.gguf",
    "port": "8080",
    "alias": None,
    "backend": None,
}
GPU = {
    "pid": 10,
    "name": "llama-server",
    "user": "u",
    "unit": None,
    "cmdline": "…",
    "argv": ["llama-server"],
    "type": ["compute"],
    "gpu_pct": 42.0,
    "vram_kb": 1024,
    "cpu_pct": 2.0,
    "rss_kb": 100,
}


class MergeTests(unittest.TestCase):
    def test_merge_llm_wins_task_gpu_wins_numbers(self):
        tasks = build_tasks({"llama": [LLAMA]}, [GPU])
        self.assertEqual(len(tasks), 1)
        t = tasks[0]
        self.assertEqual(t["task"]["engine"], "llama")  # from LLM entry
        self.assertEqual(t["gpu"]["pct"], 42.0)  # from GPU scan
        self.assertEqual(t["gpu"]["vram_kb"], 1024)
        self.assertEqual(t["task"]["category"], "llm")

    def test_gpu_only_task(self):
        tasks = build_tasks({}, [GPU])
        t = tasks[0]
        self.assertEqual(t["task"]["category"], "gpu")
        self.assertIsNone(t["task"]["engine"])
        self.assertEqual(t["task"]["title"], "llama-server")
        self.assertIsNone(t["style"]["color"])
        self.assertEqual(t["task"]["flags"], {})

    def test_llm_entry_without_gpu_scan_keeps_own_numbers(self):
        # A GPU-using LLM process owned by another user never appears in the
        # GPU scan (fdinfo is owner-only), so its own fdinfo numbers stand.
        t = build_tasks({"llama": [dict(LLAMA, gpu_pct=7.0, vram_kb=2048)]}, [])[0]
        self.assertEqual(t["gpu"]["pct"], 7.0)
        self.assertEqual(t["gpu"]["vram_kb"], 2048)

    def test_process_group_has_full_shape(self):
        t = build_tasks({"llama": [LLAMA]}, [])[0]
        self.assertEqual(
            set(t["process"]),
            {
                "name",
                "user",
                "unit",
                "cmdline",
                "cmdline_summary",
                "argv",
                "rss_kb",
                "threads",
                "cpu_pct",
            },
        )
        self.assertEqual(t["process"]["argv"], ["llama-server", "-m", "m.gguf"])

    def test_merge_keeps_llm_threads_and_gpu_cmdline(self):
        # The GPU-scan process group wins where it has data; `threads` exists
        # only on LLM entries, so the merge must not clobber it with None.
        # `cmdline` is the exception: Task 3 rebuilds it from the redacted
        # argv, so it tracks argv rather than whichever scan happened to carry
        # a string for it (the GPU fixture's argv is ["llama-server"]).
        t = build_tasks({"llama": [LLAMA]}, [GPU])[0]
        self.assertEqual(t["process"]["threads"], 4)
        self.assertEqual(t["process"]["cmdline"], " ".join(t["process"]["argv"]))
        self.assertEqual(t["process"]["cpu_pct"], 2.0)  # GPU scan's cpu wins

    def test_lemonade_card_end_to_end(self):
        entry = dict(
            LLAMA,
            engine="lemonade",
            name="lemond",
            argv=["/usr/bin/lemond", "--port", "13305"],
            model=None,
            backend="llama.cpp",
            port="13305",
        )
        t = build_tasks({"lemonade": [entry]}, [])[0]
        self.assertEqual(t["task"]["title"], "Lemonade [llama.cpp]")
        self.assertEqual(t["task"]["backend"], "llama.cpp")
        self.assertEqual(t["style"]["color"], "#d8e34b")


class UnknownEngineTests(unittest.TestCase):
    def test_unknown_engine_passthrough(self):
        llm = {"weird": [dict(LLAMA, engine="weird", model="m")]}
        t = build_tasks(llm, [])[0]
        self.assertEqual(t["task"]["category"], "llm")
        self.assertEqual(t["task"]["engine"], "weird")
        self.assertEqual(t["style"]["color"], "#9aa0a6")
        self.assertEqual(t["task"]["title"], "weird [m]")


class OllamaServeTests(unittest.TestCase):
    def test_bare_ollama_serve_is_not_a_card(self):
        entry = dict(
            LLAMA,
            engine="ollama",
            name="ollama",
            argv=["ollama", "serve"],
            model=None,
            port=None,
        )
        self.assertEqual(build_tasks({"ollama": [entry]}, []), [])

    def test_ollama_with_port_is_a_card(self):
        entry = dict(
            LLAMA,
            engine="ollama",
            name="ollama",
            argv=["ollama", "serve"],
            model=None,
            port="11435",
        )
        tasks = build_tasks({"ollama": [entry]}, [])
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["style"]["color"], ENGINE_COLORS["ollama"])

    def test_ollama_model_rider_is_a_card(self):
        entry = dict(
            LLAMA,
            engine="ollama",
            name="ollama_runner",
            argv=["ollama runner"],
            model="m:latest",
        )
        self.assertEqual(len(build_tasks({"ollama": [entry]}, [])), 1)

    def test_bare_ollama_serve_excluded_from_gpu_scan_too(self):
        # Copilot review fix: a bare `ollama serve` pid that ALSO appears in
        # the GPU scan must not be re-added as a gpu-category card. The LLM
        # pass records the pid as excluded; the GPU pass honours it.
        entry = dict(
            LLAMA,
            engine="ollama",
            name="ollama",
            argv=["ollama", "serve"],
            model=None,
            port=None,
        )
        gpu = dict(GPU, pid=entry["pid"], name="ollama", argv=["ollama", "serve"])
        self.assertEqual(build_tasks({"ollama": [entry]}, [gpu]), [])


class TitleTests(unittest.TestCase):
    def test_alias_wins(self):
        ident = {
            "alias": "myalias",
            "model": "m.gguf",
            "backend": "llama.cpp",
            "port": None,
        }
        self.assertEqual(resolve_title("llama", ident, "llama-server"), "myalias")

    def test_llama_reads_model(self):
        ident = {"alias": None, "model": "m.gguf", "backend": None, "port": None}
        self.assertEqual(
            resolve_title("llama", ident, "llama-server"), "llama.cpp [m.gguf]"
        )

    def test_lemonade_reads_backend(self):
        ident = {"alias": None, "model": None, "backend": "lemond", "port": None}
        self.assertEqual(
            resolve_title("lemonade", ident, "lemond"), "Lemonade [lemond]"
        )

    def test_unknown_engine_reads_model(self):
        ident = {"alias": None, "model": "m", "backend": None, "port": None}
        self.assertEqual(resolve_title("weird", ident, "eng"), "weird [m]")

    def test_plain_gpu_task_is_just_the_name(self):
        self.assertEqual(resolve_title(None, {}, "comfyui"), "comfyui")

    def test_known_engine_without_components_falls_to_name(self):
        ident = {"alias": None, "model": None, "backend": None, "port": None}
        self.assertEqual(
            resolve_title("tgi", ident, "text-generation-launcher"),
            "text-generation-launcher",
        )

    def test_every_engine_has_a_label_and_color(self):
        for engine in (
            "llama",
            "ollama",
            "vllm",
            "sglang",
            "tgi",
            "flm",
            "lemonade",
            "other",
        ):
            self.assertIn(engine, ENGINE_LABELS)
            self.assertTrue(ENGINE_LABELS[engine])
            self.assertIn(engine, ENGINE_COLORS)

    def test_palette_matches_the_design(self):
        self.assertEqual(
            ENGINE_COLORS,
            {
                "llama": "#4d9fff",
                "ollama": "#e8c33a",
                "vllm": "#b07fe8",
                "sglang": "#3ddc84",
                "tgi": "#ff8c42",
                "flm": "#ec60a0",
                "lemonade": "#d8e34b",
                "other": "#9aa0a6",
            },
        )


class FlagTests(unittest.TestCase):
    def test_value_aliases_canonicalized(self):
        argv = ["llama-server", "-m", "m.gguf", "-c", "8192", "-np", "2", "-ngl", "99"]
        self.assertEqual(
            parse_flags(argv),
            {"ctx-size": "8192", "parallel": "2", "n-gpu-layers": "99"},
        )

    def test_identity_flags_lifted_not_duplicated(self):
        argv = [
            "eng",
            "--model",
            "m",
            "--port",
            "80",
            "--alias",
            "a",
            "--model-id",
            "x/y",
        ]
        self.assertEqual(parse_flags(argv), {})

    def test_other_flags_keep_argv_spelling(self):
        argv = [
            "eng",
            "--temp",
            "0.7",
            "--top-k",
            "40",
            "--flash-attn",
            "on",
            "--seed=42",
        ]
        self.assertEqual(
            parse_flags(argv),
            {"temp": "0.7", "top-k": "40", "flash-attn": "on", "seed": "42"},
        )

    def test_every_alias_pair_canonicalizes(self):
        # Every entry of the alias table is exercised explicitly: both the
        # short and the long spelling of each pair must land on the canonical
        # key. Identity aliases (-m/--model) canonicalize to identity keys,
        # which parse_flags lifts out of the dict -- for those, assert the
        # canonical key the alias maps to and that the flag is dropped.
        for spelling, canonical in FLAG_ALIASES.items():
            with self.subTest(spelling=spelling):
                if canonical in IDENTITY_FLAGS:
                    self.assertEqual(parse_flags(["x", spelling, "v"]), {})
                else:
                    self.assertEqual(
                        parse_flags(["x", spelling, "v"]), {canonical: "v"}
                    )
        # Twin spellings of the same knob (e.g. -ngl and --gpu-layers)
        # canonicalize to the same key.
        self.assertEqual(
            parse_flags(["x", "-ngl", "5", "--gpu-layers", "6"]),
            {"n-gpu-layers": "6"},
        )
        self.assertEqual(
            parse_flags(["x", "-c", "5", "--ctx-len", "6"]), {"ctx-size": "6"}
        )

    def test_flag_aliases_cover_the_canonical_knobs(self):
        self.assertEqual(FLAG_ALIASES["-m"], "model")
        self.assertEqual(FLAG_ALIASES["-c"], "ctx-size")
        self.assertEqual(FLAG_ALIASES["-np"], "parallel")
        self.assertEqual(FLAG_ALIASES["-ngl"], "n-gpu-layers")

    def test_valueless_flags_get_null(self):
        # A flag with no value is still shown (value null), like today's
        # client rendering of `--flash-attn` with nothing after it.
        self.assertEqual(parse_flags(["eng", "--check"]), {"check": None})

    def test_negative_numeric_value_preserved(self):
        # A leading-dash token that is a negative number (-ngl -1) is the
        # flag's value, not the next option. Copilot review fix.
        self.assertEqual(parse_flags(["eng", "-ngl", "-1"]), {"n-gpu-layers": "-1"})
        self.assertEqual(
            parse_flags(["eng", "--n-gpu-layers", "-1"]), {"n-gpu-layers": "-1"}
        )
        # A real option after a negative number still starts a new flag.
        self.assertEqual(
            parse_flags(["eng", "-ngl", "-1", "--temp", "0.7"]),
            {"n-gpu-layers": "-1", "temp": "0.7"},
        )

    def test_harness_flags_dropped(self):
        # Agent-harness options (Claude Code & friends) are plumbing, not model
        # knobs: --settings is a 180+ char JSON blob, --allowedTools a long
        # comma list. They are dropped from flags so the card stays about the
        # model. The full argv still rides over D-Bus.
        settings_blob = '{"deniedMcpServers": [{"serverName": "Claude Browser"}]}'
        argv = [
            "claude",
            "--model",
            "claude-sonnet-5-5",
            "--settings",
            settings_blob,
            "--allowedTools",
            "mcp__ccd_session_spawn_task,mcp__ccd_session_dismiss_task",
            "--disallowedTools",
            "Edit(./**)",
            "--permission-mode",
            "auto",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--effort",
            "medium",
            "--plugin-dir",
            "/home/x/.claude/plugins/y",
            "--setting-sources",
            "user,project,local",
            "--allow-dangerously-skip-permissions",
        ]
        flags = parse_flags(argv)
        # --model is an identity flag (lifted to a named field), so flags is
        # empty: every harness option is dropped, nothing else survives.
        self.assertEqual(flags, {})
        for name in HARNESS_FLAGS:
            self.assertNotIn(name, flags)

    def test_harness_denylist_does_not_eat_real_knobs(self):
        # A real LLM server's knobs are untouched by the harness denylist.
        argv = [
            "llama-server",
            "-c",
            "4096",
            "-np",
            "2",
            "--flash-attn",
            "--temp",
            "0.7",
        ]
        self.assertEqual(
            parse_flags(argv),
            {"ctx-size": "4096", "parallel": "2", "flash-attn": None, "temp": "0.7"},
        )

    def test_harness_flag_with_inline_value_dropped(self):
        # The denylist keys on the canonical spelling, so the inline `=` form
        # (--settings=...) is dropped too, not just the space-separated form.
        self.assertEqual(parse_flags(["claude", '--settings={"a":1}']), {})
        self.assertEqual(parse_flags(["claude", "--allowedTools=a,b"]), {})


class SortTests(unittest.TestCase):
    def test_sort_llm_first_vram_desc(self):
        a = dict(LLAMA, pid=1, vram_kb=10)
        b = dict(LLAMA, pid=2, engine="vllm", vram_kb=99)
        c = dict(GPU, pid=3, gpu_pct=1.0, vram_kb=500)
        tasks = build_tasks({"llama": [a], "vllm": [b]}, [c])
        self.assertEqual([t["pid"] for t in tasks], [2, 1, 3])

    def test_null_vram_sorts_last(self):
        a = dict(LLAMA, pid=1, vram_kb=None)
        b = dict(LLAMA, pid=2, engine="vllm", vram_kb=5)
        tasks = build_tasks({"llama": [a], "vllm": [b]}, [])
        self.assertEqual([t["pid"] for t in tasks], [2, 1])

    def test_equal_vram_is_stable(self):
        a = dict(LLAMA, pid=1, vram_kb=10)
        b = dict(LLAMA, pid=2, engine="vllm", vram_kb=10)
        tasks = build_tasks({"llama": [a], "vllm": [b]}, [])
        self.assertEqual([t["pid"] for t in tasks], [1, 2])


class RedactCardTests(unittest.TestCase):
    ARGV = ["llama-server", "--api-key", "abc123", "--temp", "0.7"]

    def card(self, **task_over):
        argv = self.ARGV
        task = {
            "category": "llm",
            "engine": "llama",
            "title": "llama.cpp [m.gguf]",
            "model": "m.gguf",
            "backend": None,
            "port": "8080",
            "alias": None,
            "flags": {},
        }
        task.update(task_over)
        return {
            "pid": 10,
            "process": {
                "name": "llama-server",
                "user": "u",
                "unit": None,
                "cmdline": " ".join(argv),
                "argv": list(argv),
                "rss_kb": 100,
                "threads": 4,
                "cpu_pct": 1.0,
            },
            "gpu": {"pct": None, "vram_kb": None, "types": []},
            "task": task,
            "style": {"color": "#4d9fff"},
        }

    def test_masks_secret_flag_value(self):
        c = self.card()
        r = redact_card(c)
        self.assertIn("--api-key", r["process"]["argv"])
        self.assertNotIn("abc123", " ".join(r["process"]["argv"]))
        self.assertEqual(
            r["process"]["argv"],
            ["llama-server", "--api-key", "***", "--temp", "0.7"],
        )

    def test_rebuilds_cmdline_from_redacted_argv(self):
        r = redact_card(self.card())
        self.assertNotIn("abc123", r["process"]["cmdline"])
        self.assertEqual(
            r["process"]["cmdline"],
            " ".join(["llama-server", "--api-key", "***", "--temp", "0.7"]),
        )

    def test_masks_flag_dict_value(self):
        # The flag's NAME is the signal: a keyword in the name masks the value.
        # A harmless name and its value are both left alone.
        c = self.card(flags={"api-key": "abc123", "temp": "0.7", "route": "auth-v2"})
        r = redact_card(c)
        self.assertEqual(r["task"]["flags"]["api-key"], "***")
        self.assertEqual(r["task"]["flags"]["temp"], "0.7")
        self.assertEqual(r["task"]["flags"]["route"], "auth-v2")

    def test_identity_field_with_keyword_is_masked(self):
        # Identity fields run the same keyword check as flag names, so a model
        # path carrying `key` or an alias carrying `api` goes to `***`. The
        # threat model is deliberately low-effort, so over-masking is the safe
        # side; `port` carries no keyword and stays readable.
        c = self.card(model="/models/key-8b.gguf", alias="api-lab")
        r = redact_card(c)
        self.assertEqual(r["task"]["model"], "***")
        self.assertEqual(r["task"]["alias"], "***")
        self.assertEqual(r["task"]["port"], "8080")

    def test_none_flag_value_survives(self):
        c = self.card(flags={"flash-attn": None, "check": None})
        r = redact_card(c)
        self.assertIsNone(r["task"]["flags"]["flash-attn"])
        self.assertIsNone(r["task"]["flags"]["check"])

    def test_input_card_is_not_mutated(self):
        c = self.card(flags={"api-key": "abc123"})
        redact_card(c)
        self.assertEqual(c["task"]["flags"]["api-key"], "abc123")
        self.assertEqual(c["process"]["argv"][2], "abc123")

    def test_redaction_is_idempotent(self):
        # Task 4 runs a defensive second pass over already-redacted cards; it
        # must be a no-op on the mask rather than corrupting it.
        c = self.card(
            flags={"api-key": "abc123", "temp": "0.7"}, model="/models/key-8b.gguf"
        )
        once = redact_card(c)
        self.assertEqual(redact_card(once), once)

    def test_masks_inline_value_carrying_secret_keyword(self):
        # Copilot review fix: an option whose VALUE carries a secret keyword
        # (--alias auth-token=abc) is masked even though the option name is
        # clean, and a bare positional value carrying a keyword is masked too.
        c = self.card(
            argv=["llama-server", "--alias", "auth-token=abc", "/models/key-file.gguf"]
        )
        c["process"]["argv"] = [
            "llama-server",
            "--alias",
            "auth-token=abc",
            "/models/key-file.gguf",
        ]
        c["process"]["cmdline"] = " ".join(c["process"]["argv"])
        r = redact_card(c)
        argv = r["process"]["argv"]
        self.assertNotIn("auth-token=abc", " ".join(argv))
        self.assertNotIn("key-file", " ".join(argv))
        self.assertIn("--alias", argv)
        self.assertIn("***", argv)


class RedactionHookTests(unittest.TestCase):
    def test_build_tasks_output_is_redacted_end_to_end(self):
        # The hook at the end of build_tasks: no consumer (HTTP full view,
        # D-Bus, minimal view) can see a cleartext secret in a rendered field.
        argv = ["llama-server", "-m", "m.gguf", "--api-key", "abc123"]
        entry = dict(LLAMA, argv=argv, cmdline=" ".join(argv))
        t = build_tasks({"llama": [entry]}, [])[0]
        self.assertEqual(t["task"]["flags"]["api-key"], "***")
        self.assertNotIn("abc123", " ".join(t["process"]["argv"]))
        self.assertNotIn("abc123", t["process"]["cmdline"])
        self.assertEqual(
            t["process"]["argv"], ["llama-server", "-m", "m.gguf", "--api-key", "***"]
        )
        self.assertIn("--api-key ***", t["process"]["cmdline"])

    def test_gpu_only_card_is_redacted_too(self):
        argv = ["miner", "--api-token", "abc123"]
        proc = dict(GPU, pid=11, argv=argv, cmdline=" ".join(argv))
        t = build_tasks({}, [proc])[0]
        self.assertEqual(t["task"]["category"], "gpu")
        self.assertNotIn("abc123", " ".join(t["process"]["argv"]))
        self.assertEqual(t["process"]["argv"], ["miner", "--api-token", "***"])

    def test_card_fields_are_strings_only(self):
        # Today the contract is that no card field carries structured or
        # non-string payload (None-valued flags excepted).
        argv = ["llama-server", "-m", "m.gguf", "--port", "8080"]
        entry = dict(LLAMA, argv=argv)
        t = build_tasks({"llama": [entry]}, [])[0]
        for value in t["task"]["flags"].values():
            self.assertIsInstance(value, (str, type(None)))
        self.assertIsInstance(t["process"]["cmdline"], str)


class TitleRedactionAndNpuMerge(unittest.TestCase):
    def test_title_does_not_leak_masked_model(self):
        e = dict(
            LLAMA,
            model="my-api-key-model.gguf",
            argv=["llama-server", "-m", "my-api-key-model.gguf"],
        )
        card = build_tasks({"llama": [e]}, [])[0]
        self.assertEqual(card["task"]["model"], "***")
        self.assertNotIn("api-key", card["task"]["title"])
        # idempotent
        self.assertEqual(redact_card(card)["task"]["title"], card["task"]["title"])

    def test_plain_gpu_title_is_name(self):
        proc = {"pid": 5, "name": "comfyui", "argv": ["comfyui"], "vram_kb": 1}
        self.assertEqual(build_tasks({}, [proc])[0]["task"]["title"], "comfyui")

    def test_merge_keeps_llm_npu_type(self):
        e = dict(LLAMA, engine="flm", type=["npu"])
        proc = {
            "pid": e["pid"],
            "name": "flm",
            "argv": ["flm"],
            "type": ["compute"],
            "vram_kb": 1,
        }
        card = build_tasks({"flm": [e]}, [proc])[0]
        self.assertIn("npu", card["gpu"]["types"])
        self.assertIn("compute", card["gpu"]["types"])

    def test_duplicate_gpu_rows_coalesced(self):
        # Copilot review fix: the sampler appends NPU rows after GPU rows, so
        # a pid using both devices can appear twice in `procs`. build_tasks
        # coalesces them: union the device types, keep the higher vram.
        gpu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["compute"],
            "vram_kb": 100,
            "gpu_pct": 5.0,
        }
        npu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["npu"],
            "vram_kb": 50,
            "gpu_pct": 1.0,
        }
        tasks = build_tasks({}, [gpu_row, npu_row])
        self.assertEqual(len(tasks), 1)
        t = tasks[0]
        self.assertIn("compute", t["gpu"]["types"])
        self.assertIn("npu", t["gpu"]["types"])
        self.assertEqual(t["gpu"]["vram_kb"], 100)  # higher vram kept

    def test_coalesce_keeps_utilization_independent_of_vram(self):
        # Copilot review fix: a higher-vram row with a MISSING utilization must
        # not discard the only available reading from a lower-vram row.
        gpu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["compute"],
            "vram_kb": 100,
            "gpu_pct": None,
        }
        npu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["npu"],
            "vram_kb": 50,
            "gpu_pct": 100.0,
        }
        t = build_tasks({}, [gpu_row, npu_row])[0]
        self.assertEqual(t["gpu"]["vram_kb"], 100)  # higher vram still wins
        self.assertEqual(t["gpu"]["pct"], 100.0)  # but the reading survives

    def test_coalesce_zero_vram_row_does_not_overwrite_active_utilization(self):
        # Copilot review fix: a higher-vram row reporting ZERO utilization must
        # not overwrite an active device's reading. Zero is a real reading, so
        # it is kept when present; a None (missing) reading is what gets filled.
        gpu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["compute"],
            "vram_kb": 10,
            "gpu_pct": 80.0,
        }
        npu_row = {
            "pid": 7,
            "name": "x",
            "argv": ["x"],
            "type": ["npu"],
            "vram_kb": 99,
            "gpu_pct": 0.0,
        }
        t = build_tasks({}, [gpu_row, npu_row])[0]
        self.assertEqual(t["gpu"]["vram_kb"], 99)  # higher vram wins
        self.assertEqual(t["gpu"]["pct"], 80.0)  # active reading preserved


class CmdlineSummary(unittest.TestCase):
    def test_exe_plus_first_real_arg(self):
        argv = ["/usr/bin/llama-server", "-m", "/models/qwen.gguf", "--port", "8080"]
        self.assertEqual(cmdline_summary(argv), "llama-server /models/qwen.gguf")

    def test_first_non_flag_token_is_the_argument(self):
        # Best-effort: the first token not starting with "-" is taken as the
        # argument. A flag's value (0.0.0.0) is indistinguishable from a real
        # arg without full flag parsing, so it can be picked -- that is an
        # acceptable trade for a one-line summary.
        argv = ["llama-server", "--host", "0.0.0.0", "-c", "4096", "model.gguf"]
        self.assertEqual(cmdline_summary(argv), "llama-server 0.0.0.0")

    def test_leading_flags_before_the_real_arg(self):
        # When the argv starts with bare flags (no values), the first real
        # argument after them is picked.
        argv = ["llama-server", "--flash-attn", "--no-mmap", "model.gguf"]
        self.assertEqual(cmdline_summary(argv), "llama-server model.gguf")

    def test_exe_only_when_no_argument(self):
        self.assertEqual(
            cmdline_summary(["llama-server", "--flash-attn"]), "llama-server"
        )

    def test_empty_argv_is_empty_string(self):
        self.assertEqual(cmdline_summary([]), "")
        self.assertEqual(cmdline_summary(None), "")

    def test_negative_number_is_not_the_argument(self):
        # -1 is a flag value, not a real argument; skip it.
        argv = ["llama-server", "-ngl", "-1", "model.gguf"]
        self.assertEqual(cmdline_summary(argv), "llama-server model.gguf")

    def test_long_summary_is_capped_with_ellipsis(self):
        long_arg = "/a/" + "b" * 100
        s = cmdline_summary(["exe", long_arg])
        self.assertLessEqual(len(s), 60)
        self.assertTrue(s.endswith("…"))

    def test_agent_harness_argv_does_not_flood(self):
        # The real case that prompted this: an agent harness whose argv is a
        # wall of MCP tool names. The summary stays short.
        argv = [
            "/home/dae51d/.claude/local/node_modules/.bin/claude",
            "--model",
            "claude-sonnet-5-5",
            "--allowedTools",
            "mcp__ccd_session_spawn_task,mcp__ccd_session_dismiss_task,"
            + "mcp__ccd_session_mark_chapter,mcp__ccd_session_mgmt_list_sessions,"
            + "mcp__ccd_session_mgmt_get_session,mcp__ccd_session_mgmt_get_t",
        ]
        s = cmdline_summary(argv)
        self.assertEqual(s, "claude claude-sonnet-5-5")
        self.assertNotIn("mcp__ccd", s)

    def test_card_carries_summary_and_it_is_redacted(self):
        # The summary rides on the card and is rebuilt from the redacted argv,
        # so a secret-bearing first argument is masked, never leaked.
        entry = dict(LLAMA, argv=["llama-server", "--api-key", "supersecret"])
        t = build_tasks({"llama": [entry]}, [])[0]
        self.assertIn("cmdline_summary", t["process"])
        self.assertNotIn("supersecret", t["process"]["cmdline_summary"])


if __name__ == "__main__":
    unittest.main()
