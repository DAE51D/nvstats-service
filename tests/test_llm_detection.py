import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import nvstats_poll as poll
from nvstats_poll import _classify_llm, _lemonade_backend, _llm_model


class LlmDetectionTests(unittest.TestCase):
    def test_existing_engines(self):
        self.assertEqual(
            _classify_llm(["/opt/llama/llama-server", "--model", "m.gguf"]), "llama"
        )
        self.assertEqual(_classify_llm(["ollama", "serve"]), "ollama")

    def test_vllm_console_and_python_module(self):
        self.assertEqual(_classify_llm(["vllm", "serve", "org/model"]), "vllm")
        argv = [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            "org/model",
        ]
        self.assertEqual(_classify_llm(argv), "vllm")
        self.assertEqual(_llm_model("vllm", argv), "org/model")

    def test_sglang_launch_forms(self):
        argv = ["sglang", "serve", "--model-path", "org/model", "--port", "30000"]
        self.assertEqual(_classify_llm(argv), "sglang")
        self.assertEqual(_llm_model("sglang", argv), "org/model")
        module_argv = ["python", "-m", "sglang.launch_server", "--model-path=org/model"]
        self.assertEqual(_classify_llm(module_argv), "sglang")
        self.assertEqual(_llm_model("sglang", module_argv), "org/model")

    def test_tgi_launcher(self):
        argv = ["text-generation-launcher", "--model-id", "org/model", "--port", "8080"]
        self.assertEqual(_classify_llm(argv), "tgi")
        self.assertEqual(_llm_model("tgi", argv), "org/model")

    def test_non_model_clients_are_ignored(self):
        self.assertIsNone(_classify_llm(["code", "--extension", "vllm-helper"]))
        self.assertIsNone(_classify_llm([]))

    def test_unified_llama_cli(self):
        # llama.cpp v1.0 ships one unified `llama` binary with subcommands;
        # a bare invocation with no subcommand is just the help screen.
        self.assertEqual(_classify_llm(["llama", "serve", "-m", "m.gguf"]), "llama")
        self.assertEqual(
            _classify_llm(["/opt/llama/bin/llama", "cli", "-m", "m.gguf"]), "llama"
        )
        self.assertIsNone(_classify_llm(["llama"]))

    def test_lemonade_daemon_and_backends(self):
        self.assertEqual(_classify_llm(["/usr/bin/lemond"]), "lemonade")
        argv = [
            "/var/lib/lemonade/lemonade/bin/loom/rocm/loom-server",
            "--port",
            "8080",
        ]
        self.assertEqual(_classify_llm(argv), "lemonade")
        self.assertEqual(_lemonade_backend(argv[0]), "loom")
        self.assertEqual(
            _lemonade_backend(
                "/home/u/.local/share/lemonade/lemonade/bin/halogen/rocm/halogen"
            ),
            "halogen",
        )
        # Name rules win over the path rule: rich cards survive.
        self.assertEqual(
            _classify_llm(
                [
                    "/var/lib/lemonade/lemonade/bin/llamacpp/vulkan/llama-server",
                    "-m",
                    "m.gguf",
                ]
            ),
            "llama",
        )
        self.assertEqual(
            _classify_llm(
                ["/var/lib/lemonade/lemonade/bin/flm/npu/flm-real", "serve", "m"]
            ),
            "flm",
        )

    def test_model_extension_catch_all(self):
        self.assertEqual(
            _classify_llm(["engine", "--model", "/models/q.gguf", "--port", "80"]),
            "other",
        )
        self.assertEqual(
            _classify_llm(["basalt", "--serve", "--model", "/opt/m/Q4-NVFP4.basalt"]),
            "other",
        )
        self.assertEqual(
            _classify_llm(["whisper-server", "-m", "/models/ggml-small.bin"]), "other"
        )
        self.assertIsNone(_classify_llm(["cat", "/tmp/notes.txt"]))

    def test_model_flag_catch_all(self):
        # Policy change 2026-12-14: the owner accepts false positives over
        # missed engines, so a bare model flag is enough to earn a card.
        self.assertEqual(
            _classify_llm(["python", "my_app.py", "--model", "org/model"]), "other"
        )
        self.assertEqual(
            _classify_llm(["some-engine", "--model-path", "/models/x"]), "other"
        )
        self.assertEqual(_classify_llm(["dynalm", "run", "./my-model.gguf"]), "other")
        self.assertEqual(
            _classify_llm(
                [
                    "python",
                    "-m",
                    "serve.server",
                    "--engine-bin",
                    "/opt/basalt/bin/basalt",
                ]
            ),
            "other",
        )
        self.assertIsNone(_classify_llm(["code", "--extension", "vllm-helper"]))


class SignalEdgeCaseTests(unittest.TestCase):
    def test_flag_equals_form_is_detected(self):
        self.assertEqual(_classify_llm(["eng", "--model=foo/bar"]), "other")
        self.assertEqual(_classify_llm(["eng", "--model-path=/m/x"]), "other")
        self.assertEqual(_classify_llm(["eng", "--model="]), "other")

    def test_excluded_extensions_are_not_signals(self):
        for name in ("a.pkl", "a.sft", "a.h5", "a.tflite", "a.mlmodel"):
            self.assertIsNone(_classify_llm(["viewer", name]), name)

    def test_lemonade_backend_must_be_a_directory(self):
        self.assertIsNone(_lemonade_backend("/x/lemonade/bin/lemonade-cli"))
        self.assertEqual(_lemonade_backend("/x/lemonade/bin/loom/loom"), "loom")

    def test_lemonade_model_reads_any_model_flag(self):
        argv = ["/v/lemonade/bin/loom/rocm/loom-server", "--model-path", "/m/x"]
        self.assertEqual(_llm_model("lemonade", argv), "/m/x")
        self.assertEqual(
            _llm_model("lemonade", ["/v/lemonade/bin/loom/x/s", "--model=/m/y"]),
            "/m/y",
        )


class OtherEntryFallbackTests(unittest.TestCase):
    def _sample(self, pid, argv, name="eng"):
        status = {"Name": name, "VmRSS": "1024 kB", "Threads": "1"}
        with (
            mock.patch.object(poll.os, "listdir", return_value=[pid]),
            mock.patch.object(poll, "_proc_cmdline", return_value=argv),
            mock.patch.object(poll, "_proc_status", return_value=status),
            mock.patch.object(poll, "_proc_cpu_pct", return_value=0.0),
            mock.patch.object(poll, "_fdinfo_gpu_stats", return_value=None),
            mock.patch.object(poll, "_username", return_value="u"),
            mock.patch.object(poll, "owning_unit", return_value=None),
        ):
            return poll.llm_sample()

    def test_valueless_flag_falls_back_to_process_name(self):
        sample = self._sample("44", ["eng", "--serve", "--model"])
        self.assertEqual(sample["other"][0]["model"], "eng")

    def test_lemonade_entry_carries_backend(self):
        argv = ["/v/lemonade/bin/loom/rocm/loom-server", "--port", "8080"]
        sample = self._sample("45", argv, name="loom-server")
        self.assertEqual(sample["lemonade"][0]["backend"], "loom")

    def test_basalt_wrapper_and_engine_both_render(self):
        wrapper = [
            "python",
            "-m",
            "serve.server",
            "--engine-bin",
            "/opt/basalt/bin/basalt",
        ]
        engine = ["/opt/basalt/bin/basalt", "--serve", "--model", "/m/Q4.basalt"]
        models = []
        for pid, argv in (("46", wrapper), ("47", engine)):
            models.append(self._sample(pid, argv)["other"][0]["model"])
        self.assertEqual(models, ["/opt/basalt/bin/basalt", "/m/Q4.basalt"])


class OtherEntryModelTests(unittest.TestCase):
    """The 'other' card's model field decides whether the desktop clients
    render it: onvtop drops other/unknown entries without a model and knvtop
    filters them out. The Basalt wrapper (python -m serve.server
    --engine-bin /opt/basalt/bin/basalt) matches via a model FLAG whose value
    is not a model file, so the flag's value must become the model — the
    Review Focus expects this wrapper visible in every client."""

    def test_flag_only_match_still_gets_a_model(self):
        argv = [
            "python",
            "-m",
            "serve.server",
            "--engine-bin",
            "/opt/basalt/bin/basalt",
        ]
        status = {"Name": "python", "VmRSS": "1024 kB", "Threads": "2"}
        with (
            mock.patch.object(poll.os, "listdir", return_value=["42"]),
            mock.patch.object(poll, "_proc_cmdline", return_value=argv),
            mock.patch.object(poll, "_proc_status", return_value=status),
            mock.patch.object(poll, "_proc_cpu_pct", return_value=0.0),
            mock.patch.object(poll, "_fdinfo_gpu_stats", return_value=None),
            mock.patch.object(poll, "_username", return_value="u"),
            mock.patch.object(poll, "owning_unit", return_value=None),
        ):
            sample = poll.llm_sample()
        self.assertEqual(len(sample["other"]), 1)
        self.assertEqual(sample["other"][0]["model"], "/opt/basalt/bin/basalt")

    def test_model_file_signal_still_wins(self):
        argv = ["dynalm", "run", "./my-model.gguf", "--model", "ignored"]
        status = {"Name": "dynalm", "VmRSS": "1024 kB", "Threads": "1"}
        with (
            mock.patch.object(poll.os, "listdir", return_value=["43"]),
            mock.patch.object(poll, "_proc_cmdline", return_value=argv),
            mock.patch.object(poll, "_proc_status", return_value=status),
            mock.patch.object(poll, "_proc_cpu_pct", return_value=0.0),
            mock.patch.object(poll, "_fdinfo_gpu_stats", return_value=None),
            mock.patch.object(poll, "_username", return_value="u"),
            mock.patch.object(poll, "owning_unit", return_value=None),
        ):
            sample = poll.llm_sample()
        self.assertEqual(sample["other"][0]["model"], "./my-model.gguf")


if __name__ == "__main__":
    unittest.main()
