import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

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


if __name__ == "__main__":
    unittest.main()
