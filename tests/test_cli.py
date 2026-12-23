from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cineevolve.inference import cli
from test_inference_contract import ScriptedController


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.story = self.root / "story.txt"
        self.story.write_text("Two friends open a wooden box.", encoding="utf-8")
        self.output = self.root / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, *extra):
        return cli.parser().parse_args(["--story-file", str(self.story), "--story-id", "box",
            "--seed-key", "seed01", "--shots", "5", "--output", str(self.output), *extra])

    def test_check_has_no_network_no_output_and_frozen_controller_contract(self):
        with patch.object(cli, "OpenAICompatiblePolicyClient", side_effect=AssertionError("network forbidden")), \
             patch.object(cli, "FluxHTTPExecutor", side_effect=AssertionError("network forbidden")):
            result = cli.run(self.args("--check"))
        self.assertTrue(result["check_passed"])
        self.assertFalse(result["network_used"])
        self.assertFalse(self.output.exists())
        config = result["configuration"]
        self.assertEqual(config["controller"]["max_cycles"], 10)
        self.assertEqual(config["controller"]["score_threshold"], 5.0)
        self.assertTrue(config["controller"]["require_score_improvement"])
        self.assertTrue(config["controller"]["retry_no_op_until_max_cycles"])
        self.assertTrue(config["user_prompt"].endswith("Create exactly 5 storyboard shots."))
        self.assertTrue(config["prompt_files"])

    def test_seed_derivation_is_stable_and_depends_on_story_and_seed_key(self):
        config = cli.run(self.args("--check"))["configuration"]
        serialized = json.dumps({"story": "box", "round": "seed01"}, sort_keys=True, separators=(",", ":"))
        expected = int(hashlib.sha256(serialized.encode()).hexdigest()[:8], 16) % 2147480000
        self.assertEqual(config["base_seed"], expected)
        self.assertEqual(cli.run(self.args("--check"))["configuration"]["base_seed"], expected)
        changed_seed = self.args("--check")
        changed_seed.seed_key = "seed02"
        changed_story = self.args("--check")
        changed_story.story_id = "another_box"
        self.assertNotEqual(cli.run(changed_seed)["configuration"]["base_seed"], expected)
        self.assertNotEqual(cli.run(changed_story)["configuration"]["base_seed"], expected)

    def test_explicit_base_seed_reaches_controller_and_bypasses_id_hash(self):
        for seed in (0, 42, 2147479999):
            for story_id in ("story", "another_box"):
                with self.subTest(seed=seed, story_id=story_id):
                    args = cli.parser().parse_args([
                        "--story-file", str(self.story), "--output", str(self.output),
                        "--story-id", story_id, "--seed", str(seed), "--check",
                    ])
                    config = cli.run(args)["configuration"]
                    self.assertEqual(config["base_seed"], seed)
                    self.assertEqual(config["controller"]["base_seed"], seed)
                    self.assertIsNone(config["seed_key"])
                    self.assertEqual(config["story_id"], story_id)
        self.assertFalse(self.output.exists())

    def test_explicit_seed_rejects_invalid_values_and_seed_key(self):
        argv = ["--story-file", str(self.story), "--output", str(self.output), "--check"]
        for value in ("-1", "2147480000"):
            with self.subTest(seed=value), self.assertRaisesRegex(ValueError, "--seed"):
                cli.run(cli.parser().parse_args([*argv, "--seed", value]))
        for extra in (["--seed", "abc"], ["--seed", "42", "--seed-key", "2026101901"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parser().parse_args([*argv, *extra])
        self.assertFalse(self.output.exists())

    def test_existing_output_is_refused_without_mutation(self):
        self.output.mkdir()
        marker = self.output / "preserved.txt"
        marker.write_bytes(b"existing result")
        with patch.object(cli, "OpenAICompatiblePolicyClient", side_effect=AssertionError("network forbidden")):
            with self.assertRaises(FileExistsError):
                cli.run(self.args())
        self.assertEqual(marker.read_bytes(), b"existing result")
        self.assertEqual([p.name for p in self.output.iterdir()], ["preserved.txt"])

    def test_numeric_seed_key_matches_original_integer_round_digest(self):
        args = self.args("--check")
        args.seed_key = "2026101901"
        config = cli.run(args)["configuration"]
        serialized = json.dumps({"story": "box", "round": 2026101901}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        expected = int(hashlib.sha256(serialized.encode()).hexdigest()[:8], 16) % 2147480000
        self.assertIsInstance(config["seed_key"], int)
        self.assertEqual(config["seed_key"], 2026101901)
        self.assertEqual(config["base_seed"], expected)
        string_digest = json.dumps({"story": "box", "round": "2026101901"}, sort_keys=True, separators=(",", ":"))
        wrong = int(hashlib.sha256(string_digest.encode()).hexdigest()[:8], 16) % 2147480000
        self.assertNotEqual(config["base_seed"], wrong)

    def test_invalid_budgets_and_path_traversal_are_rejected(self):
        for value in (0, 11, -1):
            with self.assertRaises(ValueError):
                cli.controller_config(7, value)
        args = self.args("--check")
        args.story_id = "../outside"
        with self.assertRaises(ValueError):
            cli.run(args)
        self.assertFalse(self.output.exists())

    def test_invalid_inputs_fail_before_output_or_service_calls(self):
        cases = [
            ("--policy-url", "http://localhost:65536"),
            ("--flux-url", "http://localhost:0"),
            ("--policy-url", "http://bad host"),
            ("--model", ""),
            ("--model", "   "),
            ("--model", "bad name"),
            ("--model", "bad\x01name"),
        ]
        with patch.object(cli, "OpenAICompatiblePolicyClient", side_effect=AssertionError("network forbidden")):
            for flags in (["--check"], []):
                for option, value in cases:
                    with self.subTest(flags=flags, option=option, value=value), self.assertRaises(ValueError):
                        cli.run(self.args(*flags, option, value))
            self.story.write_text("A sign reads <image>.", encoding="utf-8")
            for flags in (["--check"], []):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "reserved <image>"):
                    cli.run(self.args(*flags))
        self.assertFalse(self.output.exists())

    def run_with_mocked_model(self):
        def factory(**kwargs):
            controller = ScriptedController(self.output / "episodes", [5.0])
            controller.store = kwargs["store"]
            controller.config = kwargs["config"]
            return controller
        with patch.object(cli, "OpenAICompatiblePolicyClient", return_value=object()), \
             patch.object(cli, "FluxHTTPExecutor", return_value=object()), \
             patch.object(cli, "RefreshProtocolController", side_effect=factory):
            return cli.run(self.args())

    def test_manifest_and_export_hashes_from_mocked_model_calls(self):
        result = self.run_with_mocked_model()
        self.assertEqual(result["state"], "complete")
        for name in ("result.json", "status.json"):
            self.assertEqual(json.loads((self.output / name).read_text(encoding="utf-8")), result)
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["accepted_versions"], 1)
        # A short model output is reported honestly, not silently padded.
        self.assertFalse(result["shot_count_matches"])
        self.assertEqual(result["run_sha256"], hashlib.sha256((self.output / "run.json").read_bytes()).hexdigest())
        manifest = json.loads((self.output / "run.json").read_text())
        self.assertEqual(manifest["story_sha256"], hashlib.sha256(self.story.read_bytes()).hexdigest())
        for image in result["images"]:
            self.assertEqual(hashlib.sha256((self.output / image["path"]).read_bytes()).hexdigest(), image["sha256"])
            self.assertEqual((self.output / image["path"]).read_bytes(), (self.output / image["source"]).read_bytes())
        self.assertTrue((self.output / "index.html").is_file())

    def test_html_write_failure_does_not_publish_success(self):
        write_text = Path.write_text

        def fail_html(path, *args, **kwargs):
            if path.name == "index.html":
                self.assertFalse((self.output / "result.json").exists())
                raise OSError("synthetic HTML write failure")
            return write_text(path, *args, **kwargs)

        with patch.object(Path, "write_text", fail_html), self.assertRaisesRegex(OSError, "HTML write"):
            self.run_with_mocked_model()
        status = json.loads((self.output / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["error_type"], "OSError")
        self.assertNotIn("self_score", status)
        self.assertFalse((self.output / "result.json").exists())
        self.assertTrue((self.output / "final" / "shot_01.png").is_file())

    def test_failed_completion_status_leaves_no_success_report(self):
        atomic = cli.atomic

        def fail_status(path, value):
            if path.name == "status.json" and value["state"] == "complete":
                raise OSError("synthetic status write failure")
            atomic(path, value)

        with patch.object(cli, "atomic", fail_status), self.assertRaisesRegex(OSError, "status write"):
            self.run_with_mocked_model()
        status = json.loads((self.output / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "failed")
        self.assertFalse((self.output / "result.json").exists())

    def test_failed_generation_keeps_staging_and_never_assigns_zero_score(self):
        def factory(**kwargs):
            controller = ScriptedController(self.output / "episodes", [])
            controller.store = kwargs["store"]
            controller.config = kwargs["config"]
            def fail(**unused):
                raise RuntimeError("synthetic evaluator failure")
            controller._call_evaluation = fail
            return controller
        with patch.object(cli, "OpenAICompatiblePolicyClient", return_value=object()), \
             patch.object(cli, "FluxHTTPExecutor", return_value=object()), \
             patch.object(cli, "RefreshProtocolController", side_effect=factory):
            with self.assertRaisesRegex(RuntimeError, "synthetic evaluator failure"):
                cli.run(self.args())
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual(status["state"], "failed")
        self.assertNotIn("self_score", status)
        self.assertFalse((self.output / "result.json").exists())
        self.assertTrue(list((self.output / "failed_staging").rglob("shot_01.png")))
        self.assertTrue((self.output / "run.json").is_file())

    def test_bad_source_hash_blocks_success_report(self):
        def factory(**kwargs):
            controller = ScriptedController(self.output / "episodes", [5.0])
            controller.store = kwargs["store"]
            native_run = controller.run
            def corrupt(**run_kwargs):
                result = native_run(**run_kwargs)
                Path(result.delivered.images[0].path).write_bytes(b"tampered")
                return result
            controller.run = corrupt
            return controller
        with patch.object(cli, "OpenAICompatiblePolicyClient", return_value=object()), \
             patch.object(cli, "FluxHTTPExecutor", return_value=object()), \
             patch.object(cli, "RefreshProtocolController", side_effect=factory):
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                cli.run(self.args())
        self.assertEqual(json.loads((self.output / "status.json").read_text())["state"], "failed")
        self.assertFalse((self.output / "result.json").exists())

    def test_cli_import_keeps_heavy_frameworks_unloaded(self):
        src = str(Path(cli.__file__).resolve().parents[2])
        code = ("import sys; sys.path.insert(0, " + repr(src) + "); "
                "import cineevolve.inference.cli; "
                "bad=[x for x in sys.modules if x.split('.')[0] in {'torch','diffusers','transformers'}]; "
                "assert not bad, bad")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
