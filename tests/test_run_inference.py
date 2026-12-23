"""Exercise run.sh's Python entry without contacting services or using a GPU."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cineevolve.serving.flux_server import build_parser as flux_parser
from cineevolve.tools import FluxKlein9BExecutor
from test_inference_contract import ScriptedController

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_inference", ROOT / "scripts/run_inference.py")
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def response(data):
    return io.BytesIO(json.dumps(data).encode())


class RunInferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output = self.root / "outputs/lantern"
        self.args = ["--story-file", "examples/lantern/story.txt", "--shots", "4", "--seed", "16",
                     "--output", "outputs/lantern"]
        self.models = {"data": [{"id": "cineevolve-final"}]}
        self.ready = {"status": "ok", "loaded": True, "output_root": str(self.output.parent)}
        defaults = vars(flux_parser().parse_args([]))
        self.flux = dict(self.ready, single_flight=True, cpu_offload=False,
                         model=str(self.root / "models/FLUX.2-klein-9B"))
        for field in ("device", "dtype", "width", "height", "num_inference_steps", "guidance_scale"):
            self.flux[field] = defaults[field]
        for name in ("lantern", "snow"):
            story = Path("examples") / name / "story.txt"
            (self.root / story).parent.mkdir(parents=True)
            shutil.copyfile(ROOT / story, self.root / story)
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for mock in (patch.object(entry, "ROOT", self.root),
                     patch.object(entry.cli, "OpenAICompatiblePolicyClient", return_value=object()),
                     patch.object(entry.cli, "FluxHTTPExecutor", return_value=object())):
            mock.start()
            self.addCleanup(mock.stop)
        get = patch.object(entry, "urlopen", side_effect=AssertionError("network forbidden"))
        self.get = get.start()
        self.addCleanup(get.stop)

    def invoke(self, args, expected=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = entry.main(args)
        self.assertEqual(status, expected, stderr.getvalue())
        return stdout.getvalue(), stderr.getvalue()

    def test_examples_use_the_general_offline_check(self):
        with patch.dict(os.environ, {"CINEEVOLVE_POLICY_API_KEY": "private-value"}):
            for name, count, seed in (("lantern", 4, 16), ("snow", 5, 18)):
                args = ["--check", "--story-file", f"examples/{name}/story.txt",
                        "--shots", str(count), "--seed", str(seed)]
                out, _ = self.invoke(args)
                result = json.loads(out)
                self.assertFalse(result["network_used"])
                self.assertFalse(result["output_created"])
                self.assertEqual(result["story_id"], "story")
                self.assertEqual(result["base_seed"], seed)
                self.assertIsNone(result["seed_key"])
                self.assertEqual(result["shots"], count)
                self.assertEqual(result["max_attempts"], 10)
                self.assertNotIn("private-value", out)
        self.get.assert_not_called()
        self.assertFalse(self.output.parent.exists())

    def test_local_check_and_launch_reject_custom_service_arguments(self):
        with patch.object(entry, "services") as services:
            for option, value in (("--model", "custom-policy"),
                                  ("--policy-url", "http://127.0.0.1:19000"),
                                  ("--flux-url", "http://127.0.0.1:19080")):
                with self.subTest(option=option):
                    args = [*self.args, option, value]
                    for flags in (["--check"], []):
                        _, err = self.invoke(["--local", *flags, *args], 1)
                        self.assertIn("custom services", err)
                    self.invoke(["--check", *args])
            services.assert_not_called()
        self.get.assert_not_called()
        self.assertFalse(self.output.parent.exists())

    def test_check_only_validates_output_when_supplied(self):
        existing = self.root / "outputs/check"
        existing.mkdir(parents=True)
        marker = existing / "keep"
        marker.write_bytes(b"preserved")
        with patch.object(entry, "services") as services, patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            for flags in ([], ["--local"]):
                with self.subTest(flags=flags):
                    args = [*flags, "--check", "--story-file", "examples/lantern/story.txt"]
                    out, _ = self.invoke(args)
                    self.assertIsNone(json.loads(out)["output"])
                    _, err = self.invoke([*args, "--output", "outputs/check"], 1)
                    self.assertIn("already exists", err)
            services.assert_not_called()
        self.assertEqual(list(existing.parent.iterdir()), [existing])
        self.assertEqual(list(existing.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"preserved")
        self.get.assert_not_called()

    def test_reserved_placeholder_rejected_before_starting_models(self):
        story = self.root / "examples/lantern/story.txt"
        story.write_text("A sign reads <image>.", encoding="utf-8")
        with patch.object(entry, "services") as services:
            for flags in (["--check"], ["--local"], []):
                self.assertIn("reserved <image>", self.invoke([*flags, *self.args], 1)[1])
            services.assert_not_called()
        self.get.assert_not_called()

    def test_loopback_stays_local_with_environment_proxy(self):
        from urllib.request import proxy_bypass_environment
        for exclusions in ("", "example.org", "*"):
            with patch.dict(os.environ, {"HTTP_PROXY": "http://proxy.invalid", "NO_PROXY": exclusions}, clear=True):
                entry.direct_local_requests()
                for dest in ("localhost:18000", "127.0.0.1:18080", "[::1]:18080"):
                    self.assertTrue(proxy_bypass_environment(dest))
                if exclusions:
                    self.assertTrue(proxy_bypass_environment("example.org"))
                if exclusions != "*":
                    self.assertFalse(proxy_bypass_environment("other.invalid"))

    def test_custom_story_checks_use_native_arguments(self):
        args = ["--story-file", "examples/lantern/story.txt", "--output", "outputs/custom run", "--check"]
        auto = json.loads(self.invoke(args)[0])
        self.assertIsNone(auto["shots"])
        self.assertEqual(auto["seed_key"], 2026101901)
        self.assertEqual(auto["base_seed"], 1470051907)
        out, _ = self.invoke(args + ["--story-id", "lantern", "--seed-key", "test", "--shots", "6",
                                     "--max-attempts", "2"])
        result = json.loads(out)
        self.assertTrue(result["check_passed"])
        self.assertEqual(result["shots"], 6)
        self.assertEqual(result["max_attempts"], 2)
        self.assertEqual(result["story_id"], "lantern")
        self.assertEqual(result["seed_key"], "test")
        self.assertNotIn("rabbit lantern", out)
        self.get.assert_not_called()
        self.assertFalse(self.output.parent.exists())

    def test_direct_seed_preflight_and_run_agree(self):
        args = self.args
        plan = json.loads(self.invoke([*args, "--check"])[0])
        self.assertEqual(plan["base_seed"], 16)
        self.assertIsNone(plan["seed_key"])
        self.get.assert_not_called()
        self.assertFalse(self.output.exists())

        def controller(**kwargs):
            result = ScriptedController(self.output / "episodes", [5.0])
            result.store = kwargs["store"]
            result.config = kwargs["config"]
            return result

        self.get.side_effect = [response(self.models), response(self.flux)]
        with patch.object(entry.cli, "RefreshProtocolController", side_effect=controller):
            self.invoke(args)
        receipt = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["controller"]["base_seed"], 16)
        for field in ("base_seed", "seed_key", "story_id", "story_sha256", "shots"):
            self.assertEqual(receipt[field], plan[field])

    def test_missing_arguments_and_conflicting_seeds_are_usage_errors(self):
        cases = [[], ["--check"], ["--story-file", "examples/lantern/story.txt"],
                 [*self.args, "--seed-key", "test"], [*self.args, "--max-attempts", "11"]]
        for args in cases:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                entry.main(args)
        self.get.assert_not_called()

    def test_path_errors_do_not_contact_services_or_change_files(self):
        self.output.mkdir(parents=True)
        marker = self.output / "keep"
        marker.write_bytes(b"preserved")
        for args, error in ((self.args, "already exists"),
                            ([*self.args[:-1], "outputs/../elsewhere"], "under"),
                            (["--story-file", "missing.txt", "--output", "outputs/new"], "not found")):
            self.assertIn(error, self.invoke(args, 1)[1])
        self.assertEqual(marker.read_bytes(), b"preserved")
        self.get.assert_not_called()

    def test_preflight_rejects_offline_malformed_or_wrong_services(self):
        for responses, message in (
            ([ConnectionRefusedError()], "serve_policy.sh"),
            ([io.BytesIO(b"invalid payload")], "serve_policy.sh"),
            ([response({"data": [{"id": "other"}]})], "served-model-name"),
            ([response(self.models), TimeoutError()], "serve_flux.sh"),
            ([response(self.models), response(dict(self.flux, loaded=False))], "--eager-load"),
            ([response(self.models), response(dict(self.flux, output_root="other"))], "--output-root"),
        ):
            with self.subTest(message=message):
                self.get.side_effect = responses
                self.assertIn(message, self.invoke(self.args, 1)[1])
                self.assertFalse(self.output.parent.exists())
        entry.cli.OpenAICompatiblePolicyClient.assert_not_called()

    def test_managed_service_requires_all_flux_settings_before_generation(self):
        with self.assertRaisesRegex(ValueError, "missing") as raised:
            entry.check_flux_profile(self.ready, strict=True)
        for field in self.flux.keys() - self.ready.keys():
            self.assertIn(field, str(raised.exception))
        for field, wrong in (
            ("device", "cpu"), ("device", "cuda:"), ("device", "cuda:-1"), ("device", "cuda:0x"),
            ("device", None), ("dtype", "float16"), ("width", 1024), ("width", float(self.flux["width"])),
            ("height", "720"), ("num_inference_steps", 5), ("guidance_scale", 1.1),
            ("guidance_scale", True), ("guidance_scale", "1.0"), ("guidance_scale", float("nan")),
            ("single_flight", False), ("single_flight", 1), ("cpu_offload", True), ("cpu_offload", 0),
            ("model", str(self.root / "another/FLUX.2-klein-9B")),
        ):
            with self.subTest(field=field, wrong=wrong):
                with self.assertRaisesRegex(ValueError, field):
                    entry.check_flux_profile({**self.flux, field: wrong}, strict=True)
        self.assertFalse(self.output.parent.exists())
        entry.cli.OpenAICompatiblePolicyClient.assert_not_called()
        entry.cli.FluxHTTPExecutor.assert_not_called()

    def test_managed_service_accepts_indexed_cuda_and_integral_guidance(self):
        for device in ("cuda", "cuda:2"):
            entry.check_flux_profile(dict(self.flux, device=device, guidance_scale=1), strict=True)

    def test_executor_default_matches_registry_install_directory(self):
        registry = json.loads((ROOT / "models/registry.json").read_text(encoding="utf-8"))
        flux = next(m for m in registry["models"] if m["id"] == "flux-klein-9b")
        executor = FluxKlein9BExecutor()
        self.assertEqual(Path(executor.config.model_path), Path("models") / flux["local_directory"])

    def test_persistent_service_warns_on_model_directory_and_offloading(self):
        args = entry.parse_args(self.args)
        custom = dict(self.flux, model=str(self.root / "other/FLUX.2-klein-9B"), cpu_offload=True)
        self.get.side_effect = [response(self.models), response(custom)]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            entry.check_services(args)
        self.assertIn("model=", stderr.getvalue())
        self.assertIn("cpu_offload=", stderr.getvalue())

    def test_persistent_service_warns_on_custom_settings(self):
        args = entry.parse_args(self.args)
        self.get.side_effect = [response(self.models), response(dict(self.flux, width=512))]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            entry.check_services(args)
        self.assertIn("width=1280", stderr.getvalue())

    def test_pool_checks_each_worker_before_generation(self):
        args = entry.parse_args(self.args)
        for second_root in (self.ready["output_root"], "unshared"):
            flux = {"status": "ok", "worker_count": 2, "workers": [
                {"health": self.flux}, {"health": dict(self.flux, output_root=second_root)}]}
            self.get.side_effect = [response(self.models), response(flux)]
            if second_root == "unshared":
                with self.assertRaisesRegex(ValueError, "output-root"):
                    entry.check_services(args)
            else:
                entry.check_services(args)

    def test_local_retries_loading_but_stops_on_configuration_mismatch(self):
        self.get.side_effect = [
            ConnectionRefusedError(), response({"data": []}),
            response(self.models), response(dict(self.ready, loaded=False)),
            response(self.models), response(dict(self.flux, width=512)),
        ]
        with patch("local_services.ROOT", self.root), patch("local_services.launch_specs", return_value=[]), \
             patch("local_services.time.sleep") as sleep:
            _, err = self.invoke(["--local", *self.args], 1)
        self.assertIn("width", err)
        self.assertEqual(sleep.call_count, 3)
        self.assertFalse(self.output.exists())

    def test_mocked_story_preserves_native_export_and_warns_about_shot_count(self):
        def controller(**kwargs):
            result = ScriptedController(self.output / "episodes", [5.0])
            result.store = kwargs["store"]
            result.config = kwargs["config"]
            return result

        self.get.side_effect = [response(self.models), response(self.flux)]
        with patch.object(entry.cli, "RefreshProtocolController", side_effect=controller), \
             patch.dict(os.environ, {"CINEEVOLVE_POLICY_API_KEY": "private-value"}):
            out, err = self.invoke(self.args)
        policy, flux = (call.args[0] for call in self.get.call_args_list)
        self.assertEqual(policy.full_url, "http://127.0.0.1:18000/v1/models")
        self.assertEqual(policy.get_header("Authorization"), "Bearer private-value")
        self.assertEqual(flux.full_url, "http://127.0.0.1:18080/health")
        self.assertFalse(flux.has_header("Authorization"))
        self.assertNotIn("private-value", out + err)
        self.assertIn("requested 4 shots, generated 1", err)
        for filename in ("index.html", "result.json", "final"):
            self.assertTrue((self.output / filename).exists())
            self.assertIn(str(self.output / filename), out)
        config = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(config["base_seed"], 16)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash on POSIX")
    def test_shell_preserves_spaces_from_a_different_working_directory(self):
        result = subprocess.run(
            ["bash", str(ROOT / "run.sh"), "--story-file", "examples/lantern/story.txt",
             "--output", "outputs/a test directory", "--seed", "0", "--check"],
            cwd=self.root, env=dict(os.environ, PYTHON=sys.executable), capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["output"], str(ROOT / "outputs/a test directory"))
        self.assertEqual(json.loads(result.stdout)["base_seed"], 0)


if __name__ == "__main__":
    unittest.main()
