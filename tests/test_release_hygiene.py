from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_check", ROOT / "tools" / "release_check.py")
release_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_check)


class ReleaseCheckTests(unittest.TestCase):
    def test_private_roots_not_exported_or_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("Public documentation", encoding="utf-8")
            for folder in (".local", "models", "outputs"):
                (root / folder).mkdir()
                (root / folder / "model.safetensors").write_bytes(b"private")
            result = release_check.audit(root)
            self.assertTrue(result["passed"])
            self.assertEqual([x["path"] for x in result["inventory"]], ["README.md"])
            self.assertEqual(set(result["excluded_roots_present"]), {".local", "models", "outputs"})

    def test_secret_content_is_detected_but_never_echoed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = "sk-" + "a" * 30
            (root / "configs").mkdir()
            (root / "configs" / "config.txt").write_text(secret, encoding="utf-8")
            result = release_check.audit(root)
            self.assertFalse(result["passed"])
            self.assertIn({"path": "configs/config.txt", "type": "provider_token"}, result["findings"])
            self.assertNotIn(secret, str(result))

    def test_private_paths_and_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = "/".join(["", "home", "private_user", "workspace", "data"])
            (root / "configs").mkdir()
            (root / "configs" / "config.txt").write_text(path, encoding="utf-8")
            (root / "configs" / "private.parquet").write_text("dataset", encoding="utf-8")
            result = release_check.audit(root)
            self.assertFalse(result["passed"])
            self.assertEqual({f["type"] for f in result["findings"]},
                             {"private_home_path", "weights_dataset_or_run_artifact"})
            self.assertNotIn(path, str(result))

    def test_model_metadata_scanned_and_inventory_excludes_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            for name in ("README.md", "registry.json", "final.sha256.json"):
                (root / "models" / name).write_text("{}", encoding="utf-8")
            (root / "models" / "weight.safetensors").write_bytes(b"private")
            with patch.object(release_check, "_git_tracked", return_value=(["models/registry.json"], None)):
                result = release_check.audit(root)
            self.assertTrue(result["passed"])
            self.assertEqual({x["path"] for x in result["inventory"]}, release_check.PUBLIC_MODEL_FILES)
            with patch.object(release_check, "_git_tracked", return_value=(["models/weight.safetensors"], None)):
                self.assertFalse(release_check.audit(root)["passed"])
            secret = "sk-" + "b" * 30
            (root / "models" / "registry.json").write_text(secret, encoding="utf-8")
            self.assertFalse(release_check.audit(root)["passed"])

    def test_unknown_top_level_and_requirement_source_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "unreviewed").mkdir()
            (root / "requirements").mkdir()
            # Synthetic private repository address; never contacted.
            dep = "package @ " + "git+ssh://" + "host.invalid/repo"
            (root / "requirements" / "policy.txt").write_text(dep, encoding="utf-8")
            result = release_check.audit(root)
            self.assertFalse(result["passed"])
            self.assertEqual({f["type"] for f in result["findings"]},
                             {"unexpected_public_root", "non_registry_dependency_source"})


if __name__ == "__main__":
    unittest.main()
