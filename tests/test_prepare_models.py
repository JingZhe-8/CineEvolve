"""Exercise the release manifests and model installer without network or weights."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
    import prepare_models as installer
    import verify_checkpoint as verifier


def tree_hash(entries):
    raw = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class ModelPreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "release"
        self.models = self.root / "models"
        self.models.mkdir(parents=True)
        data = json.loads((ROOT / "models/registry.json").read_text(encoding="utf-8"))
        records = {record["id"]: record for record in data["models"]}
        self.final, self.flux = records["cineevolve-final"], records["flux-klein-9b"]
        self.assertEqual(self.final["checkpoint_manifest"], "final.sha256.json")
        self.assertEqual(self.flux["checkpoint_manifest"], "../configs/inference/flux_diffusers_22.sha256.json")
        self.assertRegex(self.flux["revision"], r"^[a-f0-9]{40}$")
        self.final_source = self.work / "policy"
        self.flux_source = self.work / "cache" / "snapshots" / self.flux["revision"]
        self.final_target = self.models / self.final["local_directory"]
        self.flux_target = self.models / self.flux["local_directory"]
        self.files = {}
        # Preserve every real release path, replacing only size and hash with tiny fixtures.
        for record, source, count in [(self.final, self.final_source, 20), (self.flux, self.flux_source, 22)]:
            rel = record["checkpoint_manifest"]
            manifest = verifier.load_manifest(ROOT / "models" / rel)
            self.assertEqual(record["tree_sha256"], manifest["tree_sha256"])
            self.assertEqual(len(manifest["files"]), count)
            self.files[source] = [e["path"] for e in manifest["files"]]
            for entry in manifest["files"]:
                path = source / entry["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = entry["path"].encode()
                path.write_bytes(payload)
                entry.update(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            record["tree_sha256"] = manifest["tree_sha256"] = tree_hash(manifest["files"])
            output = (self.models / rel).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(manifest), encoding="utf-8")
        self.registry = self.models / "registry.json"
        self.registry.write_text(json.dumps(data), encoding="utf-8")
        self.local_args = ["--final-source", str(self.final_source), "--flux-source", str(self.flux_source)]
        self.hub = Mock()
        for mock in [patch.object(installer, "ROOT", self.root),
                     patch.dict(sys.modules, {"huggingface_hub": self.hub})]:
            mock.start()
            self.addCleanup(mock.stop)

    def invoke(self, *args, status=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = installer.main(args)
        self.assertEqual(result, status, stderr.getvalue() + stdout.getvalue())
        return stdout.getvalue() + stderr.getvalue()

    def test_dry_run_and_missing_final_never_contact_hub(self):
        self.final.pop("repo_id")
        self.final.pop("revision")
        self.registry.write_text(json.dumps({"models": [self.final, self.flux]}), encoding="utf-8")
        before = set(self.models.iterdir())
        preview = self.invoke("--dry-run")
        for text in ["20 files", "22 files", "--final-source", "--final-repo", self.flux["revision"]]:
            self.assertIn(text, preview)
        self.assertIn("--final-source", self.invoke(status=1))
        self.assertEqual(set(self.models.iterdir()), before)
        self.hub.snapshot_download.assert_not_called()

    def test_local_import_filters_metadata_and_rechecks_existing_files(self):
        for name in (".gitattributes", "configuration.json", "README.md", "LICENSE.md"):
            self.assertNotIn(name, self.files[self.flux_source])
            (self.flux_source / name).write_bytes(b"extra")
        cache = self.final_source / ".cache" / "huggingface"
        cache.mkdir(parents=True)
        (cache / "metadata").write_bytes(b"extra")
        (self.final_source / "README.md").write_bytes(b"extra")
        self.invoke(*self.local_args)
        for source, target in [(self.final_source, self.final_target), (self.flux_source, self.flux_target)]:
            self.assertEqual({p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()},
                             set(self.files[source]))
            self.assertEqual((source / "README.md").read_bytes(), b"extra")
        self.invoke()
        self.final_source.rename(self.work / "moved")
        self.invoke(*self.local_args)
        extra = self.final_target / "user-file"
        extra.write_bytes(b"preserve")
        self.assertIn("user-file", self.invoke(status=1))
        self.assertEqual(extra.read_bytes(), b"preserve")
        self.hub.snapshot_download.assert_not_called()

    def test_pinned_hub_downloads_exact_paths_and_copy_fallback(self):
        revision = "ab" * 20
        self.hub.snapshot_download.side_effect = [str(self.final_source), str(self.flux_source)]
        with patch.object(os, "link", side_effect=OSError("different volume")):
            self.invoke("--final-repo", "fixture/policy", "--final-revision", revision)
        self.assertEqual([call.kwargs for call in self.hub.snapshot_download.call_args_list], [
            dict(repo_id="fixture/policy", revision=revision, allow_patterns=self.files[self.final_source]),
            dict(repo_id=self.flux["repo_id"], revision=self.flux["revision"],
                 allow_patterns=self.files[self.flux_source])])
        (self.final_target / "config.json").write_bytes(b"wrong")
        self.assertIn("config.json", self.invoke("--model", "final", status=1))
        self.assertEqual((self.final_source / "config.json").read_bytes(), b"config.json")

    def test_bad_hash_leaves_no_partial_target_or_staging_directory(self):
        before = set(self.models.iterdir())
        bad = self.final_source / "config.json"
        bad.write_bytes(b"X" * bad.stat().st_size)
        self.assertIn("config.json", self.invoke("--model", "final", *self.local_args[:2], status=1))
        self.assertEqual(set(self.models.iterdir()), before)
        self.assertTrue(bad.is_file())

    def test_refuses_unpinned_downloads_and_registry_mismatch(self):
        args = ["--model", "final", "--final-repo", "fixture/policy"]
        self.assertIn("40-hex", self.invoke(*args, "--final-revision", "main", status=1))
        self.final["tree_sha256"] = "0" * 64
        self.registry.write_text(json.dumps({"models": [self.final]}), encoding="utf-8")
        self.assertIn("registry", self.invoke("--model", "final", *self.local_args[:2], status=1))
        self.hub.snapshot_download.assert_not_called()

    def test_default_install_uses_both_release_snapshots(self):
        self.assertEqual(self.final["repo_id"], "neolith/CineEvolve")
        self.assertRegex(self.final["revision"], r"^[a-f0-9]{40}$")
        plan = self.invoke("--dry-run")
        self.assertIn("https://huggingface.co/black-forest-labs/FLUX.2-klein-9B", plan)
        self.assertNotIn("Private repository", plan)
        for record in (self.final, self.flux):
            self.assertIn(record["repo_id"] + "@" + record["revision"], plan)
        self.hub.snapshot_download.assert_not_called()
        self.hub.snapshot_download.side_effect = [str(self.final_source), str(self.flux_source)]
        self.invoke()
        self.assertEqual([call.kwargs for call in self.hub.snapshot_download.call_args_list], [
            dict(repo_id=record["repo_id"], revision=record["revision"], allow_patterns=self.files[source])
            for record, source in [(self.final, self.final_source), (self.flux, self.flux_source)]])
        self.hub.snapshot_download.reset_mock()
        self.invoke()
        self.hub.snapshot_download.assert_not_called()

    def test_hub_error_keeps_the_local_fallback_visible(self):
        self.hub.snapshot_download.side_effect = PermissionError("sensitive response")
        error = self.invoke(status=1)
        self.assertIn("--final-source", error)
        self.assertIn("Hub login", error)
        self.assertNotIn("sensitive response", error)
        self.assertFalse(self.final_target.exists())
        self.assertFalse(self.flux_target.exists())

    def test_concurrent_destination_is_preserved(self):
        check = installer.check

        def racing_check(root, manifest):
            check(root, manifest)
            self.final_target.mkdir()
            (self.final_target / "preserve").write_bytes(b"original")

        with patch.object(installer, "check", racing_check):
            out = self.invoke("--model", "final", *self.local_args[:2], status=1)
        self.assertIn("appeared", out)
        self.assertEqual((self.final_target / "preserve").read_bytes(), b"original")
        self.assertFalse(list(self.models.glob(".cineevolve-final-*")))

    def test_rejects_nonliteral_manifest_paths_even_with_matching_tree_hash(self):
        path = self.models / self.final["checkpoint_manifest"]
        manifest = verifier.load_manifest(path)
        for name in ["../escape", "/escape", "C:/escape", "a\\b", "a//b", "*.json", "a[0]", "NUL.txt", "CONFIG.JSON"]:
            with self.subTest(name=name):
                manifest["files"][0]["path"] = name
                manifest["tree_sha256"] = tree_hash(manifest["files"])
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Unsafe or duplicate"):
                    verifier.load_manifest(path)

    def test_hub_file_symlinks_materialize_as_regular_files(self):
        rel = "vae/diffusion_pytorch_model.safetensors"
        src = self.flux_source / rel
        blob = self.flux_source.parent.parent / "blobs" / "fixture"
        blob.parent.mkdir()
        src.rename(blob)
        try:
            src.symlink_to(os.path.relpath(blob, src.parent))
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Unprivileged Windows cannot create symlinks. Simulate only the OS
            # path resolution, then exercise real file operations and hashing.
            resolve = Path.resolve
            with patch.object(Path, "resolve", lambda p, strict=False: blob if p == src else resolve(p, strict)):
                self.invoke("--model", "flux", *self.local_args[2:])
        else:
            self.invoke("--model", "flux", *self.local_args[2:])
        dst = self.flux_target / rel
        self.assertFalse(dst.is_symlink())
        self.assertEqual(dst.read_bytes(), blob.read_bytes())

    def test_source_link_escape_rejected(self):
        src = self.final_source / "config.json"
        other = self.work / "outside.json"
        other.write_bytes(src.read_bytes())
        resolve = Path.resolve
        with patch.object(Path, "resolve", lambda p, strict=False: other if p == src else resolve(p, strict)):
            self.assertIn("Unsafe source", self.invoke("--model", "final", *self.local_args[:2], status=1))
        self.assertFalse(self.final_target.exists())

    def test_hub_errors_do_not_echo_transport_details(self):
        self.hub.snapshot_download.side_effect = RuntimeError("sensitive transport details")
        output = self.invoke("--model", "flux", status=1)
        self.assertIn("--flux-source", output)
        self.assertNotIn("sensitive transport details", output)
        self.assertFalse(self.flux_target.exists())


if __name__ == "__main__":
    unittest.main()
