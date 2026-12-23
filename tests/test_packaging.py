"""Build and install a wheel offline into a temporary target, then read final data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_installed_wheel_is_self_contained_without_source_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "source"
            source.mkdir()
            shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
            for name in ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "LICENSE-APACHE-2.0", "MANIFEST.in"):
                if (ROOT / name).exists():
                    shutil.copyfile(ROOT / name, source / name)
            wheels = work / "wheels"
            env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONDONTWRITEBYTECODE="1")
            build = subprocess.run([sys.executable, "-B", "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-index", "--wheel-dir", str(wheels), str(source)],
                                   cwd=work, env=env, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            wheel_paths = list(wheels.glob("cineevolve-*.whl"))
            self.assertEqual(len(wheel_paths), 1)
            import zipfile
            with zipfile.ZipFile(wheel_paths[0]) as wheel:
                for filename in ("LICENSE", "NOTICE", "LICENSE-APACHE-2.0"):
                    stored = [n for n in wheel.namelist() if n.endswith("/" + filename)]
                    self.assertEqual(len(stored), 1)
                    self.assertEqual(wheel.read(stored[0]), (ROOT / filename).read_bytes())
            target = work / "installed"
            installed = subprocess.run([sys.executable, "-B", "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(target), str(wheel_paths[0])],
                                       cwd=work, env=env, capture_output=True, text=True)
            self.assertEqual(installed.returncode, 0, installed.stdout + installed.stderr)
            code = ("import sys,json,hashlib,pathlib; sys.path.insert(0," + repr(str(target)) + "); "
                    "from cineevolve.prompts import PromptRegistry,runtime_prompt; "
                    "p=PromptRegistry.for_version('final'); p.verify(); "
                    "assert p.root.is_relative_to(pathlib.Path(" + repr(str(target)) + ")); "
                    "print(json.dumps({r:hashlib.sha256(runtime_prompt(p,r).encode()).hexdigest() for r in ('initial','revision','evaluation')}))")
            tested = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=work, env=env, capture_output=True, text=True)
            self.assertEqual(tested.returncode, 0, tested.stderr)
            from test_inference_contract import EXPECTED_RUNTIME_HASHES
            self.assertEqual(json.loads(tested.stdout), EXPECTED_RUNTIME_HASHES)


if __name__ == "__main__":
    unittest.main()
