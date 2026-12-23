"""Read-only public-tree audit. Findings never include matched secret content.

This is a conservative release hygiene check, not a proof of license clearance
or a replacement for manual review. Local model links and run outputs are not
public exports. Do not publish the working directory with an indiscriminate tar.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess


PRIVATE_ROOTS = {".local", "outputs"}
PUBLIC_DIRECTORIES = {"assets", "configs", "docs", "examples", "models", "requirements", "scripts", "src", "tests", "tools"}
PUBLIC_ROOT_FILES = {"run.sh", "LICENSE", "NOTICE", "LICENSE-APACHE-2.0", "README.md", "README.zh-CN.md", "pyproject.toml", ".gitignore", ".gitattributes", "MANIFEST.in"}
PUBLIC_MODEL_FILES = {"models/README.md", "models/registry.json", "models/final.sha256.json"}
BUILD_ROOTS = {".venv-policy", ".venv-image", ".git", ".venv", "venv", "build", "dist", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
BINARY_ARTIFACTS = {".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".parquet", ".arrow", ".npy", ".npz", ".pkl", ".pickle", ".tar", ".tgz", ".zip", ".mp4", ".mov"}
SENSITIVE_NAMES = {"id_rsa", "id_ed25519", "credentials", "credentials.json", "token.json", ".env", "known_hosts", "authorized_keys"}
DEMO_MANIFEST = "examples/demo_assets.json"
DEMO_SCHEMA = "cineevolve-demo-assets-v1"
STORY_SHOTS = {"lantern": 4, "snow": 5}
DEMO_DIRECTORIES = {PurePosixPath("examples", name, "expected") for name in STORY_SHOTS}
EXAMPLE_DIRS = {"examples", *(f"examples/{name}" for name in STORY_SHOTS),
                *(p.as_posix() for p in DEMO_DIRECTORIES)}
EXAMPLE_FILES = {"examples/README.md", DEMO_MANIFEST}
for story, count in STORY_SHOTS.items():
    EXAMPLE_FILES.update(f"examples/{story}/{name}" for name in ("story.txt", "README.md", "expected.json"))
    EXAMPLE_FILES.update(f"examples/{story}/expected/shot_{n:02d}.png" for n in range(1, count + 1))
PAPER_TEASER_PATH = "assets/teaser.png"
PAPER_TEASER = {
    "sha256": "af1adde9f87dc1f2dd78118a2cfa60413636759c5f0fbd96ec75e2c48a480d11",
    "width": 1685, "height": 600, "bytes": 448830,
}
MAX_DEMO_ASSET_BYTES = 64 * 1024 * 1024
MAX_DEMO_ASSET_PIXELS = 50_000_000
PATTERNS = {
    "private_home_path": re.compile(r"/(?:home|Users)/[a-zA-Z][\w.-]*/(?!example(?:/|$))"),
    "private_windows_profile": re.compile(r"[A-Za-z]:[/\\](?:Users|Documents and Settings)[/\\][\w.-]+[/\\]"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "provider_token": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16})\b"),
    "credential_url": re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
}


def _excluded(relative: Path, *, directory=False) -> bool:
    if relative.parts[0] == "assets":
        # Every file here must pass the exact path check, even build artifacts.
        return False
    if relative.parts[0] in PRIVATE_ROOTS | BUILD_ROOTS:
        return True
    if any(p == "__pycache__" or p.endswith(".egg-info") for p in relative.parts):
        return True
    if relative.suffix == ".pyc":
        return True
    if relative.parts[0] == "models":
        return not (directory and relative.as_posix() == "models") and relative.as_posix() not in PUBLIC_MODEL_FILES
    return False


def _public(relative: Path, *, directory=False) -> bool:
    if _excluded(relative, directory=directory):
        return False
    if relative.parts[0] == "assets":
        return relative.as_posix() == ("assets" if directory else PAPER_TEASER_PATH)
    if relative.parts[0] == "examples":
        return relative.as_posix() in (EXAMPLE_DIRS if directory else EXAMPLE_FILES)
    return relative.parts[0] in PUBLIC_DIRECTORIES or (not directory and relative.as_posix() in PUBLIC_ROOT_FILES)


def _git_tracked(root: Path) -> tuple[list[str], str | None]:
    if not (root / ".git").exists():
        return [], None
    result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True)
    if result.returncode:
        return [], "git_inventory_failed"
    return result.stdout.decode("utf-8", errors="replace").strip("\0").split("\0"), None


def _is_linklike(path: Path) -> bool:
    """Reject symlinks and Windows reparse points (including junctions)."""
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _regular_file_without_links(root: Path, relative: PurePosixPath) -> Path:
    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        if _is_linklike(current):
            raise ValueError("linked path")
        mode = current.lstat().st_mode
        if index < len(relative.parts) - 1:
            if not stat.S_ISDIR(mode):
                raise ValueError("non-directory ancestor")
        elif not stat.S_ISREG(mode):
            raise ValueError("non-regular asset")
    if not current.resolve().is_relative_to(root):
        raise ValueError("path escape")
    return current


def _verified_png(root: Path, rel: PurePosixPath, asset: dict) -> dict:
    """Verify one reviewed static PNG without following any path links."""
    if not isinstance(asset["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
        raise ValueError("invalid hash")
    if any(type(asset[d]) is not int or asset[d] <= 0 for d in ("width", "height")):
        raise ValueError("invalid dimensions")
    if asset["width"] * asset["height"] > MAX_DEMO_ASSET_PIXELS:
        raise ValueError("excessive dimensions")
    path = _regular_file_without_links(root, rel)
    size = path.stat().st_size
    if not 0 < size <= MAX_DEMO_ASSET_BYTES or size != asset.get("bytes", size):
        raise ValueError("unexpected asset size")
    payload = path.read_bytes()
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != asset["sha256"]:
        raise ValueError("hash mismatch")
    from PIL import Image
    with Image.open(io.BytesIO(payload)) as image:
        if (image.format != "PNG" or image.size != (asset["width"], asset["height"])
                or getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) != 1):
            raise ValueError("not a matching static PNG")
        image.verify()
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
    return {"bytes": size, "sha256": actual_sha,
            "width": asset["width"], "height": asset["height"]}


def _demo_assets(root: Path, issue, max_manifest_bytes: int) -> dict:
    """Return only explicitly SHA/size-verified static PNGs; fail closed."""
    try:
        manifest = _regular_file_without_links(root, PurePosixPath(DEMO_MANIFEST))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        issue(DEMO_MANIFEST, "unsafe_demo_manifest_path")
        return {}
    try:
        if manifest.stat().st_size > max_manifest_bytes:
            raise ValueError("large manifest")
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or set(data) != {"schema", "assets"}
                or data["schema"] != DEMO_SCHEMA or not isinstance(data["assets"], list)):
            raise ValueError("invalid schema")
    except (OSError, ValueError):
        issue(DEMO_MANIFEST, "invalid_demo_asset_manifest")
        return {}
    checked = {}
    names = set()
    valid = True
    for asset in data["assets"]:
        try:
            if not isinstance(asset, dict) or set(asset) != {"path", "sha256", "width", "height"}:
                raise ValueError("invalid entry")
            name = asset["path"]
            if not isinstance(name, str):
                raise ValueError("invalid path type")
            rel = PurePosixPath(name)
            if (name not in EXAMPLE_FILES or name != rel.as_posix() or rel.parent not in DEMO_DIRECTORIES
                    or rel.suffix != ".png"
                    or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part) for part in rel.parts)
                    or name in names):
                raise ValueError("unsafe or duplicate path")
            names.add(name)
            checked[name] = _verified_png(root, rel, asset)
        except Exception:
            # Findings never echo untrusted manifest strings or file contents.
            issue(DEMO_MANIFEST, "invalid_demo_asset_entry")
            valid = False
    return checked if valid else {}


def audit(root: Path, *, max_text_bytes: int = 4 * 1024 * 1024) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("Release root must be an existing directory")
    findings = []
    inventory = []
    skipped = set()

    def issue(path, kind):
        findings.append({"path": str(path).replace("\\", "/"), "type": kind})

    demo_assets = _demo_assets(root, issue, max_text_bytes)
    paper_assets = []

    tracked, error = _git_tracked(root)
    if error:
        issue(".git", error)
    for relative in tracked:
        if relative and _excluded(Path(relative)):
            issue(relative, "private_material_tracked_by_git")
        elif relative and not _public(Path(relative)):
            issue(relative, "unapproved_material_tracked_by_git")

    for directory, directories, filenames in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in list(directories):
            path = base / name
            relative = path.relative_to(root)
            top = relative.parts[0]
            if _excluded(relative, directory=True):
                directories.remove(name)
                skipped.add(top)
            elif not _public(relative, directory=True):
                directories.remove(name)
                issue(relative, "unexpected_public_root")
            elif _is_linklike(path):
                directories.remove(name)
                issue(relative, "public_symlink")
        for name in filenames:
            path = base / name
            relative = path.relative_to(root)
            if _excluded(relative):
                skipped.add(relative.parts[0])
                continue
            if not _public(relative):
                issue(relative, "unexpected_public_root")
                continue
            if _is_linklike(path):
                issue(relative, "public_symlink")
                continue
            if relative.as_posix() == PAPER_TEASER_PATH:
                try:
                    approved = _verified_png(root, PurePosixPath(PAPER_TEASER_PATH), PAPER_TEASER)
                except Exception:
                    issue(relative, "invalid_paper_teaser")
                else:
                    paper_assets.append(PAPER_TEASER_PATH)
                    inventory.append({"path": PAPER_TEASER_PATH, **approved, "reviewed_paper_png": True})
                continue
            if path.suffix == ".pyc":
                continue
            if name.lower() in SENSITIVE_NAMES or name.lower().endswith((".pem", ".key")):
                issue(relative, "credential_filename")
            if path.suffix.lower() in BINARY_ARTIFACTS:
                issue(relative, "weights_dataset_or_run_artifact")
            size = path.stat().st_size
            if relative.as_posix() in demo_assets:
                approved = demo_assets[relative.as_posix()]
                payload = path.read_bytes()
                if size == approved["bytes"] and hashlib.sha256(payload).hexdigest() == approved["sha256"]:
                    inventory.append({"path": relative.as_posix(), **approved, "reviewed_demo_png": True})
                    continue
                issue(relative, "demo_asset_changed_during_audit")
            if path.suffix.lower() == ".png":
                issue(relative, "unreviewed_binary_file")
            if size > max_text_bytes:
                issue(relative, "large_unreviewed_public_file")
                continue
            payload = path.read_bytes()
            inventory.append({"path": relative.as_posix(), "bytes": size,
                              "sha256": hashlib.sha256(payload).hexdigest()})
            try:
                content = payload.decode("utf-8-sig")
            except UnicodeDecodeError:
                issue(relative, "unreviewed_binary_file")
                continue
            for kind, pattern in PATTERNS.items():
                if pattern.search(content):
                    issue(relative, kind)
            if relative.parts[0] == "requirements":
                for line in content.splitlines():
                    requirement = line.strip()
                    if not requirement or requirement.startswith("#"):
                        continue
                    if re.search(r"(?:https?://|git\+|file:|--(?:extra-)?index-url|--find-links|\s@\s)", requirement):
                        issue(relative, "non_registry_dependency_source")
                    if re.match(r"(?:-e\s|--editable\s|[./\\]|[A-Za-z]:[/\\])", requirement):
                        issue(relative, "local_dependency_source")
    findings = sorted({(f["path"], f["type"]) for f in findings})
    return {"schema_version": 1, "passed": not findings,
            "scope": "Strict top-level allowlist with three model metadata files, manifest-verified demo PNGs and the pinned paper teaser. Private roots and build caches are excluded.",
            "allowed_directories": sorted(PUBLIC_DIRECTORIES), "allowed_root_files": sorted(PUBLIC_ROOT_FILES),
            "allowed_model_files": sorted(PUBLIC_MODEL_FILES),
            "allowed_demo_assets": sorted(demo_assets),
            "allowed_paper_assets": paper_assets,
            "excluded_roots_present": sorted(skipped), "public_file_count": len(inventory),
            "findings": [{"path": p, "type": k} for p, k in findings],
            "inventory": sorted(inventory, key=lambda x: x["path"]),
            "limitations": ["Pattern scanning does not establish license or ownership clearance.",
                            "A zero finding result cannot guarantee that every secret was detected."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Optional audit JSON; keep internal reports outside public exports.")
    args = parser.parse_args()
    result = audit(args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "inventory"}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
