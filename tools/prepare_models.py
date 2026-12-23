"""Prepare and verify the exact CineEvolve and FLUX model trees under models/."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

if __package__:
    from .verify_checkpoint import is_link, load_manifest, verify_checkpoint
else:
    from verify_checkpoint import is_link, load_manifest, verify_checkpoint


ROOT = Path(__file__).resolve().parents[1]
# Bind registry records to their intended output directories and release file sets.
MODELS = {
    "final": ("cineevolve-final", "cineevolve-final", 20),
    "flux": ("flux-klein-9b", "FLUX.2-klein-9B", 22),
}


@dataclass
class Plan:
    name: str
    target: Path
    manifest: dict
    source: Path | None
    repo: str | None
    revision: str | None


def plan_model(name, records, args):
    model_id, directory, count = MODELS[name]
    matches = [record for record in records if record["id"] == model_id]
    if len(matches) != 1 or matches[0]["local_directory"] != directory:
        raise ValueError(f"Expected one registry entry for {model_id} under models/{directory}")
    record = matches[0]
    models = ROOT / "models"
    path = (models / record["checkpoint_manifest"]).resolve(strict=True)
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Manifest outside the release tree for {model_id}")
    manifest = load_manifest(path)
    if len(manifest["files"]) != count or manifest["tree_sha256"] != record["tree_sha256"]:
        raise ValueError(f"Manifest does not match the registry or file count for {model_id}")

    target = models / directory
    source = args.final_source if name == "final" else args.flux_source
    repo, revision = record.get("repo_id"), record.get("revision")
    if name == "final" and args.final_repo is not None:
        repo, revision = args.final_repo, args.final_revision
    if source is not None:
        repo = revision = None
    elif repo is not None or revision is not None:
        if (not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)
                or ".." in repo or any(part.startswith((".", "-")) for part in repo.split("/"))):
            raise ValueError(f"Expected a Hugging Face owner/repository for {model_id}")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(f"Expected a full 40-hex commit revision for {model_id}")
        revision = revision.lower()

    entries = manifest["files"]
    print(f"models/{directory}: {count} files, {sum(e['size'] for e in entries):,} bytes, "
          f"tree SHA-256 {manifest['tree_sha256']}")
    if os.path.lexists(target):
        if is_link(target) or not target.is_dir():
            raise ValueError(f"Refusing to use a linked or non-directory destination: {target}")
        print("  Verify existing files without downloading or overwriting.")
        # A previous local import remains usable even if its source has moved.
        source = repo = revision = None
    elif source is not None:
        source = source.expanduser().resolve(strict=True)
        if not source.is_dir() or models.is_relative_to(source):
            raise ValueError(f"--{name}-source must be a separate model directory")
        print(f"  Import from {source}")
    elif repo is not None:
        print(f"  Download from {repo}@{revision}")
        if record.get("status") == "gated" and repo == record.get("repo_id"):
            print(f"  Accept the publisher's terms at https://huggingface.co/{repo} and sign in with hf auth login.")
    else:
        hint = f"provide --{name}-source DIR"
        if name == "final":
            hint += " or both --final-repo OWNER/REPO and --final-revision COMMIT"
        message = f"No Hub release configured for {model_id}. Please {hint}."
        if not args.dry_run:
            raise ValueError(message)
        print(f"  {message}")
    return Plan(name, target, manifest, source, repo, revision)


def download(plan):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface-hub to download models, or use a local source.") from exc
    try:
        snapshot = snapshot_download(repo_id=plan.repo, revision=plan.revision,
                                     allow_patterns=[e["path"] for e in plan.manifest["files"]])
    except Exception as exc:
        # Avoid logging signed URLs or credentials from transport exceptions.
        raise RuntimeError(f"Download failed for {plan.repo}@{plan.revision} ({type(exc).__name__}). "
                           "Check your connection, Hub login and repository access. "
                           f"You can also pass --{plan.name}-source DIR.") from exc
    return Path(snapshot).resolve(strict=True)


def materialize(source, stage, entries):
    # Snapshot file symlinks normally point to the same Hub repository's blobs/.
    allowed = [source]
    if source.parent.name == "snapshots":
        allowed.append(source.parent.parent / "blobs")
    files = []
    for entry in entries:
        name = entry["path"]
        src = (source / name).resolve(strict=True)
        if not any(src.is_relative_to(base) for base in allowed) or not src.is_file():
            raise ValueError(f"Unsafe source file: {name}")
        if src.stat().st_size != entry["size"]:
            raise ValueError(f"Incorrect size for {source / name}")
        files.append((src, stage / name))
    for src, dst in files:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Keep editable configs independent. A read-only Windows hard link can
        # force cleanup to change the shared read-only attribute on the source.
        if dst.suffix == ".safetensors" and (os.name != "nt" or os.access(src, os.W_OK)):
            try:
                os.link(src, dst)
                continue
            except OSError:
                pass  # Cross-device imports and filesystems without hard links.
        shutil.copyfile(src, dst)


def check(root, manifest):
    result = verify_checkpoint(root, manifest, require_local_files=True)
    if not result["ok"]:
        raise ValueError(f"Verification failed. Missing or mismatched files: {result['mismatched_files']}. "
                         f"Unexpected files: {result['unexpected_files']}.")


def prepare(plan):
    target = plan.target
    if os.path.lexists(target):
        print(f"Verifying {target.name} in place. Existing files will be preserved.", flush=True)
        check(target, plan.manifest)
    else:
        if plan.source is None and plan.repo is None:
            raise ValueError(f"No source available for {target.name}")
        source = plan.source or download(plan)
        # Keep staging on the destination filesystem. Publish only a verified directory.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as tmp:
            stage = Path(tmp) / "checkpoint"
            materialize(source, stage, plan.manifest["files"])
            print(f"Verifying {target.name} before installation.", flush=True)
            check(stage, plan.manifest)
            if os.path.lexists(target):
                raise FileExistsError(f"Destination appeared during preparation: {target}")
            stage.rename(target)
    print(f"Verified models/{target.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Installed files may be hard links to the cache or source. Treat both as read-only."))
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--final-repo", metavar="OWNER/REPO", help="Override the registry with a Final Hub repo")
    parser.add_argument("--final-revision", metavar="COMMIT", help="Full 40-hex commit for --final-repo")
    for name in MODELS:
        parser.add_argument(f"--{name}-source", type=Path, metavar="DIR",
                            help=f"Import {name} files from a local snapshot without downloading")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the offline plan without downloading, writing or hashing weights")
    args = parser.parse_args(argv)
    if (args.final_repo is None) != (args.final_revision is None):
        parser.error("Supply --final-repo and --final-revision together")
    if args.final_source and args.final_repo is not None:
        parser.error("Choose either --final-source or --final-repo with --final-revision")
    if args.model == "flux" and (args.final_source or args.final_repo is not None):
        parser.error("Final options require --model final or --model all")
    if args.model == "final" and args.flux_source:
        parser.error("--flux-source requires --model flux or --model all")
    try:
        models = ROOT / "models"
        if is_link(models) or is_link(models / "registry.json"):
            raise ValueError("Expected local models/ and registry.json")
        records = json.loads((models / "registry.json").read_text(encoding="utf-8"))["models"]
        names = MODELS if args.model == "all" else [args.model]
        plans = [plan_model(name, records, args) for name in names]
        if not args.dry_run:
            for plan in plans:
                prepare(plan)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"Model preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
