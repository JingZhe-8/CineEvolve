"""Verify a checkpoint's exact file set, sizes and SHA-256 digests."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat


RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", re.IGNORECASE)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = manifest["files"]
    if not isinstance(entries, list) or not entries or manifest.get("file_count", len(entries)) != len(entries):
        raise ValueError("Invalid manifest file count")
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != manifest["tree_sha256"]:
        raise ValueError("Manifest tree digest mismatch")
    names = set()
    for e in entries:
        # Also used as literal Hub allow_patterns and cross-platform output paths.
        name = e["path"]
        if (not isinstance(name, str) or name.casefold() in names
                or any(not re.fullmatch(r"[a-zA-Z0-9._-]+", part) or part.endswith(".")
                       or RESERVED.match(part) for part in name.split("/"))):
            raise ValueError("Unsafe or duplicate manifest entry")
        names.add(name.casefold())
        if type(e["size"]) is not int or e["size"] < 0 or not re.fullmatch(r"[a-f0-9]{64}", e["sha256"]):
            raise ValueError(f"Invalid size or SHA-256 for {name}")
    return manifest


def is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def verify_checkpoint(root, manifest, *, require_local_files=False):
    """Standalone verification accepts Hub file links. Prepared trees must be self-contained."""
    if not root.is_dir() or (require_local_files and is_link(root)):
        raise ValueError(f"Invalid checkpoint directory: {root}")
    expected = {entry["path"]: entry for entry in manifest["files"]}
    actual = set()
    extras = []
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            rel = path.relative_to(root).as_posix()
            if is_link(path) and (require_local_files or not path.is_file()):
                extras.append(rel)
            elif path.is_dir():
                pending.append(path)
            elif rel in expected and path.is_file():
                actual.add(rel)
            else:
                extras.append(rel)
    issues = [name for name, entry in expected.items()
              if name not in actual or (root / name).stat().st_size != entry["size"]
              or sha(root / name) != entry["sha256"]]
    return dict(ok=not issues and not extras, file_count=len(expected),
                tree_sha256=manifest["tree_sha256"], mismatched_files=issues, unexpected_files=sorted(extras))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    try:
        result = verify_checkpoint(args.model, load_manifest(args.manifest))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.exit(1, f"Verification failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

