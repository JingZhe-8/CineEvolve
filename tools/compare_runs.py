#!/usr/bin/env python3
"""Compare completed native inference runs without services or cache reuse.

Usage: python tools/compare_runs.py RUN_A RUN_B [RUN_C ...] --output report.json
``passed`` is deliberately strict: complete valid receipts, frozen configuration,
every recorded attempt/call, every generated image's RGB pixels AND file bytes
must agree. ``final_pixels_exact`` only describes exported final images; it is
never used on its own to claim reproducibility. Declared source/prompt manifests
are compared, not independently re-audited against an absent source checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
CONFIG_IGNORED = {"output", "policy_url", "flux_url", "checkpoint_note"}
TIMING_KEYS = {"elapsed_seconds", "started_unix", "finished_unix", "timeout_seconds"}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON field in run receipt")
    return value


def pixel_record(path: Path) -> dict:
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        # Shape is part of the hash; a reshaping of identical bytes is different.
        payload = struct.pack(">III", rgb.width, rgb.height, 3) + rgb.tobytes()
        return {"width": rgb.width, "height": rgb.height, "mode": "RGB",
                "rgb_shape_sha256": hashlib.sha256(payload).hexdigest(),
                "file_sha256": sha_file(path)}


def first_difference(a: Any, b: Any, path: str = "") -> dict | None:
    if type(a) is not type(b):
        return {"field": path, "left": a, "right": b}
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            name = f"{path}.{key}" if path else key
            if key not in a or key not in b:
                return {"field": name, "left": a.get(key, "<missing>"), "right": b.get(key, "<missing>")}
            found = first_difference(a[key], b[key], name)
            if found:
                return found
    elif isinstance(a, list):
        for index, (left, right) in enumerate(zip(a, b)):
            found = first_difference(left, right, f"{path}[{index}]")
            if found:
                return found
        if len(a) != len(b):
            return {"field": f"{path}.length", "left": len(a), "right": len(b)}
    elif a != b:
        return {"field": path, "left": a, "right": b}
    return None


class Normalizer:
    """Apply the same portable path and configuration rules to runs and preflight checks."""

    def __init__(self, *roots):
        self.roots = [str(root).replace("\\", "/").rstrip("/") for root in roots if root]

    def relative(self, value: str) -> str:
        value = str(value).replace("\\", "/")
        for root in sorted(self.roots, key=len, reverse=True):
            if value == root:
                return "."
            if value.startswith(root + "/"):
                return value[len(root) + 1:]
        return value

    def normalize(self, value: Any, *, config: bool = False, field: str = "") -> Any:
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key in TIMING_KEYS or (config and key in CONFIG_IGNORED):
                    continue
                # Image bytes are compared separately after validating receipts.
                if key == "sha256" and "shot_id" in value and "path" in value:
                    continue
                result[key] = self.normalize(item, config=config, field=key)
            return result
        if isinstance(value, list):
            items = [self.normalize(item, config=config, field=field) for item in value]
            if field in {"prompt_files", "source_files"}:
                return sorted(items, key=lambda item: canonical(item))
            return items
        if isinstance(value, str) and field in {"path", "source"}:
            return self.relative(value)
        return value


class Run(Normalizer):
    def __init__(self, path: Path):
        self.root = path.resolve()
        self.errors: list[dict] = []
        self.config_raw = self.read("run.json")
        recorded = self.config_raw.get("output")
        super().__init__(self.root, recorded if isinstance(recorded, str) else None)
        self.config = self.normalize(self.config_raw, config=True)
        self.result_raw = self.read("result.json")
        status = self.read("status.json")
        if self.result_raw.get("state") != "complete" or status.get("state") != "complete":
            self.error("incomplete", "result/status must both be complete")
        # The native CLI writes the same selected result to both files.
        # Do not discard an image digest or normalize it before this comparison.
        def stable(record):
            return {k: v for k, v in record.items() if k not in TIMING_KEYS}
        if canonical(stable(status)) != canonical(stable(self.result_raw)):
            self.error("status_mismatch", "status.json disagrees with result.json")
        self.check_sha(self.root / "run.json", self.result_raw.get("run_sha256"), "result.run_sha256")
        story = self.config_raw.get("story")
        if not isinstance(story, str):
            self.error("configuration", "missing story")
        elif hashlib.sha256(story.encode()).hexdigest() != self.config_raw.get("story_sha256"):
            self.error("sha_mismatch", "run.story_sha256")
        else:
            try:
                # CLI writes exactly one newline after the frozen, stripped story.
                if (self.root / "story.txt").read_text(encoding="utf-8") != story + "\n":
                    self.error("story_mismatch", "story.txt")
            except OSError as exc:
                self.error("missing", str(exc))
        for name in ("prompt_files", "source_files"):
            records = self.config_raw.get(name)
            if not isinstance(records, list) or not records:
                self.error("manifest_missing", name)
                continue
            names = [item.get("path") for item in records if isinstance(item, dict)]
            if (len(names) != len(records) or any(not isinstance(n, str) or not n for n in names)
                    or len(set(names)) != len(names)):
                self.error("manifest_invalid", name)
            for record in records:
                if not isinstance(record, dict) or not HEX.fullmatch(str(record.get("sha256", ""))):
                    self.error("manifest_invalid_sha", name)
        self.images: dict[str, dict] = {}
        for image in sorted(self.root.rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                rel = image.relative_to(self.root).as_posix()
                # Only generated runtime artifacts, not gallery thumbnails.
                if rel.startswith(("episodes/", "failed_staging/", "final/")):
                    try:
                        self.images[rel] = pixel_record(image)
                    except Exception as exc:
                        self.error("image_decode", f"{rel}: {type(exc).__name__}: {exc}")
        if not self.images:
            self.error("missing_images", "no runtime images")
        self.attempts: dict[str, dict] = {}
        self.attempt_dirs: dict[str, str] = {}
        self.versions: dict[str, dict] = {}
        episode_paths = sorted((self.root / "episodes").glob("*/episode.json"))
        if len(episode_paths) != 1:
            self.error("episode_count", str(len(episode_paths)))
            self.episode = {}
        else:
            self.episode = self.read(episode_paths[0])
            self.check_image_refs(self.episode, "episode")
        for p in sorted((self.root / "episodes").rglob("version.json")):
            if not p.with_name("attempt.json").is_file():
                self.error("orphan_version", p.relative_to(self.root).as_posix())
        for p in sorted((self.root / "episodes").rglob("attempt.json")):
            payload = self.read(p)
            identity = payload.get("attempt_id")
            if not isinstance(identity, str) or not re.fullmatch(r"a\d+", identity) or identity in self.attempts:
                self.error("attempt_identity", p.relative_to(self.root).as_posix())
                continue
            self.check_image_refs(payload, identity)
            self.attempt_dirs[identity] = p.parent.relative_to(self.root).as_posix() + "/"
            entry = {"attempt": self.normalize(payload), "location": p.parent.parent.name}
            version_path = p.parent / "version.json"
            if version_path.exists():
                version = self.read(version_path)
                self.check_image_refs(version, f"{identity}.version")
                entry["version"] = self.normalize(version)
                vid = version.get("version_id")
                if not isinstance(vid, str) or not re.fullmatch(r"v[0-9]+", vid) or type(version.get("score")) not in (int, float):
                    self.error("invalid_version", identity)
                    continue
                if vid in self.versions:
                    self.error("duplicate_version", str(vid))
                self.versions[vid] = version
            self.attempts[identity] = entry
        if not self.attempts:
            self.error("missing_attempts", "no attempt.json receipts")
        exported = self.result_raw.get("images")
        if not isinstance(exported, list) or any(not isinstance(i, dict) or not isinstance(i.get("shot_id"), str)
                                                for i in exported):
            self.error("invalid_exports", "result.images")
            self.result_raw["images"] = []
        self.check_branch_consistency()
        self.protocols = self.read_protocols()
        self.check_protocol_coverage()
        self.check_image_refs(self.result_raw, "result")
        for image in self.result_raw.get("images", []):
            # Export must be a byte-identical copy of its delivered source.
            if isinstance(image, dict) and "source" in image:
                self.check_sha(self.resolve_image(image["source"]), image.get("sha256"), "result.image.source")
        self.result = self.normalize({k: v for k, v in self.result_raw.items() if k != "run_sha256"})
        self.final_images = {}
        for image in self.result_raw.get("images", []):
            shot = image["shot_id"]
            export = f"final/{shot}.png"
            if self.relative(image.get("path", "")) != export:
                self.error("invalid_final_path", shot)
            self.final_images[shot] = self.images.get(export, {"missing": export})
        if not self.final_images:
            self.error("missing_final", "result.images")
        if len(self.final_images) != len(self.result_raw.get("images", [])):
            self.error("duplicate_final_shot", "result.images")
        if len(self.final_images) != self.result_raw.get("shot_count"):
            self.error("final_shot_count", "result.shot_count")

    def error(self, kind: str, detail: str):
        self.errors.append({"kind": kind, "detail": detail})

    def read(self, path: str | Path) -> dict:
        target = self.root / path if isinstance(path, str) else path
        try:
            value = json.loads(target.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object,
                               parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(value, dict):
                raise ValueError("expected object")
            return value
        except (OSError, ValueError) as exc:
            self.error("receipt_read", f"{target.name}: {type(exc).__name__}: {exc}")
            return {}

    def resolve_image(self, value: str) -> Path:
        relative = self.relative(value)
        target = (self.root / relative).resolve()
        # Do not follow a receipt into arbitrary host files or a different run.
        if not target.is_relative_to(self.root) or re.match(r"^[A-Za-z]:", relative) or relative.startswith("/"):
            self.error("external_artifact", relative)
            return self.root / "__invalid_external_artifact__"
        return target

    def check_sha(self, path: Path, expected: Any, context: str):
        if not isinstance(expected, str) or not HEX.fullmatch(expected):
            self.error("invalid_sha", context)
            return
        try:
            if sha_file(path) != expected:
                self.error("sha_mismatch", context)
        except OSError:
            self.error("missing_artifact", context)

    def check_image_refs(self, value: Any, context: str):
        if isinstance(value, dict):
            if "shot_id" in value and "path" in value:
                if not isinstance(value["path"], str) or not isinstance(value["shot_id"], str):
                    self.error("invalid_image_record", context)
                    return
                p = self.resolve_image(value["path"])
                self.check_sha(p, value.get("sha256"), f"{context}.{value['shot_id']}")
                pixels = self.images.get(self.relative(value["path"]))
                if pixels is None:
                    self.error("untracked_image", context)
                else:
                    for dim in ("width", "height"):
                        if dim in value and value[dim] != pixels[dim]:
                            self.error("dimension_mismatch", f"{context}.{value['shot_id']}.{dim}")
            for key, item in value.items():
                self.check_image_refs(item, f"{context}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                self.check_image_refs(item, f"{context}[{index}]")

    def read_protocols(self) -> dict:
        groups = {}
        for folder in sorted((self.root / "protocol_calls_v1").glob("*")):
            if not folder.is_dir():
                continue
            paths = sorted(folder.glob("attempt_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
            calls = []
            seed = None
            for index, p in enumerate(paths):
                record = self.read(p)
                raw = record.get("response")
                if not isinstance(raw, str) or hashlib.sha256(raw.encode()).hexdigest() != record.get("response_sha256"):
                    self.error("protocol_response_sha", f"{folder.name}/{p.name}")
                if p.name != f"attempt_{index}.json":
                    self.error("protocol_retry_gap", folder.name)
                if index == 0:
                    seed = record.get("seed")
                expected = None if seed is None else (seed + index * 1000003) % 2147480000
                if record.get("seed") != expected:
                    self.error("protocol_retry_seed", f"{folder.name}/{p.name}")
                calls.append(self.normalize(record))
            if not calls:
                self.error("empty_protocol_group", folder.name)
                continue
            if calls[-1].get("status") != "accepted" or any(c.get("status") != "protocol_failed" for c in calls[:-1]):
                self.error("protocol_retry_status", folder.name)
            key = str(seed)
            if key in groups:
                self.error("ambiguous_protocol_seed", key)
            groups[key] = calls
        if not groups:
            self.error("missing_protocol_calls", "protocol_calls_v1")
        return groups

    def check_protocol_coverage(self):
        base = self.config_raw.get("base_seed")
        if not isinstance(base, int):
            self.error("invalid_base_seed", "run.base_seed")
            return
        expected = set()
        for aid, entry in self.attempts.items():
            index = int(aid[1:])
            expected.add(str((base if index == 0 else base + index * 100 + 1) % 2147480000))
            if entry.get("attempt", {}).get("disposition") != "rejected_no_op_below_threshold":
                expected.add(str((base + index * 100 + 2) % 2147480000))
        if set(self.protocols) != expected:
            self.error("protocol_seed_schedule", f"missing={sorted(expected-set(self.protocols))}; extra={sorted(set(self.protocols)-expected)}")

    def check_branch_consistency(self):
        records = self.episode.get("versions")
        if not isinstance(records, list) or any(
                not isinstance(v, dict) or not isinstance(v.get("version_id"), str) for v in records):
            self.error("invalid_versions", "episode.versions")
            records = []
        listed = {v["version_id"]: v for v in records}
        if len(listed) != len(records):
            self.error("duplicate_version", "episode.versions")
        if self.normalize(listed) != self.normalize(self.versions):
            self.error("version_receipt_disagreement", "episode.versions vs version.json")
        if len(self.attempts) != self.result_raw.get("attempts"):
            self.error("attempt_count", "result.attempts")
        if len(self.versions) != self.result_raw.get("accepted_versions"):
            self.error("version_count", "result.accepted_versions")
        if self.episode.get("stop_reason") != self.result_raw.get("stop_reason"):
            self.error("stop_reason", "episode vs result")
        if self.episode.get("best_version_id") != self.result_raw.get("selected_version"):
            self.error("selected_version", "episode.best vs result.selected")
        expected_ids = [f"a{i:02d}" for i in range(len(self.attempts))]
        if sorted(self.attempts) != expected_ids:
            self.error("attempt_gap", "attempt IDs must be contiguous from a00")
        current = None
        current_score = None
        for identity in expected_ids:
            entry = self.attempts.get(identity, {})
            attempt = entry.get("attempt", {})
            if attempt.get("parent_version_id") != current:
                self.error("parent_branch", identity)
            if attempt.get("disposition") == "rejected_non_improving":
                candidate = attempt.get("candidate_score")
                if (current_score is None or attempt.get("parent_score") != current_score
                        or type(candidate) not in (int, float) or candidate > current_score):
                    self.error("invalid_rejection_score", identity)
            if "version" in entry:
                version = entry["version"]
                if attempt.get("accepted_version_id") != version.get("version_id"):
                    self.error("accepted_version", identity)
                if attempt.get("candidate_score") != version.get("score"):
                    self.error("accepted_score", identity)
                if current is not None and self.config_raw.get("controller", {}).get("require_score_improvement"):
                    if not isinstance(version.get("score"), (int, float)) or version["score"] <= current_score:
                        self.error("non_improving_acceptance", identity)
                current, current_score = version.get("version_id"), version.get("score")
        if current != self.episode.get("current_version_id"):
            self.error("current_branch", "episode.current")
        if self.versions:
            best = min(self.versions.values(), key=lambda v: (-v["score"], int(v["version_id"][1:])))
            if best["version_id"] != self.episode.get("best_version_id"):
                self.error("best_branch", "episode.best")
            if best["score"] != self.result_raw.get("self_score"):
                self.error("final_score", "selected version vs result.self_score")
            final_images = self.result_raw.get("images", [])
            selected_images = best.get("images")
            if not isinstance(selected_images, list) or any(not isinstance(i, dict) for i in selected_images):
                self.error("invalid_image_record", "selected version")
                return
            if [i.get("shot_id") for i in final_images] != [i.get("shot_id") for i in best.get("images", [])]:
                self.error("final_image_selection", "selected version shot order vs result.images")
            for exported, selected in zip(final_images, best.get("images", [])):
                if exported.get("sha256") != selected.get("sha256") or self.relative(exported.get("source", "")) != self.relative(selected.get("path", "")):
                    self.error("final_image_selection", str(exported.get("shot_id")))

    def comparison_images(self) -> dict:
        # The critic decides the storage directory after rendering. Keep the
        # original paths for reference fingerprints, but compare by attempt.
        indexed = self.images.copy()
        for aid, directory in self.attempt_dirs.items():
            for path in self.images:
                if path.startswith(directory):
                    indexed[f"attempts/{aid}/" + path.removeprefix(directory)] = indexed.pop(path)
        return indexed

    def summary(self) -> dict:
        return {"path": str(self.root), "integrity_passed": not self.errors, "errors": self.errors,
                "attempts": len(self.attempts), "versions": len(self.versions),
                "protocol_groups": len(self.protocols), "protocol_responses": sum(map(len, self.protocols.values())),
                "all_image_files": len(self.images), "final_images": len(self.final_images)}


def image_view(images: dict, *, files: bool = False) -> dict:
    return {key: ({"file_sha256": value.get("file_sha256")} if files else
                  {k: v for k, v in value.items() if k != "file_sha256"}) for key, value in images.items()}


def classify_field(field: str) -> str:
    if any(x in field for x in ("score", "disposition", "version_id", "stop_reason", "location")):
        return "acceptance_or_score_branch"
    if "director" in field or "global_plan" in field:
        return "director_text"
    if "evaluation" in field:
        return "evaluation_text"
    return "attempt_metadata"


def compare_pair(left: Run, right: Run) -> dict:
    differences = []

    def check(kind: str, a: Any, b: Any, where: str) -> bool:
        diff = first_difference(a, b, where)
        if diff:
            differences.append({"kind": kind, **diff})
        return diff is None

    integrity = not left.errors and not right.errors
    if not integrity:
        differences.append({"kind": "artifact_integrity", "left": left.errors, "right": right.errors})
    config_exact = check("configuration", left.config, right.config, "run")
    attempts_exact = True
    left_images, right_images = left.comparison_images(), right.comparison_images()
    # Native seed schedule gives chronological call ordering without trusting
    # directory hashes or wall-clock timestamps from independent services.
    handled = set()
    base = left.config_raw.get("base_seed")
    for aid in sorted(set(left.attempts) | set(right.attempts)):
        index = int(aid[1:])
        before_seed = str((base if index == 0 else base + index * 100 + 1) % 2147480000) if isinstance(base, int) else "?"
        after_seed = str((base + index * 100 + 2) % 2147480000) if isinstance(base, int) else "?"
        for seed in (before_seed,):
            if seed in left.protocols or seed in right.protocols:
                check("policy_response", left.protocols.get(seed), right.protocols.get(seed), f"{aid}.director_protocol[{seed}]")
                handled.add(seed)
        lentry, rentry = left.attempts.get(aid), right.attempts.get(aid)
        # Pixel/file divergence precedes a downstream critic response in this
        # comparison order, even if that critic changes as a consequence.
        prefix = f"attempts/{aid}/"
        a = {p: v for p, v in left_images.items() if p.startswith(prefix)}
        b = {p: v for p, v in right_images.items() if p.startswith(prefix)}
        check("generated_image_pixels", image_view(a), image_view(b), f"{aid}.images.pixels")
        check("generated_image_bytes", image_view(a, files=True), image_view(b, files=True), f"{aid}.images.bytes")
        if after_seed in left.protocols or after_seed in right.protocols:
            check("policy_response", left.protocols.get(after_seed), right.protocols.get(after_seed), f"{aid}.evaluation_protocol[{after_seed}]")
            handled.add(after_seed)
        diff = first_difference(lentry, rentry, aid)
        if diff:
            attempts_exact = False
            differences.append({"kind": classify_field(diff["field"]), **diff})
    protocol_exact = check("protocol_calls", {k: v for k, v in left.protocols.items() if k not in handled},
                           {k: v for k, v in right.protocols.items() if k not in handled}, "other_protocol_calls")
    protocol_exact &= left.protocols == right.protocols
    episode_exact = check("episode_state", left.normalize(left.episode), right.normalize(right.episode), "episode")
    result_exact = check("final_selection", left.result, right.result, "result")
    all_pixels = check("all_generated_pixels", image_view(left_images), image_view(right_images), "all_images.pixels")
    all_bytes = check("all_generated_bytes", image_view(left_images, files=True), image_view(right_images, files=True), "all_images.bytes")
    final_pixels = check("final_pixels", image_view(left.final_images), image_view(right.final_images), "final_images.pixels")
    final_bytes = check("final_bytes", image_view(left.final_images, files=True), image_view(right.final_images, files=True), "final_images.bytes")
    final_evidence = bool(left.final_images and right.final_images) and all(
        "rgb_shape_sha256" in value for run in (left, right) for value in run.final_images.values())
    final_pixels, final_bytes = final_pixels and final_evidence, final_bytes and final_evidence
    all_pixels, all_bytes = all_pixels and bool(left.images and right.images), all_bytes and bool(left.images and right.images)
    trajectory = integrity and config_exact and attempts_exact and protocol_exact and episode_exact and result_exact and all_pixels
    return {"left": str(left.root), "right": str(right.root),
            "passed": trajectory and all_bytes and final_pixels and final_bytes,
            "trajectory_exact": trajectory, "configuration_exact": config_exact, "integrity_passed": integrity,
            "protocol_responses_exact": bool(protocol_exact), "attempt_records_exact": bool(attempts_exact),
            "all_generated_pixels_exact": all_pixels, "all_generated_files_exact": all_bytes,
            "final_pixels_exact": final_pixels, "final_files_exact": final_bytes,
            "first_divergence": differences[0] if differences else None, "differences": differences}


def compare_runs(paths: list[str | Path]) -> dict:
    if len(paths) < 2:
        raise ValueError("Provide at least two independent run directories")
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("A run cannot be compared with itself")
    runs = [Run(path) for path in resolved]
    comparisons = [compare_pair(runs[0], run) for run in runs[1:]]
    return {"schema": "cineevolve-run-comparison-v1", "passed": all(c["passed"] for c in comparisons),
            "trajectory_exact": all(c["trajectory_exact"] for c in comparisons),
            "final_pixels_exact": all(c["final_pixels_exact"] for c in comparisons),
            "runs": [run.summary() for run in runs], "comparisons": comparisons,
            "first_divergence": next((c["first_divergence"] for c in comparisons if c["first_divergence"]), None),
            "limits": ["Only observed recorded executions are compared; this is not a cross-hardware guarantee.",
                       "Declared code/prompt manifests are compared; absent source/weight files cannot be rehashed here.",
                       "First divergence uses dependency comparison order, not proof of root cause.",
                       "No claim of fresh execution or absence of cache reuse can be proved from these artifacts alone.",
                       "Optional unrecognized trace logs are not compared by this version."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output and (args.output.exists() or args.output.is_symlink()):
            raise FileExistsError("Output already exists. Choose a new report file.")
        report = compare_runs(args.runs)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(text)
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        print(f"Unable to compare runs ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
