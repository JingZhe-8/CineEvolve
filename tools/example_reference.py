#!/usr/bin/env python3
"""Freeze a portable reference fingerprint, or verify a recorded inference run.

  python tools/example_reference.py freeze RUN --output expected.json
  python tools/example_reference.py verify RUN --reference expected.json --output report.json

The reference contains category digests, not paths, model responses, or images.
Verification reads and validates the actual run artifacts; it never generates
images. Matching an expected fingerprint does not prove that a run was freshly
executed or that a cache was not used. Both commands refuse to replace a file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


# Keep one implementation of native receipt validation and image hashing.
_spec = importlib.util.spec_from_file_location(
    "_cineevolve_example_compare_runs", Path(__file__).with_name("compare_runs.py"))
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load the sibling compare_runs.py")
_compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_compare)
Run, canonical, image_view = _compare.Run, _compare.canonical, _compare.image_view

SCHEMA = "cineevolve-example-reference-v1"
NORMALIZATION = "compare_runs-v1-root-paths-service-urls-timing"
CATEGORIES = ("config", "protocols", "attempts", "versions", "episode", "result", "images", "final_images")
PIXEL_CATEGORIES = ("images", "final_images")
COUNT_NAMES = ("attempts", "versions", "protocol_groups", "protocol_responses", "all_image_files", "final_images")
REFERENCE_KEYS = {"schema", "normalization", "source_integrity_passed", "category_sha256",
                  "pixel_sha256", "counts", "reference_sha256"}
LIMITS = [
    "This compares recorded artifacts; it does not execute inference or prove a fresh, cache-free run.",
    "The reference digest checks internal consistency, not authorship or authenticity.",
    "Declared source, prompt, and model bindings are compared; absent original files cannot be rehashed here.",
    "Passing applies only to the observed run and reference, not arbitrary hardware or environments.",
    "A final-image pixel match alone is not a full-trajectory reproducibility pass.",
]


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON field in reference")
        value[key] = item
    return value


def read_reference(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                           object_pairs_hook=_unique_object,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read a valid reference ({type(exc).__name__})") from exc
    validate_reference(value)
    return value


def validate_reference(reference: Any) -> None:
    """Reject unknown fields and invalid digests instead of treating them as a match."""
    if not isinstance(reference, dict) or set(reference) != REFERENCE_KEYS:
        raise ValueError("Invalid reference fields")
    if reference["schema"] != SCHEMA or reference["normalization"] != NORMALIZATION:
        raise ValueError("Unsupported reference schema or normalization")
    if reference["source_integrity_passed"] is not True:
        raise ValueError("Reference was not frozen from a valid complete run")
    for field, names in (("category_sha256", CATEGORIES), ("pixel_sha256", PIXEL_CATEGORIES)):
        records = reference[field]
        if not isinstance(records, dict) or set(records) != set(names):
            raise ValueError(f"Invalid reference {field} categories")
        if any(not isinstance(value, str) or not _compare.HEX.fullmatch(value) for value in records.values()):
            raise ValueError(f"Invalid reference {field} SHA256")
    counts = reference["counts"]
    if not isinstance(counts, dict) or set(counts) != set(COUNT_NAMES):
        raise ValueError("Invalid reference counts")
    if any(type(value) is not int or value <= 0 for value in counts.values()):
        raise ValueError("Reference counts must be positive integers")
    expected = reference["reference_sha256"]
    if not isinstance(expected, str) or not _compare.HEX.fullmatch(expected):
        raise ValueError("Invalid reference SHA256")
    if expected != digest({key: value for key, value in reference.items() if key != "reference_sha256"}):
        raise ValueError("Reference SHA256 mismatch")


def _snapshot(run: Run) -> dict:
    # The shared normalizer removes only the documented run-root paths,
    # service URL/configuration metadata, and timing fields. It preserves the
    # story, model text, seeds, all declared source hashes, and branch decisions.
    payloads = {"config": run.config, "protocols": run.protocols,
                "attempts": run.attempts, "versions": run.normalize(run.versions),
                "episode": run.normalize(run.episode), "result": run.result,
                "images": run.images, "final_images": run.final_images}
    summary = run.summary()
    return {"category_sha256": {name: digest(payloads[name]) for name in CATEGORIES},
            "pixel_sha256": {name: digest(image_view(payloads[name])) for name in PIXEL_CATEGORIES},
            "counts": {name: summary[name] for name in COUNT_NAMES}}


def freeze_run(path: str | Path) -> dict:
    run = Run(Path(path))
    if run.errors:
        kinds = sorted({error["kind"] for error in run.errors})
        raise ValueError("Cannot freeze an invalid or incomplete run: " + ", ".join(kinds))
    reference = {"schema": SCHEMA, "normalization": NORMALIZATION,
                 "source_integrity_passed": True, **_snapshot(run)}
    reference["reference_sha256"] = digest(reference)
    validate_reference(reference)
    return reference


def verify_run(path: str | Path, reference: dict | str | Path) -> dict:
    if isinstance(reference, (str, Path)):
        reference = read_reference(reference)
    else:
        validate_reference(reference)
    run = Run(Path(path))
    observed = _snapshot(run)
    differences = []
    category_results = {}
    for name in CATEGORIES:
        expected, actual = reference["category_sha256"][name], observed["category_sha256"][name]
        exact = expected == actual
        category_results[name] = {"exact": exact, "expected_sha256": expected, "actual_sha256": actual}
        if not exact:
            differences.append(name)
    counts_exact = reference["counts"] == observed["counts"]
    pixels = {}
    for name in PIXEL_CATEGORIES:
        records = getattr(run, name)
        evidence = bool(records) and all("rgb_shape_sha256" in record for record in records.values())
        pixels[name] = bool(evidence and reference["pixel_sha256"][name] == observed["pixel_sha256"][name])
    # Error kinds suffice for the public report and cannot leak absolute paths,
    # raw response text, or private endpoint addresses from malformed receipts.
    errors = [{"kind": error["kind"]} for error in run.errors]
    integrity = not errors
    return {"schema": "cineevolve-example-verification-v1", "mode": "recorded_run_against_reference",
            "passed": integrity and not differences and counts_exact and all(pixels.values()),
            "reference_valid": True, "reference_sha256": reference["reference_sha256"],
            "integrity_passed": integrity, "integrity_errors": errors,
            "categories_exact": not differences, "category_results": category_results,
            "different_categories": differences, "counts_exact": counts_exact,
            "expected_counts": reference["counts"], "actual_counts": observed["counts"],
            "all_generated_pixels_exact": pixels["images"], "final_pixels_exact": pixels["final_images"],
            "fresh_inference_proven": False, "limits": LIMITS}


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Fingerprint one complete valid run; does not run inference")
    freeze.add_argument("run", type=Path)
    freeze.add_argument("--output", required=True, type=Path)
    verify = commands.add_parser("verify", help="Check actual run artifacts against a frozen fingerprint")
    verify.add_argument("run", type=Path)
    verify.add_argument("--reference", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        # Refuse overwrites before reading or hashing potentially large runs.
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError("Output already exists; choose a new file")
        report = freeze_run(args.run) if args.command == "freeze" else verify_run(args.run, args.reference)
        _write_new(args.output, report)
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        # A malformed run may be rejected by the shared reader before it can
        # produce an integrity summary. It must not be interpreted as a pass.
        message = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(f"Unable to {args.command}: {message}", file=sys.stderr)
        return 2
    print(json.dumps({"command": args.command, "reference_written": args.command == "freeze",
                      "passed": report.get("passed"), "final_pixels_exact": report.get("final_pixels_exact"),
                      "inference_executed": False}, ensure_ascii=False))
    return 0 if args.command == "freeze" or report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
