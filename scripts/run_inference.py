"""Generate a storyboard using the running CineEvolve and FLUX services."""
from __future__ import annotations

import argparse
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
# Prefer the current checkout to any already installed package.
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from local_services import services, validate_local_target
from cineevolve.inference import cli
from cineevolve.tools.flux9b import FluxKleinConfig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="bash run.sh", description=__doc__, allow_abbrev=False,
        epilog="""Paths are relative to the repository root. Examples
  bash run.sh --check --story-file examples/lantern/story.txt --shots 4 --seed 16
  bash run.sh --local --story-file examples/lantern/story.txt --shots 4 --seed 16 --output outputs/lantern_01
  bash run.sh --local --story-file examples/snow/story.txt --shots 5 --seed 18 --output outputs/snow_01
  bash run.sh --story-file my_story.txt --output outputs/my_story_01""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--local", action="store_true",
                        help="Launch dedicated services for one run (Linux, two GPUs). Put --local first.")
    parser.add_argument("--story-file", required=True, type=Path, help="UTF-8 file containing an English story")
    parser.add_argument("--output", type=Path, help="New directory under outputs/ (required for inference)")
    parser.add_argument("--check", action="store_true", help="Check the story and prompts offline without creating files")
    native = cli.parser()
    story = parser.add_argument_group("custom story options")
    story.add_argument("--shots", type=int, choices=range(cli.MIN_SHOTS, cli.MAX_SHOTS + 1),
                       help="Requested count (default: automatic)")
    story.add_argument("--max-attempts", type=int, choices=range(1, 11), help="Includes initial generation (default: 10)")
    story.add_argument("--story-id", help="Episode ID, also used to derive the seed unless --seed is given (default: story)")
    cli.add_seed_arguments(story)
    for option in ("policy-url", "flux-url", "model"):
        default = native.get_default(option.replace("-", "_"))
        parser.add_argument("--" + option, default=default, help=f"Default: {default}")
    args = parser.parse_args(argv)
    if args.output is None and not args.check:
        parser.error("provide --output, for example --output outputs/my_story_01")
    for field in ("shots", "max_attempts", "story_id", "seed", "seed_key"):
        if getattr(args, field) is None:
            setattr(args, field, native.get_default(field))
    return args


def validate_paths(args):
    args.story_file = ROOT / args.story_file.expanduser()
    if not args.story_file.is_file():
        raise ValueError(f"Story file not found: {args.story_file}")
    if args.check and args.output is None:
        return
    requested = ROOT / args.output.expanduser()
    if requested.exists() or requested.is_symlink():
        raise ValueError(f"Output already exists. Choose a fresh directory under outputs/: {requested}")
    args.output = requested.resolve()
    if ROOT / "outputs" not in args.output.parents:
        raise ValueError("--output must be a new directory under the repository's outputs/")
    for parent in args.output.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"Output parent is not a directory: {parent}")


def get_status(url, launcher, *, policy=False):
    request = Request(url)
    if policy:
        key = os.environ.get("CINEEVOLVE_POLICY_API_KEY", "EMPTY")
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    try:
        with urlopen(request, timeout=10) as response:
            result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except (OSError, ValueError, HTTPException) as exc:
        detail = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
        raise RuntimeError(f"Cannot check {url} ({detail}). Check {launcher} and wait for startup.") from None


def check_flux_profile(flux, *, strict):
    """Require the standard profile locally, but allow custom persistent services."""
    required = {"model": str((ROOT / FluxKleinConfig().model_path).resolve()), "cpu_offload": False,
                "device": "cuda", "dtype": "bfloat16", "width": 1280, "height": 720,
                "num_inference_steps": 4, "guidance_scale": 1.0, "single_flight": True}
    problems = []
    for field, expected in required.items():
        value = flux.get(field)
        if field == "device" and expected == "cuda":
            matches = isinstance(value, str) and re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", value)
        elif field == "guidance_scale":
            # JSON numbers may be integral, but true must not compare equal to 1.
            matches = type(value) in (int, float) and value == expected
        else:
            matches = type(value) is type(expected) and value == expected
        if not matches:
            reason = "missing" if field not in flux else "mismatch"
            problems.append(f"{field}={json.dumps(expected)} ({reason})")
    if problems:
        message = f"FLUX differs from the verified settings. Expected {', '.join(problems)}."
        if strict:
            raise ValueError(message + " Check scripts/serve_flux.sh.")
        print("Warning: " + message + " The result may differ from the reference.", file=sys.stderr)


def check_services(args):
    # The local launcher retries RuntimeError while loading. Configuration errors are permanent.
    models = get_status(args.policy_url.rstrip("/") + "/v1/models", "scripts/serve_policy.sh", policy=True)
    entries = models.get("data")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Policy models are not ready. Check scripts/serve_policy.sh and wait for startup.")
    if not any(isinstance(entry, dict) and entry.get("id") == args.model for entry in entries):
        raise ValueError(f"Policy model {args.model!r} unavailable. Match --model to --served-model-name.")

    flux = get_status(args.flux_url.rstrip("/") + "/health", "scripts/serve_flux.sh")
    # A direct service reports its own health. A pool has a report for each worker.
    workers = flux.get("workers")
    if workers is None:
        reports = [flux]
    elif (not args.local and isinstance(workers, list) and workers
          and len(workers) == flux.get("worker_count") and all(isinstance(w, dict) for w in workers)):
        reports = [w.get("health") for w in workers]
    else:
        raise ValueError("Invalid FLUX service or worker list. Check --flux-url.")
    if flux.get("status") != "ok" or any(
            not isinstance(r, dict) or r.get("status") != "ok" or r.get("loaded") is not True
            for r in reports):
        raise RuntimeError("FLUX is not ready. Start scripts/serve_flux.sh with --eager-load and wait for loading.")
    for report in reports:
        if report.get("output_root") != str(ROOT / "outputs"):
            raise ValueError(f"FLUX and client must share the same path. Set --output-root to {ROOT / 'outputs'}.")
        check_flux_profile(report, strict=args.local)


def direct_local_requests():
    """Keep local story and image payloads off any configured HTTP proxy."""
    bypass = os.environ.get("no_proxy", os.environ.get("NO_PROXY", "")).strip()
    if bypass == "*":
        return
    rules = [entry.strip() for entry in bypass.split(",") if entry.strip()]
    for name in ("localhost", "127.0.0.1", "::1", "[::1]"):
        if name not in rules:
            rules.append(name)
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(rules)


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_paths(args)
        # Use the native validator before starting either service request.
        checked = cli.run(argparse.Namespace(**{**vars(args), "check": True}))
        if args.local:
            validate_local_target(args)
        if args.check:
            config = checked["configuration"]
            summary = {key: config[key] for key in ("story_sha256", "story_id", "seed_key", "base_seed",
                                                    "shots", "model", "output")}
            print(json.dumps(dict(check_passed=True, network_used=False, output_created=False,
                                  max_attempts=args.max_attempts, **summary), indent=2))
            return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    started = False
    try:
        direct_local_requests()
        with services(args, check_services):
            started = True
            print(f"Services ready. Generating storyboard in {args.output}", flush=True)
            report = cli.run(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if not started:
            print(f"Service startup failed: {exc}", file=sys.stderr)
            return 1
        # Do not copy model responses or private story text to terminal logs.
        print(f"Inference failed ({type(exc).__name__}). Check service logs and any "
              f"{args.output / 'status.json'} before retrying in a fresh directory.", file=sys.stderr)
        return 1
    if not report["shot_count_matches"]:
        print(f"Warning: requested {args.shots} shots, generated {report['shot_count']}.", file=sys.stderr)
    print(f"Generated {report['shot_count']} shots.")
    for filename in ("index.html", "result.json", "final"):
        print(args.output / filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
