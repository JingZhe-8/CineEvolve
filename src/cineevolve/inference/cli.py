"""Run the frozen inference protocol against local policy/image services."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.parse import urlsplit

from cineevolve.constants import DEFAULT_MAX_CYCLES, MAX_SHOTS, MIN_SHOTS
from cineevolve.policy.openai_compatible import OpenAICompatiblePolicyClient
from cineevolve.prompts import PromptRegistry
from cineevolve.protocol.normalize import require_english
from cineevolve.runtime.atomic_io import atomic
from cineevolve.runtime.controller import ControllerConfig
from cineevolve.runtime.executor import StoryboardExecutor
from cineevolve.runtime.protocol_retry import RefreshProtocolController
from cineevolve.runtime.store import EpisodeStore
from cineevolve.tools.flux_http import FluxHTTPExecutor

PROFILE = "final"
FINAL_TREE_SHA256 = "c2296f3f8425e08a3cfb9e51ff9d3c96fa21a0901805bfc9feec276e8f094c8f"
DEFAULT_SEED_KEY = 2026101901
SEED_MODULUS = 2147480000


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def normalize_seed_key(value: str | int) -> str | int:
    text = str(value).strip()
    return int(text) if re.fullmatch(r"[+-]?\d+", text) else text


def add_seed_arguments(parser) -> None:
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help=f"Direct base seed (0 to {SEED_MODULUS - 1})")
    seeds.add_argument("--seed-key", help=f"Integer or string hashed with the story ID (default: {DEFAULT_SEED_KEY})")


def resolve_seed(story_id: str, seed: int | None, key: str | int | None) -> tuple[int, str | int | None]:
    if seed is not None:
        if key is not None:
            raise ValueError("--seed and --seed-key cannot be used together")
        if type(seed) is not int or not 0 <= seed < SEED_MODULUS:
            raise ValueError(f"--seed must be an integer in [0, {SEED_MODULUS - 1}]")
        return seed, None
    seed_key = DEFAULT_SEED_KEY if key is None else normalize_seed_key(key)
    if seed_key == "":
        raise ValueError("seed-key cannot be empty")
    base = int(digest({"story": story_id, "round": seed_key})[:8], 16) % SEED_MODULUS
    return base, seed_key


def controller_config(seed: int, max_attempts: int = DEFAULT_MAX_CYCLES) -> ControllerConfig:
    if not 1 <= max_attempts <= DEFAULT_MAX_CYCLES:
        raise ValueError(
            f"max_attempts must be in [1, {DEFAULT_MAX_CYCLES}], including the initial generation"
        )
    return ControllerConfig(max_cycles=max_attempts, base_seed=seed)


class EvidenceStore(EpisodeStore):
    """Retain failed staging for diagnosis without changing acceptance decisions."""
    def abort(self, staging: Path) -> None:
        if staging.exists():
            target = self.root.parent / "failed_staging" / f"{staging.name}_{time.time_ns()}"
            target.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(target)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--story-file", required=True, type=Path)
    p.add_argument("--story-id", default="story")
    add_seed_arguments(p)
    p.add_argument("--shots", type=int, choices=range(MIN_SHOTS, MAX_SHOTS + 1))
    p.add_argument("--output", required=True, type=Path, help="New directory; existing directories are refused")
    p.add_argument("--policy-url", default="http://127.0.0.1:18000")
    p.add_argument("--flux-url", default="http://127.0.0.1:18080")
    p.add_argument("--model", default="cineevolve-final", help="Served model name; deploy the final checkpoint under this name")
    p.add_argument("--max-attempts", type=int, choices=range(1, DEFAULT_MAX_CYCLES + 1),
                   default=DEFAULT_MAX_CYCLES)
    p.add_argument("--check", action="store_true", help="Verify prompts and arguments without network or output creation")
    return p


def validate_url(value: str) -> None:
    u = urlsplit(value)
    if u.scheme not in {"http", "https"} or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("Service URLs must be HTTP(S) origins without credentials or query strings")
    if u.path not in {"", "/"}:
        raise ValueError("Pass the server origin, without /v1 or another path")
    # Accessing .port also rejects non-numeric ports and values above 65535.
    if u.port == 0 or any(c.isspace() for c in value):
        raise ValueError("Invalid service address or port")


def run(args) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", args.story_id):
        raise ValueError("story-id must be a safe identifier")
    seed, seed_key = resolve_seed(args.story_id, getattr(args, "seed", None), args.seed_key)
    validate_url(args.policy_url)
    validate_url(args.flux_url)
    if not args.model or any(c.isspace() or ord(c) < 32 for c in args.model):
        raise ValueError("--model must be a nonempty served model name without whitespace")
    story = require_english(args.story_file.read_text(encoding="utf-8-sig").strip(), "story")
    if not story:
        raise ValueError("story cannot be empty")
    if "<image>" in story:
        raise ValueError("The story contains the reserved <image> placeholder. Describe the image in words.")
    prompt = story if args.shots is None else story + f"\n\nCreate exactly {args.shots} storyboard shots."
    prompts = PromptRegistry.for_version("final")
    prompts.verify()
    config = controller_config(seed, args.max_attempts)
    if args.check and args.output is None:
        output = None
    else:
        requested_output = args.output.expanduser().absolute()
        if requested_output.exists() or requested_output.is_symlink():
            raise FileExistsError(f"Output already exists; preserve it and choose a new path: {requested_output}")
        output = requested_output.resolve()
        if output.exists():
            raise FileExistsError(f"Output already exists; preserve it and choose a new path: {output}")
    package_root = Path(__file__).resolve().parents[1]
    resolved = dict(profile=PROFILE, expected_checkpoint_tree_sha256=FINAL_TREE_SHA256,
        checkpoint_note="Expected deployment; served model name alone does not verify weight identity.",
        story_id=args.story_id, seed_key=seed_key, base_seed=seed, shots=args.shots,
        story=story, user_prompt=prompt, story_sha256=hashlib.sha256(story.encode()).hexdigest(),
        policy_url=args.policy_url, flux_url=args.flux_url, model=args.model,
        controller=asdict(config), policy=dict(temperature=1.0, top_p=1.0, top_k=-1,
        timeout_seconds=900), flux=dict(timeout_seconds=1800, max_workers=4),
        prompt_files=[dict(path=p.relative_to(prompts.root).as_posix(), sha256=file_sha(p))
                      for p in sorted(prompts.root.rglob("*")) if p.is_file()],
        source_files=[dict(path=p.relative_to(package_root).as_posix(), sha256=file_sha(p))
                      for p in sorted(package_root.rglob("*.py"))],
        output=str(output) if output is not None else None)
    if args.check:
        return {"check_passed": True, "network_used": False, "configuration": resolved}
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    atomic(output / "run.json", resolved)
    (output / "story.txt").write_text(story + "\n", encoding="utf-8")
    atomic(output / "status.json", dict(state="running", started_unix=time.time()))
    try:
        policies = [OpenAICompatiblePolicyClient(base_url=args.policy_url, model=args.model,
            api_key=os.environ.get("CINEEVOLVE_POLICY_API_KEY", "EMPTY"), timeout_seconds=900,
            temperature=1.0, top_p=1.0, top_k=-1) for _ in range(3)]
        controller = RefreshProtocolController(policy=policies[0], revision_policy=policies[1],
            evaluation_policy=policies[2], executor=StoryboardExecutor(
                FluxHTTPExecutor(args.flux_url, timeout_seconds=1800), max_workers=4),
            store=EvidenceStore(output / "episodes"), prompts=prompts, config=config)
        controller.refresh_protocol_root = output / "protocol_calls_v1"
        result = controller.run(episode_id=args.story_id, user_prompt=prompt)
        final = result.delivered
        export = output / "final"
        export.mkdir()
        images = []
        for item in final.images:
            source = Path(item.path)
            if file_sha(source) != item.sha256:
                raise RuntimeError(f"Image checksum mismatch for {item.shot_id}")
            dest = export / f"{item.shot_id}.png"
            shutil.copyfile(source, dest)
            if file_sha(dest) != item.sha256:
                raise RuntimeError(f"Export checksum mismatch for {item.shot_id}")
            images.append(dict(shot_id=item.shot_id, path=str(dest.relative_to(output)),
                               sha256=item.sha256, source=str(source.relative_to(output))))
        episode_dir = output / "episodes" / args.story_id
        attempts = len(list(episode_dir.rglob("attempt.json")))
        report = dict(state="complete", profile=PROFILE, selected_version=final.version_id,
            self_score=final.score, score_kind="native self-evaluation, not an external benchmark",
            stop_reason=result.episode.stop_reason, attempts=attempts, accepted_versions=len(result.episode.versions),
            images=images, shot_count=len(images), requested_shots=args.shots,
            shot_count_matches=args.shots is None or len(images) == args.shots,
            elapsed_seconds=time.monotonic()-started, run_sha256=file_sha(output / "run.json"))
        cards = "\n".join(f'<figure><img src="{html.escape(i["path"])}"><figcaption>{html.escape(i["shot_id"])}</figcaption></figure>' for i in images)
        (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>CineEvolve storyboard</title><style>body{font:18px sans-serif;margin:2rem}main{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem}img{width:100%}figure{margin:0}</style><h1>CineEvolve storyboard</h1><p>' + html.escape(story) + '</p><main>' + cards + '</main>', encoding="utf-8")
        # Publish success only after all exports exist. The final status commits the run.
        result_path = output / "result.json"
        try:
            atomic(result_path, report)
            atomic(output / "status.json", report)
        except BaseException:
            if result_path.is_file():
                result_path.unlink(missing_ok=True)
            raise
        return report
    except BaseException as exc:
        atomic(output / "status.json", dict(state="failed", error_type=type(exc).__name__,
            error=str(exc), elapsed_seconds=time.monotonic()-started,
            note="Artifacts retained. Diagnose before any bounded recovery; no score is assigned."))
        raise


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

