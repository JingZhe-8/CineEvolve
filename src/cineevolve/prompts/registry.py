from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from cineevolve.errors import StateError
from cineevolve.protocol.normalize import normalize_text


@dataclass(frozen=True, slots=True)
class PromptRegistry:
    root: Path
    version: str = "final"
    fallback_root: Path | None = None
    manifest_sha256: str | None = None

    @classmethod
    def default(cls) -> "PromptRegistry":
        return cls.for_version(os.environ.get("CINEEVOLVE_PROMPT_SET_VERSION", "final"))

    @classmethod
    def for_version(cls, version: str) -> "PromptRegistry":
        if version != "final":
            raise StateError(f"unknown prompt set version: {version}; this repository contains final only")
        prompt_root = Path(__file__).resolve().parent
        return cls(
            prompt_root / "prompt_sets" / "final" / "components",
            version="final",
        )

    def _path(self, relative: str) -> Path:
        path = self.root / relative
        if path.is_file():
            return path
        raise StateError(f"missing standalone final prompt component: {relative}")

    def _read(self, relative: str) -> str:
        return normalize_text(self._path(relative).read_text(encoding="utf-8"))

    def _compile(self, components: list[str]) -> str:
        return "\n\n".join(self._read(path) for path in components)

    @property
    def canonical_cinema_dna(self) -> str:
        return self._compile(
            [
                "initial/global_director_knowledge.txt",
                "initial/flux_generation_knowledge.txt",
            ]
        )

    @property
    def initial_system(self) -> str:
        return self.runtime("initial")

    @property
    def revision_system(self) -> str:
        return self.runtime("revision")

    @property
    def evaluation_system(self) -> str:
        return self.runtime("evaluation")

    def runtime(self, state: str) -> str:
        manifest = self.manifest()
        compiled_runtime = manifest.get("compiled_runtime")
        if isinstance(compiled_runtime, dict):
            try:
                return self._compile(compiled_runtime[state])
            except KeyError as exc:
                raise StateError(f"unknown runtime state: {state}") from exc
        if state == "initial":
            return self.canonical_cinema_dna + "\n\n" + self._read("runtime/initial_generation.txt")
        if state == "revision":
            return self.canonical_cinema_dna + "\n\n" + self._read("runtime/revision.txt")
        if state == "evaluation":
            return self._read("runtime/evaluation.txt")
        raise StateError(f"unknown runtime state: {state}")

    def manifest(self) -> dict[str, object]:
        path = self.root / "prompt_component_manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def verify(self) -> None:
        manifest = self.manifest()
        if manifest.get("prompt_set_version") != "final":
            raise StateError("standalone prompt manifest is not final")
        if manifest.get("base_prompt_set_version") is not None:
            raise StateError("standalone final manifest must not declare a base prompt set")
        for relative, record in manifest["components"].items():
            payload = self._path(relative).read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != record["sha256"] or len(payload) != record["bytes"]:
                raise StateError(f"prompt component hash mismatch: {relative}")
        referenced = {
            relative
            for components in manifest["compiled_runtime"].values()
            for relative in components
        }
        if referenced != set(manifest["components"]):
            raise StateError("standalone final manifest inventory differs from compiled references")
