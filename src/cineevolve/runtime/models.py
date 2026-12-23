from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ImageArtifact:
    shot_id: str
    path: str
    sha256: str
    width: int
    height: int
    mime_type: str = "image/png"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VersionRecord:
    version_id: str
    parent_version_id: str | None
    director_state: str
    director_response: str
    global_plan: str
    images: tuple[ImageArtifact, ...]
    evaluation_response: str
    evaluation_think: str
    score: float

    @property
    def shot_ids(self) -> tuple[str, ...]:
        return tuple(image.shot_id for image in self.images)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["images"] = [image.to_dict() for image in self.images]
        return payload


@dataclass(slots=True)
class EpisodeState:
    episode_id: str
    user_prompt: str
    versions: list[VersionRecord] = field(default_factory=list)
    stop_reason: str | None = None

    @property
    def current(self) -> VersionRecord | None:
        return self.versions[-1] if self.versions else None

    @property
    def best(self) -> VersionRecord | None:
        if not self.versions:
            return None
        return min(self.versions, key=lambda item: (-item.score, int(item.version_id[1:])))

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "user_prompt": self.user_prompt,
            "versions": [version.to_dict() for version in self.versions],
            "current_version_id": self.current.version_id if self.current else None,
            "best_version_id": self.best.version_id if self.best else None,
            "stop_reason": self.stop_reason,
        }
