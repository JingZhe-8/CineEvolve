from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from cineevolve.protocol.messages import ModelMessage
from cineevolve.protocol.models import Action
from .models import ImageArtifact


class PolicyClient(Protocol):
    def complete(
        self,
        *,
        messages: Sequence[ModelMessage],
        max_tokens: int,
        seed: int | None = None,
    ) -> str: ...


class ImageExecutor(Protocol):
    def execute(
        self,
        *,
        action: Action,
        resolved_image: ImageArtifact | None,
        effective_prompt: str,
        output_path: Path,
        seed: int,
    ) -> ImageArtifact: ...
