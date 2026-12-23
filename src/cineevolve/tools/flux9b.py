from __future__ import annotations

import hashlib
import io
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cineevolve.errors import InfrastructureError, StateError
from cineevolve.protocol.models import Action, ToolName
from cineevolve.runtime.models import ImageArtifact


def _publish_png(path: Path, payload: bytes) -> str:
    """Publish complete PNG bytes once so shared readers never observe an overwrite."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise InfrastructureError(f"conflicting write-once image publication for {path}")
        return hashlib.sha256(payload).hexdigest()
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class FluxKleinConfig:
    model_path: str = "models/FLUX.2-klein-9B"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    width: int = 1280
    height: int = 720
    num_inference_steps: int = 4
    guidance_scale: float = 1.0
    cpu_offload: bool = False


class FluxKlein9BExecutor:
    """Single-image FLUX.2 Klein backend for all three frozen Tool modes."""

    def __init__(self, config: FluxKleinConfig | None = None) -> None:
        self.config = config or FluxKleinConfig()
        self._pipeline: Any | None = None
        self._torch: Any | None = None

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        self._load()

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            import torch
            from diffusers import Flux2KleinPipeline
        except ImportError as exc:
            raise InfrastructureError("FLUX runtime dependencies are unavailable") from exc
        model_path = Path(self.config.model_path)
        if not (model_path / "model_index.json").is_file():
            raise InfrastructureError(f"FLUX checkpoint is incomplete: {model_path}")
        pipeline = Flux2KleinPipeline.from_pretrained(
            str(model_path),
            torch_dtype=getattr(torch, self.config.dtype),
            local_files_only=True,
        )
        if self.config.cpu_offload:
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to(self.config.device)
        pipeline.set_progress_bar_config(disable=True)
        self._torch = torch
        self._pipeline = pipeline

    @staticmethod
    def _mode_prompt(action: Action, prompt: str) -> str:
        """Keep Tool modes in the Agent contract; FLUX receives its Prompt verbatim."""
        del action
        return prompt

    def execute(
        self,
        *,
        action: Action,
        resolved_image: ImageArtifact | None,
        effective_prompt: str,
        output_path: Path,
        seed: int,
    ) -> ImageArtifact:
        if (action.name is ToolName.GENERATE) != (resolved_image is None):
            raise StateError("FLUX input cardinality does not match Tool mode")
        self._load()
        assert self._pipeline is not None and self._torch is not None
        kwargs: dict[str, Any] = {
            "prompt": self._mode_prompt(action, effective_prompt),
            "width": self.config.width,
            "height": self.config.height,
            "num_inference_steps": self.config.num_inference_steps,
            "guidance_scale": self.config.guidance_scale,
            "generator": self._torch.Generator(device=self.config.device).manual_seed(seed),
        }
        if resolved_image is not None:
            try:
                from PIL import Image

                with Image.open(resolved_image.path) as image:
                    kwargs["image"] = image.convert("RGB")
            except Exception as exc:
                raise InfrastructureError(f"cannot decode Tool image: {resolved_image.path}") from exc
        try:
            with self._torch.inference_mode():
                image = self._pipeline(**kwargs).images[0]
            encoded = io.BytesIO()
            image.save(encoded, format="PNG")
            digest = _publish_png(output_path, encoded.getvalue())
        except Exception as exc:
            raise InfrastructureError(f"FLUX execution failed for {action.shot_id}") from exc
        return ImageArtifact(
            shot_id=action.shot_id,
            path=str(output_path),
            sha256=digest,
            width=image.width,
            height=image.height,
        )
