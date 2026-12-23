from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from cineevolve.errors import InfrastructureError
from cineevolve.protocol.models import Action
from cineevolve.runtime.models import ImageArtifact


@dataclass(slots=True)
class FluxHTTPExecutor:
    base_url: str = "http://127.0.0.1:18080"
    timeout_seconds: int = 900

    def execute(
        self,
        *,
        action: Action,
        resolved_image: ImageArtifact | None,
        effective_prompt: str,
        output_path: Path,
        seed: int,
    ) -> ImageArtifact:
        payload = {
            "action": action.to_dict(),
            "resolved_image": resolved_image.to_dict() if resolved_image else None,
            "effective_prompt": effective_prompt,
            "output_path": str(output_path),
            "seed": seed,
        }
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/execute",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = json.load(response)
            return ImageArtifact(**raw)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    body = exc.read(4096).decode("utf-8", errors="replace").strip()
                except Exception:
                    body = ""
                if body:
                    detail = f"{detail}; response={body}"
            raise InfrastructureError(f"FLUX service request failed: {detail}") from exc
