from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence

from cineevolve.errors import InfrastructureError, ProtocolError
from cineevolve.protocol.messages import ModelMessage
from .image_transport import image_data_url


def _multimodal_content(message: ModelMessage) -> str | list[dict[str, Any]]:
    if not message.image_paths:
        return message.text
    segments = message.text.split("<image>")
    if len(segments) != len(message.image_paths) + 1:
        raise ProtocolError("policy message image placeholders do not match paths")
    content: list[dict[str, Any]] = []
    for index, path in enumerate(message.image_paths):
        if segments[index]:
            content.append({"type": "text", "text": segments[index]})
        content.append({"type": "image_url", "image_url": {"url": image_data_url(path)}})
    if segments[-1]:
        content.append({"type": "text", "text": segments[-1]})
    return content


@dataclass(slots=True)
class OpenAICompatiblePolicyClient:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    timeout_seconds: int = 600
    validate_response_identity: bool = False

    def complete(
        self,
        *,
        messages: Sequence[ModelMessage],
        max_tokens: int,
        seed: int | None = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": item.role, "content": _multimodal_content(item)} for item in messages
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.load(response)
            if self.validate_response_identity and (
                    data.get('model') != self.model or len(data.get('choices', [])) != 1
                    or data['choices'][0].get('finish_reason') not in ('stop', 'length')):
                raise InfrastructureError('local policy response model/termination mismatch')
            content = data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", errors="replace")
            detail = body.strip() or exc.reason
            raise InfrastructureError(
                f"local policy service returned HTTP {exc.code}: {detail}"
            ) from exc
        except Exception as exc:
            raise InfrastructureError("local policy service request failed") from exc
        if not isinstance(content, str):
            raise InfrastructureError("local policy response content is not text")
        return content
