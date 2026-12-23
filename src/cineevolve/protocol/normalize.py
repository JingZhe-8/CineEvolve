from __future__ import annotations

import json
import unicodedata
import re
from typing import Any

from cineevolve.errors import ProtocolError


def normalize_text(value: str, *, strip: bool = True) -> str:
    if not isinstance(value, str):
        raise ProtocolError("text value must be a string")
    result = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    return result.strip() if strip else result


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def strict_json_loads(value: str) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ProtocolError(f"non-standard JSON constant: {token}")

    try:
        result = json.loads(
            value,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=reject_constant,
        )
    except ProtocolError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise ProtocolError(f"invalid tool JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ProtocolError("tool_call content must be one JSON object")
    return result


def canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def require_english(value: str, label: str) -> str:
    result = normalize_text(value)
    if re.search(r"[\u3400-\u9fff]", result):
        raise ProtocolError(f"{label} must be English")
    return result
