from __future__ import annotations

from typing import Any

from cineevolve.constants import MAX_SHOTS, TOOL_SCHEMA_ID
from cineevolve.errors import ProtocolError


SHOT_ID_PATTERN = r"^shot_0[1-6]$"
IMAGE_ID_PATTERN = r"^(current|candidate):shot_0[1-6]$"


def _action_schema(name: str, image_field: str | None) -> dict[str, Any]:
    arguments_properties: dict[str, Any] = {
        "prompt": {"type": "string", "minLength": 1}
    }
    required = ["prompt"]
    if image_field is not None:
        arguments_properties[image_field] = {
            "type": "string",
            "pattern": IMAGE_ID_PATTERN,
        }
        required = [image_field, "prompt"]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["shot_id", "name", "arguments"],
        "properties": {
            "shot_id": {"type": "string", "pattern": SHOT_ID_PATTERN},
            "name": {"const": name},
            "arguments": {
                "type": "object",
                "additionalProperties": False,
                "required": required,
                "properties": arguments_properties,
            },
        },
    }


EXECUTE_STORYBOARD_SCHEMA: dict[str, Any] = {
    "$id": TOOL_SCHEMA_ID,
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "arguments"],
    "properties": {
        "name": {"const": "execute_storyboard"},
        "arguments": {
            "type": "object",
            "additionalProperties": False,
            "required": ["actions"],
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": MAX_SHOTS,
                    "items": {
                        "oneOf": [
                            _action_schema("generate_image", None),
                            _action_schema("generate_image_with_reference", "reference_image_id"),
                            _action_schema("edit_image", "source_image_id"),
                        ]
                    },
                }
            },
        },
    },
}


def exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    if not isinstance(value, dict):
        raise ProtocolError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        raise ProtocolError(
            f"{label} keys must be exactly {sorted(expected)}, got {sorted(actual)}"
        )
