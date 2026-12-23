from __future__ import annotations

PROTOCOL_VERSION = "cineevolve-v1"
TOOL_SCHEMA_ID = "execute_storyboard.v1"
MIN_SHOTS = 3
MAX_SHOTS = 6
DEFAULT_MAX_CYCLES = 10
DEFAULT_SCORE_THRESHOLD = 5.0

RESERVED_TAGS = (
    "<image>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<answer>",
    "</answer>",
)
