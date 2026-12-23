from __future__ import annotations

from cineevolve.errors import StateError

from .registry import PromptRegistry


PROMPT_PROTOCOL_VERSION = "final.v1"
PROMPT_PROTOCOL_VERSIONS = {
    "final": "final.v1",
}


def prompt_protocol_version(prompts: PromptRegistry) -> str:
    try:
        return PROMPT_PROTOCOL_VERSIONS[prompts.version]
    except KeyError as exc:
        raise StateError(f"no prompt protocol for {prompts.version}") from exc

_CRITIC_SCORE_BLOCK = """

DETERMINISTIC SCORE

Count unique target Shots only:

- 0 targets: 5.0
- 1 target: 4.5
- 2 targets: 4.0
- 3 targets: 3.5
- 4 targets: 3.0
- 5 targets: 2.0
- 6 targets: 1.0

The policy returns this score. The threshold is 5.0, so every admitted target remains revision-eligible.
"""

_CRITIC_ANSWER_INSTRUCTION = (
    "\n\nThen output `<answer>` using the deterministic unique-target mapping "
    "in Evaluation Decision Knowledge.\n\n"
    "Output only `<think>...</think>` followed by `<answer>...</answer>`."
)

_CRITIC_ISSUES_ONLY_INSTRUCTION = (
    "\n\nOutput only `<think>...</think>`. Add no other block, commentary, schema, "
    "or postscript."
)


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise StateError(f"prompt transform anchor mismatch: {label}")
    return text.replace(old, new, 1)


def runtime_prompt(prompts: PromptRegistry, state: str) -> str:
    """Compile the policy-visible prompt for a storyboard role."""
    text = prompts.runtime(state)
    if prompts.version != "final":
        raise StateError(f"unsupported prompt version: {prompts.version}")
    if state == "evaluation":
        text = _replace_once(text, _CRITIC_SCORE_BLOCK, "", "critic score block")
        text = _replace_once(
            text,
            "Unknown is score-neutral.",
            "Unknown does not create an Issue.",
            "critic unknown evidence wording",
        )
        text = _replace_once(
            text,
            "unknown observations remain private and score-neutral unless",
            "unknown observations remain private and create no Issue unless",
            "critic private evidence wording",
        )
        text = _replace_once(
            text,
            "Unknown, cosmetic, speculative, plan-level, unsupported, or non-material observations are omitted and score-neutral.",
            "Unknown, cosmetic, speculative, plan-level, unsupported, or non-material observations are omitted and create no Issue.",
            "critic issue admission wording",
        )
        return _replace_once(
            text,
            _CRITIC_ANSWER_INSTRUCTION,
            _CRITIC_ISSUES_ONLY_INSTRUCTION,
            "critic answer instruction",
        )
    if state == "revision":
        return text
    if state == "initial":
        return text
    raise StateError(f"unknown runtime state: {state}")
