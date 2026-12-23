from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal


class ToolName(str, Enum):
    GENERATE = "generate_image"
    REFERENCE = "generate_image_with_reference"
    EDIT = "edit_image"


@dataclass(frozen=True, slots=True)
class Action:
    shot_id: str
    name: ToolName
    prompt: str
    image_id: str | None = None

    @property
    def image_field(self) -> str | None:
        if self.name is ToolName.REFERENCE:
            return "reference_image_id"
        if self.name is ToolName.EDIT:
            return "source_image_id"
        return None

    def to_dict(self) -> dict[str, Any]:
        arguments: dict[str, Any] = {}
        if self.image_field is not None:
            arguments[self.image_field] = self.image_id
        arguments["prompt"] = self.prompt
        return {"shot_id": self.shot_id, "name": self.name.value, "arguments": arguments}


@dataclass(frozen=True, slots=True)
class ToolCall:
    actions: tuple[Action, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": "execute_storyboard",
            "arguments": {"actions": [action.to_dict() for action in self.actions]},
        }


@dataclass(frozen=True, slots=True)
class GlobalPlan:
    body: str
    story: str
    direction: str
    anchors: str
    duties: tuple[tuple[str, str], ...]

    @property
    def shot_ids(self) -> tuple[str, ...]:
        return tuple(shot_id for shot_id, _ in self.duties)


@dataclass(frozen=True, slots=True)
class RevisionItem:
    shot_id: str
    problem: str
    target: str
    preserve: str


@dataclass(frozen=True, slots=True)
class RevisionPlan:
    body: str
    items: tuple[RevisionItem, ...]

    @property
    def no_op(self) -> bool:
        return not self.items

    @property
    def shot_ids(self) -> tuple[str, ...]:
        return tuple(item.shot_id for item in self.items)


@dataclass(frozen=True, slots=True)
class EvaluationIssue:
    scope: tuple[str, ...]
    evidence: str
    impact: str
    target: str
    preserve: str
    severity: Literal["standard", "severe"] | None = None


@dataclass(frozen=True, slots=True)
class EvaluationThink:
    body: str
    overall: str
    issues: tuple[EvaluationIssue, ...]


@dataclass(frozen=True, slots=True)
class DirectorResponse:
    think: GlobalPlan | RevisionPlan
    tool_call: ToolCall
    canonical_text: str


@dataclass(frozen=True, slots=True)
class EvaluationResponse:
    think: EvaluationThink
    score: float
    score_literal: str
    canonical_text: str
