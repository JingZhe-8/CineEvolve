from __future__ import annotations

import re
from typing import Any, Literal

from cineevolve.constants import MAX_SHOTS, MIN_SHOTS, RESERVED_TAGS
from cineevolve.errors import ProtocolError
from .models import (
    Action,
    DirectorResponse,
    EvaluationIssue,
    EvaluationResponse,
    EvaluationThink,
    GlobalPlan,
    RevisionItem,
    RevisionPlan,
    ToolCall,
    ToolName,
)
from .normalize import canonical_json, normalize_text, require_english, strict_json_loads
from .schema import exact_keys


SHOT_RE = re.compile(r"^shot_0([1-6])$")
DIRECTOR_RE = re.compile(
    r"\A<think>\n(?P<think>[^\x00]+)\n</think>\n<tool_call>(?P<tool>\{.*\})</tool_call>\Z",
    flags=re.DOTALL,
)
EVALUATION_RE = re.compile(
    r"\A<think>\n(?P<think>[^\x00]+)\n</think>\Z",
    flags=re.DOTALL,
)
INITIAL_SHOT_RE = re.compile(r"^- (shot_0[1-6]): (\S.*)$")
REVISION_RE = re.compile(r"^- (shot_0[1-6]): (\S.*)$")
ISSUE_RE = re.compile(r"^- (?P<scope>shot_0[1-6]): (?P<issue>\S.*)$")


def _visible(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{label} must be a string")
    result = normalize_text(value)
    if not result or not any(not ch.isspace() for ch in result):
        raise ProtocolError(f"{label} must contain visible text")
    if re.search(r"[\ud800-\udfff]", result):
        raise ProtocolError(f"{label} contains an unpaired Unicode surrogate")
    if any(tag in result for tag in RESERVED_TAGS):
        raise ProtocolError(f"{label} contains a reserved protocol tag")
    require_english(result, label)
    return result


def _shot_number(shot_id: object) -> int:
    if not isinstance(shot_id, str):
        raise ProtocolError("shot_id must be a string")
    match = SHOT_RE.fullmatch(shot_id)
    if match is None:
        raise ProtocolError(f"invalid shot_id: {shot_id!r}")
    return int(match.group(1))


def parse_global_plan(body: str) -> GlobalPlan:
    """Parse the public plan, which has no global Anchors field."""
    body = require_english(body, "global_plan")
    lines = body.split("\n")
    if len(lines) < 5:
        raise ProtocolError("global_plan is incomplete")
    story_match = re.fullmatch(r"Story: Use ([3-6]) Shots\. (\S.*)", lines[0])
    if story_match is None:
        raise ProtocolError("Story must contain the natural Shot-count decision")
    if any(line.startswith("Anchors:") for line in lines[1:]):
        raise ProtocolError("global_plan must not contain an Anchors line")
    if lines[1] != "Shots:":
        raise ProtocolError("global_plan must contain the exact Shots: line")
    duties: list[tuple[str, str]] = []
    for line in lines[2:]:
        match = INITIAL_SHOT_RE.fullmatch(line)
        if match is None:
            raise ProtocolError(f"invalid global_plan Shot line: {line}")
        plan = match.group(2).strip()
        if any(label in plan for label in ("Duty:", "Visible proof:", "Carry:", "Change:")):
            raise ProtocolError("Shot plans must use natural language, not field labels")
        duties.append((match.group(1), plan))
    if not MIN_SHOTS <= len(duties) <= MAX_SHOTS:
        raise ProtocolError("global_plan must contain 3-6 Shots")
    if int(story_match.group(1)) != len(duties):
        raise ProtocolError("Story Shot count does not match the Shot plans")
    expected = [f"shot_{index:02d}" for index in range(1, len(duties) + 1)]
    if [shot_id for shot_id, _ in duties] != expected:
        raise ProtocolError("global_plan Shot IDs must be consecutive and ordered")
    return GlobalPlan(
        body=body,
        story=story_match.group(2).strip(),
        direction=story_match.group(2).strip(),
        anchors="",
        duties=tuple(duties),
    )


def parse_revision_plan(
    body: str,
    available_shot_ids: tuple[str, ...],
) -> RevisionPlan:
    body = require_english(body, "revision_plan")
    no_op_literal = "Revision: none"
    if body == no_op_literal:
        return RevisionPlan(body=body, items=())
    lines = body.split("\n")
    if (
        len(lines) < 3
        or not lines[0].startswith("Revision: ")
        or not lines[0][10:].strip()
        or lines[1] != "Shots:"
    ):
        raise ProtocolError(
            "revision_plan must be Revision: none or contain Revision and Shots"
        )
    item_lines = lines[2:]
    items: list[RevisionItem] = []
    for line in item_lines:
        match = REVISION_RE.fullmatch(line)
        if match is None:
            raise ProtocolError(f"invalid revision line: {line}")
        problem = target = preserve = match.group(2).strip()
        if " -> " in problem or "; preserve:" in problem:
            raise ProtocolError("revision plan must use one natural sentence")
        items.append(RevisionItem(match.group(1), problem, target, preserve))
    shot_ids = [item.shot_id for item in items]
    if len(set(shot_ids)) != len(shot_ids):
        raise ProtocolError("revision_plan contains duplicate Shot IDs")
    if any(shot_id not in available_shot_ids for shot_id in shot_ids):
        raise ProtocolError("revision_plan references an unavailable Shot")
    ordered = [shot_id for shot_id in available_shot_ids if shot_id in set(shot_ids)]
    if shot_ids != ordered:
        raise ProtocolError("revision_plan Shot IDs must follow fixed Shot order")
    if "current:" in body or "candidate:" in body:
        raise ProtocolError("revision_plan must not copy image IDs")
    return RevisionPlan(body=body, items=tuple(items))


def issue_score(issue_count: int) -> float:
    """Deterministic correction-breadth score for zero through six target Shots."""
    anchors = (5.0, 4.5, 4.0, 3.5, 3.0, 2.0, 1.0)
    if not 0 <= issue_count <= 6:
        raise ProtocolError("issue count must be from zero through six")
    return anchors[issue_count]


def parse_tool_call(raw: dict[str, Any]) -> ToolCall:
    exact_keys(raw, {"name", "arguments"}, "tool_call")
    if raw["name"] != "execute_storyboard":
        raise ProtocolError("tool_call.name must be execute_storyboard")
    arguments = raw["arguments"]
    exact_keys(arguments, {"actions"}, "tool_call.arguments")
    actions_raw = arguments["actions"]
    if not isinstance(actions_raw, list) or len(actions_raw) > MAX_SHOTS:
        raise ProtocolError("actions must be an array with at most six entries")
    actions: list[Action] = []
    for index, item in enumerate(actions_raw):
        exact_keys(item, {"shot_id", "name", "arguments"}, f"actions[{index}]")
        shot_id = item["shot_id"]
        _shot_number(shot_id)
        if not isinstance(item["name"], str):
            raise ProtocolError(f"actions[{index}].name must be a string")
        try:
            name = ToolName(item["name"])
        except ValueError as exc:
            raise ProtocolError(f"unsupported action tool: {item['name']!r}") from exc
        action_arguments = item["arguments"]
        if name is ToolName.GENERATE:
            exact_keys(action_arguments, {"prompt"}, f"actions[{index}].arguments")
            image_id = None
        elif name is ToolName.REFERENCE:
            exact_keys(
                action_arguments,
                {"reference_image_id", "prompt"},
                f"actions[{index}].arguments",
            )
            image_id = action_arguments["reference_image_id"]
        else:
            exact_keys(
                action_arguments,
                {"source_image_id", "prompt"},
                f"actions[{index}].arguments",
            )
            image_id = action_arguments["source_image_id"]
        prompt = _visible(action_arguments["prompt"], f"actions[{index}].prompt")
        if name is not ToolName.GENERATE:
            if not isinstance(image_id, str):
                raise ProtocolError(f"actions[{index}] requires a string image ID")
            if not re.fullmatch(r"(?:current|candidate):shot_0[1-6]", image_id):
                raise ProtocolError(f"invalid image ID: {image_id!r}")
        actions.append(Action(shot_id, name, prompt, image_id))
    return ToolCall(tuple(actions))


def validate_initial_tool_call(plan: GlobalPlan, tool_call: ToolCall) -> None:
    actions = tool_call.actions
    if tuple(action.shot_id for action in actions) != plan.shot_ids:
        raise ProtocolError("initial Actions must cover every planned Shot in order")
    if not actions or actions[0].name is not ToolName.GENERATE:
        raise ProtocolError("initial shot_01 must use generate_image")
    seen_candidates: set[str] = set()
    for action in actions:
        if action.image_id is not None:
            if not action.image_id.startswith("candidate:"):
                raise ProtocolError("initial Actions may reference only earlier candidates")
            if action.image_id not in seen_candidates:
                raise ProtocolError("initial Action references self, future, or missing candidate")
        seen_candidates.add(f"candidate:{action.shot_id}")


def validate_revision_tool_call(
    plan: RevisionPlan,
    tool_call: ToolCall,
    *,
    allow_generate: bool = False,
) -> None:
    actions = tool_call.actions
    if tuple(action.shot_id for action in actions) != plan.shot_ids:
        raise ProtocolError("Revise and Action Shot-ID sequences must match exactly")
    if plan.no_op and actions:
        raise ProtocolError("Revise: none must pair with actions=[]")
    if not plan.no_op and not actions:
        raise ProtocolError("a non-empty revision_plan requires Actions")
    seen_candidates: set[str] = set()
    for action in actions:
        if action.name is ToolName.GENERATE and not allow_generate:
            raise ProtocolError("generate_image is forbidden in revision")
        if action.name is not ToolName.GENERATE and action.image_id is None:
            raise ProtocolError("revision Actions require exactly one image")
        if (
            action.image_id is not None
            and action.image_id.startswith("candidate:")
            and action.image_id not in seen_candidates
        ):
            raise ProtocolError("revision Action references self, future, or missing candidate")
        if action.name is ToolName.EDIT and action.image_id != f"current:{action.shot_id}":
            raise ProtocolError("edit_image must use the same-numbered current image")
        seen_candidates.add(f"candidate:{action.shot_id}")


def parse_evaluation_think(
    body: str, available_shot_ids: tuple[str, ...]
) -> EvaluationThink:
    """Parse one consolidated correction issue per affected target Shot."""
    body = require_english(body, "evaluation Think")
    lines = body.split("\n")
    if not lines or lines[0] != "Issues:" or len(lines) < 2:
        raise ProtocolError("evaluation Think must begin with Issues:")
    if lines[1:] == ["- none"]:
        return EvaluationThink(body, "no confirmed issues", ())
    if "- none" in lines[1:]:
        raise ProtocolError("Issues must be none or target issue lines")
    issues: list[EvaluationIssue] = []
    shot_ids: list[str] = []
    available = set(available_shot_ids)
    for line in lines[1:]:
        match = ISSUE_RE.fullmatch(line)
        if match is None:
            raise ProtocolError(f"invalid issue line: {line}")
        shot_id = match.group("scope")
        issue = match.group("issue").strip()
        if shot_id not in available:
            raise ProtocolError("issue names an unavailable Shot")
        if shot_id in shot_ids:
            raise ProtocolError("The evaluator permits at most one issue line per target Shot")
        if " | " in issue or "\n" in issue:
            raise ProtocolError("issue contains a reserved delimiter")
        shot_ids.append(shot_id)
        issues.append(
            EvaluationIssue(
                (shot_id,),
                issue,
                "confirmed target-side correction",
                "revision director derives the minimal correction",
                "preserve all unaffected correct evidence",
            )
        )
    expected = [shot_id for shot_id in available_shot_ids if shot_id in set(shot_ids)]
    if shot_ids != expected:
        raise ProtocolError("issue targets must follow fixed Shot order")
    return EvaluationThink(body, f"{len(issues)} affected target Shots", tuple(issues))


def parse_director_response(
    text: str,
    *,
    state: Literal["initial", "revision"],
    available_shot_ids: tuple[str, ...] = (),
    allow_revision_generate: bool = False,
) -> DirectorResponse:
    """Parse a director response whose Tool block contains only actions."""
    normalized = normalize_text(text)
    match = DIRECTOR_RE.fullmatch(normalized)
    if match is None:
        raise ProtocolError("director response violates the exact tag boundary")
    direct = strict_json_loads(match.group("tool"))
    exact_keys(direct, {"actions"}, "tool_call")
    think_body = normalize_text(match.group("think"))
    if any(tag in think_body for tag in RESERVED_TAGS):
        raise ProtocolError("think body contains a reserved tag")
    tool_call = parse_tool_call({"name": "execute_storyboard", "arguments": direct})
    if state == "initial":
        think = parse_global_plan(think_body)
        validate_initial_tool_call(think, tool_call)
    else:
        if not available_shot_ids:
            raise ProtocolError("revision parsing requires the fixed Shot IDs")
        think = parse_revision_plan(
            think_body,
            available_shot_ids,
        )
        validate_revision_tool_call(
            think,
            tool_call,
            allow_generate=allow_revision_generate,
        )
        # A current reference must resolve against the full fixed parent, not
        # merely match the global shot_01..shot_06 syntax or revision targets.
        for action in tool_call.actions:
            if (action.image_id is not None and action.image_id.startswith("current:")
                    and action.image_id.split(":", 1)[1] not in available_shot_ids):
                raise ProtocolError("revision Action references a missing current image")
    canonical_actions = canonical_json(tool_call.to_dict()["arguments"])
    canonical = (
        f"<think>\n{think.body}\n</think>\n"
        f"<tool_call>{canonical_actions}</tool_call>"
    )
    return DirectorResponse(think, tool_call, canonical)


def parse_evaluation_response(
    text: str,
    *,
    available_shot_ids: tuple[str, ...],
) -> EvaluationResponse:
    """Parse the final critic ledger and compute its controller score."""
    normalized = normalize_text(text)
    match = EVALUATION_RE.fullmatch(normalized)
    if match is None:
        raise ProtocolError(
            "evaluation response must contain exactly one Think block and no answer"
        )
    think_body = normalize_text(match.group("think"))
    if any(tag in think_body for tag in RESERVED_TAGS):
        raise ProtocolError("evaluation Think contains a reserved tag")
    think = parse_evaluation_think(
        think_body,
        available_shot_ids,
    )
    score = issue_score(len(think.issues))
    score_literal = f"{score:.1f}"
    canonical = f"<think>\n{think.body}\n</think>"
    return EvaluationResponse(think, score, score_literal, canonical)
