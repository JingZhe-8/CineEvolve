"""Exercise the public controller with scripted model responses and no services."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from cineevolve.errors import ProtocolError
from cineevolve.inference import cli
from cineevolve.prompts import PromptRegistry
from cineevolve.runtime import CineEvolveController, ControllerConfig, ImageArtifact
from cineevolve.runtime.executor import StoryboardExecutor
from cineevolve.runtime.store import EpisodeStore
from cineevolve.scoring import parse_scored_evaluation


ROOT = Path(__file__).resolve().parents[1]
SHOTS = ("shot_01", "shot_02", "shot_03")
STORY = "A traveler finds a key and opens a door."
ISSUE = "- shot_02: The traveler holds the key in the wrong hand."


def test_controller_defaults_match_release_and_resolved_cli(tmp_path):
    profile = json.loads((ROOT / "configs/inference/final.json").read_text(encoding="utf-8"))
    assert asdict(ControllerConfig()) == profile["controller"]
    assert cli.controller_config(0) == ControllerConfig()
    assert cli.controller_config(17, 2) == ControllerConfig(base_seed=17, max_cycles=2)

    story = tmp_path / "story.txt"
    story.write_text(STORY, encoding="utf-8")
    args = cli.parser().parse_args([
        "--story-file", str(story), "--output", str(tmp_path / "output"), "--check",
    ])
    resolved = cli.run(args)["configuration"]
    assert resolved["controller"] == asdict(ControllerConfig(base_seed=resolved["base_seed"]))


def test_default_scoring_requires_and_preserves_severity():
    plain = f"<think>\nIssues:\n{ISSUE}\n</think>"
    graded = f"<think>\nIssues:\n{ISSUE}\nSeverity:\n- shot_02: moderate\n</think>"
    parsed = parse_scored_evaluation(graded, SHOTS)
    assert parsed.score == 5 - 2 / len(SHOTS)
    assert parsed.canonical_text == graded
    assert "Severity:\n- shot_02: moderate" in parsed.think.body
    with pytest.raises(ProtocolError):
        parse_scored_evaluation(plain, SHOTS)
    with pytest.raises(ValueError, match="unknown evaluation score profile"):
        parse_scored_evaluation(plain, SHOTS, "unknown")


def director_response(plan, actions):
    call = json.dumps({"actions": actions})
    return f"<think>\n{plan}\n</think>\n<tool_call>{call}</tool_call>"


def render(*, action, output_path, seed, **kwargs):
    payload = f"{action.shot_id}-{seed}".encode()
    output_path.write_bytes(payload)
    return ImageArtifact(action.shot_id, str(output_path), hashlib.sha256(payload).hexdigest(), 1, 1)


@pytest.mark.parametrize(("profile", "initial_score"), [
    ("default", 5 - 1 / 3),
    ("linear", 5 - 4 / 3),
    ("unweighted", 4.5),
])
def test_controller_scores_and_revises_with_each_profile(tmp_path, profile, initial_score):
    initial = director_response(
        f"Story: Use 3 Shots. {STORY}\nShots:\n"
        "- shot_01: A traveler approaches a door.\n"
        "- shot_02: The traveler picks up a key.\n"
        "- shot_03: The traveler opens the door.",
        [{"shot_id": shot, "name": "generate_image", "arguments": {"prompt": STORY}}
         for shot in SHOTS],
    )
    revision = director_response(
        "Revision: Fix the hand.\nShots:\n- shot_02: Move the key to the left hand.",
        [{"shot_id": "shot_02", "name": "edit_image",
          "arguments": {"source_image_id": "current:shot_02", "prompt": "Use the left hand."}}],
    )
    no_op = director_response("Revision: none", [])
    feedback = f"Issues:\n{ISSUE}"
    clean = "Issues:\n- none"
    options = {}
    if profile == "default":
        feedback += "\nSeverity:\n- shot_02: minor"
        clean += "\nSeverity:\n- none"
    else:
        options["config"] = ControllerConfig(score_profile=profile)

    policy = Mock()
    critique = f"<think>\n{feedback}\n</think>"
    policy.complete.side_effect = [
        initial, critique, no_op, revision, critique, revision, f"<think>\n{clean}\n</think>",
    ]
    controller = CineEvolveController(
        policy=policy, executor=StoryboardExecutor(Mock(execute=render)),
        store=EpisodeStore(tmp_path), prompts=PromptRegistry.default(), **options,
    )
    assert controller.config == ControllerConfig(score_profile=profile)
    result = controller.run(episode_id="key", user_prompt=STORY)
    assert [version.score for version in result.episode.versions] == [initial_score, 5.0]
    assert result.episode.stop_reason == "threshold"
    assert result.delivered.version_id == "v1"
    calls = policy.complete.call_args_list
    assert [call.kwargs["max_tokens"] for call in calls] == [2048] + [1024] * 6
    assert feedback in calls[2].kwargs["messages"][1].text
    assert [call.kwargs["seed"] for call in calls] == [0, 2, 101, 201, 202, 301, 302]
