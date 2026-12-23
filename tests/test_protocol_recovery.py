"""Exercise refresh retries with model text and the production director parser."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from cineevolve.errors import ProtocolError
from cineevolve.prompts import PromptRegistry
from cineevolve.protocol.parser import parse_director_response
from cineevolve.runtime.controller import ControllerConfig
from cineevolve.runtime.interfaces import PolicyClient
from cineevolve.runtime.models import ImageArtifact
from cineevolve.runtime.protocol_retry import RefreshProtocolController
from cineevolve.runtime.store import EpisodeStore


PLAN = """<think>
Story: Use 3 Shots. A courier delivers a letter.
Shots:
- shot_01: A courier arrives.
- shot_02: The courier hands over a letter.
- shot_03: The recipient opens it.
</think>
"""
REFERENCE = "generate_image_with_reference"
EDIT = "edit_image"


def initial_response(**overrides):
    actions = [
        {"shot_id": "shot_01", "name": "generate_image",
         "arguments": {"prompt": "A courier at the door."}},
        {"shot_id": "shot_02", "name": REFERENCE,
         "arguments": {"reference_image_id": "candidate:shot_01", "prompt": "A handoff."}},
        {"shot_id": "shot_03", "name": EDIT,
         "arguments": {"source_image_id": "candidate:shot_02", "prompt": "Open the letter."}},
    ]
    actions[1].update(overrides)
    tool = json.dumps({"actions": actions}, separators=(",", ":"))
    return f"{PLAN}<tool_call>{tool}</tool_call>"


class DirectorRecoveryTests(unittest.TestCase):
    def controller(self, *responses):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        policy = Mock(spec=PolicyClient)
        policy.complete.side_effect = responses
        ctl = RefreshProtocolController(
            policy=policy, executor=Mock(), store=EpisodeStore(root),
            prompts=PromptRegistry.for_version("final"), config=ControllerConfig(base_seed=9),
        )
        ctl.refresh_protocol_root = root / "protocol"
        return ctl

    def receipts(self, ctl):
        paths = sorted(ctl.refresh_protocol_root.rglob("attempt_*.json"))
        return [json.loads(path.read_text(encoding="utf-8")) for path in paths]

    def test_invalid_first_response_retries_and_accepts_valid_actions(self):
        for raw in (
            initial_response().replace("A courier arrives.", "A courier sees <image>."),
            initial_response(shot_id=2),
            initial_response(shot_id="\ud800"),
            initial_response(arguments={"reference_image_id": None, "prompt": "A handoff."}),
            initial_response(name=EDIT, arguments={"source_image_id": None, "prompt": "A handoff."}),
            initial_response(arguments={"reference_image_id": "candidate:shot_01", "prompt": "\ud800"}),
            PLAN + '<tool_call>{"\\ud800":1,"\\ud800":2}</tool_call>',
        ):
            with self.subTest(raw=raw):
                valid = initial_response()
                ctl = self.controller(raw, valid)
                result = ctl._call_initial("A courier delivers a letter.")
                self.assertEqual(result.canonical_text, valid)
                calls = ctl.policy.complete.call_args_list
                self.assertEqual([c.kwargs["seed"] for c in calls], [9, 1000012])
                self.assertEqual(calls[0].kwargs["messages"], calls[1].kwargs["messages"])
                records = self.receipts(ctl)
                self.assertEqual([r["status"] for r in records], ["protocol_failed", "accepted"])
                self.assertEqual([r["response"] for r in records], [raw, valid])

    def test_critic_placeholder_retries_without_changing_image_bindings(self):
        invalid = "<think>\nIssues:\n- shot_01: The sign reads <image>.\nSeverity:\n- shot_01: minor\n</think>"
        valid = invalid.replace("<image>", "the wrong name")
        ctl = self.controller(invalid, valid)
        images = tuple(ImageArtifact(f"shot_{n:02d}", f"{n}.png", "a" * 64, 1, 1)
                       for n in (1, 2, 3))
        result = ctl._call_evaluation(user_prompt="A courier delivers a letter.",
                                      fixed_global_plan=PLAN, images=images)
        self.assertEqual(result.canonical_text, valid)
        self.assertEqual([r["status"] for r in self.receipts(ctl)], ["protocol_failed", "accepted"])
        first, retry = ctl.policy.complete.call_args_list
        self.assertEqual(first.kwargs["messages"], retry.kwargs["messages"])
        user = retry.kwargs["messages"][-1]
        self.assertEqual(user.text.count("<image>"), len(images))
        self.assertEqual(user.image_paths, tuple(image.path for image in images))

    def test_three_invalid_responses_exhaust_retries_and_raise_last_error(self):
        ctl = self.controller(
            initial_response(shot_id=[]),
            initial_response(shot_id=None),
            initial_response(arguments={"reference_image_id": None, "prompt": "A handoff."}),
            initial_response(),
        )
        with self.assertRaises(ProtocolError) as caught:
            ctl._call_initial("A courier delivers a letter.")
        self.assertEqual(ctl.policy.complete.call_count, 3)
        records = self.receipts(ctl)
        self.assertEqual([r["seed"] for r in records], [9, 1000012, 2000015])
        self.assertEqual([r["status"] for r in records], ["protocol_failed"] * 3)
        self.assertEqual(records[-1]["error"], str(caught.exception))

    def test_invalid_action_fields_are_protocol_errors(self):
        for value in (None, 2, 2.5, False, [], {}, "", "shot_07"):
            with self.subTest(shot_id=value), self.assertRaises(ProtocolError):
                parse_director_response(initial_response(shot_id=value), state="initial")
        for name, key in ((REFERENCE, "reference_image_id"), (EDIT, "source_image_id")):
            invalid_fields = [{}, {key: None}, {key: 1}, {key: True}, {key: []},
                              {key: {}}, {key: ""}, {key: "shot_01"}]
            for fields in invalid_fields:
                with self.subTest(name=name, fields=fields), self.assertRaises(ProtocolError):
                    raw = initial_response(name=name, arguments={**fields, "prompt": "A handoff."})
                    parse_director_response(raw, state="initial")
        for overrides in ({"name": []}, {"arguments": []},
                          {"name": "generate_image", "arguments": {"prompt": {}}},
                          {"name": "generate_image", "arguments": {"prompt": None}}):
            with self.subTest(overrides=overrides), self.assertRaises(ProtocolError):
                parse_director_response(initial_response(**overrides), state="initial")

    def test_excessive_json_nesting_is_a_protocol_error(self):
        nested = "[" * 4000 + "]" * 4000
        raw = PLAN + '<tool_call>{"actions":' + nested + "}</tool_call>"
        with self.assertRaises(ProtocolError):
            parse_director_response(raw, state="initial")

    def test_unexpected_parser_errors_do_not_trigger_protocol_retries(self):
        ctl = self.controller(initial_response())
        parser = Mock(side_effect=TypeError("parser bug"))
        with self.assertRaisesRegex(TypeError, "parser bug"):
            ctl._complete_and_parse([], max_tokens=512, parser=parser)
        self.assertEqual(ctl.policy.complete.call_count, 1)
