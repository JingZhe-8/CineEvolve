"""CPU-only behavioral checks; no model server or image generator is contacted."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from cineevolve.errors import ProtocolError, StateError
from cineevolve.prompts import PromptRegistry, runtime_prompt
from cineevolve.protocol.models import RevisionPlan
from cineevolve.protocol.severity_prompts import system_for_score
from cineevolve.runtime.controller import CineEvolveController, ControllerConfig
from cineevolve.runtime.models import ImageArtifact
from cineevolve.runtime.protocol_retry import RefreshProtocolController
from cineevolve.runtime.store import EpisodeStore
from cineevolve.scoring import SEVERITY_SCORE_PROFILE


EXPECTED_RUNTIME_HASHES = {
    "initial": "405144a4738f48fa892ec3ddaa3b1fb7d4c5505c2834caefdb032b5ad8daaf52",
    "revision": "585dcda1300a9b6219c0130db37f4b811a7d09a29f3aef734e92aaba5cc6aafb",
    "evaluation": "221360924bb9cf0a600f611de9d8005a0e830c1d26b8a9176918c319c28a3180",
}


class FakeExecutor:
    def __init__(self):
        self.calls = []

    def execute(self, *, tool_call, current, staging_dir, base_seed, infrastructure_retries):
        self.calls.append({"parent": current.version_id if current else None, "seed": base_seed})
        payload = f"synthetic-image-{base_seed}".encode()
        path = staging_dir / "images" / "shot_01.png"
        path.write_bytes(payload)
        return (ImageArtifact("shot_01", str(path), hashlib.sha256(payload).hexdigest(), 1, 1),)


class ScriptedController(CineEvolveController):
    """Replace only model calls; keep the actual controller and filesystem store."""
    def __init__(self, root, scores, *, attempts=10, no_ops=()):
        self.scores = iter(scores)
        self.initial_calls = 0
        self.revision_parents = []
        self.no_ops = set(no_ops)
        self.fake_executor = FakeExecutor()
        super().__init__(policy=object(), executor=self.fake_executor,
                         store=EpisodeStore(root), prompts=PromptRegistry.for_version("final"),
                         config=ControllerConfig(max_cycles=attempts, score_threshold=5.0,
                             base_seed=9000, require_score_improvement=True,
                             retry_no_op_until_max_cycles=True))

    def _call_initial(self, user_prompt):
        self.initial_calls += 1
        return SimpleNamespace(think=SimpleNamespace(body="fixed global plan"),
                               tool_call=object(), canonical_text="synthetic initial")

    def _call_revision(self, state, attempt_index=1):
        self.revision_parents.append(state.current.version_id)
        think = (RevisionPlan("No changes", ()) if attempt_index in self.no_ops
                 else SimpleNamespace(body="revision"))
        return SimpleNamespace(think=think, tool_call=object(), canonical_text="synthetic revision")

    def _call_evaluation(self, **kwargs):
        return SimpleNamespace(score=next(self.scores), think=SimpleNamespace(body="synthetic audit"),
                               canonical_text="synthetic evaluation")


class PromptContractTests(unittest.TestCase):
    def test_final_compiled_prompts_and_component_hashes(self):
        prompts = PromptRegistry.for_version("final")
        prompts.verify()
        actual = {role: hashlib.sha256(runtime_prompt(prompts, role).encode()).hexdigest()
                  for role in EXPECTED_RUNTIME_HASHES}
        self.assertEqual(actual, EXPECTED_RUNTIME_HASHES)

    def test_final_policy_system_prompts(self):
        prompts = PromptRegistry.default()
        expected = {
            "initial": "405144a4738f48fa892ec3ddaa3b1fb7d4c5505c2834caefdb032b5ad8daaf52",
            "revision": "fed85cca1079b2a73e7229bfdc1f820d19e8366a9f95eb6476655af0f47f00d9",
            "evaluation": "2e9e104fcb8247d29f31d64a788aa116fff62f85d8e10d7a031b64e57ea3c6ea",
        }
        for role, digest in expected.items():
            with self.subTest(role=role):
                text = system_for_score(prompts, role, SEVERITY_SCORE_PROFILE)
                self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), digest)

    def test_component_tamper_is_rejected(self):
        original = PromptRegistry.for_version("final")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "components"
            shutil.copytree(original.root, root)
            component = next(iter(original.manifest()["components"]))
            path = root / component
            path.write_bytes(path.read_bytes() + b"\nchanged")
            with self.assertRaises(StateError):
                PromptRegistry(root, version="final").verify()


class ControllerContractTests(unittest.TestCase):
    def test_ten_attempts_include_initial_not_ten_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = ScriptedController(Path(tmp), [2.0] * 10)
            result = ctl.run(episode_id="story", user_prompt="A person opens a door.")
            self.assertEqual(ctl.initial_calls, 1)
            self.assertEqual(len(ctl.revision_parents), 9)
            self.assertEqual(len(ctl.fake_executor.calls), 10)
            self.assertEqual(len(result.episode.versions), 1)
            self.assertEqual(result.episode.stop_reason, "max_cycles")
            self.assertEqual(result.delivered.version_id, "v0")
            self.assertEqual(len(list((Path(tmp)/"story"/"rejected_attempts").iterdir())), 9)

    def test_score_five_stops_after_initial(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = ScriptedController(Path(tmp), [5.0])
            result = ctl.run(episode_id="story", user_prompt="A person opens a door.")
            self.assertEqual(len(ctl.fake_executor.calls), 1)
            self.assertEqual(ctl.revision_parents, [])
            self.assertEqual(result.episode.stop_reason, "threshold")

    def test_only_strict_improvement_commits_and_rejected_evidence_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctl = ScriptedController(root, [2.0, 1.0, 2.0, 3.0, 5.0])
            result = ctl.run(episode_id="story", user_prompt="A person opens a door.")
            self.assertEqual([v.score for v in result.episode.versions], [2.0, 3.0, 5.0])
            self.assertEqual(ctl.revision_parents, ["v0", "v0", "v0", "v1"])
            self.assertEqual(result.delivered.version_id, "v2")
            self.assertEqual(result.episode.stop_reason, "threshold")
            for attempt, score in (("a01", 1.0), ("a02", 2.0)):
                folder = root / "story" / "rejected_attempts" / attempt
                record = json.loads((folder / "attempt.json").read_text())
                self.assertEqual(record["disposition"], "rejected_non_improving")
                self.assertEqual(record["candidate_score"], score)
                self.assertEqual(record["parent_version_id"], "v0")
                image = record["images"][0]
                self.assertTrue(Path(image["path"]).is_file())
                self.assertEqual(hashlib.sha256(Path(image["path"]).read_bytes()).hexdigest(), image["sha256"])
            self.assertTrue(Path(result.delivered.images[0].path).is_file())

    def test_no_op_consumes_attempt_without_generation_or_budget_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = ScriptedController(Path(tmp), [2.0, 3.0], attempts=3, no_ops={1})
            result = ctl.run(episode_id="story", user_prompt="A person opens a door.")
            self.assertEqual(len(ctl.fake_executor.calls), 2)
            self.assertEqual(len(ctl.revision_parents), 2)
            self.assertEqual(result.episode.stop_reason, "max_cycles")
            record = json.loads((Path(tmp)/"story"/"rejected_attempts"/"a01"/"attempt.json").read_text())
            self.assertEqual(record["disposition"], "rejected_no_op_below_threshold")
            self.assertEqual(result.delivered.score, 3.0)


class ProtocolRecoveryTests(unittest.TestCase):
    def test_parse_failure_is_bounded_to_three_calls_and_preserves_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = RefreshProtocolController.__new__(RefreshProtocolController)
            ctl.refresh_protocol_root = Path(tmp)
            calls = []
            def complete(messages, **kwargs):
                calls.append(kwargs["seed"])
                return "synthetic invalid response"
            ctl._policy_complete_with_infrastructure_retry = complete
            def reject(raw):
                raise ProtocolError("synthetic parser failure")
            with self.assertRaises(ProtocolError):
                ctl._complete_and_parse([], max_tokens=7, parser=reject, seed=9)
            self.assertEqual(calls, [9, 1000012, 2000015])
            receipts = list(Path(tmp).rglob("attempt_*.json"))
            self.assertEqual(len(receipts), 3)
            for receipt in receipts:
                record = json.loads(receipt.read_text())
                self.assertEqual(record["status"], "protocol_failed")
                self.assertEqual(hashlib.sha256(record["response"].encode()).hexdigest(), record["response_sha256"])

    def test_successful_protocol_receipt_is_reused_without_another_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctl = RefreshProtocolController.__new__(RefreshProtocolController)
            ctl.refresh_protocol_root = Path(tmp)
            calls = []
            def complete(messages, **kwargs):
                calls.append(kwargs["seed"])
                return "valid"
            ctl._policy_complete_with_infrastructure_retry = complete
            def parse(raw):
                if raw != "valid":
                    raise ProtocolError("not valid")
                return {"accepted": True}
            for _ in range(2):
                self.assertEqual(ctl._complete_and_parse([], max_tokens=7, parser=parse, seed=9), {"accepted": True})
            self.assertEqual(calls, [9])
            receipt = next(Path(tmp).rglob("attempt_*.json"))
            self.assertEqual(json.loads(receipt.read_text())["status"], "accepted")


if __name__ == "__main__":
    unittest.main()
