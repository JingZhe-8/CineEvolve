from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from cineevolve.constants import DEFAULT_MAX_CYCLES, DEFAULT_SCORE_THRESHOLD
from cineevolve.errors import InfrastructureError, ProtocolError
from cineevolve.prompts import PromptRegistry, runtime_prompt
from cineevolve.protocol.messages import (
    ModelMessage,
    build_evaluation_messages,
    build_initial_messages,
    build_revision_messages,
)
from cineevolve.protocol.models import DirectorResponse, EvaluationResponse, RevisionPlan
from cineevolve.protocol.normalize import require_english
from cineevolve.protocol.parser import parse_director_response
from cineevolve.protocol.severity_prompts import system_for_score
from cineevolve.scoring import SEVERITY_SCORE_PROFILE, parse_scored_evaluation
from .executor import StoryboardExecutor
from .interfaces import PolicyClient
from .models import EpisodeState, VersionRecord
from .store import EpisodeStore


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    """The CLI sets base_seed directly or derives it from the story ID and seed key."""

    max_cycles: int = DEFAULT_MAX_CYCLES
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    director_max_tokens: int = 2048
    revision_max_tokens: int | None = 1024
    evaluator_max_tokens: int = 1024
    base_seed: int = 0
    protocol_retries: int = 0
    infrastructure_retries: int = 1
    require_score_improvement: bool = True
    retry_no_op_until_max_cycles: bool = True
    score_profile: str = SEVERITY_SCORE_PROFILE


@dataclass(frozen=True, slots=True)
class RunResult:
    episode: EpisodeState
    delivered: VersionRecord


class CineEvolveController:
    def __init__(
        self,
        *,
        policy: PolicyClient,
        executor: StoryboardExecutor,
        store: EpisodeStore,
        prompts: PromptRegistry,
        config: ControllerConfig | None = None,
        revision_policy: PolicyClient | None = None,
        evaluation_policy: PolicyClient | None = None,
    ) -> None:
        self.policy = policy
        self.revision_policy = revision_policy or policy
        self.evaluation_policy = evaluation_policy or policy
        self.executor = executor
        self.store = store
        self.prompts = prompts
        self.config = config if config is not None else ControllerConfig()

    def run(self, *, episode_id: str, user_prompt: str) -> RunResult:
        state = EpisodeState(
            episode_id=episode_id,
            user_prompt=require_english(user_prompt, "user_prompt"),
        )
        if not state.user_prompt:
            raise ValueError("user_prompt cannot be empty")
        for cycle in range(self.config.max_cycles):
            if cycle == 0:
                director = self._call_initial(state.user_prompt)
                global_plan = director.think.body
                current = None
            else:
                assert state.current is not None
                director = self._call_revision(state, attempt_index=cycle)
                if isinstance(director.think, RevisionPlan) and director.think.no_op:
                    if self.config.retry_no_op_until_max_cycles:
                        self.store.record_rejected_attempt(
                            state,
                            f"a{cycle:02d}",
                            {
                                "attempt_id": f"a{cycle:02d}",
                                "parent_version_id": state.current.version_id,
                                "disposition": "rejected_no_op_below_threshold",
                                "director_response": director.canonical_text,
                                "parent_score": state.current.score,
                            },
                        )
                        continue
                    state.stop_reason = "no_op"
                    self.store.save_state(state)
                    break
                global_plan = state.versions[0].global_plan
                current = state.current
            version_id = f"v{len(state.versions)}"
            attempt_id = f"a{cycle:02d}"
            staging = self.store.begin(
                state,
                attempt_id if self.config.require_score_improvement else version_id,
            )
            try:
                images = self.executor.execute(
                    tool_call=director.tool_call,
                    current=current,
                    staging_dir=staging,
                    base_seed=self.config.base_seed + cycle * 100,
                    infrastructure_retries=self.config.infrastructure_retries,
                )
                evaluation = self._call_evaluation(
                    user_prompt=state.user_prompt,
                    fixed_global_plan=global_plan,
                    images=images,
                    attempt_index=cycle,
                )
                if (
                    self.config.require_score_improvement
                    and current is not None
                    and evaluation.score <= current.score
                ):
                    rejected_dir = self.store.rejected_attempt_dir(
                        state.episode_id, attempt_id
                    )
                    rejected_images = tuple(
                        replace(
                            image,
                            path=str(rejected_dir / "images" / Path(image.path).name),
                        )
                        if Path(image.path).is_relative_to(staging)
                        else image
                        for image in images
                    )
                    self.store.record_rejected_attempt(
                        state,
                        attempt_id,
                        {
                            "attempt_id": attempt_id,
                            "parent_version_id": current.version_id,
                            "disposition": "rejected_non_improving",
                            "parent_score": current.score,
                            "candidate_score": evaluation.score,
                            "director_response": director.canonical_text,
                            "evaluation_response": evaluation.canonical_text,
                            "evaluation_think": evaluation.think.body,
                            "images": [image.to_dict() for image in rejected_images],
                        },
                        staging,
                    )
                    continue
                final_dir = self.store.version_dir(state.episode_id, version_id)
                committed_images = tuple(
                    replace(
                        image,
                        path=str(final_dir / "images" / Path(image.path).name),
                    )
                    if Path(image.path).is_relative_to(staging)
                    else image
                    for image in images
                )
                record = VersionRecord(
                    version_id=version_id,
                    parent_version_id=current.version_id if current else None,
                    director_state="initial" if current is None else "revision",
                    director_response=director.canonical_text,
                    global_plan=global_plan,
                    images=committed_images,
                    evaluation_response=evaluation.canonical_text,
                    evaluation_think=evaluation.think.body,
                    score=evaluation.score,
                )
                if self.config.require_score_improvement:
                    self.store.prepare_accepted_attempt(
                        staging,
                        {
                            "attempt_id": attempt_id,
                            "parent_version_id": current.version_id if current else None,
                            "disposition": "accepted_initial"
                            if current is None
                            else "accepted_improvement",
                            "parent_score": current.score if current else None,
                            "candidate_score": evaluation.score,
                            "accepted_version_id": version_id,
                        },
                    )
                self.store.commit(state, record, staging)
            except Exception:
                self.store.abort(staging)
                raise
            if evaluation.score >= self.config.score_threshold:
                state.stop_reason = "threshold"
                self.store.save_state(state)
                break
        else:
            state.stop_reason = "max_cycles"
            self.store.save_state(state)
        assert state.best is not None
        return RunResult(state, state.best)

    def _complete_and_parse(
        self,
        messages: Sequence[ModelMessage],
        *,
        max_tokens: int,
        parser,
        policy: PolicyClient | None = None,
        seed: int | None = None,
    ):
        raw = self._policy_complete_with_infrastructure_retry(
            messages, max_tokens=max_tokens, policy=policy, seed=seed
        )
        return parser(raw)

    def _policy_complete_with_infrastructure_retry(
        self,
        messages: Sequence[ModelMessage],
        *,
        max_tokens: int,
        policy: PolicyClient | None = None,
        seed: int | None = None,
    ) -> str:
        selected_policy = policy or self.policy
        for attempt in range(self.config.infrastructure_retries + 1):
            try:
                return selected_policy.complete(
                    messages=messages, max_tokens=max_tokens, seed=seed
                )
            except InfrastructureError:
                if attempt == self.config.infrastructure_retries:
                    raise
        raise AssertionError("unreachable")

    def _call_initial(self, user_prompt: str) -> DirectorResponse:
        messages = build_initial_messages(
            system_prompt=runtime_prompt(self.prompts, "initial"), user_prompt=user_prompt
        )

        def parse_initial(raw: str) -> DirectorResponse:
            return parse_director_response(raw, state="initial")

        return self._complete_and_parse(
            messages,
            max_tokens=self.config.director_max_tokens,
            parser=parse_initial,
            seed=self.config.base_seed,
        )

    def _call_revision(self, state: EpisodeState, attempt_index: int = 1) -> DirectorResponse:
        current = state.current
        assert current is not None
        messages = build_revision_messages(
            system_prompt=system_for_score(self.prompts, "revision", self.config.score_profile),
            user_prompt=state.user_prompt,
            fixed_global_plan=state.versions[0].global_plan,
            current_evaluation_think=current.evaluation_think,
            current_images=current.images,
        )
        def parse_revision(raw: str) -> DirectorResponse:
            parsed = parse_director_response(
                raw, state="revision", available_shot_ids=current.shot_ids
            )
            critic = parse_scored_evaluation(
                current.evaluation_response, current.shot_ids, self.config.score_profile
            ).think
            allowed_targets = {issue.scope[0] for issue in critic.issues}
            selected_targets = {
                action.shot_id for action in parsed.tool_call.actions
            }
            if not selected_targets.issubset(allowed_targets):
                raise ProtocolError(
                    "revision Action is outside critic-reported target scopes"
                )
            return parsed

        return self._complete_and_parse(
            messages,
            max_tokens=(
                self.config.revision_max_tokens or self.config.director_max_tokens
            ),
            parser=parse_revision,
            policy=self.revision_policy,
            seed=self.config.base_seed + attempt_index * 100 + 1,
        )

    def _call_evaluation(
        self,
        *,
        user_prompt: str,
        fixed_global_plan: str,
        images,
        attempt_index: int = 0,
    ) -> EvaluationResponse:
        messages = build_evaluation_messages(
            system_prompt=system_for_score(self.prompts, "evaluation", self.config.score_profile),
            user_prompt=user_prompt,
            fixed_global_plan=fixed_global_plan,
            current_images=images,
        )
        shot_ids = tuple(image.shot_id for image in images)
        def parse_evaluation(raw: str) -> EvaluationResponse:
            return parse_scored_evaluation(raw, shot_ids, self.config.score_profile)

        return self._complete_and_parse(
            messages,
            max_tokens=self.config.evaluator_max_tokens,
            parser=parse_evaluation,
            policy=self.evaluation_policy,
            seed=self.config.base_seed + attempt_index * 100 + 2,
        )
