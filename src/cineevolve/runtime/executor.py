from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from cineevolve.errors import InfrastructureError, StateError
from cineevolve.protocol.models import Action, ToolCall
from .interfaces import ImageExecutor
from .models import ImageArtifact, VersionRecord


def effective_prompt(prompt: str) -> str:
    """Return the model-authored FLUX prompt without semantic rewriting."""
    return prompt.rstrip()


class StoryboardExecutor:
    def __init__(self, backend: ImageExecutor, *, max_workers: int = 1) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.backend = backend
        self.max_workers = max_workers

    def execute(
        self,
        *,
        tool_call: ToolCall,
        current: VersionRecord | None,
        staging_dir: Path,
        base_seed: int,
        seed_by_shot: dict[str, int] | None = None,
        infrastructure_retries: int = 1,
    ) -> tuple[ImageArtifact, ...]:
        current_by_id = {image.shot_id: image for image in current.images} if current else {}
        candidate_by_id: dict[str, ImageArtifact] = {}
        action_by_id = {action.shot_id: action for action in tool_call.actions}
        shot_ids = tuple(current_by_id) if current else tuple(action_by_id)

        if self.max_workers == 1:
            for index, action in enumerate(tool_call.actions):
                source = self._resolve(action, current_by_id, candidate_by_id)
                candidate_by_id[action.shot_id] = self._execute_action(
                    action=action,
                    source=source,
                    staging_dir=staging_dir,
                    seed=self._seed(action.shot_id, index, base_seed, seed_by_shot),
                    retries=infrastructure_retries,
                )
        else:
            self._execute_parallel(
                actions=tool_call.actions,
                current=current_by_id,
                candidate=candidate_by_id,
                staging_dir=staging_dir,
                base_seed=base_seed,
                seed_by_shot=seed_by_shot,
                retries=infrastructure_retries,
            )

        if current:
            for shot_id, image in current_by_id.items():
                candidate_by_id.setdefault(shot_id, image)
        result = tuple(candidate_by_id[shot_id] for shot_id in shot_ids)
        if tuple(image.shot_id for image in result) != shot_ids:
            raise StateError("candidate storyboard is incomplete or out of order")
        return result

    def _execute_parallel(
        self,
        *,
        actions: tuple[Action, ...],
        current: dict[str, ImageArtifact],
        candidate: dict[str, ImageArtifact],
        staging_dir: Path,
        base_seed: int,
        seed_by_shot: dict[str, int] | None,
        retries: int,
    ) -> None:
        pending = list(enumerate(actions))
        in_flight: dict[Future[ImageArtifact], Action] = {}
        with ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="cineevolve-flux",
        ) as pool:
            while pending or in_flight:
                scheduled = True
                while (
                    scheduled
                    and pending
                    and len(in_flight) < self.max_workers
                ):
                    scheduled = False
                    for pending_index, (action_index, action) in enumerate(pending):
                        if not self._dependency_ready(action, candidate):
                            continue
                        source = self._resolve(action, current, candidate)
                        future = pool.submit(
                            self._execute_action,
                            action=action,
                            source=source,
                            staging_dir=staging_dir,
                            seed=self._seed(action.shot_id, action_index, base_seed, seed_by_shot),
                            retries=retries,
                        )
                        in_flight[future] = action
                        pending.pop(pending_index)
                        scheduled = True
                        break

                if not in_flight:
                    unresolved = ", ".join(
                        action.image_id or action.shot_id for _, action in pending
                    )
                    raise StateError(
                        f"unresolved or cyclic candidate image dependencies: {unresolved}"
                    )

                completed, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for future in completed:
                    action = in_flight.pop(future)
                    candidate[action.shot_id] = future.result()

    @staticmethod
    def _dependency_ready(
        action: Action,
        candidate: dict[str, ImageArtifact],
    ) -> bool:
        if action.image_id is None:
            return True
        namespace, shot_id = action.image_id.split(":", 1)
        return namespace != "candidate" or shot_id in candidate

    @staticmethod
    def _seed(
        shot_id: str,
        action_index: int,
        base_seed: int,
        seed_by_shot: dict[str, int] | None,
    ) -> int:
        if seed_by_shot is None:
            return base_seed + action_index
        if shot_id not in seed_by_shot:
            raise StateError(f"missing deterministic seed for {shot_id}")
        return int(seed_by_shot[shot_id])

    def _execute_action(
        self,
        *,
        action: Action,
        source: ImageArtifact | None,
        staging_dir: Path,
        seed: int,
        retries: int,
    ) -> ImageArtifact:
        return self._execute_with_retry(
            action=action,
            source=source,
            prompt=effective_prompt(action.prompt),
            output=staging_dir / "images" / f"{action.shot_id}.png",
            seed=seed,
            retries=retries,
        )

    @staticmethod
    def _resolve(
        action: Action,
        current: dict[str, ImageArtifact],
        candidate: dict[str, ImageArtifact],
    ) -> ImageArtifact | None:
        if action.image_id is None:
            return None
        namespace, shot_id = action.image_id.split(":", 1)
        mapping = current if namespace == "current" else candidate
        if shot_id not in mapping:
            raise StateError(f"unresolved image identity: {action.image_id}")
        return mapping[shot_id]

    def _execute_with_retry(
        self,
        *,
        action: Action,
        source: ImageArtifact | None,
        prompt: str,
        output: Path,
        seed: int,
        retries: int,
    ) -> ImageArtifact:
        for attempt in range(retries + 1):
            try:
                return self.backend.execute(
                    action=action,
                    resolved_image=source,
                    effective_prompt=prompt,
                    output_path=output,
                    seed=seed,
                )
            except InfrastructureError:
                if attempt == retries:
                    raise
        raise AssertionError("unreachable")
