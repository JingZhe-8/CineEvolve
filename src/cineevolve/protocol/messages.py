from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

from cineevolve.errors import ProtocolError
from .normalize import normalize_text, require_english


@dataclass(frozen=True, slots=True)
class ImageBinding:
    shot_id: str
    path: str
    sha256: str

    @property
    def logical_id(self) -> str:
        return f"current:{self.shot_id}"


@dataclass(frozen=True, slots=True)
class MultimodalInput:
    text: str
    images: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: str
    text: str
    image_paths: tuple[str, ...] = ()


class ImageLike(Protocol):
    shot_id: str
    path: str
    sha256: str


def initial_user_message(user_prompt: str) -> str:
    return f"user_prompt:\n{normalize_text(user_prompt)}"


def _validate_bindings(
    bindings: Iterable[ImageBinding], shot_ids: tuple[str, ...]
) -> tuple[ImageBinding, ...]:
    materialized = tuple(bindings)
    if tuple(binding.shot_id for binding in materialized) != shot_ids:
        raise ProtocolError("current_images must exactly follow fixed Shot order")
    for binding in materialized:
        if not binding.sha256 or len(binding.sha256) != 64:
            raise ProtocolError("every image binding requires a SHA-256")
        if not binding.path:
            raise ProtocolError("every image binding requires a materialized path")
    return materialized


def _image_block(bindings: tuple[ImageBinding, ...]) -> tuple[str, tuple[str, ...]]:
    lines = ["current_images:"]
    paths: list[str] = []
    for binding in bindings:
        lines.extend([binding.logical_id, "<image>"])
        paths.append(binding.path)
    return "\n".join(lines), tuple(paths)


def evaluation_user_message(
    user_prompt: str,
    fixed_global_plan: str,
    bindings: Iterable[ImageBinding],
    shot_ids: tuple[str, ...],
) -> MultimodalInput:
    checked = _validate_bindings(bindings, shot_ids)
    image_text, paths = _image_block(checked)
    text = (
        f"user_prompt:\n{normalize_text(user_prompt)}\n\n"
        f"fixed_global_plan:\n{normalize_text(fixed_global_plan)}\n\n"
        f"{image_text}"
    )
    return MultimodalInput(text, paths)


def revision_user_message(
    user_prompt: str,
    fixed_global_plan: str,
    current_evaluation_think: str,
    bindings: Iterable[ImageBinding],
    shot_ids: tuple[str, ...],
) -> MultimodalInput:
    checked = _validate_bindings(bindings, shot_ids)
    image_text, paths = _image_block(checked)
    text = (
        f"user_prompt:\n{normalize_text(user_prompt)}\n\n"
        f"fixed_global_plan:\n{normalize_text(fixed_global_plan)}\n\n"
        f"current_evaluation_think:\n{normalize_text(current_evaluation_think)}\n\n"
        f"{image_text}"
    )
    return MultimodalInput(text, paths)


def _bindings(images: Iterable[ImageLike]) -> tuple[ImageBinding, ...]:
    return tuple(ImageBinding(item.shot_id, item.path, item.sha256) for item in images)


def build_initial_messages(*, system_prompt: str, user_prompt: str) -> tuple[ModelMessage, ...]:
    return (
        ModelMessage("system", normalize_text(system_prompt)),
        ModelMessage("user", initial_user_message(user_prompt)),
    )


def build_revision_messages(
    *,
    system_prompt: str,
    user_prompt: str,
    fixed_global_plan: str,
    current_evaluation_think: str,
    current_images: Iterable[ImageLike],
) -> tuple[ModelMessage, ...]:
    images = tuple(current_images)
    shot_ids = tuple(item.shot_id for item in images)
    content = revision_user_message(
        user_prompt,
        fixed_global_plan,
        current_evaluation_think,
        _bindings(images),
        shot_ids,
    )
    return (
        ModelMessage("system", normalize_text(system_prompt)),
        ModelMessage("user", content.text, content.images),
    )


def build_evaluation_messages(
    *,
    system_prompt: str,
    user_prompt: str,
    fixed_global_plan: str,
    current_images: Iterable[ImageLike],
) -> tuple[ModelMessage, ...]:
    images = tuple(current_images)
    shot_ids = tuple(item.shot_id for item in images)
    content = evaluation_user_message(
        user_prompt, fixed_global_plan, _bindings(images), shot_ids
    )
    return (
        ModelMessage("system", normalize_text(system_prompt)),
        ModelMessage("user", content.text, content.images),
    )
