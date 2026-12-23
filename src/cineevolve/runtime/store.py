from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from cineevolve.errors import StateError
from .models import EpisodeState, VersionRecord


class EpisodeStore:
    """Filesystem store with a staging area and atomic version commit."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def episode_dir(self, episode_id: str) -> Path:
        return self.root / episode_id

    def begin(self, state: EpisodeState, version_id: str) -> Path:
        episode_dir = self.episode_dir(state.episode_id)
        episode_dir.mkdir(parents=True, exist_ok=True)
        staging = episode_dir / ".staging" / version_id
        if staging.exists():
            shutil.rmtree(staging)
        (staging / "images").mkdir(parents=True)
        return staging

    def version_dir(self, episode_id: str, version_id: str) -> Path:
        return self.episode_dir(episode_id) / "versions" / version_id

    def rejected_attempt_dir(self, episode_id: str, attempt_id: str) -> Path:
        return self.episode_dir(episode_id) / "rejected_attempts" / attempt_id

    def abort(self, staging: Path) -> None:
        if staging.exists():
            shutil.rmtree(staging)

    def commit(self, state: EpisodeState, record: VersionRecord, staging: Path) -> None:
        if state.current is not None and record.parent_version_id != state.current.version_id:
            raise StateError("a candidate must commit against the time-latest version")
        target = self.version_dir(state.episode_id, record.version_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise StateError(f"version already exists: {record.version_id}")
        self._write_json(staging / "version.json", record.to_dict())
        os.replace(staging, target)
        state.versions.append(record)
        self.save_state(state)

    def prepare_accepted_attempt(
        self,
        staging: Path,
        payload: object,
    ) -> None:
        target = staging / "attempt.json"
        if target.exists():
            raise StateError(f"attempt record already exists: {target}")
        self._write_json(target, payload)

    def record_rejected_attempt(
        self,
        state: EpisodeState,
        attempt_id: str,
        payload: object,
        staging: Path | None = None,
    ) -> Path:
        target = self.rejected_attempt_dir(state.episode_id, attempt_id)
        if target.exists():
            raise StateError(f"attempt already exists: {attempt_id}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if staging is None:
            staging = self.episode_dir(state.episode_id) / ".staging" / attempt_id
            if staging.exists():
                raise StateError(f"staging attempt already exists: {attempt_id}")
            staging.mkdir(parents=True)
        self._write_json(staging / "attempt.json", payload)
        os.replace(staging, target)
        self.save_state(state)
        return target

    def save_state(self, state: EpisodeState) -> None:
        episode_dir = self.episode_dir(state.episode_id)
        episode_dir.mkdir(parents=True, exist_ok=True)
        self._write_json_atomic(episode_dir / "episode.json", state.to_dict())

    @staticmethod
    def _write_json(path: Path, payload: object) -> None:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def _write_json_atomic(cls, path: Path, payload: object) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            cls._write_json(tmp_path, payload)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
