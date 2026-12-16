"""Where sessions live on disk and how they move through their lifecycle.

A session has exactly one identity, its id, and one of three forms:

* **recording**: ``<sessions>/<id>/`` while a collector holds its log lock;
* **paused**: the same folder without the lock; it can be resumed;
* **sealed**: ``<sessions>/<id>.zip``, a verified archive. The folder then moves
  to ``<data>/interim/sealed-workdirs/`` so the session is never listed twice.

Derived data sits beside the raw tree: frame tables in
``<data>/interim/frames/<id>/`` and reviews in ``<data>/annotations/<id>/``,
where ``<data>`` is the parent of ``raw/`` when the sessions folder is
``<data>/raw/sessions``. Paths never depend on the working directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..protocol.model import CollectionProtocol
from .events import ARTIFACT_SCHEMA_VERSION, LOG_NAME, PROTOCOL_NAME
from .log import LogLockedError, LogWriter, is_locked, read_log
from .plan import PlannedTrial
from .state import SessionState, apply, replay

SESSION_ID = re.compile(r"^\d{8}T\d{6}\d{6}Z(?:-\d+)?$")


@dataclass(frozen=True)
class DataPaths:
    """Paths derived from the sessions folder.

    Attributes:
        sessions: Folder holding session folders and sealed archives.
    """

    sessions: Path

    @property
    def data_root(self) -> Path:
        """``<data>`` for ``<data>/raw/sessions``; otherwise the sessions parent."""
        sessions = self.sessions.resolve()
        if sessions.parent.name == "raw":
            return sessions.parent.parent
        return sessions.parent

    @property
    def annotations(self) -> Path:
        """Folder of reviews, one subfolder per session id."""
        return self.data_root / "annotations"

    @property
    def interim(self) -> Path:
        """Folder of derived, reproducible data."""
        return self.data_root / "interim"

    def frames(self, session_id: str) -> Path:
        """Frame tables of one session."""
        return self.interim / "frames" / session_id

    @property
    def trash(self) -> Path:
        """Discarded empty sessions."""
        return self.interim / "trash"

    @property
    def sealed_workdirs(self) -> Path:
        """Working folders of sessions that were sealed."""
        return self.interim / "sealed-workdirs"

    def folder(self, session_id: str) -> Path:
        """Working folder of a session."""
        return self.sessions / session_id

    def archive(self, session_id: str) -> Path:
        """Sealed archive of a session."""
        return self.sessions / f"{session_id}.zip"


@dataclass(frozen=True)
class SessionMetadata:
    """Who and where, entered when a session is created."""

    participant_id: str
    operator: str = ""
    location: str = ""
    notes: str = ""


def new_session_id(now: datetime | None = None) -> str:
    """Return a session id from the UTC time, e.g. ``20261130T081341697271Z``."""
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%fZ")


def write_json_atomic(path: Path, value: Any) -> None:
    """Write JSON through a unique temporary file, ``fsync`` and rename."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(
                json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def create_session(
    sessions_dir: Path,
    *,
    protocol: CollectionProtocol,
    plan: Sequence[PlannedTrial],
    metadata: SessionMetadata,
    environment: Mapping[str, Any],
    mode: str = "guided",
    video: Mapping[str, Any] | None = None,
    protocol_path: str | None = None,
    app: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    clock_ns: Callable[[], int] = time.monotonic_ns,
) -> tuple[Path, LogWriter, SessionState]:
    """Create a session folder with its first two events.

    Args:
        sessions_dir: Folder for session folders.
        protocol: Protocol the plan came from; saved as ``protocol.json``.
        plan: Initial trial plan.
        metadata: Participant and operator details.
        environment: Radio and host description; ``receiver_ids`` (MAC to
            receiver id) is required.
        mode: ``guided`` or ``continuous``.
        video: Camera configuration, or None without a camera.
        protocol_path: File the protocol was loaded from, for provenance.
        app: Collector version information.
        session_id: Id to use instead of the current time (tests).
        clock_ns: Monotonic clock.

    Returns:
        The session folder, its open (locked) log writer and the state.

    Raises:
        ValueError: The participant id, plan or receiver map is missing.
    """
    if not metadata.participant_id.strip():
        raise ValueError("enter a participant id")
    if not plan:
        raise ValueError("the plan has no trials")
    receivers = environment.get("receiver_ids")
    if not isinstance(receivers, Mapping) or not receivers:
        raise ValueError("the environment must map receiver MACs to receiver ids")
    sessions_dir = Path(sessions_dir)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    base = session_id or new_session_id()
    root = None
    for suffix in range(100):
        candidate = sessions_dir / (base if suffix == 0 else f"{base}-{suffix}")
        if candidate.with_suffix(".zip").exists():
            continue
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        root = candidate
        break
    if root is None:
        raise RuntimeError("could not create a unique session folder")
    write_json_atomic(root / PROTOCOL_NAME, protocol.source)
    writer = LogWriter.create(root / LOG_NAME, clock_ns=clock_ns)
    state = SessionState()
    try:
        for event_type, payload in (
            (
                "session_created",
                {
                    "session_id": root.name,
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "mode": mode,
                    "participant_id": metadata.participant_id.strip(),
                    "operator": metadata.operator.strip(),
                    "location": metadata.location.strip(),
                    "notes": metadata.notes.strip(),
                    "environment": dict(environment),
                    "video": dict(video) if video is not None else None,
                    "protocol": {
                        "protocol_id": protocol.protocol_id,
                        "title": protocol.title,
                        "source_hash": protocol.source_hash,
                        "path": protocol_path,
                        "defaults": {
                            "countdown_seconds": protocol.defaults.countdown_seconds,
                            "action_seconds": protocol.defaults.action_seconds,
                            "recovery_seconds": protocol.defaults.recovery_seconds,
                        },
                    },
                    "app": dict(app or {}),
                },
            ),
            (
                "plan_set",
                {
                    "version": 1,
                    "trials": [trial.to_dict() for trial in plan],
                    "reason": "initial plan",
                },
            ),
        ):
            state = apply(state, writer.append(event_type, payload))
    except BaseException:
        writer.close()
        raise
    return root, writer, state


def open_session(root: Path) -> tuple[LogWriter, SessionState]:
    """Lock a paused session folder to continue recording it.

    Raises:
        LogLockedError: Another collector has it open.
        LogError: The log is corrupt.
        StateError: The log contains an impossible sequence of events.
    """
    writer = LogWriter.open(Path(root) / LOG_NAME)
    try:
        state = replay(writer.events)
    except BaseException:
        writer.close()
        raise
    return writer, state


def session_state(root: Path) -> SessionState:
    """Replay a session folder's log without locking it."""
    return replay(read_log(Path(root) / LOG_NAME).events)


def is_recording(root: Path) -> bool:
    """Whether a collector currently holds the session folder."""
    return is_locked(Path(root) / LOG_NAME)


def discard(paths: DataPaths, session_id: str) -> Path:
    """Move a paused session without attempts to the trash.

    Returns:
        Where the folder went.

    Raises:
        ValueError: The session is recording or has attempts.
    """
    root = paths.folder(session_id)
    try:
        writer, state = open_session(root)
    except LogLockedError as exc:
        raise ValueError("the session is being recorded") from exc
    try:
        if state.attempts:
            raise ValueError("only a session without attempts can be discarded")
        paths.trash.mkdir(parents=True, exist_ok=True)
        target = paths.trash / f"{session_id}-{new_session_id()}"
        shutil.move(str(root), target)
    finally:
        writer.close()
    return target
