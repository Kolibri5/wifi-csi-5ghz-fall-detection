"""List sessions, one entry per session id, and seal finished ones.

The library reads only session logs, so listing is fast and never converts
journals. A folder and an archive with the same id are one session: when the
archive was sealed from exactly that folder (equal source fingerprints) the
folder is a leftover; otherwise the session needs attention.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from .. import _radio_native as native
from .events import LOG_NAME
from .layout import SESSION_ID, DataPaths
from .log import LogLockedError, LogWriter
from .reader import RecordedSession, open_recorded
from .state import replay

FORMS = ("recording", "paused", "sealed", "legacy", "conflict", "unreadable")


@dataclass(frozen=True)
class SessionEntry:
    """One session in the library.

    Attributes:
        session_id: Session id.
        path: Folder or archive to open.
        form: One of :data:`FORMS`.
        participant_id: Participant, if readable.
        operator: Operator, if readable.
        created_utc: When the session was created.
        mode: ``guided`` or ``continuous``.
        planned: Trials in the current plan.
        resolved: Trials accepted or skipped.
        accepted: Accepted attempts.
        accepted_falls: Accepted attempts whose label names a fall.
        attempts: All attempts.
        complete: Every planned trial is resolved.
        torn: The collector crashed and the session was not resumed since.
        leftover: Working folder of a sealed session that can be removed.
        detail: Why the session needs attention or cannot be read.
    """

    session_id: str
    path: Path
    form: str
    participant_id: str = ""
    operator: str = ""
    created_utc: str = ""
    mode: str = ""
    planned: int = 0
    resolved: int = 0
    accepted: int = 0
    accepted_falls: int = 0
    attempts: int = 0
    complete: bool = False
    torn: bool = False
    leftover: Path | None = None
    detail: str = ""

    @property
    def resumable(self) -> bool:
        """Whether the collector can continue the session."""
        return self.form == "paused"

    @property
    def reviewable(self) -> bool:
        """Whether the session viewer can open the session."""
        return self.form in ("paused", "sealed")


def is_fall(label: str) -> bool:
    """Whether an activity label names a fall (``*_fall`` but not ``non_fall``)."""
    return label.endswith("fall") and label != "non_fall"


def _entry(session: RecordedSession, path: Path, form: str) -> SessionEntry:
    state = session.state
    accepted = [a for a in state.attempts if a.decision == "accepted"]
    created = state.created
    return SessionEntry(
        session_id=state.session_id,
        path=path,
        form=form,
        participant_id=str(created.get("participant_id", "")),
        operator=str(created.get("operator", "")),
        created_utc=session.events[0].utc if session.events else "",
        mode=state.mode,
        planned=len(state.plan),
        resolved=len(state.resolved),
        accepted=len(accepted),
        accepted_falls=sum(is_fall(a.scenario.activity_label) for a in accepted),
        attempts=len(state.attempts),
        complete=state.complete,
        torn=session.torn,
    )


def read_entry(path: Path) -> SessionEntry:
    """Describe one folder or archive."""
    name = path.name.removesuffix(".zip")
    try:
        session = open_recorded(path)
    except Exception as exc:  # noqa: BLE001 - shown in the library, never raised
        legacy = (path / "session.json").is_file() if path.is_dir() else False
        if path.is_file():
            try:
                legacy = "session.json" in native.storage_files(str(path))
            except native.StorageError:
                legacy = False
        return SessionEntry(
            name,
            path,
            "legacy" if legacy else "unreadable",
            detail="schema-2 session; convert it to open it" if legacy else str(exc),
        )
    if path.is_file():
        form = "sealed"
    else:
        form = "recording" if session.recording else "paused"
    return _entry(session, path, form)


def scan(paths: DataPaths) -> list[SessionEntry]:
    """List every session in the sessions folder, newest first."""
    root = paths.sessions
    if not root.is_dir():
        return []
    folders: dict[str, Path] = {}
    archives: dict[str, Path] = {}
    for child in root.iterdir():
        if child.is_dir() and SESSION_ID.match(child.name):
            if (child / LOG_NAME).is_file() or (child / "session.json").is_file():
                folders[child.name] = child
        elif child.suffix == ".zip" and SESSION_ID.match(child.stem):
            archives[child.stem] = child
    entries = []
    for session_id in sorted(set(folders) | set(archives), reverse=True):
        folder, archive = folders.get(session_id), archives.get(session_id)
        if folder is not None and archive is not None:
            entry = read_entry(archive)
            if _same_source(folder, archive):
                entry = replace(entry, leftover=folder)
            else:
                entry = replace(
                    entry,
                    form="conflict",
                    path=folder,
                    detail="the folder holds data that is not in the sealed archive",
                )
            entries.append(entry)
        else:
            entries.append(read_entry(archive or folder))
    return entries


def _same_source(folder: Path, archive: Path) -> bool:
    try:
        return native.storage_source_fingerprint(
            str(folder)
        ) == native.storage_source_fingerprint(str(archive))
    except native.StorageError:
        return False


def resolve_source(sessions_dir: Path, session_id: str) -> Path:
    """Return the archive of a session, or its folder when it is not sealed.

    Raises:
        FileNotFoundError: Neither exists.
    """
    paths = DataPaths(Path(sessions_dir))
    for candidate in (paths.archive(session_id), paths.folder(session_id)):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no session {session_id} in {sessions_dir}")


def _pause_interrupted(writer: LogWriter) -> None:
    state = replay(writer.events)
    running = state.active_attempt
    if running is not None:
        writer.append(
            "attempt_ended",
            {
                "attempt_key": running.key,
                "outcome": "incomplete",
                "reason": "the collector stopped during the attempt",
                "at_ns": max(state.last_t_ns, running.started_ns),
            },
        )
    if state.open:
        writer.append("session_paused", {"reason": "closed after an interruption"})


def seal(
    paths: DataPaths,
    session_id: str,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Archive a paused session and move its folder out of the sessions list.

    The archive is published only after the frames converted from it equal
    those converted from the folder. The folder moves to
    ``<data>/interim/sealed-workdirs/`` afterwards.

    Returns:
        The archive.

    Raises:
        ValueError: The session is being recorded or is already sealed.
    """
    report = progress or (lambda _message: None)
    folder, archive = paths.folder(session_id), paths.archive(session_id)
    if archive.exists():
        raise ValueError(f"{session_id} is already sealed")
    try:
        writer = LogWriter.open(folder / LOG_NAME)
    except LogLockedError as exc:
        raise ValueError(f"{session_id} is being recorded") from exc
    try:
        if replay(writer.events).open:
            report("Closing the interrupted run")
            _pause_interrupted(writer)
        report("Writing and verifying the archive")
        native.storage_archive_session(str(folder), str(archive))
        report("Moving the working folder aside")
        paths.sealed_workdirs.mkdir(parents=True, exist_ok=True)
        target = paths.sealed_workdirs / session_id
        suffix = 1
        while target.exists():
            suffix += 1
            target = paths.sealed_workdirs / f"{session_id}-{suffix}"
        shutil.move(str(folder), target)
    finally:
        writer.close()
    return archive
