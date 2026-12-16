"""Read a recorded session (folder or sealed archive) for viewing and analysis.

Everything about attempts, phases, decisions and video comes from replaying the
session log with :func:`~fall_detection.recording.state.replay`, the same code
the collector runs, so a session reads the same in every tool.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .. import _radio_native as native
from .events import LOG_NAME, Event
from .log import is_locked, parse_log
from .state import AttemptRecord, SessionState, replay


class SessionFormatError(ValueError):
    """Raised when a source is not a format-3 session."""


@dataclass(frozen=True)
class VideoSegment:
    """One camera segment file and the time it covers.

    Attributes:
        index: Segment number, from 1.
        file: Video path relative to the session root.
        frames_file: Frame-time index path relative to the session root.
        frames: Number of frames written.
        first_ns: Host monotonic time of the first frame, if any.
        last_ns: Host monotonic time of the last frame, if any.
        closed: Whether the segment was closed cleanly.
    """

    index: int
    file: str
    frames_file: str
    frames: int
    first_ns: int | None
    last_ns: int | None
    closed: bool

    def overlaps(self, start_ns: int, end_ns: int) -> bool:
        """Whether the segment has frames inside ``[start_ns, end_ns)``."""
        if self.first_ns is None:
            return False
        last = self.last_ns if self.last_ns is not None else self.first_ns
        return self.first_ns < end_ns and last >= start_ns


@dataclass(frozen=True)
class RecordedSession:
    """A session read from disk.

    Attributes:
        source: The session folder or ``<id>.zip``.
        state: State replayed from the log.
        events: Every event of the log.
        torn: The log ends in a partial line (the collector crashed and the
            session was not resumed since).
        recording: A collector holds the folder right now.
        log_sha256: Hash of the log's valid bytes.
        segments: Camera segments in order.
    """

    source: Path
    state: SessionState
    events: tuple[Event, ...]
    torn: bool
    recording: bool
    log_sha256: str
    segments: tuple[VideoSegment, ...] = field(default=())

    @property
    def session_id(self) -> str:
        """Session id."""
        return self.state.session_id

    @property
    def is_archive(self) -> bool:
        """Whether the source is a sealed archive."""
        return self.source.is_file()

    @property
    def created(self) -> Mapping[str, Any]:
        """Payload of ``session_created``."""
        return self.state.created

    @property
    def attempts(self) -> tuple[AttemptRecord, ...]:
        """Return recorded attempts, bounding any interrupted attempt for review."""
        running = self.state.active_attempt
        if self.recording or running is None:
            return self.state.attempts
        interrupted = replace(
            running,
            outcome="incomplete",
            ended_ns=max(self.state.last_t_ns, running.started_ns),
            reason="the collector stopped during the attempt",
        )
        return (*self.state.attempts[:-1], interrupted)

    @property
    def environment(self) -> Mapping[str, Any]:
        """Radio and host description recorded at creation."""
        return self.state.created.get("environment", {})

    @property
    def transmitter_mac(self) -> str:
        """Lower-case MAC of the sensing transmitter, or empty."""
        inventory = self.environment.get("radio_inventory", {})
        return str(inventory.get("transmitter", {}).get("mac", "")).lower()

    @property
    def nominal_rate_hz(self) -> float:
        """Nominal sensing rate, or 0 when unknown."""
        rate = self.environment.get("nominal_rate_hz") or self.environment.get(
            "radio_profile", {}
        ).get("nominal_rate_hz")
        return float(rate) if rate else 0.0

    def read(self, relative: str) -> bytes:
        """Read one file of the session by its path relative to the root."""
        return read_member(self.source, relative)

    def segments_between(self, start_ns: int, end_ns: int) -> list[VideoSegment]:
        """Camera segments with frames inside ``[start_ns, end_ns)``."""
        return [s for s in self.segments if s.overlaps(start_ns, end_ns)]


def read_member(source: Path, relative: str) -> bytes:
    """Read a file of a session folder or archive by its relative path."""
    source = Path(source)
    if source.is_dir():
        return (source / relative).read_bytes()
    return bytes(native.storage_read(str(source), relative))


def is_format3(source: Path) -> bool:
    """Whether a folder or archive holds a format-3 session log."""
    source = Path(source)
    if source.is_dir():
        return (source / LOG_NAME).is_file()
    try:
        return LOG_NAME in native.storage_files(str(source))
    except native.StorageError:
        return False


def open_recorded(source: Path) -> RecordedSession:
    """Read a session folder or sealed archive.

    Raises:
        SessionFormatError: The source has no session log.
        LogError: The log is corrupt.
        StateError: The log holds an impossible sequence of events.
    """
    source = Path(source)
    if not is_format3(source):
        raise SessionFormatError(
            f"{source} is not a format-3 session; convert it with "
            "`csi-sessions convert-legacy`"
        )
    data = read_member(source, LOG_NAME)
    contents = parse_log(data)
    state = replay(contents.events)
    segments: dict[int, VideoSegment] = {}
    for event in contents.events:
        if event.type == "video_segment":
            segments[event["index"]] = VideoSegment(
                index=event["index"],
                file=event["file"],
                frames_file=event["frames_file"],
                frames=event["frames"],
                first_ns=event["first_ns"],
                last_ns=event["last_ns"],
                closed=event["state"] == "closed",
            )
    return RecordedSession(
        source=source,
        state=state,
        events=contents.events,
        torn=bool(contents.torn),
        recording=source.is_dir() and is_locked(source / LOG_NAME),
        log_sha256=hashlib.sha256(data[: contents.valid_bytes]).hexdigest(),
        segments=tuple(segments[index] for index in sorted(segments)),
    )
