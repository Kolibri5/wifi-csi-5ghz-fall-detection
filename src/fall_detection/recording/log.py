"""Append-only, crash-safe session log.

Each event is one JSON line, written with a single ``write`` and made durable
with ``fsync`` before the writer returns. A crash can therefore leave at most a
partial last line. Readers ignore such a torn tail; a writer reopening the log
copies it to ``session.log.torn-<seq>`` and truncates it before appending.
Anything malformed before the last line, or a gap in ``seq``, is corruption and
is reported instead of being skipped.

The writer holds an exclusive ``flock`` on the log for as long as it is open,
so a second collector cannot write the same session, and :func:`is_locked`
tells readers that a session is being recorded. The lock disappears with the
process, so there are no stale lock files.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .events import Event, EventError, event_from_mapping, make_event


class LogError(ValueError):
    """Raised when a session log is corrupt."""


class LogLockedError(RuntimeError):
    """Raised when another process holds the session log."""


class LogWriteError(OSError):
    """Raised when an event could not be made durable; the writer is then closed."""


@dataclass(frozen=True)
class LogContents:
    """Events of a log plus any torn bytes after the last complete event.

    Attributes:
        events: Valid events in order.
        torn: Bytes after the last valid line (empty for a clean log).
        valid_bytes: Length of the prefix that holds ``events``.
    """

    events: tuple[Event, ...]
    torn: bytes
    valid_bytes: int


def parse_log(data: bytes) -> LogContents:
    """Parse a log, tolerating a torn final line.

    Args:
        data: Complete log bytes.

    Returns:
        The events and the torn tail.

    Raises:
        LogError: A line before the last is malformed or ``seq`` is not
            contiguous from 1.
    """
    events: list[Event] = []
    position = 0
    while position < len(data):
        end = data.find(b"\n", position)
        complete = end >= 0
        line = data[position : end if complete else len(data)]
        try:
            if not complete:
                raise EventError("line has no terminating newline")
            event = event_from_mapping(json.loads(line.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError, EventError) as exc:
            if _only_tail_follows(data, end + 1 if complete else len(data)):
                return LogContents(tuple(events), data[position:], position)
            raise LogError(f"session log is corrupt at byte {position}: {exc}") from exc
        expected = len(events) + 1
        if event.seq != expected:
            raise LogError(
                f"session log seq {event.seq} found where {expected} belongs"
            )
        events.append(event)
        position = end + 1
    return LogContents(tuple(events), b"", position)


def _only_tail_follows(data: bytes, offset: int) -> bool:
    """Whether nothing but whitespace or NUL padding follows ``offset``."""
    return not data[offset:].strip(b"\x00 \t\r\n")


def read_log(path: Path) -> LogContents:
    """Read and parse a log file without locking it."""
    return parse_log(Path(path).read_bytes())


def is_locked(path: Path) -> bool:
    """Whether a writer currently holds the log at ``path``."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def utc_now() -> str:
    """Return the current UTC time in ISO 8601 with microseconds."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


class LogWriter:
    """The single writer of one session log.

    Use :meth:`create` for a new session and :meth:`open` to continue one.
    """

    def __init__(
        self,
        path: Path,
        descriptor: int,
        events: tuple[Event, ...],
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        utc: Callable[[], str] = utc_now,
    ) -> None:
        self.path = Path(path)
        self._descriptor: int | None = descriptor
        self._next_seq = len(events) + 1
        self._clock_ns = clock_ns
        self._utc = utc
        self.events = events

    @classmethod
    def create(cls, path: Path, **clocks: Any) -> LogWriter:
        """Create a new, empty log and lock it.

        Raises:
            FileExistsError: The log already exists.
        """
        path = Path(path)
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL)
        try:
            _lock(descriptor)
            _fsync_directory(path.parent)
        except BaseException:
            os.close(descriptor)
            raise
        return cls(path, descriptor, (), **clocks)

    @classmethod
    def open(cls, path: Path, **clocks: Any) -> LogWriter:
        """Lock an existing log, repair a torn tail and continue it.

        The torn bytes are first saved to ``session.log.torn-<seq>`` beside the
        log, so nothing is discarded silently.

        Raises:
            LogLockedError: Another process is writing the log.
            LogError: The log is corrupt.
        """
        path = Path(path)
        descriptor = os.open(path, os.O_RDWR | os.O_APPEND)
        try:
            _lock(descriptor)
            contents = read_log(path)
            if contents.torn:
                backup = path.with_name(f"{path.name}.torn-{len(contents.events) + 1}")
                if not backup.exists():
                    backup.write_bytes(contents.torn)
                    _fsync_file(backup)
                os.ftruncate(descriptor, contents.valid_bytes)
                os.fsync(descriptor)
        except BaseException:
            os.close(descriptor)
            raise
        return cls(path, descriptor, contents.events, **clocks)

    @property
    def closed(self) -> bool:
        """Whether the writer can no longer append."""
        return self._descriptor is None

    @property
    def next_seq(self) -> int:
        """Sequence number of the next event."""
        return self._next_seq

    def build(
        self, event_type: str, data: Mapping[str, Any], *, t_ns: int | None = None
    ) -> Event:
        """Validate the next event without writing it."""
        return make_event(
            self._next_seq,
            self._clock_ns() if t_ns is None else t_ns,
            self._utc(),
            event_type,
            data,
        )

    def append(
        self, event_type: str, data: Mapping[str, Any], *, t_ns: int | None = None
    ) -> Event:
        """Write one event and wait until it is on disk.

        Args:
            event_type: Event type name.
            data: Payload.
            t_ns: Monotonic time to record; the current time by default.

        Returns:
            The written event.

        Raises:
            EventError: The payload is malformed; nothing is written.
            LogWriteError: The write or ``fsync`` failed. The writer closes, and
                the log may end with a torn line that the next open repairs.
        """
        if self._descriptor is None:
            raise LogWriteError("the session log is closed")
        event = self.build(event_type, data, t_ns=t_ns)
        line = event.to_line()
        try:
            written = os.write(self._descriptor, line)
            if written != len(line):
                raise OSError(f"short write ({written} of {len(line)} bytes)")
            os.fsync(self._descriptor)
        except OSError as exc:
            self.close()
            raise LogWriteError(f"could not write the session log: {exc}") from exc
        self._next_seq += 1
        self.events = (*self.events, event)
        return event

    def close(self) -> None:
        """Release the lock and close the log; safe to call twice."""
        descriptor, self._descriptor = self._descriptor, None
        if descriptor is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)


def _lock(descriptor: int) -> None:
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise LogLockedError("the session is open in another collector") from exc


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
