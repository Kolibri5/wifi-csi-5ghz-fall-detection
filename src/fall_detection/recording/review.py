"""Session reviews: corrections made after recording, kept beside the raw data.

A review never changes a recording. It lives at
``<data>/annotations/<session id>/review.json`` (schema 2), next to the
sessions folder rather than the working directory. Every save increases
``revision`` and appends the changed fields to ``history``. Saving takes an
exclusive lock and checks that nobody saved in between, so two windows cannot
silently overwrite each other's work.

:func:`effective_attempts` is the only place that decides an attempt's
effective label, inclusion and quality; the viewer and analysis both use it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .layout import DataPaths, write_json_atomic
from .log import utc_now
from .state import AttemptRecord

REVIEW_SCHEMA_VERSION = 2
REVIEW_NAME = "review.json"
INCLUSION = ("unreviewed", "include", "exclude")
QUALITY = ("unreviewed", "good", "questionable", "bad")
METADATA_FIELDS = ("participant_id", "operator", "location", "notes")


class ReviewError(ValueError):
    """Raised when a review file is malformed."""


class ReviewConflict(RuntimeError):
    """Raised when the review was saved elsewhere since it was loaded."""


@dataclass(frozen=True)
class AttemptReview:
    """Review of one attempt.

    Attributes:
        label: Corrected activity label, or None to keep the recorded one.
        inclusion: ``unreviewed``, ``include`` or ``exclude``.
        quality: ``unreviewed``, ``good``, ``questionable`` or ``bad``.
        notes: Free text.
        onset_ns: Marked start of the movement (host monotonic), if any.
        end_ns: Marked end of the movement, if any.
    """

    label: str | None = None
    inclusion: str = "unreviewed"
    quality: str = "unreviewed"
    notes: str = ""
    onset_ns: int | None = None
    end_ns: int | None = None

    @property
    def empty(self) -> bool:
        """Whether the review says nothing."""
        return self == AttemptReview()

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form, without default values."""
        value: dict[str, Any] = {"inclusion": self.inclusion, "quality": self.quality}
        if self.label is not None:
            value["label"] = self.label
        if self.notes:
            value["notes"] = self.notes
        if self.onset_ns is not None:
            value["onset_ns"] = self.onset_ns
        if self.end_ns is not None:
            value["end_ns"] = self.end_ns
        return value

    @classmethod
    def from_dict(cls, value: Any, key: str) -> AttemptReview:
        """Validate the JSON form of one attempt review.

        Raises:
            ReviewError: A field is unknown or invalid.
        """
        if not isinstance(value, dict):
            raise ReviewError(f"{key}: an attempt review must be an object")
        unknown = set(value) - {
            "label",
            "inclusion",
            "quality",
            "notes",
            "onset_ns",
            "end_ns",
        }
        if unknown:
            raise ReviewError(f"{key}: unknown field(s) {sorted(unknown)}")
        label = value.get("label")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ReviewError(f"{key}: label must be a non-empty string")
        inclusion = value.get("inclusion", "unreviewed")
        quality = value.get("quality", "unreviewed")
        if inclusion not in INCLUSION:
            raise ReviewError(f"{key}: inclusion must be one of {INCLUSION}")
        if quality not in QUALITY:
            raise ReviewError(f"{key}: quality must be one of {QUALITY}")
        notes = value.get("notes", "")
        if not isinstance(notes, str):
            raise ReviewError(f"{key}: notes must be text")
        marks = {}
        for name in ("onset_ns", "end_ns"):
            mark = value.get(name)
            if mark is not None and (
                not isinstance(mark, int) or isinstance(mark, bool) or mark < 0
            ):
                raise ReviewError(f"{key}: {name} must be a non-negative integer")
            marks[name] = mark
        if (
            marks["onset_ns"] is not None
            and marks["end_ns"] is not None
            and marks["end_ns"] < marks["onset_ns"]
        ):
            raise ReviewError(f"{key}: the end mark is before the onset")
        return cls(label, inclusion, quality, notes, **marks)


@dataclass(frozen=True)
class ReviewDocument:
    """A whole session review.

    Attributes:
        session_id: Reviewed session.
        revision: Number of saves; 0 for a session never reviewed.
        updated_at_utc: Time of the last save.
        metadata: Corrections of the session details.
        attempts: Review of each attempt, by attempt key.
        history: Every save with its changes.
        content_sha256: Hash of the file as loaded; empty when it did not exist.
    """

    session_id: str
    revision: int = 0
    updated_at_utc: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)
    attempts: Mapping[str, AttemptReview] = field(default_factory=dict)
    history: tuple[Mapping[str, Any], ...] = ()
    content_sha256: str = ""

    def attempt(self, key: str) -> AttemptReview:
        """Review of one attempt; an empty review when there is none."""
        return self.attempts.get(key, AttemptReview())

    def with_attempt(self, key: str, review: AttemptReview) -> ReviewDocument:
        """Return a copy with one attempt's review replaced."""
        attempts = dict(self.attempts)
        if review.empty:
            attempts.pop(key, None)
        else:
            attempts[key] = review
        return replace(self, attempts=MappingProxyType(attempts))

    def with_metadata(self, name: str, value: str | None) -> ReviewDocument:
        """Return a copy with one session detail corrected (None removes it).

        Raises:
            ReviewError: The detail cannot be corrected.
        """
        if name not in METADATA_FIELDS:
            raise ReviewError(f"{name} cannot be corrected")
        metadata = dict(self.metadata)
        if value is None:
            metadata.pop(name, None)
        else:
            metadata[name] = value
        return replace(self, metadata=MappingProxyType(metadata))

    def body(self) -> dict[str, Any]:
        """The reviewable content, without revision bookkeeping."""
        return {
            "metadata": dict(self.metadata),
            "attempts": {
                key: self.attempts[key].to_dict() for key in sorted(self.attempts)
            },
        }


def parse_review(data: bytes, session_id: str) -> ReviewDocument:
    """Validate a review file.

    Raises:
        ReviewError: The file is malformed or belongs to another session.
    """
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewError(f"review is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ReviewError("review must be an object")
    if value.get("schema_version") != REVIEW_SCHEMA_VERSION:
        raise ReviewError(f"review schema must be {REVIEW_SCHEMA_VERSION}")
    if value.get("session_id") != session_id:
        raise ReviewError("review belongs to another session")
    revision = value.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise ReviewError("revision must be a non-negative integer")
    metadata = value.get("metadata", {})
    if not isinstance(metadata, dict) or any(
        name not in METADATA_FIELDS or not isinstance(item, str)
        for name, item in metadata.items()
    ):
        raise ReviewError(f"metadata may only correct {METADATA_FIELDS} with text")
    attempts = value.get("attempts", {})
    if not isinstance(attempts, dict):
        raise ReviewError("attempts must be an object")
    history = value.get("history", [])
    if not isinstance(history, list):
        raise ReviewError("history must be a list")
    return ReviewDocument(
        session_id=session_id,
        revision=revision,
        updated_at_utc=value.get("updated_at_utc"),
        metadata=MappingProxyType(dict(metadata)),
        attempts=MappingProxyType(
            {key: AttemptReview.from_dict(item, key) for key, item in attempts.items()}
        ),
        history=tuple(history),
        content_sha256=hashlib.sha256(data).hexdigest(),
    )


def _changes(old: ReviewDocument, new: ReviewDocument) -> list[dict[str, Any]]:
    changes = []
    for name in sorted(set(old.metadata) | set(new.metadata)):
        if old.metadata.get(name) != new.metadata.get(name):
            changes.append(
                {
                    "path": f"metadata/{name}",
                    "old": old.metadata.get(name),
                    "new": new.metadata.get(name),
                }
            )
    for key in sorted(set(old.attempts) | set(new.attempts)):
        before, after = old.attempt(key).to_dict(), new.attempt(key).to_dict()
        for name in sorted(set(before) | set(after)):
            if before.get(name) != after.get(name):
                changes.append(
                    {
                        "path": f"attempts/{key}/{name}",
                        "old": before.get(name),
                        "new": after.get(name),
                    }
                )
    return changes


class ReviewStore:
    """Load and save the review of one session.

    Args:
        annotations: Annotations folder (``DataPaths.annotations``).
        session_id: Reviewed session.
    """

    def __init__(self, annotations: Path, session_id: str) -> None:
        if not session_id or "/" in session_id or session_id.startswith("."):
            raise ValueError(f"invalid session id {session_id!r}")
        self.session_id = session_id
        self.directory = Path(annotations) / session_id
        self.path = self.directory / REVIEW_NAME

    @classmethod
    def for_session(cls, paths: DataPaths, session_id: str) -> ReviewStore:
        """Store beside the sessions folder of ``paths``."""
        return cls(paths.annotations, session_id)

    def load(self) -> ReviewDocument:
        """Read the review; an empty document when none was saved.

        Raises:
            ReviewError: The file exists but is malformed.
        """
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return ReviewDocument(self.session_id)
        return parse_review(data, self.session_id)

    def save(self, document: ReviewDocument, *, base_revision: int) -> ReviewDocument:
        """Save a review if nobody saved since ``base_revision``.

        Returns:
            The saved document (unchanged when there was nothing to save).

        Raises:
            ReviewConflict: The stored revision is not ``base_revision``.
            ReviewError: The stored file is malformed.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            self.directory / ".review.lock", os.O_RDWR | os.O_CREAT, 0o644
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            current = self.load()
            if current.revision != base_revision:
                raise ReviewConflict(
                    f"the review was saved elsewhere (revision {current.revision}); "
                    "reload it"
                )
            changes = _changes(current, document)
            if not changes:
                return current
            saved_at = utc_now()
            revision = current.revision + 1
            value = {
                "schema_version": REVIEW_SCHEMA_VERSION,
                "session_id": self.session_id,
                "revision": revision,
                "updated_at_utc": saved_at,
                **document.body(),
                "history": [
                    *[dict(item) for item in current.history],
                    {
                        "revision": revision,
                        "saved_at_utc": saved_at,
                        "changes": changes,
                    },
                ],
            }
            write_json_atomic(self.path, value)
            return self.load()
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)


@dataclass(frozen=True)
class EffectiveAttempt:
    """An attempt with its review applied.

    Attributes:
        attempt: The recorded attempt.
        label: Reviewed label, else the label cued when it was recorded.
        recorded_label: The label cued when it was recorded.
        inclusion: Review inclusion.
        quality: Review quality.
        notes: Review notes.
        onset_ns: Marked movement start, if any.
        end_ns: Marked movement end, if any.
        review_revision: Revision of the review; 0 without one.
    """

    attempt: AttemptRecord
    label: str
    recorded_label: str
    inclusion: str
    quality: str
    notes: str
    onset_ns: int | None
    end_ns: int | None
    review_revision: int


def effective_attempts(
    attempts: Iterable[AttemptRecord], review: ReviewDocument
) -> list[EffectiveAttempt]:
    """Apply a review to recorded attempts."""
    result = []
    for attempt in attempts:
        decision = review.attempt(attempt.key)
        recorded = attempt.scenario.activity_label
        result.append(
            EffectiveAttempt(
                attempt=attempt,
                label=decision.label or recorded,
                recorded_label=recorded,
                inclusion=decision.inclusion,
                quality=decision.quality,
                notes=decision.notes,
                onset_ns=decision.onset_ns,
                end_ns=decision.end_ns,
                review_revision=review.revision,
            )
        )
    return result
