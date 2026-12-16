"""Event vocabulary of the session log (artifact schema 3).

A session is recorded as an append-only sequence of events in
``session.log.jsonl``. Every event has the envelope ``seq`` (1, 2, 3, ...),
``t_ns`` (host ``CLOCK_MONOTONIC`` when it was written), ``utc`` and ``type``;
the remaining keys are the payload. This module validates the payload of each
event type, so a malformed event is refused when written and reported when read.
Payload keys beyond the required ones are kept, which lets converted sessions
carry their original metadata.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..protocol.model import Scenario

ARTIFACT_SCHEMA_VERSION = 3
"""Version of the session format; schema 2 was the attempt-folder layout."""

LOG_NAME = "session.log.jsonl"
PROTOCOL_NAME = "protocol.json"

PHASES = ("countdown", "action", "recovery")
OUTCOMES = ("completed", "invalid", "incomplete")
DECISIONS = ("accepted", "rejected", "skipped")
MODES = ("guided", "continuous")
SEGMENT_STATES = ("opened", "closed")

_INT = (int,)
_OPT_INT = (int, type(None))
_OPT_STR = (str, type(None))
_OPT_DICT = (dict, type(None))

EVENT_FIELDS: Mapping[str, Mapping[str, tuple[type, ...]]] = {
    "session_created": {
        "session_id": (str,),
        "schema_version": _INT,
        "mode": (str,),
        "participant_id": (str,),
        "operator": (str,),
        "location": (str,),
        "notes": (str,),
        "environment": (dict,),
        "video": _OPT_DICT,
        "protocol": (dict,),
        "app": (dict,),
    },
    "session_opened": {"boot_id": (str,), "host": (str,), "resumed": (bool,)},
    "session_paused": {"reason": (str,)},
    "plan_set": {"version": _INT, "trials": (list,), "reason": (str,)},
    "plan_revised": {
        "version": _INT,
        "base_version": _INT,
        "keep": _INT,
        "trials": (list,),
        "reason": (str,),
        "changes": (list,),
    },
    "attempt_started": {
        "attempt_key": (str,),
        "trial": _INT,
        "attempt": _INT,
        "repetition": _INT,
        "scenario": (dict,),
        "at_ns": _INT,
    },
    "phase": {"attempt_key": (str,), "phase": (str,), "at_ns": _INT},
    "action_confirmed": {"attempt_key": (str,), "at_ns": _INT},
    "attempt_ended": {
        "attempt_key": (str,),
        "outcome": (str,),
        "reason": _OPT_STR,
        "at_ns": _INT,
    },
    "attempt_quality": {
        "attempt_key": (str,),
        "coverage": (dict,),
        "warnings": (list,),
    },
    "attempt_decided": {"attempt_key": (str,), "decision": (str,)},
    "trial_skipped": {"trial": _INT},
    "radio_status": {"state": (str,), "detail": (str,)},
    "video_status": {"state": (str,), "detail": (str,)},
    "video_segment": {
        "index": _INT,
        "state": (str,),
        "file": (str,),
        "frames_file": (str,),
        "frames": _INT,
        "first_ns": _OPT_INT,
        "last_ns": _OPT_INT,
    },
    "note": {"text": (str,), "trial": _OPT_INT, "attempt_key": _OPT_STR},
}
"""Required payload keys and their accepted types for every event type."""

_ENUMS: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("session_created", "mode"): MODES,
    ("phase", "phase"): PHASES,
    ("attempt_ended", "outcome"): OUTCOMES,
    ("attempt_decided", "decision"): DECISIONS,
    ("video_segment", "state"): SEGMENT_STATES,
}
_ENVELOPE = ("seq", "t_ns", "utc", "type")
_SCENARIO_FIELDS = {
    "id": (str,),
    "activity_label": (str,),
    "title": (str,),
    "instruction": (str,),
    "block_id": (str,),
    "block_title": (str,),
    "countdown_seconds": (int, float),
    "action_seconds": (int, float),
    "recovery_seconds": (int, float),
    "attributes": (dict,),
}


class EventError(ValueError):
    """Raised when an event or one of its payloads is malformed."""


@dataclass(frozen=True)
class Event:
    """One validated log event.

    Attributes:
        seq: Position in the log, starting at 1.
        t_ns: Host monotonic time when the event was written.
        utc: ISO 8601 wall-clock time when the event was written.
        type: One of :data:`EVENT_FIELDS`.
        data: Read-only payload.
    """

    seq: int
    t_ns: int
    utc: str
    type: str
    data: Mapping[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Return a payload value, or ``default`` when it is absent."""
        return self.data.get(key, default)

    def to_mapping(self) -> dict[str, Any]:
        """Return the event as the JSON object stored in the log."""
        return {
            "seq": self.seq,
            "t_ns": self.t_ns,
            "utc": self.utc,
            "type": self.type,
            **_thaw(self.data),
        }

    def to_line(self) -> bytes:
        """Return the event as one newline-terminated UTF-8 JSON line."""
        text = json.dumps(
            self.to_mapping(),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        return (text + "\n").encode("utf-8")


def make_event(
    seq: int, t_ns: int, utc: str, event_type: str, data: Mapping[str, Any]
) -> Event:
    """Validate a payload and build an event.

    Args:
        seq: Log position, at least 1.
        t_ns: Host monotonic nanoseconds.
        utc: ISO 8601 time.
        event_type: Event type name.
        data: Payload; reserved envelope names are not allowed.

    Returns:
        The validated, read-only event.

    Raises:
        EventError: The envelope or the payload is malformed.
    """
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        raise EventError(f"seq must be a positive integer, not {seq!r}")
    if not isinstance(t_ns, int) or isinstance(t_ns, bool) or t_ns < 0:
        raise EventError(f"t_ns must be a non-negative integer, not {t_ns!r}")
    if not isinstance(utc, str) or not utc:
        raise EventError("utc must be a non-empty string")
    validate_payload(event_type, data)
    return Event(seq, t_ns, utc, event_type, _freeze(dict(data)))


def event_from_mapping(value: Any) -> Event:
    """Validate one decoded log line.

    Raises:
        EventError: The value is not a well-formed event.
    """
    if not isinstance(value, dict):
        raise EventError("an event must be a JSON object")
    missing = [name for name in _ENVELOPE if name not in value]
    if missing:
        raise EventError(f"event lacks {', '.join(missing)}")
    payload = {key: item for key, item in value.items() if key not in _ENVELOPE}
    return make_event(value["seq"], value["t_ns"], value["utc"], value["type"], payload)


def validate_payload(event_type: str, data: Mapping[str, Any]) -> None:
    """Check the payload of one event type.

    Raises:
        EventError: The type is unknown or a required key is missing or invalid.
    """
    fields = EVENT_FIELDS.get(event_type)
    if fields is None:
        raise EventError(f"unknown event type {event_type!r}")
    reserved = [name for name in _ENVELOPE if name in data]
    if reserved:
        raise EventError(f"{event_type}: payload uses reserved key(s) {reserved}")
    for name, kinds in fields.items():
        if name not in data:
            raise EventError(f"{event_type}: missing {name!r}")
        value = data[name]
        if isinstance(value, bool) and bool not in kinds:
            raise EventError(f"{event_type}: {name!r} must not be a boolean")
        if not isinstance(value, kinds):
            names = "/".join(kind.__name__ for kind in kinds)
            raise EventError(f"{event_type}: {name!r} must be {names}")
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and name.endswith("_ns")
        ) and value < 0:
            raise EventError(f"{event_type}: {name!r} must not be negative")
        allowed = _ENUMS.get((event_type, name))
        if allowed is not None and value not in allowed:
            raise EventError(f"{event_type}: {name!r} must be one of {allowed}")
    if event_type == "attempt_started":
        validate_scenario(data["scenario"])
    if event_type in {"plan_set", "plan_revised"}:
        for trial in data["trials"]:
            validate_planned_trial(trial)


def validate_planned_trial(value: Any) -> None:
    """Check one planned trial ``{"trial", "repetition", "scenario"}``.

    Raises:
        EventError: The trial is malformed.
    """
    if not isinstance(value, dict):
        raise EventError("a planned trial must be an object")
    for name in ("trial", "repetition"):
        number = value.get(name)
        if not isinstance(number, int) or isinstance(number, bool) or number < 1:
            raise EventError(f"planned trial: {name!r} must be a positive integer")
    validate_scenario(value.get("scenario"))


def validate_scenario(value: Any) -> None:
    """Check a scenario snapshot as stored in plans and attempts.

    Raises:
        EventError: A field is missing, has the wrong type, or a timing is invalid.
    """
    if not isinstance(value, dict):
        raise EventError("a scenario must be an object")
    for name, kinds in _SCENARIO_FIELDS.items():
        item = value.get(name)
        if isinstance(item, bool) or not isinstance(item, kinds):
            raise EventError(f"scenario: {name!r} is missing or invalid")
    for name in ("countdown_seconds", "action_seconds", "recovery_seconds"):
        seconds = float(value[name])
        if not math.isfinite(seconds) or seconds < 0:
            raise EventError(f"scenario: {name!r} must be finite and not negative")
    if float(value["action_seconds"]) <= 0:
        raise EventError("scenario: 'action_seconds' must be positive")
    if not value["id"].strip() or not value["activity_label"].strip():
        raise EventError("scenario: id and activity label must not be empty")


def scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    """Return a scenario snapshot; the protocol-level repetition count is dropped."""
    return {
        "id": scenario.id,
        "activity_label": scenario.activity_label,
        "title": scenario.title,
        "instruction": scenario.instruction,
        "block_id": scenario.block_id,
        "block_title": scenario.block_title,
        "countdown_seconds": float(scenario.countdown_seconds),
        "action_seconds": float(scenario.action_seconds),
        "recovery_seconds": float(scenario.recovery_seconds),
        "attributes": _thaw(scenario.attributes),
    }


def scenario_from_dict(value: Mapping[str, Any]) -> Scenario:
    """Rebuild a scenario from a snapshot; ``repetitions`` is set to 1.

    Raises:
        EventError: The snapshot is malformed.
    """
    snapshot = _thaw(value)
    validate_scenario(snapshot)
    return Scenario(
        id=snapshot["id"],
        activity_label=snapshot["activity_label"],
        title=snapshot["title"],
        instruction=snapshot["instruction"],
        countdown_seconds=float(snapshot["countdown_seconds"]),
        action_seconds=float(snapshot["action_seconds"]),
        recovery_seconds=float(snapshot["recovery_seconds"]),
        repetitions=1,
        block_id=snapshot["block_id"],
        block_title=snapshot["block_title"],
        attributes=snapshot["attributes"],
    )


def slug(value: str) -> str:
    """Return the file-name fragment used in attempt keys."""
    result = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip(".-")
    return result or "unnamed"


def attempt_key(trial: int, scenario_id: str, attempt: int) -> str:
    """Return the attempt key ``trials/<NNN>_<slug>/attempt_<NN>``."""
    return f"trials/{trial:03d}_{slug(scenario_id)}/attempt_{attempt:02d}"


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """Return a plain, JSON-compatible copy of a frozen payload."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw(item) for item in value]
    return value


thaw = _thaw
