"""Convert schema-2 sessions (attempt folders) to format 3 (one event log).

A schema-2 session kept its state in ``session.json``, ``protocol.json``,
``protocol_revisions/``, one ``attempt.json`` per attempt and ``events.jsonl``.
The converter replays those into the equivalent ``session.log.jsonl``:

* the attempt keys, trial numbers, attempt numbers, labels and every timestamp
  stay exactly as recorded, so analysis selects the same frames;
* decisions the old collector kept only in memory are made explicit: an
  attempt followed by another attempt of its trial was rejected (retry);
* per-attempt video clips stay in place and become video segments.

The journals are copied byte for byte into a new archive, which is published
only after its frame tables equal those of the original. Every event is checked
by the same reducer the collector uses, so a conversion that would describe an
impossible session fails instead of being written.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .. import _radio_native as native
from ..protocol.loader import protocol_from_mapping
from .events import ARTIFACT_SCHEMA_VERSION, LOG_NAME, make_event, scenario_to_dict
from .plan import initial_plan
from .state import SessionState, apply

CONVERTER = "recording.legacy/1"
_ATTEMPT = re.compile(r"^(trials/[^/]+/attempt_(\d+))/attempt\.json$")


class LegacyError(ValueError):
    """Raised when a schema-2 session cannot be converted faithfully."""


@dataclass(frozen=True)
class Converted:
    """Result of converting one session.

    Attributes:
        session_id: Session id.
        log: Bytes of the new ``session.log.jsonl``.
        drop: Logical members of the old session that the log replaces.
        state: The replayed state of the new log.
    """

    session_id: str
    log: bytes
    drop: tuple[str, ...]
    state: SessionState


class _Builder:
    def __init__(self, started_utc: str) -> None:
        self.state = SessionState()
        self.lines: list[bytes] = []
        self._utc0 = datetime.fromisoformat(started_utc)
        self._t0: int | None = None

    def emit(self, event_type: str, data: Mapping[str, Any], t_ns: int) -> None:
        if self._t0 is None:
            self._t0 = t_ns
        utc = (self._utc0 + timedelta(microseconds=(t_ns - self._t0) / 1000)).isoformat(
            timespec="microseconds"
        )
        event = make_event(len(self.lines) + 1, max(0, t_ns), utc, event_type, data)
        self.state = apply(self.state, event)
        self.lines.append(event.to_line())


def convert_legacy(source: Path) -> Converted:
    """Build the format-3 log of a schema-2 session folder or archive.

    Raises:
        LegacyError: The session is not schema 2 or cannot be replayed.
    """
    source = Path(source)
    files = native.storage_files(str(source))
    if LOG_NAME in files:
        raise LegacyError(f"{source} is already format 3")
    if "session.json" not in files:
        raise LegacyError(f"{source} has no session.json")
    attempt_files = sorted(f for f in files if _ATTEMPT.match(f))
    wanted = ["session.json", "protocol.json", "events.jsonl", *attempt_files]
    wanted += [f for f in files if f.startswith("protocol_revisions/")]
    wanted += [f for f in files if f.endswith("/video.json")]
    contents = native.storage_read_many(str(source), wanted)
    manifest = json.loads(contents["session.json"])
    if manifest.get("artifact_schema_version") != 2:
        raise LegacyError("only schema-2 sessions can be converted")
    events = [
        json.loads(line)
        for line in contents.get("events.jsonl", b"").decode().splitlines()
        if line.strip()
    ]
    attempts: dict[tuple[int, int], dict[str, Any]] = {}
    for name in attempt_files:
        key, number = _ATTEMPT.match(name).groups()  # type: ignore[union-attr]
        value = json.loads(contents[name])
        value["_key"] = key
        value["_number"] = int(number)
        attempts[(int(value["trial_ordinal"]), int(number))] = value
    revisions = {
        int(item["revision"]): json.loads(contents[item["path"]])
        for item in manifest.get("protocol_revisions", [])
    }
    try:
        builder = _replay(manifest, contents, events, attempts, revisions)
    except (KeyError, TypeError, ValueError) as exc:
        raise LegacyError(f"{source.name}: {exc}") from exc
    drop = ["session.json", "events.jsonl", *attempt_files]
    drop += [f for f in files if f.startswith("protocol_revisions/")]
    drop += [f for f in files if f.endswith("/video.json")]
    drop += [f for f in files if f.endswith("/attempt.before-resume.json")]
    drop += [f for f in files if f == "session_review.json"]
    return Converted(
        manifest["session_id"], b"".join(builder.lines), tuple(drop), builder.state
    )


def _replay(
    manifest: dict[str, Any],
    contents: Mapping[str, bytes],
    events: list[dict[str, Any]],
    attempts: dict[tuple[int, int], dict[str, Any]],
    revisions: dict[int, dict[str, Any]],
) -> _Builder:
    builder = _Builder(manifest.get("started_at_utc") or "1970-01-01T00:00:00+00:00")
    protocol_source = json.loads(contents["protocol.json"])
    protocol = protocol_from_mapping(protocol_source)
    environment = manifest.get("environment", {})
    t_start = events[0]["monotonic_ns"] if events else 0
    legacy = {k: v for k, v in manifest.items() if k not in {"environment"}}
    builder.emit(
        "session_created",
        {
            "session_id": manifest["session_id"],
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "mode": "continuous"
            if str(manifest.get("protocol_id", "")).startswith("continuous")
            else "guided",
            "participant_id": manifest.get("participant_id", ""),
            "operator": manifest.get("operator", ""),
            "location": manifest.get("location", ""),
            "notes": manifest.get("notes", ""),
            "environment": environment,
            "video": environment.get("video"),
            "protocol": {
                "protocol_id": protocol.protocol_id,
                "title": protocol.title,
                "source_hash": manifest.get("protocol_hash", protocol.source_hash),
                "path": None,
                "defaults": {
                    "countdown_seconds": protocol.defaults.countdown_seconds,
                    "action_seconds": protocol.defaults.action_seconds,
                    "recovery_seconds": protocol.defaults.recovery_seconds,
                },
            },
            "app": {"converter": CONVERTER, "converted_from": "artifact schema 2"},
            "legacy": legacy,
        },
        t_start,
    )
    builder.emit(
        "plan_set",
        {
            "version": 1,
            "trials": [trial.to_dict() for trial in initial_plan(protocol)],
            "reason": "initial plan",
        },
        t_start,
    )
    builder.emit(
        "session_opened",
        {"boot_id": "unknown", "host": "unknown", "resumed": False},
        t_start,
    )
    replay = _Replayer(builder, attempts, revisions, contents)
    for event in events:
        replay.handle(event)
    replay.finish(manifest)
    return builder


class _Replayer:
    """Walk ``events.jsonl`` in file order and emit format-3 events."""

    def __init__(
        self,
        builder: _Builder,
        attempts: dict[tuple[int, int], dict[str, Any]],
        revisions: dict[int, dict[str, Any]],
        contents: Mapping[str, bytes],
    ) -> None:
        self.b = builder
        self.attempts = attempts
        self.revisions = revisions
        self.contents = contents
        self.running: tuple[int, int] | None = None
        self.started: set[tuple[int, int]] = set()
        self.last_t = 0

    # -- attempt lifecycle ------------------------------------------------

    def _start(self, key: tuple[int, int], t_ns: int) -> None:
        if key in self.started:
            return
        self._end_running()
        self._decide_pending(before_trial=key[0])
        record = self.attempts.get(key)
        if record is None:
            raise LegacyError(f"attempt {key} has events but no attempt.json")
        trial = self.b.state.trial(key[0])
        if trial is None:
            raise LegacyError(f"attempt {key} belongs to no planned trial")
        scenario = scenario_to_dict(trial.scenario)
        scenario["id"] = record.get("scenario_id", scenario["id"])
        scenario["activity_label"] = record.get(
            "activity_label", scenario["activity_label"]
        )
        extra = {
            k: v for k, v in record.items() if k.startswith("radio_telemetry_start")
        }
        self.b.emit(
            "attempt_started",
            {
                "attempt_key": record["_key"],
                "trial": key[0],
                "attempt": key[1],
                "repetition": record.get("repetition") or trial.repetition,
                "scenario": scenario,
                "at_ns": int(record["started_monotonic_ns"]),
                **extra,
            },
            t_ns,
        )
        self.started.add(key)
        self.running = key

    def _end_running(self) -> None:
        if self.running is None:
            return
        key, self.running = self.running, None
        record = self.attempts[key]
        status = record.get("status")
        outcome = {
            "invalid": "invalid",
            "incomplete": "incomplete",
            "recording": "incomplete",
        }.get(status, "completed")
        reason = record.get("invalid_reason") or record.get("interruption_reason")
        ended = record.get("ended_monotonic_ns")
        attempt = self.b.state.active_attempt
        if attempt is None:
            return
        if ended is None:
            if status == "recording":
                return  # leave it running, as the old record did
            raise LegacyError(f"attempt {key} has no end time")
        extra = {
            k: v
            for k, v in record.items()
            if k.startswith("radio_telemetry_") and not k.endswith("_start")
        }
        if record.get("reference_truth") is not None:
            extra["reference_truth"] = record["reference_truth"]
        self.b.emit(
            "attempt_ended",
            {
                "attempt_key": record["_key"],
                "outcome": outcome,
                "reason": reason if outcome != "completed" else None,
                "at_ns": int(ended),
                **extra,
            },
            int(ended),
        )
        self._video(key, record)

    def _video(self, key: tuple[int, int], record: dict[str, Any]) -> None:
        pointer = record.get("video")
        if not pointer:
            return
        base = record["_key"]
        metadata_name = f"{base}/{pointer.get('metadata_file', 'video.json')}"
        metadata = (
            json.loads(self.contents[metadata_name])
            if metadata_name in self.contents
            else {}
        )
        self.b.emit(
            "video_segment",
            {
                "index": len([e for e in self.b.lines if b'"video_segment"' in e]) + 1,
                "state": "closed",
                "file": f"{base}/{pointer.get('video_file', 'camera.mp4')}",
                "frames_file": f"{base}/{pointer.get('frame_timing_file', 'camera_frames.csv')}",
                "frames": int(metadata.get("frames") or 0),
                "first_ns": metadata.get("first_frame_host_monotonic_ns"),
                "last_ns": metadata.get("last_frame_host_monotonic_ns"),
                "legacy_status": metadata.get("status"),
                "time_base": [
                    metadata.get("time_base_num"),
                    metadata.get("time_base_den"),
                ],
            },
            self.last_t,
        )

    def _decide(self, decision: str) -> None:
        attempt = self.b.state.undecided_attempt
        if attempt is not None:
            self.b.emit(
                "attempt_decided",
                {"attempt_key": attempt.key, "decision": decision},
                self.last_t,
            )

    def _decide_pending(self, before_trial: int | None = None) -> None:
        """Before another attempt starts, an undecided attempt was retried."""
        attempt = self.b.state.undecided_attempt
        if attempt is None:
            return
        status = self.attempts[(attempt.trial, attempt.number)].get("status")
        if status in ("accepted", "skipped"):
            self._decide(status)
        else:
            self._decide("rejected")

    # -- events -------------------------------------------------------------

    def handle(self, event: dict[str, Any]) -> None:
        kind = event.get("kind")
        t_ns = int(event.get("monotonic_ns", self.last_t))
        self.last_t = max(self.last_t, t_ns) if kind != "session_resumed" else t_ns
        if kind == "attempt_started":
            self._start((int(event["trial_ordinal"]), int(event["attempt"])), t_ns)
        elif kind == "phase_changed":
            key = (int(event["trial_ordinal"]), int(event["attempt"]))
            self._start(key, t_ns)
            if self.running != key:
                return
            self.b.emit(
                "phase",
                {
                    "attempt_key": self.attempts[key]["_key"],
                    "phase": event["state"],
                    "at_ns": t_ns,
                },
                t_ns,
            )
        elif kind == "action_confirmed":
            key = (int(event["trial_ordinal"]), int(event["attempt"]))
            if self.running == key:
                self.b.emit(
                    "action_confirmed",
                    {"attempt_key": self.attempts[key]["_key"], "at_ns": t_ns},
                    t_ns,
                )
        elif kind == "trial_resolved":
            self._end_running()
            self._resolve(event)
        elif kind == "radio_interrupted":
            self.b.emit(
                "radio_status",
                {"state": "interrupted", "detail": str(event.get("reason", ""))},
                t_ns,
            )
        elif kind == "session_resumed":
            self._end_running()
            self.b.emit(
                "session_opened",
                {
                    "boot_id": str(event.get("host_boot_id") or "unknown"),
                    "host": "unknown",
                    "resumed": True,
                },
                t_ns,
            )
        elif kind == "protocol_revised":
            self._end_running()
            self._revise(event, t_ns)
        elif kind == "attempt_invalidated_on_resume":
            pass  # the attempt's own status already says invalid

    def _resolve(self, event: dict[str, Any]) -> None:
        disposition = event.get("disposition")
        trial = int(event["trial_ordinal"])
        attempt = self.b.state.undecided_attempt
        if attempt is not None and attempt.trial == trial:
            status = self.attempts[(attempt.trial, attempt.number)].get("status")
            if disposition == "accepted" and status == "accepted":
                self._decide("accepted")
                return
            if disposition == "skipped":
                self._decide("skipped")
                return
            self._decide("rejected")
        current = self.b.state.current_trial
        if disposition == "skipped" and current is not None and current.trial == trial:
            self.b.emit("trial_skipped", {"trial": trial}, self.last_t)
        elif disposition == "accepted" and trial not in self.b.state.resolved:
            raise LegacyError(f"trial {trial} was resolved without an accepted attempt")

    def _revise(self, event: dict[str, Any], t_ns: int) -> None:
        number = int(event["revision"])
        source = self.revisions[number]
        revised = protocol_from_mapping(source)
        keep = int(event.get("effective_from_trial", 1)) - 1
        state = self.b.state
        self._decide_pending()
        self.b.emit(
            "plan_revised",
            {
                "version": state.plan_version + 1,
                "base_version": state.plan_version,
                "keep": keep,
                "trials": [t.to_dict() for t in initial_plan(revised)[keep:]],
                "reason": str(event.get("note") or "revised while recording"),
                "changes": list(event.get("changes") or []),
            },
            t_ns,
        )

    def finish(self, manifest: dict[str, Any]) -> None:
        self._end_running()
        # Attempts whose events were lost (the old event log was written in
        # batches) are replayed from their attempt.json, in trial order.
        for key in sorted(k for k in self.attempts if k not in self.started):
            record = self.attempts[key]
            self.last_t = max(self.last_t, int(record["started_monotonic_ns"]))
            self._start(key, int(record["started_monotonic_ns"]))
            self._end_running()
            status = record.get("status")
            if status in ("accepted", "skipped"):
                self._decide(status)
        self._end_running()
        attempt = self.b.state.undecided_attempt
        if attempt is not None:
            status = self.attempts[(attempt.trial, attempt.number)].get("status")
            if status in ("accepted", "rejected", "skipped"):
                self._decide(status)
        if (
            manifest.get("status") in ("complete", "ended")
            and self.b.state.active_attempt is None
        ):
            self.b.emit(
                "session_paused",
                {"reason": f"schema-2 session {manifest['status']}"},
                int(manifest.get("ended_monotonic_ns") or self.last_t),
            )


def convert_to_archive(
    source: Path,
    destination: Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Converted:
    """Write the format-3 archive of a schema-2 session.

    The journals and media are copied, the replaced manifests are left out and
    the new log is added. The archive is published only after its frame tables
    equal those of the source.

    Raises:
        LegacyError: The session cannot be converted.
        StorageError: The archive could not be written or verified.
    """
    report = progress or (lambda _message: None)
    report(f"Replaying {Path(source).name}")
    converted = convert_legacy(source)
    overrides: dict[str, bytes | None] = {name: None for name in converted.drop}
    overrides[LOG_NAME] = converted.log
    report("Writing and verifying the archive")
    native.storage_archive_session(
        str(source), str(destination), drop_derived=True, overrides=overrides
    )
    return converted
