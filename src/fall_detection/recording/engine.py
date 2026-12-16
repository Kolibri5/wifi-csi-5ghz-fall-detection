"""The collection engine: the only code that changes a recording session.

:class:`SessionCore` turns operator commands, timer deadlines and input health
into log events. Every event is written durably *before* it changes the
in-memory state, so the state shown to the operator is always what a restart
would replay. :meth:`SessionCore.check` is the single rule book: it decides
whether a command is allowed, and :meth:`allowed` (which the windows use to
enable buttons) is derived from it.

Phase deadlines are anchored to the scheduled start of each phase, never to
when a timer happened to fire, so a slow wake-up cannot lengthen a phase.

:class:`EngineThread` runs one core on a dedicated thread. Windows and input
adapters only :meth:`~EngineThread.submit` messages; snapshots come back
through a callback. Nothing else touches the core, so there are no locks.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from ..protocol.model import Scenario
from .events import attempt_key, scenario_to_dict
from .log import LogWriteError, LogWriter
from .plan import Revision
from .state import SessionState, apply

LOGGER = logging.getLogger(__name__)

# -- messages -------------------------------------------------------------


@dataclass(frozen=True)
class StartTrial:
    """Start the next attempt of the current trial."""


@dataclass(frozen=True)
class ConfirmAction:
    """The operator saw the performer do the action."""


@dataclass(frozen=True)
class Abort:
    """Invalidate the running attempt."""


@dataclass(frozen=True)
class Accept:
    """Keep the attempt waiting for a decision."""


@dataclass(frozen=True)
class Retry:
    """Reject the attempt and record the trial again."""


@dataclass(frozen=True)
class Skip:
    """Resolve the current trial without an accepted attempt."""


@dataclass(frozen=True)
class RevisePlan:
    """Replace the unlocked tail of the plan."""

    revision: Revision
    reason: str


@dataclass(frozen=True)
class AddNote:
    """Attach an operator note to the current trial or attempt."""

    text: str


@dataclass(frozen=True)
class Close:
    """Pause the session; the engine stops afterwards."""

    reason: str = "closed by the operator"


@dataclass(frozen=True)
class _PrepareClose:
    """Stop starting attempts while inputs flush their final events."""

    ready: threading.Event


@dataclass(frozen=True)
class DisableVideo:
    """Continue without the camera (it stays off for the rest of this run)."""


@dataclass(frozen=True)
class InputHealth:
    """Readiness of one input.

    Attributes:
        level: ``ok``, ``warn``, ``error`` or ``off`` (input not used).
        detail: One-line description.
        items: ``(name, level, detail)`` of sub-items, such as receivers.
    """

    level: str = "error"
    detail: str = "waiting"
    items: tuple[tuple[str, str, str], ...] = ()

    @property
    def usable(self) -> bool:
        """Whether the input allows a trial to start."""
        return self.level in ("ok", "warn", "off")


@dataclass(frozen=True)
class HealthReport:
    """Latest health of the radio or the video input."""

    source: str
    health: InputHealth


@dataclass(frozen=True)
class RadioInterrupted:
    """The radio run stopped; an attempt in progress is no longer valid."""

    reason: str


@dataclass(frozen=True)
class VideoSegment:
    """The video worker opened or closed a segment file."""

    payload: dict[str, Any]


Command = StartTrial | ConfirmAction | Abort | Accept | Retry | Skip | RevisePlan
USER_COMMANDS = (StartTrial, ConfirmAction, Abort, Accept, Retry, Skip)


# -- ports ----------------------------------------------------------------


class RadioPort(Protocol):
    """What the engine needs from the radio."""

    def quality(self, start_ns: int, end_ns: int) -> dict[str, Any]:
        """Return ``{"coverage": {receiver: fraction}, ...}`` for a window."""
        ...


class VideoPort(Protocol):
    """What the engine needs from the camera recorder."""

    def set_gate(self, open_: bool) -> None:
        """Start or stop writing camera frames; must not block."""
        ...


# -- configuration and runtime state --------------------------------------


def needs_confirmation(config: EngineConfig, scenario: Scenario) -> bool:
    """Whether a trial of ``scenario`` must be confirmed during its action.

    Args:
        config: Engine policy; guided sessions require confirmation.
        scenario: Trial scenario; ``confirmation_required: false`` in its
            attributes waives confirmation for that scenario only.

    Returns:
        True when the operator must press Confirm action in time.
    """
    return config.confirmation_required and bool(
        scenario.attributes.get("confirmation_required", True)
    )


@dataclass(frozen=True)
class EngineConfig:
    """Policy settings of one engine.

    Attributes:
        confirmation_required: Guided trials need Confirm action in time.
        auto: Continuous mode; trials start, end and are accepted on their own.
        quality_grace_s: Wait after an attempt before measuring receiver coverage.
        video_tail_s: Keep recording video this long after an attempt.
        coverage_warning: Coverage below this fraction is a warning.
        debounce_s: Ignore operator commands this soon after a state change.
        disk_warn_bytes: Free space below this is a warning.
        disk_block_bytes: Free space below this blocks new trials.
        disk_check_s: Interval between free-space checks.
    """

    confirmation_required: bool = True
    auto: bool = False
    quality_grace_s: float = 1.0
    video_tail_s: float = 2.0
    coverage_warning: float = 0.7
    debounce_s: float = 0.4
    disk_warn_bytes: int = 5_000_000_000
    disk_block_bytes: int = 1_000_000_000
    disk_check_s: float = 2.0


@dataclass(frozen=True)
class Runtime:
    """State that lives only while the engine runs (not in the log).

    Attributes:
        radio: Radio health.
        video: Video health (``off`` without a camera).
        disk: Free-space health.
        deadline_ns: End of the running phase.
        pending_quality: ``(attempt_key, start_ns, end_ns, due_ns)`` to measure.
        video_close_ns: When to stop writing video frames.
        video_lost: Attempt keys during which the camera was not usable.
        accept_armed_ns: Until when a second Accept keeps an attempt with warnings.
        changed_ns: Time of the last state change, for the press debounce.
        fault: Why the session can no longer be written, if so.
        message: Last notice for the operator.
        message_id: Increases with every new notice.
        closed: The session is paused and the engine has stopped.
    """

    radio: InputHealth = InputHealth()
    video: InputHealth = InputHealth("off", "no camera")
    disk: InputHealth = InputHealth("ok", "not checked")
    deadline_ns: int | None = None
    pending_quality: tuple[tuple[str, int, int, int], ...] = ()
    video_close_ns: int | None = None
    video_lost: frozenset[str] = frozenset()
    accept_armed_ns: int | None = None
    changed_ns: int = 0
    fault: str | None = None
    message: str = ""
    message_id: int = 0
    closed: bool = False
    closing: bool = False

    @property
    def inputs_ready(self) -> bool:
        """Whether every input allows a trial to start."""
        return (
            self.radio.usable
            and self.video.usable
            and self.disk.level != "error"
            and self.fault is None
        )


@dataclass(frozen=True)
class Snapshot:
    """Immutable picture of the engine for the windows."""

    state: SessionState
    runtime: Runtime
    config: EngineConfig
    now_ns: int
    allowed: frozenset[type] = field(default_factory=frozenset)


class _Fault(Exception):
    """Internal: the log could not be written."""


# -- core -------------------------------------------------------------------


class SessionCore:
    """Commands, deadlines and health of one open session.

    Args:
        writer: Open writer of the session log.
        state: State replayed from the events already in the log.
        config: Engine policy.
        radio: Radio port, or None (coverage is then not measured).
        video: Video port, or None without a camera.
        disk_path: Directory whose free space is checked.
        free_bytes: Free-space probe, replaceable in tests.
    """

    def __init__(
        self,
        writer: LogWriter,
        state: SessionState,
        config: EngineConfig,
        *,
        radio: RadioPort | None = None,
        video: VideoPort | None = None,
        disk_path: Path | None = None,
        free_bytes: Callable[[Path], int] | None = None,
    ) -> None:
        self.writer = writer
        self.state = state
        self.config = config
        self.radio = radio
        self.video = video
        self.disk_path = disk_path
        self._free_bytes = free_bytes or (lambda path: shutil.disk_usage(path).free)
        self.runtime = Runtime(
            video=InputHealth("error", "starting camera")
            if video is not None
            else InputHealth("off", "no camera")
        )
        self._disk_due_ns = 0
        self._radio_level: str | None = None
        self._video_level: str | None = None

    # -- opening ------------------------------------------------------------

    def open(self, now_ns: int, *, resumed: bool) -> None:
        """Record that a collector opened the session.

        An attempt left running by a crash ends as ``incomplete`` at the last
        time the log was written, and then waits for Retry or Skip.
        """
        self._guard(self._open, now_ns, resumed)

    def _open(self, now_ns: int, resumed: bool) -> None:
        running = self.state.active_attempt
        if running is not None:
            self._emit(
                "attempt_ended",
                {
                    "attempt_key": running.key,
                    "outcome": "incomplete",
                    "reason": "the collector stopped during the attempt",
                    "at_ns": max(self.state.last_t_ns, running.started_ns),
                },
                now_ns,
            )
        undecided = self.state.undecided_attempt
        if undecided is not None and undecided.quality is None:
            # The radio history of that attempt is gone after a restart.
            self._emit(
                "attempt_quality",
                {
                    "attempt_key": undecided.key,
                    "coverage": {},
                    "warnings": [
                        "coverage was not measured because the collector restarted"
                    ],
                },
                now_ns,
            )
        self._emit(
            "session_opened",
            {"boot_id": _boot_id(), "host": socket.gethostname(), "resumed": resumed},
            now_ns,
        )
        self._check_disk(now_ns, force=True)
        self._changed(now_ns)

    # -- rules ----------------------------------------------------------------

    def check(self, command: object, now_ns: int) -> str | None:
        """Return why ``command`` is not allowed now, or None if it is."""
        state, runtime = self.state, self.runtime
        if runtime.closed:
            return "the session is closed"
        if isinstance(command, Close):
            return None
        if runtime.closing:
            return "the session is closing"
        if runtime.fault is not None:
            return f"the session cannot be written: {runtime.fault}"
        if isinstance(command, AddNote):
            return None if command.text.strip() else "the note is empty"
        active = state.active_attempt
        undecided = state.undecided_attempt
        if isinstance(command, StartTrial):
            if active is not None:
                return "an attempt is already running"
            if undecided is not None:
                return "accept, retry or skip the last attempt first"
            if state.current_trial is None:
                return "every trial is resolved"
            if not runtime.inputs_ready:
                return "waiting for: " + ", ".join(self._blocking_inputs())
            return None
        if isinstance(command, ConfirmAction):
            if active is None or active.phase != "action":
                return "the action can only be confirmed during the action"
            if active.action_confirmed_ns is not None:
                return "the action is already confirmed"
            return None
        if isinstance(command, Abort):
            return None if active is not None else "no attempt is running"
        if isinstance(command, Accept):
            if undecided is None:
                return "no attempt is waiting for a decision"
            if undecided.outcome != "completed":
                return "an attempt that did not complete cannot be accepted"
            if not self.config.auto and self._quality_pending(undecided.key):
                return "still measuring receiver coverage"
            return None
        if isinstance(command, Retry):
            return None if undecided is not None else "no attempt to retry"
        if isinstance(command, Skip):
            if active is not None:
                return "abort the running attempt first"
            if undecided is None and state.current_trial is None:
                return "every trial is resolved"
            return None
        if isinstance(command, RevisePlan):
            if active is not None:
                return "the plan can only be edited between trials"
            if command.revision.base_version != state.plan_version:
                return "the plan changed while you edited it; open the editor again"
            if command.revision.keep != state.locked_count:
                return "the locked trials changed; open the editor again"
            return None
        return f"unknown command {type(command).__name__}"

    def allowed(self, now_ns: int) -> frozenset[type]:
        """Command types :meth:`check` allows now (user commands only)."""
        return frozenset(
            kind for kind in USER_COMMANDS if self.check(kind(), now_ns) is None
        )

    def _blocking_inputs(self) -> list[str]:
        runtime = self.runtime
        blocking = []
        if not runtime.radio.usable:
            blocking.append(f"radio ({runtime.radio.detail})")
        if not runtime.video.usable:
            blocking.append(f"camera ({runtime.video.detail})")
        if runtime.disk.level == "error":
            blocking.append(f"disk ({runtime.disk.detail})")
        return blocking or ["inputs"]

    def _quality_pending(self, key: str) -> bool:
        return any(item[0] == key for item in self.runtime.pending_quality)

    # -- message handling -------------------------------------------------------

    def handle(self, message: object, now_ns: int) -> None:
        """Apply one message; failures become a fault instead of an exception."""
        self._guard(self._handle, message, now_ns)

    def _guard(self, function: Callable[..., None], *args: Any) -> None:
        try:
            function(*args)
        except _Fault:
            pass
        except Exception as exc:
            LOGGER.exception("collection engine failure")
            self.runtime = replace(
                self.runtime,
                fault=f"internal error: {exc}",
                message=f"internal error: {exc}",
                message_id=self.runtime.message_id + 1,
            )

    def _handle(self, message: object, now_ns: int) -> None:
        if isinstance(message, _PrepareClose):
            try:
                self.runtime = replace(self.runtime, closing=True)
                if self.runtime.fault is None:
                    if self.state.active_attempt is not None:
                        self._end(
                            "incomplete",
                            "the session was closed during the attempt",
                            now_ns,
                            now_ns,
                        )
                    self._measure_now(now_ns)
                if self.video is not None:
                    self.video.set_gate(False)
            finally:
                message.ready.set()
        elif isinstance(message, HealthReport):
            self._health(message, now_ns)
        elif isinstance(message, RadioInterrupted):
            self._radio_interrupted(message.reason, now_ns)
        elif isinstance(message, DisableVideo):
            if self.video is not None:
                self.video.set_gate(False)
            self.video = None
            self.runtime = replace(
                self.runtime,
                video=InputHealth("off", "camera turned off by the operator"),
            )
            if self.runtime.fault is None and not self.runtime.closed:
                self._emit(
                    "video_status",
                    {"state": "off", "detail": "camera turned off by the operator"},
                    now_ns,
                )
        elif isinstance(message, VideoSegment):
            if self.runtime.fault is None and not self.runtime.closed:
                self._emit("video_segment", message.payload, now_ns)
        elif message is None:
            pass
        else:
            self._command(message, now_ns)
        self.tick(now_ns)

    def _command(self, command: object, now_ns: int) -> None:
        reason = self.check(command, now_ns)
        debounced = isinstance(command, USER_COMMANDS) and not isinstance(
            command, Abort
        )
        if (
            reason is None
            and debounced
            and now_ns - self.runtime.changed_ns < self.config.debounce_s * 1e9
        ):
            reason = "ignored a repeated press"
        if reason is not None:
            self._notice(reason)
            return
        if isinstance(command, StartTrial):
            self._start(now_ns)
        elif isinstance(command, ConfirmAction):
            self._confirm(now_ns)
        elif isinstance(command, Abort):
            self._end("invalid", "aborted by the operator", now_ns, now_ns)
        elif isinstance(command, Accept):
            self._accept(now_ns)
        elif isinstance(command, Retry):
            self._decide("rejected", now_ns)
        elif isinstance(command, Skip):
            self._skip(now_ns)
        elif isinstance(command, RevisePlan):
            self._revise(command, now_ns)
        elif isinstance(command, AddNote):
            self._note(command.text.strip(), now_ns)
        elif isinstance(command, Close):
            self._close(command.reason, now_ns)

    # -- transitions -------------------------------------------------------------

    def _start(self, now_ns: int) -> None:
        trial = self.state.current_trial
        assert trial is not None
        number = self.state.attempt_count(trial.trial) + 1
        key = attempt_key(trial.trial, trial.scenario.id, number)
        scenario = trial.scenario
        self._emit(
            "attempt_started",
            {
                "attempt_key": key,
                "trial": trial.trial,
                "attempt": number,
                "repetition": trial.repetition,
                "scenario": scenario_to_dict(scenario),
                "at_ns": now_ns,
            },
            now_ns,
        )
        if self.video is not None:
            self.video.set_gate(True)
        self.runtime = replace(self.runtime, video_close_ns=None, accept_armed_ns=None)
        if scenario.countdown_seconds > 0:
            self._phase(key, "countdown", now_ns, now_ns, scenario.countdown_seconds)
        else:
            self._phase(key, "action", now_ns, now_ns, scenario.action_seconds)
        self._changed(now_ns)

    def _phase(
        self, key: str, name: str, at_ns: int, now_ns: int, seconds: float
    ) -> None:
        self._emit("phase", {"attempt_key": key, "phase": name, "at_ns": at_ns}, now_ns)
        self.runtime = replace(self.runtime, deadline_ns=at_ns + _ns(seconds))

    def _confirm(self, now_ns: int) -> None:
        attempt = self.state.active_attempt
        assert attempt is not None
        self._emit(
            "action_confirmed", {"attempt_key": attempt.key, "at_ns": now_ns}, now_ns
        )
        if attempt.scenario.recovery_seconds > 0:
            self._phase(
                attempt.key,
                "recovery",
                now_ns,
                now_ns,
                attempt.scenario.recovery_seconds,
            )
        else:
            self._end("completed", None, now_ns, now_ns)
        self._changed(now_ns)

    def tick(self, now_ns: int) -> None:
        """Process every deadline that has passed by ``now_ns``."""
        self._guard(self._tick, now_ns)

    def _tick(self, now_ns: int) -> None:
        if self.runtime.closed:
            return
        self._check_disk(now_ns)
        if self.runtime.fault is not None:
            return
        while True:
            attempt = self.state.active_attempt
            deadline = self.runtime.deadline_ns
            if attempt is None or deadline is None or now_ns < deadline:
                break
            scenario = attempt.scenario
            if attempt.phase == "countdown":
                self._phase(
                    attempt.key, "action", deadline, now_ns, scenario.action_seconds
                )
            elif attempt.phase == "action":
                if (
                    needs_confirmation(self.config, scenario)
                    and attempt.action_confirmed_ns is None
                ):
                    self._end(
                        "invalid",
                        "the action was not confirmed before its time ran out",
                        deadline,
                        now_ns,
                    )
                elif scenario.recovery_seconds > 0:
                    self._phase(
                        attempt.key,
                        "recovery",
                        deadline,
                        now_ns,
                        scenario.recovery_seconds,
                    )
                else:
                    self._end("completed", None, deadline, now_ns)
            else:
                self._end("completed", None, deadline, now_ns)
            self._changed(now_ns)
        self._measure_due(now_ns)
        close = self.runtime.video_close_ns
        if close is not None and now_ns >= close:
            self.runtime = replace(self.runtime, video_close_ns=None)
            if self.video is not None and not self.config.auto:
                self.video.set_gate(False)
        if self.config.auto:
            self._drive(now_ns)

    def _end(self, outcome: str, reason: str | None, at_ns: int, now_ns: int) -> None:
        attempt = self.state.active_attempt
        assert attempt is not None
        self._emit(
            "attempt_ended",
            {
                "attempt_key": attempt.key,
                "outcome": outcome,
                "reason": reason,
                "at_ns": at_ns,
            },
            now_ns,
        )
        due = at_ns + _ns(self.config.quality_grace_s)
        self.runtime = replace(
            self.runtime,
            deadline_ns=None,
            pending_quality=(
                *self.runtime.pending_quality,
                (attempt.key, attempt.started_ns, at_ns, due),
            ),
            video_close_ns=at_ns + _ns(self.config.video_tail_s),
        )
        self._changed(now_ns)

    def _measure_due(self, now_ns: int) -> None:
        for item in self.runtime.pending_quality:
            key, start_ns, end_ns, due_ns = item
            if now_ns < due_ns:
                continue
            measured: dict[str, Any] = {}
            if self.radio is not None:
                try:
                    measured = dict(self.radio.quality(start_ns, end_ns))
                except Exception as exc:  # noqa: BLE001 - coverage is advisory
                    measured = {"error": str(exc)}
            coverage = {
                str(name): float(value)
                for name, value in dict(measured.pop("coverage", {})).items()
            }
            warnings = [
                f"{name} delivered {value:.0%} of the expected frames"
                for name, value in sorted(coverage.items())
                if value < self.config.coverage_warning
            ]
            if "error" in measured:
                warnings.append(f"coverage could not be measured: {measured['error']}")
            if key in self.runtime.video_lost:
                warnings.append("the camera was not recording during the attempt")
            self._emit(
                "attempt_quality",
                {
                    "attempt_key": key,
                    "coverage": coverage,
                    "warnings": warnings,
                    **{k: v for k, v in measured.items() if k != "error"},
                },
                now_ns,
            )
            self.runtime = replace(
                self.runtime,
                pending_quality=tuple(
                    entry for entry in self.runtime.pending_quality if entry != item
                ),
                video_lost=self.runtime.video_lost - {key},
            )

    def _accept(self, now_ns: int) -> None:
        attempt = self.state.undecided_attempt
        assert attempt is not None
        warnings = list((attempt.quality or {}).get("warnings", ()))
        armed = self.runtime.accept_armed_ns
        if warnings and not self.config.auto and (armed is None or now_ns > armed):
            self.runtime = replace(self.runtime, accept_armed_ns=now_ns + _ns(4.0))
            self._notice(
                "press Accept again to keep this attempt despite: "
                + "; ".join(warnings)
            )
            return
        self._decide("accepted", now_ns)

    def _decide(self, decision: str, now_ns: int) -> None:
        attempt = self.state.undecided_attempt
        assert attempt is not None
        self._emit(
            "attempt_decided",
            {"attempt_key": attempt.key, "decision": decision},
            now_ns,
        )
        self.runtime = replace(self.runtime, accept_armed_ns=None)
        self._changed(now_ns)

    def _skip(self, now_ns: int) -> None:
        if self.state.undecided_attempt is not None:
            self._decide("skipped", now_ns)
            return
        trial = self.state.current_trial
        assert trial is not None
        self._emit("trial_skipped", {"trial": trial.trial}, now_ns)
        self._changed(now_ns)

    def _revise(self, command: RevisePlan, now_ns: int) -> None:
        payload = command.revision.payload(
            command.reason.strip() or "edited by the operator"
        )
        self._emit("plan_revised", payload, now_ns)
        self._notice("plan revised: " + ("; ".join(payload["changes"]) or "no changes"))
        self._changed(now_ns)

    def _note(self, text: str, now_ns: int) -> None:
        current = self.state.current_trial
        last = self.state.last_attempt
        key = (
            last.key
            if last is not None and current and last.trial == current.trial
            else None
        )
        self._emit(
            "note",
            {
                "text": text,
                "trial": current.trial if current else None,
                "attempt_key": key,
            },
            now_ns,
        )
        self._notice("note saved")

    def _close(self, reason: str, now_ns: int) -> None:
        if self.runtime.fault is None:
            if self.state.active_attempt is not None:
                self._end(
                    "incomplete",
                    "the session was closed during the attempt",
                    now_ns,
                    now_ns,
                )
            self._measure_now(now_ns)
            self._emit("session_paused", {"reason": reason}, now_ns)
        if self.video is not None:
            self.video.set_gate(False)
        self.runtime = replace(self.runtime, closed=True, deadline_ns=None)
        self.writer.close()

    def _measure_now(self, now_ns: int) -> None:
        """Measure every pending coverage now, before the session pauses."""
        self.runtime = replace(
            self.runtime,
            pending_quality=tuple(
                (key, start, end, min(due, now_ns))
                for key, start, end, due in self.runtime.pending_quality
            ),
        )
        self._measure_due(now_ns)

    def _drive(self, now_ns: int) -> None:
        """Continuous mode: accept, retry and start trials without the operator."""
        if self.runtime.closing:
            return
        undecided = self.state.undecided_attempt
        if undecided is not None:
            self._decide(
                "accepted" if undecided.outcome == "completed" else "rejected", now_ns
            )
        if (
            self.state.active_attempt is None
            and self.state.current_trial is not None
            and self.check(StartTrial(), now_ns) is None
        ):
            self._start(now_ns)

    # -- inputs ----------------------------------------------------------------------

    def _health(self, report: HealthReport, now_ns: int) -> None:
        if report.source == "radio":
            self.runtime = replace(self.runtime, radio=report.health)
            self._log_level("radio_status", "_radio_level", report.health, now_ns)
        elif report.source == "video":
            if self.video is None:
                return  # the camera was turned off; late reports are ignored
            self.runtime = replace(self.runtime, video=report.health)
            self._log_level("video_status", "_video_level", report.health, now_ns)
            attempt = self.state.active_attempt
            if attempt is not None and not report.health.usable:
                self.runtime = replace(
                    self.runtime, video_lost=self.runtime.video_lost | {attempt.key}
                )
        else:
            raise ValueError(f"unknown health source {report.source!r}")

    def _log_level(
        self, event_type: str, attribute: str, health: InputHealth, now_ns: int
    ) -> None:
        state = "ok" if health.usable else "lost"
        if getattr(self, attribute) != state:
            setattr(self, attribute, state)
            if self.runtime.fault is None and not self.runtime.closed:
                self._emit(
                    event_type, {"state": state, "detail": health.detail}, now_ns
                )

    def _radio_interrupted(self, reason: str, now_ns: int) -> None:
        if self.runtime.fault is not None or self.runtime.closed:
            return
        self._emit("radio_status", {"state": "interrupted", "detail": reason}, now_ns)
        self._radio_level = "lost"
        self.runtime = replace(
            self.runtime, radio=InputHealth("error", f"radio interrupted: {reason}")
        )
        if self.state.active_attempt is not None:
            self._end("invalid", f"radio interrupted: {reason}", now_ns, now_ns)
            self._notice(f"radio interrupted ({reason}); the attempt is invalid")

    def _check_disk(self, now_ns: int, *, force: bool = False) -> None:
        if self.disk_path is None or (not force and now_ns < self._disk_due_ns):
            return
        self._disk_due_ns = now_ns + _ns(self.config.disk_check_s)
        try:
            free = self._free_bytes(self.disk_path)
        except OSError as exc:
            health = InputHealth("error", f"cannot check free space: {exc}")
        else:
            gigabytes = f"{free / 1e9:.1f} GB free"
            if free < self.config.disk_block_bytes:
                health = InputHealth("error", gigabytes)
            elif free < self.config.disk_warn_bytes:
                health = InputHealth("warn", gigabytes)
            else:
                health = InputHealth("ok", gigabytes)
        self.runtime = replace(self.runtime, disk=health)

    # -- plumbing ------------------------------------------------------------------------

    def _emit(self, event_type: str, data: dict[str, Any], now_ns: int) -> None:
        """Write one event, then apply it; a write failure becomes a fault."""
        try:
            event = self.writer.append(event_type, data, t_ns=now_ns)
        except LogWriteError as exc:
            self.runtime = replace(
                self.runtime,
                fault=str(exc),
                deadline_ns=None,
                message=f"recording stopped: {exc}",
                message_id=self.runtime.message_id + 1,
            )
            raise _Fault from exc
        self.state = apply(self.state, event)

    def _notice(self, message: str) -> None:
        self.runtime = replace(
            self.runtime, message=message, message_id=self.runtime.message_id + 1
        )

    def _changed(self, now_ns: int) -> None:
        self.runtime = replace(self.runtime, changed_ns=now_ns)

    def next_wakeup_ns(self) -> int | None:
        """Earliest time :meth:`tick` has work to do."""
        if self.runtime.closed:
            return None
        times = [self.runtime.deadline_ns, self.runtime.video_close_ns]
        times += [item[3] for item in self.runtime.pending_quality]
        if self.disk_path is not None:
            times.append(self._disk_due_ns)
        valid = [value for value in times if value is not None]
        return min(valid) if valid else None

    def snapshot(self, now_ns: int) -> Snapshot:
        """Return an immutable picture of the session for the windows."""
        return Snapshot(
            self.state, self.runtime, self.config, now_ns, self.allowed(now_ns)
        )


def _ns(seconds: float) -> int:
    return round(seconds * 1e9)


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return f"unknown-{os.getpid()}"


# -- thread -----------------------------------------------------------------------------


class EngineThread:
    """Run one :class:`SessionCore` on its own thread.

    Args:
        core: Core to run; nothing else may use it afterwards.
        on_snapshot: Called on the engine thread after every change.
        clock_ns: Monotonic clock.
    """

    def __init__(
        self,
        core: SessionCore,
        on_snapshot: Callable[[Snapshot], None],
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._core = core
        self._on_snapshot = on_snapshot
        self._clock_ns = clock_ns
        self._queue: queue.Queue[object] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="collection-engine", daemon=True
        )
        self._stopped = threading.Event()

    def start(self, *, resumed: bool) -> None:
        """Open the session and start processing messages."""
        self._core.open(self._clock_ns(), resumed=resumed)
        self._publish()
        self._thread.start()

    def submit(self, message: object) -> None:
        """Queue a command, health report or segment notice; never blocks."""
        if not self._stopped.is_set():
            self._queue.put(message)

    def close(
        self, reason: str = "closed by the operator", timeout: float = 10.0
    ) -> bool:
        """Pause the session and wait for the engine to stop.

        Returns:
            Whether the engine stopped within ``timeout``.
        """
        self.submit(Close(reason))
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def prepare_close(self, timeout: float = 10.0) -> bool:
        """Stop trials, retaining the writer until radio and video have flushed."""
        if self._stopped.is_set():
            return True
        ready = threading.Event()
        self.submit(_PrepareClose(ready))
        return ready.wait(timeout)

    @property
    def running(self) -> bool:
        """Whether the engine thread is alive."""
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            while not self._core.runtime.closed:
                wake = self._core.next_wakeup_ns()
                timeout = None
                if wake is not None:
                    timeout = max(0.0, (wake - self._clock_ns()) / 1e9)
                try:
                    message = self._queue.get(timeout=timeout)
                except queue.Empty:
                    message = None
                self._core.handle(message, self._clock_ns())
                self._publish()
        finally:
            self._stopped.set()
            self._publish()

    def _publish(self) -> None:
        try:
            self._on_snapshot(self._core.snapshot(self._clock_ns()))
        except Exception:
            LOGGER.exception("snapshot subscriber failed")
