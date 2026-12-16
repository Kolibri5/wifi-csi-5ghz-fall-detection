"""Durable session state, derived only by replaying the session log.

:func:`apply` is a pure function from a state and one event to the next state.
It also checks that the event is allowed at that point, so a log that the
engine could not have written is reported as corrupt instead of being silently
reinterpreted. The collector, the session viewer and analysis all derive
attempts, phases and progress from this one function.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from ..protocol.model import Scenario
from .events import PHASES, Event, scenario_from_dict, thaw
from .plan import PlannedTrial


class StateError(ValueError):
    """Raised when an event is not allowed in the current state."""


@dataclass(frozen=True)
class AttemptRecord:
    """One recorded attempt of a trial.

    Attributes:
        key: Attempt key ``trials/<NNN>_<slug>/attempt_<NN>``.
        trial: Permanent trial number.
        number: Attempt number within the trial, from 1.
        repetition: Repetition of the trial's scenario.
        scenario: What the performer was asked to do.
        started_ns: Start of the attempt window (host monotonic).
        phases: ``(phase, start_ns)`` in order.
        action_confirmed_ns: When the operator confirmed the action, if ever.
        ended_ns: End of the attempt window; None while it runs.
        outcome: ``completed``, ``invalid`` or ``incomplete`` once ended.
        reason: Why an attempt is invalid or incomplete.
        quality: ``attempt_quality`` payload, once measured.
        decision: ``accepted``, ``rejected`` or ``skipped`` once decided.
        extra: Additional payload of the start and end events.
    """

    key: str
    trial: int
    number: int
    repetition: int
    scenario: Scenario
    started_ns: int
    phases: tuple[tuple[str, int], ...] = ()
    action_confirmed_ns: int | None = None
    ended_ns: int | None = None
    outcome: str | None = None
    reason: str | None = None
    quality: Mapping[str, Any] | None = None
    decision: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        """Whether the attempt is still running."""
        return self.ended_ns is None

    @property
    def phase(self) -> str | None:
        """Current (or last) phase."""
        return self.phases[-1][0] if self.phases else None

    @property
    def status(self) -> str:
        """Summary status used by readers.

        ``recording`` while running; ``invalid`` or ``incomplete`` when the
        attempt did not complete; otherwise the decision, or ``undecided``.
        """
        if self.active:
            return "recording"
        if self.outcome in ("invalid", "incomplete"):
            return str(self.outcome)
        return self.decision or "undecided"


@dataclass(frozen=True)
class SessionState:
    """Everything the log says about a session.

    Attributes:
        session_id: Session id.
        mode: ``guided`` or ``continuous``.
        created: Payload of ``session_created``.
        plan_version: Version of the current plan, from 1.
        plan: Trials in order; locked trials come first.
        next_trial: First unused permanent trial number.
        resolved: Trial number to ``accepted`` or ``skipped``.
        attempts: Attempts in start order.
        open: Whether a collector has the session open (crashed sessions too).
        plan_history: Payloads of every plan event.
        notes: Payloads of ``note`` events.
        last_seq: Sequence number of the last applied event.
        last_t_ns: Monotonic time of the last applied event.
    """

    session_id: str = ""
    mode: str = "guided"
    created: Mapping[str, Any] = field(default_factory=dict)
    plan_version: int = 0
    plan: tuple[PlannedTrial, ...] = ()
    next_trial: int = 1
    resolved: Mapping[int, str] = field(default_factory=dict)
    attempts: tuple[AttemptRecord, ...] = ()
    open: bool = False
    plan_history: tuple[Mapping[str, Any], ...] = ()
    notes: tuple[Mapping[str, Any], ...] = ()
    last_seq: int = 0
    last_t_ns: int = 0

    # -- derived -----------------------------------------------------------

    @property
    def started(self) -> bool:
        """Whether ``session_created`` and the first plan were applied."""
        return bool(self.session_id) and self.plan_version > 0

    @property
    def last_attempt(self) -> AttemptRecord | None:
        """Most recent attempt."""
        return self.attempts[-1] if self.attempts else None

    @property
    def active_attempt(self) -> AttemptRecord | None:
        """The running attempt, if any."""
        last = self.last_attempt
        return last if last is not None and last.active else None

    @property
    def current_index(self) -> int | None:
        """Plan position of the first unresolved trial."""
        for index, trial in enumerate(self.plan):
            if trial.trial not in self.resolved:
                return index
        return None

    @property
    def current_trial(self) -> PlannedTrial | None:
        """First unresolved trial in plan order."""
        index = self.current_index
        return None if index is None else self.plan[index]

    @property
    def undecided_attempt(self) -> AttemptRecord | None:
        """The ended attempt of the current trial still waiting for a decision."""
        last = self.last_attempt
        current = self.current_trial
        if (
            last is not None
            and not last.active
            and last.decision is None
            and current is not None
            and last.trial == current.trial
        ):
            return last
        return None

    @property
    def locked_count(self) -> int:
        """Number of leading plan trials an edit must keep."""
        index = self.current_index
        if index is None:
            return len(self.plan)
        trial = self.plan[index].trial
        return index + (1 if self.attempt_count(trial) else 0)

    @property
    def complete(self) -> bool:
        """Whether every planned trial is resolved."""
        return self.started and self.current_index is None

    def attempt_count(self, trial: int) -> int:
        """Number of attempts recorded for one trial."""
        return sum(1 for attempt in self.attempts if attempt.trial == trial)

    def attempt(self, key: str) -> AttemptRecord:
        """Return an attempt by key.

        Raises:
            KeyError: No such attempt.
        """
        for attempt in reversed(self.attempts):
            if attempt.key == key:
                return attempt
        raise KeyError(key)

    def trial(self, number: int) -> PlannedTrial | None:
        """Return a planned trial by its permanent number."""
        for trial in self.plan:
            if trial.trial == number:
                return trial
        return None

    @property
    def receiver_ids(self) -> dict[str, str]:
        """MAC address to receiver id, as recorded at creation."""
        raw = self.created.get("environment", {}).get("receiver_ids", {})
        return {str(mac).lower(): str(name) for mac, name in dict(raw).items()}


def replay(events: Iterable[Event]) -> SessionState:
    """Fold events into a state.

    Raises:
        StateError: An event is not allowed where it appears.
    """
    state = SessionState()
    for event in events:
        state = apply(state, event)
    return state


def apply(state: SessionState, event: Event) -> SessionState:
    """Return the state after one event.

    Raises:
        StateError: The event is not allowed in ``state``.
    """
    if event.seq != state.last_seq + 1:
        raise StateError(f"event {event.seq} applied after {state.last_seq}")
    if event.type != "session_created" and not state.session_id:
        raise StateError("the log must start with session_created")
    handler = _HANDLERS.get(event.type)
    new = handler(state, event) if handler is not None else state
    return replace(new, last_seq=event.seq, last_t_ns=event.t_ns)


def _fail(event: Event, message: str) -> StateError:
    return StateError(f"event {event.seq} ({event.type}): {message}")


def _session_created(state: SessionState, event: Event) -> SessionState:
    if state.session_id:
        raise _fail(event, "the session already exists")
    if event["schema_version"] != 3:
        raise _fail(event, f"unsupported schema {event['schema_version']}")
    return replace(
        state,
        session_id=event["session_id"],
        mode=event["mode"],
        created=MappingProxyType(thaw(event.data)),
    )


def _plan_set(state: SessionState, event: Event) -> SessionState:
    if state.plan_version:
        raise _fail(event, "the plan is already set")
    if event["version"] != 1:
        raise _fail(event, "the first plan has version 1")
    trials = _trials(event)
    return replace(
        state,
        plan_version=1,
        plan=trials,
        next_trial=max((t.trial for t in trials), default=0) + 1,
        plan_history=(*state.plan_history, MappingProxyType(thaw(event.data))),
    )


def _plan_revised(state: SessionState, event: Event) -> SessionState:
    if not state.plan_version:
        raise _fail(event, "revised before the plan was set")
    if state.active_attempt is not None:
        raise _fail(event, "revised while an attempt runs")
    if event["base_version"] != state.plan_version:
        raise _fail(event, "revision is based on an older plan")
    if event["version"] != state.plan_version + 1:
        raise _fail(event, "revision must increase the version by one")
    if event["keep"] != state.locked_count:
        raise _fail(event, "revision must keep exactly the locked trials")
    tail = _trials(event)
    kept = state.plan[: event["keep"]]
    known = {trial.trial for trial in state.plan}
    for trial in tail:
        if trial.trial not in known and trial.trial < state.next_trial:
            raise _fail(event, f"trial number {trial.trial} was used before")
    plan = (*kept, *tail)
    _unique(event, plan)
    return replace(
        state,
        plan_version=event["version"],
        plan=plan,
        next_trial=max([state.next_trial - 1, *(t.trial for t in plan)]) + 1,
        plan_history=(*state.plan_history, MappingProxyType(thaw(event.data))),
    )


def _trials(event: Event) -> tuple[PlannedTrial, ...]:
    trials = tuple(PlannedTrial.from_dict(item) for item in event["trials"])
    _unique(event, trials)
    return trials


def _unique(event: Event, trials: tuple[PlannedTrial, ...]) -> None:
    numbers = [trial.trial for trial in trials]
    if len(numbers) != len(set(numbers)):
        raise _fail(event, "trial numbers must be unique")


def _attempt_started(state: SessionState, event: Event) -> SessionState:
    if not state.plan_version:
        raise _fail(event, "attempt before the plan was set")
    if state.active_attempt is not None:
        raise _fail(event, "another attempt is running")
    if state.undecided_attempt is not None:
        raise _fail(event, "the previous attempt has no decision")
    current = state.current_trial
    if current is None or current.trial != event["trial"]:
        raise _fail(event, "attempt is not for the current trial")
    if event["attempt"] != state.attempt_count(current.trial) + 1:
        raise _fail(event, "attempt numbers must increase by one")
    if any(attempt.key == event["attempt_key"] for attempt in state.attempts):
        raise _fail(event, "attempt key is already used")
    known = {"attempt_key", "trial", "attempt", "repetition", "scenario", "at_ns"}
    record = AttemptRecord(
        key=event["attempt_key"],
        trial=event["trial"],
        number=event["attempt"],
        repetition=event["repetition"],
        scenario=scenario_from_dict(event["scenario"]),
        started_ns=event["at_ns"],
        extra=MappingProxyType(
            {k: thaw(v) for k, v in event.data.items() if k not in known}
        ),
    )
    return replace(state, attempts=(*state.attempts, record))


def _running(state: SessionState, event: Event) -> AttemptRecord:
    attempt = state.active_attempt
    if attempt is None or attempt.key != event["attempt_key"]:
        raise _fail(event, "no such running attempt")
    return attempt


def _replace_last(state: SessionState, attempt: AttemptRecord) -> SessionState:
    return replace(state, attempts=(*state.attempts[:-1], attempt))


def _phase(state: SessionState, event: Event) -> SessionState:
    attempt = _running(state, event)
    name, at_ns = event["phase"], event["at_ns"]
    if attempt.phase is not None and PHASES.index(name) <= PHASES.index(attempt.phase):
        raise _fail(event, f"{name} cannot follow {attempt.phase}")
    previous = attempt.phases[-1][1] if attempt.phases else attempt.started_ns
    if at_ns < previous:
        raise _fail(event, "phase starts before the previous one")
    if name == "recovery" and attempt.phase != "action":
        raise _fail(event, "recovery must follow the action")
    return _replace_last(
        state, replace(attempt, phases=(*attempt.phases, (name, at_ns)))
    )


def _action_confirmed(state: SessionState, event: Event) -> SessionState:
    attempt = _running(state, event)
    if attempt.phase != "action" or attempt.action_confirmed_ns is not None:
        raise _fail(event, "the action can only be confirmed once, during the action")
    return _replace_last(state, replace(attempt, action_confirmed_ns=event["at_ns"]))


def _attempt_ended(state: SessionState, event: Event) -> SessionState:
    attempt = _running(state, event)
    last_phase = attempt.phases[-1][1] if attempt.phases else attempt.started_ns
    if event["at_ns"] < last_phase:
        raise _fail(event, "attempt ends before its last phase starts")
    known = {"attempt_key", "outcome", "reason", "at_ns"}
    extra = dict(attempt.extra)
    extra.update({k: thaw(v) for k, v in event.data.items() if k not in known})
    return _replace_last(
        state,
        replace(
            attempt,
            ended_ns=event["at_ns"],
            outcome=event["outcome"],
            reason=event["reason"],
            extra=MappingProxyType(extra),
        ),
    )


def _attempt_quality(state: SessionState, event: Event) -> SessionState:
    try:
        attempt = state.attempt(event["attempt_key"])
    except KeyError:
        raise _fail(event, "no such attempt") from None
    if attempt.active:
        raise _fail(event, "quality of a running attempt")
    updated = replace(attempt, quality=MappingProxyType(thaw(event.data)))
    attempts = tuple(updated if a.key == attempt.key else a for a in state.attempts)
    return replace(state, attempts=attempts)


def _attempt_decided(state: SessionState, event: Event) -> SessionState:
    attempt = state.undecided_attempt
    if attempt is None or attempt.key != event["attempt_key"]:
        raise _fail(event, "no attempt is waiting for this decision")
    decision = event["decision"]
    if decision == "accepted" and attempt.outcome != "completed":
        raise _fail(event, "only a completed attempt can be accepted")
    state = _replace_last(state, replace(attempt, decision=decision))
    if decision in ("accepted", "skipped"):
        state = replace(
            state,
            resolved=MappingProxyType({**state.resolved, attempt.trial: decision}),
        )
    return state


def _trial_skipped(state: SessionState, event: Event) -> SessionState:
    current = state.current_trial
    if current is None or current.trial != event["trial"]:
        raise _fail(event, "only the current trial can be skipped")
    if state.active_attempt is not None or state.undecided_attempt is not None:
        raise _fail(event, "decide the attempt instead of skipping the trial")
    return replace(
        state, resolved=MappingProxyType({**state.resolved, current.trial: "skipped"})
    )


def _session_opened(state: SessionState, event: Event) -> SessionState:
    return replace(state, open=True)


def _session_paused(state: SessionState, event: Event) -> SessionState:
    if state.active_attempt is not None:
        raise _fail(event, "paused while an attempt runs")
    return replace(state, open=False)


def _note(state: SessionState, event: Event) -> SessionState:
    return replace(
        state,
        notes=(*state.notes, MappingProxyType({"seq": event.seq, **thaw(event.data)})),
    )


_HANDLERS = {
    "session_created": _session_created,
    "plan_set": _plan_set,
    "plan_revised": _plan_revised,
    "attempt_started": _attempt_started,
    "phase": _phase,
    "action_confirmed": _action_confirmed,
    "attempt_ended": _attempt_ended,
    "attempt_quality": _attempt_quality,
    "attempt_decided": _attempt_decided,
    "trial_skipped": _trial_skipped,
    "session_opened": _session_opened,
    "session_paused": _session_paused,
    "note": _note,
}
