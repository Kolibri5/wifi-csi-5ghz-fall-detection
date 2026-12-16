"""What the console and the performer screen show, computed without Qt.

The windows render these immutable views and nothing else; every enabled
button comes from :meth:`SessionCore.allowed`, so a window can never offer a
command the engine would refuse.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..protocol.model import Scenario
from .engine import (
    Abort,
    Accept,
    ConfirmAction,
    Retry,
    Skip,
    Snapshot,
    StartTrial,
    needs_confirmation,
)
from .library import is_fall

PHASE_SECONDS = ("countdown_seconds", "action_seconds", "recovery_seconds")
_EQUIPMENT_ITEMS = {
    "none": frozenset(),
    "chair": frozenset({"chair"}),
    "chair_and_mattress": frozenset({"chair", "mattress"}),
    "mattress": frozenset({"mattress"}),
}


@dataclass(frozen=True)
class Button:
    """One command button.

    Attributes:
        command: Command type to submit.
        label: Button text.
        key: Shortcut shown on the button.
        enabled: Whether the engine allows it now.
    """

    command: type
    label: str
    key: str
    enabled: bool


@dataclass(frozen=True)
class QueueRow:
    """One trial in the queue panel."""

    trial: int
    position: int
    title: str
    label: str
    repetition: int
    attempts: int
    status: str
    stage: str
    setup_change: str | None


@dataclass(frozen=True)
class ReviewSummary:
    """The attempt waiting for a decision."""

    key: str
    outcome: str
    reason: str | None
    coverage: tuple[tuple[str, float], ...]
    warnings: tuple[str, ...]
    confirmed_after_s: float | None
    duration_s: float
    measuring: bool
    accept_armed: bool


@dataclass(frozen=True)
class ConsoleView:
    """Everything the operator console shows."""

    phase: str
    session_id: str
    participant: str
    title: str
    instruction: str
    meta: str
    setup: str
    setup_change: str | None
    resolved: int
    planned: int
    accepted: int
    accepted_falls: int
    phase_started_ns: int | None
    deadline_ns: int | None
    phase_durations: tuple[float, float, float]
    primary: Button | None
    secondary: tuple[Button, ...]
    review: ReviewSummary | None
    health: tuple[tuple[str, str, str], ...]
    blocking: str
    queue: tuple[QueueRow, ...]
    current_trial: int | None
    message: str
    message_id: int
    fault: str | None
    can_edit_plan: bool
    continuous: bool


@dataclass(frozen=True)
class PerformerView:
    """What the performer sees on the second screen."""

    phase: str
    word: str
    title: str
    instruction: str
    deadline_ns: int | None
    setup_change: str | None


def setup_key(scenario: Scenario | None) -> tuple[str, str]:
    """``(equipment, chair direction)`` of a scenario."""
    if scenario is None:
        return ("", "")
    attributes = scenario.attributes
    return (
        str(attributes.get("equipment") or ""),
        str(attributes.get("chair_direction") or ""),
    )


def setup_text(scenario: Scenario | None) -> str:
    """Human description of the equipment a scenario needs."""
    equipment, chair = setup_key(scenario)
    if not equipment:
        return ""
    text = {
        "none": "Clear floor",
        "chair": "Chair",
        "chair_and_mattress": "Chair and mattress",
        "mattress": "Mattress",
    }.get(equipment, equipment.replace("_", " ").capitalize())
    if chair and "chair" in equipment:
        text += f", chair facing {chair}"
    return text


def setup_change(before: Scenario | None, after: Scenario | None) -> str | None:
    """What the operator must change between two trials, or None."""
    if before is None or after is None:
        return None
    (old, old_chair), (new, new_chair) = setup_key(before), setup_key(after)
    if (old, old_chair) == (new, new_chair) or not new:
        return None
    old_items = _EQUIPMENT_ITEMS.get(old, frozenset())
    new_items = _EQUIPMENT_ITEMS.get(new, frozenset())
    steps = [f"add the {item}" for item in sorted(new_items - old_items)]
    steps += [f"remove the {item}" for item in sorted(old_items - new_items)]
    if "chair" in new_items and new_chair and new_chair != old_chair:
        steps.append(f"turn the chair to face {new_chair}")
    if not steps:
        return None
    text = "; ".join(steps)
    return text[0].upper() + text[1:]


def _primary(snapshot: Snapshot, phase: str) -> Button | None:
    allowed = snapshot.allowed
    if phase in ("ready", "waiting"):
        return Button(StartTrial, "Start trial", "Space", StartTrial in allowed)
    if phase == "countdown":
        return Button(ConfirmAction, "Confirm action", "Space", False)
    if phase == "action":
        active = snapshot.state.active_attempt
        if active is not None and needs_confirmation(snapshot.config, active.scenario):
            return Button(
                ConfirmAction, "Confirm action", "Space", ConfirmAction in allowed
            )
        return None
    if phase == "recovery":
        return Button(ConfirmAction, "Hold still…", "Space", False)
    if phase == "review":
        armed = snapshot.runtime.accept_armed_ns is not None and (
            snapshot.now_ns <= snapshot.runtime.accept_armed_ns
        )
        return Button(
            Accept, "Accept anyway" if armed else "Accept", "Space", Accept in allowed
        )
    return None


def _review(snapshot: Snapshot) -> ReviewSummary | None:
    attempt = snapshot.state.undecided_attempt
    if attempt is None:
        return None
    quality: Mapping[str, Any] = attempt.quality or {}
    measuring = any(item[0] == attempt.key for item in snapshot.runtime.pending_quality)
    armed = snapshot.runtime.accept_armed_ns
    return ReviewSummary(
        key=attempt.key,
        outcome=str(attempt.outcome),
        reason=attempt.reason,
        coverage=tuple(
            sorted((str(k), float(v)) for k, v in quality.get("coverage", {}).items())
        ),
        warnings=tuple(quality.get("warnings", ())),
        confirmed_after_s=None
        if attempt.action_confirmed_ns is None
        else (
            attempt.action_confirmed_ns
            - dict(attempt.phases).get("action", attempt.started_ns)
        )
        / 1e9,
        duration_s=((attempt.ended_ns or attempt.started_ns) - attempt.started_ns)
        / 1e9,
        measuring=measuring,
        accept_armed=armed is not None and snapshot.now_ns <= armed,
    )


def console_phase(snapshot: Snapshot) -> str:
    """Name of what the console is doing now."""
    state, runtime = snapshot.state, snapshot.runtime
    if runtime.closed:
        return "closed"
    if runtime.fault is not None:
        return "fault"
    active = state.active_attempt
    if active is not None:
        return active.phase or "countdown"
    if state.undecided_attempt is not None:
        return "review"
    if state.complete:
        return "complete"
    return "ready" if StartTrial in snapshot.allowed else "waiting"


def _queue(snapshot: Snapshot) -> tuple[QueueRow, ...]:
    state = snapshot.state
    current = state.current_trial
    counts: dict[int, int] = {}
    for attempt in state.attempts:
        counts[attempt.trial] = counts.get(attempt.trial, 0) + 1
    rows = []
    previous: Scenario | None = None
    for position, trial in enumerate(state.plan, start=1):
        if trial.trial in state.resolved:
            status = state.resolved[trial.trial]
        elif current is not None and trial.trial == current.trial:
            status = "current"
        else:
            status = "pending"
        rows.append(
            QueueRow(
                trial=trial.trial,
                position=position,
                title=trial.scenario.title,
                label=trial.scenario.activity_label,
                repetition=trial.repetition,
                attempts=counts.get(trial.trial, 0),
                status=status,
                stage=setup_text(trial.scenario) or trial.scenario.block_title,
                setup_change=setup_change(previous, trial.scenario),
            )
        )
        previous = trial.scenario
    return tuple(rows)


def _previous_scenario(snapshot: Snapshot) -> Scenario | None:
    """Scenario of the last trial the performer actually did."""
    state = snapshot.state
    if state.attempts:
        return state.attempts[-1].scenario
    return None


def console_view(snapshot: Snapshot) -> ConsoleView:
    """Build the console view of a snapshot."""
    state, runtime, allowed = snapshot.state, snapshot.runtime, snapshot.allowed
    phase = console_phase(snapshot)
    active = state.active_attempt
    attempt = active or state.undecided_attempt
    trial = state.current_trial
    scenario = (
        active.scenario if active is not None else (trial.scenario if trial else None)
    )
    if scenario is not None and trial is not None:
        number = (
            attempt.number
            if attempt is not None
            else state.attempt_count(trial.trial) + 1
        )
        position = (state.current_index or 0) + 1
        meta = (
            f"{scenario.activity_label} · repetition {trial.repetition} · "
            f"attempt {number} · trial {trial.trial} ({position} of {len(state.plan)})"
        )
    else:
        meta = ""
    accepted = [a for a in state.attempts if a.decision == "accepted"]
    durations = (
        tuple(float(getattr(scenario, name)) for name in PHASE_SECONDS)
        if scenario is not None
        else (0.0, 0.0, 0.0)
    )
    health = list(runtime.radio.items) or [
        ("Radio", runtime.radio.level, runtime.radio.detail)
    ]
    if runtime.video.level != "off":
        health.append(("Camera", runtime.video.level, runtime.video.detail))
    health.append(("Disk", runtime.disk.level, runtime.disk.detail))
    blocking = ""
    if phase == "waiting":
        blocking = "Waiting for " + ", ".join(
            f"{name} ({detail})" for name, level, detail in health if level == "error"
        )
    secondary = (
        Button(Retry, "Retry", "R", Retry in allowed),
        Button(Skip, "Skip", "S", Skip in allowed),
        Button(Abort, "Abort", "Esc", Abort in allowed),
    )
    change = (
        setup_change(_previous_scenario(snapshot), scenario) if active is None else None
    )
    return ConsoleView(
        phase=phase,
        session_id=state.session_id,
        participant=str(state.created.get("participant_id", "")),
        title=scenario.title if scenario is not None else "Every trial is resolved",
        instruction=scenario.instruction
        if scenario is not None
        else ("Close the session to seal it, or add trials with Edit queue."),
        meta=meta,
        setup=setup_text(scenario),
        setup_change=change,
        resolved=len(state.resolved),
        planned=len(state.plan),
        accepted=len(accepted),
        accepted_falls=sum(is_fall(a.scenario.activity_label) for a in accepted),
        phase_started_ns=active.phases[-1][1]
        if active is not None and active.phases
        else None,
        deadline_ns=runtime.deadline_ns if active is not None else None,
        phase_durations=durations,  # type: ignore[arg-type]
        primary=_primary(snapshot, phase),
        secondary=secondary,
        review=_review(snapshot),
        health=tuple(health),
        blocking=blocking,
        queue=_queue(snapshot),
        current_trial=trial.trial if trial is not None else None,
        message=runtime.message,
        message_id=runtime.message_id,
        fault=runtime.fault,
        can_edit_plan=active is None
        and runtime.fault is None
        and not runtime.closed
        and not snapshot.config.auto,
        continuous=snapshot.config.auto,
    )


_WORDS = {
    "countdown": "GET READY",
    "action": "GO",
    "recovery": "HOLD STILL",
    "review": "WAIT",
    "ready": "WAIT",
    "waiting": "WAIT",
    "complete": "DONE",
    "fault": "PAUSED",
    "closed": "PAUSED",
}


def performer_view(snapshot: Snapshot) -> PerformerView:
    """Build the performer view of a snapshot."""
    view = console_view(snapshot)
    upcoming = view.phase in ("ready", "waiting", "review")
    return PerformerView(
        phase=view.phase,
        word=_WORDS.get(view.phase, "WAIT"),
        title=("Next: " if upcoming and view.current_trial else "") + view.title,
        instruction=view.instruction if view.phase != "complete" else "Thank you!",
        deadline_ns=view.deadline_ns,
        setup_change=view.setup_change if upcoming else None,
    )
