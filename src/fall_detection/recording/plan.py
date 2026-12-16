"""The trial plan of a session and the edits allowed while it records.

A plan is the ordered list of trials a session intends to run. Every trial has
a permanent number (``trial``) that never changes and is never reused, so an
attempt always refers to the same trial however the queue is later edited. The
order of the list decides only which trial comes next.

Trials already resolved, and the current trial once it has an attempt, are
*locked*: they always form the start of the plan and an edit keeps them. An edit
replaces the remaining tail. :class:`Draft` holds that tail while the operator
edits it, and :meth:`Draft.commit` turns it into the payload of a
``plan_revised`` event. A scenario id keeps naming one definition within a
session; a trial whose label, title, instruction or timing was edited moves to
the scenario id ``<id>__rev<version>``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..protocol.loader import protocol_from_mapping
from ..protocol.model import CollectionProtocol, ProtocolError, Scenario
from .events import scenario_from_dict, scenario_to_dict

EDITABLE_FIELDS = (
    "activity_label",
    "title",
    "instruction",
    "countdown_seconds",
    "action_seconds",
    "recovery_seconds",
)
_TEXT_FIELDS = {"activity_label", "title", "instruction"}


@dataclass(frozen=True)
class PlannedTrial:
    """One trial of the plan.

    Attributes:
        trial: Permanent trial number, unique within the session.
        repetition: Occurrence of this scenario in the plan, from 1.
        scenario: What the performer is asked to do (``repetitions`` is unused).
    """

    trial: int
    repetition: int
    scenario: Scenario

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form stored in plan events."""
        return {
            "trial": self.trial,
            "repetition": self.repetition,
            "scenario": scenario_to_dict(self.scenario),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PlannedTrial:
        """Rebuild a trial from its JSON form."""
        return cls(
            int(value["trial"]),
            int(value["repetition"]),
            scenario_from_dict(value["scenario"]),
        )


def initial_plan(protocol: CollectionProtocol) -> list[PlannedTrial]:
    """Return the trials of a protocol, numbered by their protocol ordinal."""
    return [
        PlannedTrial(
            trial.ordinal, trial.repetition, replace(trial.scenario, repetitions=1)
        )
        for trial in protocol.trials
    ]


def validate_change(name: str, value: Any) -> Any:
    """Normalize one edited field.

    Raises:
        ProtocolError: The field is not editable or the value is invalid.
    """
    if name not in EDITABLE_FIELDS:
        raise ProtocolError(f"{name} cannot be edited")
    if name in _TEXT_FIELDS:
        if not isinstance(value, str) or not value.strip():
            raise ProtocolError(f"{name.replace('_', ' ')} cannot be empty")
        return value.strip()
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{name.replace('_', ' ')} must be a number") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ProtocolError(f"{name.replace('_', ' ')} must be zero or more")
    if name == "action_seconds" and seconds <= 0:
        raise ProtocolError("action seconds must be greater than zero")
    return seconds


def _definition(scenario: Scenario) -> tuple[Any, ...]:
    return tuple(getattr(scenario, name) for name in EDITABLE_FIELDS)


def _identity(scenario: Scenario) -> Scenario:
    return replace(scenario, repetitions=1)


def _plain_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unspecified"


def unique_id(base: str, taken: set[str]) -> str:
    """Return ``base`` or ``base_<n>``, whichever is not in ``taken``, and claim it."""
    candidate, suffix = base, 2
    while candidate in taken:
        candidate = f"{base}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def adopt_scenario(
    scenario: Scenario, known: Iterable[Scenario], *, source_protocol_id: str
) -> Scenario:
    """Fit a scenario from another protocol into a session's ids and blocks.

    An identical known scenario is returned as is. Otherwise a clashing scenario
    or block id gets a suffix naming the source protocol, and the attributes
    record that source.
    """
    known = list(known)
    for candidate in known:
        if _identity(candidate) == _identity(scenario):
            return candidate
    ids = {candidate.id for candidate in known}
    blocks = {candidate.block_id: candidate.block_title for candidate in known}
    suffix = _plain_slug(source_protocol_id)
    block_id = scenario.block_id
    if blocks.get(block_id, scenario.block_title) != scenario.block_title:
        block_id = unique_id(f"{block_id}--{suffix}", set(blocks))
    scenario_id = scenario.id
    if scenario_id in ids:
        scenario_id = unique_id(f"{scenario_id}__{suffix}", ids)
    attributes = dict(scenario.attributes)
    attributes.setdefault("added_from_protocol", source_protocol_id)
    return replace(
        scenario,
        id=scenario_id,
        block_id=block_id,
        attributes=attributes,
        repetitions=1,
    )


def custom_scenario(
    known: Iterable[Scenario],
    *,
    title: str,
    activity_label: str,
    instruction: str,
    countdown_seconds: float,
    action_seconds: float,
    recovery_seconds: float,
    block_id: str,
    block_title: str,
) -> Scenario:
    """Define a scenario the operator adds while recording.

    Returns:
        A scenario with a unique ``custom__<title>`` id.

    Raises:
        ProtocolError: A field is empty or a timing is invalid.
    """
    values = {
        "title": title,
        "activity_label": activity_label,
        "instruction": instruction,
        "countdown_seconds": countdown_seconds,
        "action_seconds": action_seconds,
        "recovery_seconds": recovery_seconds,
    }
    values = {name: validate_change(name, value) for name, value in values.items()}
    if not block_id.strip() or not block_title.strip():
        raise ProtocolError("choose a block for the new scenario")
    ids = {scenario.id for scenario in known}
    return Scenario(
        id=unique_id(f"custom__{_plain_slug(values['title'])}", ids),
        repetitions=1,
        block_id=block_id.strip(),
        block_title=block_title.strip(),
        attributes={"added_by_operator": True},
        **values,
    )


@dataclass(frozen=True)
class DraftTrial:
    """One trial of the tail being edited.

    Attributes:
        scenario: Scenario before this edit's field changes.
        changes: Replacement values for some of :data:`EDITABLE_FIELDS`.
        trial: Permanent number of an existing trial, or None for a new one.
    """

    scenario: Scenario
    changes: Mapping[str, Any] = field(default_factory=dict)
    trial: int | None = None

    def value(self, name: str) -> Any:
        """Return the effective value of one editable field."""
        return self.changes.get(name, getattr(self.scenario, name))

    def effective(self) -> Scenario:
        """Return the scenario with the field changes applied."""
        return (
            replace(self.scenario, **dict(self.changes))
            if self.changes
            else self.scenario
        )


@dataclass(frozen=True)
class Revision:
    """Payload of a ``plan_revised`` event, ready to be submitted."""

    base_version: int
    keep: int
    trials: tuple[PlannedTrial, ...]
    changes: tuple[str, ...]

    def payload(self, reason: str) -> dict[str, Any]:
        """Return the event payload with the operator's reason."""
        return {
            "version": self.base_version + 1,
            "base_version": self.base_version,
            "keep": self.keep,
            "trials": [trial.to_dict() for trial in self.trials],
            "reason": reason,
            "changes": list(self.changes),
        }


class Draft:
    """Editable copy of the unlocked tail of a plan.

    Args:
        plan: Current plan, locked trials first.
        locked: Number of locked trials at the start of ``plan``.
        version: Current plan version.
        next_trial: First unused permanent trial number.
    """

    def __init__(
        self,
        plan: Sequence[PlannedTrial],
        *,
        locked: int,
        version: int,
        next_trial: int,
    ) -> None:
        if not 0 <= locked <= len(plan):
            raise ValueError("locked count is outside the plan")
        self.locked = tuple(plan[:locked])
        self.original = tuple(plan[locked:])
        self.version = version
        self.next_trial = next_trial
        self.rows: list[DraftTrial] = [
            DraftTrial(item.scenario, {}, item.trial) for item in self.original
        ]

    # -- queries -----------------------------------------------------------

    def known_scenarios(self) -> list[Scenario]:
        """Scenarios of the locked trials and the edited rows."""
        seen: dict[str, Scenario] = {}
        for scenario in [t.scenario for t in self.locked] + [
            r.effective() for r in self.rows
        ]:
            seen.setdefault(scenario.id, scenario)
        return list(seen.values())

    def blocks(self) -> list[tuple[str, str]]:
        """Blocks in plan order as ``(block_id, block_title)``."""
        found: dict[str, str] = {}
        for scenario in self.known_scenarios():
            found.setdefault(scenario.block_id, scenario.block_title)
        return list(found.items())

    @property
    def changed(self) -> bool:
        """Whether committing would change the plan."""
        return self.rows != [DraftTrial(t.scenario, {}, t.trial) for t in self.original]

    # -- edits -------------------------------------------------------------

    def _checked(self, rows: Iterable[int]) -> list[int]:
        selected = sorted(set(rows))
        if any(not 0 <= row < len(self.rows) for row in selected):
            raise IndexError("row outside the editable queue")
        return selected

    def move(self, rows: Iterable[int], to: int) -> list[int]:
        """Move rows, keeping their order, to start at position ``to``.

        Returns:
            The rows' new positions.
        """
        selected = self._checked(rows)
        moving = [self.rows[row] for row in selected]
        rest = [item for index, item in enumerate(self.rows) if index not in selected]
        to = max(0, min(to, len(rest)))
        self.rows = rest[:to] + moving + rest[to:]
        return list(range(to, to + len(moving)))

    def shift(self, rows: Iterable[int], step: int) -> list[int]:
        """Move a contiguous selection one row up (-1) or down (+1)."""
        selected = self._checked(rows)
        if not selected:
            return []
        return self.move(selected, selected[0] + step)

    def remove(self, rows: Iterable[int]) -> None:
        """Remove rows from the queue."""
        selected = set(self._checked(rows))
        self.rows = [
            item for index, item in enumerate(self.rows) if index not in selected
        ]

    def duplicate(self, rows: Iterable[int]) -> list[int]:
        """Insert a copy of the rows after the last selected row.

        Returns:
            Positions of the copies.
        """
        selected = self._checked(rows)
        if not selected:
            return []
        copies = [replace(self.rows[row], trial=None) for row in selected]
        return self.insert(copies, after=selected[-1])

    def insert(self, items: Sequence[DraftTrial], *, after: int | None) -> list[int]:
        """Insert new rows after position ``after``, or at the end when None."""
        at = len(self.rows) if after is None else after + 1
        self.rows[at:at] = list(items)
        return list(range(at, at + len(items)))

    def add_scenarios(
        self, scenarios: Sequence[Scenario], count: int, *, after: int | None
    ) -> list[int]:
        """Add ``count`` new trials of each scenario.

        Raises:
            ProtocolError: ``count`` is not positive.
        """
        if count < 1:
            raise ProtocolError("add at least one trial")
        items = [
            DraftTrial(replace(scenario, repetitions=1), {}, None)
            for scenario in scenarios
            for _ in range(count)
        ]
        return self.insert(items, after=after)

    def set_field(self, rows: Iterable[int], name: str, value: Any) -> None:
        """Change one editable field of every selected row.

        Raises:
            ProtocolError: The field or value is invalid.
        """
        value = validate_change(name, value)
        for row in self._checked(rows):
            item = self.rows[row]
            changes = dict(item.changes)
            if getattr(item.scenario, name) == value:
                changes.pop(name, None)
            else:
                changes[name] = value
            self.rows[row] = replace(item, changes=changes)

    # -- result ------------------------------------------------------------

    def commit(self) -> Revision:
        """Build the revision; new trials get fresh permanent numbers.

        Raises:
            ProtocolError: The edit would leave a scenario id with two definitions.
        """
        # Locked trials, then unedited rows, define what an id means; an edited
        # row that disagrees moves to a new id.
        by_id: dict[str, Scenario] = {}
        for trial in self.locked:
            by_id.setdefault(trial.scenario.id, trial.scenario)
        for item in self.rows:
            if not item.changes:
                by_id.setdefault(item.scenario.id, item.scenario)
        taken = set(by_id) | {item.scenario.id for item in self.rows}
        forks: dict[tuple[str, tuple[Any, ...]], str] = {}
        resolved: list[tuple[int | None, Scenario]] = []
        for item in self.rows:
            scenario = item.effective()
            first = by_id.setdefault(scenario.id, scenario)
            if _definition(first) != _definition(scenario):
                key = (item.scenario.id, _definition(scenario))
                if key not in forks:
                    forks[key] = unique_id(
                        f"{item.scenario.id}__rev{self.version + 1}", taken
                    )
                    attributes = dict(scenario.attributes)
                    attributes["revised_from"] = item.scenario.id
                    by_id[forks[key]] = replace(
                        scenario, id=forks[key], attributes=attributes
                    )
                scenario = by_id[forks[key]]
            resolved.append((item.trial, scenario))
        counts: dict[str, int] = {}
        for trial in self.locked:
            counts[trial.scenario.id] = max(
                counts.get(trial.scenario.id, 0), trial.repetition
            )
        next_trial = self.next_trial
        tail = []
        for number, scenario in resolved:
            if number is None:
                number, next_trial = next_trial, next_trial + 1
            counts[scenario.id] = counts.get(scenario.id, 0) + 1
            tail.append(PlannedTrial(number, counts[scenario.id], scenario))
        return Revision(
            base_version=self.version,
            keep=len(self.locked),
            trials=tuple(tail),
            changes=tuple(describe_changes(self.original, tail)),
        )


def describe_changes(
    before: Sequence[PlannedTrial], after: Sequence[PlannedTrial]
) -> list[str]:
    """Summarize how the tail changed, for the log and the operator."""
    old = {trial.trial: trial for trial in before}
    new = {trial.trial: trial for trial in after}
    lines = []
    removed = [number for number in old if number not in new]
    added = [trial for trial in after if trial.trial not in old]
    if removed:
        lines.append(f"removed {len(removed)} trial(s): {_numbers(removed)}")
    if added:
        titles = sorted({trial.scenario.title for trial in added})
        lines.append(f"added {len(added)} trial(s): {', '.join(titles)}")
    edited = [
        number
        for number, trial in new.items()
        if number in old
        and _definition(old[number].scenario) != _definition(trial.scenario)
    ]
    if edited:
        lines.append(f"edited {len(edited)} trial(s): {_numbers(edited)}")
    kept_before = [trial.trial for trial in before if trial.trial in new]
    kept_after = [trial.trial for trial in after if trial.trial in old]
    if kept_before != kept_after:
        lines.append("reordered the remaining trials")
    return lines


def _numbers(values: Sequence[int]) -> str:
    shown = ", ".join(str(value) for value in values[:8])
    return shown + (f" and {len(values) - 8} more" if len(values) > 8 else "")


def protocol_from_plan(
    plan: Sequence[PlannedTrial],
    *,
    protocol_id: str,
    title: str,
    defaults: Mapping[str, float],
    derived_from: Mapping[str, Any],
) -> CollectionProtocol:
    """Turn a plan into a protocol file for later sessions.

    The trial order becomes an explicit ``trial_sequence``.

    Raises:
        ProtocolError: The id or title is empty or the plan is empty.
    """
    if not protocol_id.strip() or not title.strip():
        raise ProtocolError("the protocol needs an id and a title")
    if not plan:
        raise ProtocolError("the plan has no trials")
    scenarios: dict[str, Scenario] = {}
    counts: dict[str, int] = {}
    for trial in plan:
        scenarios.setdefault(trial.scenario.id, trial.scenario)
        counts[trial.scenario.id] = counts.get(trial.scenario.id, 0) + 1
    blocks: dict[str, dict[str, Any]] = {}
    for scenario in scenarios.values():
        block = blocks.setdefault(
            scenario.block_id,
            {"id": scenario.block_id, "title": scenario.block_title, "scenarios": []},
        )
        block["scenarios"].append(
            {
                "id": scenario.id,
                "activity_label": scenario.activity_label,
                "title": scenario.title,
                "instruction": scenario.instruction,
                "repetitions": counts[scenario.id],
                "countdown_seconds": scenario.countdown_seconds,
                "action_seconds": scenario.action_seconds,
                "recovery_seconds": scenario.recovery_seconds,
                "attributes": dict(scenario.attributes),
            }
        )
    source = {
        "schema_version": 1,
        "protocol_id": protocol_id.strip(),
        "title": title.strip(),
        "defaults": dict(defaults),
        "blocks": list(blocks.values()),
        "trial_sequence": [trial.scenario.id for trial in plan],
        "derived_from": dict(derived_from),
    }
    return protocol_from_mapping(source)


def continuous_protocol(segment_seconds: float, segments: int) -> CollectionProtocol:
    """A queue of unprompted non-fall segments for continuous recording.

    Raises:
        ProtocolError: The segment length or count is not positive.
    """
    if segment_seconds <= 0 or segments < 1:
        raise ProtocolError("segments need a positive length and count")
    return protocol_from_mapping(
        {
            "schema_version": 1,
            "protocol_id": "continuous-activity-v1",
            "title": "Continuous activity recording",
            "defaults": {
                "countdown_seconds": 0,
                "action_seconds": segment_seconds,
                "recovery_seconds": 0,
            },
            "blocks": [
                {
                    "id": "continuous",
                    "title": "Continuous activity",
                    "scenarios": [
                        {
                            "id": "activity",
                            "activity_label": "non_fall",
                            "title": "Non-fall segment",
                            "instruction": "Continue normal non-fall activities.",
                            "repetitions": segments,
                        }
                    ],
                }
            ],
        }
    )
