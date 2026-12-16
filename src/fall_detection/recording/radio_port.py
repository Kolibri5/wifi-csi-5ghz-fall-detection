"""Connect the live radio to the collection engine.

The Rust session journals every accepted frame into the session folder by
itself. This adapter only *reports*: a monitor thread turns the native health
document into :class:`~fall_detection.recording.engine.InputHealth` four times a
second, run failures become
:class:`~fall_detection.recording.engine.RadioInterrupted`, and
:meth:`RadioPort.quality` measures how much of an attempt each receiver
delivered. It never calls the engine directly; it only submits messages.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from ..radio.availability import AvailabilitySnapshot
from .engine import HealthReport, InputHealth, RadioInterrupted

LOGGER = logging.getLogger(__name__)
LIVENESS_NS = 2_500_000_000
AVAILABILITY_LIMIT_S = 60.0


class LiveRadioLike(Protocol):
    """The parts of :class:`fall_detection.radio.live.LiveRadio` used here."""

    bindings: Sequence[Any]

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def health(self) -> dict[str, Any]: ...
    def availability(self, seconds: float) -> AvailabilitySnapshot | None: ...
    @property
    def failure(self) -> str | None: ...


_STATE_TEXT = {
    "idle": "starting",
    "waiting_for_gateway": "waiting for the gateway (plug it in)",
    "starting_radio": "starting the radio",
    "restarting": "reconnecting",
    "stopped": "stopped",
}


def radio_health(
    health: Mapping[str, Any], bindings: Sequence[Any], failure: str | None
) -> InputHealth:
    """Summarize a native health document for the operator.

    Every receiver must have reported status and delivered a record within the
    last 2.5 s, and the capture clock must be fitted, before a trial may start.
    """
    session = health.get("session") or {}
    state = session.get("state", "idle")
    items: list[tuple[str, str, str]] = []
    gateway_age = session.get("gateway_age_ns")
    if state != "running":
        detail = _STATE_TEXT.get(state, state)
        if failure:
            detail = f"{detail}: {failure}"
        items.append(("Gateway", "error", detail))
        items += [(b.receiver_id, "error", "no radio run") for b in bindings]
        items.append(("Clock", "error", "no radio run"))
        return InputHealth("error", detail, tuple(items))
    items.append(
        (
            "Gateway",
            "ok" if gateway_age is not None and gateway_age < LIVENESS_NS else "warn",
            "connected"
            if gateway_age is None
            else f"status {gateway_age / 1e9:.1f} s ago",
        )
    )
    statuses = session.get("receivers") or []
    qualities = health.get("receivers") or []
    problems = []
    for slot, binding in enumerate(bindings):
        status_age = (
            statuses[slot].get("status_age_ns") if slot < len(statuses) else None
        )
        record_age = (
            qualities[slot].get("last_record_age_ns") if slot < len(qualities) else None
        )
        if status_age is None or status_age >= LIVENESS_NS:
            level, detail = "error", "no status from the receiver"
        elif record_age is None or record_age >= LIVENESS_NS:
            age = "never" if record_age is None else f"{record_age / 1e9:.1f} s ago"
            level, detail = "error", f"no CSI (last {age})"
        else:
            level, detail = "ok", "live"
        if level != "ok":
            problems.append(f"{binding.receiver_id} {detail}")
        items.append((binding.receiver_id, level, detail))
    clock = session.get("clock") or {}
    if clock.get("ready"):
        uncertainty = clock.get("uncertainty_us")
        items.append(
            (
                "Clock",
                "ok",
                "synchronized"
                if uncertainty is None
                else f"±{float(uncertainty) / 1000:.1f} ms",
            )
        )
    else:
        items.append(("Clock", "error", "synchronizing"))
        problems.append("clock synchronizing")
    if problems:
        return InputHealth("error", "; ".join(problems), tuple(items))
    return InputHealth("ok", "all receivers live", tuple(items))


def coverage(
    snapshot: AvailabilitySnapshot | None,
    receiver_ids: Mapping[str, str],
    start_ns: int,
    end_ns: int,
) -> dict[str, float]:
    """Fraction of capture-time bins in ``[start_ns, end_ns)`` with a frame.

    Bins without retained history count as missing.
    """
    if snapshot is None or end_ns <= start_ns:
        return {}
    counts = np.asarray(
        [
            [-1 if value is None else value for value in row]
            for row in snapshot.packet_counts
        ],
        dtype=np.int64,
    )
    width = snapshot.width_ns
    first = int(np.ceil((start_ns - snapshot.first_bin_start_ns) / width))
    last = int(np.floor((end_ns - snapshot.first_bin_start_ns) / width))
    expected = max(0, last - first)
    if expected == 0:
        return {}
    result = {}
    for row, receiver in enumerate(snapshot.receivers):
        name = receiver_ids.get(str(receiver).lower(), str(receiver))
        if counts.ndim != 2 or row >= counts.shape[0]:
            result[name] = 0.0
            continue
        low, high = max(first, 0), min(last, counts.shape[1])
        delivered = int((counts[row, low:high] > 0).sum()) if high > low else 0
        result[name] = delivered / expected
    return result


class RadioPort:
    """Report radio health to the engine and measure attempt coverage.

    Args:
        radio: The live radio (or a simulator with the same interface).
        submit: Posts a message to the engine.
        interval_s: Health report period.
        clock_ns: Monotonic clock.
    """

    def __init__(
        self,
        radio: LiveRadioLike,
        submit: Callable[[object], None],
        *,
        interval_s: float = 0.25,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.radio = radio
        self._submit = submit
        self._interval = interval_s
        self._clock_ns = clock_ns
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._receiver_ids = {str(b.mac).lower(): b.receiver_id for b in radio.bindings}

    def interrupted(self, reason: str) -> None:
        """Callback for ``LiveRadio(on_interruption=...)``."""
        self._submit(RadioInterrupted(reason))

    def start(self) -> None:
        """Start the radio and the health monitor."""
        self.radio.start()
        self._thread = threading.Thread(
            target=self._monitor, name="radio-health", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the monitor and the radio; safe to call twice."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        self.radio.stop()

    def _monitor(self) -> None:
        last: InputHealth | None = None
        last_sent = 0.0
        while not self._stop.wait(self._interval):
            try:
                health = radio_health(
                    self.radio.health(), self.radio.bindings, self.radio.failure
                )
            except Exception as exc:
                LOGGER.exception("radio health failed")
                health = InputHealth("error", f"health unavailable: {exc}")
            now = time.monotonic()
            if health != last or now - last_sent >= 1.0:
                self._submit(HealthReport("radio", health))
                last, last_sent = health, now

    def quality(self, start_ns: int, end_ns: int) -> dict[str, Any]:
        """Coverage of each receiver over an attempt window."""
        seconds = (self._clock_ns() - start_ns) / 1e9 + 1.0
        snapshot = self.radio.availability(min(AVAILABILITY_LIMIT_S, max(1.0, seconds)))
        return {"coverage": coverage(snapshot, self._receiver_ids, start_ns, end_ns)}
