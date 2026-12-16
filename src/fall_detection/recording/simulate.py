"""A simulated radio for running the collector without hardware.

:class:`SimulatedRadio` behaves like :class:`fall_detection.radio.live.LiveRadio`
as far as the collector sees it: four receivers report health, availability
bins arrive with occasional short gaps, and :meth:`SimulatedRadio.interrupt`
emulates a lost radio run. It appends a real gateway journal as it runs, with CSI whose amplitude rises
during each recorded action phase, so a simulated session can be sealed,
reviewed and loaded for analysis like a recorded one.
"""

from __future__ import annotations

import json
import os
import random
import struct
import threading
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..radio.availability import AvailabilitySnapshot

TRANSMITTER = bytes.fromhex("1a0000000000")
RATE_HZ = 120
BIN_NS = 20_000_000
GRACE_NS = 900_000_000
WIDTH = 128


@dataclass(frozen=True)
class SimulatedBinding:
    """Receiver slot of the simulated radio."""

    receiver_id: str
    mac: str


def simulated_environment() -> dict[str, Any]:
    """Environment recorded in ``session_created`` for a simulated session."""
    bindings = SimulatedRadio.default_bindings()
    return {
        "transport": "simulated",
        "simulated": True,
        "nominal_rate_hz": RATE_HZ,
        "receiver_ids": {b.mac: b.receiver_id for b in bindings},
        "radio_inventory": {
            "transmitter": {
                "id": "tx-1",
                "mac": ":".join(f"{x:02x}" for x in TRANSMITTER),
            },
            "receivers": [{"id": b.receiver_id, "mac": b.mac} for b in bindings],
        },
        "radio_profile": {"profile_id": "simulated-120hz", "nominal_rate_hz": RATE_HZ},
    }


class SimulatedRadio:
    """Stand-in for ``LiveRadio`` used by ``csi-sessions --simulate``.

    Args:
        journal_root: Returns the session folder when the radio starts.
        on_interruption: Called with a reason when :meth:`interrupt` is used.
        seed: Random seed of the availability gaps.
        clock_ns: Monotonic clock.
    """

    def __init__(
        self,
        journal_root: Callable[[], Path],
        *,
        on_interruption: Callable[[str], None] | None = None,
        seed: int = 0,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.bindings = self.default_bindings()
        self._journal_root = journal_root
        self._on_interruption = on_interruption
        self._random = random.Random(seed)
        self._clock_ns = clock_ns
        self._started_ns: int | None = None
        self._run_started_ns: int | None = None
        self._runs: list[tuple[int, int, int]] = []
        self._run = 0x5100
        self._down_until_ns = 0
        self._gaps: dict[tuple[int, int], bool] = {}
        self._journal_stop = threading.Event()
        self._journal_thread: threading.Thread | None = None
        self._journal_error: str | None = None
        self._journal_seed = seed

    @staticmethod
    def default_bindings() -> tuple[SimulatedBinding, ...]:
        """Four receivers with fixed, clearly simulated MACs."""
        return tuple(
            SimulatedBinding(f"rx-{slot}", f"5a:00:00:00:00:0{slot}")
            for slot in range(1, 5)
        )

    @property
    def failure(self) -> str | None:
        """Why the radio is down, while it is down."""
        if self._journal_error:
            return self._journal_error
        if self._clock_ns() < self._down_until_ns:
            return "simulated interruption"
        return None

    def start(self) -> None:
        """Start the simulated run."""
        root = Path(self._journal_root())
        existing = [
            int(p.name, 16)
            for p in (root / "transport/gateway").glob("*")
            if p.is_dir()
            and len(p.name) == 16
            and all(c in "0123456789abcdef" for c in p.name)
        ]
        self._run = max([0x5100, *(run + 1 for run in existing)])
        now = self._clock_ns()
        self._started_ns = self._run_started_ns = now
        self._journal_stop.clear()
        self._journal_thread = threading.Thread(
            target=self._journal, name="simulated-journal", daemon=True
        )
        self._journal_thread.start()

    def interrupt(self, seconds: float = 3.0) -> None:
        """Emulate a lost radio run that recovers after ``seconds``."""
        now = self._clock_ns()
        if self._run_started_ns is not None:
            self._runs.append((self._run, self._run_started_ns, now))
        self._run += 1
        self._down_until_ns = now + int(seconds * 1e9)
        self._run_started_ns = self._down_until_ns
        if self._on_interruption is not None:
            self._on_interruption("simulated interruption")

    def health(self) -> dict[str, Any]:
        """Health document shaped like the native one."""
        now = self._clock_ns()
        if self._started_ns is None:
            return {"session": {"state": "idle"}}
        if self._journal_error or now < self._down_until_ns:
            return {
                "session": {"state": "restarting"},
                "failure": self.failure,
            }
        return {
            "session": {
                "state": "running",
                "gateway_age_ns": 50_000_000,
                "clock": {"ready": True, "uncertainty_us": 900.0},
                "receivers": [{"status_age_ns": 100_000_000} for _ in self.bindings],
            },
            "receivers": [{"last_record_age_ns": 10_000_000} for _ in self.bindings],
        }

    def _available(self, slot: int, index: int) -> bool:
        key = (slot, index // 25)  # half-second blocks
        if key not in self._gaps:
            self._gaps[key] = self._random.random() > 0.04
        return self._gaps[key]

    def availability(self, seconds: float) -> AvailabilitySnapshot | None:
        """Finalized bins of the last ``seconds`` with occasional gaps."""
        if self._run_started_ns is None:
            return None
        end = (self._clock_ns() - GRACE_NS) // BIN_NS
        start = end - int(seconds * 1e9) // BIN_NS
        rows = []
        for slot in range(len(self.bindings)):
            row: list[int | None] = []
            for index in range(start, end):
                at = index * BIN_NS
                if at < self._run_started_ns and not any(
                    a <= at < b for _, a, b in self._runs
                ):
                    row.append(None)
                elif any(
                    b <= at < self._run_started_ns for _, _a, b in self._runs[-1:]
                ):
                    row.append(0)
                else:
                    row.append(2 if self._available(slot, index) else 0)
            rows.append(tuple(row))
        return AvailabilitySnapshot(
            tuple(b.mac for b in self.bindings),
            start * BIN_NS,
            BIN_NS,
            GRACE_NS,
            tuple(rows),
        )

    def stop(self) -> None:
        """Flush the live journal, preserving earlier runs when resumed."""
        if self._started_ns is None:
            return
        now = self._clock_ns()
        if self._run_started_ns is not None and self._run_started_ns < now:
            self._runs.append((self._run, self._run_started_ns, now))
        self._run_started_ns = None
        self._journal_stop.set()
        if self._journal_thread is not None:
            self._journal_thread.join(5)
            if self._journal_thread.is_alive():
                raise RuntimeError("the simulated journal did not stop")
        self._started_ns = None
        self._runs = []
        if self._journal_error:
            raise RuntimeError(self._journal_error)

    def _journal(self) -> None:
        root = Path(self._journal_root())
        cursors: dict[int, int] = {}
        randoms: dict[int, random.Random] = {}
        period = 1_000_000_000 // RATE_HZ
        try:
            while True:
                stopping = self._journal_stop.wait(0.2)
                now = self._clock_ns()
                runs = list(self._runs)
                if self._run_started_ns is not None:
                    runs.append((self._run, self._run_started_ns, now))
                actions = _action_windows(root, now)
                for run, origin, end in runs:
                    cursor = cursors.get(run, origin)
                    if cursor >= end:
                        continue
                    sequence = (cursor - origin) // period
                    rng = randoms.setdefault(
                        run, random.Random(self._journal_seed + run)
                    )
                    _append_journal(
                        root, run, cursor, end, sequence, self.bindings, actions, rng
                    )
                    cursors[run] = (
                        origin + ((end - origin + period - 1) // period) * period
                    )
                if stopping:
                    break
        except Exception as exc:  # noqa: BLE001 - report failures to the engine
            self._journal_error = f"simulated journal: {exc}"
            if self._on_interruption is not None:
                self._on_interruption(self._journal_error)


def _action_windows(root: Path, now_ns: int) -> list[tuple[int, int, bool]]:
    """``(start, end, is_fall)`` of every action phase in the session log."""
    from .reader import open_recorded

    try:
        state = open_recorded(root).state
    except Exception:  # noqa: BLE001 - no log, no motion
        return []
    windows = []
    for attempt in state.attempts:
        phases = dict(attempt.phases)
        if "action" in phases:
            end = phases.get("recovery") or attempt.ended_ns or now_ns
            windows.append(
                (phases["action"], end, "fall" in attempt.scenario.activity_label)
            )
    return windows


def _record(receiver: bytes, sequence: int, payload: bytes) -> bytes:
    header = (
        b"CSI1"
        + bytes([3, 0])
        + struct.pack(">HH", 87, len(payload))
        + receiver
        + TRANSMITTER
        + struct.pack(">III", sequence // 2, sequence, 1_000_000 + sequence * 8_333)
        + struct.pack(">bb", -45, -95)
        + bytes([11, 4, 0, 0, 1, 1, 0, 0, 0, 0, 0, 44, 0, 0, 0])
        + struct.pack(">HH", 36, len(payload))
        + struct.pack(">QQ", 5_000 + sequence, 6_000 + sequence)
        + b"51a1a7ed00000000"  # hex profile fingerprint field
    )
    return header + payload


def _envelope(batch: int, receiver: bytes, records: list[bytes], run: int) -> bytes:
    body_batch = (
        b"CSIB"
        + bytes([1, 0])
        + struct.pack(">HIIHH", 60, 77, batch, len(records), 0)
        + bytes(40)
        + b"".join(struct.pack(">H", len(r)) + r for r in records)
    )
    body = (
        b"CGWY"
        + bytes([1, 0])
        + struct.pack(">HQIII", 40, run, 9, 77, batch)
        + receiver
        + struct.pack(">HI", len(body_batch), 0)
        + body_batch
    )
    return body + struct.pack(">I", zlib.crc32(body))


def _append_journal(
    root: Path,
    run: int,
    start: int,
    end: int,
    sequence: int,
    bindings: tuple[SimulatedBinding, ...],
    actions: list[tuple[int, int, bool]],
    rng: random.Random,
) -> None:
    """Append one chunk of Python-era envelopes and acceptance records."""
    directory = root / "transport" / "gateway" / f"{run:016x}"
    if not directory.exists():
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "run_id": str(run), "simulated": True})
        )
    journal, events = bytearray(), []
    period = 1_000_000_000 // RATE_HZ
    for capture in range(start, end, period):
        motion = 1.0
        for begin, finish, fall in actions:
            if begin <= capture < finish:
                motion = 4.0 if fall else 2.0
        for slot, binding in enumerate(bindings):
            if rng.random() < 0.03:
                continue
            mac = bytes.fromhex(binding.mac.replace(":", ""))
            scale = 20 + motion * rng.random() * 12
            payload = bytes(
                int(scale * (1 + 0.3 * ((i + slot) % 7))) % 120 for i in range(WIDTH)
            )
            data = _envelope(sequence, mac, [_record(mac, sequence, payload)], run)
            journal += struct.pack(">QI", capture + 2_000_000, len(data)) + data
            events.append(
                json.dumps(
                    {
                        "kind": "record",
                        "receiver_id": binding.receiver_id,
                        "sequence": sequence,
                        "receiver_boot_id": 77,
                        "transmitter_boot_id": 9,
                        "capture_host_ns": capture,
                        "clock_uncertainty_us": 900.0,
                        "timely": True,
                    }
                )
            )
        sequence += 1
    for name, contents in (
        ("envelopes.bin", bytes(journal)),
        ("events.jsonl", ("\n".join(events) + ("\n" if events else "")).encode()),
    ):
        with (directory / name).open("ab") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
