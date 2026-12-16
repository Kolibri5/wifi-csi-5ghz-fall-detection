"""Observer-only trial queue and free-roam evaluation engine for ``csi-live``.

Reads published rows from ``predictions.jsonl`` without ever feeding ground-truth
labels or trial markers back into the Rust detector. Tracks both single-hop (``k=1``)
and consecutive multi-hop (``k=4``) detections, enforces post-trial settling so
6 s sliding windows never bleed across trials, protects against ESP radio restarts
via ``generation`` tracking, and persists results atomically after each trial.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fall_detection.apps.live.calibration import (
    SETTLE_MARGIN_NS,
    PredictionLog,
    window_ns,
)

EPISODE_MERGE_GAP_NS = 4_000_000_000  # 4 s gap rule matching thesis Equation 3.4


@dataclass(frozen=True)
class QueueItem:
    """One premade scenario trial in the structured evaluation queue."""

    id: int
    name: str
    activity_label: str
    true_label: str  # "fall" | "non_fall"
    equipment: str
    instruction: str

    @property
    def is_fall(self) -> bool:
        return self.true_label == "fall"


@dataclass
class TrialResult:
    """Completed evaluation record for one queued trial."""

    item_id: int
    name: str
    activity_label: str
    true_label: str
    equipment: str
    status: str  # "completed" | "unknown" | "skipped" | "interrupted"
    generation: int
    begin_ns: int
    end_ns: int
    duration_s: float
    wall_start_utc: str
    wall_end_utc: str
    model_id: str
    threshold: float
    calibrated: bool
    published_windows: int
    scored_windows: int
    peak_score: float | None
    mean_score: float | None
    max_consecutive_hits: int
    detected_k1: bool | None
    detected_k4: bool | None
    first_alert_delay_k1_s: float | None
    first_alert_delay_k4_s: float | None
    outcome_k1: str  # TP / FN / FP / TN / UNKNOWN / SKIPPED / INTERRUPTED
    outcome_k4: str
    note: str = ""
    subject: str = ""
    subject_group: str = ""


TRIAL_CSV_FIELDS = tuple(TrialResult.__dataclass_fields__.keys())


def sanitize_subject(name: str) -> str:
    """Return a filesystem-safe slug for a subject/participant name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "unnamed"


def load_queue(path: Path) -> tuple[dict[str, Any], list[QueueItem]]:
    """Load and validate a JSON scenario queue file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("items"), list):
        raise ValueError(f"Invalid evaluation queue file: {path}")
    items: list[QueueItem] = []
    seen_ids: set[int] = set()
    for row in data["items"]:
        item_id = int(row["id"])
        if item_id in seen_ids:
            raise ValueError(f"Duplicate queue item id: {item_id}")
        seen_ids.add(item_id)
        true_label = str(row["true_label"]).strip().lower()
        if true_label not in ("fall", "non_fall"):
            raise ValueError(f"Invalid true_label {true_label!r} for item {item_id}")
        items.append(
            QueueItem(
                id=item_id,
                name=str(row["name"]),
                activity_label=str(row.get("activity_label", row["name"])),
                true_label=true_label,
                equipment=str(row.get("equipment", "none")),
                instruction=str(row.get("instruction", "")),
            )
        )
    if not items:
        raise ValueError(f"Queue contains no items: {path}")
    return data, items


def save_queue(
    path: Path, items: Sequence[QueueItem], *, meta: dict[str, Any] | None = None
) -> None:
    """Atomically write ``items`` as a schema-1 JSON scenario queue."""
    base = dict(meta or {})
    payload = {
        "schema_version": 1,
        "queue_id": str(base.get("queue_id", "custom-live-queue")),
        "title": str(base.get("title", "Custom Live Evaluation Queue")),
        "countdown_seconds": float(base.get("countdown_seconds", 3)),
        "items": [asdict(item) for item in items],
    }
    _atomic_write_text(Path(path), json.dumps(payload, indent=2) + "\n")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[dict]
) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def _classify_outcome(true_fall: bool, detected: bool | None) -> str:
    if detected is None:
        return "UNKNOWN"
    if true_fall:
        return "TP" if detected else "FN"
    return "FP" if detected else "TN"


def _compute_run_stats(
    rows: Sequence[dict[str, Any]], threshold: float, debounce_hops: int, begin_ns: int
) -> tuple[
    int,
    int,
    float | None,
    float | None,
    int,
    bool | None,
    bool | None,
    float | None,
    float | None,
]:
    ordered = sorted(rows, key=lambda r: int(r["end_ns"]))
    published = len(ordered)
    scored_rows = [r for r in ordered if r.get("score") is not None]
    scored = len(scored_rows)
    if scored == 0:
        return published, 0, None, None, 0, None, None, None, None

    scores = [float(r["score"]) for r in scored_rows]
    peak = max(scores)
    mean_val = sum(scores) / len(scores)

    streak = 0
    max_streak = 0
    first_k1_ns: int | None = None
    first_k4_ns: int | None = None
    for row in ordered:
        score = row.get("score")
        if score is not None and float(score) >= threshold:
            streak += 1
            max_streak = max(max_streak, streak)
            end_t = int(row["end_ns"])
            if first_k1_ns is None:
                first_k1_ns = end_t
            if first_k4_ns is None and streak >= debounce_hops:
                first_k4_ns = end_t
        else:
            streak = 0

    det_k1 = peak >= threshold
    det_k4 = max_streak >= debounce_hops
    d1 = None if first_k1_ns is None else max(0.0, (first_k1_ns - begin_ns) / 1e9)
    d4 = None if first_k4_ns is None else max(0.0, (first_k4_ns - begin_ns) / 1e9)
    return published, scored, peak, mean_val, max_streak, det_k1, det_k4, d1, d4


def summarize_results(results: Sequence[TrialResult]) -> dict[str, Any]:
    """Compute live confusion-matrix counts, recall, and FPR for k=1 and k=4."""
    completed = [r for r in results if r.status == "completed"]
    out: dict[str, Any] = {
        "total_completed": len(completed),
        "unknown": sum(1 for r in results if r.status == "unknown"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "interrupted": sum(1 for r in results if r.status == "interrupted"),
    }
    for key, attr in (("k1", "outcome_k1"), ("k4", "outcome_k4")):
        tp = sum(1 for r in completed if getattr(r, attr) == "TP")
        fn = sum(1 for r in completed if getattr(r, attr) == "FN")
        fp = sum(1 for r in completed if getattr(r, attr) == "FP")
        tn = sum(1 for r in completed if getattr(r, attr) == "TN")
        falls = tp + fn
        non_falls = fp + tn
        out[key] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "recall": (tp / falls) if falls else None,
            "fpr": (fp / non_falls) if non_falls else None,
        }
    return out


class TrialEvaluator:
    """State machine recording queued structured trials from ``predictions.jsonl``."""

    def __init__(
        self,
        *,
        countdown_seconds: float = 5.0,
        action_seconds: float = 8.0,
        auto_stop_action: bool = True,
        debounce_hops: int = 4,
    ) -> None:
        self.countdown_seconds = max(0.0, float(countdown_seconds))
        self.action_seconds = max(0.0, float(action_seconds))
        self.auto_stop_action = bool(auto_stop_action)
        self.debounce_hops = max(1, int(debounce_hops))

        self.output_dir: Path | None = None
        self.models: tuple[str, ...] = ()
        self.primary_model: str = ""
        self.settle_ns: int = 0

        self.state: str = "idle"  # idle | countdown | recording | settling
        self.message: str = "Waiting for detector..."
        self.results: dict[int, TrialResult] = {}
        self.subject: str = ""
        self.subject_group: str = "unseen"

        self._active_item: QueueItem | None = None
        self._countdown_end_ns: int = 0
        self._begin_ns: int = 0
        self._end_ns: int = 0
        self._generation: int = 0
        self._wall_start_utc: str = ""
        self._wall_end_utc: str = ""
        self._rows: list[dict[str, Any]] = []
        self._published_generation: dict[str, int] = {}

    def start_run(
        self, output_dir: Path, models: Sequence[str], maximum_age_ns: int
    ) -> None:
        """Bind evaluator to a new detector run directory."""
        self.output_dir = Path(output_dir)
        self.models = tuple(models)
        self.primary_model = self.models[0]
        self.settle_ns = (
            max(window_ns(model) for model in self.models)
            + maximum_age_ns
            + SETTLE_MARGIN_NS
        )
        self.state = "idle"
        self.message = "Waiting for first scored window..."
        self._active_item = None
        self._rows.clear()
        self._published_generation.clear()
        self._persist_subject()

    def set_subject(self, subject: str, subject_group: str = "unseen") -> None:
        """Set subject name/group and write ``subject.json`` to active run folder."""
        self.subject = subject.strip()
        self.subject_group = (subject_group or "unseen").strip()
        self._persist_subject()
        if self.results:
            for res in self.results.values():
                res.subject = self.subject
                res.subject_group = self.subject_group
            self._persist()

    def _persist_subject(self) -> None:
        if self.output_dir is None or not self.output_dir.is_dir():
            return
        payload = {
            "subject": self.subject,
            "subject_group": self.subject_group,
            "updated_utc": datetime.now(UTC).isoformat(),
        }
        _atomic_write_text(
            self.output_dir / "subject.json", json.dumps(payload, indent=2) + "\n"
        )

    def ready(self, generation: int) -> bool:
        """True once the primary model has published in the active generation."""
        return (
            bool(self.primary_model)
            and self.state == "idle"
            and self._published_generation.get(self.primary_model) == generation
        )

    @property
    def active_item(self) -> QueueItem | None:
        """Currently active queue item, or None when idle."""
        return self._active_item

    def countdown_remaining_s(self, clock_ns: int) -> float:
        if self.state != "countdown":
            return 0.0
        return max(0.0, (self._countdown_end_ns - clock_ns) / 1e9)

    def action_elapsed_s(self, clock_ns: int) -> float:
        if self.state != "recording" or not self._begin_ns:
            return 0.0
        return max(0.0, (clock_ns - self._begin_ns) / 1e9)

    def action_remaining_s(self, clock_ns: int) -> float | None:
        if (
            self.state != "recording"
            or not self.auto_stop_action
            or self.action_seconds <= 0
        ):
            return None
        return max(0.0, self.action_seconds - self.action_elapsed_s(clock_ns))

    def settle_remaining_s(self, clock_ns: int) -> float:
        if self.state != "settling":
            return 0.0
        return max(0.0, (self._end_ns + self.settle_ns - clock_ns) / 1e9)

    def settle_total_s(self) -> float:
        return self.settle_ns / 1e9

    def begin_trial(self, item: QueueItem, clock_ns: int, generation: int) -> None:
        """Start countdown (or immediately record if countdown == 0) for ``item``."""
        if not self.ready(generation):
            raise ValueError("Detector is not ready in this generation yet")
        self._active_item = item
        self._generation = generation
        self._rows = []
        self._end_ns = 0
        if self.countdown_seconds > 0:
            self.state = "countdown"
            self._countdown_end_ns = clock_ns + int(self.countdown_seconds * 1e9)
            self._begin_ns = 0
            self._wall_start_utc = ""
            self.message = f"Get ready ({self.countdown_seconds:.0f}s): {item.name}"
        else:
            self.state = "recording"
            self._begin_ns = clock_ns
            self._wall_start_utc = datetime.now(UTC).isoformat()
            self.message = f"PERFORM NOW: {item.name}"

    def stop_trial(self, clock_ns: int) -> None:
        """End action phase and begin post-trial stillness settling."""
        if self.state == "countdown":
            self.cancel_trial("Cancelled during countdown")
            return
        if self.state != "recording":
            raise ValueError("No trial currently recording")
        self._end_ns = clock_ns
        self._wall_end_utc = datetime.now(UTC).isoformat()
        self.state = "settling"
        self.message = "Movement ended — stay still while window settles..."

    def cancel_trial(self, reason: str = "Trial cancelled") -> None:
        self.state = "idle"
        self._active_item = None
        self._rows = []
        self.message = reason

    def skip_item(self, item: QueueItem) -> TrialResult:
        """Mark an item skipped without affecting confusion-matrix metrics."""
        res = TrialResult(
            item_id=item.id,
            name=item.name,
            activity_label=item.activity_label,
            true_label=item.true_label,
            equipment=item.equipment,
            status="skipped",
            generation=0,
            begin_ns=0,
            end_ns=0,
            duration_s=0.0,
            wall_start_utc="",
            wall_end_utc=datetime.now(UTC).isoformat(),
            model_id=self.primary_model or "pcspec_gru-6s",
            threshold=0.5,
            calibrated=False,
            published_windows=0,
            scored_windows=0,
            peak_score=None,
            mean_score=None,
            max_consecutive_hits=0,
            detected_k1=None,
            detected_k4=None,
            first_alert_delay_k1_s=None,
            first_alert_delay_k4_s=None,
            outcome_k1="SKIPPED",
            outcome_k4="SKIPPED",
            note="Skipped by operator",
            subject=self.subject,
            subject_group=self.subject_group,
        )
        self.results[item.id] = res
        self._persist()
        return res

    def update(
        self,
        new_rows: Sequence[dict[str, Any]],
        clock_ns: int,
        generation: int,
        threshold_fn: Callable[[str], tuple[float, bool]],
    ) -> TrialResult | None:
        """Advance state machine with newly read ``predictions.jsonl`` rows."""
        for row in new_rows:
            self._published_generation[row["model_id"]] = int(row["generation"])

        if self.state == "idle":
            if (
                self.ready(generation)
                and self.message == "Waiting for first scored window..."
            ):
                self.message = "Ready — press Start Trial"
            return None

        if generation != self._generation:
            item = self._active_item
            self.state = "idle"
            self._active_item = None
            self._rows = []
            self.message = (
                "ESP radio restarted during trial — wait for recovery and retry"
            )
            if item is not None:
                res = TrialResult(
                    item_id=item.id,
                    name=item.name,
                    activity_label=item.activity_label,
                    true_label=item.true_label,
                    equipment=item.equipment,
                    status="interrupted",
                    generation=self._generation,
                    begin_ns=self._begin_ns,
                    end_ns=clock_ns,
                    duration_s=(
                        max(0.0, (clock_ns - self._begin_ns) / 1e9)
                        if self._begin_ns
                        else 0.0
                    ),
                    wall_start_utc=self._wall_start_utc,
                    wall_end_utc=datetime.now(UTC).isoformat(),
                    model_id=self.primary_model,
                    threshold=threshold_fn(self.primary_model)[0],
                    calibrated=threshold_fn(self.primary_model)[1],
                    published_windows=0,
                    scored_windows=0,
                    peak_score=None,
                    mean_score=None,
                    max_consecutive_hits=0,
                    detected_k1=None,
                    detected_k4=None,
                    first_alert_delay_k1_s=None,
                    first_alert_delay_k4_s=None,
                    outcome_k1="INTERRUPTED",
                    outcome_k4="INTERRUPTED",
                    note="ESP acquisition generation changed during trial",
                    subject=self.subject,
                    subject_group=self.subject_group,
                )
                self.results[item.id] = res
                self._persist()
                return res
            return None

        if self.state == "countdown":
            if clock_ns >= self._countdown_end_ns:
                self.state = "recording"
                self._begin_ns = clock_ns
                self._wall_start_utc = datetime.now(UTC).isoformat()
                assert self._active_item is not None
                self.message = f"PERFORM NOW: {self._active_item.name}"
            return None

        self._rows.extend(new_rows)
        if self.state == "recording":
            if (
                self.auto_stop_action
                and self.action_seconds > 0
                and clock_ns >= self._begin_ns + int(self.action_seconds * 1e9)
            ):
                self.stop_trial(clock_ns)
            return None

        if self.settle_remaining_s(clock_ns) > 0:
            return None

        return self._finalize(threshold_fn)

    def _finalize(
        self, threshold_fn: Callable[[str], tuple[float, bool]]
    ) -> TrialResult:
        item = self._active_item
        assert item is not None
        threshold, calibrated = threshold_fn(self.primary_model)
        matching = [
            row
            for row in self._rows
            if row["model_id"] == self.primary_model
            and int(row["generation"]) == self._generation
            and int(row["start_ns"]) < self._end_ns
            and int(row["end_ns"]) > self._begin_ns
        ]
        (
            published,
            scored,
            peak,
            mean_val,
            max_streak,
            det_k1,
            det_k4,
            d1,
            d4,
        ) = _compute_run_stats(matching, threshold, self.debounce_hops, self._begin_ns)

        status = "completed" if scored > 0 else "unknown"
        note = (
            ""
            if scored > 0
            else f"No scored windows of {published} published (coverage < threshold)"
        )
        res = TrialResult(
            item_id=item.id,
            name=item.name,
            activity_label=item.activity_label,
            true_label=item.true_label,
            equipment=item.equipment,
            status=status,
            generation=self._generation,
            begin_ns=self._begin_ns,
            end_ns=self._end_ns,
            duration_s=max(0.0, (self._end_ns - self._begin_ns) / 1e9),
            wall_start_utc=self._wall_start_utc,
            wall_end_utc=self._wall_end_utc,
            model_id=self.primary_model,
            threshold=threshold,
            calibrated=calibrated,
            published_windows=published,
            scored_windows=scored,
            peak_score=peak,
            mean_score=mean_val,
            max_consecutive_hits=max_streak,
            detected_k1=det_k1,
            detected_k4=det_k4,
            first_alert_delay_k1_s=d1,
            first_alert_delay_k4_s=d4,
            outcome_k1=_classify_outcome(item.is_fall, det_k1),
            outcome_k4=_classify_outcome(item.is_fall, det_k4),
            note=note,
            subject=self.subject,
            subject_group=self.subject_group,
        )
        self.results[item.id] = res
        self.state = "idle"
        self._active_item = None
        self._rows = []
        if scored > 0:
            assert peak is not None
            self.message = (
                f"#{item.id} {item.name}: k1={res.outcome_k1}, k4={res.outcome_k4} "
                f"(peak={peak:.3f}, max_run={max_streak}, {scored}/{published} win)"
            )
        else:
            self.message = f"#{item.id} {item.name}: UNKNOWN ({note})"
        self._persist()
        return res

    def _persist(self) -> None:
        if self.output_dir is None:
            return
        ordered = [self.results[k] for k in sorted(self.results)]
        dict_rows = [asdict(r) for r in ordered]
        _atomic_write_csv(
            self.output_dir / "eval_trials.csv", TRIAL_CSV_FIELDS, dict_rows
        )
        payload = {
            "summary": summarize_results(ordered),
            "trials": dict_rows,
        }
        _atomic_write_text(
            self.output_dir / "eval_trials.json", json.dumps(payload, indent=2) + "\n"
        )


class FreeRoamTracker:
    """Tracks unscripted Phase 2/3 alarm episodes (4 s merge gap) and manual markers."""

    def __init__(self, *, debounce_hops: int = 4) -> None:
        self.debounce_hops = max(1, int(debounce_hops))
        self.output_dir: Path | None = None
        self.active: bool = False
        self.quiet_active: bool = False
        self.fall_marks: int = 0
        self.started_ns: int = 0
        self.elapsed_ns: int = 0
        self.events: list[dict[str, Any]] = []
        self.timeline: list[dict[str, Any]] = []

        self._primary_model: str = ""
        self._episodes_k1: int = 0
        self._episodes_k4: int = 0
        self._last_hit_k1_ns: int | None = None
        self._last_hit_k4_ns: int | None = None
        self._streak: int = 0
        self._last_generation: int | None = None
        self._in_k4_episode: bool = False
        self._scored_windows: int = 0
        self._published_windows: int = 0

    def start_run(self, output_dir: Path, primary_model: str) -> None:
        self.output_dir = Path(output_dir)
        self._primary_model = primary_model
        self.reset_counters()

    def reset_counters(self) -> None:
        self.quiet_active = False
        self.fall_marks = 0
        self._episodes_k1 = 0
        self._episodes_k4 = 0
        self._last_hit_k1_ns = None
        self._last_hit_k4_ns = None
        self._streak = 0
        self._last_generation = None
        self._in_k4_episode = False
        self._scored_windows = 0
        self._published_windows = 0

    def start_session(self, clock_ns: int) -> None:
        self.reset_counters()
        self.active = True
        self.started_ns = clock_ns
        self.elapsed_ns = 0
        self.add_marker("freeroam_start", clock_ns, "Free-roam session started")

    def toggle_quiet(self, clock_ns: int) -> str:
        """Toggle quiet/empty baseline state and record a timestamped marker."""
        if not self.quiet_active:
            self.quiet_active = True
            self.add_marker("quiet_start", clock_ns, "Quiet/empty period started")
            return "quiet_start"
        self.quiet_active = False
        self.add_marker("quiet_end", clock_ns, "Quiet/empty period ended — roaming")
        return "quiet_end"

    def mark_fall(self, clock_ns: int) -> None:
        """Record a spontaneous fall event with counter."""
        self.fall_marks += 1
        self.add_marker(
            "spontaneous_fall", clock_ns, f"Spontaneous fall #{self.fall_marks}"
        )

    def stop_session(self, clock_ns: int) -> None:
        if not self.active:
            return
        self.elapsed_ns = max(0, clock_ns - self.started_ns)
        if self.quiet_active:
            self.quiet_active = False
            self.add_marker(
                "quiet_end", clock_ns, "Quiet/empty ended (session stopped)"
            )
        self.active = False
        self.add_marker("freeroam_stop", clock_ns, "Free-roam session stopped")

    def add_marker(self, event_type: str, clock_ns: int, note: str = "") -> None:
        elapsed_s = (
            max(0.0, (clock_ns - self.started_ns) / 1e9) if self.started_ns else 0.0
        )
        row = {
            "wall_utc": datetime.now(UTC).isoformat(),
            "host_monotonic_ns": clock_ns,
            "elapsed_s": f"{elapsed_s:.1f}",
            "event_type": event_type,
            "note": note,
        }
        self.events.append(row)
        self.timeline.append(
            {
                "elapsed_s": elapsed_s,
                "event_type": event_type,
                "note": note,
            }
        )
        if self.output_dir is not None:
            _atomic_write_csv(
                self.output_dir / "freeroam_events.csv",
                ("wall_utc", "host_monotonic_ns", "elapsed_s", "event_type", "note"),
                self.events,
            )

    def update(
        self,
        new_rows: Sequence[dict[str, Any]],
        clock_ns: int,
        threshold_fn: Callable[[str], tuple[float, bool]],
    ) -> dict[str, Any]:
        if self.active:
            self.elapsed_ns = max(0, clock_ns - self.started_ns)
        if not self.active or not self._primary_model:
            return self.stats()

        threshold, _ = threshold_fn(self._primary_model)
        relevant = sorted(
            (r for r in new_rows if r["model_id"] == self._primary_model),
            key=lambda r: int(r["end_ns"]),
        )
        for row in relevant:
            self._published_windows += 1
            gen = int(row["generation"])
            if self._last_generation is not None and gen != self._last_generation:
                self._streak = 0
                self._in_k4_episode = False
            self._last_generation = gen
            score = row.get("score")
            end_t = int(row["end_ns"])
            if score is None:
                self._streak = 0
                continue
            self._scored_windows += 1
            if float(score) >= threshold:
                self._streak += 1
                if (
                    self._last_hit_k1_ns is None
                    or end_t - self._last_hit_k1_ns >= EPISODE_MERGE_GAP_NS
                ):
                    self._episodes_k1 += 1
                self._last_hit_k1_ns = end_t

                if self._streak >= self.debounce_hops:
                    if (
                        self._last_hit_k4_ns is None
                        or end_t - self._last_hit_k4_ns >= EPISODE_MERGE_GAP_NS
                    ):
                        self._episodes_k4 += 1
                        ev_t = max(0.0, (end_t - self.started_ns) / 1e9)
                        self.timeline.append(
                            {
                                "elapsed_s": ev_t,
                                "event_type": "alarm_k4",
                                "note": (
                                    f"Fall detected! score={float(score):.3f} ≥ τ={threshold:.3f}"
                                ),
                            }
                        )
                    self._last_hit_k4_ns = end_t
            else:
                self._streak = 0
        return self.stats()

    def stats(self) -> dict[str, Any]:
        hours = self.elapsed_ns / 3.6e12
        return {
            "active": self.active,
            "quiet_active": self.quiet_active,
            "fall_marks": self.fall_marks,
            "marker_count": len(self.events),
            "elapsed_s": self.elapsed_ns / 1e9,
            "episodes_k1": self._episodes_k1,
            "episodes_k4": self._episodes_k4,
            "ep_hr_k1": (self._episodes_k1 / hours) if hours > 1e-4 else 0.0,
            "ep_hr_k4": (self._episodes_k4 / hours) if hours > 1e-4 else 0.0,
            "scored_windows": self._scored_windows,
            "published_windows": self._published_windows,
        }


__all__ = [
    "EPISODE_MERGE_GAP_NS",
    "TRIAL_CSV_FIELDS",
    "FreeRoamTracker",
    "PredictionLog",
    "QueueItem",
    "TrialEvaluator",
    "TrialResult",
    "load_queue",
    "sanitize_subject",
    "save_queue",
    "summarize_results",
]
