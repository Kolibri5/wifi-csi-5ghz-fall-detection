"""Per-recording CSI quality measurements computed from the frame tables."""

from typing import Any

import numpy as np
import polars as pl

from ...radio.phase import DEFAULT_PHASE_AMPLITUDE_FLOOR, phase_slot_mask
from ..session_frames import AnalysisSession
from ._timeline import PHASES

_COLUMNS = (
    "sequence",
    "rx_radio_us",
    "transmitter_mac",
    "sig_mode",
    "mcs",
    "bandwidth",
    "stbc",
    "first_word_invalid",
    "csi",
    "capture_time_ns",
)
_MODULUS = 2**32
_HALF_RANGE = 2**31
_CHUNK_ROWS = 2048
_READ_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    RuntimeError,
    pl.exceptions.PolarsError,
)
METRIC_SCHEMA = {
    "has_frames": pl.Boolean,
    "raw_csi_rows": pl.Int64,
    "sensing_link_rows": pl.Int64,
    "phase_mask_supported_rows": pl.Int64,
    "phase_mask_unreadable_rows": pl.Int64,
    "phase_mask_unsupported_rows": pl.Int64,
    "phase_usable_subcarriers_sum": pl.Int64,
    "phase_max_subcarriers_sum": pl.Int64,
    "unassigned_phase_rows": pl.Int64,
    "read_error": pl.String,
    "sequence_missing_frames": pl.Int64,
    "sequence_duplicates": pl.Int64,
    "sequence_out_of_order": pl.Int64,
    "timestamp_interval_count": pl.Int64,
    "timestamp_elapsed_seconds": pl.Float64,
    "effective_sampling_rate_hz": pl.Float64,
    "median_interval_ms": pl.Float64,
    "p95_interval_ms": pl.Float64,
    "max_interval_ms": pl.Float64,
    "timestamp_gap_intervals": pl.Int64,
    "estimated_missing_from_timestamp_gaps": pl.Int64,
    "timestamp_wraps": pl.Int64,
    "timestamp_resets": pl.Int64,
    "timestamp_duplicates": pl.Int64,
    "phase_usable_subcarriers_mean": pl.Float64,
    "phase_usable_fraction": pl.Float64,
}


def _phase_counts(sensing: pl.DataFrame) -> dict[str, int]:
    """Count rows by phase-mask support and usable subcarriers.

    Args:
        sensing: Sensing-link frames with ``csi``, ``stbc`` and
            ``first_word_invalid`` columns.

    Returns:
        Totals of supported, unreadable and unsupported rows plus the usable
        and maximum subcarrier sums of the supported rows.
    """
    totals = {
        "phase_mask_supported_rows": 0,
        "phase_mask_unreadable_rows": 0,
        "phase_mask_unsupported_rows": 0,
        "phase_usable_subcarriers_sum": 0,
        "phase_max_subcarriers_sum": 0,
    }
    for chunk in sensing.iter_slices(_CHUNK_ROWS):
        keyed = chunk.select(
            pl.col("csi"),
            pl.col("csi").bin.size().cast(pl.Int64).alias("declared"),
            pl.col("stbc").cast(pl.Int64),
            pl.col("first_word_invalid").cast(pl.Int64),
        )
        # Each group shares one immutable physical-slot mask. Only the
        # amplitudes differ across packets, so evaluate a group with NumPy.
        for (declared, stbc, first_word), group in keyed.partition_by(
            ["declared", "stbc", "first_word_invalid"], as_dict=True
        ).items():
            if declared <= 0 or declared % 2:
                totals["phase_mask_unreadable_rows"] += group.height
                continue
            payload = b"".join(group["csi"].to_list())
            matrix = np.frombuffer(payload, dtype=np.int8).reshape(
                group.height, declared
            )
            mask = phase_slot_mask(
                sig_mode=4,
                bandwidth=0,
                stbc=int(stbc),
                pair_count=int(declared) // 2,
                first_word_invalid=bool(first_word),
            )
            if not mask:
                totals["phase_mask_unsupported_rows"] += len(matrix)
                continue
            imaginary = matrix[:, 0::2].astype(np.float64)
            real = matrix[:, 1::2].astype(np.float64)
            amplitude = np.hypot(real, imaginary)
            usable = np.asarray(mask)[None, :] & (
                amplitude >= DEFAULT_PHASE_AMPLITUDE_FLOOR
            )
            totals["phase_mask_supported_rows"] += len(matrix)
            totals["phase_usable_subcarriers_sum"] += int(usable.sum())
            totals["phase_max_subcarriers_sum"] += int(sum(mask) * len(matrix))
    return totals


def _interval_metrics(
    sequences: np.ndarray, timestamps: np.ndarray, rate: float
) -> dict:
    sequence_deltas = np.diff(sequences) % _MODULUS
    forward = (sequence_deltas > 0) & (sequence_deltas < _HALF_RANGE)
    raw = np.diff(timestamps)
    wraps = raw < -_HALF_RANGE
    resets = (raw < 0) & ~wraps
    adjusted = np.where(wraps, raw + _MODULUS, raw)
    deltas = adjusted[adjusted > 0].astype(np.float64)
    elapsed = float(deltas.sum() / 1e6)
    period = 1e6 / rate
    gaps = deltas[deltas > 1.5 * period]
    return {
        "sequence_missing_frames": int((sequence_deltas[forward] - 1).sum()),
        "sequence_duplicates": int((sequence_deltas == 0).sum()),
        "sequence_out_of_order": int((sequence_deltas >= _HALF_RANGE).sum()),
        "timestamp_interval_count": len(deltas),
        "timestamp_elapsed_seconds": elapsed,
        "effective_sampling_rate_hz": len(deltas) / elapsed if elapsed else None,
        "median_interval_ms": float(np.median(deltas) / 1000) if len(deltas) else None,
        "p95_interval_ms": float(np.percentile(deltas, 95) / 1000)
        if len(deltas)
        else None,
        "max_interval_ms": float(deltas.max() / 1000) if len(deltas) else None,
        "timestamp_gap_intervals": len(gaps),
        "estimated_missing_from_timestamp_gaps": int(
            np.maximum(np.rint(gaps / period) - 1, 0).sum()
        ),
        "timestamp_wraps": int(wraps.sum()),
        "timestamp_resets": int(resets.sum()),
        "timestamp_duplicates": int((raw == 0).sum()),
    }


def _recording_frames(
    session: AnalysisSession, attempt_key: str, receiver_id: str
) -> pl.DataFrame | None:
    """Read the frames of one recording in journal (delivery) order.

    Returns ``None`` when the frame tables hold no window for the attempt.
    """
    if attempt_key not in session.windows:
        return None
    return pl.DataFrame(
        session.attempt_frames(attempt_key, receiver_id, list(_COLUMNS))
    )


def scan_receiver(
    session: AnalysisSession,
    attempt_key: str,
    receiver_id: str,
    rate: float,
    intervals: dict,
) -> dict[str, Any]:
    """Measure one receiver recording without retaining CSI payloads.

    Frames are read in journal order, which is delivery order, so sequence
    ordering metrics describe the transport. Phase packet counts assign sensing
    frames to phases by capture time, the same clock as the analysis packets.

    Args:
        session: Analysis session holding the frame tables.
        attempt_key: Attempt identifier from ``session.attempts``.
        receiver_id: Receiver identifier such as ``"rx-1"``.
        rate: Nominal sampling rate in hertz.
        intervals: Phase name to ``(start_ns, stop_ns)`` host-clock intervals.

    Returns:
        A JSON-serializable mapping with ``metrics`` and ``phase_counts``.
        Read failures are reported in ``metrics["read_error"]``.
    """
    metrics: dict[str, Any] = {
        "has_frames": False,
        "raw_csi_rows": 0,
        "sensing_link_rows": 0,
        "phase_mask_supported_rows": 0,
        "phase_mask_unreadable_rows": 0,
        "phase_mask_unsupported_rows": 0,
        "phase_usable_subcarriers_sum": 0,
        "phase_max_subcarriers_sum": 0,
        "unassigned_phase_rows": 0,
        "read_error": "",
    }
    phase_counts = dict.fromkeys(PHASES, 0)
    sequences = timestamps = np.array([], dtype=np.int64)
    try:
        table = _recording_frames(session, attempt_key, receiver_id)
        rows = 0 if table is None else table.height
        metrics["raw_csi_rows"] = rows
        metrics["has_frames"] = rows > 0
        if table is not None and rows:
            sensing = table.filter(
                (pl.col("transmitter_mac") == session.transmitter_mac)
                & (pl.col("sig_mode") == 4)
                & (pl.col("mcs") == 0)
                & (pl.col("bandwidth") == 0)
            )
            metrics["sensing_link_rows"] = sensing.height
            sequences = sensing["sequence"].to_numpy().astype(np.int64) % _MODULUS
            timestamps = sensing["rx_radio_us"].to_numpy().astype(np.int64) % _MODULUS
            metrics.update(_phase_counts(sensing))
            capture = sensing["capture_time_ns"].to_numpy()
            for phase, (start, stop) in intervals.items():
                if phase in phase_counts and stop is not None and stop >= start:
                    phase_counts[phase] += int(
                        ((capture >= start) & (capture < stop)).sum()
                    )
    except _READ_ERRORS as exc:
        metrics["read_error"] = f"frames: {exc}"
    metrics.update(_interval_metrics(sequences, timestamps, rate))
    metrics["unassigned_phase_rows"] = metrics["sensing_link_rows"] - sum(
        phase_counts.values()
    )
    supported = metrics["phase_mask_supported_rows"]
    maximum = metrics["phase_max_subcarriers_sum"]
    metrics["phase_usable_subcarriers_mean"] = (
        metrics["phase_usable_subcarriers_sum"] / supported if supported else None
    )
    metrics["phase_usable_fraction"] = (
        metrics["phase_usable_subcarriers_sum"] / maximum if maximum else None
    )
    return {"metrics": metrics, "phase_counts": phase_counts}
