"""Fast WSL-friendly index loader preserving exact ``load_sequence_index`` checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl
from fall_detection.analysis.sequence.segments import RECEIVER_COUNT, TONE_LAYOUTS


def load_sequence_index_fast(
    root: Path,
    *,
    datasets: tuple[str, ...],
    durations: tuple[int, ...],
    verify_files: bool = True,
) -> tuple[pl.DataFrame, dict]:
    """Load amplitude-sequence metadata without per-row ``Path.resolve()`` RPCs.

    Performs the same schema, metadata SHA-256, count, shard size, and
    120 Hz presence SHA-256 checks as
    :func:`fall_detection.analysis.sequence.training_data.load_sequence_index`
    when ``verify_files=True``, while resolving each dataset root only once.
    """
    frames: list[pl.DataFrame] = []
    sources: dict = {}
    layouts: set[int] = set()
    expected_coords = [
        {
            "receivers": [f"rx-{i}" for i in range(1, RECEIVER_COUNT + 1)],
            "subcarriers": list(tones),
        }
        for tones in TONE_LAYOUTS.values()
    ]

    for name in datasets:
        folder = root / name
        folder_resolved = folder.resolve()
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["schema"] != "amplitude_sequence":
            raise ValueError(f"Unsupported export schema: {folder}")
        if manifest["coordinates"] not in expected_coords:
            raise ValueError(f"Unexpected feature coordinates: {folder}")
        layouts.add(len(manifest["coordinates"]["subcarriers"]))
        if len(layouts) > 1:
            raise ValueError("Selected exports differ in their tone layout")

        index_path = folder / "window_index.parquet"
        shard_path = folder / "signals.parquet"
        if verify_files:
            for filename in (
                "window_index.parquet",
                "segments.parquet",
                "signals.parquet",
            ):
                if (
                    hashlib.sha256((folder / filename).read_bytes()).hexdigest()
                    != manifest["metadata_sha256"][filename]
                ):
                    raise ValueError(f"Metadata hash differs: {folder / filename}")

        index = pl.read_parquet(index_path)
        shards = pl.read_parquet(shard_path)
        if (
            len(shards) != manifest["counts"]["segments"]
            or len(index) != manifest["counts"]["windows"]
        ):
            raise ValueError(f"Export counts differ: {folder}")
        if set(index["signal"]) != set(shards["signal"]):
            raise ValueError(f"Signal ledger differs: {folder}")

        signal_map: dict[str, str] = {}
        for row in shards.iter_rows(named=True):
            rel = row["signal"]
            if verify_files:
                path = (folder / rel).resolve()
                if not path.is_relative_to(folder_resolved):
                    raise ValueError("Signal path escapes dataset directory")
                if path.stat().st_size != row["bytes"]:
                    raise ValueError(f"Signal size differs: {path}")
                if manifest["parameters"]["target_hz"] == 120:
                    presence_path = folder / row["presence"]
                    if (
                        hashlib.sha256(presence_path.read_bytes()).hexdigest()
                        != row["presence_sha256"]
                    ):
                        raise ValueError(f"Presence mask differs: {presence_path}")
                signal_map[rel] = str(path)
            else:
                signal_map[rel] = str(folder_resolved / rel)

        frames.append(
            index.with_columns(
                pl.lit(name).alias("dataset"),
                pl.lit(manifest["parameters"]["target_hz"]).alias("rate_hz"),
                pl.col("signal").replace_strict(signal_map).alias("path"),
            )
        )
        sources[name] = {
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
            "signals_sha256": hashlib.sha256(shard_path.read_bytes()).hexdigest(),
            "source": manifest["source"],
            "parameters": manifest["parameters"],
            "signals": shards.to_dicts(),
        }

    joined = pl.concat(frames).sort("dataset", "duration", "signal", "start")
    if not set(joined["target"].unique()) <= {0, 1}:
        raise ValueError("Expected binary targets")
    if set(joined["duration"].unique()) != set(durations):
        raise ValueError("Export window durations differ from the experiment")
    if (
        joined.select("dataset", "segment_id", "duration", "start").unique().height
        != joined.height
    ):
        raise ValueError("Duplicate window bounds")
    return joined.with_row_index("window_id"), sources
