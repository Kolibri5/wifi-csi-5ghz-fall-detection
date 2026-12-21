"""Thesis training, evaluation, ablation, nested validation, confound, and export suite.

Keeps the entire preprocessing pipeline (02_preprocess, export_signed.py, and
the 5-PC + 64-pt masked STFT front end) completely unchanged, while systematically
evaluating modified training methods and head architectures across:
1. Strict 4-fold Leave-One-Participant-Out (LOPO) x 5 seeds (M0..M4).
2. Controlled component ablation on the winning architecture.
3. Strict 12-fold Nested Unseen-Participant Validation (val != test != train).
4. Four anti-cheating confound sanity checks (still-window, 1s countdown,
   per-activity breakdown, and label-shuffle).
5. Live-hop (250 ms) fast-movement and temporal debounce (k=1,2,4,8) analysis.
6. Final 10-dataset training, ONNX opset-18 export, Rust parity, and latency.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.io_fast import load_sequence_index_fast
from experiments.models import (
    CANDIDATE_MODELS,
    PCSpectrumFrontEnd,
    augment_features,
    count_parameters,
)
from fall_detection._radio_native import PcSpectrumFrontEnd
from fall_detection.analysis.comparison import attempt_scores
from fall_detection.analysis.sequence.training_data import (
    Normalizer,
    SegmentStore,
    SequenceDataset,
    fit_normalizer,
    hold_out_dataset,
    restrict_positives_to_bursts,
    split_sequence_attempts,
)
from fall_detection.recording.reader import open_recorded

DATASETS = (
    "subject_b",
    "subject_c",
    "continuous_non_fall",
    "subject_d",
    "subject_a",
    "empty_room",
    "stand_subject_b",
    "stand_subject_c",
    "stand_subject_d",
    "random_activity",
)
PARTICIPANTS = ("subject_a", "subject_b", "subject_c", "subject_d")
SESSION_IDS = {
    "subject_b": "20261104T081805521126Z",
    "subject_c": "20261109T131546367822Z",
    "subject_d": "20261130T113448134833Z",
    "subject_a": "20261201T073526508254Z",
}
SIGNED_ROOT = ROOT / "data/processed/amplitude_sequence/120hz-signed_difference"
DEFAULT_ROOT = ROOT / "data/processed/amplitude_sequence/120hz"
RAW_SESSIONS_ROOT = ROOT / "data/raw/sessions"
OUT_ROOT = ROOT / "artifacts/summaries"

SAMPLE_RATE = 120
DURATION = 6
WINDOW_FRAMES = SAMPLE_RATE * DURATION  # 720
SPLIT_SEED = 42
TEST_FRACTION = 0.2
VALIDATION_FRACTION = 0.2
SEEDS = (42, 43, 44, 45, 46)
NESTED_SEEDS = (42, 43, 44)
FULL_SEEDS = (42, 43, 44, 45)
MERGE_SAMPLES = 4 * SAMPLE_RATE

LOPO_FOLDS: dict[str, dict[str, tuple[str, ...]]] = {
    "subject_a": {
        "held_out": ("subject_a",),
        "keep_split": ("continuous_non_fall", "empty_room", "random_activity"),
    },
    "subject_b": {
        "held_out": ("subject_b", "stand_subject_b", "random_activity"),
        "keep_split": ("continuous_non_fall", "empty_room"),
    },
    "subject_c": {
        "held_out": ("subject_c", "stand_subject_c", "random_activity"),
        "keep_split": ("continuous_non_fall", "empty_room"),
    },
    "subject_d": {
        "held_out": ("subject_d", "stand_subject_d", "random_activity"),
        "keep_split": ("continuous_non_fall", "empty_room"),
    },
}


@dataclass(frozen=True)
class RecipeConfig:
    """Hyperparameters controlling optimization, augmentation, and loss."""

    name: str
    optimizer: str = "adamw"
    lr: float = 1.5e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    epochs: int = 40
    warmup_epochs: int = 3
    patience: int = 10
    batch_size: int = 32
    clip_norm: float = 1.0
    use_cosine: bool = True
    use_augment: bool = True
    focal_gamma: float = 1.5
    label_smoothing: float = 0.02
    hard_negative_weight: float = 2.0
    random_activity_weight: float = 5.0
    ema_decay: float = 0.985


BASELINE_RECIPE = RecipeConfig(
    name="baseline",
    optimizer="adam",
    lr=1e-3,
    min_lr=1e-3,
    weight_decay=0.0,
    epochs=30,
    warmup_epochs=0,
    patience=5,
    batch_size=32,
    clip_norm=1.0,
    use_cosine=False,
    use_augment=False,
    focal_gamma=0.0,
    label_smoothing=0.0,
    hard_negative_weight=1.0,
    random_activity_weight=5.0,
    ema_decay=0.0,
)

UPGRADED_RECIPE = RecipeConfig(name="upgraded")

ABLATION_VARIANTS: tuple[tuple[str, RecipeConfig], ...] = (
    ("A1_arch_only", BASELINE_RECIPE),
    (
        "A2_arch_reg",
        RecipeConfig(
            name="A2_arch_reg",
            focal_gamma=0.0,
            label_smoothing=0.0,
            hard_negative_weight=1.0,
        ),
    ),
    (
        "A3_arch_reg_hn2",
        RecipeConfig(
            name="A3_arch_reg_hn2",
            focal_gamma=0.0,
            label_smoothing=0.0,
            hard_negative_weight=2.0,
        ),
    ),
    ("A4_arch_reg_focal_hn2", UPGRADED_RECIPE),
    (
        "A5_arch_reg_focal_hn3",
        RecipeConfig(
            name="A5_arch_reg_focal_hn3",
            focal_gamma=1.5,
            label_smoothing=0.02,
            hard_negative_weight=3.0,
        ),
    ),
)
ABLATION_RECIPES: dict[str, RecipeConfig] = dict(ABLATION_VARIANTS)


@dataclass
class FoldSpectralCache:
    """GPU-resident per-window front-end spectra ``(logp, ok)`` for one fold."""

    split_frame: pl.DataFrame
    normalizer: Normalizer
    logp: torch.Tensor  # [N, 4, 83, 32]
    ok: torch.Tensor  # [N, 4, 83]
    rows: list[dict]
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def set_deterministic(seed: int) -> None:
    """Set RNG seeds and deterministic PyTorch backends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_hard_negative(row: dict) -> bool:
    """Return True for action-cue posture transitions (non-fall)."""
    return (
        int(row["target"]) == 0
        and row.get("center_phase") == "action"
        and "_to_" in str(row.get("activity_label", ""))
    )


def balanced_log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute mean of per-class binary log loss."""
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    losses = [
        float(
            -np.log(
                np.where(labels == 1, clipped, 1.0 - clipped)[labels == label]
            ).mean()
        )
        for label in (0, 1)
        if np.any(labels == label)
    ]
    return float(np.mean(losses)) if losses else 0.0


def load_base_split_and_bursts() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Load unchanged signed-difference 6 s split, burst table, and dataset hours."""
    index, _ = load_sequence_index_fast(
        SIGNED_ROOT, datasets=DATASETS, durations=(2, 4, 6), verify_files=False
    )
    base_split = split_sequence_attempts(
        index,
        seed=SPLIT_SEED,
        test_fraction=TEST_FRACTION,
        validation_fraction=VALIDATION_FRACTION,
    ).filter(pl.col("duration") == DURATION)

    bursts = pl.concat(
        [
            pl.read_parquet(DEFAULT_ROOT / name / "main_bursts.parquet").filter("found")
            for name in DATASETS
        ]
    )

    seg_hours: dict[str, dict[str, float]] = {}
    for name in DATASETS:
        segs = pl.read_parquet(DEFAULT_ROOT / name / "segments.parquet")
        seg_hours[name] = {
            row["segment_id"]: float(row["samples"]) / SAMPLE_RATE / 3600.0
            for row in segs.iter_rows(named=True)
        }
    return base_split, bursts, seg_hours


def prepare_fold_cache(
    split_df: pl.DataFrame,
    bursts: pl.DataFrame,
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> FoldSpectralCache:
    """Apply burst filtering on train/val, fit training normalizer, cache spectra."""
    split_burst = restrict_positives_to_bursts(
        split_df, bursts, splits=("train", "validation")
    )
    normalizer = fit_normalizer(split_burst, SegmentStore())
    dataset = SequenceDataset(split_burst, normalizer, SegmentStore())

    logp_chunks, ok_chunks, rows = [], [], []
    with torch.inference_mode():
        for batch_np, batch_rows in dataset.batches(32):
            x = torch.from_numpy(batch_np).to(device, non_blocking=True)
            logp, ok = front_end.spectrum(x)
            logp_chunks.append(logp)
            ok_chunks.append(ok)
            rows.extend(batch_rows)

    logp_all = torch.cat(logp_chunks, dim=0)
    ok_all = torch.cat(ok_chunks, dim=0)
    splits = np.array([row["split"] for row in rows])
    return FoldSpectralCache(
        split_frame=split_burst,
        normalizer=normalizer,
        logp=logp_all,
        ok=ok_all,
        rows=rows,
        train_indices=np.flatnonzero(splits == "train"),
        val_indices=np.flatnonzero(splits == "validation"),
        test_indices=np.flatnonzero(splits == "test"),
    )


def _move_cache(cache: FoldSpectralCache, device: torch.device | str) -> None:
    """Move cached spectral tensors to ``device`` when not already resident there."""
    target = torch.device(device)
    if cache.logp.numel() > 0 and cache.logp.device != target:
        cache.logp = cache.logp.to(target, non_blocking=True)
        cache.ok = cache.ok.to(target, non_blocking=True)


def _ordered_rows(split_df: pl.DataFrame) -> list[dict]:
    """Return split rows in the deterministic path-partition, start-sorted order."""
    rows: list[dict] = []
    for part in split_df.partition_by("path", maintain_order=True):
        rows.extend(part.sort("start").to_dicts())
    return rows


def build_all_fold_caches(
    base_split: pl.DataFrame,
    bursts: pl.DataFrame,
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> tuple[
    dict[str, FoldSpectralCache],
    dict[tuple[str, str], FoldSpectralCache],
    FoldSpectralCache,
]:
    """Build all 17 fold caches (11 unique normalizers) in 2 sequential disk passes."""
    t_start = perf_counter()
    print(
        "\n=== Building all fold caches in 2 sequential segment passes ===",
        flush=True,
    )

    # 1. Define the 11 unique training specs (4 LOPO + 6 unordered nested pairs + 1 full)
    specs: list[dict] = []
    for participant in PARTICIPANTS:
        cfg = LOPO_FOLDS[participant]
        split_df = restrict_positives_to_bursts(
            hold_out_dataset(base_split, cfg["held_out"], keep_split=cfg["keep_split"]),
            bursts,
            splits=("train", "validation"),
        )
        rows = _ordered_rows(split_df)
        train_wids = {int(r["window_id"]) for r in rows if r["split"] == "train"}
        union_wids = [int(r["window_id"]) for r in rows]
        specs.append(
            {
                "kind": "lopo",
                "key": participant,
                "split_df": split_df,
                "rows": rows,
                "train_wids": train_wids,
                "union_wids": union_wids,
            }
        )

    nested_groups: dict[frozenset[int], list[dict]] = {}
    for test_part in PARTICIPANTS:
        for val_part in PARTICIPANTS:
            if val_part == test_part:
                continue
            sdf = restrict_positives_to_bursts(
                _assign_nested_split(
                    base_split, val_part=val_part, test_part=test_part
                ),
                bursts,
                splits=("train", "validation"),
            )
            rlist = _ordered_rows(sdf)
            tw = frozenset(int(r["window_id"]) for r in rlist if r["split"] == "train")
            nested_groups.setdefault(tw, []).append(
                {
                    "val_part": val_part,
                    "test_part": test_part,
                    "split_df": sdf,
                    "rows": rlist,
                }
            )

    for train_wids_frozen, views in nested_groups.items():
        seen_wids: set[int] = set()
        union_wids: list[int] = []
        for view in views:
            for r in view["rows"]:
                wid = int(r["window_id"])
                if wid not in seen_wids:
                    seen_wids.add(wid)
                    union_wids.append(wid)
        specs.append(
            {
                "kind": "nested_group",
                "views": views,
                "train_wids": set(train_wids_frozen),
                "union_wids": union_wids,
            }
        )

    full_df = restrict_positives_to_bursts(
        base_split, bursts, splits=("train", "validation")
    )
    full_rows = _ordered_rows(full_df)
    specs.append(
        {
            "kind": "full",
            "key": "full",
            "split_df": full_df,
            "rows": full_rows,
            "train_wids": {
                int(r["window_id"]) for r in full_rows if r["split"] == "train"
            },
            "union_wids": [int(r["window_id"]) for r in full_rows],
        }
    )

    n_specs = len(specs)
    fingerprint = (
        n_specs,
        tuple((len(s["train_wids"]), len(s["union_wids"])) for s in specs),
    )
    cache_file = Path("/tmp/csi_fall_detection_fold_caches_v1.pt")
    wid_to_slot: list[dict[int, int]] = [
        {wid: pos for pos, wid in enumerate(s["union_wids"])} for s in specs
    ]

    loaded_cache = None
    if cache_file.exists():
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        if payload.get("fingerprint") == fingerprint:
            loaded_cache = payload
            print(
                f"  Loaded precomputed {n_specs}-spec spectral cache from {cache_file} "
                f"in {perf_counter() - t_start:.1f}s",
                flush=True,
            )

    if loaded_cache is not None:
        normalizers = [
            Normalizer(mean, scale, cnt) for mean, scale, cnt in loaded_cache["norms"]
        ]
        logp_cpu = loaded_cache["logp"]
        ok_cpu = loaded_cache["ok"]
    else:
        all_train_wids = set().union(*(s["train_wids"] for s in specs))
        all_needed_wids = set().union(*(slot.keys() for slot in wid_to_slot))

        # Partition base_split segments once
        segments = [
            (part["path"][0], part.sort("start").to_dicts())
            for part in base_split.partition_by("path", maintain_order=True)
        ]
        store = SegmentStore()

        # Pass 1: Fit all exact training normalizers in one pass over segment files
        t_p1 = perf_counter()
        totals: list[np.ndarray | None] = [None] * n_specs
        squares: list[np.ndarray | None] = [None] * n_specs
        counts: list[np.ndarray | None] = [None] * n_specs
        for path, seg_rows in segments:
            kept_rows = [r for r in seg_rows if int(r["window_id"]) in all_train_wids]
            if not kept_rows:
                continue
            sig = store.read(path)
            vals = np.stack([sig[r["start"] : r["stop"]] for r in kept_rows]).reshape(
                len(kept_rows), WINDOW_FRAMES, -1
            )
            mask = np.isfinite(vals)
            clean64 = np.where(mask, vals, 0).astype(np.float64)
            row_sum = clean64.sum(axis=1)
            row_sq = (clean64 * clean64).sum(axis=1)
            row_cnt = mask.sum(axis=1)
            kept_wids = [int(r["window_id"]) for r in kept_rows]
            feat_dim = clean64.shape[-1]
            for k, spec in enumerate(specs):
                tw = spec["train_wids"]
                pos_list = [idx for idx, wid in enumerate(kept_wids) if wid in tw]
                if not pos_list:
                    continue
                if totals[k] is None:
                    totals[k] = np.zeros(feat_dim, dtype=np.float64)
                    squares[k] = np.zeros(feat_dim, dtype=np.float64)
                    counts[k] = np.zeros(feat_dim, dtype=np.int64)
                totals[k] += row_sum[pos_list].sum(axis=0)
                squares[k] += row_sq[pos_list].sum(axis=0)
                counts[k] += row_cnt[pos_list].sum(axis=0)

        normalizers = []
        for k in range(n_specs):
            tot, sq, cnt = totals[k], squares[k], counts[k]
            assert tot is not None and sq is not None and cnt is not None
            mean = np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)
            variance = (
                np.divide(sq, cnt, out=np.zeros_like(sq), where=cnt > 0) - mean**2
            )
            scale = np.sqrt(np.maximum(variance, 0))
            scale[(scale < 1e-6) | (cnt == 0)] = 1
            normalizers.append(
                Normalizer(mean.astype(np.float32), scale.astype(np.float32), cnt)
            )
        print(
            f"  Pass 1 ({n_specs} normalizers) finished in {perf_counter() - t_p1:.1f}s",
            flush=True,
        )

        # Pass 2: Normalize on GPU and compute all (logp, ok) tensors in CPU RAM
        t_p2 = perf_counter()
        logp_cpu = [
            torch.empty((len(s["union_wids"]), 4, 83, 32), dtype=torch.float32)
            for s in specs
        ]
        ok_cpu = [
            torch.empty((len(s["union_wids"]), 4, 83), dtype=torch.bool) for s in specs
        ]
        means_g = [
            torch.from_numpy(n.mean).to(device).view(1, 1, -1) for n in normalizers
        ]
        scales_g = [
            torch.from_numpy(n.scale).to(device).view(1, 1, -1) for n in normalizers
        ]

        total_segs = len(segments)
        for seg_idx, (path, seg_rows) in enumerate(segments, start=1):
            kept_rows = [r for r in seg_rows if int(r["window_id"]) in all_needed_wids]
            if not kept_rows:
                continue
            sig = store.read(path)
            present = None
            if kept_rows[0].get("rate_hz") == 120:
                pres_path = Path(path).with_name(Path(path).stem + ".presence.npy")
                present = np.load(pres_path, mmap_mode="r", allow_pickle=False)

            for chunk_start in range(0, len(kept_rows), 64):
                chunk_rows = kept_rows[chunk_start : chunk_start + 64]
                vals = np.stack(
                    [sig[r["start"] : r["stop"]] for r in chunk_rows]
                ).reshape(len(chunk_rows), WINDOW_FRAMES, -1)
                mask = np.isfinite(vals)
                vals_clean = np.where(mask, vals, 0).astype(np.float32, copy=False)
                vals_g = torch.from_numpy(vals_clean).to(device, non_blocking=True)
                mask_g = torch.from_numpy(mask).to(device, non_blocking=True)
                mask_fg = mask_g.float()
                pres_g = None
                if present is not None:
                    pres_np = np.stack(
                        [present[r["start"] : r["stop"]] for r in chunk_rows]
                    ).astype(np.float32, copy=False)
                    pres_g = torch.from_numpy(pres_np).to(device, non_blocking=True)

                chunk_wids = [int(r["window_id"]) for r in chunk_rows]
                with torch.inference_mode():
                    for k in range(n_specs):
                        slot_map = wid_to_slot[k]
                        sub_pairs = [
                            (idx, slot_map[wid])
                            for idx, wid in enumerate(chunk_wids)
                            if wid in slot_map
                        ]
                        if not sub_pairs:
                            continue
                        for sb_start in range(0, len(sub_pairs), 32):
                            sb = sub_pairs[sb_start : sb_start + 32]
                            pos_t = torch.tensor(
                                [p for p, _ in sb], dtype=torch.long, device=device
                            )
                            vc = vals_g[pos_t]
                            mc = mask_g[pos_t]
                            mfc = mask_fg[pos_t]
                            scaled = torch.where(
                                mc, (vc - means_g[k]) / scales_g[k], 0.0
                            )
                            if pres_g is not None:
                                x = torch.cat((scaled, mfc, pres_g[pos_t]), dim=-1)
                            else:
                                x = torch.cat((scaled, mfc), dim=-1)
                            lp_b, ok_b = front_end.spectrum(x)
                            slot_t = torch.tensor([s for _, s in sb], dtype=torch.long)
                            logp_cpu[k][slot_t] = lp_b.cpu()
                            ok_cpu[k][slot_t] = ok_b.cpu()

            if seg_idx % 200 == 0 or seg_idx == total_segs:
                print(
                    f"    Pass 2 progress: {seg_idx}/{total_segs} segments "
                    f"({perf_counter() - t_p2:.1f}s)",
                    flush=True,
                )

        print(
            f"  Pass 2 ({n_specs} spectral caches) finished in "
            f"{perf_counter() - t_p2:.1f}s",
            flush=True,
        )
        tmp_cache = cache_file.with_suffix(".pt.tmp")
        torch.save(
            {
                "fingerprint": fingerprint,
                "norms": [(n.mean, n.scale, n.count) for n in normalizers],
                "logp": logp_cpu,
                "ok": ok_cpu,
            },
            tmp_cache,
        )
        tmp_cache.replace(cache_file)
        print(f"  Saved spectral cache to {cache_file}", flush=True)

    # Assemble FoldSpectralCache dicts (all starting on CPU RAM)
    lopo_caches: dict[str, FoldSpectralCache] = {}
    nested_caches: dict[tuple[str, str], FoldSpectralCache] = {}
    full_cache: FoldSpectralCache | None = None

    for k, spec in enumerate(specs):
        norm = normalizers[k]
        lp, ok = logp_cpu[k], ok_cpu[k]
        if spec["kind"] == "lopo":
            rows = spec["rows"]
            splits = np.array([r["split"] for r in rows])
            lopo_caches[spec["key"]] = FoldSpectralCache(
                split_frame=spec["split_df"],
                normalizer=norm,
                logp=lp,
                ok=ok,
                rows=rows,
                train_indices=np.flatnonzero(splits == "train"),
                val_indices=np.flatnonzero(splits == "validation"),
                test_indices=np.flatnonzero(splits == "test"),
            )
        elif spec["kind"] == "nested_group":
            slot_map = wid_to_slot[k]
            n_union = len(spec["union_wids"])
            views = spec["views"]
            fallback_rows: list[dict] = [{} for _ in range(n_union)]
            for view in views:
                for r in view["rows"]:
                    fallback_rows[slot_map[int(r["window_id"])]] = r
            for view in views:
                val_p, test_p = view["val_part"], view["test_part"]
                view_rows = fallback_rows.copy()
                train_idx, val_idx, test_idx = [], [], []
                for r in view["rows"]:
                    slot = slot_map[int(r["window_id"])]
                    view_rows[slot] = r
                    sp = r["split"]
                    if sp == "train":
                        train_idx.append(slot)
                    elif sp == "validation":
                        val_idx.append(slot)
                    elif sp == "test":
                        test_idx.append(slot)
                nested_caches[(val_p, test_p)] = FoldSpectralCache(
                    split_frame=view["split_df"],
                    normalizer=norm,
                    logp=lp,
                    ok=ok,
                    rows=view_rows,
                    train_indices=np.array(train_idx, dtype=np.int64),
                    val_indices=np.array(val_idx, dtype=np.int64),
                    test_indices=np.array(test_idx, dtype=np.int64),
                )
        else:
            rows = spec["rows"]
            splits = np.array([r["split"] for r in rows])
            full_cache = FoldSpectralCache(
                split_frame=spec["split_df"],
                normalizer=norm,
                logp=lp,
                ok=ok,
                rows=rows,
                train_indices=np.flatnonzero(splits == "train"),
                val_indices=np.flatnonzero(splits == "validation"),
                test_indices=np.flatnonzero(splits == "test"),
            )

    assert full_cache is not None
    print(
        f"  All 17 fold caches built in {perf_counter() - t_start:.1f}s total",
        flush=True,
    )
    return lopo_caches, nested_caches, full_cache


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update EMA shadow parameters and floating-point buffers."""
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters(), strict=True):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers(), strict=True):
            if torch.is_floating_point(ema_b):
                ema_b.mul_(decay).add_(b, alpha=1.0 - decay)
            else:
                ema_b.copy_(b)


def _predict_indices(
    head: nn.Module,
    front_end: PCSpectrumFrontEnd,
    cache: FoldSpectralCache,
    indices: np.ndarray,
    batch_size: int = 128,
) -> np.ndarray:
    """Run deterministic inference on cached spectra indices."""
    head.eval()
    probs = []
    idx_tensor = torch.from_numpy(indices).to(cache.logp.device)
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch_idx = idx_tensor[start : start + batch_size]
            feats = front_end.pool(
                cache.logp[batch_idx], cache.ok[batch_idx], training=False
            )
            probs.append(torch.sigmoid(head(feats)).cpu().numpy())
    return np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)


def train_one_run(
    model_name: str,
    head_factory,
    recipe: RecipeConfig,
    seed: int,
    cache: FoldSpectralCache,
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
    *,
    shuffle_labels: bool = False,
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict]:
    """Train one head with one recipe and seed on a cached fold."""
    set_deterministic(seed)
    head = head_factory().to(device)
    ema_head = copy.deepcopy(head).eval() if recipe.ema_decay > 0.0 else None

    train_idx = cache.train_indices.copy()
    raw_targets = np.array(
        [int(cache.rows[i]["target"]) for i in train_idx], dtype=np.float32
    )
    val_labels = np.array(
        [int(cache.rows[i]["target"]) for i in cache.val_indices], dtype=np.int64
    )
    if shuffle_labels:
        rng_shuf = np.random.default_rng(seed + 999)
        rng_shuf.shuffle(raw_targets)
        rng_shuf.shuffle(val_labels)

    positives = int(raw_targets.sum())
    pos_weight = (len(train_idx) - positives) / max(positives, 1)
    pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

    hn_weight = 1.0 if shuffle_labels else recipe.hard_negative_weight
    sample_weights = np.array(
        [
            (
                recipe.random_activity_weight
                if cache.rows[i]["dataset"] == "random_activity"
                else 1.0
            )
            * (
                hn_weight
                if (int(raw_targets[pos]) == 0 and is_hard_negative(cache.rows[i]))
                else 1.0
            )
            for pos, i in enumerate(train_idx)
        ],
        dtype=np.float32,
    )

    train_targets_t = torch.from_numpy(raw_targets).to(device)
    train_weights_t = torch.from_numpy(sample_weights).to(device)
    train_idx_t = torch.from_numpy(train_idx).to(device)

    if recipe.optimizer == "adam":
        optimizer = torch.optim.Adam(
            head.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay
        )
    elif recipe.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {recipe.optimizer}")

    if recipe.use_cosine:

        def lr_lambda(epoch_idx: int) -> float:
            if epoch_idx < recipe.warmup_epochs:
                return float(epoch_idx + 1) / float(max(recipe.warmup_epochs, 1))
            progress = float(epoch_idx - recipe.warmup_epochs) / float(
                max(recipe.epochs - recipe.warmup_epochs, 1)
            )
            cosine = 0.5 * (1.0 + np.cos(np.pi * min(max(progress, 0.0), 1.0)))
            min_ratio = recipe.min_lr / recipe.lr
            return float(min_ratio + (1.0 - min_ratio) * cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    started = perf_counter()

    for epoch in range(1, recipe.epochs + 1):
        head.train()
        perm = torch.randperm(len(train_idx), device=device)
        total_loss = 0.0
        seen = 0
        for start in range(0, len(train_idx), recipe.batch_size):
            batch_pos = perm[start : start + recipe.batch_size]
            batch_idx = train_idx_t[batch_pos]
            y = train_targets_t[batch_pos]
            w = train_weights_t[batch_pos]

            feats = front_end.pool(
                cache.logp[batch_idx],
                cache.ok[batch_idx],
                training=True,
                receiver_dropout=0.25,
            )
            if recipe.use_augment:
                feats = augment_features(feats)

            optimizer.zero_grad(set_to_none=True)
            logits = head(feats)

            if recipe.label_smoothing > 0.0:
                y_smooth = (
                    y * (1.0 - recipe.label_smoothing) + 0.5 * recipe.label_smoothing
                )
            else:
                y_smooth = y

            bce = F.binary_cross_entropy_with_logits(
                logits, y_smooth, pos_weight=pos_weight_t, reduction="none"
            )
            if recipe.focal_gamma > 0.0:
                probs = torch.sigmoid(logits)
                p_t = torch.where(y >= 0.5, probs, 1.0 - probs).clamp(1e-6, 1.0)
                bce = bce * (1.0 - p_t).pow(recipe.focal_gamma)

            loss = (bce * w).sum() / w.sum().clamp_min(1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), recipe.clip_norm)
            optimizer.step()

            if ema_head is not None:
                _update_ema(ema_head, head, recipe.ema_decay)

            total_loss += float(loss.detach()) * len(batch_pos)
            seen += len(batch_pos)

        if scheduler is not None:
            scheduler.step()

        eval_model = ema_head if ema_head is not None else head
        val_probs = _predict_indices(eval_model, front_end, cache, cache.val_indices)
        val_bll = balanced_log_loss(val_labels, val_probs)
        if val_bll < best_val_loss:
            best_val_loss = val_bll
            best_epoch = epoch
            best_state = copy.deepcopy(eval_model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= recipe.patience:
                break

    train_seconds = perf_counter() - started
    best_model = head_factory().to(device)
    assert best_state is not None
    best_model.load_state_dict(best_state)
    best_model.eval()

    val_probs = _predict_indices(best_model, front_end, cache, cache.val_indices)
    test_probs = _predict_indices(best_model, front_end, cache, cache.test_indices)
    info = {
        "model": model_name,
        "recipe": recipe.name,
        "seed": seed,
        "params": count_parameters(best_model),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "val_balanced_log_loss": float(best_val_loss),
        "train_seconds": float(train_seconds),
    }
    return best_model, val_probs, test_probs, info


def install_threshold(calibration: np.ndarray, target_fpr: float = 0.20) -> float:
    """Compute live installation threshold targeting ``target_fpr`` on non-falls."""
    ordered = np.sort(calibration)[::-1]
    allowed = int(np.floor(target_fpr * len(ordered) + 1e-9))
    if allowed >= len(ordered):
        return 0.0
    excluded = ordered[allowed]
    above = ordered[ordered > excluded]
    upper = float(above.min()) if len(above) else 1.0
    return (float(excluded) + upper) / 2.0 if excluded < 1.0 else float(np.inf)


def recall_at_fpr_cap(
    target: np.ndarray, score: np.ndarray, fpr_cap: float
) -> tuple[float, float]:
    """Return recall at the tightest threshold guaranteeing actual FPR <= fpr_cap."""
    neg = np.sort(score[target == 0])[::-1]
    allowed = int(np.floor(fpr_cap * len(neg) + 1e-9))
    if allowed >= len(neg):
        thresh = 0.0
    else:
        excluded = neg[allowed]
        above = score[score > excluded]
        upper = float(above.min()) if len(above) else 1.0
        thresh = (float(excluded) + upper) / 2.0 if excluded < 1.0 else float(np.inf)
    flagged = score >= thresh
    return float(flagged[target == 1].mean()), float(flagged[target == 0].mean())


def count_episodes(frame: pl.DataFrame, threshold: float = 0.5) -> int:
    """Count alarm episodes merging alarmed windows less than 4 s apart."""
    episodes = 0
    for _, part in frame.filter(pl.col("probability") >= threshold).group_by(
        "segment_id"
    ):
        starts = np.sort(part["start"].to_numpy())
        stops = np.sort(part["stop"].to_numpy())
        episodes += 1 + int((starts[1:] - stops[:-1] >= MERGE_SAMPLES).sum())
    return episodes


def evaluate_test_predictions(
    cache: FoldSpectralCache,
    test_probs: np.ndarray,
    participant: str,
    seg_hours: dict[str, dict[str, float]],
) -> dict[str, float | int | None]:
    """Compute all clean participant-holdout, fixed-FPR, calibrated, and idle metrics."""
    rows = [
        cache.rows[idx] | {"probability": float(prob)}
        for idx, prob in zip(cache.test_indices, test_probs, strict=True)
    ]
    frame = pl.DataFrame(rows)
    cued = frame.filter(pl.col("dataset") == participant)
    action = cued.filter(
        (pl.col("center_phase") == "action")
        & ((pl.col("target") == 1) | pl.col("activity_label").str.contains("_to_"))
    )

    attempts = attempt_scores(cued.to_dicts(), consecutive=1)
    target = attempts["target"].to_numpy()
    score = attempts["score"].to_numpy()
    flagged_05 = score >= 0.5
    tp = int(np.count_nonzero(flagged_05 & (target == 1)))
    fp = int(np.count_nonzero(flagged_05 & (target == 0)))
    fn = int(np.count_nonzero(~flagged_05 & (target == 1)))
    recall_05 = tp / max(tp + fn, 1)
    fpr_05 = fp / max(int(np.count_nonzero(target == 0)), 1)
    prec_05 = tp / max(tp + fp, 0) if (tp + fp) > 0 else 0.0
    f1_05 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    rec_fpr5, _ = recall_at_fpr_cap(target, score, 0.05)
    rec_fpr10, _ = recall_at_fpr_cap(target, score, 0.10)
    rec_fpr20, _ = recall_at_fpr_cap(target, score, 0.20)

    # 200-draw 10-non-fall installation calibration (matching subject_a-evaluation)
    rng = np.random.default_rng(42)
    neg_idx = np.flatnonzero(target == 0)
    idle = frame.filter(pl.col("dataset") == "continuous_non_fall")
    idle_hr = sum(
        seg_hours["continuous_non_fall"][sid]
        for sid in idle["segment_id"].unique().to_list()
    )
    cal_draws = []
    for _ in range(200):
        chosen = rng.choice(neg_idx, 10, replace=False)
        keep = np.ones(len(score), dtype=bool)
        keep[chosen] = False
        thresh = install_threshold(score[chosen], 0.20)
        flagged = score >= thresh
        cal_draws.append(
            (
                float(flagged[keep & (target == 0)].mean()),
                float(flagged[keep & (target == 1)].mean()),
                float(count_episodes(idle, thresh) / idle_hr) if idle_hr > 0 else 0.0,
            )
        )
    cal_fpr, cal_recall, cal_idle_ep = np.mean(cal_draws, axis=0)

    metrics: dict[str, float | int | None] = {
        "participant": participant,
        "test_attempts": len(target),
        "test_falls": int(target.sum()),
        "attempt_auc": float(roc_auc_score(target, score)),
        "attempt_pr_auc": float(average_precision_score(target, score)),
        "action_window_auc": float(
            roc_auc_score(action["target"].to_numpy(), action["probability"].to_numpy())
        ),
        "window_auc": float(
            roc_auc_score(cued["target"].to_numpy(), cued["probability"].to_numpy())
        ),
        "recall_at_fpr5": rec_fpr5,
        "recall_at_fpr10": rec_fpr10,
        "recall_at_fpr20": rec_fpr20,
        "calibrated_recall": float(cal_recall),
        "calibrated_fpr": float(cal_fpr),
        "attempt_recall_05": float(recall_05),
        "attempt_fpr_05": float(fpr_05),
        "attempt_precision_05": float(prec_05),
        "attempt_f1_05": float(f1_05),
        "attempt_bal_acc_05": float(0.5 * (recall_05 + (1.0 - fpr_05))),
        "idle_cal_ep_hr": float(cal_idle_ep),
    }

    for key, ds_name in (
        ("idle", "continuous_non_fall"),
        ("empty", "empty_room"),
        ("ra", "random_activity"),
    ):
        sub = frame.filter(pl.col("dataset") == ds_name)
        if sub.is_empty():
            metrics[f"{key}_alarmed_05"] = None
            metrics[f"{key}_ep_hr_05"] = None
            metrics[f"{key}_max"] = None
        else:
            hrs = sum(
                seg_hours[ds_name][sid] for sid in sub["segment_id"].unique().to_list()
            )
            metrics[f"{key}_alarmed_05"] = float((sub["probability"] >= 0.5).mean())
            metrics[f"{key}_ep_hr_05"] = (
                float(count_episodes(sub, 0.5) / hrs) if hrs > 0 else 0.0
            )
            metrics[f"{key}_max"] = float(sub["probability"].max())

    stand_ds = f"stand_{participant}"
    stand_sub = frame.filter(pl.col("dataset") == stand_ds)
    metrics["stand_alarmed_05"] = (
        None
        if stand_sub.is_empty()
        else float((stand_sub["probability"] >= 0.5).mean())
    )
    metrics["stand_max"] = (
        None if stand_sub.is_empty() else float(stand_sub["probability"].max())
    )
    return metrics


def write_csv(rows: list[dict], path: Path) -> None:
    """Write list of dicts to CSV atomically."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_lopo_benchmark(
    fold_caches: dict[str, FoldSpectralCache],
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> tuple[list[dict], str]:
    """Run Phase 1: 4 LOPO folds x 5 seeds x 5 candidates."""
    print("\n=== PHASE 1: 4-Fold LOPO x 5 Seeds x 5 Candidates ===", flush=True)
    results: list[dict] = []
    ckpt_dir = OUT_ROOT / "checkpoints_lopo"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for participant in PARTICIPANTS:
        cache = fold_caches[participant]
        _move_cache(cache, device)
        print(
            f"Fold {participant}: train={len(cache.train_indices)}, "
            f"val={len(cache.val_indices)}, test={len(cache.test_indices)}",
            flush=True,
        )

        for model_name, spec in CANDIDATE_MODELS.items():
            recipe = (
                BASELINE_RECIPE if spec["recipe"] == "baseline" else UPGRADED_RECIPE
            )
            for seed in SEEDS:
                model, _, test_probs, info = train_one_run(
                    model_name,
                    spec["factory"],
                    recipe,
                    seed,
                    cache,
                    front_end,
                    device,
                )
                metrics = evaluate_test_predictions(
                    cache, test_probs, participant, seg_hours
                )
                row = info | metrics
                results.append(row)
                # Save baseline & candidate checkpoints for downstream confound/live checks
                torch.save(
                    model.state_dict(),
                    ckpt_dir / f"{model_name}__{participant}__s{seed}.pt",
                )
            sub = [
                r
                for r in results
                if r["participant"] == participant and r["model"] == model_name
            ]
            print(
                f"  {model_name:20s} | AttAUC={np.mean([r['attempt_auc'] for r in sub]):.4f} "
                f"| ActAUC={np.mean([r['action_window_auc'] for r in sub]):.4f} "
                f"| CalRec={np.mean([r['calibrated_recall'] for r in sub]):.4f} "
                f"| Rec@10={np.mean([r['recall_at_fpr10'] for r in sub]):.4f} "
                f"| RA_05={np.mean([r['ra_alarmed_05'] for r in sub if r['ra_alarmed_05'] is not None] or [np.nan]):.4f}",
                flush=True,
            )
        _move_cache(cache, "cpu")
        torch.cuda.empty_cache()

    write_csv(results, OUT_ROOT / "lopo_results.csv")

    # Summary table and paired wins vs M0
    m0_lookup = {
        (r["participant"], r["seed"]): r
        for r in results
        if r["model"] == "M0_baseline_gru"
    }
    summary_rows = []
    metric_keys = (
        "attempt_auc",
        "attempt_pr_auc",
        "action_window_auc",
        "recall_at_fpr5",
        "recall_at_fpr10",
        "recall_at_fpr20",
        "calibrated_recall",
        "calibrated_fpr",
        "attempt_recall_05",
        "attempt_fpr_05",
        "attempt_f1_05",
        "idle_ep_hr_05",
        "empty_alarmed_05",
        "ra_alarmed_05",
        "ra_ep_hr_05",
    )
    for model_name in CANDIDATE_MODELS:
        sub = [r for r in results if r["model"] == model_name]
        srow: dict[str, object] = {
            "model": model_name,
            "params": sub[0]["params"],
            "mean_train_seconds": float(np.mean([r["train_seconds"] for r in sub])),
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub if r[mk] is not None]
            srow[f"{mk}_mean"] = float(np.mean(vals)) if vals else None
            srow[f"{mk}_std"] = float(np.std(vals)) if vals else None
        wins_auc = sum(
            1
            for r in sub
            if r["attempt_auc"]
            > m0_lookup[(r["participant"], r["seed"])]["attempt_auc"]
        )
        wins_act = sum(
            1
            for r in sub
            if r["action_window_auc"]
            > m0_lookup[(r["participant"], r["seed"])]["action_window_auc"]
        )
        wins_cal = sum(
            1
            for r in sub
            if r["calibrated_recall"]
            > m0_lookup[(r["participant"], r["seed"])]["calibrated_recall"]
        )
        srow["wins_vs_m0_attempt_auc_of_20"] = wins_auc
        srow["wins_vs_m0_action_auc_of_20"] = wins_act
        srow["wins_vs_m0_cal_recall_of_20"] = wins_cal
        summary_rows.append(srow)

    write_csv(summary_rows, OUT_ROOT / "lopo_summary.csv")

    # Select best non-baseline candidate on clean LOPO composite ranking
    non_base = [r for r in summary_rows if r["model"] != "M0_baseline_gru"]
    winner = max(
        non_base,
        key=lambda r: (
            float(r["attempt_auc_mean"])
            + float(r["action_window_auc_mean"])
            + float(r["calibrated_recall_mean"])
            - 0.25 * float(r["ra_alarmed_05_mean"] or 0.0)
        ),
    )["model"]
    print(f"\nPhase 1 Winning Architecture: {winner}", flush=True)
    return results, str(winner)


def run_ablation(
    winner_name: str,
    fold_caches: dict[str, FoldSpectralCache],
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> tuple[list[dict], RecipeConfig]:
    """Run Phase 2: Component ablation on the winning architecture across 4 LOPO folds."""
    print(f"\n=== PHASE 2: Component Ablation on {winner_name} ===", flush=True)
    factory = CANDIDATE_MODELS[winner_name]["factory"]
    variants = list(ABLATION_VARIANTS)
    ab_rows: list[dict] = []
    for participant in PARTICIPANTS:
        cache = fold_caches[participant]
        _move_cache(cache, device)
        for label, recipe in variants:
            for seed in SEEDS:
                _, _, test_probs, info = train_one_run(
                    winner_name, factory, recipe, seed, cache, front_end, device
                )
                metrics = evaluate_test_predictions(
                    cache, test_probs, participant, seg_hours
                )
                ab_rows.append({"ablation": label} | info | metrics)
        _move_cache(cache, "cpu")
        torch.cuda.empty_cache()

    ab_summary: list[dict] = []
    for label, _ in variants:
        sub = [r for r in ab_rows if r["ablation"] == label]
        ra_vals = [
            float(r["ra_alarmed_05"]) for r in sub if r["ra_alarmed_05"] is not None
        ]
        srow = {
            "ablation": label,
            "attempt_auc_mean": float(np.mean([r["attempt_auc"] for r in sub])),
            "attempt_auc_std": float(np.std([r["attempt_auc"] for r in sub])),
            "action_window_auc_mean": float(
                np.mean([r["action_window_auc"] for r in sub])
            ),
            "calibrated_recall_mean": float(
                np.mean([r["calibrated_recall"] for r in sub])
            ),
            "recall_at_fpr10_mean": float(np.mean([r["recall_at_fpr10"] for r in sub])),
            "recall_at_fpr20_mean": float(np.mean([r["recall_at_fpr20"] for r in sub])),
            "ra_alarmed_05_mean": float(np.mean(ra_vals)) if ra_vals else 0.0,
        }
        ab_summary.append(srow)
        print(
            f"  {label:22s} | AttAUC={srow['attempt_auc_mean']:.4f} "
            f"| ActAUC={srow['action_window_auc_mean']:.4f} "
            f"| CalRec={srow['calibrated_recall_mean']:.4f} "
            f"| Rec@10={srow['recall_at_fpr10_mean']:.4f} "
            f"| RA_05={srow['ra_alarmed_05_mean']:.4f}",
            flush=True,
        )

    write_csv(ab_rows, OUT_ROOT / "ablation_results.csv")
    write_csv(ab_summary, OUT_ROOT / "ablation_summary.csv")

    best_ab = max(
        ab_summary,
        key=lambda r: (
            r["attempt_auc_mean"]
            + r["action_window_auc_mean"]
            + r["calibrated_recall_mean"]
            - 0.25 * r["ra_alarmed_05_mean"]
        ),
    )
    winning_recipe = dict(variants)[best_ab["ablation"]]
    print(f"Phase 2 Winning Recipe: {best_ab['ablation']}", flush=True)
    return ab_rows, winning_recipe


def _assign_nested_split(
    base_split: pl.DataFrame, val_part: str, test_part: str
) -> pl.DataFrame:
    """Build strict nested split: val_part -> validation, test_part -> test, others -> train."""
    test_ds = list(LOPO_FOLDS[test_part]["held_out"])
    val_ds = [
        d
        for d in LOPO_FOLDS[val_part]["held_out"]
        if d != "random_activity" and d not in test_ds
    ]
    return base_split.with_columns(
        pl.when(pl.col("dataset").is_in(test_ds))
        .then(pl.lit("test"))
        .when(pl.col("dataset").is_in(val_ds))
        .then(pl.lit("validation"))
        .when(pl.col("dataset").is_in(["continuous_non_fall", "empty_room"]))
        .then(pl.col("split"))
        .when(pl.col("dataset") == "random_activity")
        .then(
            pl.when(pl.col("split") == "test")
            .then(pl.lit("test"))
            .otherwise(pl.lit("train"))
        )
        .otherwise(pl.lit("train"))
        .alias("split")
    )


def run_nested_validation(
    winner_name: str,
    winning_recipe: RecipeConfig,
    nested_caches: dict[tuple[str, str], FoldSpectralCache],
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> list[dict]:
    """Run Phase 3: 12 ordered (val_participant, test_participant) pairs x 3 seeds."""
    print(
        f"\n=== PHASE 3: Nested Unseen-Participant Validation (M0 vs {winner_name}) ===",
        flush=True,
    )
    rows: list[dict] = []
    grouped: dict[int, list[tuple[str, str, FoldSpectralCache]]] = {}
    for (val_part, test_part), cache in nested_caches.items():
        grouped.setdefault(id(cache.logp), []).append((val_part, test_part, cache))

    for group_items in grouped.values():
        gpu_logp = group_items[0][2].logp.to(device, non_blocking=True)
        gpu_ok = group_items[0][2].ok.to(device, non_blocking=True)
        for _, _, cache in group_items:
            cache.logp = gpu_logp
            cache.ok = gpu_ok
        for val_part, test_part, cache in group_items:
            for model_name, factory, recipe in (
                (
                    "M0_baseline_gru",
                    CANDIDATE_MODELS["M0_baseline_gru"]["factory"],
                    BASELINE_RECIPE,
                ),
                (
                    winner_name,
                    CANDIDATE_MODELS[winner_name]["factory"],
                    winning_recipe,
                ),
            ):
                for seed in NESTED_SEEDS:
                    _, _, test_probs, info = train_one_run(
                        model_name, factory, recipe, seed, cache, front_end, device
                    )
                    metrics = evaluate_test_predictions(
                        cache, test_probs, test_part, seg_hours
                    )
                    rows.append(
                        {"val_participant": val_part, "test_participant": test_part}
                        | info
                        | metrics
                    )
        for _, _, cache in group_items:
            cache.logp = torch.empty(0)
            cache.ok = torch.empty(0, dtype=torch.bool)
        del gpu_logp, gpu_ok
        torch.cuda.empty_cache()

    write_csv(rows, OUT_ROOT / "nested_val_results.csv")
    summary = []
    for model_name in ("M0_baseline_gru", winner_name):
        sub = [r for r in rows if r["model"] == model_name]
        srow = {
            "model": model_name,
            "runs": len(sub),
            "attempt_auc_mean": float(np.mean([r["attempt_auc"] for r in sub])),
            "attempt_auc_std": float(np.std([r["attempt_auc"] for r in sub])),
            "action_window_auc_mean": float(
                np.mean([r["action_window_auc"] for r in sub])
            ),
            "calibrated_recall_mean": float(
                np.mean([r["calibrated_recall"] for r in sub])
            ),
            "recall_at_fpr10_mean": float(np.mean([r["recall_at_fpr10"] for r in sub])),
            "recall_at_fpr20_mean": float(np.mean([r["recall_at_fpr20"] for r in sub])),
        }
        summary.append(srow)
        print(
            f"  Nested {model_name:20s} | AttAUC={srow['attempt_auc_mean']:.4f}±{srow['attempt_auc_std']:.4f} "
            f"| ActAUC={srow['action_window_auc_mean']:.4f} "
            f"| CalRec={srow['calibrated_recall_mean']:.4f}",
            flush=True,
        )
    write_csv(summary, OUT_ROOT / "nested_val_summary.csv")
    return rows


def _countdown_durations(session_id: str) -> dict[str, float]:
    """Read exact countdown phase duration (s) per attempt_key from raw session log."""
    rec = open_recorded(RAW_SESSIONS_ROOT / f"{session_id}.zip")
    out: dict[str, float] = {}
    for att in rec.attempts:
        phase_map = dict(att.phases)
        if "countdown" in phase_map and "action" in phase_map:
            out[att.key] = (phase_map["action"] - phase_map["countdown"]) / 1e9
    return out


def run_confound_checks(
    winner_name: str,
    winning_recipe: RecipeConfig,
    fold_caches: dict[str, FoldSpectralCache],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> dict:
    """Run Phase 4: still-window, 1s-countdown, per-activity, and label-shuffle checks."""
    print(
        f"\n=== PHASE 4: Anti-Cheating Confound Checks (M0 vs {winner_name}) ===",
        flush=True,
    )
    ckpt_dir = OUT_ROOT / "checkpoints_lopo"

    # Move the 4 LOPO caches to GPU once for confound checks (total ~688 MB VRAM)
    for participant in PARTICIPANTS:
        _move_cache(fold_caches[participant], device)

    # Load or retrain winning-recipe checkpoints under checkpoints_lopo_winner
    winner_ckpts: dict[tuple[str, int], dict] = {}
    if winning_recipe == UPGRADED_RECIPE:
        for participant in PARTICIPANTS:
            for seed in SEEDS:
                winner_ckpts[(participant, seed)] = torch.load(
                    ckpt_dir / f"{winner_name}__{participant}__s{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
    else:
        win_ckpt_dir = OUT_ROOT / "checkpoints_lopo_winner"
        win_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for participant in PARTICIPANTS:
            cache = fold_caches[participant]
            for seed in SEEDS:
                wpath = win_ckpt_dir / f"{winner_name}__{participant}__s{seed}.pt"
                if wpath.exists():
                    winner_ckpts[(participant, seed)] = torch.load(
                        wpath, map_location="cpu", weights_only=True
                    )
                else:
                    m, _, _, _ = train_one_run(
                        winner_name,
                        CANDIDATE_MODELS[winner_name]["factory"],
                        winning_recipe,
                        seed,
                        cache,
                        front_end,
                        device,
                    )
                    state_cpu = {k: v.cpu() for k, v in m.state_dict().items()}
                    torch.save(state_cpu, wpath)
                    winner_ckpts[(participant, seed)] = state_cpu

    models_to_check = (
        ("M0_baseline_gru", CANDIDATE_MODELS["M0_baseline_gru"]["factory"], None),
        (winner_name, CANDIDATE_MODELS[winner_name]["factory"], winner_ckpts),
    )

    # 1. Burst-free still-window check on subject_b & subject_c (lead-in [0:720] and tail [N-720:N])
    store = SegmentStore()
    still_cache: dict[tuple[str, str], tuple[torch.Tensor, np.ndarray]] = {}
    for participant in ("subject_b", "subject_c"):
        norm = fold_caches[participant].normalizer
        part_dir = SIGNED_ROOT / participant
        signals_df = pl.read_parquet(part_dir / "signals.parquet").select(
            "segment_id", "signal", "samples"
        )
        targets_df = (
            pl.read_parquet(part_dir / "window_index.parquet")
            .select("segment_id", "target")
            .unique()
        )
        burst_df = (
            pl.read_parquet(DEFAULT_ROOT / participant / "main_bursts.parquet")
            .filter("found")
            .select("segment_id", pl.col("peak").alias("burst_peak"))
        )
        meta_df = signals_df.join(targets_df, on="segment_id", how="inner").join(
            burst_df, on="segment_id", how="left"
        )
        lead_rows, tail_rows = [], []
        for row in meta_df.iter_rows(named=True):
            n_samp = int(row["samples"])
            tgt = int(row["target"])
            bp = row["burst_peak"]
            if n_samp < WINDOW_FRAMES:
                continue
            seg_path = str((part_dir / row["signal"]).resolve())
            if tgt == 0 or (bp is not None and int(bp) >= WINDOW_FRAMES + 120):
                lead_rows.append(
                    {
                        "dataset": participant,
                        "segment_id": row["segment_id"],
                        "path": seg_path,
                        "start": 0,
                        "stop": WINDOW_FRAMES,
                        "duration": DURATION,
                        "rate_hz": SAMPLE_RATE,
                        "target": tgt,
                    }
                )
            if tgt == 0 or (
                bp is not None and (n_samp - WINDOW_FRAMES) >= int(bp) + 120
            ):
                tail_rows.append(
                    {
                        "dataset": participant,
                        "segment_id": row["segment_id"],
                        "path": seg_path,
                        "start": n_samp - WINDOW_FRAMES,
                        "stop": n_samp,
                        "duration": DURATION,
                        "rate_hz": SAMPLE_RATE,
                        "target": tgt,
                    }
                )
        for kind, wrows in (("lead", lead_rows), ("tail", tail_rows)):
            ds_still = SequenceDataset(pl.DataFrame(wrows), norm, store)
            feats_chunks, ys = [], []
            with torch.inference_mode():
                for b_np, b_meta in ds_still.batches(64):
                    x_b = torch.from_numpy(b_np).to(device, non_blocking=True)
                    feats_chunks.append(front_end.frame_features(x_b, training=False))
                    ys.extend(int(m["target"]) for m in b_meta)
            still_cache[(participant, kind)] = (
                torch.cat(feats_chunks, dim=0),
                np.array(ys, dtype=np.int64),
            )

    still_summary: dict[str, dict] = {}
    for m_name, factory, custom_ckpts in models_to_check:
        still_summary[m_name] = {}
        for participant in ("subject_b", "subject_c"):
            lead_feats, lead_y = still_cache[(participant, "lead")]
            tail_feats, tail_y = still_cache[(participant, "tail")]
            lead_aucs, lead_rates = [], []
            tail_aucs, tail_rates = [], []
            for seed in SEEDS:
                head = factory().to(device).eval()
                state = (
                    custom_ckpts[(participant, seed)]
                    if custom_ckpts is not None
                    else torch.load(
                        ckpt_dir / f"{m_name}__{participant}__s{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                head.load_state_dict(state)
                with torch.inference_mode():
                    lp = torch.sigmoid(head(lead_feats)).cpu().numpy()
                    tp = torch.sigmoid(head(tail_feats)).cpu().numpy()
                lead_aucs.append(float(roc_auc_score(lead_y, lp)))
                lead_rates.append(float((lp >= 0.5).mean()))
                tail_aucs.append(float(roc_auc_score(tail_y, tp)))
                tail_rates.append(float((tp >= 0.5).mean()))
            still_summary[m_name][participant] = {
                "lead_attempts": len(lead_y),
                "lead_falls": int(lead_y.sum()),
                "lead_auc_mean": float(np.mean(lead_aucs)),
                "lead_alarm_rate_05": float(np.mean(lead_rates)),
                "tail_attempts": len(tail_y),
                "tail_falls": int(tail_y.sum()),
                "tail_auc_mean": float(np.mean(tail_aucs)),
                "tail_alarm_rate_05": float(np.mean(tail_rates)),
            }

    # 2. Countdown-timing check on subject_d and subject_a (falls vs 1s-countdown vs longer-countdown non-falls)
    countdown_summary: dict[str, dict] = {}
    cd_maps = {p: _countdown_durations(SESSION_IDS[p]) for p in ("subject_d", "subject_a")}
    for m_name, factory, custom_ckpts in models_to_check:
        countdown_summary[m_name] = {}
        for participant in ("subject_d", "subject_a"):
            cache = fold_caches[participant]
            cued_idx = np.array(
                [
                    i
                    for i in cache.test_indices
                    if cache.rows[i]["dataset"] == participant
                ]
            )
            cd_map = cd_maps[participant]
            aucs_1s, aucs_long = [], []
            for seed in SEEDS:
                head = factory().to(device)
                state = (
                    custom_ckpts[(participant, seed)]
                    if custom_ckpts is not None
                    else torch.load(
                        ckpt_dir / f"{m_name}__{participant}__s{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                head.load_state_dict(state)
                probs = _predict_indices(head, front_end, cache, cued_idx)
                rows = [
                    cache.rows[i] | {"probability": float(p)}
                    for i, p in zip(cued_idx, probs, strict=True)
                ]
                atts = attempt_scores(rows, consecutive=1)
                # Map attempt_key -> countdown duration
                key_to_cd = {
                    cache.rows[i]["group"].split("::", 1)[1]: cd_map.get(
                        cache.rows[i]["group"].split("::", 1)[1], np.nan
                    )
                    for i in cued_idx
                }
                y_list, s_list, is_short = [], [], []
                for row in atts.iter_rows(named=True):
                    akey = row["group"].split("/", 1)[1]
                    cd = key_to_cd.get(akey, np.nan)
                    y_list.append(int(row["target"]))
                    s_list.append(float(row["score"]))
                    is_short.append(bool(np.isfinite(cd) and cd <= 1.2))
                y_arr = np.array(y_list)
                s_arr = np.array(s_list)
                short_arr = np.array(is_short)
                mask_1s = (y_arr == 1) | ((y_arr == 0) & short_arr)
                mask_long = (y_arr == 1) | ((y_arr == 0) & ~short_arr)
                aucs_1s.append(float(roc_auc_score(y_arr[mask_1s], s_arr[mask_1s])))
                aucs_long.append(
                    float(roc_auc_score(y_arr[mask_long], s_arr[mask_long]))
                )
            countdown_summary[m_name][participant] = {
                "auc_vs_1s_nonfalls_mean": float(np.mean(aucs_1s)),
                "auc_vs_long_nonfalls_mean": float(np.mean(aucs_long)),
            }

    # 3. Per-activity breakdown across all 4 LOPO folds x 5 seeds
    per_activity_rows: list[dict] = []
    for m_name, factory, custom_ckpts in models_to_check:
        act_records: dict[str, list[tuple[int, float]]] = {}
        for participant in PARTICIPANTS:
            cache = fold_caches[participant]
            cued_idx = np.array(
                [
                    i
                    for i in cache.test_indices
                    if cache.rows[i]["dataset"] == participant
                ]
            )
            group_to_act = {
                cache.rows[i]["group"].replace("::", "/"): cache.rows[i][
                    "activity_label"
                ]
                for i in cued_idx
            }
            for seed in SEEDS:
                head = factory().to(device)
                state = (
                    custom_ckpts[(participant, seed)]
                    if custom_ckpts is not None
                    else torch.load(
                        ckpt_dir / f"{m_name}__{participant}__s{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                head.load_state_dict(state)
                probs = _predict_indices(head, front_end, cache, cued_idx)
                rows = [
                    cache.rows[i] | {"probability": float(p)}
                    for i, p in zip(cued_idx, probs, strict=True)
                ]
                atts = attempt_scores(rows, consecutive=1)
                for r in atts.iter_rows(named=True):
                    act = group_to_act[r["group"]]
                    act_records.setdefault(act, []).append(
                        (int(r["target"]), float(r["score"]))
                    )
        for act, pairs in sorted(act_records.items()):
            tgts = np.array([t for t, _ in pairs])
            scrs = np.array([s for _, s in pairs])
            per_activity_rows.append(
                {
                    "model": m_name,
                    "activity": act,
                    "is_fall": int(tgts[0]),
                    "attempt_evals": len(pairs),
                    "alarm_rate_05": float((scrs >= 0.5).mean()),
                    "median_score": float(np.median(scrs)),
                }
            )
    write_csv(per_activity_rows, OUT_ROOT / "per_activity.csv")

    # 4. Label-shuffle permutation sanity check on subject_a fold (3 seeds x both models)
    shuf_seeds = (42, 43, 44)
    shuffle_check: dict[str, dict] = {}
    ar_cache = fold_caches["subject_a"]
    for m_name, factory, recipe in (
        (
            "M0_baseline_gru",
            CANDIDATE_MODELS["M0_baseline_gru"]["factory"],
            BASELINE_RECIPE,
        ),
        (winner_name, CANDIDATE_MODELS[winner_name]["factory"], winning_recipe),
    ):
        att_aucs, win_aucs = [], []
        for s in shuf_seeds:
            shuffled_model, _, shuf_probs, _ = train_one_run(
                m_name,
                factory,
                recipe,
                s,
                ar_cache,
                front_end,
                device,
                shuffle_labels=True,
            )
            del shuffled_model
            shuf_rows = [
                ar_cache.rows[i] | {"probability": float(p)}
                for i, p in zip(ar_cache.test_indices, shuf_probs, strict=True)
                if ar_cache.rows[i]["dataset"] == "subject_a"
            ]
            shuf_atts = attempt_scores(shuf_rows, consecutive=1)
            att_aucs.append(
                float(
                    roc_auc_score(
                        shuf_atts["target"].to_numpy(), shuf_atts["score"].to_numpy()
                    )
                )
            )
            win_y = np.array([int(r["target"]) for r in shuf_rows], dtype=np.int64)
            win_p = np.array(
                [float(r["probability"]) for r in shuf_rows], dtype=np.float32
            )
            win_aucs.append(float(roc_auc_score(win_y, win_p)))
        shuffle_check[m_name] = {
            "seeds": list(shuf_seeds),
            "attempt_aucs": att_aucs,
            "attempt_auc_mean": float(np.mean(att_aucs)),
            "attempt_auc_std": float(np.std(att_aucs)),
            "window_aucs": win_aucs,
            "window_auc_mean": float(np.mean(win_aucs)),
            "window_auc_std": float(np.std(win_aucs)),
        }

    payload = {
        "still_window_check": still_summary,
        "countdown_timing_check": countdown_summary,
        "label_shuffle_subject_a_attempt_auc": shuffle_check[winner_name][
            "attempt_auc_mean"
        ],
        "label_shuffle_check": shuffle_check,
    }
    (OUT_ROOT / "confound_checks.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("Confound checks:", json.dumps(payload, indent=2), flush=True)
    return payload


def run_dense_live_hop(
    winner_name: str,
    winning_recipe: RecipeConfig,
    fold_caches: dict[str, FoldSpectralCache],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> list[dict]:
    """Run Phase 5: 250 ms live-hop fast movement & subject_a fall recall/delay across k=1,2,4,8."""
    print(
        f"\n=== PHASE 5: 250 ms Live-Hop Fast Movement & Debounce (M0 vs {winner_name}) ===",
        flush=True,
    )
    ckpt_dir = OUT_ROOT / "checkpoints_lopo"
    cache = fold_caches["subject_a"]
    hop = 30  # 250 ms at 120 Hz
    first_stop = 6 * SAMPLE_RATE

    # 1. Build dense 250ms windows for random_activity test segments (6 segments)
    ra_segs = (
        cache.split_frame.filter(
            (pl.col("dataset") == "random_activity") & (pl.col("split") == "test")
        )
        .select("dataset", "segment_id", "path")
        .unique()
        .sort("segment_id")
    )
    ra_rows = []
    for ds, sid, path in ra_segs.iter_rows():
        length = np.load(path, mmap_mode="r").shape[0]
        for stop in range(first_stop, length + 1, hop):
            ra_rows.append(
                {
                    "dataset": ds,
                    "segment_id": sid,
                    "path": path,
                    "start": stop - WINDOW_FRAMES,
                    "stop": stop,
                    "duration": DURATION,
                    "rate_hz": SAMPLE_RATE,
                }
            )
    ra_df = pl.DataFrame(ra_rows)

    # 2. Build dense 250ms windows for subject_a fall & non-fall attempts + burst peaks
    bursts = pl.read_parquet(DEFAULT_ROOT / "subject_a/main_bursts.parquet").filter(
        "found"
    )
    burst_map = {r["segment_id"]: int(r["peak"]) for r in bursts.iter_rows(named=True)}
    subject_a_segs = (
        cache.split_frame.filter(pl.col("dataset") == "subject_a")
        .select("group", "segment_id", "path", "target")
        .unique()
        .sort("group", "segment_id")
    )
    ar_rows = []
    for grp, sid, path, tgt in subject_a_segs.iter_rows():
        length = np.load(path, mmap_mode="r").shape[0]
        if length < WINDOW_FRAMES:
            continue
        for start in range(0, length - WINDOW_FRAMES + 1, hop):
            ar_rows.append(
                {
                    "group": grp,
                    "segment_id": sid,
                    "path": path,
                    "target": int(tgt),
                    "start": int(start),
                    "stop": int(start + WINDOW_FRAMES),
                    "duration": DURATION,
                    "rate_hz": SAMPLE_RATE,
                }
            )
    ar_df = pl.DataFrame(ar_rows)

    # Precompute front-end spectra for dense frames once
    store = SegmentStore()

    def precompute_dense(df: pl.DataFrame) -> tuple[torch.Tensor, list[dict]]:
        ds = SequenceDataset(df, cache.normalizer, store)
        feats_list, meta_list = [], []
        with torch.inference_mode():
            for batch_np, mrows in ds.batches(128):
                x = torch.from_numpy(batch_np).to(device, non_blocking=True)
                feats_list.append(front_end.frame_features(x, training=False))
                meta_list.extend(mrows)
        return torch.cat(feats_list, dim=0), meta_list

    ra_feats, ra_meta = precompute_dense(ra_df)
    ar_feats, ar_meta = precompute_dense(ar_df)
    ra_hours = len(ra_meta) * hop / SAMPLE_RATE / 3600.0

    # Load winning-recipe checkpoints if already saved, otherwise train on subject_a
    winner_ckpts = {}
    win_ckpt_dir = OUT_ROOT / "checkpoints_lopo_winner"
    if winning_recipe == UPGRADED_RECIPE:
        for seed in FULL_SEEDS:
            winner_ckpts[seed] = torch.load(
                ckpt_dir / f"{winner_name}__subject_a__s{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
    else:
        win_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for seed in FULL_SEEDS:
            wpath = win_ckpt_dir / f"{winner_name}__subject_a__s{seed}.pt"
            if wpath.exists():
                winner_ckpts[seed] = torch.load(
                    wpath, map_location="cpu", weights_only=True
                )
            else:
                _move_cache(cache, device)
                m, _, _, _ = train_one_run(
                    winner_name,
                    CANDIDATE_MODELS[winner_name]["factory"],
                    winning_recipe,
                    seed,
                    cache,
                    front_end,
                    device,
                )
                state_cpu = {k: v.cpu() for k, v in m.state_dict().items()}
                torch.save(state_cpu, wpath)
                winner_ckpts[seed] = state_cpu

    def infer_feats(head: nn.Module, feats: torch.Tensor) -> np.ndarray:
        head.eval()
        out = []
        with torch.inference_mode():
            for s in range(0, len(feats), 256):
                out.append(torch.sigmoid(head(feats[s : s + 256])).cpu().numpy())
        return np.concatenate(out)

    results = []
    for m_name, factory in (
        ("M0_baseline_gru", CANDIDATE_MODELS["M0_baseline_gru"]["factory"]),
        (winner_name, CANDIDATE_MODELS[winner_name]["factory"]),
    ):
        for seed in FULL_SEEDS:
            head = factory().to(device)
            state = (
                winner_ckpts[seed]
                if m_name == winner_name
                else torch.load(
                    ckpt_dir / f"M0_baseline_gru__subject_a__s{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            head.load_state_dict(state)
            ra_p = infer_feats(head, ra_feats)
            ar_p = infer_feats(head, ar_feats)

            # Group ar_p by (group, segment_id) for debounce & delay
            by_seg_ar: dict[tuple[str, str], list[tuple[int, int, int, float]]] = {}
            for mr, p in zip(ar_meta, ar_p, strict=True):
                by_seg_ar.setdefault((mr["group"], mr["segment_id"]), []).append(
                    (int(mr["start"]), int(mr["stop"]), int(mr["target"]), float(p))
                )
            # Group ra_p by segment_id
            by_seg_ra: dict[str, list[tuple[int, float]]] = {}
            for mr, p in zip(ra_meta, ra_p, strict=True):
                by_seg_ra.setdefault(mr["segment_id"], []).append(
                    (int(mr["stop"]), float(p))
                )

            for k in (1, 2, 4, 8):
                # RA episodes with >= k consecutive alarmed hops
                ra_ep_count = 0
                ra_dec_alarmed = 0
                for items in by_seg_ra.values():
                    items.sort(key=lambda t: t[0])
                    run = 0
                    alarm_stops = []
                    for stp, pr in items:
                        run = run + 1 if pr >= 0.5 else 0
                        if run >= k:
                            alarm_stops.append(stp)
                            ra_dec_alarmed += 1
                    if alarm_stops:
                        arr = np.array(alarm_stops)
                        ra_ep_count += 1 + int((np.diff(arr) > MERGE_SAMPLES).sum())

                # Subject A fall recall, FPR, and delay at threshold 0.5
                fall_tot = fall_hit = nonfall_tot = nonfall_hit = 0
                delays = []
                for (_grp, sid), items in by_seg_ar.items():
                    items.sort(key=lambda t: t[0])
                    tgt = items[0][2]
                    run = 0
                    first_stop_hit = None
                    for _st, stp, _, pr in items:
                        run = run + 1 if pr >= 0.5 else 0
                        if run >= k and first_stop_hit is None:
                            first_stop_hit = stp
                    if tgt == 1:
                        fall_tot += 1
                        if first_stop_hit is not None:
                            fall_hit += 1
                            if sid in burst_map:
                                delays.append(
                                    (first_stop_hit - burst_map[sid]) / SAMPLE_RATE
                                )
                    else:
                        nonfall_tot += 1
                        if first_stop_hit is not None:
                            nonfall_hit += 1

                results.append(
                    {
                        "model": m_name,
                        "seed": seed,
                        "debounce_k": k,
                        "ra_decisions": len(ra_meta),
                        "ra_alarmed_share": ra_dec_alarmed / len(ra_meta),
                        "ra_episodes": ra_ep_count,
                        "ra_episodes_per_hr": ra_ep_count / ra_hours,
                        "subject_a_fall_recall_05": fall_hit / max(fall_tot, 1),
                        "subject_a_fpr_05": nonfall_hit / max(nonfall_tot, 1),
                        "median_delay_from_burst_s": (
                            float(np.median(delays)) if delays else None
                        ),
                    }
                )
    write_csv(results, OUT_ROOT / "dense_live_hop.csv")
    df = pl.DataFrame(results)
    summary = (
        df.group_by("model", "debounce_k")
        .agg(
            pl.col("ra_alarmed_share").mean().round(4),
            pl.col("ra_episodes_per_hr").mean().round(1),
            pl.col("subject_a_fall_recall_05").mean().round(4),
            pl.col("subject_a_fpr_05").mean().round(4),
            pl.col("median_delay_from_burst_s").mean().round(2),
        )
        .sort("model", "debounce_k")
    )
    print(summary, flush=True)
    return results


def run_full_10ds_and_export(
    winner_name: str,
    winning_recipe: RecipeConfig,
    full_cache: FoldSpectralCache,
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> dict:
    """Run Phase 6: Train M0 & winner on full 10-dataset split, export ONNX, check parity & latency."""
    print(
        f"\n=== PHASE 6: Full 10-Dataset Training & ONNX Export (M0 vs {winner_name}) ===",
        flush=True,
    )
    full_dir = OUT_ROOT / "full_10ds"
    full_dir.mkdir(parents=True, exist_ok=True)
    cache = full_cache
    _move_cache(cache, device)
    norm_path = full_dir / "normalizer-6s.npz"
    cache.normalizer.save(norm_path)

    rows = []
    best_runs: dict[str, tuple[dict, nn.Module]] = {}
    for m_name, factory, recipe in (
        (
            "M0_baseline_gru",
            CANDIDATE_MODELS["M0_baseline_gru"]["factory"],
            BASELINE_RECIPE,
        ),
        (winner_name, CANDIDATE_MODELS[winner_name]["factory"], winning_recipe),
    ):
        best_val = float("inf")
        for seed in FULL_SEEDS:
            model, _, test_probs, info = train_one_run(
                m_name, factory, recipe, seed, cache, front_end, device
            )
            test_labels = np.array(
                [int(cache.rows[i]["target"]) for i in cache.test_indices]
            )
            test_bll = balanced_log_loss(test_labels, test_probs)
            pred_05 = test_probs >= 0.5
            tp = int(np.count_nonzero(pred_05 & (test_labels == 1)))
            fp = int(np.count_nonzero(pred_05 & (test_labels == 0)))
            fn = int(np.count_nonzero(~pred_05 & (test_labels == 1)))
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            acc = float(np.mean(pred_05 == test_labels))

            # Per-participant test AUC + RA alarms
            trows = [
                cache.rows[i] | {"probability": float(p)}
                for i, p in zip(cache.test_indices, test_probs, strict=True)
            ]
            tframe = pl.DataFrame(trows)
            ra_sub = tframe.filter(pl.col("dataset") == "random_activity")
            ra_hr = sum(
                seg_hours["random_activity"][sid]
                for sid in ra_sub["segment_id"].unique().to_list()
            )
            cued_all = tframe.filter(pl.col("dataset").is_in(PARTICIPANTS))
            att_all = attempt_scores(cued_all.to_dicts(), consecutive=1)
            att_auc = float(
                roc_auc_score(att_all["target"].to_numpy(), att_all["score"].to_numpy())
            )
            row = info | {
                "test_windows": len(test_labels),
                "test_accuracy": acc,
                "test_f1": f1,
                "test_balanced_log_loss": test_bll,
                "cued_attempt_auc": att_auc,
                "ra_alarmed_05": float((ra_sub["probability"] >= 0.5).mean()),
                "ra_ep_hr_05": float(count_episodes(ra_sub, 0.5) / ra_hr),
            }
            rows.append(row)
            if info["val_balanced_log_loss"] < best_val:
                best_val = info["val_balanced_log_loss"]
                best_runs[m_name] = (row, model)

    write_csv(rows, full_dir / "full_10ds_results.csv")

    # Export both M0 and Winner selected checkpoints to ONNX & benchmark CPU inference
    test_examples = cache.split_frame.filter(pl.col("split") == "test").head(2)
    ex_np, _ = next(
        SequenceDataset(test_examples, cache.normalizer, SegmentStore()).batches(2)
    )
    ex_torch = torch.from_numpy(ex_np).to(device)
    with torch.inference_mode():
        ex_feats_gpu = front_end.frame_features(ex_torch, training=False)
    ex_feats_cpu = ex_feats_gpu.cpu()

    rust_fe = PcSpectrumFrontEnd(WINDOW_FRAMES)
    rust_feats = []
    for win in ex_np:
        raw, _, _ = rust_fe.features(np.ascontiguousarray(win).tobytes())
        rust_feats.append(np.frombuffer(raw, np.float32).reshape(83, 65))
    rust_feats_arr = np.stack(rust_feats)

    export_report: dict[str, dict] = {}
    for m_name, (best_row, best_model) in best_runs.items():
        ckpt_path = full_dir / f"{m_name}-6s-seed{best_row['seed']}.pt"
        torch.save(best_model.state_dict(), ckpt_path)
        head_cpu = best_model.cpu().eval().export_head()

        onnx_path = full_dir / f"{m_name}-6s.onnx"
        torch.onnx.export(
            head_cpu,
            (ex_feats_cpu,),
            str(onnx_path),
            dynamo=True,
            external_data=False,
            opset_version=18,
            input_names=["input"],
            output_names=["fall_logit"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=128)},),
        )
        onnx.checker.check_model(onnx.load(str(onnx_path)))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        batch_errs = []
        with torch.inference_mode():
            for b in (1, 2):
                expected = best_model(ex_feats_cpu[:b]).numpy()
                actual = sess.run(["fall_logit"], {"input": ex_feats_cpu[:b].numpy()})[
                    0
                ]
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                batch_errs.append(float(np.max(np.abs(actual - expected))))

        # End-to-end Rust PcSpectrumFrontEnd -> ONNX vs PyTorch
        with torch.inference_mode():
            expected_all = best_model(ex_feats_cpu).numpy()
        rust_errs = []
        for idx_r in range(2):
            actual = sess.run(
                ["fall_logit"], {"input": rust_feats_arr[idx_r : idx_r + 1]}
            )[0]
            np.testing.assert_allclose(
                actual, [expected_all[idx_r]], rtol=1e-4, atol=1e-4
            )
            rust_errs.append(float(np.max(np.abs(actual - expected_all[idx_r]))))

        # Benchmark 300 batch-1 CPU ONNX calls (after 20 warmup)
        inp1 = rust_feats_arr[:1]
        for _ in range(20):
            sess.run(["fall_logit"], {"input": inp1})
        times_ms = []
        for _ in range(300):
            t0 = perf_counter()
            sess.run(["fall_logit"], {"input": inp1})
            times_ms.append((perf_counter() - t0) * 1000.0)

        export_report[m_name] = {
            "selected_seed": int(best_row["seed"]),
            "val_balanced_log_loss": float(best_row["val_balanced_log_loss"]),
            "cued_attempt_auc": float(best_row["cued_attempt_auc"]),
            "ra_alarmed_05": float(best_row["ra_alarmed_05"]),
            "ra_ep_hr_05": float(best_row["ra_ep_hr_05"]),
            "params": int(best_row["params"]),
            "onnx_bytes": onnx_path.stat().st_size,
            "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "max_onnx_vs_torch_logit_err": max(batch_errs),
            "max_rust_frontend_onnx_logit_err": max(rust_errs),
            "cpu_onnx_median_ms": float(np.median(times_ms)),
            "cpu_onnx_p90_ms": float(np.quantile(times_ms, 0.90)),
        }

    manifest = {
        "source": "csi_fall_detection",
        "winner": winner_name,
        "recipe": asdict(winning_recipe),
        "normalizer_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        "exports": export_report,
    }
    (full_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Full 10ds export summary:", json.dumps(export_report, indent=2), flush=True)
    _move_cache(cache, "cpu")
    torch.cuda.empty_cache()
    return manifest


def verify_batched_cache_equivalence(
    base_split: pl.DataFrame,
    bursts: pl.DataFrame,
    fold_caches: dict[str, FoldSpectralCache],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> None:
    """Verify 2-pass batched cache matches single-fold prepare_fold_cache <= 1e-6."""
    cfg = LOPO_FOLDS["subject_a"]
    fold_split = hold_out_dataset(
        base_split, cfg["held_out"], keep_split=cfg["keep_split"]
    )
    ref = prepare_fold_cache(fold_split, bursts, front_end, device)
    batched = fold_caches["subject_a"]
    mean_diff = float(np.max(np.abs(ref.normalizer.mean - batched.normalizer.mean)))
    scale_diff = float(np.max(np.abs(ref.normalizer.scale - batched.normalizer.scale)))
    logp_diff = float((ref.logp.cpu() - batched.logp.cpu()).abs().max())
    ok_equal = bool(torch.equal(ref.ok.cpu(), batched.ok.cpu()))
    wid_equal = [r["window_id"] for r in ref.rows] == [
        r["window_id"] for r in batched.rows
    ]
    print(
        f"Cache parity vs prepare_fold_cache (subject_a): "
        f"mean_diff={mean_diff:.3e}, scale_diff={scale_diff:.3e}, "
        f"logp_diff={logp_diff:.3e}, ok_equal={ok_equal}, wid_order_equal={wid_equal}",
        flush=True,
    )
    assert mean_diff <= 1e-6
    assert scale_diff <= 1e-6
    assert logp_diff <= 1e-5
    assert ok_equal
    assert wid_equal


def _load_saved_winner() -> tuple[str, str, RecipeConfig]:
    """Read Phase 1 winning architecture and Phase 2 winning recipe from CSV."""
    lopo_sum = pl.read_csv(OUT_ROOT / "lopo_summary.csv").filter(
        pl.col("model") != "M0_baseline_gru"
    )
    best_lopo = max(
        lopo_sum.to_dicts(),
        key=lambda r: (
            float(r["attempt_auc_mean"])
            + float(r["action_window_auc_mean"])
            + float(r["calibrated_recall_mean"])
            - 0.25 * float(r["ra_alarmed_05_mean"] or 0.0)
        ),
    )
    winner_name = str(best_lopo["model"])
    ab_sum = pl.read_csv(OUT_ROOT / "ablation_summary.csv")
    best_ab = max(
        ab_sum.to_dicts(),
        key=lambda r: (
            float(r["attempt_auc_mean"])
            + float(r["action_window_auc_mean"])
            + float(r["calibrated_recall_mean"])
            - 0.25 * float(r["ra_alarmed_05_mean"] or 0.0)
        ),
    )
    ab_name = str(best_ab["ablation"])
    return winner_name, ab_name, ABLATION_RECIPES[ab_name]


def main() -> None:
    """Execute the full experimental suite."""
    parser = argparse.ArgumentParser(
        description="Run thesis training & validation suite."
    )
    parser.add_argument("--skip-lopo", action="store_true")
    parser.add_argument(
        "--verify-cache",
        action="store_true",
        help="Verify batched subject_a fold cache parity and exit.",
    )
    parser.add_argument(
        "--only-confounds",
        action="store_true",
        help="Re-run Phase 4 confound checks using saved Phase 1/2 summary & cached spectra.",
    )
    parser.add_argument(
        "--only-live-hop",
        action="store_true",
        help="Re-run Phase 5 full-segment 250 ms live-hop evaluation using saved winner checkpoints.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment suite")
    device = torch.device("cuda")
    print(f"Using CUDA device: {torch.cuda.get_device_name(0)}", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_split, bursts, seg_hours = load_base_split_and_bursts()
    front_end = PCSpectrumFrontEnd(1964).to(device).eval()

    if args.skip_lopo:
        raise SystemExit("Full pipeline expects end-to-end execution")

    fold_caches, nested_caches, full_cache = build_all_fold_caches(
        base_split, bursts, front_end, device
    )
    if args.verify_cache:
        verify_batched_cache_equivalence(
            base_split, bursts, fold_caches, front_end, device
        )
        return

    if args.only_confounds or args.only_live_hop:
        winner_name, ab_name, winning_recipe = _load_saved_winner()
        print(
            f"Loaded Phase 1/2 winner: {winner_name} + {ab_name}",
            flush=True,
        )
        if args.only_confounds:
            run_confound_checks(
                winner_name, winning_recipe, fold_caches, front_end, device
            )
            print("\nPHASE 4 CONFOUND RE-RUN COMPLETE.", flush=True)
        if args.only_live_hop:
            run_dense_live_hop(
                winner_name, winning_recipe, fold_caches, front_end, device
            )
            print("\nPHASE 5 LIVE-HOP RE-RUN COMPLETE.", flush=True)
        return

    _, winner_name = run_lopo_benchmark(fold_caches, seg_hours, front_end, device)
    _, winning_recipe = run_ablation(
        winner_name, fold_caches, seg_hours, front_end, device
    )
    run_nested_validation(
        winner_name, winning_recipe, nested_caches, seg_hours, front_end, device
    )
    run_confound_checks(winner_name, winning_recipe, fold_caches, front_end, device)
    run_dense_live_hop(winner_name, winning_recipe, fold_caches, front_end, device)
    for cache in fold_caches.values():
        _move_cache(cache, "cpu")
    torch.cuda.empty_cache()
    run_full_10ds_and_export(
        winner_name, winning_recipe, full_cache, seg_hours, front_end, device
    )
    print("\nALL EXPERIMENT PHASES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
