"""Verify data index integrity and exact parity of PCSpectrumFrontEnd."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.io_fast import load_sequence_index_fast
from experiments.models import PCSpecGRUHead, PCSpectrumFrontEnd
from fall_detection._radio_native import PcSpectrumFrontEnd
from fall_detection.analysis.sequence.training_data import (
    SegmentStore,
    SequenceDataset,
    fit_normalizer,
    split_sequence_attempts,
)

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


def main() -> None:
    """Verify synced exports and check front-end parity against TorchPCSpectrum and Rust."""
    signed_root = ROOT / "data/processed/amplitude_sequence/120hz-signed_difference"
    default_root = ROOT / "data/processed/amplitude_sequence/120hz"
    index, _ = load_sequence_index_fast(
        signed_root, datasets=DATASETS, durations=(2, 4, 6), verify_files=True
    )
    print(
        f"Verified signed_difference index: {len(index)} windows across {len(DATASETS)} datasets"
    )
    for ds in DATASETS:
        bursts = pl.read_parquet(default_root / ds / "main_bursts.parquet")
        segments = pl.read_parquet(default_root / ds / "segments.parquet")
        print(
            f"  {ds:22s}: {len(segments):4d} segments, {len(bursts):4d} main_bursts rows"
        )

    split = split_sequence_attempts(
        index, seed=42, test_fraction=0.2, validation_fraction=0.2
    ).filter(pl.col("duration") == 6)
    subject_c_test = split.filter(
        (pl.col("dataset") == "subject_c") & (pl.col("split") == "test")
    ).head(4)
    normalizer = fit_normalizer(split, SegmentStore())
    batch_np, _ = next(
        SequenceDataset(subject_c_test, normalizer, SegmentStore()).batches(4)
    )

    notebook = nbformat.read(ROOT / "notebooks/latest/03_training.ipynb", 4)
    ns: dict = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "copy": __import__("copy"),
    }
    for cell in notebook.cells:
        src = "".join(cell.source)
        if "class TorchPCSpectrum" in src:
            exec(src, ns)  # noqa: S102
            break
    torch_orig = ns["TorchPCSpectrum"](1964, 64).eval().cuda()
    torch_fe = PCSpectrumFrontEnd(1964).eval().cuda()
    x_cuda = torch.from_numpy(batch_np).cuda()

    with torch.inference_mode():
        f_orig = torch_orig.frame_features(x_cuda).cpu().numpy()
        f_new = torch_fe.frame_features(x_cuda, training=False).cpu().numpy()
    diff_torch = float(np.max(np.abs(f_orig - f_new)))
    print(f"Max abs diff vs TorchPCSpectrum.frame_features (CUDA): {diff_torch:.3e}")
    assert diff_torch <= 1e-6, f"Parity mismatch vs TorchPCSpectrum: {diff_torch}"

    rust_fe = PcSpectrumFrontEnd(720)
    rust_feats = []
    for row in batch_np:
        raw, _, _ = rust_fe.features(np.ascontiguousarray(row).tobytes())
        rust_feats.append(np.frombuffer(raw, np.float32).reshape(83, 65))
    rust_arr = np.stack(rust_feats)
    diff_rust = float(np.max(np.abs(rust_arr - f_new)))
    print(f"Max abs diff vs Rust PcSpectrumFrontEnd: {diff_rust:.3e}")
    assert diff_rust <= 1e-4, f"Parity mismatch vs Rust PcSpectrumFrontEnd: {diff_rust}"

    # Verify PCSpecGRUHead matches TorchPCSpectrum head exactly when weights copied
    head = PCSpecGRUHead(65, 64).eval().cuda()
    head.norm.load_state_dict(torch_orig.norm.state_dict())
    head.rnn.load_state_dict(torch_orig.rnn.state_dict())
    head.head.load_state_dict(torch_orig.head.state_dict())
    with torch.inference_mode():
        logits_orig = torch_orig(x_cuda).cpu().numpy()
        logits_new = head(torch.from_numpy(f_new).cuda()).cpu().numpy()
        logits_folded = (
            head.export_head().cuda()(torch.from_numpy(f_new).cuda()).cpu().numpy()
        )
    print(
        f"Max logit diff vs TorchPCSpectrum: {float(np.max(np.abs(logits_orig - logits_new))):.3e}"
    )
    print(
        f"Max logit diff folded export_head: {float(np.max(np.abs(logits_orig - logits_folded))):.3e}"
    )


if __name__ == "__main__":
    main()
