"""Verify exported Attention-GRU ONNX integrity and PyTorch <-> Rust front-end parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.attention_gru import LightweightAttentionGRU
from experiments.models import PCSpectrumFrontEnd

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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def verify_exported_artifacts() -> None:
    """Verify ONNX and normalizer checksums against full_10ds_manifest.json and smoke-test ORT."""
    onnx_path = ROOT / "artifacts/models/attention_gru-6s.onnx"
    norm_path = ROOT / "artifacts/models/normalizer-6s.npz"
    manifest_path = ROOT / "artifacts/summaries/full_10ds_manifest.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    onnx_sha = _sha256(onnx_path)
    norm_sha = _sha256(norm_path)
    assert onnx_sha == manifest["onnx_sha256"], (
        f"ONNX SHA-256 mismatch: {onnx_sha} != {manifest['onnx_sha256']}"
    )
    assert norm_sha == manifest["normalizer_sha256"], (
        f"Normalizer SHA-256 mismatch: {norm_sha} != {manifest['normalizer_sha256']}"
    )
    print(f"Verified ONNX SHA-256      : {onnx_sha} ({onnx_path.stat().st_size:,} bytes)")
    print(f"Verified Normalizer SHA-256: {norm_sha}")

    with np.load(norm_path, allow_pickle=False) as norm_data:
        assert norm_data["mean"].shape == (980,) and norm_data["mean"].dtype == np.float32
        assert norm_data["scale"].shape == (980,) and norm_data["scale"].dtype == np.float32
        assert norm_data["count"].shape == (980,) and norm_data["count"].dtype == np.int64

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    probe = np.zeros((1, 83, 65), dtype=np.float32)
    out = sess.run(["fall_logit"], {"input": probe})[0]
    assert out.shape == (1,) and np.all(np.isfinite(out))
    print(f"Verified ONNX Runtime CPU smoke inference: input (1, 83, 65) -> logit {float(out[0]):.6f}")

    # Confirm LightweightAttentionGRU architectural parameter count (Kang, Kim & Toh, 2025)
    model = LightweightAttentionGRU(input_dim=65, hidden_dim=128, attention_dim=32)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == manifest["full_10ds_best_row"]["total_params"], (
        f"Unexpected parameter count: {total_params}"
    )
    print(f"Verified LightweightAttentionGRU architecture: {total_params:,} total parameters")


def verify_frontend_parity(verify_cache: bool) -> None:
    """Verify PyTorch PCSpectrumFrontEnd vs Rust PcSpectrumFrontEnd parity."""
    try:
        from fall_detection._radio_native import PcSpectrumFrontEnd
    except ImportError:
        print(
            "Rust extension fall_detection._radio_native not built in this environment; "
            "build with `uv sync --extra train --extra analysis` to run Rust front-end parity."
        )
        return

    signed_root = ROOT / "data/processed/amplitude_sequence/120hz-signed_difference"
    default_root = ROOT / "data/processed/amplitude_sequence/120hz"

    if verify_cache and signed_root.is_dir():
        import polars as pl

        from experiments.io_fast import load_sequence_index_fast
        from fall_detection.analysis.sequence.training_data import (
            SegmentStore,
            SequenceDataset,
            fit_normalizer,
            split_sequence_attempts,
        )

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
    else:
        if verify_cache:
            print(
                f"Dataset directory not found at {signed_root}; "
                "falling back to deterministic synthetic window parity check."
            )
        rng = np.random.default_rng(42)
        batch_np = np.zeros((2, 720, 1964), dtype=np.float32)
        batch_np[:, :, :980] = rng.normal(0.0, 1.0, size=(2, 720, 980)).astype(np.float32)
        batch_np[:, :, 980:1960] = 1.0
        batch_np[:, :, 1960:1964] = 1.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_fe = PCSpectrumFrontEnd(1964).eval().to(device)
    with torch.inference_mode():
        f_torch = (
            torch_fe.frame_features(torch.from_numpy(batch_np).to(device), training=False)
            .cpu()
            .numpy()
        )

    rust_fe = PcSpectrumFrontEnd(720)
    rust_feats = []
    for row in batch_np:
        raw, _, _ = rust_fe.features(np.ascontiguousarray(row).tobytes())
        rust_feats.append(np.frombuffer(raw, np.float32).reshape(83, 65))
    f_rust = np.stack(rust_feats)
    diff_rust = float(np.max(np.abs(f_rust - f_torch)))
    print(f"Max abs diff PyTorch vs Rust PcSpectrumFrontEnd: {diff_rust:.3e}")
    assert diff_rust <= 1e-4, f"Parity mismatch vs Rust PcSpectrumFrontEnd: {diff_rust}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Attention-GRU ONNX integrity and PyTorch <-> Rust front-end parity."
    )
    parser.add_argument(
        "--verify-cache",
        action="store_true",
        help="Also verify local dataset index and run parity on real 6 s windows when data/ is present.",
    )
    args = parser.parse_args()
    verify_exported_artifacts()
    verify_frontend_parity(verify_cache=args.verify_cache)


if __name__ == "__main__":
    main()
