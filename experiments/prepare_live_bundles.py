"""Prepare and verify drop-in ``csi-live`` ONNX bundles for live evaluation.

Creates three standalone ``--model-root`` bundles without touching ``artifacts/model/``
or any tracked repository files:
1. ``live_bundle_m4``: Final ``M4_mstcn_attn`` (full 10-dataset seed 42).
2. ``live_bundle_m0``: Baseline ``M0_baseline_gru`` (full 10-dataset seed 42, for A/B replay).
3. ``live_bundle_m4_unseen_subject_c``: LOPO ``subject_c``-held-out ``M4_mstcn_attn`` (seed 42),
   never trained on Subject C's data, with a matching LOPO training-fold normalizer.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.io_fast import load_sequence_index_fast
from experiments.models import (
    PCSpecMSTCNAttnHead,
    PCSpectrumFrontEnd,
)
from experiments.train_eval import (
    DEFAULT_ROOT,
    DURATION,
    LOPO_FOLDS,
    SIGNED_ROOT,
    SPLIT_SEED,
    TEST_FRACTION,
    VALIDATION_FRACTION,
)
from fall_detection.analysis.sequence.training_data import (
    SegmentStore,
    fit_normalizer,
    hold_out_dataset,
    restrict_positives_to_bursts,
    split_sequence_attempts,
)
from fall_detection.apps.live.detection import model_bundle_present

THESIS_OUT = ROOT / "artifacts/summaries"
FULL_10DS = THESIS_OUT / "full_10ds"
SUBJECT_C_CKPT = THESIS_OUT / "checkpoints_lopo_winner/M4_mstcn_attn__subject_c__s42.pt"

FRONT_END_SPEC = {
    "kind": "pc_spectrum",
    "version": 1,
    "components": 5,
    "window": 64,
    "hop": 8,
    "bins": 32,
    "minimum_tones": 0.9,
    "minimum_valid": 0.6,
    "interior": [[2, 121], [124, 243]],
    "log_floor": 1e-06,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(bundle_family_dir: Path, onnx_path: Path, norm_path: Path) -> Path:
    manifest = {
        "input_name": "input",
        "input_dtype": "float32",
        "output_name": "fall_logit",
        "input_layout": "batch,frames,features",
        "exports": [
            {
                "model": "pcspec_gru",
                "duration_seconds": 6,
                "sample_rate_hz": 120,
                "representation": "signed_difference",
                "input_shape": ["batch", 83, 65],
                "file": onnx_path.name,
                "sha256": _sha256(onnx_path),
                "normalizer": norm_path.name,
                "normalizer_sha256": _sha256(norm_path),
                "front_end": FRONT_END_SPEC,
            }
        ],
    }
    manifest_path = bundle_family_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _verify_bundle(model_root: Path) -> dict:
    if not model_bundle_present(model_root, "pcspec_gru-6s"):
        raise RuntimeError(f"model_bundle_present returned False for {model_root}")

    family_dir = model_root / "pcspec_gru"
    manifest = json.loads((family_dir / "manifest.json").read_text(encoding="utf-8"))
    row = manifest["exports"][0]
    onnx_path = family_dir / row["file"]
    norm_path = family_dir / row["normalizer"]

    assert _sha256(onnx_path) == row["sha256"], f"ONNX sha256 mismatch in {model_root}"
    assert _sha256(norm_path) == row["normalizer_sha256"], (
        f"Normalizer sha256 mismatch in {model_root}"
    )
    assert row["front_end"] == PCSpectrumFrontEnd.front_end

    # Rust ndarray_npy::NpzReader requires stored (uncompressed) zip entries.
    with zipfile.ZipFile(norm_path) as zf:
        for info in zf.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise RuntimeError(
                    f"{norm_path} entry {info.filename} compressed ({info.compress_type}); Rust needs ZIP_STORED"
                )
    with np.load(norm_path, allow_pickle=False) as data:
        assert data["mean"].shape == (980,) and data["mean"].dtype == np.float32
        assert data["scale"].shape == (980,) and data["scale"].dtype == np.float32
        assert data["count"].shape == (980,) and data["count"].dtype == np.int64
        assert np.all(np.isfinite(data["mean"]))
        assert np.all(np.isfinite(data["scale"])) and np.all(data["scale"] > 0)
        assert np.all(data["count"] >= 0)

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert len(inputs) == 1 and inputs[0].name == "input"
    assert len(outputs) == 1 and outputs[0].name == "fall_logit"
    for b in (1, 4):
        out = sess.run(
            ["fall_logit"],
            {"input": np.zeros((b, 83, 65), dtype=np.float32)},
        )[0]
        assert out.shape == (b,)
        assert np.all(np.isfinite(out))

    return {
        "model_root": str(model_root),
        "onnx_bytes": onnx_path.stat().st_size,
        "sha256": row["sha256"],
        "normalizer_sha256": row["normalizer_sha256"],
    }


def _prepare_copy_bundle(name: str, source_onnx: Path, source_norm: Path) -> dict:
    model_root = THESIS_OUT / name
    family_dir = model_root / "pcspec_gru"
    family_dir.mkdir(parents=True, exist_ok=True)
    dest_onnx = family_dir / "pcspec_gru-6s.onnx"
    dest_norm = family_dir / "normalizer-6s.npz"
    shutil.copy2(source_onnx, dest_onnx)
    shutil.copy2(source_norm, dest_norm)
    _write_manifest(family_dir, dest_onnx, dest_norm)
    return _verify_bundle(model_root)


def _fit_subject_c_lopo_normalizer(norm_path: Path) -> None:
    cfg = LOPO_FOLDS["subject_c"]
    datasets = tuple(
        d
        for d in (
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
    )
    index, _ = load_sequence_index_fast(
        SIGNED_ROOT, datasets=datasets, durations=(2, 4, 6), verify_files=False
    )
    base_split = split_sequence_attempts(
        index,
        seed=SPLIT_SEED,
        test_fraction=TEST_FRACTION,
        validation_fraction=VALIDATION_FRACTION,
    ).filter(pl.col("duration") == DURATION)
    fold_split = hold_out_dataset(
        base_split, cfg["held_out"], keep_split=cfg["keep_split"]
    )
    bursts = pl.concat(
        [
            pl.read_parquet(DEFAULT_ROOT / d / "main_bursts.parquet").filter("found")
            for d in datasets
        ]
    )
    split_burst = restrict_positives_to_bursts(
        fold_split, bursts, splits=("train", "validation")
    )
    normalizer = fit_normalizer(split_burst, SegmentStore())
    normalizer.save(norm_path)


def _export_subject_c_unseen_bundle() -> dict:
    model_root = THESIS_OUT / "live_bundle_m4_unseen_subject_c"
    family_dir = model_root / "pcspec_gru"
    family_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = family_dir / "pcspec_gru-6s.onnx"
    norm_path = family_dir / "normalizer-6s.npz"

    if not SUBJECT_C_CKPT.is_file():
        raise FileNotFoundError(f"Missing LOPO subject_c checkpoint: {SUBJECT_C_CKPT}")

    print("Fitting LOPO subject_c-held-out training normalizer...", flush=True)
    _fit_subject_c_lopo_normalizer(norm_path)

    print("Exporting LOPO M4_mstcn_attn__subject_c__s42.pt to ONNX opset 18...", flush=True)
    head = PCSpecMSTCNAttnHead(65, 64)
    state = torch.load(SUBJECT_C_CKPT, map_location="cpu", weights_only=True)
    head.load_state_dict(state)
    head.eval()
    export_head = head.export_head().cpu().eval()

    dummy = torch.randn(2, 83, 65, dtype=torch.float32)
    torch.onnx.export(
        export_head,
        (dummy,),
        str(onnx_path),
        dynamo=True,
        external_data=False,
        opset_version=18,
        input_names=["input"],
        output_names=["fall_logit"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=128)},),
    )

    # Parity check against PyTorch
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    probe = rng.normal(size=(4, 83, 65)).astype(np.float32)
    with torch.inference_mode():
        expected = export_head(torch.from_numpy(probe)).numpy()
    actual = sess.run(["fall_logit"], {"input": probe})[0]
    max_err = float(np.max(np.abs(actual - expected)))
    assert max_err < 1e-4, f"Unseen subject_c ONNX parity error too high: {max_err}"

    _write_manifest(family_dir, onnx_path, norm_path)
    info = _verify_bundle(model_root)
    info["max_torch_vs_onnx_logit_err"] = max_err
    return info


def main() -> None:
    """Create and verify all three drop-in live evaluation bundles."""
    m4_src = FULL_10DS / "M4_mstcn_attn-6s.onnx"
    m0_src = FULL_10DS / "M0_baseline_gru-6s.onnx"
    norm_src = FULL_10DS / "normalizer-6s.npz"

    results = {
        "live_bundle_m4": _prepare_copy_bundle("live_bundle_m4", m4_src, norm_src),
        "live_bundle_m0": _prepare_copy_bundle("live_bundle_m0", m0_src, norm_src),
        "live_bundle_m4_unseen_subject_c": _export_subject_c_unseen_bundle(),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
