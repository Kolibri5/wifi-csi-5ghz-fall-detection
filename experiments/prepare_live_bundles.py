"""Prepare and verify drop-in ``csi-live`` ONNX bundle for Lightweight Attention-GRU."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.models import PCSpectrumFrontEnd
from fall_detection.apps.live.detection import model_bundle_present

MODELS_DIR = ROOT / "artifacts/models"
BUNDLE_ROOT = ROOT / "artifacts/live_bundle_attention_gru"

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


def _prepare_copy_bundle(model_root: Path, source_onnx: Path, source_norm: Path) -> dict:
    family_dir = model_root / "pcspec_gru"
    family_dir.mkdir(parents=True, exist_ok=True)
    dest_onnx = family_dir / "pcspec_gru-6s.onnx"
    dest_norm = family_dir / "normalizer-6s.npz"
    shutil.copy2(source_onnx, dest_onnx)
    shutil.copy2(source_norm, dest_norm)
    _write_manifest(family_dir, dest_onnx, dest_norm)
    return _verify_bundle(model_root)


def main() -> None:
    """Create and verify the drop-in csi-live bundle for Lightweight Attention-GRU."""
    onnx_src = MODELS_DIR / "attention_gru-6s.onnx"
    norm_src = MODELS_DIR / "normalizer-6s.npz"
    result = _prepare_copy_bundle(BUNDLE_ROOT, onnx_src, norm_src)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
