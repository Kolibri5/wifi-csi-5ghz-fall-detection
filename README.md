# 5 GHz Wi-Fi CSI Fall Detection System Using 1 TX 4 RX on Edge Computing

Official public reproducibility code, exported ONNX model, and anonymized summary archive for the undergraduate thesis:

> **Pengembangan Sistem Deteksi Jatuh Berbasis Channel State Information pada Sinyal Wi-Fi 5 GHz Menggunakan 1 TX 4 RX**  
> Fadhlullah Akmal, Department of Computer Engineering, Faculty of Computer Science, Universitas Brawijaya (2026)

This repository provides the ESP-IDF firmware, radio configuration, Rust signal-processing engine, Python/PyTorch implementation of Lightweight Attention-GRU, anonymized experiment scripts, exported ONNX model and normalizer, and anonymized evaluation summaries corresponding to **Appendix B (Lampiran B)** of the thesis.

---

## Key Highlights

- **Privacy-Preserving Contactless Sensing:** Detects falls using ambient 5 GHz Wi-Fi Channel State Information (CSI, Channel 44 HE20 at 120 Hz) without cameras or wearable sensors, running locally on an edge laptop.
- **Multi-Receiver Hardware Topology (1 TX 4 RX, 7 MCUs):** Uses 1 `ESP32-C5` ceiling transmitter, 4 `ESP32-C5` corner receivers, 1 `ESP32-C6` UART trigger relay, and 1 `XIAO ESP32-C6` USB gateway over a 2.4 GHz Channel 11 ESP-NOW TDMA backhaul.
- **Mask-Aware Spectral Front-End (PCA-STFT):** Rust signal-processing engine (`src/native/radio_core/crates/radio_signal`) implementing Hampel outlier filtering, signed first-order differentiation, z-score standardization, per-receiver regularized 5-component PCA, and gap-tolerant masked Hann STFT (adapted from FallDeFi, Palipana et al., 2017) to produce `[B, 83, 65]` spectral sequences without artificial interpolation across TDMA band-switching gaps.
- **As-Is Lightweight Attention-GRU Classifier:** Adopts the Lightweight Attention-GRU architecture (1-layer GRU with 128 hidden units, 32-dim Self-Attention, linear head, literature augmentation, and structured magnitude pruning `s = 0.9, k = 0.7` followed by fine-tuning) from Kang, Kim & Toh (2025) without architectural modification:
  - **Model Footprint:** `86,945` total parameters, `61,113` active parameters after pruning (`29.7%` sparsity), `0.0144 GFLOPs` (`14.35 MFLOPs`), and `351,238 bytes` (`343.0 KB`) exported ONNX file (opset 18).
  - **4-Subject LOPO Cross-Validation (4 folds x 5 seeds = 20 runs):** `0.9349 ± 0.0393` Attempt ROC-AUC, `0.9015 ± 0.0558` Attempt PR-AUC, `0.8938` Calibrated Recall, and `0.00%` false alarms on empty-room and idle control recordings.
  - **Numerical Parity & Single-Batch CPU Latency:** Max PyTorch vs ONNX logit difference `7.749e-07`; end-to-end Rust `PcSpectrumFrontEnd` -> ONNX vs PyTorch logit difference `3.099e-06` (`<= 1e-5`). Median single-batch CPU compute latency is `5.698 ms/hop` (`5.312 ms` Rust front-end + `0.386 ms` ONNX CPU).
  - **5-Subject Recorded CSI Stream Integration (300 Guided Trials, Rust `NativeDetector`):** With 10-movement per-subject calibration and `k = 4` temporal debounce (`1.00 s`), the integrated detector achieves `0.9476` Attempt ROC-AUC, `75.8%` Recall (`91/120`, 95% Wilson CI `[67.4%, 82.6%]`), `5.0%` FPR (`9/180`, 95% Wilson CI `[2.7%, 9.2%]`), `91.0%` Precision, `0.827` F1-score, and `6.18 ms/hop` median CPU compute (`2.47%` of the 250 ms hop budget: `5.57 ms` Rust front-end + `0.61 ms` ONNX CPU). At `k = 1`, Recall reaches `90.0%` (`108/120`) with `11.7%` FPR (`21/180`).

---

## Repository Structure

```text
.
├── LICENSE                                         # MIT License (code & configuration)
├── README.md
├── .gitignore
├── pyproject.toml                                  # Python + Rust (setuptools-rust) build definition
├── configs/
│   ├── README.md
│   └── radio.json                                  # Fixed 5 GHz HE20 & 2.4 GHz ESP-NOW TDMA parameters
├── firmware/
│   └── radio/                                      # ESP-IDF + esp-csi C firmware (TX, RX, relay, gateway)
├── src/
│   ├── fall_detection/                             # Core Python package (video/camera utilities excluded)
│   └── native/radio_core/                          # Rust signal engine, detector runtime, & PyO3 bindings
├── experiments/                                    # Anonymized experiment & verification scripts
│   ├── attention_gru.py                            # Lightweight Attention-GRU model, augmentation, pruning, ONNX export
│   ├── run_attention_gru.py                        # LOPO 4x5, full 10-dataset training, parity, latency, & 5-subject stream replay
│   ├── models.py                                   # PyTorch PCSpectrumFrontEnd implementation
│   ├── check_parity.py                             # Artifact SHA-256 verification & PyTorch <-> Rust front-end parity
│   ├── prepare_live_bundles.py                     # Drop-in csi-live ONNX bundle packager & verifier
│   ├── train_eval.py                               # Shared split, cache, and metric helpers
│   ├── eval_engine.py                              # Trial outcome classification & episode metrics
│   ├── score_live_eval.py                          # Stream prediction log & CSV/JSONL reader helpers
│   ├── live_eval.py                                # Guided-trial CSI live evaluation launcher (camera helper excluded)
│   ├── io_fast.py                                  # Fast sequence index loader
│   └── queues/live_test_60.json                    # Guided 60-trial test protocol definition
└── artifacts/
    ├── models/                                     # Exported full-corpus ONNX model & 6 s normalizer (seed 45)
    │   ├── attention_gru-6s.onnx
    │   └── normalizer-6s.npz
    └── summaries/                                  # Anonymized evaluation CSV/JSON/Markdown summaries (Subjects A-F)
        ├── ATTENTION_GRU_RESULTS.md
        ├── lopo_attention_gru_results.csv
        ├── lopo_attention_gru_summary.json
        ├── per_activity_attention_gru.csv
        ├── full_10ds_results.csv
        ├── full_10ds_manifest.json
        └── live_replay_5subjects_summary.json
```

---

## Exported Model Checksums

| File | Size | SHA-256 |
| --- | :---: | --- |
| `artifacts/models/attention_gru-6s.onnx` | `351,238` bytes (`343.0` KB) | `cae24c22c9b2f687287015622c2633cf9370d0111edbc9a34b6a22b50cd09932` |
| `artifacts/models/normalizer-6s.npz` | `16,426` bytes (`16.0` KB) | `c7c92afe696ba40be3e725ee5e9f76a8c39daa18b8116a6a866d18aeb6a24150` |

---

## Environment Setup & Build Instructions

Tested environment: **Ubuntu 22.04** (or WSL2), **Python 3.12+**, **Rust toolchain** (`rustc >= 1.85`, tested with `1.100`), **PyTorch 2.14** (CUDA or CPU), and **ONNX Runtime 1.31**.

### Build Rust Signal Engine & Install Python Package

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync --extra train --extra analysis
```

Or with `pip` in a clean virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools setuptools-rust
pip install -e ".[train,analysis]"
```

Compiling `src/native/radio_core` builds the `fall_detection._radio_native` extension module locally. Precompiled binaries (`.so`, `.pyd`) are excluded from version control.

---

## Reproducibility & Verification Commands

### 1. Verify Exported Model Integrity & Front-End Parity

Can be executed immediately after installing the environment (uses synthetic deterministic windows when `data/` is absent, or verifies the full dataset index and real 6 s windows when `data/` is present):

```bash
python -m experiments.check_parity --verify-cache
```

### 2. Build a Drop-In `csi-live` ONNX Bundle

Packages `artifacts/models/attention_gru-6s.onnx` and `artifacts/models/normalizer-6s.npz` into `artifacts/live_bundle_attention_gru/` and verifies ONNX Runtime inference:

```bash
python -m experiments.prepare_live_bundles
```

### 3. Reproduce Full Training, LOPO, ONNX Export, & 5-Subject Stream Evaluation

Once the anonymized dataset directory is placed under `data/` (see Dataset Availability below), execute:

```bash
# Run 4-fold LOPO (4 subjects x 5 seeds), full 10-dataset training (4 seeds),
# structured magnitude pruning, ONNX export, numerical parity, and CPU latency benchmark
python -m experiments.run_attention_gru --stage all

# Run 5-subject recorded CSI stream evaluation (300 guided trials) through Rust NativeDetector
python -m experiments.run_attention_gru --stage replay
```

---

## Key References

1. **Lightweight Attention-GRU (adopted as-is):**  
   Kang, H., Kim, J., & Toh, K.-A. (2025). *Lightweight Attention-GRU for Wi-Fi CSI-Based Human Activity Recognition*. Sensors, 25(5), 1547. DOI: `10.3390/s25051547`
2. **PCA-STFT Spectral Front-End (adapted):**  
   Palipana, S., Rojas, D., Agrawal, P., & Pesch, D. (2017). *FallDeFi: Ubiquitous Fall Detection using Commodity Wi-Fi Devices*. Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT), 1(4), 155. DOI: `10.1145/3161183`

---

## Dataset Availability & Privacy Notice

- All participant identities across summary tables, logs, and scripts in this archive are strictly anonymized (`Subject A` to `Subject D` for 4-subject corpus training and LOPO evaluation; `Subject A`, `Subject B`, `Subject C`, `Subject E`, and `Subject F` for 5-subject recorded CSI stream evaluation). Camera and video utilities are excluded.
- The full 120 Hz corpus (`4,165` six-second windows / `25,625` multi-duration windows in `.npy` + `.presence.npy` and `.parquet` metadata) and raw 5-subject CSI stream recordings total several gigabytes and are excluded from this repository.
- Anonymized dataset files are available for academic verification and non-commercial research upon reasonable request to the author or thesis supervisors.

---

## License

Source code, firmware, configurations, and scripts in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Raw participant datasets are not included in this archive and remain governed by non-commercial academic-use terms upon request.
