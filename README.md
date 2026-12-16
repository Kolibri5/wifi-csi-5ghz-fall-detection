# Privacy-Preserving Multi-Receiver 5 GHz Wi-Fi CSI Fall Detection on Edge Computing

Official public reproducibility code and anonymized summary artifact archive for the undergraduate thesis:

> **Sistem Deteksi Jatuh Multi-Receiver Berbasis Wi-Fi CSI 5 GHz pada Platform Edge Computing**  
> Fadhlullah Akmal — Department of Informatics Engineering, Faculty of Computer Science, Universitas Brawijaya (2026)

This repository contains the clean firmware, radio configuration, Rust signal-processing engine, Python/PyTorch model definitions, anonymized training/evaluation scripts, exported ONNX models, and anonymized offline/live evaluation summary metrics corresponding to **Appendix B (Lampiran B)** of the thesis.

---

## Key Highlights

- **Privacy-Preserving Sensing:** Contactless fall detection using ambient 5 GHz Wi-Fi Channel State Information (CSI, Channel 44 HE20 @ 120 Hz) without cameras or wearable sensors, executed locally on an edge laptop.
- **Low-Cost Multi-Receiver Hardware (7 MCUs):** 1 `ESP32-C5` transmitter, 4 `ESP32-C5` corner receivers, 1 `ESP32-C6` UART trigger relay, and 1 `XIAO ESP32-C6` USB gateway over a 2.4 GHz Channel 11 ESP-NOW TDMA backhaul.
- **Mask-Aware Spectral Front-End (`pc_spectrum`):** Rust SIMD/AVX2 signal-processing pipeline combining Hampel outlier filtering, signed first-order differentiation, z-score standardization, per-receiver regularized 5-component PCA, and gap-tolerant masked Hann STFT (avoiding artificial interpolation across TDMA band-switching gaps).
- **Model Comparison & Edge Deployment:** Compares four sequential classifiers (`GRU Baseline`, `BiGRU-Attention`, `CRNN-Attention`, and `SE-TCN-Attention`) across five training strategies. `SE-TCN-Attention` + Scenario 5 reaches **0.9696 Attempt ROC-AUC** / **0.9521 Calibrated Recall** on 4-subject LOPO cross-validation (`p < 0.03`, paired Wilcoxon test), **0.9615 ROC-AUC** on nested unseen-participant validation, and **90.8% Recall / 2.2% FPR / 0.936 F1 / 0.9832 ROC-AUC** in live 5-subject room evaluation (`300` trials including `2` unseen subjects) at **~5.7–6.2 ms** total live CPU compute per 250 ms hop.

---

## Repository Structure

```text
.
├── LICENSE                          # MIT License (code & configuration)
├── README.md
├── .gitignore
├── pyproject.toml                   # Python + Rust (setuptools-rust) build definition
├── configs/
│   └── radio.json                   # Fixed 5 GHz HE20 & 2.4 GHz ESP-NOW TDMA parameters
├── firmware/
│   └── radio/                       # ESP-IDF + esp-csi C firmware (TX, RX, relay, gateway)
├── src/
│   ├── fall_detection/              # Core Python package (video/camera utilities excluded)
│   └── native/radio_core/           # Rust signal engine & PyO3 bindings (PcSpectrumFrontEnd)
├── experiments/                     # Clean anonymized thesis experiment & analysis scripts
│   ├── models.py                    # GRU Baseline, BiGRU-Attn, CRNN-Attn, SE-TCN-Attn + PCSpectrumFrontEnd
│   ├── train_eval.py                # LOPO 4x5, ablation S1-S5, Nested Val, anti-confound, ONNX export
│   ├── eval_engine.py               # Offline stream simulation & latency profiling
│   ├── check_parity.py              # PyTorch <-> ONNX <-> Rust numerical parity check
│   ├── analyze_live_5subjects.py    # 5-subject live room evaluation aggregation (300 trials)
│   ├── live_eval.py                 # Real-time ONNX + 10-movement calibration + debounce daemon
│   └── queues/live_test_60.json     # Guided 60-trial test protocol definition
└── artifacts/
    ├── models/                      # Exported full-corpus ONNX models & 6s normalizer
    │   ├── M4_mstcn_attn-6s.onnx
    │   ├── M0_baseline_gru-6s.onnx
    │   └── normalizer-6s.npz
    └── summaries/                   # Anonymized evaluation CSV/JSON outputs (Subjects A–F)
        ├── lopo_results.csv
        ├── ablation_results.csv
        ├── nested_val_results.csv
        ├── confound_checks.json
        ├── dense_live_hop.csv
        ├── per_activity.csv
        ├── full_10ds_results.csv
        ├── full_10ds_manifest.json
        └── live_eval_5subjects_summary.json
```

---

## Environment Setup & Build Instructions

Recommended environment: **Ubuntu 22.04** (or WSL2), **Python 3.12+**, **Rust toolchain** (`rustc >= 1.85` / tested with `1.100`), **PyTorch 2.14 + CUDA / CPU**, and **ONNX Runtime 1.31**.

### 1. Build Rust Signal Engine & Install Python Package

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

Compiling `src/native/radio_core` builds the `fall_detection._radio_native` extension module locally. Precompiled binaries (`.so`) are intentionally excluded from version control.

---

## Reproducibility & Verification Commands

Once the anonymized dataset directory is placed under `data/` (see Dataset Availability below), execute:

```bash
# 1. Verify PyTorch <-> ONNX <-> Rust numerical parity (max logit diff <= 1e-5)
python -m experiments.check_parity --verify-cache

# 2. Run 4-fold LOPO, training-strategy ablations (S1-S5), Nested Validation,
#    anti-confound checks, full 10-dataset training, and ONNX export
python -m experiments.train_eval

# 3. Aggregate verified 5-subject live room evaluation metrics (300 guided trials)
python -m experiments.analyze_live_5subjects
```

---

## Dataset Availability & Privacy Notice

- All participant identities throughout summary tables and scripts in this public archive are strictly anonymized (`Subject A`–`Subject D` for offline training/LOPO evaluation; `Subject A`, `Subject B`, `Subject C`, `Subject E`, and `Subject F` for live room evaluation; camera/video helper utilities have been excluded).
- The full `120hz-signed_difference` corpus (`4,165` six-second windows / `25,625` multi-duration windows in `.npy` + `.presence.npy` and `.parquet` metadata) and raw 5-subject live stream recordings total several gigabytes and are therefore excluded from this repository.
- Anonymized dataset files are available for academic verification and non-commercial research upon reasonable request to the author or thesis supervisors.

---

## License

Source code, firmware, configurations, and scripts in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Raw participant datasets are not included in this archive and remain governed by non-commercial academic-use terms upon request.
