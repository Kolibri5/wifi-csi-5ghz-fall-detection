# Hasil Implementasi & Evaluasi Lightweight Attention-GRU (Kang, Kim & Toh, 2025)

- **Model Klasifier (As-Is):** Lightweight Attention-GRU (1-layer GRU 128 unit + Self-Attention dimensi 32 + Linear, *pruning* `s = 0,9, k = 0,7` + *fine-tuning*) sesuai Kang, Kim & Toh (2025), *Sensors* 25(5):1547 (`DOI: 10.3390/s25051547`).
- **Praproses & Front-End (Utuh):** 1 TX 4 RX `ESP32-C5` 5 GHz Kanal 44 HE20 @ 120 Hz -> Hampel 0,5 s -> diferensiasi bertanda -> normalisasi *z-score* -> spektrogram PCA 5 komponen + *masked Hann STFT* `[B, 83, 65]` (adaptasi *FallDeFi*, Palipana et al., 2017).
- **Privasi:** Seluruh subjek dianonimkan sebagai `Subjek A` hingga `Subjek F`.

## 1. Evaluasi 4-Fold LOPO (4 Subjek x 5 Seed = 20 Eksekusi)

| Tahap Model | Total / Aktif Params | GFLOPs | Attempt ROC-AUC | Attempt PR-AUC | Action Win AUC | Calibrated Recall (FPR) | Rec @ 10% FPR | Attempt F1 @0,5 | Alarm RA @0,5 (ep/jam) | Empty / Idle @0,5 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sebelum *Pruning* | 86.945 / 86.945 | 0.0144 | 0.9362 ± 0.0393 | 0.9033 ± 0.0564 | 0.9284 | 0.8969 (0.2259) | 0.8204 | 0.8002 | 17.43% (64.3) | 0.00% / 0.00% |
| Setelah *Pruning + Fine-Tuning* | 86.945 / 61173 (29.6% *pruned*) | 0.0144 | **0.9349 ± 0.0393** | 0.9015 ± 0.0558 | 0.9282 | **0.8938** (0.2252) | 0.8118 | 0.8058 | 16.20% (60.2) | 0.00% / 0.00% |

### Rincian LOPO per Subjek (Setelah *Pruning + Fine-Tuning*, 5 Seed)

| Subjek Uji | Attempt ROC-AUC | Attempt PR-AUC | 10-Mov Calibrated Recall (FPR) | Recall @ 10% FPR | Attempt F1 @0,5 | Alarm RA @0,5 (ep/jam) | Empty / Idle @0,5 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Subjek A | 0.9182 ± 0.0109 | 0.8570 | 0.8914 (0.2439) | 0.7176 | 0.7473 | 9.81% (36.0) | 0.00% / 0.00% |
| Subjek B | 0.9365 ± 0.0091 | 0.8992 | 0.8919 (0.2148) | 0.8182 | 0.8256 | 15.70% (64.8) | 0.00% / 0.00% |
| Subjek C | 0.9949 ± 0.0015 | 0.9914 | 0.9983 (0.2302) | 0.9977 | 0.8915 | 20.78% (74.8) | 0.00% / 0.00% |
| Subjek D | 0.8900 ± 0.0073 | 0.8585 | 0.7935 (0.2117) | 0.7136 | 0.7588 | 18.52% (65.2) | 0.00% / 0.00% |

## 2. Pelatihan Penuh 10 Dataset, Ekspor ONNX, Paritas Numerik & Latensi CPU

- **Seed Terpilih (terbaik pada `val_balanced_log_loss`):** `45` (`val_bll = 0.1201`, *Cued Attempt ROC-AUC* = `0.9651`, *Test Window Acc* = `95.59%`, `empty_room` = `0.00%`, `idle` = `0.00%`).
- **Kompleksitas Model:** `86,945` total parameter, **`61,113` parameter aktif** setelah *pruning* (`29.7%` *sparsity*), `0.0144` GFLOPs (`14.35` MFLOPs), ukuran berkas ONNX **`351,238` byte** (`343.0` KB).
- **Hash Integritas:** ONNX SHA-256 `cae24c22c9b2f687287015622c2633cf9370d0111edbc9a34b6a22b50cd09932`, Normalizer SHA-256 `c7c92afe696ba40be3e725ee5e9f76a8c39daa18b8116a6a866d18aeb6a24150`.
- **Paritas Numerik:** Selisih *logit* maksimum PyTorch vs ONNX = **`7.749e-07`**; selisih *logit* ujung-ke-ujung Rust `PcSpectrumFrontEnd` -> ONNX vs PyTorch = **`3.099e-06`**.
- **Latensi Komputasi CPU (300 pemanggilan batch=1, 4 thread):** Rust `PcSpectrumFrontEnd` median `5.312` ms (p90 `6.067` ms) + ONNX CPU median **`0.386` ms** (p90 `0.470` ms) = total **`5.698` ms/hop**.

## 3. Pengujian Integrasi Sistem pada Aliran CSI Rekaman (5 Subjek, 300 Percobaan)

| Kohort | Mode | Recall (95% CI Wilson) | FPR (95% CI Wilson) | Precision | F1-Score | Akurasi | Attempt ROC-AUC | Median Delay |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Returning (N=3: Subjek A, B, C; 180 uji) | `k=4` | 77.8% (56/72) [66.9%; 85.8%] | 1.9% (2/108) [0.5%; 6.5%] | 96.6% | 0.862 | 90.0% | 0.9668 | 4.24 s |
| Unseen (N=2: Subjek E, F; 120 uji) | `k=4` | 72.9% (35/48) [59.0%; 83.4%] | 9.7% (7/72) [4.8%; 18.7%] | 83.3% | 0.778 | 83.3% | 0.9262 | 3.73 s |
| Keseluruhan (N=5; 300 uji) | `k=1` | 90.0% (108/120) [83.3%; 94.2%] | 11.7% (21/180) [7.8%; 17.2%] | 83.7% | 0.867 | 89.0% | 0.9476 | 3.35 s |
| **Keseluruhan (N=5; 300 uji)** | **`k=4`** | **75.8% (91/120)** [67.4%; 82.6%] | **5.0% (9/180)** [2.7%; 9.2%] | **91.0%** | **0.827** | **87.3%** | **0.9476** | **4.05 s** |

### Rincian per Subjek (`k = 4`, 60 Percobaan per Subjek)

| Subjek | Kohort | Ambang Kalibrasi (τ) | Cakupan Stream | Recall (TP/24) | FPR (FP/36) | Precision | F1 | Akurasi | Attempt AUC | Median Delay |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Subjek A | returning | 0.9690 | 97.8% | 79.2% (19/24) | 0.0% (0/36) | 100.0% | 0.884 | 91.7% | 1.0000 | 3.58 s |
| Subjek B | returning | 0.9380 | 75.1% | 66.7% (16/24) | 5.6% (2/36) | 88.9% | 0.762 | 83.3% | 0.8854 | 4.92 s |
| Subjek C | returning | 0.9142 | 89.3% | 87.5% (21/24) | 0.0% (0/36) | 100.0% | 0.933 | 95.0% | 1.0000 | 3.88 s |
| Subjek E | unseen | 0.9264 | 98.2% | 79.2% (19/24) | 16.7% (6/36) | 76.0% | 0.776 | 81.7% | 0.8958 | 3.33 s |
| Subjek F | unseen | 0.9844 | 99.2% | 66.7% (16/24) | 2.8% (1/36) | 94.1% | 0.780 | 85.0% | 0.9560 | 4.29 s |

### Pengaruh Kalibrasi 10 Gerakan dan Debounce `k = 1..6` (300 Percobaan)

| Pengaturan Operasi | Recall | FPR | Precision | F1 | Akurasi |
| --- | :---: | :---: | :---: | :---: | :---: |
| Tanpa kalibrasi (τ = 0,50, k=1) | 98.3% (118/120) | 41.1% (74/180) | 61.5% | - | - |
| Terkalibrasi + `k=1` (0.25 s) | 90.0% (108/120) | 11.7% (21/180) | 83.7% | 0.867 | 89.0% |
| Terkalibrasi + `k=2` (0.50 s) | 86.7% (104/120) | 10.0% (18/180) | 85.2% | 0.860 | 88.7% |
| Terkalibrasi + `k=3` (0.75 s) | 80.0% (96/120) | 5.6% (10/180) | 90.6% | 0.850 | 88.7% |
| Terkalibrasi + `k=4` (1.00 s) | 75.8% (91/120) | 5.0% (9/180) | 91.0% | 0.827 | 87.3% |
| Terkalibrasi + `k=5` (1.25 s) | 71.7% (86/120) | 3.3% (6/180) | 93.5% | 0.811 | 86.7% |
| Terkalibrasi + `k=6` (1.50 s) | 66.7% (80/120) | 2.8% (5/180) | 94.1% | 0.780 | 85.0% |

### Rincian per Aktivitas (300 Percobaan, `k = 1` dan `k = 4`)

| Aktivitas | Label | N | Alarm `k=1` | Alarm `k=4` | Median Peak Score |
| --- | :---: | :---: | :---: | :---: | :---: |
| `sit_to_fall` | fall | 40 | 34/40 (85.0%) | 27/40 (67.5%) | 0.9883 |
| `sit_to_stand` | non_fall | 30 | 0/30 (0.0%) | 0/30 (0.0%) | 0.0671 |
| `sit_to_walk` | non_fall | 30 | 6/30 (20.0%) | 0/30 (0.0%) | 0.4569 |
| `stand_to_fall` | fall | 40 | 39/40 (97.5%) | 35/40 (87.5%) | 0.9906 |
| `stand_to_sit` | non_fall | 30 | 1/30 (3.3%) | 0/30 (0.0%) | 0.1079 |
| `stand_to_walk` | non_fall | 30 | 5/30 (16.7%) | 4/30 (13.3%) | 0.5810 |
| `walk_to_fall` | fall | 40 | 35/40 (87.5%) | 29/40 (72.5%) | 0.9882 |
| `walk_to_sit` | non_fall | 30 | 4/30 (13.3%) | 1/30 (3.3%) | 0.4636 |
| `walk_to_stand` | non_fall | 30 | 5/30 (16.7%) | 4/30 (13.3%) | 0.8613 |

### Rincian Recall berdasarkan Arah Jatuh (`k = 1` dan `k = 4`)

| Arah Jatuh | N | Recall `k=1` | Recall `k=4` |
| --- | :---: | :---: | :---: |
| `back` | 25 | 25/25 (100.0%) | 23/25 (92.0%) |
| `front` | 50 | 46/50 (92.0%) | 40/50 (80.0%) |
| `side` | 45 | 37/45 (82.2%) | 28/45 (62.2%) |

### Telemetri Komputasi Waktu Nyata Rust `NativeDetector` (CPU)

- Total jendela terpublikasi: `17,357` | Jendela ternilai: `15,854` | Jendela *stale*: `1`.
- Waktu praproses *front-end* Rust: median `5.57` ms (p90 `11.25` ms).
- Waktu inferensi ONNX CPU: median **`0.61` ms** (p90 `0.94` ms).
- Total komputasi per langkah 250 ms: median **`6.18` ms** (`2.47%` dari anggaran 250 ms).
