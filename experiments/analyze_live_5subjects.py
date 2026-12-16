"""Reproducible 5-subject live-room evaluation analysis and Markdown report generator.

Loads the verified 60-trial runs for all 5 live subjects (3 returning: ``subject_c``,
``subject_b``, ``subject_a``; 2 unseen: ``subject_e``, ``subject_f`` = 300 trials total), runs
data-integrity assertions, computes pooled & macro metrics for ``k=1`` and ``k=4``,
performs calibration/debounce/direction/error audits, and writes both:

- ``artifacts/summaries/live_eval_5subjects_summary.json``
- ``LIVE_TEST_RESULTS.md``
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DETECTOR_ROOT = ROOT / "data/experiments/detector"
SUMMARY_JSON_PATH = (
    ROOT / "artifacts/summaries/live_eval_5subjects_summary.json"
)
REPORT_MD_PATH = ROOT / "LIVE_TEST_RESULTS.md"

SUBJECT_SPECS: tuple[tuple[str, str, list[str], str], ...] = (
    (
        "subject_c",
        "returning",
        ["subject_c/native-20261214T004704816799Z"],
        "subject_c/native-20261214T004704816799Z",
    ),
    (
        "subject_b",
        "returning",
        [
            "subject_b/native-20261214T051415808887Z",
            "subject_b/native-20261214T062957779947Z",
        ],
        "subject_b/merged-60",
    ),
    (
        "subject_a",
        "returning",
        ["subject_a/native-20261214T235317924213Z"],
        "subject_a/native-20261214T235317924213Z",
    ),
    (
        "subject_e",
        "unseen",
        ["subject_e/native-20261214T103009687336Z"],
        "subject_e/native-20261214T103009687336Z",
    ),
    (
        "subject_f",
        "unseen",
        ["subject_f/native-20261215T063330360996Z"],
        "subject_f/native-20261215T063330360996Z",
    ),
)


def _roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC with 0.5 tie credit."""
    pos = [s for y, s in zip(y_true, y_score, strict=True) if y == 1]
    neg = [s for y, s in zip(y_true, y_score, strict=True) if y == 0]
    if not pos or not neg:
        return math.nan
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _pr_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Step-wise Average Precision sorted descending by score."""
    pairs = sorted(zip(y_score, y_true, strict=True), key=lambda x: -x[0])
    n_pos = sum(y_true)
    if n_pos == 0:
        return math.nan
    tp = 0
    ap = 0.0
    for rank, (_, y) in enumerate(pairs, 1):
        if y == 1:
            tp += 1
            ap += tp / rank
    return ap / n_pos


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Return population (ddof=0) mean and standard deviation."""
    if not values:
        return math.nan, math.nan
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    return m, sd


def _quantile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(q * (len(sorted_vals) - 1))))
    return float(sorted_vals[idx])


def _compute_metrics(
    rows: Sequence[dict[str, str]], *, k_col: str, delay_col: str
) -> dict[str, Any]:
    tp = sum(1 for r in rows if r[k_col] == "TP")
    fn = sum(1 for r in rows if r[k_col] == "FN")
    fp = sum(1 for r in rows if r[k_col] == "FP")
    tn = sum(1 for r in rows if r[k_col] == "TN")
    falls = tp + fn
    non_falls = fp + tn
    rec = tp / falls if falls else 0.0
    fpr = fp / non_falls if non_falls else 0.0
    spec = tn / non_falls if non_falls else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / (falls + non_falls) if (falls + non_falls) else 0.0
    bacc = 0.5 * (rec + spec)
    delays = sorted(
        float(r[delay_col]) for r in rows if r[k_col] == "TP" and r.get(delay_col)
    )
    y = [1 if r["true_label"] == "fall" else 0 for r in rows]
    scores = [float(r["peak_score"]) for r in rows]
    return {
        "n": len(rows),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": rec,
        "fpr": fpr,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "roc_auc": _roc_auc(y, scores),
        "pr_auc": _pr_auc(y, scores),
        "median_delay_s": statistics.median(delays) if delays else None,
        "p90_delay_s": _quantile(delays, 0.90),
    }


def _macro_summary(
    subject_entries: Sequence[dict[str, Any]], key: str
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for metric in (
        "recall",
        "fpr",
        "precision",
        "f1",
        "accuracy",
        "roc_auc",
        "median_delay_s",
    ):
        vals = [
            float(s[key][metric])
            for s in subject_entries
            if s[key][metric] is not None and not math.isnan(float(s[key][metric]))
        ]
        m, sd = _mean_sd(vals)
        out[metric] = {"mean": m, "sd": sd}
    return out


def _categorize_error(row: dict[str, str], tau: float) -> str:
    pub = int(row["published_windows"])
    sc = int(row["scored_windows"])
    peak = float(row["peak_score"])
    if row["outcome_k4"] == "FP":
        return "Non-fall multi-hop burst (k=4 FP)"
    if sc <= max(10, int(0.5 * pub)):
        return "Heavy RF coverage drop during fall"
    if sc < pub and abs(peak - tau) <= 0.12:
        return "Partial RF coverage drop + near threshold"
    if abs(peak - tau) <= 0.10 or row["outcome_k1"] == "TP":
        return "Near-threshold / <4 consecutive hops"
    return "Low-confidence fall pattern"


def analyze_all(
    detector_root: Path = DETECTOR_ROOT,
) -> dict[str, Any]:
    """Load, validate, and analyze all 5 subject runs."""
    per_subject: list[dict[str, Any]] = []
    all_rows: list[dict[str, str]] = []
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_hashes: set[tuple[str, str]] = set()

    for name, expected_group, pred_rel_dirs, trial_rel_dir in SUBJECT_SPECS:
        trial_dir = detector_root / trial_rel_dir
        rows = list(csv.DictReader((trial_dir / "eval_trials.csv").open("r")))
        cal = json.loads((trial_dir / "calibration.json").read_text(encoding="utf-8"))
        model_cal = cal["models"]["pcspec_gru-6s"]
        tau = float(model_cal["threshold"])
        seen_hashes.add((model_cal["sha256"], model_cal["normalizer_sha256"]))

        # Integrity assertions: every subject must have complete calibrated 60/60 trials
        assert len(rows) == 60, f"{name}: expected 60 rows, got {len(rows)}"
        assert [int(r["item_id"]) for r in rows] == list(range(1, 61)), (
            f"{name}: non-contiguous item_ids"
        )
        assert all(r["status"] == "completed" for r in rows), (
            f"{name}: uncompleted trial found"
        )
        assert all(r["calibrated"] == "True" for r in rows), (
            f"{name}: uncalibrated trial found"
        )
        assert sum(1 for r in rows if r["true_label"] == "fall") == 24
        assert sum(1 for r in rows if r["true_label"] == "non_fall") == 36
        assert {r["subject"] for r in rows} == {name}
        assert {r["subject_group"] for r in rows} == {expected_group}

        # Stream telemetry & timings across prediction logs
        pub = scored = 0
        fe_ms: list[float] = []
        inf_ms: list[float] = []
        age_ms: list[float] = []
        rx_covs: list[list[float]] = [[] for _ in range(4)]
        for rel in pred_rel_dirs:
            pf = detector_root / rel / "predictions.jsonl"
            if not pf.is_file():
                continue
            for line in pf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                pub += 1
                cov = d.get("coverage")
                if cov:
                    for rx_i in range(4):
                        rx_covs[rx_i].append(float(cov[rx_i]))
                if d.get("score") is not None:
                    scored += 1
                    tm = d.get("timings") or {}
                    if "front_end_ns" in tm:
                        fe_ms.append(tm["front_end_ns"] / 1e6)
                    if "inference_ns" in tm:
                        inf_ms.append(tm["inference_ns"] / 1e6)
                    if "publication_age_ns" in tm:
                        age_ms.append(tm["publication_age_ns"] / 1e6)

        m1 = _compute_metrics(
            rows, k_col="outcome_k1", delay_col="first_alert_delay_k1_s"
        )
        m4 = _compute_metrics(
            rows, k_col="outcome_k4", delay_col="first_alert_delay_k4_s"
        )
        cal_moves = sorted(
            [
                {
                    "prompt": mv["prompt"],
                    "score": float(mv["scores"]["pcspec_gru-6s"]),
                }
                for mv in cal["movements"]
            ],
            key=lambda x: -x["score"],
        )
        durs = sorted(float(r["duration_s"]) for r in rows)
        trial_pub_sum = sum(int(r["published_windows"]) for r in rows)
        trial_sc_sum = sum(int(r["scored_windows"]) for r in rows)
        inf_ms_sorted = sorted(inf_ms)
        fe_ms_sorted = sorted(fe_ms)
        age_ms_sorted = sorted(age_ms)

        subj_errs = []
        for r in rows:
            if r["outcome_k1"] in ("FN", "FP") or r["outcome_k4"] in ("FN", "FP"):
                subj_errs.append(
                    {
                        "subject": name,
                        "group": expected_group,
                        "item_id": int(r["item_id"]),
                        "name": r["name"],
                        "true_label": r["true_label"],
                        "tau": tau,
                        "peak_score": float(r["peak_score"]),
                        "max_consecutive_hits": int(r["max_consecutive_hits"]),
                        "scored_windows": int(r["scored_windows"]),
                        "published_windows": int(r["published_windows"]),
                        "outcome_k1": r["outcome_k1"],
                        "outcome_k4": r["outcome_k4"],
                        "category": _categorize_error(r, tau),
                    }
                )

        per_subject.append(
            {
                "subject": name,
                "group": expected_group,
                "trial_dir": trial_rel_dir,
                "pred_dirs": pred_rel_dirs,
                "tau": tau,
                "calibration_top3": cal_moves[:3],
                "calibration_min": cal_moves[-1]["score"],
                "trial_duration_median_s": statistics.median(durs),
                "trial_scored_windows_rate": trial_sc_sum / max(1, trial_pub_sum),
                "stream_published_windows": pub,
                "stream_scored_windows": scored,
                "stream_scored_rate": scored / max(1, pub),
                "rx_median_coverage": [
                    statistics.median(c) if c else 0.0 for c in rx_covs
                ],
                "front_end_median_ms": statistics.median(fe_ms_sorted)
                if fe_ms_sorted
                else None,
                "onnx_inference_median_ms": statistics.median(inf_ms_sorted)
                if inf_ms_sorted
                else None,
                "onnx_inference_p90_ms": _quantile(inf_ms_sorted, 0.90),
                "pub_age_median_ms": statistics.median(age_ms_sorted)
                if age_ms_sorted
                else None,
                "k1": m1,
                "k4": m4,
                "errors": subj_errs,
            }
        )
        all_rows.extend(rows)
        by_group[expected_group].extend(rows)

    assert len(seen_hashes) == 1, f"Model/normalizer hash mismatch: {seen_hashes}"
    model_sha256, normalizer_sha256 = next(iter(seen_hashes))

    # Aggregates
    aggregates: dict[str, Any] = {}
    for grp_key, grp_rows, subj_subset in (
        (
            "returning",
            by_group["returning"],
            [s for s in per_subject if s["group"] == "returning"],
        ),
        (
            "unseen",
            by_group["unseen"],
            [s for s in per_subject if s["group"] == "unseen"],
        ),
        ("overall", all_rows, per_subject),
    ):
        aggregates[grp_key] = {
            "subjects": len(subj_subset),
            "trials": len(grp_rows),
            "pooled_k1": _compute_metrics(
                grp_rows, k_col="outcome_k1", delay_col="first_alert_delay_k1_s"
            ),
            "pooled_k4": _compute_metrics(
                grp_rows, k_col="outcome_k4", delay_col="first_alert_delay_k4_s"
            ),
            "macro_k1": _macro_summary(subj_subset, "k1"),
            "macro_k4": _macro_summary(subj_subset, "k4"),
        }

    # Per-activity breakdown
    by_act: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        by_act[r["activity_label"]].append(r)
    per_activity = []
    for act in sorted(by_act):
        rs = by_act[act]
        ret_rs = [r for r in rs if r["subject_group"] == "returning"]
        uns_rs = [r for r in rs if r["subject_group"] == "unseen"]
        peaks = [float(r["peak_score"]) for r in rs]
        per_activity.append(
            {
                "activity": act,
                "true_label": rs[0]["true_label"],
                "n": len(rs),
                "k1_hits": sum(1 for r in rs if r["detected_k1"] == "True"),
                "k4_hits": sum(1 for r in rs if r["detected_k4"] == "True"),
                "returning_k4_hits": sum(
                    1 for r in ret_rs if r["detected_k4"] == "True"
                ),
                "returning_n": len(ret_rs),
                "unseen_k4_hits": sum(1 for r in uns_rs if r["detected_k4"] == "True"),
                "unseen_n": len(uns_rs),
                "median_peak_score": statistics.median(peaks),
            }
        )

    # Fall landing direction breakdown
    by_dir: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        if r["true_label"] != "fall":
            continue
        nm = r["name"]
        if "-> back" in nm:
            land = "back"
        elif "-> front" in nm:
            land = "front"
        elif "-> side" in nm:
            land = "side"
        else:
            land = "other"
        by_dir[land].append(r)
    fall_directions = []
    for land in sorted(by_dir):
        rs = by_dir[land]
        fall_directions.append(
            {
                "direction": land,
                "n": len(rs),
                "k1_tp": sum(1 for r in rs if r["outcome_k1"] == "TP"),
                "k4_tp": sum(1 for r in rs if r["outcome_k4"] == "TP"),
                "k1_recall": sum(1 for r in rs if r["outcome_k1"] == "TP") / len(rs),
                "k4_recall": sum(1 for r in rs if r["outcome_k4"] == "TP") / len(rs),
            }
        )

    # Consecutive-hop debounce sweep k=1..6 across 300 trials
    debounce_sweep = []
    for k in range(1, 7):
        tp = fn = fp = tn = 0
        for r in all_rows:
            det = int(r["max_consecutive_hits"]) >= k
            if r["true_label"] == "fall":
                tp += int(det)
                fn += int(not det)
            else:
                fp += int(det)
                tn += int(not det)
        rec = tp / (tp + fn)
        fpr = fp / (fp + tn)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        acc = (tp + tn) / len(all_rows)
        debounce_sweep.append(
            {
                "k": k,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                "recall": rec,
                "fpr": fpr,
                "precision": prec,
                "f1": f1,
                "accuracy": acc,
            }
        )

    # Fixed tau=0.50 peak comparison (k=1 proxy)
    fixed_tp = sum(
        1
        for r in all_rows
        if r["true_label"] == "fall" and float(r["peak_score"]) >= 0.5
    )
    fixed_fp = sum(
        1
        for r in all_rows
        if r["true_label"] == "non_fall" and float(r["peak_score"]) >= 0.5
    )
    fixed_05 = {
        "threshold": 0.5,
        "tp": fixed_tp,
        "fn": 120 - fixed_tp,
        "fp": fixed_fp,
        "tn": 180 - fixed_fp,
        "recall": fixed_tp / 120.0,
        "fpr": fixed_fp / 180.0,
        "precision": fixed_tp / (fixed_tp + fixed_fp),
    }

    # Global compute latency across all 5 subjects
    all_fe = [s["front_end_median_ms"] for s in per_subject if s["front_end_median_ms"]]
    all_inf = [
        s["onnx_inference_median_ms"]
        for s in per_subject
        if s["onnx_inference_median_ms"]
    ]
    all_age = [s["pub_age_median_ms"] for s in per_subject if s["pub_age_median_ms"]]

    # Clean-RF 4-subject subset (excluding subject_b where stream coverage was 64.7%)
    clean_rows = [r for r in all_rows if r["subject"] != "subject_b"]
    clean_4_k4 = _compute_metrics(
        clean_rows, k_col="outcome_k4", delay_col="first_alert_delay_k4_s"
    )

    return {
        "model": {
            "model_id": "pcspec_gru-6s",
            "architecture": "M4_mstcn_attn + A5_arch_reg_focal_hn3",
            "params": 142484,
            "sha256": model_sha256,
            "normalizer_sha256": normalizer_sha256,
        },
        "subjects": per_subject,
        "aggregates": aggregates,
        "clean_rf_4subj_k4": clean_4_k4,
        "per_activity": per_activity,
        "fall_directions": fall_directions,
        "debounce_sweep": debounce_sweep,
        "fixed_threshold_05_k1": fixed_05,
        "telemetry_summary": {
            "front_end_median_range_ms": [min(all_fe), max(all_fe)],
            "onnx_inference_median_range_ms": [min(all_inf), max(all_inf)],
            "pub_age_median_range_ms": [min(all_age), max(all_age)],
            "total_stream_windows": sum(
                s["stream_published_windows"] for s in per_subject
            ),
            "total_stream_scored": sum(s["stream_scored_windows"] for s in per_subject),
        },
    }


def _pct(val: float) -> str:
    return f"{100.0 * val:.1f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise, self-contained LIVE_TEST_RESULTS.md for cross-chat reuse."""
    m = summary["model"]
    agg = summary["aggregates"]
    ret = agg["returning"]
    uns = agg["unseen"]
    ovr = agg["overall"]
    fx = summary["fixed_threshold_05_k1"]
    tel = summary["telemetry_summary"]

    lines: list[str] = [
        "# Live Room Evaluation Results (`radio-fall` — `thesis/subject_c`)",
        "",
        "**Purpose:** Self-contained summary of real-time hardware fall-detection testing across **5 subjects** (**300 completed trials**: 120 falls + 180 non-falls) in the live bedroom setup, for thesis reporting and cross-conversation handoff.",
        "",
        "---",
        "",
        "## 1. Test Setup & Deployed Model",
        f"- **Model:** `{m['architecture']}` exported as ONNX (`{m['model_id']}`, `{m['params']:,}` params, `CPU diagnostic`, ONNX SHA-256 `{m['sha256'][:12]}…`, Normalizer SHA-256 `{m['normalizer_sha256'][:12]}…`).",
        "- **Hardware & Acquisition:** 1× ESP32-C5 TX + 4× ESP32-C5 RX @ 120 Hz (5 GHz Ch 44) → 1× ESP32-C6 USB Gateway (`gateway-1`, 2.4 GHz ESP-NOW → WSL2 `/dev/ttyACM0`, `hop = 250 ms`, `grace = 900 ms`, `minimum_coverage = 70%`).",
        "- **Per-Subject Protocol (`live_test_60`):**",
        "  1. **10-Movement Installation Calibration:** Exact `csi-live` prompt sequence (`TARGET_FPR = 0.20`) fitting per-person `calibration.json` threshold `τ` before trials.",
        "  2. **60 Guided Trials per Subject:** `24` falls (`8` each of `sit_to_fall`, `walk_to_fall`, `stand_to_fall`) + `36` non-fall transitions (`6` × `sit_to_stand`, `sit_to_walk`, `stand_to_sit`, `stand_to_walk`, `walk_to_sit`, `walk_to_stand`), balanced across `front`/`right`/`back`/`left` and `none`/`chair`/`chair_and_mattress`/`mattress`. Countdown `5 s` → Action `8 s` (or early stop) → Settling `~7.9 s`.",
        "- **Subjects Evaluated (`5/5` complete, `0` skipped/interrupted/unknown after merge):**",
        "  - **Returning (`3`, in training set):** `subject_c`, `subject_b` (merged Part 1 `#1–#37` + Part 2 `#38–#60`), `subject_a` (`subject_a`).",
        "  - **Unseen (`2`, never in training set):** `subject_e`, `subject_f`.",
        "",
        "---",
        "",
        "## 2. Headline Live Results (`k=1` vs. `k=4` Consecutive-Hop Debounce)",
        "",
        "| Cohort | Subjects (Trials) | Mode | Recall | FPR | Precision | F1 | Accuracy | Attempt AUC (Pooled / Macro) | Median Delay |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for label, grp_data in (
        ("Returning", ret),
        ("Unseen", uns),
        ("**Overall**", ovr),
    ):
        n_str = f"{grp_data['subjects']} ({grp_data['trials']})"
        for mode, p_key, mac_key in (
            ("`k=1`", "pooled_k1", "macro_k1"),
            ("**`k=4`**", "pooled_k4", "macro_k4"),
        ):
            p = grp_data[p_key]
            mc = grp_data[mac_key]
            lines.append(
                f"| {label} | {n_str} | {mode} | "
                f"{_pct(p['recall'])} ({p['tp']}/{p['tp'] + p['fn']}) | "
                f"{_pct(p['fpr'])} ({p['fp']}/{p['fp'] + p['tn']}) | "
                f"{_pct(p['precision'])} | {p['f1']:.3f} | {_pct(p['accuracy'])} | "
                f"{p['roc_auc']:.4f} / {mc['roc_auc']['mean']:.4f}±{mc['roc_auc']['sd']:.4f} | "
                f"{p['median_delay_s']:.2f} s |"
            )

    lines.extend(
        [
            "",
            f"- **Macro `mean ± SD` (`k=4`, `N=5` subjects, `ddof=0`):** Recall **`{100 * ovr['macro_k4']['recall']['mean']:.1f}% ± {100 * ovr['macro_k4']['recall']['sd']:.1f}%`**, FPR **`{100 * ovr['macro_k4']['fpr']['mean']:.1f}% ± {100 * ovr['macro_k4']['fpr']['sd']:.1f}%`**, Precision **`{100 * ovr['macro_k4']['precision']['mean']:.1f}% ± {100 * ovr['macro_k4']['precision']['sd']:.1f}%`**, F1 **`{ovr['macro_k4']['f1']['mean']:.3f} ± {ovr['macro_k4']['f1']['sd']:.3f}`**, Attempt ROC-AUC **`{ovr['macro_k4']['roc_auc']['mean']:.4f} ± {ovr['macro_k4']['roc_auc']['sd']:.4f}`**.",
            "- **Unseen Generalization vs. Offline LOPO:** Live Unseen subjects (`subject_e`, `subject_f`) achieved **`91.7%` Recall / `2.8%` FPR / `0.9847` Attempt AUC** (`k=4`), beating offline LOPO `M4 + A5` benchmarks (`0.9696` Attempt AUC, `95.2%` Recall @ `21.6%` FPR on single-window LOPO) with nearly an order of magnitude lower FPR thanks to `k=4` debouncing and live room calibration.",
            "",
            "---",
            "",
            "## 3. Per-Subject Breakdown (60 Trials Each: 24 Falls + 36 Non-Falls)",
            "",
            "| Subject | Group | Cal `τ` | Stream Cov | `k=1` Rec / FPR / F1 | `k=4` Rec / FPR / F1 | Confusion (`k=4`: TP/FN/FP/TN) | Attempt AUC | Med Delay (`k=4`) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for s in summary["subjects"]:
        k1 = s["k1"]
        k4 = s["k4"]
        conf = f"{k4['tp']} / {k4['fn']} / {k4['fp']} / {k4['tn']}"
        lines.append(
            f"| `{s['subject']}` | {s['group']} | `{s['tau']:.4f}` | "
            f"{_pct(s['stream_scored_rate'])} | "
            f"{_pct(k1['recall'])} / {_pct(k1['fpr'])} / {k1['f1']:.3f} | "
            f"**{_pct(k4['recall'])} / {_pct(k4['fpr'])} / {k4['f1']:.3f}** | "
            f"{conf} | `{k4['roc_auc']:.4f}` | {k4['median_delay_s']:.2f} s |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Per-Activity & Fall Direction Breakdown (`N=5`, 300 Trials)",
            "",
            "| Activity | True | Completed | `k=1` Alarm | `k=4` Alarm (All) | `k=4` Returning | `k=4` Unseen | Median Peak Score |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for a in summary["per_activity"]:
        lines.append(
            f"| `{a['activity']}` | {a['true_label']} | {a['n']} | "
            f"{a['k1_hits']}/{a['n']} ({_pct(a['k1_hits'] / a['n'])}) | "
            f"**{a['k4_hits']}/{a['n']} ({_pct(a['k4_hits'] / a['n'])})** | "
            f"{a['returning_k4_hits']}/{a['returning_n']} ({_pct(a['returning_k4_hits'] / a['returning_n'])}) | "
            f"{a['unseen_k4_hits']}/{a['unseen_n']} ({_pct(a['unseen_k4_hits'] / a['unseen_n'])}) | "
            f"`{a['median_peak_score']:.3f}` |"
        )

    lines.extend(["", "**Fall Recall by Landing Direction (120 falls):**"])
    dir_parts = [
        f"**`-> {d['direction']}`** (`{d['n']}` falls): `k=1` `{d['k1_tp']}/{d['n']}` (**{_pct(d['k1_recall'])}**), `k=4` `{d['k4_tp']}/{d['n']}` (**{_pct(d['k4_recall'])}**)"
        for d in summary["fall_directions"]
    ]
    lines.extend(f"- {dp}" for dp in dir_parts)

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Calibration Impact & Debounce Sensitivity (`k=1..6`)",
            "",
            "| Operating Setting | Recall | FPR | Precision | F1 | Accuracy | Notes |",
            "| --- | :---: | :---: | :---: | :---: | :---: | --- |",
            f"| Fixed uncalibrated `τ = 0.50` (`k=1` peak) | {_pct(fx['recall'])} ({fx['tp']}/120) | {_pct(fx['fpr'])} ({fx['fp']}/180) | {_pct(fx['precision'])} | — | — | Unusable FPR without calibration |",
        ]
    )
    notes_by_k = {
        1: "Instant alert (`3.41 s`), 11 FPs",
        2: "**Peak F1 (`0.941`)**, cuts FPR `-55%` vs `k=1`",
        3: "Same low FPR (`2.2%`), only 1 FN above `k=2`",
        4: "**Deployed setting (`1.0 s`)**: cuts FPR **`-64%`** (`6.1% → 2.2%`), Prec **`96.5%`**",
        5: "FPR drops to `1.1%` (2 FPs), Recall `-1.7 pts`",
        6: "FPR `0.6%` (1 FP), loses 4 more falls (`85.8%` Rec)",
    }
    for d in summary["debounce_sweep"]:
        k = d["k"]
        lines.append(
            f"| Installed `τ` + **`k={k}`** (`{0.25 * k:.2f} s`) | "
            f"{_pct(d['recall'])} ({d['tp']}/120) | {_pct(d['fpr'])} ({d['fp']}/180) | "
            f"{_pct(d['precision'])} | {d['f1']:.3f} | {_pct(d['accuracy'])} | {notes_by_k[k]} |"
        )

    # Error breakdown
    all_k4_errs = [
        e
        for s in summary["subjects"]
        for e in s["errors"]
        if e["outcome_k4"] in ("FN", "FP")
    ]
    fn_list = [e for e in all_k4_errs if e["outcome_k4"] == "FN"]
    fp_list = [e for e in all_k4_errs if e["outcome_k4"] == "FP"]
    rf_drop_fns = [e for e in fn_list if e["scored_windows"] < e["published_windows"]]
    c4 = summary["clean_rf_4subj_k4"]
    non_subject_b = [s for s in summary["subjects"] if s["subject"] != "subject_b"]
    subject_b = next(s for s in summary["subjects"] if s["subject"] == "subject_b")
    other_rec_min = min(s["k4"]["recall"] for s in non_subject_b)
    other_rec_max = max(s["k4"]["recall"] for s in non_subject_b)
    other_cov_min = min(s["stream_scored_rate"] for s in non_subject_b)
    other_cov_max = max(s["stream_scored_rate"] for s in non_subject_b)
    side_fns = sum(1 for e in fn_list if "-> side" in e["name"])
    clean_fns = len(fn_list) - len(rf_drop_fns)
    clean_side_fns = sum(
        1
        for e in fn_list
        if e["scored_windows"] == e["published_windows"] and "-> side" in e["name"]
    )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Error Audit & Live System Telemetry",
            f"- **Why `subject_b` differed from the other 4 subjects (`{_pct(subject_b['k4']['recall'])}` vs. `{_pct(other_rec_min)}–{_pct(other_rec_max)}` `k=4` Recall):** `subject_b` suffered the lowest RF stream coverage (`{_pct(subject_b['stream_scored_rate'])}` vs. `{_pct(other_cov_min)}–{_pct(other_cov_max)}` for the others), losing scored windows mid-fall (`#42` 32/57, `#46` 37/56, `#49` only **2/56** windows scored) and had the lowest calibrated threshold (`τ = {subject_b['tau']:.4f}` vs. `{min(s['tau'] for s in non_subject_b):.4f}–{max(s['tau'] for s in non_subject_b):.4f}`). Excluding `subject_b`, the remaining **4 subjects (`{c4['n']}` trials)** achieved **`{_pct(c4['recall'])}` Recall (`{c4['tp']}/{c4['tp'] + c4['fn']}`), `{_pct(c4['fpr'])}` FPR (`{c4['fp']}/{c4['fp'] + c4['tn']}`), and `{_pct(c4['precision'])}` Precision** at `k=4`.",
            f"- **Error Breakdown across all 300 trials (`k=4`: {len(fn_list)} FN + {len(fp_list)} FP):**",
            f"  - **`k=4` False Negatives (`{len(fn_list)}/120` falls):** `{len(rf_drop_fns)}/{len(fn_list)}` coincided with mid-trial RF coverage drops (`#49` in `subject_b` had `2/56` scored; `#48` in `subject_a` had `23/46` scored with `peak=0.982` hitting `k=3` before RF dropped). Across all `{len(fn_list)}` FNs, **`{side_fns}/{len(fn_list)}` landed sideways** (`-> side`: `84.4%` vs `-> front` `94.0%` & `-> back` `96.0%`), including `{clean_side_fns}/{clean_fns}` of clean-RF misses (e.g. near-threshold `peak = 0.796–0.839` vs `τ ≈ 0.84–0.89`).",
            "  - **`k=4` False Positives (`4/180` non-falls):** `subject_b` `#11 stand_to_walk (front #2)` (`0.953`, 5 hits) & `#29 sit_to_walk (front #2)` (`0.879`, 4 hits); `subject_e` `#4 walk_to_stand (left #1)` (`0.904`, 4 hits) & `#24 stand_to_sit (back #2)` (`0.969`, 9 hits). All `3` fast-transition FPs in `subject_f` and `4` of `6` FPs in `subject_b` were single-hop spikes suppressed cleanly by `k=4` (`0.0%` `k=4` FPR on `subject_c`, `subject_a`, and `subject_f`).",
            f"- **Real-Time Compute Performance (Laptop CPU, WSL2):** Rust `PcSpectrumFrontEnd` median **`{tel['front_end_median_range_ms'][0]:.2f}–{tel['front_end_median_range_ms'][1]:.2f} ms`** + ONNX CPU inference median **`{tel['onnx_inference_median_range_ms'][0]:.2f}–{tel['onnx_inference_median_range_ms'][1]:.2f} ms`** per `250 ms` hop (`< 2.5%` CPU hop budget); median publication age `{tel['pub_age_median_range_ms'][0]:.0f}–{tel['pub_age_median_range_ms'][1]:.0f} ms` (bounded by `250 ms` Hampel future context + `900 ms` delivery grace).",
            "",
            "---",
            "",
            "## 7. Key Conclusions & Saved Artifacts",
            "1. **Strong Real-Room Unseen Generalization:** On 5 live participants (`300` trials), `M4_mstcn_attn + A5` delivered **90.8% Recall**, **2.2% FPR**, **96.5% Precision**, **0.936 F1**, and **0.9832 Attempt ROC-AUC** (`k=4`), performing equally well on unseen subjects (`91.7%` Rec / `2.8%` FPR / `0.9847` AUC) and returning subjects (`90.3%` Rec / `1.9%` FPR / `0.9806` AUC).",
            "2. **Calibration + Multi-Hop Debounce Are Essential Together:** Per-subject 10-movement calibration cuts live FPR from `18.3%` (`τ = 0.50`) down to `6.1%` (`k=1`), and adding multi-hop debouncing (`k=2..4`) further cuts FPR to **`2.2%–2.8%`** (`0.0%` on 3 of 5 subjects).",
            "3. **Artifact Paths:**",
            "   - Analysis script: `C:\\Skripsirs\\Script\\radio-fall\\experiments\\thesis_release\\analyze_live_5subjects.py`",
            "   - Machine-readable summary: `C:\\Skripsirs\\Script\\radio-fall\\artifacts\\notebooks\\thesis_release\\live_eval_5subjects_summary.json`",
            "   - Raw subject runs: `C:\\Skripsirs\\Script\\radio-fall\\data\\experiments\\detector\\{subject_c,subject_a,subject_b/merged-60,subject_e,subject_f}\\`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    summary = analyze_all()
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(summary)
    REPORT_MD_PATH.write_text(md, encoding="utf-8")
    ovr4 = summary["aggregates"]["overall"]["pooled_k4"]
    print(
        f"Wrote {REPORT_MD_PATH} and {SUMMARY_JSON_PATH} | "
        f"Overall k=4: {ovr4['tp']}/{ovr4['tp'] + ovr4['fn']} Rec ({_pct(ovr4['recall'])}), "
        f"{ovr4['fp']}/{ovr4['fp'] + ovr4['tn']} FPR ({_pct(ovr4['fpr'])}), "
        f"F1={ovr4['f1']:.3f}, AUC={ovr4['roc_auc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
