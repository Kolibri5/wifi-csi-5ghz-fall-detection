"""Post-test live evaluation summary & apples-to-apples M0 replay comparator.

Reads ``eval_trials.csv``, ``predictions.jsonl``, ``calibration.json``, and
``freeroam_events.csv`` from a live ``live_eval`` run directory and prints a
concise thesis-ready summary. Optionally aligns a headless ``M0`` replay of
the exact same gateway recording (shifting segment timestamps onto the replay
timeline and refitting M0's 10-movement calibration on the same intervals).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.eval_engine import (
    EPISODE_MERGE_GAP_NS,
    TRIAL_CSV_FIELDS,
    _atomic_write_csv,
    _atomic_write_text,
    _classify_outcome,
    _compute_run_stats,
)
from fall_detection.apps.live.calibration import (
    TARGET_FALSE_POSITIVE_RATE,
    install_threshold,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summarize_trials(rows: list[dict[str, str]]) -> dict[str, Any]:
    completed = [r for r in rows if r["status"] == "completed"]
    out: dict[str, Any] = {
        "total": len(rows),
        "completed": len(completed),
        "unknown": sum(1 for r in rows if r["status"] == "unknown"),
        "skipped": sum(1 for r in rows if r["status"] == "skipped"),
        "interrupted": sum(1 for r in rows if r["status"] == "interrupted"),
    }
    for k_name, out_col, delay_col in (
        ("k1", "outcome_k1", "first_alert_delay_k1_s"),
        ("k4", "outcome_k4", "first_alert_delay_k4_s"),
    ):
        tp = sum(1 for r in completed if r[out_col] == "TP")
        fn = sum(1 for r in completed if r[out_col] == "FN")
        fp = sum(1 for r in completed if r[out_col] == "FP")
        tn = sum(1 for r in completed if r[out_col] == "TN")
        falls = tp + fn
        non_falls = fp + tn
        rec = tp / falls if falls else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        fpr = fp / non_falls if non_falls else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        delays = [
            float(r[delay_col])
            for r in completed
            if r[out_col] == "TP" and r.get(delay_col)
        ]
        out[k_name] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "recall": rec,
            "precision": prec,
            "fpr": fpr,
            "f1": f1,
            "median_delay_s": statistics.median(delays) if delays else None,
        }
    return out


def _coverage_summary(preds: list[dict[str, Any]], model_id: str) -> dict[str, Any]:
    rows = [r for r in preds if r.get("model_id") == model_id]
    if not rows:
        return {"published": 0, "scored": 0, "scored_rate": 0.0}
    scored = sum(1 for r in rows if r.get("score") is not None)
    return {
        "published": len(rows),
        "scored": scored,
        "scored_rate": scored / len(rows),
    }


def _reconstruct_replay_trials(
    live_trials: list[dict[str, str]],
    live_preds: list[dict[str, Any]],
    replay_preds: list[dict[str, Any]],
    live_cal_path: Path,
    debounce_hops: int,
) -> tuple[float, bool, list[dict[str, str]]]:
    live_by_gen: dict[int, int] = {}
    for row in live_preds:
        g = int(row["generation"])
        s = int(row["start_ns"])
        if g not in live_by_gen or s < live_by_gen[g]:
            live_by_gen[g] = s
    rep_by_gen: dict[int, int] = {}
    for row in replay_preds:
        g = int(row["generation"])
        s = int(row["start_ns"])
        if g not in rep_by_gen or s < rep_by_gen[g]:
            rep_by_gen[g] = s

    # Determine shift relative to generation 1 (or matching generation)
    def shift_interval(gen: int, t0: int, t1: int) -> tuple[int, int]:
        if gen in live_by_gen and gen in rep_by_gen:
            delta = rep_by_gen[gen] - live_by_gen[gen]
            return t0 + delta, t1 + delta
        if live_by_gen and rep_by_gen:
            g0 = min(live_by_gen)
            g1 = min(rep_by_gen)
            delta = rep_by_gen[g1] - live_by_gen[g0]
            return t0 + delta, t1 + delta
        return t0, t1

    threshold = 0.5
    calibrated = False
    if live_cal_path.is_file():
        cal = json.loads(live_cal_path.read_text(encoding="utf-8"))
        movements = cal.get("movements", [])
        if movements:
            cal_scores = []
            for mv in movements:
                b, e = shift_interval(1, int(mv["begin_ns"]), int(mv["end_ns"]))
                present = [
                    float(r["score"])
                    for r in replay_preds
                    if r.get("score") is not None
                    and int(r["start_ns"]) < e
                    and int(r["end_ns"]) > b
                ]
                if present:
                    cal_scores.append(max(present))
            if len(cal_scores) >= 10:
                threshold = install_threshold(cal_scores, TARGET_FALSE_POSITIVE_RATE)
                calibrated = True

    out_rows: list[dict[str, str]] = []
    for row in live_trials:
        if row["status"] != "completed":
            out_rows.append(dict(row))
            continue
        gen = int(row["generation"])
        b, e = shift_interval(gen, int(row["begin_ns"]), int(row["end_ns"]))
        matching = [
            r for r in replay_preds if int(r["start_ns"]) < e and int(r["end_ns"]) > b
        ]
        pub, sc, peak, _, _, det1, det4, d1, d4 = _compute_run_stats(
            matching, threshold, debounce_hops, b
        )
        true_fall = row["true_label"] == "fall"
        copied = dict(row)
        copied["status"] = "completed" if sc > 0 else "unknown"
        copied["threshold"] = f"{threshold:.6f}"
        copied["calibrated"] = str(calibrated)
        copied["published_windows"] = str(pub)
        copied["scored_windows"] = str(sc)
        copied["peak_score"] = "" if peak is None else f"{peak:.6f}"
        copied["detected_k1"] = "" if det1 is None else str(det1)
        copied["detected_k4"] = "" if det4 is None else str(det4)
        copied["first_alert_delay_k1_s"] = "" if d1 is None else f"{d1:.3f}"
        copied["first_alert_delay_k4_s"] = "" if d4 is None else f"{d4:.3f}"
        copied["outcome_k1"] = _classify_outcome(true_fall, det1)
        copied["outcome_k4"] = _classify_outcome(true_fall, det4)
        out_rows.append(copied)
    return threshold, calibrated, out_rows


def _count_freeroam_episodes(
    preds: list[dict[str, Any]],
    threshold: float,
    start_ns: int,
    stop_ns: int,
    debounce_hops: int,
) -> dict[str, Any]:
    rows = sorted(
        (r for r in preds if start_ns <= int(r["end_ns"]) <= stop_ns),
        key=lambda r: int(r["end_ns"]),
    )
    streak = 0
    last_k1: int | None = None
    last_k4: int | None = None
    ep1 = 0
    ep4 = 0
    last_gen: int | None = None
    for r in rows:
        gen = int(r["generation"])
        if last_gen is not None and gen != last_gen:
            streak = 0
        last_gen = gen
        sc = r.get("score")
        end_t = int(r["end_ns"])
        if sc is not None and float(sc) >= threshold:
            streak += 1
            if last_k1 is None or end_t - last_k1 >= EPISODE_MERGE_GAP_NS:
                ep1 += 1
            last_k1 = end_t
            if streak >= debounce_hops:
                if last_k4 is None or end_t - last_k4 >= EPISODE_MERGE_GAP_NS:
                    ep4 += 1
                last_k4 = end_t
        else:
            streak = 0
    hours = max(1e-6, (stop_ns - start_ns) / 3.6e12)
    return {
        "duration_min": (stop_ns - start_ns) / 60e9,
        "ep_k1": ep1,
        "ep_k4": ep4,
        "ep_hr_k1": ep1 / hours,
        "ep_hr_k4": ep4 / hours,
    }


def _print_summary(
    title: str, summary: dict[str, Any], rows: list[dict[str, str]]
) -> None:
    print(f"## {title}")
    print(
        f"- Completed trials: `{summary['completed']}/{summary['total']}` "
        f"(unknown={summary['unknown']}, skipped={summary['skipped']}, interrupted={summary['interrupted']})"
    )
    for k_name in ("k1", "k4"):
        s = summary[k_name]
        delay_str = (
            "—" if s["median_delay_s"] is None else f"{s['median_delay_s']:.2f}s"
        )
        print(
            f"- **{k_name}**: TP={s['tp']} FN={s['fn']} FP={s['fp']} TN={s['tn']} | "
            f"Recall={100 * s['recall']:.1f}% | FPR={100 * s['fpr']:.1f}% | "
            f"Precision={100 * s['precision']:.1f}% | F1={s['f1']:.3f} | "
            f"Median delay={delay_str}"
        )

    by_act: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "completed":
            by_act[r["activity_label"]].append(r)
    if by_act:
        print("\n| Activity | True | Completed | Alarm @ k=1 | Alarm @ k=4 |")
        print("| --- | :---: | ---: | :---: | :---: |")
        for act in sorted(by_act):
            grp = by_act[act]
            n = len(grp)
            k1_hits = sum(1 for r in grp if r["detected_k1"] == "True")
            k4_hits = sum(1 for r in grp if r["detected_k4"] == "True")
            print(
                f"| `{act}` | {grp[0]['true_label']} | {n} | "
                f"{k1_hits}/{n} ({100 * k1_hits / n:.0f}%) | {k4_hits}/{n} ({100 * k4_hits / n:.0f}%) |"
            )


def merge_eval_runs(run_dirs: Sequence[Path], out_dir: Path) -> dict[str, Any]:
    """Merge split ``eval_trials.csv`` runs without touching source directories."""
    by_id: dict[int, dict[str, str]] = {}
    for run_dir in run_dirs:
        for row in _read_csv(run_dir / "eval_trials.csv"):
            item_id = int(row["item_id"])
            tagged = {col: row.get(col, "") for col in TRIAL_CSV_FIELDS}
            tagged["source_run"] = run_dir.name
            existing = by_id.get(item_id)
            if (
                existing is None
                or row.get("status") == "completed"
                or existing.get("status") != "completed"
            ):
                by_id[item_id] = tagged

    if not by_id:
        raise ValueError(
            "No eval_trials.csv rows found across the provided --merge-runs"
        )

    merged_rows = [by_id[k] for k in sorted(by_id)]
    summary = _summarize_trials(merged_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = (*TRIAL_CSV_FIELDS, "source_run")
    _atomic_write_csv(out_dir / "eval_trials.csv", fields, merged_rows)
    _atomic_write_text(
        out_dir / "eval_trials.json",
        json.dumps(
            {
                "source_runs": [d.name for d in run_dirs],
                "summary": summary,
                "trials": merged_rows,
            },
            indent=2,
        )
        + "\n",
    )

    subj_meta: dict[str, Any] = {}
    for run_dir in run_dirs:
        s_file = run_dir / "subject.json"
        if s_file.is_file():
            subj_meta = json.loads(s_file.read_text(encoding="utf-8"))
            break
    subject = str(subj_meta.get("subject") or merged_rows[0].get("subject", ""))
    subject_group = str(
        subj_meta.get("subject_group")
        or merged_rows[0].get("subject_group")
        or "unseen"
    )
    _atomic_write_text(
        out_dir / "subject.json",
        json.dumps(
            {
                "subject": subject,
                "subject_group": subject_group,
                "merged_from": [d.name for d in run_dirs],
            },
            indent=2,
        )
        + "\n",
    )

    for run_dir in run_dirs:
        cal_file = run_dir / "calibration.json"
        if cal_file.is_file():
            _atomic_write_text(
                out_dir / "calibration.json", cal_file.read_text(encoding="utf-8")
            )
            break

    model_id = merged_rows[0].get("model_id") or "pcspec_gru-6s"
    published = 0
    scored = 0
    for run_dir in run_dirs:
        preds = _read_jsonl(run_dir / "predictions.jsonl")
        if preds:
            model_id = str(preds[0]["model_id"])
            cov = _coverage_summary(preds, model_id)
            published += cov["published"]
            scored += cov["scored"]
    agg_cov = {
        "published": published,
        "scored": scored,
        "scored_rate": (scored / published) if published else 0.0,
    }
    return {
        "rows": merged_rows,
        "summary": summary,
        "coverage": agg_cov,
        "source_runs": [d.name for d in run_dirs],
        "model_id": model_id,
        "subject": subject,
        "subject_group": subject_group,
    }


def main() -> int:
    """Summarize live evaluation outputs, merge split runs, or compare M0 replay."""
    parser = argparse.ArgumentParser(description="Summarize a live_eval run directory.")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--merge-runs",
        nargs="+",
        type=Path,
        help="merge split eval_trials.csv run directories into --out-dir",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="output directory for --merge-runs",
    )
    parser.add_argument(
        "--compare-replay",
        type=Path,
        help="optional M0 replay detector directory (native-*) from the same gateway recording",
    )
    parser.add_argument("--debounce-hops", type=int, default=4)
    args = parser.parse_args()

    if args.merge_runs:
        if args.out_dir is None:
            parser.error("--out-dir is required when using --merge-runs")
        merged = merge_eval_runs(args.merge_runs, args.out_dir)
        subj_line = (
            f"- Subject: **{merged['subject']}** (`{merged['subject_group']}`)\n"
            if merged["subject"]
            else ""
        )
        cov = merged["coverage"]
        cov_line = (
            f"- Window coverage (`{merged['model_id']}`): "
            f"`{cov['scored']}/{cov['published']}` ({100 * cov['scored_rate']:.1f}% scored)\n"
            if cov["published"]
            else ""
        )
        print(
            f"# Merged Live Evaluation Summary (`{args.out_dir.name}`)\n"
            f"{subj_line}"
            f"- Source runs: `{', '.join(merged['source_runs'])}`\n"
            f"{cov_line}"
        )
        _print_summary(
            "Merged Primary Live Model (Queue Mode)", merged["summary"], merged["rows"]
        )
        return 0

    if args.run_dir is None:
        parser.error("either --run-dir or --merge-runs is required")

    trials = _read_csv(args.run_dir / "eval_trials.csv")
    preds = _read_jsonl(args.run_dir / "predictions.jsonl")
    events = _read_csv(args.run_dir / "freeroam_events.csv")

    if not preds and not trials:
        raise FileNotFoundError(
            f"No predictions.jsonl or eval_trials.csv found in {args.run_dir}"
        )
    model_id = (
        str(preds[0]["model_id"])
        if preds
        else str(trials[0].get("model_id") or "pcspec_gru-6s")
    )
    subj_line = ""
    subj_file = args.run_dir / "subject.json"
    if subj_file.is_file():
        s_meta = json.loads(subj_file.read_text(encoding="utf-8"))
        if s_meta.get("subject"):
            subj_line = (
                f"- Subject: **{s_meta['subject']}** "
                f"(`{s_meta.get('subject_group', 'unseen')}`)\n"
            )
    elif trials and trials[0].get("subject"):
        subj_line = (
            f"- Subject: **{trials[0]['subject']}** "
            f"(`{trials[0].get('subject_group', 'unseen')}`)\n"
        )
    cov_line = ""
    if preds:
        cov = _coverage_summary(preds, model_id)
        cov_line = (
            f"- Window coverage (`{model_id}`): `{cov['scored']}/{cov['published']}` "
            f"({100 * cov['scored_rate']:.1f}% scored)\n"
        )
    print(f"# Live Evaluation Summary (`{args.run_dir.name}`)\n{subj_line}{cov_line}")

    if trials:
        summary = _summarize_trials(trials)
        _print_summary("Primary Live Model (Queue Mode)", summary, trials)

    # Free-roam spans if present
    starts = [r for r in events if r["event_type"] == "freeroam_start"]
    stops = [r for r in events if r["event_type"] == "freeroam_stop"]
    if starts:
        threshold = 0.5
        cal_file = args.run_dir / "calibration.json"
        if cal_file.is_file():
            cal = json.loads(cal_file.read_text(encoding="utf-8"))
            threshold = float(cal.get("thresholds", {}).get(model_id, 0.5))
        print("\n## Free-Roam Spans")
        for idx, st in enumerate(starts):
            s_ns = int(st["host_monotonic_ns"])
            e_ns = (
                int(stops[idx]["host_monotonic_ns"])
                if idx < len(stops)
                else int(preds[-1]["end_ns"])
            )
            fr = _count_freeroam_episodes(
                preds, threshold, s_ns, e_ns, args.debounce_hops
            )
            print(
                f"- Span {idx + 1} ({fr['duration_min']:.1f} min, τ={threshold:.4f}): "
                f"k=1: {fr['ep_k1']} ep ({fr['ep_hr_k1']:.1f}/hr) | "
                f"k={args.debounce_hops}: {fr['ep_k4']} ep ({fr['ep_hr_k4']:.1f}/hr)"
            )

    if args.compare_replay and trials:
        rep_preds = _read_jsonl(args.compare_replay / "predictions.jsonl")
        tau, cal_ok, rep_trials = _reconstruct_replay_trials(
            trials,
            preds,
            rep_preds,
            args.run_dir / "calibration.json",
            args.debounce_hops,
        )
        print()
        _print_summary(
            f"Aligned M0 Replay Comparison (τ={tau:.4f}, calibrated={cal_ok})",
            _summarize_trials(rep_trials),
            rep_trials,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
