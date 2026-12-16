"""Generate publication-ready thesis figures from the thesis_release experiment CSV/JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "artifacts/summaries"
FIG_DIR = OUT_ROOT / "figures"

PALETTE = {
    "M0_baseline_gru": "#5c6b73",
    "M1_pcspec_gru_reg": "#2a9d8f",
    "M2_bigru_attn": "#1d3557",
    "M3_crnn_attn": "#e76f51",
    "M4_mstcn_attn": "#8338ec",
}
SHORT_LABELS = {
    "M0_baseline_gru": "M0\nBaseline GRU",
    "M1_pcspec_gru_reg": "M1\nGRU + Reg",
    "M2_bigru_attn": "M2\nBiGRU+Attn",
    "M3_crnn_attn": "M3\nCRNN+Attn",
    "M4_mstcn_attn": "M4\nMS-TCN+Attn",
}


def _save(fig: plt.Figure, name: str) -> None:
    """Save figure as both 300-dpi PNG and SVG."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_lopo_comparison(lopo: pl.DataFrame, winner: str) -> None:
    """Plot 4-fold LOPO candidate comparison and per-participant breakdown."""
    models = list(SHORT_LABELS.keys())
    metrics = [
        ("attempt_auc", "Attempt\nROC-AUC"),
        ("action_window_auc", "Action-Cue\nWindow AUC"),
        ("calibrated_recall", "Calibrated Recall\n(FPR ≈ 0.2)"),
        ("recall_at_fpr10", "Recall @\n10% FPR"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    # Panel A: Mean ± SD across 20 fold×seed evaluations
    x = np.arange(len(metrics))
    width = 0.15
    for idx, m in enumerate(models):
        sub = lopo.filter(pl.col("model") == m)
        means = [float(sub[k].mean()) for k, _ in metrics]
        stds = [float(sub[k].std()) for k, _ in metrics]
        offset = (idx - (len(models) - 1) / 2) * width
        axes[0].bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            label=SHORT_LABELS[m].replace("\n", " "),
            color=PALETTE[m],
            alpha=0.92,
        )
    axes[0].set_xticks(x, [label for _, label in metrics], fontsize=9)
    axes[0].set_ylim(0.45, 1.05)
    axes[0].set_ylabel("Score (mean ± SD across 4 folds × 5 seeds)")
    axes[0].set_title("(a) Overall 4-Fold LOPO Performance")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel B: Per-participant Attempt AUC (M0 vs Winner)
    participants = ["subject_a", "subject_b", "subject_c", "subject_d"]
    xp = np.arange(len(participants))
    w2 = 0.34
    for idx, (m, lbl) in enumerate(
        [("M0_baseline_gru", "M0 Baseline GRU"), (winner, f"Winner ({winner})")]
    ):
        means = [
            float(
                lopo.filter((pl.col("model") == m) & (pl.col("participant") == p))[
                    "attempt_auc"
                ].mean()
            )
            for p in participants
        ]
        stds = [
            float(
                lopo.filter((pl.col("model") == m) & (pl.col("participant") == p))[
                    "attempt_auc"
                ].std()
            )
            for p in participants
        ]
        off = (idx - 0.5) * w2
        bars = axes[1].bar(
            xp + off,
            means,
            w2,
            yerr=stds,
            capsize=3,
            label=lbl,
            color=PALETTE.get(m, "#1d3557"),
            alpha=0.92,
        )
        for bar, val, sd in zip(bars, means, stds, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + sd + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[1].set_xticks(xp, participants)
    axes[1].set_ylim(0.75, 1.06)
    axes[1].set_ylabel("Attempt ROC-AUC (mean ± SD, 5 seeds)")
    axes[1].set_title("(b) Per-Participant Held-Out Attempt AUC")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower right")

    _save(fig, "01_lopo_model_comparison")


def plot_ablation_and_nested(
    ab_sum: pl.DataFrame, nested: pl.DataFrame, winner: str
) -> None:
    """Plot ablation progression and nested unseen-participant validation."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), constrained_layout=True)

    # Panel A: Ablation progression
    labels = ab_sum["ablation"].to_list()
    x = np.arange(len(labels))
    for col, title, marker in (
        ("attempt_auc_mean", "Attempt AUC", "o"),
        ("action_window_auc_mean", "Action-Cue Window AUC", "s"),
        ("calibrated_recall_mean", "Calibrated Recall", "^"),
        ("recall_at_fpr10_mean", "Recall @ 10% FPR", "D"),
    ):
        axes[0].plot(x, ab_sum[col].to_list(), marker=marker, linewidth=2, label=title)
    axes[0].set_xticks(x, labels, rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0.60, 1.00)
    axes[0].set_ylabel("4-Fold LOPO Mean Score")
    axes[0].set_title(f"(a) Training Component Ablation on {winner}")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel B: Nested unseen-participant validation (12 folds × 3 seeds)
    models = ["M0_baseline_gru", winner]
    metrics = [
        "attempt_auc",
        "action_window_auc",
        "calibrated_recall",
        "recall_at_fpr20",
    ]
    m_titles = ["Attempt AUC", "Action AUC", "Calibrated Recall", "Recall @ 20% FPR"]
    xm = np.arange(len(metrics))
    w = 0.34
    for idx, m in enumerate(models):
        sub = nested.filter(pl.col("model") == m)
        means = [float(sub[k].mean()) for k in metrics]
        stds = [float(sub[k].std()) for k in metrics]
        off = (idx - 0.5) * w
        bars = axes[1].bar(
            xm + off,
            means,
            w,
            yerr=stds,
            capsize=3,
            label=m,
            color=PALETTE.get(m, "#1d3557"),
            alpha=0.92,
        )
        for bar, val, sd in zip(bars, means, stds, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                min(val + sd + 0.006, 1.035),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[1].set_xticks(xm, m_titles, fontsize=9)
    axes[1].set_ylim(0.55, 1.08)
    axes[1].set_ylabel("Score (mean ± SD across 12 unseen val×test pairs)")
    axes[1].set_title("(b) Strict Nested Validation (Val ≠ Test ≠ Train)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    _save(fig, "02_ablation_and_nested_val")


def plot_per_activity_and_confounds(
    per_act: pl.DataFrame, confounds: dict, lopo: pl.DataFrame, winner: str
) -> None:
    """Plot per-activity alarm rates and anti-cheating confound sanity checks."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    order = [
        "walk_to_fall",
        "stand_to_fall",
        "sit_to_fall",
        "walk_to_sit",
        "walk_to_stand",
        "sit_to_walk",
        "stand_to_walk",
        "sit_to_stand",
        "stand_to_sit",
    ]
    y = np.arange(len(order))
    h = 0.36
    for idx, m in enumerate(["M0_baseline_gru", winner]):
        sub = per_act.filter(pl.col("model") == m)
        lookup = {
            r["activity"]: float(r["alarm_rate_05"]) for r in sub.iter_rows(named=True)
        }
        vals = [lookup.get(act, 0.0) for act in order]
        off = (idx - 0.5) * h
        axes[0].barh(
            y + off, vals, h, label=m, color=PALETTE.get(m, "#1d3557"), alpha=0.92
        )
    axes[0].set_yticks(y, order, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.08)
    axes[0].set_xlabel("Attempt Alarm Rate at Threshold 0.5 (4-Fold LOPO)")
    axes[0].set_title("(a) Per-Activity Recall (Top 3) & False-Alarm Rate (Bottom 6)")
    axes[0].axhline(2.5, color="black", linestyle=":", linewidth=1)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel B: Confound checks
    still = confounds["still_window_check"]
    cd = confounds["countdown_timing_check"]
    shuf = confounds.get("label_shuffle_check", {})
    checks = [
        (
            "Real LOPO Attempt AUC",
            lambda m: float(lopo.filter(pl.col("model") == m)["attempt_auc"].mean()),
        ),
        (
            "Falls vs 1s-Countdown Non-Falls",
            lambda m: float(
                np.mean(
                    [cd[m][p]["auc_vs_1s_nonfalls_mean"] for p in ("subject_d", "subject_a")]
                )
            ),
        ),
        (
            "Still Lead-In (Chance≈0.50)",
            lambda m: float(
                np.mean([still[m][p]["lead_auc_mean"] for p in ("subject_b", "subject_c")])
            ),
        ),
        (
            "Still Tail (Chance≈0.50)",
            lambda m: float(
                np.mean([still[m][p]["tail_auc_mean"] for p in ("subject_b", "subject_c")])
            ),
        ),
        (
            "Label Shuffle (Chance≈0.50)",
            lambda m: float(
                shuf[m]["attempt_auc_mean"]
                if m in shuf
                else confounds["label_shuffle_subject_a_attempt_auc"]
            ),
        ),
    ]
    xc = np.arange(len(checks))
    w = 0.34
    for idx, m in enumerate(["M0_baseline_gru", winner]):
        vals = [fn(m) for _, fn in checks]
        off = (idx - 0.5) * w
        bars = axes[1].bar(
            xc + off, vals, w, label=m, color=PALETTE.get(m, "#1d3557"), alpha=0.92
        )
        for bar, val in zip(bars, vals, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[1].axhline(
        0.5, color="#c1121f", linestyle="--", linewidth=1.2, label="Chance (0.50)"
    )
    axes[1].set_xticks(
        xc, [c[0] for c in checks], rotation=15, ha="right", fontsize=8.5
    )
    axes[1].set_ylim(0.30, 1.08)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_title("(b) Anti-Cheating Confound & Leakage Verification")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="upper right")

    _save(fig, "03_per_activity_and_confounds")


def plot_live_hop_debounce(dense: pl.DataFrame, winner: str) -> None:
    """Plot 250 ms live-hop fast-movement alarms vs fall recall across debounce k."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5), constrained_layout=True)
    ks = [1, 2, 4, 8]
    x = np.arange(len(ks))
    k_labels = [f"k={k}\n({k * 0.25:.2f} s)" for k in ks]

    for m in ("M0_baseline_gru", winner):
        sub = dense.filter(pl.col("model") == m).sort("debounce_k")
        ep = [
            float(sub.filter(pl.col("debounce_k") == k)["ra_episodes_per_hr"].mean())
            for k in ks
        ]
        rec = [
            float(sub.filter(pl.col("debounce_k") == k)["subject_a_fall_recall_05"].mean())
            for k in ks
        ]
        fpr = [
            float(sub.filter(pl.col("debounce_k") == k)["subject_a_fpr_05"].mean())
            for k in ks
        ]
        axes[0].plot(
            x,
            ep,
            marker="o",
            linewidth=2,
            color=PALETTE.get(m, "#1d3557"),
            label=f"{m} (episodes/hr)",
        )
        axes[1].plot(
            x,
            rec,
            marker="o",
            linewidth=2,
            color=PALETTE.get(m, "#1d3557"),
            label=f"{m} Recall",
        )
        axes[1].plot(
            x,
            fpr,
            marker="s",
            linewidth=1.5,
            linestyle="--",
            color=PALETTE.get(m, "#1d3557"),
            alpha=0.75,
            label=f"{m} FPR",
        )

    axes[0].set_xticks(x, k_labels)
    axes[0].set_ylabel("Fast-Movement Alarm Episodes / Hour")
    axes[0].set_title("(a) Fast-Movement False Alarms at 250 ms Hop")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x, k_labels)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Rate at Threshold 0.5 (Held-Out subject_a)")
    axes[1].set_title("(b) Held-Out Fall Recall & FPR vs Debounce Length")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    _save(fig, "04_live_hop_fast_movement_debounce")


def main() -> None:
    """Load experiment outputs and generate all thesis figures."""
    manifest = json.loads((OUT_ROOT / "full_10ds/manifest.json").read_text())
    winner = manifest["winner"]
    lopo = pl.read_csv(OUT_ROOT / "lopo_results.csv")
    ab_sum = pl.read_csv(OUT_ROOT / "ablation_summary.csv")
    nested = pl.read_csv(OUT_ROOT / "nested_val_results.csv")
    per_act = pl.read_csv(OUT_ROOT / "per_activity.csv")
    confounds = json.loads((OUT_ROOT / "confound_checks.json").read_text())
    dense = pl.read_csv(OUT_ROOT / "dense_live_hop.csv")

    plot_lopo_comparison(lopo, winner)
    plot_ablation_and_nested(ab_sum, nested, winner)
    plot_per_activity_and_confounds(per_act, confounds, lopo, winner)
    plot_live_hop_debounce(dense, winner)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
