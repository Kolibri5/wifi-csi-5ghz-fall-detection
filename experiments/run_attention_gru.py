"""End-to-end training, pruning, ONNX export, parity, latency, and 5-subject Rust CSI stream replay
for Lightweight Attention-GRU (Kang, Kim & Toh, 2025, Sensors 25(5):1547).

Anonymized public reproducibility script writing outputs under
``artifacts/attention_gru/`` and ``artifacts/live_bundle_attention_gru/``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from fall_detection._radio_native import PcSpectrumFrontEnd
except ImportError:
    PcSpectrumFrontEnd = None

from experiments.attention_gru import (
    LightweightAttentionGRU,
    augment_kang2025,
    export_attention_gru_to_onnx,
    fit_channel_scaler,
)
from experiments.eval_engine import _classify_outcome, _compute_run_stats
from experiments.models import PCSpectrumFrontEnd
from experiments.prepare_live_bundles import (
    _verify_bundle,
    _write_manifest,
)
from experiments.score_live_eval import _read_csv, _read_jsonl
from experiments.train_eval import (
    FULL_SEEDS,
    LOPO_FOLDS,
    PARTICIPANTS,
    SEEDS,
    WINDOW_FRAMES,
    FoldSpectralCache,
    _move_cache,
    balanced_log_loss,
    build_all_fold_caches,
    count_episodes,
    evaluate_test_predictions,
    load_base_split_and_bursts,
    prepare_fold_cache,
    set_deterministic,
    write_csv,
)
from fall_detection.analysis.comparison import attempt_scores
from fall_detection.analysis.sequence.training_data import (
    SegmentStore,
    SequenceDataset,
    hold_out_dataset,
)
from fall_detection.apps.live.calibration import (
    TARGET_FALSE_POSITIVE_RATE,
    install_threshold,
)

OUT_DIR = ROOT / "artifacts/attention_gru"
BUNDLE_DIR = ROOT / "artifacts/live_bundle_attention_gru"
DETECTOR_ROOT = ROOT / "data/experiments/detector"

# Canonical anonymized subject mapping (Subjects A-D for corpus; A, B, C, E, F for 5-subject streams)
ANON_OFFLINE = {
    "subject_a": "Subjek A",
    "subject_b": "Subjek B",
    "subject_c": "Subjek C",
    "subject_d": "Subjek D",
}

LIVE_SUBJECT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "code": "Subjek A",
        "raw_name": "subject_a",
        "group": "returning",
        "runs": ["subject_a/native-20261214T235317924213Z"],
        "cal_run": "subject_a/native-20261214T235317924213Z",
        "trial_dir": "subject_a/native-20261214T235317924213Z",
    },
    {
        "code": "Subjek B",
        "raw_name": "subject_b",
        "group": "returning",
        "runs": [
            "subject_b/native-20261214T051415808887Z",
            "subject_b/native-20261214T062957779947Z",
        ],
        "cal_run": "subject_b/native-20261214T051415808887Z",
        "trial_dir": "subject_b/merged-60",
    },
    {
        "code": "Subjek C",
        "raw_name": "subject_c",
        "group": "returning",
        "runs": ["subject_c/native-20261214T004704816799Z"],
        "cal_run": "subject_c/native-20261214T004704816799Z",
        "trial_dir": "subject_c/native-20261214T004704816799Z",
    },
    {
        "code": "Subjek E",
        "raw_name": "subject_e",
        "group": "unseen",
        "runs": ["subject_e/native-20261214T103009687336Z"],
        "cal_run": "subject_e/native-20261214T103009687336Z",
        "trial_dir": "subject_e/native-20261214T103009687336Z",
    },
    {
        "code": "Subjek F",
        "raw_name": "subject_f",
        "group": "unseen",
        "runs": ["subject_f/native-20261215T063330360996Z"],
        "cal_run": "subject_f/native-20261215T063330360996Z",
        "trial_dir": "subject_f/native-20261215T063330360996Z",
    },
)

# Kang, Kim & Toh (2025) Table 4, 9, 10, 11, 12 hyperparameters
KANG_CFG = {
    "hidden_dim": 128,
    "attention_dim": 32,
    "batch_size": 128,
    "pretrain_epochs": 100,
    "pretrain_patience": 15,
    "pretrain_lr": 1e-3,
    "adam_betas": (0.9, 0.999),
    "noise_var": 0.0001,
    "shift_max": 10,
    "mixup_alpha": 1.0,
    "mixup_prob": 0.7,
    "prune_s": 0.9,
    "prune_k": 0.7,
    "finetune_epochs": 30,
    "finetune_patience": 10,
    "finetune_lr": 1e-4,
    "clip_norm": 1.0,
    "receiver_dropout": 0.25,
    "random_activity_weight": 5.0,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact Wilson 95% binomial confidence interval."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    return m, sd


def _roc_auc_exact(y_true: list[int], y_score: list[float]) -> float:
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


@torch.inference_mode()
def predict_indices(
    model: LightweightAttentionGRU,
    cache: FoldSpectralCache,
    indices: np.ndarray,
    front_end: PCSpectrumFrontEnd,
    batch_size: int = 128,
) -> np.ndarray:
    """Evaluate model deterministically (no dropout, no augmentation) on cache indices."""
    model.eval()
    probs = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        idx_slice = indices[start : start + batch_size]
        idx_t = torch.as_tensor(idx_slice, dtype=torch.long, device=cache.logp.device)
        feats = front_end.pool(
            cache.logp[idx_t], cache.ok[idx_t], training=False, receiver_dropout=0.0
        )
        logits = model(feats)
        probs[start : start + len(idx_slice)] = torch.sigmoid(logits).cpu().numpy()
    return probs


def _weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    per_ex = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype),
    )
    return (per_ex * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)


def train_and_prune_one_run(
    seed: int,
    cache: FoldSpectralCache,
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
) -> dict[str, Any]:
    """Run Kang et al. (2025) 3-stage pipeline: Pre-train -> Prune -> Fine-tune."""
    set_deterministic(seed)
    t0 = perf_counter()

    train_idx = cache.train_indices
    val_idx = cache.val_indices
    test_idx = cache.test_indices

    train_targets_np = np.array(
        [float(cache.rows[i]["target"]) for i in train_idx], dtype=np.float32
    )
    val_targets_np = np.array(
        [int(cache.rows[i]["target"]) for i in val_idx], dtype=np.int64
    )
    train_weights_np = np.array(
        [
            KANG_CFG["random_activity_weight"]
            if cache.rows[i]["dataset"] == "random_activity"
            else 1.0
            for i in train_idx
        ],
        dtype=np.float32,
    )

    n_pos = max(float(train_targets_np.sum()), 1.0)
    n_neg = max(float(len(train_targets_np) - n_pos), 1.0)
    pos_weight = n_neg / n_pos

    # Fit StandardScaler strictly on training fold (no dropout, no val/test leakage)
    with torch.inference_mode():
        tr_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
        tr_clean_feats = front_end.pool(
            cache.logp[tr_idx_t],
            cache.ok[tr_idx_t],
            training=False,
            receiver_dropout=0.0,
        )
        ch_mean, ch_std = fit_channel_scaler(tr_clean_feats)
        del tr_clean_feats

    model = LightweightAttentionGRU(
        input_dim=65,
        hidden_dim=KANG_CFG["hidden_dim"],
        attention_dim=KANG_CFG["attention_dim"],
        output_dim=1,
    ).to(device)
    model.set_scaler(ch_mean, ch_std)

    y_train_all = torch.from_numpy(train_targets_np).to(device)
    w_train_all = torch.from_numpy(train_weights_np).to(device)

    def _run_epochs(
        epochs: int,
        patience: int,
        lr: float,
        *,
        enforce_mask: bool,
        rng_offset: int,
    ) -> tuple[dict[str, torch.Tensor], float, int]:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, betas=KANG_CFG["adam_betas"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 0
        no_improve = 0
        bs = KANG_CFG["batch_size"]
        py_rng = random.Random(seed * 1009 + rng_offset)
        np_rng = np.random.default_rng(seed * 2017 + rng_offset)

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(train_idx), device=device)
            for start in range(0, len(train_idx), bs):
                local_sel = perm[start : start + bs]
                global_idx = tr_idx_t[local_sel]
                yb = y_train_all[local_sel]
                wb = w_train_all[local_sel]

                feats = front_end.pool(
                    cache.logp[global_idx],
                    cache.ok[global_idx],
                    training=True,
                    receiver_dropout=KANG_CFG["receiver_dropout"],
                )
                x_std = model.standardize(feats)
                x_aug = augment_kang2025(
                    x_std,
                    noise_var=KANG_CFG["noise_var"],
                    shift_max=KANG_CFG["shift_max"],
                )

                optimizer.zero_grad(set_to_none=True)
                use_mixup = (
                    len(local_sel) > 1 and py_rng.random() < KANG_CFG["mixup_prob"]
                )
                if use_mixup:
                    mix_perm = torch.randperm(len(local_sel), device=device)
                    lam = float(
                        np_rng.beta(KANG_CFG["mixup_alpha"], KANG_CFG["mixup_alpha"])
                    )
                    x_mix = lam * x_aug + (1.0 - lam) * x_aug[mix_perm]
                    logits = model.forward_standardized(x_mix)
                    loss = lam * _weighted_bce(
                        logits, yb, wb, pos_weight
                    ) + (1.0 - lam) * _weighted_bce(
                        logits, yb[mix_perm], wb[mix_perm], pos_weight
                    )
                else:
                    logits = model.forward_standardized(x_aug)
                    loss = _weighted_bce(logits, yb, wb, pos_weight)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), KANG_CFG["clip_norm"]
                )
                optimizer.step()
                if enforce_mask:
                    model.enforce_masks()

            scheduler.step()

            val_probs = predict_indices(model, cache, val_idx, front_end)
            val_bll = balanced_log_loss(val_targets_np, val_probs)
            if val_bll + 1e-6 < best_val:
                best_val = val_bll
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        return best_state, best_val, best_epoch

    # Stage 1: Pre-training
    pre_state, pre_val_bll, pre_best_ep = _run_epochs(
        KANG_CFG["pretrain_epochs"],
        KANG_CFG["pretrain_patience"],
        KANG_CFG["pretrain_lr"],
        enforce_mask=False,
        rng_offset=1,
    )
    model.load_state_dict(pre_state)
    pre_stats = model.parameter_stats()
    pre_test_probs = predict_indices(model, cache, test_idx, front_end)

    # Stage 2: Magnitude Weight Pruning (Kang et al., Table 9: s=0.9, k=0.7)
    prune_layers = model.prune_by_std(s=KANG_CFG["prune_s"], k=KANG_CFG["prune_k"])
    pruned_before_ft_val = balanced_log_loss(
        val_targets_np, predict_indices(model, cache, val_idx, front_end)
    )
    pruned_init_state = copy.deepcopy(model.state_dict())

    # Stage 3: Fine-tuning under frozen pruning mask (lower lr = 1e-4)
    ft_state, ft_val_bll, ft_best_ep = _run_epochs(
        KANG_CFG["finetune_epochs"],
        KANG_CFG["finetune_patience"],
        KANG_CFG["finetune_lr"],
        enforce_mask=True,
        rng_offset=2,
    )
    if ft_val_bll <= pruned_before_ft_val:
        model.load_state_dict(ft_state)
        final_val_bll = ft_val_bll
    else:
        model.load_state_dict(pruned_init_state)
        final_val_bll = pruned_before_ft_val
        ft_best_ep = 0

    model.enforce_masks()
    post_stats = model.parameter_stats()
    post_test_probs = predict_indices(model, cache, test_idx, front_end)
    elapsed_s = perf_counter() - t0

    return {
        "model": model,
        "pre_test_probs": pre_test_probs,
        "post_test_probs": post_test_probs,
        "pre_val_bll": float(pre_val_bll),
        "pruned_before_ft_val_bll": float(pruned_before_ft_val),
        "post_val_bll": float(final_val_bll),
        "pre_best_epoch": int(pre_best_ep),
        "ft_best_epoch": int(ft_best_ep),
        "pre_params": pre_stats,
        "post_params": post_stats,
        "prune_layers": prune_layers,
        "elapsed_s": float(elapsed_s),
    }


def run_phase1_lopo(
    base_split: pl.DataFrame,
    bursts: pl.DataFrame,
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
    fold_caches: dict[str, FoldSpectralCache] | None = None,
) -> dict[str, Any]:
    """Phase 1: 4-Subject LOPO (4 folds x 5 seeds = 20 runs) for Attention-GRU."""
    print("\n=== PHASE 1: 4-Subject LOPO Evaluation (Lightweight Attention-GRU) ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / "lopo_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rows_pre: list[dict[str, Any]] = []
    rows_post: list[dict[str, Any]] = []
    per_act_accum: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"true_label": "", "n": 0, "alarmed_05": 0, "scores": []}
    )

    for participant in PARTICIPANTS:
        if fold_caches is not None:
            cache = fold_caches[participant]
        else:
            spec = LOPO_FOLDS[participant]
            fold_split = hold_out_dataset(
                base_split,
                spec["held_out"],
                keep_split=spec["keep_split"],
            )
            cache = prepare_fold_cache(fold_split, bursts, front_end, device)
        _move_cache(cache, device)
        anon_label = ANON_OFFLINE[participant]
        anon_slug = anon_label.lower().replace(" ", "_")

        for seed in SEEDS:
            res = train_and_prune_one_run(seed, cache, front_end, device)
            m_pre = evaluate_test_predictions(
                cache, res["pre_test_probs"], participant, seg_hours
            )
            m_post = evaluate_test_predictions(
                cache, res["post_test_probs"], participant, seg_hours
            )

            common = {
                "subject_code": anon_label,
                "seed": seed,
                "pre_best_epoch": res["pre_best_epoch"],
                "ft_best_epoch": res["ft_best_epoch"],
                "pre_val_bll": res["pre_val_bll"],
                "post_val_bll": res["post_val_bll"],
                "total_params": res["post_params"]["total_params"],
                "nonzero_params": res["post_params"]["nonzero_params"],
                "sparsity": res["post_params"]["sparsity"],
                "elapsed_s": res["elapsed_s"],
            }
            rows_pre.append({"stage": "pre_prune"} | common | m_pre)
            rows_post.append({"stage": "pruned_finetuned"} | common | m_post)

            # Save seed 42 checkpoint per fold for auditability
            if seed == 42:
                torch.save(
                    res["model"].cpu().state_dict(),
                    ckpt_dir / f"attention_gru_{anon_slug}_s{seed}.pt",
                )

            # Per-activity breakdown on held-out participant attempts (post-prune)
            cued_rows = [
                cache.rows[idx] | {"probability": float(prob)}
                for idx, prob in zip(
                    cache.test_indices, res["post_test_probs"], strict=True
                )
                if cache.rows[idx]["dataset"] == participant
            ]
            group_to_act = {
                row["group"].replace("::", "/"): row["activity_label"]
                for row in cued_rows
            }
            att = attempt_scores(cued_rows, consecutive=1)
            for ar in att.iter_rows(named=True):
                act = str(group_to_act[ar["group"]])
                rec = per_act_accum[act]
                rec["true_label"] = "fall" if int(ar["target"]) == 1 else "non_fall"
                rec["n"] += 1
                if float(ar["score"]) >= 0.5:
                    rec["alarmed_05"] += 1
                rec["scores"].append(float(ar["score"]))

            print(
                f"  [{anon_label} | seed={seed}] "
                f"Pre AUC={m_pre['attempt_auc']:.4f} -> Post AUC={m_post['attempt_auc']:.4f} | "
                f"CalRec={m_post['calibrated_recall']:.4f} | Rec@10%={m_post['recall_at_fpr10']:.4f} | "
                f"RA@0.5={100*(m_post['ra_alarmed_05'] or 0):.2f}% | "
                f"nz={res['post_params']['nonzero_params']}/{res['post_params']['total_params']} "
                f"({100*res['post_params']['sparsity']:.1f}% pruned) [{res['elapsed_s']:.1f}s]",
                flush=True,
            )

        _move_cache(cache, "cpu")
        del cache
        torch.cuda.empty_cache()

    write_csv(rows_pre + rows_post, OUT_DIR / "lopo_attention_gru_results.csv")

    per_act_rows = []
    for act in sorted(per_act_accum):
        d = per_act_accum[act]
        per_act_rows.append(
            {
                "activity_label": act,
                "true_label": d["true_label"],
                "attempt_runs": d["n"],
                "alarmed_05_count": d["alarmed_05"],
                "alarmed_05_rate": d["alarmed_05"] / max(1, d["n"]),
                "median_score": float(np.median(d["scores"])),
            }
        )
    write_csv(per_act_rows, OUT_DIR / "per_activity_attention_gru.csv")

    def _agg(rows_list: list[dict[str, Any]]) -> dict[str, Any]:
        metrics_keys = (
            "attempt_auc",
            "attempt_pr_auc",
            "action_window_auc",
            "window_auc",
            "calibrated_recall",
            "calibrated_fpr",
            "recall_at_fpr5",
            "recall_at_fpr10",
            "recall_at_fpr20",
            "attempt_recall_05",
            "attempt_fpr_05",
            "attempt_precision_05",
            "attempt_f1_05",
            "attempt_bal_acc_05",
            "idle_alarmed_05",
            "idle_ep_hr_05",
            "empty_alarmed_05",
            "empty_ep_hr_05",
            "stand_alarmed_05",
            "ra_alarmed_05",
            "ra_ep_hr_05",
            "nonzero_params",
            "sparsity",
        )
        overall: dict[str, dict[str, float]] = {}
        for k in metrics_keys:
            vals = [float(r[k]) for r in rows_list if r.get(k) is not None]
            m, sd = _mean_sd(vals)
            overall[k] = {"mean": m, "sd": sd}

        by_subj: dict[str, dict[str, float]] = {}
        for p in PARTICIPANTS:
            sub = [r for r in rows_list if r["participant"] == p]
            code = ANON_OFFLINE[p]
            by_subj[code] = {
                "attempt_auc_mean": _mean_sd([float(r["attempt_auc"]) for r in sub])[0],
                "attempt_auc_sd": _mean_sd([float(r["attempt_auc"]) for r in sub])[1],
                "attempt_pr_auc_mean": _mean_sd(
                    [float(r["attempt_pr_auc"]) for r in sub]
                )[0],
                "calibrated_recall_mean": _mean_sd(
                    [float(r["calibrated_recall"]) for r in sub]
                )[0],
                "calibrated_fpr_mean": _mean_sd(
                    [float(r["calibrated_fpr"]) for r in sub]
                )[0],
                "recall_at_fpr10_mean": _mean_sd(
                    [float(r["recall_at_fpr10"]) for r in sub]
                )[0],
                "attempt_f1_05_mean": _mean_sd(
                    [float(r["attempt_f1_05"]) for r in sub]
                )[0],
                "ra_alarmed_05_mean": _mean_sd(
                    [float(r["ra_alarmed_05"]) for r in sub if r["ra_alarmed_05"] is not None]
                )[0],
                "ra_ep_hr_05_mean": _mean_sd(
                    [float(r["ra_ep_hr_05"]) for r in sub if r["ra_ep_hr_05"] is not None]
                )[0],
                "empty_alarmed_05_mean": _mean_sd(
                    [float(r["empty_alarmed_05"]) for r in sub if r["empty_alarmed_05"] is not None]
                )[0],
                "idle_alarmed_05_mean": _mean_sd(
                    [float(r["idle_alarmed_05"]) for r in sub if r["idle_alarmed_05"] is not None]
                )[0],
            }
        return {"overall": overall, "per_subject": by_subj}

    summary = {
        "model": "LightweightAttentionGRU (Kang, Kim & Toh, 2025)",
        "doi": "10.3390/s25051547",
        "config": KANG_CFG,
        "flops": LightweightAttentionGRU(65, 128, 32, 1).estimate_flops(83),
        "n_runs": len(rows_post),
        "pre_prune": _agg(rows_pre),
        "pruned_finetuned": _agg(rows_post),
        "per_activity": per_act_rows,
    }
    (OUT_DIR / "lopo_attention_gru_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\nLOPO Summary (n=20): "
        f"Pre AUC={summary['pre_prune']['overall']['attempt_auc']['mean']:.4f} ± {summary['pre_prune']['overall']['attempt_auc']['sd']:.4f} | "
        f"Post AUC={summary['pruned_finetuned']['overall']['attempt_auc']['mean']:.4f} ± {summary['pruned_finetuned']['overall']['attempt_auc']['sd']:.4f} | "
        f"CalRec={summary['pruned_finetuned']['overall']['calibrated_recall']['mean']:.4f} | "
        f"Active Params={summary['pruned_finetuned']['overall']['nonzero_params']['mean']:.0f}/86945",
        flush=True,
    )
    return summary


def run_phase2_full_and_onnx(
    base_split: pl.DataFrame,
    bursts: pl.DataFrame,
    seg_hours: dict[str, dict[str, float]],
    front_end: PCSpectrumFrontEnd,
    device: torch.device,
    full_cache: FoldSpectralCache | None = None,
) -> dict[str, Any]:
    """Phase 2: Train on full 10-dataset split, prune, export ONNX, check parity & latency."""
    print("\n=== PHASE 2: Full 10-Dataset Training, ONNX Export, Parity & CPU Latency ===", flush=True)
    full_dir = OUT_DIR / "full_10ds"
    full_dir.mkdir(parents=True, exist_ok=True)

    cache = (
        full_cache
        if full_cache is not None
        else prepare_fold_cache(base_split, bursts, front_end, device)
    )
    _move_cache(cache, device)
    norm_path = full_dir / "normalizer-6s.npz"
    cache.normalizer.save(norm_path)

    rows = []
    best_val = float("inf")
    best_model: LightweightAttentionGRU | None = None
    best_row: dict[str, Any] | None = None

    for seed in FULL_SEEDS:
        res = train_and_prune_one_run(seed, cache, front_end, device)
        test_probs = res["post_test_probs"]
        test_labels = np.array(
            [int(cache.rows[i]["target"]) for i in cache.test_indices]
        )
        test_bll = balanced_log_loss(test_labels, test_probs)
        pred_05 = test_probs >= 0.5
        tp = int(np.count_nonzero(pred_05 & (test_labels == 1)))
        fp = int(np.count_nonzero(pred_05 & (test_labels == 0)))
        fn = int(np.count_nonzero(~pred_05 & (test_labels == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        acc = float(np.mean(pred_05 == test_labels))

        trows = [
            cache.rows[i] | {"probability": float(p)}
            for i, p in zip(cache.test_indices, test_probs, strict=True)
        ]
        tframe = pl.DataFrame(trows)
        ra_sub = tframe.filter(pl.col("dataset") == "random_activity")
        ra_hr = sum(
            seg_hours["random_activity"][sid]
            for sid in ra_sub["segment_id"].unique().to_list()
        )
        empty_sub = tframe.filter(pl.col("dataset") == "empty_room")
        idle_sub = tframe.filter(pl.col("dataset") == "continuous_non_fall")
        cued_all = tframe.filter(pl.col("dataset").is_in(PARTICIPANTS))
        att_all = attempt_scores(cued_all.to_dicts(), consecutive=1)
        att_auc = float(
            roc_auc_score(att_all["target"].to_numpy(), att_all["score"].to_numpy())
        )
        att_pr_auc = float(
            average_precision_score(
                att_all["target"].to_numpy(), att_all["score"].to_numpy()
            )
        )

        row = {
            "seed": seed,
            "pre_best_epoch": res["pre_best_epoch"],
            "ft_best_epoch": res["ft_best_epoch"],
            "pre_val_bll": res["pre_val_bll"],
            "post_val_bll": res["post_val_bll"],
            "total_params": res["post_params"]["total_params"],
            "nonzero_params": res["post_params"]["nonzero_params"],
            "sparsity": res["post_params"]["sparsity"],
            "test_windows": len(test_labels),
            "test_accuracy": acc,
            "test_f1": f1,
            "test_balanced_log_loss": test_bll,
            "cued_attempt_auc": att_auc,
            "cued_attempt_pr_auc": att_pr_auc,
            "ra_alarmed_05": float((ra_sub["probability"] >= 0.5).mean()),
            "ra_ep_hr_05": float(count_episodes(ra_sub, 0.5) / ra_hr),
            "empty_alarmed_05": float((empty_sub["probability"] >= 0.5).mean()),
            "idle_alarmed_05": float((idle_sub["probability"] >= 0.5).mean()),
            "elapsed_s": res["elapsed_s"],
        }
        rows.append(row)
        print(
            f"  [Full 10ds | seed={seed}] val_bll={row['post_val_bll']:.4f} | "
            f"cued_AUC={att_auc:.4f} | test_acc={100*acc:.2f}% | "
            f"RA@0.5={100*row['ra_alarmed_05']:.2f}% ({row['ra_ep_hr_05']:.1f}/hr) | "
            f"empty={100*row['empty_alarmed_05']:.2f}% | idle={100*row['idle_alarmed_05']:.2f}%",
            flush=True,
        )
        if row["post_val_bll"] < best_val:
            best_val = row["post_val_bll"]
            best_model = res["model"]
            best_row = row

    assert best_model is not None and best_row is not None
    write_csv(rows, full_dir / "full_10ds_results.csv")

    ckpt_path = full_dir / f"attention_gru-6s-seed{best_row['seed']}.pt"
    torch.save(best_model.cpu().state_dict(), ckpt_path)

    # Export ONNX opset 18 with exact native GRU(linear_before_reset=0)
    onnx_path = full_dir / "attention_gru-6s.onnx"
    export_attention_gru_to_onnx(best_model, onnx_path, seq_len=83, opset=18)
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # Numerical parity on 8 real test windows (PyTorch vs ONNX + Rust FrontEnd -> ONNX)
    test_examples = cache.split_frame.filter(pl.col("split") == "test").head(8)
    ex_np, _ = next(
        SequenceDataset(test_examples, cache.normalizer, SegmentStore()).batches(8)
    )
    ex_torch = torch.from_numpy(ex_np).to(device)
    with torch.inference_mode():
        ex_feats_gpu = front_end.frame_features(ex_torch, training=False)
    ex_feats_cpu = ex_feats_gpu.cpu()

    if PcSpectrumFrontEnd is None:
        raise RuntimeError(
            "Rust extension fall_detection._radio_native is not built; "
            "run `uv sync --extra train --extra analysis` first."
        )
    rust_fe = PcSpectrumFrontEnd(WINDOW_FRAMES)
    rust_feats = []
    rust_fe_times_ms = []
    for win in ex_np:
        win_bytes = np.ascontiguousarray(win).tobytes()
        raw, _, _ = rust_fe.features(win_bytes)
        rust_feats.append(np.frombuffer(raw, np.float32).reshape(83, 65))
    rust_feats_arr = np.stack(rust_feats)

    # Benchmark Rust PcSpectrumFrontEnd latency (300 calls after 20 warmups)
    win0_bytes = np.ascontiguousarray(ex_np[0]).tobytes()
    for _ in range(20):
        rust_fe.features(win0_bytes)
    for _ in range(300):
        t0 = perf_counter()
        rust_fe.features(win0_bytes)
        rust_fe_times_ms.append((perf_counter() - t0) * 1000.0)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    best_cpu = best_model.cpu().eval()
    batch_errs = []
    with torch.inference_mode():
        for b in (1, 2, 8):
            expected = best_cpu(ex_feats_cpu[:b]).numpy()
            actual = sess.run(["fall_logit"], {"input": ex_feats_cpu[:b].numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            batch_errs.append(float(np.max(np.abs(actual - expected))))

        expected_all = best_cpu(ex_feats_cpu).numpy()
    rust_errs = []
    for idx_r in range(len(ex_np)):
        actual = sess.run(
            ["fall_logit"], {"input": rust_feats_arr[idx_r : idx_r + 1]}
        )[0]
        np.testing.assert_allclose(
            actual, [expected_all[idx_r]], rtol=1e-4, atol=1e-4
        )
        rust_errs.append(float(np.max(np.abs(actual - expected_all[idx_r]))))

    # Benchmark CPU ONNX Runtime latency (300 batch-1 calls after 20 warmups)
    inp1 = rust_feats_arr[:1]
    for _ in range(20):
        sess.run(["fall_logit"], {"input": inp1})
    onnx_times_ms = []
    for _ in range(300):
        t0 = perf_counter()
        sess.run(["fall_logit"], {"input": inp1})
        onnx_times_ms.append((perf_counter() - t0) * 1000.0)

    # Package drop-in csi-live Rust bundle (artifacts/live_bundle_attention_gru/)
    fam_dir = BUNDLE_DIR / "pcspec_gru"
    fam_dir.mkdir(parents=True, exist_ok=True)
    bundle_onnx = fam_dir / "pcspec_gru-6s.onnx"
    bundle_norm = fam_dir / "normalizer-6s.npz"
    shutil.copy2(onnx_path, bundle_onnx)
    shutil.copy2(norm_path, bundle_norm)
    _write_manifest(fam_dir, bundle_onnx, bundle_norm)
    bundle_info = _verify_bundle(BUNDLE_DIR)

    flops = best_cpu.estimate_flops(83)
    report = {
        "model": "LightweightAttentionGRU (Kang, Kim & Toh, 2025)",
        "doi": "10.3390/s25051547",
        "selected_seed": int(best_row["seed"]),
        "full_10ds_best_row": best_row,
        "full_10ds_all_seeds": rows,
        "flops": flops,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
        "max_onnx_vs_torch_logit_err": max(batch_errs),
        "max_rust_frontend_onnx_logit_err": max(rust_errs),
        "rust_frontend_median_ms": float(np.median(rust_fe_times_ms)),
        "rust_frontend_p90_ms": float(np.quantile(rust_fe_times_ms, 0.90)),
        "cpu_onnx_median_ms": float(np.median(onnx_times_ms)),
        "cpu_onnx_p90_ms": float(np.quantile(onnx_times_ms, 0.90)),
        "cpu_onnx_p99_ms": float(np.quantile(onnx_times_ms, 0.99)),
        "offline_total_median_ms": float(
            np.median(rust_fe_times_ms) + np.median(onnx_times_ms)
        ),
        "live_bundle": bundle_info,
    }
    (full_dir / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\nONNX Export & Parity Verified:\n"
        f"  Selected seed: {report['selected_seed']} | Cued Attempt AUC: {best_row['cued_attempt_auc']:.4f}\n"
        f"  Active params: {best_row['nonzero_params']}/{best_row['total_params']} ({100*best_row['sparsity']:.1f}% pruned) | "
        f"FLOPs: {flops['gflops']:.4f} GFLOPs | ONNX size: {report['onnx_bytes']:,} bytes\n"
        f"  Max PyTorch vs ONNX logit err: {report['max_onnx_vs_torch_logit_err']:.3e}\n"
        f"  Max Rust FrontEnd -> ONNX err: {report['max_rust_frontend_onnx_logit_err']:.3e}\n"
        f"  CPU Latency: Rust FE {report['rust_frontend_median_ms']:.3f} ms + "
        f"ONNX {report['cpu_onnx_median_ms']:.3f} ms (p90 {report['cpu_onnx_p90_ms']:.3f} ms) = "
        f"{report['offline_total_median_ms']:.3f} ms/hop",
        flush=True,
    )

    _move_cache(cache, "cpu")
    del cache
    torch.cuda.empty_cache()
    return report


_AVAIL_NS_RE = re.compile(rb'"available_ns"\s*:\s*(\d+)')
CHUNK_LEAD_IN_NS = 10_000_000_000  # 10 s lead-in (> 6 s win + 0.25 s Hampel + 0.9 s grace)
CHUNK_TAIL_NS = 9_000_000_000  # 9 s tail (> 6 s trailing win + 0.25 s Hampel + 0.9 s grace)
CHUNK_MAX_ACTIVE_NS = 90_000_000_000  # <= 90 s active (~25 MB env + ~10 MB jsonl -> ~250 MB RAM)
CHUNK_MAX_GAP_NS = 19_000_000_000  # split any dead pause > lead+tail (19 s)


def _is_stale_row(row: dict[str, Any]) -> bool:
    """Return True if Rust NativeDetector flagged this window as stale or deadline-exceeded."""
    err = row.get("error")
    return isinstance(err, str) and ("stale" in err or "deadline" in err)


def _plan_generation_chunks(
    intervals: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Partition sorted target intervals ``(begin_ns, end_ns)`` into low-RAM chunks."""
    ordered = sorted(intervals)
    raw_groups: list[list[int]] = []
    for b, e in ordered:
        if not raw_groups:
            raw_groups.append([b, e])
        else:
            cb, ce = raw_groups[-1]
            if (max(ce, e) - cb) <= CHUNK_MAX_ACTIVE_NS and (b - ce) <= CHUNK_MAX_GAP_NS:
                raw_groups[-1][1] = max(ce, e)
            else:
                raw_groups.append([b, e])
    chunks: list[dict[str, Any]] = []
    for idx, (cb, ce) in enumerate(raw_groups):
        chunks.append(
            {
                "idx": idx,
                "active_start": cb,
                "active_end": ce,
                "slice_start": cb - CHUNK_LEAD_IN_NS,
                "slice_end": ce + CHUNK_TAIL_NS,
                "n_batches": 0,
                "first_capture_ns": None,
                "first_available_ns": None,
                "last_capture_ns": None,
                "root": None,
                "preds": [],
            }
        )
    return chunks


def _slice_generation_chunks(
    capture_dir: Path,
    gw_dir: Path,
    chunks: list[dict[str, Any]],
    stage_dir: Path,
) -> None:
    """Stream one gateway journal in a single low-RAM pass into per-chunk capture dirs.

    Zips ``batch_acceptance`` events in ``events.jsonl`` 1-to-1 with framed entries
    (``>QI`` arrival_ns + length + payload) in ``envelopes.bin`` matching Rust's
    ``feed::load_recording``. Peak Python RAM stays under ~10 MB even on 1.6 GB logs.
    """
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    open_writers: dict[int, tuple[Any, Any]] = {}
    last_lines: dict[int, bytes] = {}
    last_slice_end = max(c["slice_end"] for c in chunks)
    start_ptr = 0
    n_chunks = len(chunks)

    try:
        with (
            (gw_dir / "events.jsonl").open("rb") as ev_f,
            (gw_dir / "envelopes.bin").open("rb") as env_f,
        ):
            for line_bytes in ev_f:
                if b'"batch_acceptance"' not in line_bytes:
                    continue
                hdr = env_f.read(12)
                if len(hdr) < 12:
                    break
                _, payload_len = struct.unpack(">QI", hdr)
                payload = env_f.read(payload_len)
                if len(payload) < payload_len:
                    break

                m = _AVAIL_NS_RE.search(line_bytes)
                if m is None:
                    continue
                avail_ns = int(m.group(1))
                if avail_ns > last_slice_end + 5_000_000_000:
                    break

                # Advance pointer past fully closed chunks (O(1) amortized per line)
                while (
                    start_ptr < n_chunks
                    and avail_ns > chunks[start_ptr]["slice_end"] + 2_000_000_000
                ):
                    old_idx = chunks[start_ptr]["idx"]
                    if old_idx in open_writers:
                        w_ev, w_env = open_writers.pop(old_idx)
                        w_ev.close()
                        w_env.close()
                    start_ptr += 1

                for j in range(start_ptr, n_chunks):
                    c = chunks[j]
                    if avail_ns < c["slice_start"]:
                        break
                    if avail_ns <= c["slice_end"]:
                        cidx = c["idx"]
                        if cidx not in open_writers:
                            c_root = stage_dir / f"chunk_{cidx:02d}"
                            c_gw = c_root / "transport/gateway" / gw_dir.name
                            c_gw.mkdir(parents=True, exist_ok=True)
                            os.symlink(capture_dir / "radio.cgcf", c_root / "radio.cgcf")
                            c["root"] = c_root
                            open_writers[cidx] = (
                                (c_gw / "events.jsonl").open("wb"),
                                (c_gw / "envelopes.bin").open("wb"),
                            )
                        w_ev, w_env = open_writers[cidx]
                        w_ev.write(line_bytes)
                        w_env.write(hdr)
                        w_env.write(payload)
                        if c["n_batches"] == 0:
                            ev0 = json.loads(line_bytes)
                            c["first_capture_ns"] = int(ev0["records"][0]["capture_ns"])
                            c["first_available_ns"] = avail_ns
                        last_lines[cidx] = line_bytes
                        c["n_batches"] += 1
    finally:
        for w_ev, w_env in open_writers.values():
            w_ev.close()
            w_env.close()

    for c in chunks:
        cidx = c["idx"]
        if c["n_batches"] == 0 or c["root"] is None:
            raise RuntimeError(
                f"Chunk {cidx} in {gw_dir} matched 0 batches for "
                f"[{c['slice_start']}, {c['slice_end']}]"
            )
        ev_last = json.loads(last_lines[cidx])
        c["last_capture_ns"] = max(int(r["capture_ns"]) for r in ev_last["records"])


def _run_native_replay_chunk(
    chunk_root: Path,
    tmp_out_parent: Path,
    speed: float,
) -> list[dict[str, Any]]:
    """Invoke compiled Rust ``csi-live --headless --replay-capture`` on one chunk."""
    if tmp_out_parent.exists():
        shutil.rmtree(tmp_out_parent)
    tmp_out_parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "fall_detection.apps.live",
        "--headless",
        "--backend",
        "cpu",
        "--model-root",
        str(BUNDLE_DIR),
        "--models",
        "pcspec_gru-6s",
        "--replay-capture",
        str(chunk_root),
        "--replay-speed",
        str(speed),
        "--output-dir",
        str(tmp_out_parent),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Replay failed (rc={proc.returncode}) for {chunk_root}:\n{proc.stderr}"
        )
    out_dirs = sorted(p for p in tmp_out_parent.iterdir() if p.is_dir())
    if not out_dirs:
        raise RuntimeError(f"No native-* output dir created under {tmp_out_parent}")
    preds = _read_jsonl(out_dirs[-1] / "predictions.jsonl")
    shutil.rmtree(tmp_out_parent, ignore_errors=True)
    return preds


def _replay_and_score_run_chunked(
    live_run_dir: Path,
    *,
    code: str,
    replay_speed: float = 1.25,
    replay_workers: int = 5,
    cal_threshold: float | None = None,
    cal_path: Path | None = None,
) -> tuple[
    float,
    bool,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Replay only target generations in low-RAM chunks, invert clock shift, and score."""
    live_preds = _read_jsonl(live_run_dir / "predictions.jsonl")
    live_trials = _read_csv(live_run_dir / "eval_trials.csv")

    # Map generation -> gateway journal directory (exact 16-hex run ID match)
    gen_to_gw: dict[int, Path] = {}
    gw_parent = live_run_dir / "transport/gateway"
    gw_dirs = sorted(p for p in gw_parent.iterdir() if p.is_dir())
    for row in live_preds:
        g = int(row["generation"])
        if g not in gen_to_gw and row.get("run") is not None:
            cand = gw_parent / f"{int(row['run']):016x}"
            if cand.is_dir():
                gen_to_gw[g] = cand
    for idx, p in enumerate(gw_dirs, 1):
        gen_to_gw.setdefault(idx, p)

    # Gather all target intervals (completed trials + calibration movements if cal run)
    intervals_by_gen: dict[int, list[tuple[int, int]]] = defaultdict(list)
    completed_trials = [r for r in live_trials if r["status"] == "completed"]
    for row in completed_trials:
        intervals_by_gen[int(row["generation"])].append(
            (int(row["begin_ns"]), int(row["end_ns"]))
        )

    cal_movements: list[tuple[dict[str, Any], int]] = []
    if cal_threshold is None and cal_path is not None and cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        for mv in cal.get("movements", []):
            raw_b, raw_e = int(mv["begin_ns"]), int(mv["end_ns"])
            mv_gens = sorted(
                {
                    int(r["generation"])
                    for r in live_preds
                    if int(r["start_ns"]) < raw_e and int(r["end_ns"]) > raw_b
                }
            )
            mv_gen = mv_gens[0] if mv_gens else 1
            cal_movements.append((mv, mv_gen))
            intervals_by_gen[mv_gen].append((raw_b, raw_e))

    stage_root = Path.home() / ".cache/radio_fall_agru_replay_stage"
    run_stage = stage_root / live_run_dir.name
    if run_stage.exists():
        shutil.rmtree(run_stage)
    chunks_by_gen: dict[int, list[dict[str, Any]]] = {}
    all_work: list[tuple[int, dict[str, Any]]] = []
    t_run_start = perf_counter()

    # Slice all needed generations of this run up front so one worker pool saturates all chunks
    for gen in sorted(intervals_by_gen):
        gw_dir = gen_to_gw[gen]
        chunks = _plan_generation_chunks(intervals_by_gen[gen])
        chunks_by_gen[gen] = chunks
        gen_stage = run_stage / f"g{gen:02d}"
        _slice_generation_chunks(live_run_dir, gw_dir, chunks, gen_stage)
        for c in chunks:
            all_work.append((gen, c))

    t_sliced = perf_counter() - t_run_start
    total_chunks = len(all_work)
    total_span_s = sum((c["slice_end"] - c["slice_start"]) / 1e9 for _, c in all_work)
    print(
        f"  [{code} | {live_run_dir.name}] Sliced {total_chunks} chunks ({total_span_s:.0f}s CSI) "
        f"across {len(chunks_by_gen)} gens in {t_sliced:.1f}s -> launching {min(replay_workers, total_chunks)} workers @ {replay_speed}x",
        flush=True,
    )

    # At speed=1.0x retry at most once if a random OS jitter triggers a stale window;
    # at >1.0x fall back cleanly to 1.0x once.
    speed_ladder = [replay_speed, 1.0] if replay_speed > 1.0 else [1.0, 1.0]

    def _exec_one_chunk(gen_num: int, c: dict[str, Any]) -> tuple[int, int, list[dict[str, Any]], int]:
        out_dir = run_stage / f"_out_g{gen_num:02d}_c{c['idx']:02d}"
        best_preds: list[dict[str, Any]] = []
        best_stale = 10**9
        for sp in speed_ladder:
            raw_preds = _run_native_replay_chunk(c["root"], out_dir, speed=sp)
            if not raw_preds:
                continue
            delta_chk = int(raw_preds[0]["start_ns"]) - int(c["first_capture_ns"])
            stale_cnt = sum(
                1
                for r in raw_preds
                if _is_stale_row(r)
                and (int(r["end_ns"]) - delta_chk) > c["active_start"]
                and (int(r["start_ns"]) - delta_chk) < c["active_end"]
            )
            if stale_cnt < best_stale:
                best_preds = raw_preds
                best_stale = stale_cnt
            if best_stale == 0:
                break
        shutil.rmtree(c["root"], ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        if not best_preds:
            raise RuntimeError(
                f"Empty predictions for {code} {live_run_dir.name} gen {gen_num} chunk {c['idx']}"
            )
        return gen_num, c["idx"], best_preds, best_stale

    results_map: dict[tuple[int, int], tuple[list[dict[str, Any]], int]] = {}
    max_w = max(1, min(replay_workers, total_chunks))
    done_cnt = 0
    total_stale_chunks = 0
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(_exec_one_chunk, g, c) for g, c in all_work]
        for fut in as_completed(futs):
            g_res, idx_res, raw_preds, stale_cnt = fut.result()
            results_map[(g_res, idx_res)] = (raw_preds, stale_cnt)
            done_cnt += 1
            total_stale_chunks += stale_cnt
            if done_cnt % 10 == 0 or done_cnt == total_chunks:
                print(
                    f"    [{code} | {live_run_dir.name}] progress {done_cnt}/{total_chunks} chunks "
                    f"({perf_counter() - t_run_start:.0f}s elapsed, stale={total_stale_chunks})",
                    flush=True,
                )

    shutil.rmtree(run_stage, ignore_errors=True)

    dedup_preds: list[dict[str, Any]] = []
    for gen in sorted(chunks_by_gen):
        chunks = chunks_by_gen[gen]
        for i, c in enumerate(chunks):
            raw_preds, _ = results_map[(gen, c["idx"])]
            # Exact inverse of feed::replay linear shift:
            # backend.rs anchors window 0 start_ns == first_ingested_capture_ns + delta
            delta = int(raw_preds[0]["start_ns"]) - int(c["first_capture_ns"])
            shifted: list[dict[str, Any]] = []
            for r in raw_preds:
                nr = dict(r)
                nr["generation"] = gen
                nr["start_ns"] = int(r["start_ns"]) - delta
                nr["center_ns"] = int(r["center_ns"]) - delta
                nr["end_ns"] = int(r["end_ns"]) - delta
                shifted.append(nr)
            c["preds"] = shifted

            # Deduplicate active-session telemetry across chunk boundaries via midpoints
            keep_lo = (
                (chunks[i - 1]["active_end"] + c["active_start"]) // 2
                if i > 0
                else c["active_start"] - 3_000_000_000
            )
            keep_hi = (
                (c["active_end"] + chunks[i + 1]["active_start"]) // 2
                if i + 1 < len(chunks)
                else c["active_end"] + 3_000_000_000
            )
            for r in shifted:
                if (
                    r["end_ns"] > c["active_start"]
                    and r["start_ns"] < c["active_end"]
                    and keep_lo <= r["center_ns"] < keep_hi
                ):
                    dedup_preds.append(r)

    def _chunk_preds_for(gen: int, b: int, e: int) -> list[dict[str, Any]]:
        for c in chunks_by_gen[gen]:
            if c["active_start"] <= b and e <= c["active_end"]:
                return [
                    r
                    for r in c["preds"]
                    if int(r["start_ns"]) < e and int(r["end_ns"]) > b
                ]
        raise RuntimeError(f"No owning chunk found for gen={gen} [{b}, {e}]")

    threshold = 0.5 if cal_threshold is None else cal_threshold
    calibrated = cal_threshold is not None
    cal_details: list[dict[str, Any]] = []

    if cal_threshold is None and cal_movements:
        cal_scores: list[float] = []
        for mv, mv_gen in cal_movements:
            b, e = int(mv["begin_ns"]), int(mv["end_ns"])
            present = [
                float(r["score"])
                for r in _chunk_preds_for(mv_gen, b, e)
                if r.get("score") is not None
            ]
            if present:
                mx = max(present)
                cal_scores.append(mx)
                cal_details.append(
                    {
                        "prompt": mv["prompt"],
                        "generation": mv_gen,
                        "score": mx,
                        "scored_windows": len(present),
                    }
                )
        if len(cal_scores) >= 10:
            threshold = install_threshold(cal_scores, TARGET_FALSE_POSITIVE_RATE)
            calibrated = True
        else:
            raise RuntimeError(
                f"Calibration alignment matched only {len(cal_scores)}/10 movements for {live_run_dir}"
            )

    scored_trials: list[dict[str, Any]] = []
    sc_diffs: list[int] = []
    for row in completed_trials:
        gen = int(row["generation"])
        b, e = int(row["begin_ns"]), int(row["end_ns"])
        matching = _chunk_preds_for(gen, b, e)
        pub, sc, peak, mean_s, max_run_cal, _, _, _, _ = _compute_run_stats(
            matching, threshold, 4, b
        )
        orig_sc = int(row["scored_windows"])
        sc_diffs.append(abs(sc - orig_sc))
        k_outcomes: dict[int, dict[str, Any]] = {}
        true_fall = row["true_label"] == "fall"
        for k_val in range(1, 7):
            _, _, _, _, _, _, det_k, _, d_k = _compute_run_stats(
                matching, threshold, k_val, b
            )
            k_outcomes[k_val] = {
                "detected": det_k,
                "outcome": _classify_outcome(true_fall, det_k),
                "delay_s": d_k,
            }
        _, _, _, _, _, det_uncal, _, _, _ = _compute_run_stats(matching, 0.50, 1, b)
        scored_trials.append(
            {
                "item_id": int(row["item_id"]),
                "name": row["name"],
                "activity_label": row["activity_label"],
                "true_label": row["true_label"],
                "equipment": row["equipment"],
                "status": "completed" if sc > 0 else "unknown",
                "published_windows": pub,
                "scored_windows": sc,
                "orig_scored_windows": orig_sc,
                "peak_score": peak,
                "mean_score": mean_s,
                "max_consecutive_hits": max_run_cal,
                "threshold": threshold,
                "calibrated": calibrated,
                "uncal_05_outcome": _classify_outcome(true_fall, det_uncal),
                "k": k_outcomes,
            }
        )

    dt_run = perf_counter() - t_run_start
    align_info = {
        "chunks": total_chunks,
        "elapsed_s": dt_run,
        "stale_windows": total_stale_chunks,
        "matched_trials": sum(1 for t in scored_trials if t["scored_windows"] > 0),
        "total_trials": len(scored_trials),
        "matched_cal_movements": len(cal_details),
        "median_abs_scored_win_diff": float(np.median(sc_diffs)) if sc_diffs else 0.0,
        "max_abs_scored_win_diff": int(max(sc_diffs)) if sc_diffs else 0,
    }
    print(
        f"  [{code} | {live_run_dir.name}] {total_chunks} chunks in {dt_run:.1f}s -> "
        f"trials={align_info['matched_trials']}/{align_info['total_trials']}, "
        f"cal={align_info['matched_cal_movements']}, "
        f"med|Δsc_win|={align_info['median_abs_scored_win_diff']:.1f} (max={align_info['max_abs_scored_win_diff']}), "
        f"stale={total_stale_chunks}",
        flush=True,
    )
    return threshold, calibrated, scored_trials, dedup_preds, cal_details, align_info


def _metrics_from_trials(trials: list[dict[str, Any]], k_val: int) -> dict[str, Any]:
    tp = sum(1 for r in trials if r["k"][k_val]["outcome"] == "TP")
    fn = sum(1 for r in trials if r["k"][k_val]["outcome"] == "FN")
    fp = sum(1 for r in trials if r["k"][k_val]["outcome"] == "FP")
    tn = sum(1 for r in trials if r["k"][k_val]["outcome"] == "TN")
    falls = tp + fn
    non_falls = fp + tn
    rec = tp / falls if falls else 0.0
    fpr = fp / non_falls if non_falls else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / (falls + non_falls) if (falls + non_falls) else 0.0
    delays = sorted(
        float(r["k"][k_val]["delay_s"])
        for r in trials
        if r["k"][k_val]["outcome"] == "TP" and r["k"][k_val]["delay_s"] is not None
    )
    y = [1 if r["true_label"] == "fall" else 0 for r in trials if r["peak_score"] is not None]
    scores = [float(r["peak_score"]) for r in trials if r["peak_score"] is not None]
    return {
        "n": len(trials),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": rec,
        "recall_ci95": list(wilson_ci(tp, falls)),
        "fpr": fpr,
        "fpr_ci95": list(wilson_ci(fp, non_falls)),
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
        "roc_auc": _roc_auc_exact(y, scores),
        "median_delay_s": statistics.median(delays) if delays else None,
        "p90_delay_s": (
            delays[min(len(delays) - 1, int(0.90 * (len(delays) - 1)))]
            if delays
            else None
        ),
    }


def run_phase3_live_replay(
    replay_speed: float = 1.25, replay_workers: int = 5
) -> dict[str, Any]:
    """Phase 3: Replay all 5 subjects (6 captures, 300 trials) through Rust NativeDetector."""
    print(
        f"\n=== PHASE 3: End-to-End Rust NativeDetector 5-Subject Live Replay "
        f"(speed={replay_speed}x, workers={replay_workers}) ===",
        flush=True,
    )
    replay_root = OUT_DIR / "replay"
    replay_root.mkdir(parents=True, exist_ok=True)

    per_subject_results: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    all_fe_ms: list[float] = []
    all_inf_ms: list[float] = []
    all_age_ms: list[float] = []
    align_checks: list[dict[str, Any]] = []
    total_pub = 0
    total_scored = 0
    total_stale = 0

    for spec in LIVE_SUBJECT_SPECS:
        code = spec["code"]
        group = spec["group"]
        code_slug = code.lower().replace(" ", "_")
        subj_out_dir = replay_root / code_slug
        if subj_out_dir.exists():
            shutil.rmtree(subj_out_dir)
        subj_out_dir.mkdir(parents=True, exist_ok=True)

        subj_trials_by_id: dict[int, dict[str, Any]] = {}
        subj_tau: float | None = None
        subj_calibrated = False
        subj_cal_details: list[dict[str, Any]] = []
        subj_dedup_preds: list[dict[str, Any]] = []
        subj_pub = 0
        subj_scored = 0
        subj_stale = 0
        subj_fe_ms: list[float] = []
        subj_inf_ms: list[float] = []
        subj_age_ms: list[float] = []

        for run_rel in spec["runs"]:
            live_dir = DETECTOR_ROOT / run_rel
            is_cal_run = run_rel == spec["cal_run"]
            tau, cal_ok, run_trials, rep_preds, cal_det, align_info = (
                _replay_and_score_run_chunked(
                    live_dir,
                    code=code,
                    replay_speed=replay_speed,
                    replay_workers=replay_workers,
                    cal_threshold=None if is_cal_run else subj_tau,
                    cal_path=(live_dir / "calibration.json") if is_cal_run else None,
                )
            )
            align_checks.append({"subject_code": code, **align_info})
            if is_cal_run:
                subj_tau = tau
                subj_calibrated = cal_ok
                subj_cal_details = cal_det

            for tr in run_trials:
                tr["subject_code"] = code
                tr["subject_group"] = group
                iid = tr["item_id"]
                if iid not in subj_trials_by_id or tr["status"] == "completed":
                    subj_trials_by_id[iid] = tr

            subj_dedup_preds.extend(rep_preds)
            for r in rep_preds:
                subj_pub += 1
                if _is_stale_row(r):
                    subj_stale += 1
                if r.get("score") is not None:
                    subj_scored += 1
                    tm = r.get("timings") or {}
                    if "front_end_ns" in tm:
                        subj_fe_ms.append(tm["front_end_ns"] / 1e6)
                    if "inference_ns" in tm:
                        subj_inf_ms.append(tm["inference_ns"] / 1e6)
                    if "publication_age_ns" in tm:
                        subj_age_ms.append(tm["publication_age_ns"] / 1e6)

        # Persist anonymized clock-aligned replay predictions for auditability
        pred_out = subj_out_dir / f"{code_slug}_predictions.jsonl"
        with pred_out.open("w", encoding="utf-8") as pf:
            for r in subj_dedup_preds:
                pf.write(json.dumps(r) + "\n")

        subj_trials = [subj_trials_by_id[i] for i in sorted(subj_trials_by_id)]
        assert len(subj_trials) == 60, f"{code}: expected 60 trials, got {len(subj_trials)}"
        all_trials.extend(subj_trials)
        all_fe_ms.extend(subj_fe_ms)
        all_inf_ms.extend(subj_inf_ms)
        all_age_ms.extend(subj_age_ms)
        total_pub += subj_pub
        total_scored += subj_scored
        total_stale += subj_stale

        m1 = _metrics_from_trials(subj_trials, 1)
        m4 = _metrics_from_trials(subj_trials, 4)
        per_subject_results.append(
            {
                "subject_code": code,
                "group": group,
                "calibrated": subj_calibrated,
                "tau": subj_tau,
                "calibration_movements": subj_cal_details,
                "stream_published": subj_pub,
                "stream_scored": subj_scored,
                "stream_coverage_rate": subj_scored / max(1, subj_pub),
                "stream_stale": subj_stale,
                "k1": m1,
                "k4": m4,
                "fe_median_ms": float(np.median(subj_fe_ms)) if subj_fe_ms else None,
                "inf_median_ms": float(np.median(subj_inf_ms)) if subj_inf_ms else None,
                "age_median_ms": float(np.median(subj_age_ms)) if subj_age_ms else None,
            }
        )
        print(
            f"  => {code} ({group}, τ={subj_tau:.4f}, cov={100*subj_scored/max(1,subj_pub):.1f}%): "
            f"k=1 Rec={100*m1['recall']:.1f}% FPR={100*m1['fpr']:.1f}% | "
            f"k=4 Rec={100*m4['recall']:.1f}% FPR={100*m4['fpr']:.1f}% F1={m4['f1']:.3f} AUC={m4['roc_auc']:.4f}",
            flush=True,
        )

    # Clean up temporary staging directory
    shutil.rmtree(Path.home() / ".cache/radio_fall_agru_replay_stage", ignore_errors=True)

    returning_trials = [t for t in all_trials if t["subject_group"] == "returning"]
    unseen_trials = [t for t in all_trials if t["subject_group"] == "unseen"]

    # Uncalibrated tau=0.50 (k=1)
    uncal_tp = sum(1 for r in all_trials if r["uncal_05_outcome"] == "TP")
    uncal_fn = sum(1 for r in all_trials if r["uncal_05_outcome"] == "FN")
    uncal_fp = sum(1 for r in all_trials if r["uncal_05_outcome"] == "FP")
    uncal_tn = sum(1 for r in all_trials if r["uncal_05_outcome"] == "TN")
    uncal_rec = uncal_tp / max(1, uncal_tp + uncal_fn)
    uncal_fpr = uncal_fp / max(1, uncal_fp + uncal_tn)
    uncal_prec = uncal_tp / max(1, uncal_tp + uncal_fp)

    # Debounce sweep k=1..6
    debounce_sweep = {
        f"k={k}": _metrics_from_trials(all_trials, k) for k in range(1, 7)
    }

    # Per-activity breakdown at k=1 & k=4
    by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in all_trials:
        by_act[t["activity_label"]].append(t)
    per_activity = {}
    for act in sorted(by_act):
        grp = by_act[act]
        n = len(grp)
        k1_hits = sum(1 for r in grp if r["k"][1]["detected"])
        k4_hits = sum(1 for r in grp if r["k"][4]["detected"])
        peaks = [float(r["peak_score"]) for r in grp if r["peak_score"] is not None]
        per_activity[act] = {
            "true_label": grp[0]["true_label"],
            "n": n,
            "k1_alarm": k1_hits,
            "k1_rate": k1_hits / n,
            "k4_alarm": k4_hits,
            "k4_rate": k4_hits / n,
            "median_peak": float(np.median(peaks)) if peaks else None,
        }

    # Fall direction breakdown
    dir_stats: dict[str, dict[str, Any]] = {}
    for d_key in ("back", "front", "side"):
        sub = [
            r
            for r in all_trials
            if r["true_label"] == "fall" and f"-> {d_key}" in r["name"]
        ]
        n = len(sub)
        tp1 = sum(1 for r in sub if r["k"][1]["outcome"] == "TP")
        tp4 = sum(1 for r in sub if r["k"][4]["outcome"] == "TP")
        dir_stats[d_key] = {
            "n": n,
            "k1_tp": tp1,
            "k1_recall": tp1 / max(1, n),
            "k4_tp": tp4,
            "k4_recall": tp4 / max(1, n),
        }

    # Macro stats across N=5 subjects (k=4)
    macro_k4 = {}
    for metric in ("recall", "fpr", "precision", "f1", "accuracy", "roc_auc"):
        vals = [float(s["k4"][metric]) for s in per_subject_results]
        m, sd = _mean_sd(vals)
        macro_k4[metric] = {"mean": m, "sd": sd}

    replay_summary = {
        "model": "LightweightAttentionGRU (Kang, Kim & Toh, 2025)",
        "total_trials": len(all_trials),
        "uncalibrated_05_k1": {
            "tp": uncal_tp,
            "fn": uncal_fn,
            "fp": uncal_fp,
            "tn": uncal_tn,
            "recall": uncal_rec,
            "fpr": uncal_fpr,
            "precision": uncal_prec,
        },
        "cohorts": {
            "returning": {
                "k1": _metrics_from_trials(returning_trials, 1),
                "k4": _metrics_from_trials(returning_trials, 4),
            },
            "unseen": {
                "k1": _metrics_from_trials(unseen_trials, 1),
                "k4": _metrics_from_trials(unseen_trials, 4),
            },
            "overall": {
                "k1": _metrics_from_trials(all_trials, 1),
                "k4": _metrics_from_trials(all_trials, 4),
            },
        },
        "macro_k4": macro_k4,
        "per_subject": per_subject_results,
        "debounce_sweep": debounce_sweep,
        "per_activity": per_activity,
        "fall_directions": dir_stats,
        "alignment_checks": align_checks,
        "telemetry": {
            "total_published_windows": total_pub,
            "total_scored_windows": total_scored,
            "total_stale_windows": total_stale,
            "front_end_median_ms": float(np.median(all_fe_ms)) if all_fe_ms else None,
            "front_end_p90_ms": float(np.quantile(all_fe_ms, 0.90)) if all_fe_ms else None,
            "inference_median_ms": float(np.median(all_inf_ms)) if all_inf_ms else None,
            "inference_p90_ms": float(np.quantile(all_inf_ms, 0.90)) if all_inf_ms else None,
            "total_compute_median_ms": (
                float(np.median(all_fe_ms) + np.median(all_inf_ms))
                if (all_fe_ms and all_inf_ms)
                else None
            ),
            "publication_age_median_ms": float(np.median(all_age_ms)) if all_age_ms else None,
        },
    }
    (OUT_DIR / "live_replay_5subjects_summary.json").write_text(
        json.dumps(replay_summary, indent=2) + "\n", encoding="utf-8"
    )
    ov4 = replay_summary["cohorts"]["overall"]["k4"]
    un4 = replay_summary["cohorts"]["unseen"]["k4"]
    print(
        f"\n5-Subject Live Replay Overall (k=4, 300 trials): "
        f"Recall={100*ov4['recall']:.1f}% ({ov4['tp']}/120, CI95=[{100*ov4['recall_ci95'][0]:.1f}%, {100*ov4['recall_ci95'][1]:.1f}%]) | "
        f"FPR={100*ov4['fpr']:.1f}% ({ov4['fp']}/180, CI95=[{100*ov4['fpr_ci95'][0]:.1f}%, {100*ov4['fpr_ci95'][1]:.1f}%]) | "
        f"Prec={100*ov4['precision']:.1f}% | F1={ov4['f1']:.3f} | AUC={ov4['roc_auc']:.4f}\n"
        f"Unseen Cohort (Subjek E, F, 120 trials, k=4): "
        f"Recall={100*un4['recall']:.1f}% ({un4['tp']}/48) | FPR={100*un4['fpr']:.1f}% ({un4['fp']}/72) | "
        f"F1={un4['f1']:.3f} | AUC={un4['roc_auc']:.4f}\n"
        f"Rust Replay Telemetry: FE={replay_summary['telemetry']['front_end_median_ms']:.2f} ms + "
        f"ONNX={replay_summary['telemetry']['inference_median_ms']:.2f} ms = "
        f"{replay_summary['telemetry']['total_compute_median_ms']:.2f} ms/hop "
        f"(stale={total_stale})",
        flush=True,
    )
    return replay_summary


def write_anonymized_markdown_report(
    lopo_sum: dict[str, Any] | None,
    full_rep: dict[str, Any] | None,
    replay_sum: dict[str, Any] | None,
) -> Path:
    """Write a completely anonymized Markdown ground-truth summary (Subjek A-F only)."""
    lines: list[str] = [
        "# Hasil Implementasi & Evaluasi Lightweight Attention-GRU (Kang, Kim & Toh, 2025)",
        "",
        "- **Model Klasifier (As-Is):** Lightweight Attention-GRU (1-layer GRU 128 unit + Self-Attention dimensi 32 + Linear, *pruning* `s = 0,9, k = 0,7` + *fine-tuning*) sesuai Kang, Kim & Toh (2025), *Sensors* 25(5):1547 (`DOI: 10.3390/s25051547`).",
        "- **Praproses & Front-End (Utuh):** 1 TX 4 RX `ESP32-C5` 5 GHz Kanal 44 HE20 @ 120 Hz -> Hampel 0,5 s -> diferensiasi bertanda -> normalisasi *z-score* -> spektrogram PCA 5 komponen + *masked Hann STFT* `[B, 83, 65]` (adaptasi *FallDeFi*, Palipana et al., 2017).",
        "- **Privasi:** Seluruh subjek dianonimkan sebagai `Subjek A` hingga `Subjek F`.",
        "",
    ]

    if lopo_sum:
        pre = lopo_sum["pre_prune"]["overall"]
        post = lopo_sum["pruned_finetuned"]["overall"]
        fl = lopo_sum["flops"]
        lines.extend(
            [
                "## 1. Evaluasi 4-Fold LOPO (4 Subjek x 5 Seed = 20 Eksekusi)",
                "",
                "| Tahap Model | Total / Aktif Params | GFLOPs | Attempt ROC-AUC | Attempt PR-AUC | Action Win AUC | Calibrated Recall (FPR) | Rec @ 10% FPR | Attempt F1 @0,5 | Alarm RA @0,5 (ep/jam) | Empty / Idle @0,5 |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| Sebelum *Pruning* | 86.945 / 86.945 | {fl['gflops']:.4f} | {pre['attempt_auc']['mean']:.4f} ± {pre['attempt_auc']['sd']:.4f} | {pre['attempt_pr_auc']['mean']:.4f} ± {pre['attempt_pr_auc']['sd']:.4f} | {pre['action_window_auc']['mean']:.4f} | {pre['calibrated_recall']['mean']:.4f} ({pre['calibrated_fpr']['mean']:.4f}) | {pre['recall_at_fpr10']['mean']:.4f} | {pre['attempt_f1_05']['mean']:.4f} | {100*pre['ra_alarmed_05']['mean']:.2f}% ({pre['ra_ep_hr_05']['mean']:.1f}) | {100*pre['empty_alarmed_05']['mean']:.2f}% / {100*pre['idle_alarmed_05']['mean']:.2f}% |",
                f"| Setelah *Pruning + Fine-Tuning* | 86.945 / {post['nonzero_params']['mean']:.0f} ({100*post['sparsity']['mean']:.1f}% *pruned*) | {fl['gflops']:.4f} | **{post['attempt_auc']['mean']:.4f} ± {post['attempt_auc']['sd']:.4f}** | {post['attempt_pr_auc']['mean']:.4f} ± {post['attempt_pr_auc']['sd']:.4f} | {post['action_window_auc']['mean']:.4f} | **{post['calibrated_recall']['mean']:.4f}** ({post['calibrated_fpr']['mean']:.4f}) | {post['recall_at_fpr10']['mean']:.4f} | {post['attempt_f1_05']['mean']:.4f} | {100*post['ra_alarmed_05']['mean']:.2f}% ({post['ra_ep_hr_05']['mean']:.1f}) | {100*post['empty_alarmed_05']['mean']:.2f}% / {100*post['idle_alarmed_05']['mean']:.2f}% |",
                "",
                "### Rincian LOPO per Subjek (Setelah *Pruning + Fine-Tuning*, 5 Seed)",
                "",
                "| Subjek Uji | Attempt ROC-AUC | Attempt PR-AUC | 10-Mov Calibrated Recall (FPR) | Recall @ 10% FPR | Attempt F1 @0,5 | Alarm RA @0,5 (ep/jam) | Empty / Idle @0,5 |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for code, d in lopo_sum["pruned_finetuned"]["per_subject"].items():
            lines.append(
                f"| {code} | {d['attempt_auc_mean']:.4f} ± {d['attempt_auc_sd']:.4f} | {d['attempt_pr_auc_mean']:.4f} | "
                f"{d['calibrated_recall_mean']:.4f} ({d['calibrated_fpr_mean']:.4f}) | {d['recall_at_fpr10_mean']:.4f} | "
                f"{d['attempt_f1_05_mean']:.4f} | {100*d['ra_alarmed_05_mean']:.2f}% ({d['ra_ep_hr_05_mean']:.1f}) | "
                f"{100*d['empty_alarmed_05_mean']:.2f}% / {100*d['idle_alarmed_05_mean']:.2f}% |"
            )
        lines.append("")

    if full_rep:
        br = full_rep["full_10ds_best_row"]
        lines.extend(
            [
                "## 2. Pelatihan Penuh 10 Dataset, Ekspor ONNX, Paritas Numerik & Latensi CPU",
                "",
                f"- **Seed Terpilih (terbaik pada `val_balanced_log_loss`):** `{full_rep['selected_seed']}` (`val_bll = {br['post_val_bll']:.4f}`, *Cued Attempt ROC-AUC* = `{br['cued_attempt_auc']:.4f}`, *Test Window Acc* = `{100*br['test_accuracy']:.2f}%`, `empty_room` = `{100*br['empty_alarmed_05']:.2f}%`, `idle` = `{100*br['idle_alarmed_05']:.2f}%`).",
                f"- **Kompleksitas Model:** `{br['total_params']:,}` total parameter, **`{br['nonzero_params']:,}` parameter aktif** setelah *pruning* (`{100*br['sparsity']:.1f}%` *sparsity*), `{full_rep['flops']['gflops']:.4f}` GFLOPs (`{full_rep['flops']['mflops']:.2f}` MFLOPs), ukuran berkas ONNX **`{full_rep['onnx_bytes']:,}` byte** (`{full_rep['onnx_bytes']/1024:.1f}` KB).",
                f"- **Hash Integritas:** ONNX SHA-256 `{full_rep['onnx_sha256']}`, Normalizer SHA-256 `{full_rep['normalizer_sha256']}`.",
                f"- **Paritas Numerik:** Selisih *logit* maksimum PyTorch vs ONNX = **`{full_rep['max_onnx_vs_torch_logit_err']:.3e}`**; selisih *logit* ujung-ke-ujung Rust `PcSpectrumFrontEnd` -> ONNX vs PyTorch = **`{full_rep['max_rust_frontend_onnx_logit_err']:.3e}`**.",
                f"- **Latensi Komputasi CPU (300 pemanggilan batch=1, 4 thread):** Rust `PcSpectrumFrontEnd` median `{full_rep['rust_frontend_median_ms']:.3f}` ms (p90 `{full_rep['rust_frontend_p90_ms']:.3f}` ms) + ONNX CPU median **`{full_rep['cpu_onnx_median_ms']:.3f}` ms** (p90 `{full_rep['cpu_onnx_p90_ms']:.3f}` ms) = total **`{full_rep['offline_total_median_ms']:.3f}` ms/hop**.",
                "",
            ]
        )

    if replay_sum:
        ov1 = replay_sum["cohorts"]["overall"]["k1"]
        ov4 = replay_sum["cohorts"]["overall"]["k4"]
        ret4 = replay_sum["cohorts"]["returning"]["k4"]
        uns4 = replay_sum["cohorts"]["unseen"]["k4"]
        tel = replay_sum["telemetry"]
        uncal = replay_sum["uncalibrated_05_k1"]
        lines.extend(
            [
                "## 3. Pengujian Integrasi Sistem pada Aliran CSI Rekaman (5 Subjek, 300 Percobaan)",
                "",
                "| Kohort | Mode | Recall (95% CI Wilson) | FPR (95% CI Wilson) | Precision | F1-Score | Akurasi | Attempt ROC-AUC | Median Delay |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| Returning (N=3: Subjek A, B, C; 180 uji) | `k=4` | {100*ret4['recall']:.1f}% ({ret4['tp']}/72) [{100*ret4['recall_ci95'][0]:.1f}%; {100*ret4['recall_ci95'][1]:.1f}%] | {100*ret4['fpr']:.1f}% ({ret4['fp']}/108) [{100*ret4['fpr_ci95'][0]:.1f}%; {100*ret4['fpr_ci95'][1]:.1f}%] | {100*ret4['precision']:.1f}% | {ret4['f1']:.3f} | {100*ret4['accuracy']:.1f}% | {ret4['roc_auc']:.4f} | {ret4['median_delay_s']:.2f} s |",
                f"| Unseen (N=2: Subjek E, F; 120 uji) | `k=4` | {100*uns4['recall']:.1f}% ({uns4['tp']}/48) [{100*uns4['recall_ci95'][0]:.1f}%; {100*uns4['recall_ci95'][1]:.1f}%] | {100*uns4['fpr']:.1f}% ({uns4['fp']}/72) [{100*uns4['fpr_ci95'][0]:.1f}%; {100*uns4['fpr_ci95'][1]:.1f}%] | {100*uns4['precision']:.1f}% | {uns4['f1']:.3f} | {100*uns4['accuracy']:.1f}% | {uns4['roc_auc']:.4f} | {uns4['median_delay_s']:.2f} s |",
                f"| Keseluruhan (N=5; 300 uji) | `k=1` | {100*ov1['recall']:.1f}% ({ov1['tp']}/120) [{100*ov1['recall_ci95'][0]:.1f}%; {100*ov1['recall_ci95'][1]:.1f}%] | {100*ov1['fpr']:.1f}% ({ov1['fp']}/180) [{100*ov1['fpr_ci95'][0]:.1f}%; {100*ov1['fpr_ci95'][1]:.1f}%] | {100*ov1['precision']:.1f}% | {ov1['f1']:.3f} | {100*ov1['accuracy']:.1f}% | {ov1['roc_auc']:.4f} | {ov1['median_delay_s']:.2f} s |",
                f"| **Keseluruhan (N=5; 300 uji)** | **`k=4`** | **{100*ov4['recall']:.1f}% ({ov4['tp']}/120)** [{100*ov4['recall_ci95'][0]:.1f}%; {100*ov4['recall_ci95'][1]:.1f}%] | **{100*ov4['fpr']:.1f}% ({ov4['fp']}/180)** [{100*ov4['fpr_ci95'][0]:.1f}%; {100*ov4['fpr_ci95'][1]:.1f}%] | **{100*ov4['precision']:.1f}%** | **{ov4['f1']:.3f}** | **{100*ov4['accuracy']:.1f}%** | **{ov4['roc_auc']:.4f}** | **{ov4['median_delay_s']:.2f} s** |",
                "",
                "### Rincian per Subjek (`k = 4`, 60 Percobaan per Subjek)",
                "",
                "| Subjek | Kohort | Ambang Kalibrasi (τ) | Cakupan Stream | Recall (TP/24) | FPR (FP/36) | Precision | F1 | Akurasi | Attempt AUC | Median Delay |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in replay_sum["per_subject"]:
            m4 = s["k4"]
            lines.append(
                f"| {s['subject_code']} | {s['group']} | {s['tau']:.4f} | {100*s['stream_coverage_rate']:.1f}% | "
                f"{100*m4['recall']:.1f}% ({m4['tp']}/24) | {100*m4['fpr']:.1f}% ({m4['fp']}/36) | "
                f"{100*m4['precision']:.1f}% | {m4['f1']:.3f} | {100*m4['accuracy']:.1f}% | "
                f"{m4['roc_auc']:.4f} | {m4['median_delay_s']:.2f} s |"
            )

        lines.extend(
            [
                "",
                "### Pengaruh Kalibrasi 10 Gerakan dan Debounce `k = 1..6` (300 Percobaan)",
                "",
                "| Pengaturan Operasi | Recall | FPR | Precision | F1 | Akurasi |",
                "| --- | :---: | :---: | :---: | :---: | :---: |",
                f"| Tanpa kalibrasi (τ = 0,50, k=1) | {100*uncal['recall']:.1f}% ({uncal['tp']}/120) | {100*uncal['fpr']:.1f}% ({uncal['fp']}/180) | {100*uncal['precision']:.1f}% | - | - |",
            ]
        )
        for k_val in range(1, 7):
            mk = replay_sum["debounce_sweep"][f"k={k_val}"]
            lines.append(
                f"| Terkalibrasi + `k={k_val}` ({0.25*k_val:.2f} s) | {100*mk['recall']:.1f}% ({mk['tp']}/120) | {100*mk['fpr']:.1f}% ({mk['fp']}/180) | {100*mk['precision']:.1f}% | {mk['f1']:.3f} | {100*mk['accuracy']:.1f}% |"
            )

        lines.extend(
            [
                "",
                "### Rincian per Aktivitas (300 Percobaan, `k = 1` dan `k = 4`)",
                "",
                "| Aktivitas | Label | N | Alarm `k=1` | Alarm `k=4` | Median Peak Score |",
                "| --- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for act, ad in replay_sum["per_activity"].items():
            mp = f"{ad['median_peak']:.4f}" if ad["median_peak"] is not None else "-"
            lines.append(
                f"| `{act}` | {ad['true_label']} | {ad['n']} | "
                f"{ad['k1_alarm']}/{ad['n']} ({100*ad['k1_rate']:.1f}%) | "
                f"{ad['k4_alarm']}/{ad['n']} ({100*ad['k4_rate']:.1f}%) | {mp} |"
            )

        lines.extend(
            [
                "",
                "### Rincian Recall berdasarkan Arah Jatuh (`k = 1` dan `k = 4`)",
                "",
                "| Arah Jatuh | N | Recall `k=1` | Recall `k=4` |",
                "| --- | :---: | :---: | :---: |",
            ]
        )
        for d_key in ("back", "front", "side"):
            dd = replay_sum["fall_directions"][d_key]
            lines.append(
                f"| `{d_key}` | {dd['n']} | "
                f"{dd['k1_tp']}/{dd['n']} ({100*dd['k1_recall']:.1f}%) | "
                f"{dd['k4_tp']}/{dd['n']} ({100*dd['k4_recall']:.1f}%) |"
            )

        lines.extend(
            [
                "",
                "### Telemetri Komputasi Waktu Nyata Rust `NativeDetector` (CPU)",
                "",
                f"- Total jendela terpublikasi: `{tel['total_published_windows']:,}` | Jendela ternilai: `{tel['total_scored_windows']:,}` | Jendela *stale*: `{tel['total_stale_windows']}`.",
                f"- Waktu praproses *front-end* Rust: median `{tel['front_end_median_ms']:.2f}` ms (p90 `{tel['front_end_p90_ms']:.2f}` ms).",
                f"- Waktu inferensi ONNX CPU: median **`{tel['inference_median_ms']:.2f}` ms** (p90 `{tel['inference_p90_ms']:.2f}` ms).",
                f"- Total komputasi per langkah 250 ms: median **`{tel['total_compute_median_ms']:.2f}` ms** (`{100*tel['total_compute_median_ms']/250:.2f}%` dari anggaran 250 ms).",
                "",
            ]
        )

    out_md = OUT_DIR / "ATTENTION_GRU_RESULTS.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Lightweight Attention-GRU (Kang et al., 2025) pipeline."
    )
    parser.add_argument(
        "--phase",
        choices=("all", "1", "2", "12", "3"),
        default="all",
        help="Which phase to execute: 1=LOPO, 2=full+ONNX, 12=phases 1+2, 3=5-subject stream replay, all=1+2+3 (default: all)",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "lopo", "full", "replay"),
        default=None,
        help="Alias for --phase (all->all, lopo->1, full->2, replay->3)",
    )
    parser.add_argument(
        "--replay-speed",
        type=float,
        default=1.25,
        help="Replay speed multiplier for Phase 3 Rust NativeDetector replay (default: 1.25)",
    )
    parser.add_argument(
        "--replay-workers",
        type=int,
        default=5,
        help="Parallel chunk workers for Phase 3 replay (default: 5)",
    )
    args = parser.parse_args()
    if args.stage is not None:
        args.phase = {"all": "all", "lopo": "1", "full": "2", "replay": "3"}[args.stage]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    lopo_sum = None
    full_rep = None
    replay_sum = None

    if args.phase in ("all", "1", "2", "12"):
        front_end = PCSpectrumFrontEnd().to(device).eval()
        base_split, bursts, seg_hours = load_base_split_and_bursts()
        fold_caches = None
        full_cache = None
        if args.phase in ("all", "1", "12"):
            fold_caches, _, full_cache = build_all_fold_caches(
                base_split, bursts, front_end, device
            )
        if args.phase in ("all", "1", "12"):
            lopo_sum = run_phase1_lopo(
                base_split, bursts, seg_hours, front_end, device, fold_caches=fold_caches
            )
        if args.phase in ("all", "2", "12"):
            full_rep = run_phase2_full_and_onnx(
                base_split, bursts, seg_hours, front_end, device, full_cache=full_cache
            )

    if args.phase in ("all", "3"):
        replay_sum = run_phase3_live_replay(
            replay_speed=args.replay_speed, replay_workers=args.replay_workers
        )

    # Reload previously computed JSONs if running a partial phase so report stays complete
    if lopo_sum is None and (OUT_DIR / "lopo_attention_gru_summary.json").is_file():
        lopo_sum = json.loads(
            (OUT_DIR / "lopo_attention_gru_summary.json").read_text(encoding="utf-8")
        )
    if full_rep is None and (OUT_DIR / "full_10ds/manifest.json").is_file():
        full_rep = json.loads(
            (OUT_DIR / "full_10ds/manifest.json").read_text(encoding="utf-8")
        )
    if replay_sum is None and (OUT_DIR / "live_replay_5subjects_summary.json").is_file():
        replay_sum = json.loads(
            (OUT_DIR / "live_replay_5subjects_summary.json").read_text(encoding="utf-8")
        )

    md_path = write_anonymized_markdown_report(lopo_sum, full_rep, replay_sum)
    print(f"\nSaved anonymized summary report: {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
