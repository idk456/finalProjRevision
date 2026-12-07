#!/usr/bin/env python3
"""
Experiment 02 — Generalization Across Unused CRLA Grade-Language Assessment Blocks
===================================================================================
Evaluates whether fixed school-level Hellinger K=2 cluster assignments (constructed
from primary blocks g1_mt, g2_fil, and g3_eng) explain Hellinger-space compositional
variation in three unused CRLA 2025–2026 grade-language assessment blocks:
  - Grade 2 Mother Tongue (g2_mt)
  - Grade 3 Mother Tongue (g3_mt)
  - Grade 3 Filipino (g3_fil)

Methodological safeguards:
  - Fixed authoritative Hellinger K=2 labels (never refit on held-out blocks).
  - Exact zero preservation on raw block proportions (no pseudocounts, GBM, or CLR).
  - Separate block-by-block evaluation (never pooled into a new composite).
  - Tie-preserving threshold reconstruction for AGL-only and equal-spaced ordinal
    baselines (no arbitrary tie-breaking to force exact cluster sizes).
  - School-level paired bootstrap resampling (whole 5-band school vectors resampled
    together) with explicit tracking of degenerate replicates (e.g., TSS == 0 or
    empty groups).
  - Strictly read-only access to all raw input and upstream artifact files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants & Schema Definitions
# ---------------------------------------------------------------------------

BAND_SUFFIXES: List[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

BAND_LABELS_SHORT: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

PRIMARY_DENOM_COL = "n_test_takers"
PRIMARY_BAND_COLS: List[str] = [
    f"school_{suffix}_total" for suffix in BAND_SUFFIXES
]

HELDOUT_BLOCKS: Dict[str, Dict[str, Any]] = {
    "g2_mt": {
        "label": "Grade 2 Mother Tongue",
        "total_col": "g2_mt_total",
        "band_cols": [f"g2_mt_{suffix}" for suffix in BAND_SUFFIXES],
    },
    "g3_mt": {
        "label": "Grade 3 Mother Tongue",
        "total_col": "g3_mt_total",
        "band_cols": [f"g3_mt_{suffix}" for suffix in BAND_SUFFIXES],
    },
    "g3_fil": {
        "label": "Grade 3 Filipino",
        "total_col": "g3_fil_total",
        "band_cols": [f"g3_fil_{suffix}" for suffix in BAND_SUFFIXES],
    },
}

# Historical reference threshold reported from Phase 03 (logged for provenance only)
PHASE03_REFERENCE_AGL_TAU = 0.1081081081081081
ORDINAL_WEIGHTS = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
REGION_CANDIDATE_COLS = ["region", "Region", "REGION", "reg_name", "region_name"]


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure dual console + file logger."""
    logger = logging.getLogger("exp02_heldout_block_generalization")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def normalize_id_series(series: pd.Series) -> pd.Series:
    """Normalize school identifier values consistently across input and assignment tables."""
    s = series.astype(str).str.strip()
    # Handle float-formatted integer IDs (e.g., '100001.0' -> '100001')
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def detect_region_column(df: pd.DataFrame, explicit_col: Optional[str]) -> Optional[str]:
    """Resolve region column if provided or present among standard column names."""
    if explicit_col:
        if explicit_col not in df.columns:
            raise ValueError(
                f"Specified --region-col '{explicit_col}' not found in input columns."
            )
        return explicit_col
    for cand in REGION_CANDIDATE_COLS:
        if cand in df.columns:
            return cand
    return None


# ---------------------------------------------------------------------------
# Baseline Threshold Reconstruction (Tie-Preserving)
# ---------------------------------------------------------------------------

def find_tie_preserving_threshold(
    scores: np.ndarray,
    target_low_count: int,
    low_group_label: str,
    high_group_label: str,
) -> Dict[str, Any]:
    """
    Construct a binary partition from a continuous/discrete 1D score without
    arbitrarily splitting tied schools.

    Evaluates every candidate split point between sorted unique score values
    (plus boundary extremes) under `score <= tau` vs `score < tau` (which are
    equivalent when tau is chosen from unique observed scores) and selects the
    threshold whose resulting low-group size is closest to `target_low_count`.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot determine threshold on empty score array.")

    unique_vals = np.unique(scores)
    best_cfg: Optional[Dict[str, Any]] = None

    # Candidate rule 1: score < min(unique_vals) -> 0 in low group
    # Candidate rules: score <= u for each u in unique_vals
    candidates: List[Tuple[str, float, np.ndarray]] = [
        ("<", float(unique_vals[0]), scores < unique_vals[0])
    ]
    for u in unique_vals:
        candidates.append(("<=", float(u), scores <= u))

    for op, tau, mask_low in candidates:
        low_count = int(mask_low.sum())
        high_count = int(n - low_count)
        # Skip degenerate all-in-one-group splits unless no non-degenerate split exists
        is_degenerate = (low_count == 0) or (high_count == 0)
        size_diff = abs(low_count - target_low_count)
        tie_count_at_tau = int(np.sum(np.isclose(scores, tau, rtol=0.0, atol=1e-15)))

        key = (is_degenerate, size_diff, tie_count_at_tau)
        if best_cfg is None or key < best_cfg["_sort_key"]:
            labels = np.where(mask_low, low_group_label, high_group_label)
            best_cfg = {
                "_sort_key": key,
                "operator": op,
                "threshold": float(tau),
                "target_low_count": int(target_low_count),
                "achieved_low_count": low_count,
                "achieved_high_count": high_count,
                "size_discrepancy": int(low_count - target_low_count),
                "tie_count_at_threshold": tie_count_at_tau,
                "labels": labels,
            }

    assert best_cfg is not None
    del best_cfg["_sort_key"]
    return best_cfg


# ---------------------------------------------------------------------------
# Held-Out Block Preparation & Validation
# ---------------------------------------------------------------------------

def prepare_heldout_block(
    cohort_df: pd.DataFrame,
    block_key: str,
    block_spec: Dict[str, Any],
    school_id_col: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and extract school-level compositions for a single unused block.
    Preserves exact zeros; applies no zero replacement or transformation.
    Excludes schools with missing, invalid, or zero block totals.
    """
    total_col = block_spec["total_col"]
    band_cols = block_spec["band_cols"]

    missing_cols = [c for c in [total_col] + band_cols if c not in cohort_df.columns]
    if missing_cols:
        raise KeyError(
            f"Block '{block_key}' is missing required columns: {missing_cols}"
        )

    n_cohort = len(cohort_df)
    raw_total = pd.to_numeric(cohort_df[total_col], errors="coerce")
    raw_bands = cohort_df[band_cols].apply(pd.to_numeric, errors="coerce")

    nan_mask = raw_total.isna() | raw_bands.isna().any(axis=1)
    n_nan = int(nan_mask.sum())

    # Fill NaNs temporarily with -1 for integer/non-negativity checks
    total_vals = raw_total.fillna(-1.0).to_numpy(dtype=np.float64)
    band_vals = raw_bands.fillna(-1.0).to_numpy(dtype=np.float64)

    neg_mask = (~nan_mask.to_numpy()) & (
        (total_vals < 0.0) | (band_vals < 0.0).any(axis=1)
    )
    n_negative = int(neg_mask.sum())

    band_sum = band_vals.sum(axis=1)
    sum_mismatch_mask = (
        (~nan_mask.to_numpy())
        & (~neg_mask)
        & (~np.isclose(band_sum, total_vals, rtol=0.0, atol=1e-6))
    )
    n_sum_mismatch = int(sum_mismatch_mask.sum())

    zero_total_mask = (
        (~nan_mask.to_numpy())
        & (~neg_mask)
        & (~sum_mismatch_mask)
        & np.isclose(total_vals, 0.0, rtol=0.0, atol=1e-12)
    )
    n_zero_total = int(zero_total_mask.sum())

    valid_positive_mask = (
        (~nan_mask.to_numpy())
        & (~neg_mask)
        & (~sum_mismatch_mask)
        & (~zero_total_mask)
        & (total_vals > 0.0)
    )

    valid_df = cohort_df.loc[valid_positive_mask].copy()
    valid_totals = total_vals[valid_positive_mask]
    valid_bands = band_vals[valid_positive_mask]

    # Exact raw proportions (preserving exact zeros)
    props = valid_bands / valid_totals[:, None]
    prop_sums = props.sum(axis=1)
    unit_sum_valid = np.isclose(prop_sums, 1.0, rtol=0.0, atol=1e-12)
    n_unit_sum_fail = int((~unit_sum_valid).sum())

    if n_unit_sum_fail > 0:
        valid_df = valid_df.loc[unit_sum_valid].copy()
        valid_totals = valid_totals[unit_sum_valid]
        valid_bands = valid_bands[unit_sum_valid]
        props = props[unit_sum_valid]

    exact_zero_cells = int(np.sum(props == 0.0))
    schools_with_any_zero = int(np.sum((props == 0.0).any(axis=1)))

    for idx, suffix in enumerate(BAND_SUFFIXES):
        valid_df[f"{block_key}_prop_{suffix}"] = props[:, idx]
        valid_df[f"{block_key}_sqrt_{suffix}"] = np.sqrt(props[:, idx])

    valid_df[f"{block_key}_valid_total"] = valid_totals

    quality_record = {
        "block": block_key,
        "block_label": block_spec["label"],
        "primary_cohort_schools": int(n_cohort),
        "nan_rows_excluded": n_nan,
        "negative_count_rows_excluded": n_negative,
        "band_sum_mismatch_rows_excluded": n_sum_mismatch,
        "zero_total_rows_excluded": n_zero_total,
        "unit_sum_failure_rows_excluded": n_unit_sum_fail,
        "valid_positive_denominator_schools": int(len(valid_df)),
        "valid_positive_retention_pct": round(100.0 * len(valid_df) / n_cohort, 4),
        "exact_zero_band_cells_preserved": exact_zero_cells,
        "schools_with_at_least_one_zero_band": schools_with_any_zero,
        "max_abs_unit_sum_deviation": float(np.max(np.abs(props.sum(axis=1) - 1.0)))
        if len(valid_df) > 0
        else np.nan,
    }

    return valid_df, quality_record


# ---------------------------------------------------------------------------
# Hellinger-Space Dispersion & Explained Variation (R^2_H)
# ---------------------------------------------------------------------------

def compute_hellinger_r2(
    h_matrix: np.ndarray,
    group_labels: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute Hellinger-space Total Sum of Squares (TSS), Within-Group Sum of
    Squares (WSS), Between-Group Sum of Squares (BSS), and Hellinger-space
    variation explained:
        R^2_H = 1 - WSS / TSS

    Parameters
    ----------
    h_matrix : ndarray of shape (n_schools, 5)
        Square-root transformed block proportions h_{ij} = sqrt(p_{ij}).
    group_labels : ndarray of shape (n_schools,)
        Categorical group assignment for each school.
    weights : ndarray of shape (n_schools,), optional
        If None, equal school weights (1.0 per school, primary analysis).
        If provided (e.g., block_total), computes learner-weighted R^2_H.
    """
    n = len(h_matrix)
    if n == 0:
        return {
            "n_schools": 0,
            "n_groups_present": 0,
            "tss": np.nan,
            "wss": np.nan,
            "bss": np.nan,
            "r2_h": np.nan,
            "valid": False,
            "invalid_reason": "empty_sample",
        }

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
            return {
                "n_schools": int(n),
                "n_groups_present": int(len(np.unique(group_labels))),
                "tss": np.nan,
                "wss": np.nan,
                "bss": np.nan,
                "r2_h": np.nan,
                "valid": False,
                "invalid_reason": "invalid_weights",
            }

    w_sum = float(np.sum(w))
    grand_mean = np.sum(w[:, None] * h_matrix, axis=0) / w_sum
    diff_total = h_matrix - grand_mean[None, :]
    sq_dist_total = np.sum(diff_total * diff_total, axis=1)
    tss = float(np.sum(w * sq_dist_total))

    if not np.isfinite(tss) or tss <= 0.0:
        return {
            "n_schools": int(n),
            "n_groups_present": int(len(np.unique(group_labels))),
            "tss": float(tss),
            "wss": np.nan,
            "bss": np.nan,
            "r2_h": np.nan,
            "valid": False,
            "invalid_reason": "zero_or_nonfinite_tss",
        }

    unique_groups = np.unique(group_labels)
    wss = 0.0
    for g in unique_groups:
        mask = group_labels == g
        w_g = w[mask]
        w_g_sum = float(np.sum(w_g))
        if w_g_sum <= 0.0:
            continue
        h_g = h_matrix[mask]
        mean_g = np.sum(w_g[:, None] * h_g, axis=0) / w_g_sum
        diff_g = h_g - mean_g[None, :]
        sq_dist_g = np.sum(diff_g * diff_g, axis=1)
        wss += float(np.sum(w_g * sq_dist_g))

    bss = float(tss - wss)
    r2_h = float(1.0 - (wss / tss))

    return {
        "n_schools": int(n),
        "n_groups_present": int(len(unique_groups)),
        "tss": tss,
        "wss": float(wss),
        "bss": bss,
        "r2_h": r2_h,
        "valid": True,
        "invalid_reason": "",
    }


def hellinger_distance_between_compositions(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Compute standard Hellinger distance between two discrete probability vectors:
        H(p1, p2) = (1 / sqrt(2)) * ||sqrt(p1) - sqrt(p2)||_2
    Bounded in [0, 1].
    """
    h1 = np.sqrt(np.clip(p1, 0.0, None))
    h2 = np.sqrt(np.clip(p2, 0.0, None))
    return float(np.linalg.norm(h1 - h2) / np.sqrt(2.0))


# ---------------------------------------------------------------------------
# School-Level Bootstrap Uncertainty Estimation
# ---------------------------------------------------------------------------

def bootstrap_r2_differences(
    h_matrix: np.ndarray,
    hellinger_labels: np.ndarray,
    baseline_labels_map: Dict[str, np.ndarray],
    n_replicates: int,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Perform paired school-level bootstrap resampling (resampling whole schools
    with replacement, keeping each school's entire 5-band vector and all group
    assignments intact) to estimate uncertainty around:
        Delta R^2_H = R^2_H(Hellinger K=2) - R^2_H(Baseline)

    Explicitly records any replicate with TSS <= 0 or missing group representation.
    """
    n = len(h_matrix)
    rng = np.random.default_rng(seed)

    # Encode labels as integer codes (0, 1) for fast vectorized bootstrap computation
    h_codes, h_uniques = pd.factorize(hellinger_labels, sort=True)
    n_h_groups = len(h_uniques)

    b_encoded: Dict[str, Tuple[np.ndarray, int]] = {}
    for b_name, b_lbls in baseline_labels_map.items():
        codes, uniques = pd.factorize(b_lbls, sort=True)
        b_encoded[b_name] = (codes, len(uniques))

    sq_norms = np.sum(h_matrix * h_matrix, axis=1)

    deltas: Dict[str, List[float]] = {b_name: [] for b_name in baseline_labels_map}
    r2_h_boot: List[float] = []
    r2_b_boot: Dict[str, List[float]] = {b_name: [] for b_name in baseline_labels_map}

    invalid_counts: Dict[str, int] = {
        "zero_or_nonfinite_tss": 0,
        "missing_hellinger_group": 0,
    }
    for b_name in baseline_labels_map:
        invalid_counts[f"missing_group_{b_name}"] = 0

    for _ in range(n_replicates):
        idx = rng.integers(0, n, size=n)
        h_sub = h_matrix[idx]
        sq_sub = sq_norms[idx]

        # TSS = sum(||h_i||^2) - n * ||mean(h)||^2
        mean_all = np.mean(h_sub, axis=0)
        tss = float(np.sum(sq_sub) - n * np.dot(mean_all, mean_all))
        if not np.isfinite(tss) or tss <= 1e-15:
            invalid_counts["zero_or_nonfinite_tss"] += 1
            continue

        # Hellinger K=2 WSS
        hc_sub = h_codes[idx]
        valid_h = True
        wss_h = 0.0
        for g in range(n_h_groups):
            g_mask = hc_sub == g
            cnt = int(np.sum(g_mask))
            if cnt == 0:
                valid_h = False
                break
            mean_g = np.mean(h_sub[g_mask], axis=0)
            wss_h += float(np.sum(sq_sub[g_mask]) - cnt * np.dot(mean_g, mean_g))

        if not valid_h:
            invalid_counts["missing_hellinger_group"] += 1
            continue

        r2_h_val = 1.0 - (wss_h / tss)
        r2_h_boot.append(r2_h_val)

        # Baseline WSS for each comparator on the exact same bootstrap sample
        for b_name, (bc_all, n_b_groups) in b_encoded.items():
            bc_sub = bc_all[idx]
            valid_b = True
            wss_b = 0.0
            for g in range(n_b_groups):
                g_mask = bc_sub == g
                cnt = int(np.sum(g_mask))
                if cnt == 0:
                    valid_b = False
                    break
                mean_g = np.mean(h_sub[g_mask], axis=0)
                wss_b += float(np.sum(sq_sub[g_mask]) - cnt * np.dot(mean_g, mean_g))

            if not valid_b:
                invalid_counts[f"missing_group_{b_name}"] += 1
                continue

            r2_b_val = 1.0 - (wss_b / tss)
            r2_b_boot[b_name].append(r2_b_val)
            deltas[b_name].append(r2_h_val - r2_b_val)

    results: Dict[str, Dict[str, Any]] = {}
    for b_name in baseline_labels_map:
        arr = np.asarray(deltas[b_name], dtype=np.float64)
        b_arr = np.asarray(r2_b_boot[b_name], dtype=np.float64)
        h_arr = np.asarray(r2_h_boot[: len(arr)], dtype=np.float64)
        n_valid = int(len(arr))
        n_invalid = int(n_replicates - n_valid)

        if n_valid > 0:
            ci_low = float(np.percentile(arr, 2.5))
            ci_high = float(np.percentile(arr, 97.5))
            boot_mean = float(np.mean(arr))
            boot_median = float(np.median(arr))
            boot_se = float(np.std(arr, ddof=1)) if n_valid > 1 else np.nan
            prop_le_zero = float(np.mean(arr <= 0.0))
        else:
            ci_low = ci_high = boot_mean = boot_median = boot_se = prop_le_zero = np.nan

        results[b_name] = {
            "n_replicates_requested": int(n_replicates),
            "n_valid_replicates": n_valid,
            "n_invalid_replicates": n_invalid,
            "invalid_breakdown": dict(invalid_counts),
            "bootstrap_delta_mean": boot_mean,
            "bootstrap_delta_median": boot_median,
            "bootstrap_delta_se": boot_se,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "ci95_excludes_zero": bool(
                n_valid > 0 and ((ci_low > 0.0) or (ci_high < 0.0))
            ),
            "empirical_prob_delta_le_zero": prop_le_zero,
            "bootstrap_hellinger_r2_mean": float(np.mean(h_arr)) if len(h_arr) > 0 else np.nan,
            "bootstrap_baseline_r2_mean": float(np.mean(b_arr)) if len(b_arr) > 0 else np.nan,
        }

    return results


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def generate_figures(
    dispersion_df: pd.DataFrame,
    diff_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    primary_cutoff: int,
    figures_dir: Path,
) -> List[str]:
    """Create block-by-block comparison plots in figures/."""
    saved_files: List[str] = []
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 150,
        }
    )

    core_methods = ["hellinger_k2", "agl_only", "ordinal_equal_spaced"]
    method_display = {
        "hellinger_k2": "Hellinger K=2 (Fixed)",
        "agl_only": "AGL-Only Baseline",
        "ordinal_equal_spaced": "Equal-Spaced Ordinal Baseline",
    }
    method_colors = {
        "hellinger_k2": "#1b4f72",
        "agl_only": "#d35400",
        "ordinal_equal_spaced": "#1e8449",
    }

    blocks = list(HELDOUT_BLOCKS.keys())

    # Figure 1: R^2_H across denominator cutoffs for each held-out block
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, block_key in zip(axes, blocks):
        sub = dispersion_df[
            (dispersion_df["block"] == block_key)
            & (dispersion_df["method"].isin(core_methods))
        ].sort_values("min_denominator")

        for m in core_methods:
            m_sub = sub[sub["method"] == m]
            ax.plot(
                m_sub["min_denominator"],
                m_sub["r2_h_school_weighted"],
                marker="o",
                linewidth=2,
                color=method_colors[m],
                label=method_display[m],
            )
        ax.set_title(f"{HELDOUT_BLOCKS[block_key]['label']} ({block_key})")
        ax.set_xlabel("Minimum Block Denominator Cutoff")
        ax.grid(True, linestyle="--", alpha=0.35)
        if block_key == blocks[0]:
            ax.set_ylabel("Hellinger-Space Variation Explained ($R^2_H$)")

    axes[-1].legend(loc="best", frameon=True)
    fig.suptitle(
        "Held-Out Block Hellinger-Space Variation Explained ($R^2_H$) Across Denominator Thresholds",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig1_path = figures_dir / "fig01_r2h_denominator_sensitivity.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(fig1_path.name)

    # Figure 2: Delta R^2_H with 95% school-level bootstrap intervals at primary cutoff
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    baselines = [
        ("agl_only", "Hellinger K=2 minus AGL-Only"),
        ("ordinal_equal_spaced", "Hellinger K=2 minus Equal-Spaced Ordinal"),
    ]
    for ax, (b_key, title_txt) in zip(axes, baselines):
        sub = diff_df[
            (diff_df["baseline_method"] == b_key)
            & (diff_df["min_denominator"] == primary_cutoff)
        ].copy()
        sub["block_order"] = sub["block"].apply(lambda x: blocks.index(x))
        sub = sub.sort_values("block_order")

        y_pos = np.arange(len(sub))
        deltas = sub["delta_r2_h_school_weighted"].to_numpy()
        err_low = deltas - sub["ci95_low"].to_numpy()
        err_high = sub["ci95_high"].to_numpy() - deltas

        ax.axvline(0.0, color="#555555", linestyle="--", linewidth=1.2)
        ax.errorbar(
            deltas,
            y_pos,
            xerr=[err_low, err_high],
            fmt="o",
            color="#1b4f72",
            ecolor="#1b4f72",
            elinewidth=2,
            capsize=4,
            markersize=7,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [f"{HELDOUT_BLOCKS[b]['label']}\n(n={n})" for b, n in zip(sub["block"], sub["n_schools"])]
        )
        ax.set_xlabel(r"$\Delta R^2_H$ (95% School-Level Bootstrap CI)")
        ax.set_title(title_txt)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Difference in Held-Out $R^2_H$ at Block Denominator >= {primary_cutoff}",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig2_path = figures_dir / "fig02_delta_r2h_bootstrap_ci.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(fig2_path.name)

    # Figure 3: Mean 5-band composition by Hellinger K=2 cluster at primary cutoff
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    x = np.arange(len(BAND_SUFFIXES))
    bar_w = 0.36
    for ax, block_key in zip(axes, blocks):
        sub = profiles_df[
            (profiles_df["block"] == block_key)
            & (profiles_df["min_denominator"] == primary_cutoff)
            & (profiles_df["method"] == "hellinger_k2")
        ].sort_values("group_label")

        for idx, (_, row) in enumerate(sub.iterrows()):
            means = [row[f"mean_prop_{s}"] for s in BAND_SUFFIXES]
            offset = -bar_w / 2 if idx == 0 else bar_w / 2
            color = "#2e86c1" if idx == 0 else "#e67e22"
            ax.bar(
                x + offset,
                means,
                width=bar_w,
                color=color,
                label=f"{row['group_label']} (n={int(row['n_schools'])})",
            )

        ax.set_title(f"{HELDOUT_BLOCKS[block_key]['label']} (denom >= {primary_cutoff})")
        ax.set_xticks(x)
        ax.set_xticklabels(["LE", "HE", "Dev", "Trans", "AGL"])
        ax.set_xlabel("Proficiency Band")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True)
        if block_key == blocks[0]:
            ax.set_ylabel("Mean School Proportion")

    fig.suptitle(
        f"Held-Out Block Mean Five-Band Compositions by Fixed Hellinger K=2 Cluster (Denom >= {primary_cutoff})",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig3_path = figures_dir / "fig03_heldout_cluster_profiles.png"
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(fig3_path.name)

    return saved_files


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 02: Generalization across unused CRLA 2025–2026 "
            "grade-language assessment blocks (g2_mt, g3_mt, g3_fil)."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/CRLA_2025_2026.csv"),
        help="Path to raw school-level CRLA CSV (read-only).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        required=True,
        help="Path to authoritative Hellinger K=2 assignment CSV (read-only).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/descriptive_utility/02_heldout_block_generalization"),
        help="Root directory where timestamped run_<YYYYMMDD_HHMMSS> output folder is created.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in --input.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in --assignments.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        required=True,
        help="Authoritative Hellinger K=2 cluster label column name in --assignments.",
    )
    parser.add_argument(
        "--region-col",
        type=str,
        default=None,
        help="Optional region column name in --input (auto-detected if omitted).",
    )
    parser.add_argument(
        "--min-school-size",
        type=int,
        default=12,
        help="Minimum primary denominator (n_test_takers) for eligible cohort.",
    )
    parser.add_argument(
        "--block-min-denominators",
        type=int,
        nargs="+",
        default=[1, 5, 10, 12, 20],
        help="Minimum block-specific denominator thresholds to evaluate.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Number of school-level bootstrap replicates (minimum recommended: 2000).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible school-level bootstrap resampling.",
    )
    parser.add_argument(
        "--include-pca-baseline",
        action="store_true",
        help="Include an optional exploratory PC1 threshold baseline alongside the 3 core methods.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.bootstrap_replicates < 100:
        raise ValueError("--bootstrap-replicates must be at least 100 (2000 recommended).")

    input_path = args.input.resolve()
    assignments_path = args.assignments.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    if not assignments_path.exists():
        raise FileNotFoundError(f"Assignments file not found: {assignments_path}")

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root / f"run_{run_stamp}"
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=False)
    figures_dir.mkdir(parents=True, exist_ok=False)

    logger = setup_logger(run_dir / "run.log")
    logger.info("Starting Experiment 02: Held-Out Block Generalization")
    logger.info("Input CSV: %s", input_path)
    logger.info("Assignments CSV: %s", assignments_path)
    logger.info("Output directory: %s", run_dir)

    # Record input hashes prior to reading
    input_sha256 = compute_sha256(input_path)
    assignments_sha256 = compute_sha256(assignments_path)

    # 1. Load raw dataset and authoritative cluster assignments (read-only)
    raw_df = pd.read_csv(input_path, low_memory=False)
    assign_df = pd.read_csv(assignments_path, low_memory=False)
    logger.info("Loaded raw dataset rows=%d, cols=%d", len(raw_df), len(raw_df.columns))
    logger.info(
        "Loaded assignments rows=%d, cols=%d", len(assign_df), len(assign_df.columns)
    )

    if args.school_id_col not in raw_df.columns:
        raise KeyError(f"--school-id-col '{args.school_id_col}' not found in input CSV.")
    if args.assignment_id_col not in assign_df.columns:
        raise KeyError(
            f"--assignment-id-col '{args.assignment_id_col}' not found in assignments CSV."
        )
    if args.cluster_col not in assign_df.columns:
        raise KeyError(
            f"--cluster-col '{args.cluster_col}' not found in assignments CSV."
        )

    region_col = detect_region_column(raw_df, args.region_col)
    if region_col:
        logger.info("Using region column: '%s'", region_col)
    else:
        logger.warning(
            "No region column found in input CSV; region coverage will be reported as NA."
        )

    # Normalize IDs and verify uniqueness in assignment file
    raw_df["_norm_school_id"] = normalize_id_series(raw_df[args.school_id_col])
    assign_df["_norm_school_id"] = normalize_id_series(
        assign_df[args.assignment_id_col]
    )

    if raw_df["_norm_school_id"].duplicated().any():
        dup_cnt = int(raw_df["_norm_school_id"].duplicated().sum())
        raise ValueError(
            f"Input CSV contains {dup_cnt} duplicate school IDs in '{args.school_id_col}'."
        )
    if assign_df["_norm_school_id"].duplicated().any():
        dup_cnt = int(assign_df["_norm_school_id"].duplicated().sum())
        raise ValueError(
            f"Assignments CSV contains {dup_cnt} duplicate school IDs in '{args.assignment_id_col}'."
        )

    # Filter primary eligible cohort (n_test_takers >= min_school_size)
    required_primary_cols = [PRIMARY_DENOM_COL] + PRIMARY_BAND_COLS
    missing_primary = [c for c in required_primary_cols if c not in raw_df.columns]
    if missing_primary:
        raise KeyError(f"Input CSV missing primary columns: {missing_primary}")

    primary_denom = pd.to_numeric(raw_df[PRIMARY_DENOM_COL], errors="coerce")
    eligible_mask = primary_denom.notna() & (primary_denom >= args.min_school_size)
    cohort_df = raw_df.loc[eligible_mask].copy()

    # Merge authoritative Hellinger K=2 assignments
    assign_sub = assign_df[["_norm_school_id", args.cluster_col]].rename(
        columns={args.cluster_col: "_raw_cluster"}
    )
    cohort_df = cohort_df.merge(assign_sub, on="_norm_school_id", how="inner")

    if cohort_df["_raw_cluster"].isna().any():
        raise ValueError("Missing cluster labels detected after merging assignments.")

    # Verify primary 5-band counts sum to n_test_takers
    p_bands_raw = cohort_df[PRIMARY_BAND_COLS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    p_denom_vals = pd.to_numeric(cohort_df[PRIMARY_DENOM_COL], errors="raise").to_numpy(dtype=np.float64)
    if np.any(p_bands_raw < 0) or not np.allclose(p_bands_raw.sum(axis=1), p_denom_vals, atol=1e-6):
        raise ValueError(
            "Primary five-band counts fail nonnegativity or sum-to-n_test_takers check."
        )

    p_primary_props = p_bands_raw / p_denom_vals[:, None]
    for idx, suffix in enumerate(BAND_SUFFIXES):
        cohort_df[f"primary_prop_{suffix}"] = p_primary_props[:, idx]

    # Standardize cluster label representation while preserving exact source label values
    unique_raw_clusters = sorted(cohort_df["_raw_cluster"].unique(), key=lambda x: str(x))
    if len(unique_raw_clusters) != 2:
        raise ValueError(
            f"Expected exactly 2 clusters in '{args.cluster_col}', found {len(unique_raw_clusters)}: {unique_raw_clusters}"
        )

    # Identify which cluster has lower mean primary AGL (typically Cluster 1 in Phase 02/03)
    cluster_agl_means = {}
    for c_val in unique_raw_clusters:
        c_mask = cohort_df["_raw_cluster"] == c_val
        cluster_agl_means[c_val] = float(
            cohort_df.loc[c_mask, "primary_prop_at_grade_level"].mean()
        )
    ordered_clusters = sorted(unique_raw_clusters, key=lambda c: cluster_agl_means[c])
    low_agl_cluster_raw = ordered_clusters[0]
    high_agl_cluster_raw = ordered_clusters[1]

    cluster_label_map = {
        low_agl_cluster_raw: f"Cluster_{low_agl_cluster_raw}",
        high_agl_cluster_raw: f"Cluster_{high_agl_cluster_raw}",
    }
    cohort_df["hellinger_k2_group"] = cohort_df["_raw_cluster"].map(cluster_label_map)
    n_primary_cohort = len(cohort_df)
    n_c1 = int((cohort_df["_raw_cluster"] == low_agl_cluster_raw).sum())
    n_c2 = int((cohort_df["_raw_cluster"] == high_agl_cluster_raw).sum())

    logger.info(
        "Primary eligible cohort: %d schools (%s=%d, %s=%d)",
        n_primary_cohort,
        cluster_label_map[low_agl_cluster_raw],
        n_c1,
        cluster_label_map[high_agl_cluster_raw],
        n_c2,
    )

    # 2. Construct Primary Comparison Groupings (Fixed across all held-out cutoffs)
    # B. Reconstructed size-matched AGL-only partition (tie-preserving)
    agl_scores = cohort_df["primary_prop_at_grade_level"].to_numpy(dtype=np.float64)
    agl_partition = find_tie_preserving_threshold(
        scores=agl_scores,
        target_low_count=n_c1,
        low_group_label="AGL_Low",
        high_group_label="AGL_High",
    )
    cohort_df["agl_only_group"] = agl_partition["labels"]

    # Diagnostic comparison against Phase 03 reference tau = 0.1081081081081081
    ref_le_mask = agl_scores <= PHASE03_REFERENCE_AGL_TAU
    ref_lt_mask = agl_scores < PHASE03_REFERENCE_AGL_TAU
    h_is_low_mask = (cohort_df["_raw_cluster"] == low_agl_cluster_raw).to_numpy()
    agree_le = float(np.mean(ref_le_mask == h_is_low_mask))
    agree_lt = float(np.mean(ref_lt_mask == h_is_low_mask))
    agree_reconstructed = float(
        np.mean((cohort_df["agl_only_group"] == "AGL_Low").to_numpy() == h_is_low_mask)
    )

    logger.info(
        "Reconstructed AGL-only partition: operator='%s', tau=%.16f, sizes=(%d, %d), ties_at_tau=%d, agreement_with_hellinger=%.4f%%",
        agl_partition["operator"],
        agl_partition["threshold"],
        agl_partition["achieved_low_count"],
        agl_partition["achieved_high_count"],
        agl_partition["tie_count_at_threshold"],
        100.0 * agree_reconstructed,
    )

    # C. Equal-spaced ordinal score partition: S_i = 1*p_LE + 2*p_HE + 3*p_D + 4*p_T + 5*p_AGL
    ordinal_scores = p_primary_props @ ORDINAL_WEIGHTS
    cohort_df["primary_ordinal_score"] = ordinal_scores
    ordinal_partition = find_tie_preserving_threshold(
        scores=ordinal_scores,
        target_low_count=n_c1,
        low_group_label="Ordinal_Low",
        high_group_label="Ordinal_High",
    )
    cohort_df["ordinal_equal_spaced_group"] = ordinal_partition["labels"]

    agree_ordinal = float(
        np.mean(
            (cohort_df["ordinal_equal_spaced_group"] == "Ordinal_Low").to_numpy()
            == h_is_low_mask
        )
    )
    logger.info(
        "Equal-spaced ordinal partition: operator='%s', tau=%.16f, sizes=(%d, %d), ties_at_tau=%d, agreement_with_hellinger=%.4f%%",
        ordinal_partition["operator"],
        ordinal_partition["threshold"],
        ordinal_partition["achieved_low_count"],
        ordinal_partition["achieved_high_count"],
        ordinal_partition["tie_count_at_threshold"],
        100.0 * agree_ordinal,
    )

    methods_to_evaluate: List[Tuple[str, str, str]] = [
        ("hellinger_k2", "Hellinger K=2 (Fixed Authoritative)", "hellinger_k2_group"),
        ("agl_only", "AGL-Only Partition (Reconstructed Tie-Preserving)", "agl_only_group"),
        (
            "ordinal_equal_spaced",
            "Equal-Spaced Ordinal Score (1..5) Partition",
            "ordinal_equal_spaced_group",
        ),
    ]

    pca_partition_info: Optional[Dict[str, Any]] = None
    if args.include_pca_baseline:
        h_primary = np.sqrt(p_primary_props)
        h_centered = h_primary - np.mean(h_primary, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(h_centered, full_matrices=False)
        pc1 = h_centered @ vt[0]
        # Orient PC1 so higher values correlate positively with AGL
        if np.corrcoef(pc1, agl_scores)[0, 1] < 0:
            pc1 = -pc1
        cohort_df["primary_pc1_score"] = pc1
        pca_partition = find_tie_preserving_threshold(
            scores=pc1,
            target_low_count=n_c1,
            low_group_label="PC1_Low",
            high_group_label="PC1_High",
        )
        cohort_df["pca_pc1_group"] = pca_partition["labels"]
        pca_partition_info = {
            k: v for k, v in pca_partition.items() if k != "labels"
        }
        methods_to_evaluate.append(
            ("pca_pc1_exploratory", "Exploratory Hellinger-Space PC1 Threshold", "pca_pc1_group")
        )

    # 3. Evaluate Each Unused Assessment Block Across Denominator Thresholds
    quality_rows: List[Dict[str, Any]] = []
    coverage_rows: List[Dict[str, Any]] = []
    size_rows: List[Dict[str, Any]] = []
    profile_rows: List[Dict[str, Any]] = []
    dispersion_rows: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []
    bootstrap_rows: List[Dict[str, Any]] = []
    sensitivity_rows: List[Dict[str, Any]] = []

    cutoffs = sorted(set(int(c) for c in args.block_min_denominators))
    total_regions_in_cohort = (
        int(cohort_df[region_col].dropna().nunique()) if region_col else np.nan
    )

    for block_idx, (block_key, block_spec) in enumerate(HELDOUT_BLOCKS.items()):
        logger.info("--- Processing unused block: %s (%s) ---", block_key, block_spec["label"])
        valid_block_df, q_rec = prepare_heldout_block(
            cohort_df=cohort_df,
            block_key=block_key,
            block_spec=block_spec,
            school_id_col=args.school_id_col,
        )
        quality_rows.append(q_rec)

        for cutoff_idx, cutoff in enumerate(cutoffs):
            sub_df = valid_block_df[
                valid_block_df[f"{block_key}_valid_total"] >= cutoff
            ].copy()
            n_sub = len(sub_df)
            pct_retained = 100.0 * n_sub / n_primary_cohort

            c1_label = cluster_label_map[low_agl_cluster_raw]
            c2_label = cluster_label_map[high_agl_cluster_raw]
            sub_c1 = sub_df[sub_df["hellinger_k2_group"] == c1_label]
            sub_c2 = sub_df[sub_df["hellinger_k2_group"] == c2_label]

            denom_all = sub_df[f"{block_key}_valid_total"].to_numpy(dtype=np.float64)
            denom_c1 = sub_c1[f"{block_key}_valid_total"].to_numpy(dtype=np.float64)
            denom_c2 = sub_c2[f"{block_key}_valid_total"].to_numpy(dtype=np.float64)

            if region_col and n_sub > 0:
                n_regions_sub = int(sub_df[region_col].dropna().nunique())
                region_cov_pct = (
                    100.0 * n_regions_sub / total_regions_in_cohort
                    if total_regions_in_cohort > 0
                    else np.nan
                )
            else:
                n_regions_sub = np.nan
                region_cov_pct = np.nan

            def _denom_stats(arr: np.ndarray) -> Dict[str, Any]:
                if len(arr) == 0:
                    return {
                        "sum": 0.0,
                        "min": np.nan,
                        "q25": np.nan,
                        "median": np.nan,
                        "mean": np.nan,
                        "q75": np.nan,
                        "max": np.nan,
                    }
                return {
                    "sum": float(np.sum(arr)),
                    "min": float(np.min(arr)),
                    "q25": float(np.percentile(arr, 25)),
                    "median": float(np.median(arr)),
                    "mean": float(np.mean(arr)),
                    "q75": float(np.percentile(arr, 75)),
                    "max": float(np.max(arr)),
                }

            st_all = _denom_stats(denom_all)
            st_c1 = _denom_stats(denom_c1)
            st_c2 = _denom_stats(denom_c2)

            coverage_rows.append(
                {
                    "block": block_key,
                    "block_label": block_spec["label"],
                    "min_denominator": cutoff,
                    "eligible_schools": int(n_sub),
                    "primary_cohort_schools": int(n_primary_cohort),
                    "cohort_retained_pct": round(pct_retained, 4),
                    "hellinger_c1_schools": int(len(sub_c1)),
                    "hellinger_c2_schools": int(len(sub_c2)),
                    "hellinger_c1_school_share": round(len(sub_c1) / n_sub, 6) if n_sub > 0 else np.nan,
                    "hellinger_c2_school_share": round(len(sub_c2) / n_sub, 6) if n_sub > 0 else np.nan,
                    "total_block_learners": st_all["sum"],
                    "hellinger_c1_learners": st_c1["sum"],
                    "hellinger_c2_learners": st_c2["sum"],
                    "hellinger_c1_learner_share": round(st_c1["sum"] / st_all["sum"], 6)
                    if st_all["sum"] > 0
                    else np.nan,
                    "hellinger_c2_learner_share": round(st_c2["sum"] / st_all["sum"], 6)
                    if st_all["sum"] > 0
                    else np.nan,
                    "denom_min": st_all["min"],
                    "denom_q25": st_all["q25"],
                    "denom_median": st_all["median"],
                    "denom_mean": st_all["mean"],
                    "denom_q75": st_all["q75"],
                    "denom_max": st_all["max"],
                    "c1_denom_median": st_c1["median"],
                    "c1_denom_mean": st_c1["mean"],
                    "c2_denom_median": st_c2["median"],
                    "c2_denom_mean": st_c2["mean"],
                    "regions_covered": n_regions_sub,
                    "total_cohort_regions": total_regions_in_cohort,
                    "region_coverage_pct": round(region_cov_pct, 2)
                    if np.isfinite(region_cov_pct)
                    else np.nan,
                }
            )

            h_cols = [f"{block_key}_sqrt_{s}" for s in BAND_SUFFIXES]
            p_cols = [f"{block_key}_prop_{s}" for s in BAND_SUFFIXES]
            h_mat = sub_df[h_cols].to_numpy(dtype=np.float64)
            p_mat = sub_df[p_cols].to_numpy(dtype=np.float64)

            method_r2_results: Dict[str, Dict[str, Any]] = {}
            hellinger_mean_props_by_group: Dict[str, np.ndarray] = {}

            for m_key, m_desc, m_col in methods_to_evaluate:
                g_labels = sub_df[m_col].to_numpy()
                r2_school = compute_hellinger_r2(h_mat, g_labels, weights=None)
                r2_learner = compute_hellinger_r2(h_mat, g_labels, weights=denom_all)
                method_r2_results[m_key] = {
                    "school": r2_school,
                    "learner": r2_learner,
                }

                dispersion_rows.append(
                    {
                        "block": block_key,
                        "block_label": block_spec["label"],
                        "min_denominator": cutoff,
                        "method": m_key,
                        "method_label": m_desc,
                        "n_schools": r2_school["n_schools"],
                        "n_groups_present": r2_school["n_groups_present"],
                        "tss_school_weighted": r2_school["tss"],
                        "wss_school_weighted": r2_school["wss"],
                        "bss_school_weighted": r2_school["bss"],
                        "r2_h_school_weighted": r2_school["r2_h"],
                        "r2_h_learner_weighted_supp": r2_learner["r2_h"],
                        "valid": r2_school["valid"],
                        "invalid_reason": r2_school["invalid_reason"],
                    }
                )

                for g_val in sorted(np.unique(g_labels), key=lambda x: str(x)):
                    g_mask = g_labels == g_val
                    g_n = int(np.sum(g_mask))
                    g_learners = float(np.sum(denom_all[g_mask]))
                    g_mean_p = np.mean(p_mat[g_mask], axis=0)
                    g_sd_p = np.std(p_mat[g_mask], axis=0, ddof=1) if g_n > 1 else np.zeros(5)

                    if m_key == "hellinger_k2":
                        hellinger_mean_props_by_group[str(g_val)] = g_mean_p

                    size_rows.append(
                        {
                            "block": block_key,
                            "min_denominator": cutoff,
                            "method": m_key,
                            "group_label": str(g_val),
                            "n_schools": g_n,
                            "school_share": round(g_n / n_sub, 6) if n_sub > 0 else np.nan,
                            "total_block_learners": g_learners,
                            "learner_share": round(g_learners / st_all["sum"], 6)
                            if st_all["sum"] > 0
                            else np.nan,
                        }
                    )

                    prof_rec: Dict[str, Any] = {
                        "block": block_key,
                        "block_label": block_spec["label"],
                        "min_denominator": cutoff,
                        "method": m_key,
                        "group_label": str(g_val),
                        "n_schools": g_n,
                        "school_share": round(g_n / n_sub, 6) if n_sub > 0 else np.nan,
                        "total_block_learners": g_learners,
                        "learner_share": round(g_learners / st_all["sum"], 6)
                        if st_all["sum"] > 0
                        else np.nan,
                    }
                    for idx, s in enumerate(BAND_SUFFIXES):
                        prof_rec[f"mean_prop_{s}"] = float(g_mean_p[idx])
                        prof_rec[f"sd_prop_{s}"] = float(g_sd_p[idx])
                    profile_rows.append(prof_rec)

            # Between-cluster Hellinger distance & component differences for Hellinger K=2
            if c1_label in hellinger_mean_props_by_group and c2_label in hellinger_mean_props_by_group:
                p_c1 = hellinger_mean_props_by_group[c1_label]
                p_c2 = hellinger_mean_props_by_group[c2_label]
                h_dist_means = hellinger_distance_between_compositions(p_c1, p_c2)
                comp_diffs = p_c2 - p_c1
            else:
                h_dist_means = np.nan
                comp_diffs = np.full(5, np.nan)

            # School-level paired bootstrap for differences vs baselines
            baseline_keys = [m[0] for m in methods_to_evaluate if m[0] != "hellinger_k2"]
            baseline_labels_map = {
                m_key: sub_df[m_col].to_numpy()
                for m_key, _, m_col in methods_to_evaluate
                if m_key != "hellinger_k2"
            }

            # Deterministic per-(block, cutoff) seed derived from master random_seed
            cell_seed = int(args.random_seed + block_idx * 1000 + cutoff_idx * 37)
            boot_res = bootstrap_r2_differences(
                h_matrix=h_mat,
                hellinger_labels=sub_df["hellinger_k2_group"].to_numpy(),
                baseline_labels_map=baseline_labels_map,
                n_replicates=args.bootstrap_replicates,
                seed=cell_seed,
            )

            h_r2_obs = method_r2_results["hellinger_k2"]["school"]["r2_h"]
            h_r2_obs_learner = method_r2_results["hellinger_k2"]["learner"]["r2_h"]

            for b_key in baseline_keys:
                b_r2_obs = method_r2_results[b_key]["school"]["r2_h"]
                b_r2_obs_learner = method_r2_results[b_key]["learner"]["r2_h"]
                delta_obs = (
                    float(h_r2_obs - b_r2_obs)
                    if np.isfinite(h_r2_obs) and np.isfinite(b_r2_obs)
                    else np.nan
                )
                delta_obs_learner = (
                    float(h_r2_obs_learner - b_r2_obs_learner)
                    if np.isfinite(h_r2_obs_learner) and np.isfinite(b_r2_obs_learner)
                    else np.nan
                )
                b_stat = boot_res[b_key]

                diff_rows.append(
                    {
                        "block": block_key,
                        "block_label": block_spec["label"],
                        "min_denominator": cutoff,
                        "n_schools": int(n_sub),
                        "baseline_method": b_key,
                        "hellinger_r2_h_school_weighted": h_r2_obs,
                        "baseline_r2_h_school_weighted": b_r2_obs,
                        "delta_r2_h_school_weighted": delta_obs,
                        "ci95_low": b_stat["ci95_low"],
                        "ci95_high": b_stat["ci95_high"],
                        "ci95_excludes_zero": b_stat["ci95_excludes_zero"],
                        "bootstrap_se": b_stat["bootstrap_delta_se"],
                        "empirical_prob_delta_le_zero": b_stat["empirical_prob_delta_le_zero"],
                        "delta_r2_h_learner_weighted_supp": delta_obs_learner,
                        "hellinger_mean_composition_distance": h_dist_means,
                        "c2_minus_c1_low_emerging": float(comp_diffs[0]),
                        "c2_minus_c1_high_emerging": float(comp_diffs[1]),
                        "c2_minus_c1_developing": float(comp_diffs[2]),
                        "c2_minus_c1_transitioning": float(comp_diffs[3]),
                        "c2_minus_c1_at_grade_level": float(comp_diffs[4]),
                    }
                )

                bootstrap_rows.append(
                    {
                        "block": block_key,
                        "min_denominator": cutoff,
                        "n_schools": int(n_sub),
                        "baseline_method": b_key,
                        "seed": cell_seed,
                        "n_replicates_requested": b_stat["n_replicates_requested"],
                        "n_valid_replicates": b_stat["n_valid_replicates"],
                        "n_invalid_replicates": b_stat["n_invalid_replicates"],
                        "invalid_breakdown_json": json.dumps(b_stat["invalid_breakdown"]),
                        "observed_delta_r2_h": delta_obs,
                        "bootstrap_delta_mean": b_stat["bootstrap_delta_mean"],
                        "bootstrap_delta_median": b_stat["bootstrap_delta_median"],
                        "bootstrap_delta_se": b_stat["bootstrap_delta_se"],
                        "ci95_low": b_stat["ci95_low"],
                        "ci95_high": b_stat["ci95_high"],
                        "ci95_excludes_zero": b_stat["ci95_excludes_zero"],
                        "empirical_prob_delta_le_zero": b_stat["empirical_prob_delta_le_zero"],
                    }
                )

            sensitivity_rows.append(
                {
                    "block": block_key,
                    "block_label": block_spec["label"],
                    "min_denominator": cutoff,
                    "eligible_schools": int(n_sub),
                    "cohort_retained_pct": round(pct_retained, 4),
                    "hellinger_c1_schools": int(len(sub_c1)),
                    "hellinger_c2_schools": int(len(sub_c2)),
                    "hellinger_mean_composition_distance": h_dist_means,
                    "r2_h_hellinger_k2": h_r2_obs,
                    "r2_h_agl_only": method_r2_results["agl_only"]["school"]["r2_h"],
                    "r2_h_ordinal_equal_spaced": method_r2_results["ordinal_equal_spaced"]["school"]["r2_h"],
                    "delta_vs_agl_only": float(
                        h_r2_obs - method_r2_results["agl_only"]["school"]["r2_h"]
                    ),
                    "delta_vs_ordinal_equal_spaced": float(
                        h_r2_obs - method_r2_results["ordinal_equal_spaced"]["school"]["r2_h"]
                    ),
                }
            )

    # 4. Save Output Tables
    quality_df = pd.DataFrame(quality_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    sizes_df = pd.DataFrame(size_rows)
    profiles_df = pd.DataFrame(profile_rows)
    dispersion_df = pd.DataFrame(dispersion_rows)
    diff_df = pd.DataFrame(diff_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    sensitivity_df = pd.DataFrame(sensitivity_rows)

    quality_df.to_csv(tables_dir / "block_data_quality.csv", index=False)
    coverage_df.to_csv(tables_dir / "heldout_block_coverage.csv", index=False)
    sizes_df.to_csv(tables_dir / "grouping_method_sizes.csv", index=False)
    profiles_df.to_csv(tables_dir / "block_group_profiles.csv", index=False)
    dispersion_df.to_csv(tables_dir / "block_dispersion_metrics.csv", index=False)
    diff_df.to_csv(tables_dir / "metric_differences.csv", index=False)
    bootstrap_df.to_csv(tables_dir / "bootstrap_intervals.csv", index=False)
    sensitivity_df.to_csv(tables_dir / "denominator_sensitivity.csv", index=False)

    # 5. Generate Block-by-Block Figures
    primary_plot_cutoff = (
        args.min_school_size
        if args.min_school_size in cutoffs
        else cutoffs[len(cutoffs) // 2]
    )
    saved_figures = generate_figures(
        dispersion_df=dispersion_df,
        diff_df=diff_df,
        profiles_df=profiles_df,
        primary_cutoff=primary_plot_cutoff,
        figures_dir=figures_dir,
    )

    # 6. Write Structured JSON Summary & Provenance Manifest
    analysis_summary = {
        "experiment": "02_heldout_block_generalization",
        "methodological_framing": (
            "Cross-measurement generalization across unused grade-language assessment "
            "blocks within the same CRLA 2025–2026 school-level dataset. Evaluates "
            "broader descriptive association of fixed Hellinger K=2 assignments; "
            "does not establish learner-level independence, external validation, "
            "or latent school types."
        ),
        "primary_cohort": {
            "min_school_size": int(args.min_school_size),
            "eligible_schools": int(n_primary_cohort),
            "cluster_counts": {
                cluster_label_map[low_agl_cluster_raw]: int(n_c1),
                cluster_label_map[high_agl_cluster_raw]: int(n_c2),
            },
            "cluster_primary_agl_means": {
                cluster_label_map[k]: v for k, v in cluster_agl_means.items()
            },
        },
        "baseline_constructions": {
            "agl_only_reconstructed": {
                "formula": "school_at_grade_level_total / n_test_takers",
                "tie_handling": "tie_preserving_closest_to_target_cluster_size",
                "operator": agl_partition["operator"],
                "threshold": agl_partition["threshold"],
                "achieved_low_count": agl_partition["achieved_low_count"],
                "achieved_high_count": agl_partition["achieved_high_count"],
                "tie_count_at_threshold": agl_partition["tie_count_at_threshold"],
                "agreement_with_hellinger_k2": agree_reconstructed,
                "phase03_reference_tau_diagnostic": {
                    "reference_tau": PHASE03_REFERENCE_AGL_TAU,
                    "agreement_if_le": agree_le,
                    "discordant_if_le": int(np.sum(ref_le_mask != h_is_low_mask)),
                    "agreement_if_lt": agree_lt,
                    "discordant_if_lt": int(np.sum(ref_lt_mask != h_is_low_mask)),
                },
            },
            "ordinal_equal_spaced": {
                "formula": "1*p_LE + 2*p_HE + 3*p_D + 4*p_T + 5*p_AGL",
                "assumption_disclosure": (
                    "Assumes equal unit spacing between adjacent CRLA proficiency bands; "
                    "serves solely as a simple scalar baseline, not an authoritative "
                    "psychometric proficiency scale."
                ),
                "tie_handling": "tie_preserving_closest_to_target_cluster_size",
                "operator": ordinal_partition["operator"],
                "threshold": ordinal_partition["threshold"],
                "achieved_low_count": ordinal_partition["achieved_low_count"],
                "achieved_high_count": ordinal_partition["achieved_high_count"],
                "tie_count_at_threshold": ordinal_partition["tie_count_at_threshold"],
                "agreement_with_hellinger_k2": agree_ordinal,
            },
            "pca_pc1_exploratory": pca_partition_info,
        },
        "heldout_blocks_evaluated": list(HELDOUT_BLOCKS.keys()),
        "denominator_cutoffs": cutoffs,
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "random_seed": int(args.random_seed),
        "key_results_by_block_and_cutoff": sensitivity_rows,
    }

    with (run_dir / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2)

    manifest = {
        "script": "scripts/experiments/descriptive_utility/02_heldout_block_generalization.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(run_dir),
        "inputs": {
            "raw_dataset": {
                "path": str(input_path),
                "sha256": input_sha256,
                "read_only_verified": True,
            },
            "authoritative_assignments": {
                "path": str(assignments_path),
                "sha256": assignments_sha256,
                "read_only_verified": True,
            },
        },
        "cli_arguments": {
            "school_id_col": args.school_id_col,
            "assignment_id_col": args.assignment_id_col,
            "cluster_col": args.cluster_col,
            "region_col": region_col,
            "min_school_size": int(args.min_school_size),
            "block_min_denominators": cutoffs,
            "bootstrap_replicates": int(args.bootstrap_replicates),
            "random_seed": int(args.random_seed),
            "include_pca_baseline": bool(args.include_pca_baseline),
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "generated_artifacts": {
            "tables": [
                "tables/block_data_quality.csv",
                "tables/heldout_block_coverage.csv",
                "tables/grouping_method_sizes.csv",
                "tables/block_group_profiles.csv",
                "tables/block_dispersion_metrics.csv",
                "tables/metric_differences.csv",
                "tables/bootstrap_intervals.csv",
                "tables/denominator_sensitivity.csv",
            ],
            "figures": [f"figures/{fname}" for fname in saved_figures],
            "summary": "analysis_summary.json",
            "log": "run.log",
        },
    }

    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Completed Experiment 02 successfully. Artifacts written to: %s", run_dir)


if __name__ == "__main__":
    main()