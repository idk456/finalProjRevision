#!/usr/bin/env python3
"""
Experiment 01 — AGL-Matched Comparison of Non-AGL Proficiency Compositions.

Conditional descriptive comparison evaluating whether the two Hellinger-transformed
K-Means (K=2) school groups exhibit distinct four-band non-AGL proficiency
subcompositions among schools with comparable At Grade Level (AGL) proportions.

Methodological & Epistemic Scope:
- Conditional descriptive comparison only; NOT independent validation of clustering.
- All five proficiency bands (including the four non-AGL bands) were used to derive
  the original Hellinger K=2 partition (post-selection circularity applies).
- Exact observed zeros in non-AGL proportions are preserved without pseudocounts or CLR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


# Required raw dataset count columns
NON_AGL_COUNT_COLS: List[str] = [
    "school_low_emerging_total",
    "school_high_emerging_total",
    "school_developing_total",
    "school_transitioning_total",
]
AGL_COUNT_COL: str = "school_at_grade_level_total"
ALL_FIVE_COUNT_COLS: List[str] = NON_AGL_COUNT_COLS + [AGL_COUNT_COL]
DENOMINATOR_COL: str = "n_test_takers"

BAND_LABELS: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
]
SUBCOMP_COLS: List[str] = [
    "q_low_emerging",
    "q_high_emerging",
    "q_developing",
    "q_transitioning",
]

# Exploratory reference points (explicitly labeled as non-universal judgments)
EXPLORATORY_HELLINGER_REF: float = 0.20
EXPLORATORY_SHIFT_PP_REF: float = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 01: AGL-matched comparison of non-AGL proficiency "
            "subcompositions across Hellinger K=2 school clusters."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/CRLA_2025_2026.csv",
        help="Path to raw CRLA 2025-2026 school-level CSV.",
    )
    parser.add_argument(
        "--assignments",
        type=str,
        required=True,
        help="Path to authoritative Hellinger K=2 cluster assignment CSV.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/descriptive_utility/01_agl_matched_composition",
        help="Root directory where timestamped run_<YYYYMMDD_HHMMSS> folder is created.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in the raw CRLA CSV.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in the assignment CSV.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        required=True,
        help="Cluster assignment column name in the assignment CSV (must be explicitly supplied).",
    )
    parser.add_argument(
        "--cluster1-label",
        type=str,
        default=None,
        help="Optional explicit label for Cluster 1 (defaults to '1' if present).",
    )
    parser.add_argument(
        "--cluster2-label",
        type=str,
        default=None,
        help="Optional explicit label for Cluster 2 (defaults to '2' if present).",
    )
    parser.add_argument(
        "--min-school-size",
        type=int,
        default=12,
        help="Minimum n_test_takers for analytical cohort eligibility (default: 12).",
    )
    parser.add_argument(
        "--agl-lower",
        type=float,
        default=0.08,
        help="Primary comparison window lower AGL proportion bound (default: 0.08 = 8%%).",
    )
    parser.add_argument(
        "--agl-upper",
        type=float,
        default=0.14,
        help="Primary comparison window upper AGL proportion bound (default: 0.14 = 14%%).",
    )
    parser.add_argument(
        "--agl-caliper",
        type=float,
        default=0.005,
        help="Primary maximum absolute AGL proportion difference (default: 0.005 = 0.50 pp).",
    )
    parser.add_argument(
        "--size-adj-std-caliper",
        type=float,
        default=0.25,
        help=(
            "Standardized Euclidean caliper (in pooled SD units) for the "
            "AGL + log(n_test_takers) sensitivity matching (default: 0.25)."
        ),
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Number of paired bootstrap replicates (minimum: 2000; default: 2000).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for paired bootstrap resampling (default: 42).",
    )
    return parser.parse_args()


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_run_directory(output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_root / f"run_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = output_root / f"run_{timestamp}_{suffix:02d}"
        suffix += 1
    (candidate / "tables").mkdir(parents=True, exist_ok=False)
    (candidate / "figures").mkdir(parents=True, exist_ok=False)
    return candidate


def setup_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("exp01_agl_matched_composition")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def normalize_id_series(series: pd.Series, col_name: str) -> pd.Series:
    if series.isna().any():
        n_na = int(series.isna().sum())
        raise ValueError(f"Identifier column '{col_name}' contains {n_na} missing values.")
    # Convert numeric float-like IDs cleanly if needed, otherwise strip string representation
    if pd.api.types.is_integer_dtype(series):
        norm = series.astype(str).str.strip()
    elif pd.api.types.is_float_dtype(series):
        if not np.all(np.isfinite(series)) or not np.all(np.floor(series) == series):
            raise ValueError(f"Identifier column '{col_name}' has non-integer float values.")
        norm = series.astype("int64").astype(str).str.strip()
    else:
        norm = series.astype(str).str.strip()

    if (norm == "").any():
        raise ValueError(f"Identifier column '{col_name}' contains blank strings.")
    return norm


def resolve_cluster_labels(
    series: pd.Series,
    c1_arg: Optional[str],
    c2_arg: Optional[str],
) -> Tuple[pd.Series, str, str]:
    if series.isna().any():
        raise ValueError(f"Cluster column contains {int(series.isna().sum())} missing values.")

    if pd.api.types.is_float_dtype(series) and np.all(np.floor(series) == series):
        norm = series.astype("int64").astype(str).str.strip()
    else:
        norm = series.astype(str).str.strip()

    unique_vals = sorted(norm.unique().tolist())
    if len(unique_vals) != 2:
        raise ValueError(
            f"Expected exactly 2 unique cluster groups for K=2 partition, "
            f"found {len(unique_vals)}: {unique_vals}"
        )

    if c1_arg is not None and c2_arg is not None:
        c1_label = str(c1_arg).strip()
        c2_label = str(c2_arg).strip()
        if c1_label == c2_label:
            raise ValueError("--cluster1-label and --cluster2-label must be distinct.")
        if set(unique_vals) != {c1_label, c2_label}:
            raise ValueError(
                f"Specified cluster labels ({c1_label}, {c2_label}) do not match "
                f"observed values in cluster column: {unique_vals}"
            )
    elif c1_arg is None and c2_arg is None:
        if set(unique_vals) == {"1", "2"}:
            c1_label, c2_label = "1", "2"
        else:
            raise ValueError(
                f"Cluster column values are {unique_vals} (not {{'1', '2'}}). "
                "Supply --cluster1-label and --cluster2-label explicitly to avoid ambiguity."
            )
    else:
        raise ValueError("Provide both --cluster1-label and --cluster2-label, or neither.")

    mapped = norm.map({c1_label: 1, c2_label: 2})
    return mapped.astype(int), c1_label, c2_label


def validate_and_merge_cohort(
    raw_path: Path,
    assign_path: Path,
    school_id_col: str,
    assign_id_col: str,
    cluster_col: str,
    c1_label_arg: Optional[str],
    c2_label_arg: Optional[str],
    min_school_size: int,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if "gbm_adjusted" in str(assign_path).replace("\\", "/").lower():
        raise ValueError(
            "Refusing assignment file under 'gbm_adjusted/'. "
            "Use the authoritative Hellinger K=2 assignment CSV."
        )

    raw_df = pd.read_csv(raw_path)
    assign_df = pd.read_csv(assign_path)

    raw_cols = list(raw_df.columns)
    assign_cols = list(assign_df.columns)

    required_raw = [school_id_col, DENOMINATOR_COL] + ALL_FIVE_COUNT_COLS
    missing_raw = [c for c in required_raw if c not in raw_df.columns]
    if missing_raw:
        raise KeyError(f"Raw dataset missing required columns: {missing_raw}")

    if assign_id_col not in assign_df.columns:
        raise KeyError(f"Assignment CSV missing ID column '{assign_id_col}'. Columns: {assign_cols}")
    if cluster_col not in assign_df.columns:
        raise KeyError(
            f"Assignment CSV missing cluster column '{cluster_col}'. Columns: {assign_cols}"
        )

    raw_df = raw_df.copy()
    assign_df = assign_df.copy()

    raw_df["_std_school_id"] = normalize_id_series(raw_df[school_id_col], school_id_col)
    assign_df["_std_school_id"] = normalize_id_series(assign_df[assign_id_col], assign_id_col)

    if raw_df["_std_school_id"].duplicated().any():
        n_dup = int(raw_df["_std_school_id"].duplicated().sum())
        raise ValueError(f"Raw dataset has {n_dup} duplicate school IDs in '{school_id_col}'.")
    if assign_df["_std_school_id"].duplicated().any():
        n_dup = int(assign_df["_std_school_id"].duplicated().sum())
        raise ValueError(f"Assignment CSV has {n_dup} duplicate school IDs in '{assign_id_col}'.")

    assign_df["cluster_num"], c1_raw_label, c2_raw_label = resolve_cluster_labels(
        assign_df[cluster_col], c1_label_arg, c2_label_arg
    )

    flow_rows: List[Dict[str, Any]] = [
        {
            "step": "01_raw_file_loaded",
            "description": "Total unique schools in raw CRLA dataset",
            "n_total": int(len(raw_df)),
            "n_cluster_1": np.nan,
            "n_cluster_2": np.nan,
            "excluded_from_prev": 0,
            "notes": f"Source: {raw_path}",
        },
        {
            "step": "02_assignment_file_loaded",
            "description": "Total unique schools in authoritative Hellinger K=2 assignment file",
            "n_total": int(len(assign_df)),
            "n_cluster_1": int((assign_df["cluster_num"] == 1).sum()),
            "n_cluster_2": int((assign_df["cluster_num"] == 2).sum()),
            "excluded_from_prev": 0,
            "notes": f"Labels mapped: Cluster 1='{c1_raw_label}', Cluster 2='{c2_raw_label}'",
        },
    ]

    raw_ids = set(raw_df["_std_school_id"])
    assign_ids = set(assign_df["_std_school_id"])
    unmatched_in_assign = assign_ids - raw_ids
    unmatched_in_raw = raw_ids - assign_ids

    if unmatched_in_assign:
        raise ValueError(
            f"{len(unmatched_in_assign)} assigned school IDs were not found in raw dataset."
        )

    merged = pd.merge(
        raw_df,
        assign_df[["_std_school_id", "cluster_num"]],
        on="_std_school_id",
        how="inner",
        validate="one_to_one",
    )

    flow_rows.append(
        {
            "step": "03_one_to_one_inner_join",
            "description": "One-to-one joined assigned schools",
            "n_total": int(len(merged)),
            "n_cluster_1": int((merged["cluster_num"] == 1).sum()),
            "n_cluster_2": int((merged["cluster_num"] == 2).sum()),
            "excluded_from_prev": int(len(raw_df) - len(merged)),
            "notes": (
                f"Unassigned raw schools={len(unmatched_in_raw)}; "
                f"Unmatched assigned schools={len(unmatched_in_assign)}"
            ),
        }
    )

    # Validate counts and denominator integrity
    numeric_cols = [DENOMINATOR_COL] + ALL_FIVE_COUNT_COLS
    for col in numeric_cols:
        if merged[col].isna().any():
            raise ValueError(f"Joined data contains missing values in '{col}'.")
        if (merged[col] < 0).any():
            n_neg = int((merged[col] < 0).sum())
            raise ValueError(f"Column '{col}' contains {n_neg} negative count values.")

    five_sum = merged[ALL_FIVE_COUNT_COLS].sum(axis=1)
    if not np.allclose(five_sum.to_numpy(dtype=float), merged[DENOMINATOR_COL].to_numpy(dtype=float), atol=1e-9):
        bad_mask = ~np.isclose(
            five_sum.to_numpy(dtype=float), merged[DENOMINATOR_COL].to_numpy(dtype=float), atol=1e-9
        )
        raise ValueError(
            f"{int(bad_mask.sum())} schools have 5-band counts that do not sum to '{DENOMINATOR_COL}'."
        )

    # Eligibility filter: n_test_takers >= min_school_size
    eligible = merged.loc[merged[DENOMINATOR_COL] >= min_school_size].copy()
    n_c1 = int((eligible["cluster_num"] == 1).sum())
    n_c2 = int((eligible["cluster_num"] == 2).sum())

    expected_match = (len(eligible) == 5841) and (n_c1 == 2717) and (n_c2 == 3124)
    if not expected_match:
        logger.warning(
            "Eligible cohort counts (total=%d, C1=%d, C2=%d) differ from reference "
            "(total=5841, C1=2717, C2=3124). Verify --min-school-size=%d and assignment file.",
            len(eligible),
            n_c1,
            n_c2,
            min_school_size,
        )
    else:
        logger.info(
            "Cohort validation passed: 5,841 eligible schools (Cluster 1 = 2,717; Cluster 2 = 3,124)."
        )

    flow_rows.append(
        {
            "step": "04_eligible_cohort_min_size",
            "description": f"Analytical cohort with {DENOMINATOR_COL} >= {min_school_size}",
            "n_total": int(len(eligible)),
            "n_cluster_1": n_c1,
            "n_cluster_2": n_c2,
            "excluded_from_prev": int(len(merged) - len(eligible)),
            "notes": f"Matches expected 5841 (2717 / 3124): {expected_match}",
        }
    )

    # Compute 5-band proportions, AGL, log school size, and 4-band non-AGL subcomposition
    eligible["agl"] = eligible[AGL_COUNT_COL] / eligible[DENOMINATOR_COL]
    eligible["agl_pct"] = eligible["agl"] * 100.0
    eligible["log_n_test_takers"] = np.log(eligible[DENOMINATOR_COL].astype(float))

    non_agl_denom = eligible[NON_AGL_COUNT_COLS].sum(axis=1)
    eligible["non_agl_total"] = non_agl_denom
    eligible["has_positive_non_agl"] = non_agl_denom > 0

    for count_col, q_col in zip(NON_AGL_COUNT_COLS, SUBCOMP_COLS):
        # Exact zeros remain exact zeros; zero-denominator rows become NaN and are excluded from subcomp
        eligible[q_col] = np.where(
            eligible["has_positive_non_agl"],
            eligible[count_col] / non_agl_denom,
            np.nan,
        )

    n_zero_non_agl = int((~eligible["has_positive_non_agl"]).sum())
    flow_rows.append(
        {
            "step": "05_non_agl_denominator_check",
            "description": "Schools in eligible cohort with positive non-AGL denominator (> 0)",
            "n_total": int(eligible["has_positive_non_agl"].sum()),
            "n_cluster_1": int(((eligible["cluster_num"] == 1) & eligible["has_positive_non_agl"]).sum()),
            "n_cluster_2": int(((eligible["cluster_num"] == 2) & eligible["has_positive_non_agl"]).sum()),
            "excluded_from_prev": n_zero_non_agl,
            "notes": f"Zero non-AGL denominator schools excluded from subcomposition: {n_zero_non_agl}",
        }
    )

    meta = {
        "raw_columns": raw_cols,
        "assignment_columns": assign_cols,
        "cluster1_raw_label": c1_raw_label,
        "cluster2_raw_label": c2_raw_label,
        "raw_row_count": int(len(raw_df)),
        "assignment_row_count": int(len(assign_df)),
        "joined_row_count": int(len(merged)),
        "eligible_row_count": int(len(eligible)),
        "eligible_cluster_1_count": n_c1,
        "eligible_cluster_2_count": n_c2,
        "matches_expected_5841_2717_3124": expected_match,
        "zero_non_agl_denominator_count": n_zero_non_agl,
    }
    return eligible, pd.DataFrame(flow_rows), meta


def compute_smd(x_c2: np.ndarray, x_c1: np.ndarray) -> float:
    """Standardized mean difference: (mean_C2 - mean_C1) / sqrt((var_C2 + var_C1) / 2)."""
    if len(x_c2) < 2 or len(x_c1) < 2:
        return float("nan")
    m2, m1 = float(np.mean(x_c2)), float(np.mean(x_c1))
    v2, v1 = float(np.var(x_c2, ddof=1)), float(np.var(x_c1, ddof=1))
    pooled_sd = np.sqrt(0.5 * (v2 + v1))
    if pooled_sd == 0.0:
        return 0.0 if np.isclose(m2, m1) else float("nan")
    return (m2 - m1) / pooled_sd


def hellinger_distance_four_band(q2: np.ndarray, q1: np.ndarray) -> float:
    """
    Hellinger distance between two four-band probability vectors q2 and q1:
    H(q2, q1) = (1 / sqrt(2)) * sqrt(sum((sqrt(q2_k) - sqrt(q1_k))^2))
    """
    q2_clip = np.clip(np.asarray(q2, dtype=float), 0.0, 1.0)
    q1_clip = np.clip(np.asarray(q1, dtype=float), 0.0, 1.0)
    return float(np.linalg.norm(np.sqrt(q2_clip) - np.sqrt(q1_clip)) / np.sqrt(2.0))


def optimal_bipartite_caliper_match(
    df_pop: pd.DataFrame,
    metric: str,
    agl_caliper: float,
    std_caliper: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Exact 1:1 nearest-neighbor matching without replacement via minimum-weight
    bipartite assignment with dummy slack nodes.

    Maximizes matched pair count within caliper first, then minimizes total
    pair distance among maximum-cardinality matchings.
    """
    c1_df = df_pop.loc[df_pop["cluster_num"] == 1].reset_index(drop=True)
    c2_df = df_pop.loc[df_pop["cluster_num"] == 2].reset_index(drop=True)

    n1 = len(c1_df)
    n2 = len(c2_df)
    if n1 == 0 or n2 == 0:
        return pd.DataFrame(), {
            "n_c1_pre": n1,
            "n_c2_pre": n2,
            "n_matched_pairs": 0,
            "n_c1_unmatched": n1,
            "n_c2_unmatched": n2,
            "sd_agl_pooled": float("nan"),
            "sd_log_size_pooled": float("nan"),
        }

    agl1 = c1_df["agl"].to_numpy(dtype=float)[:, None]
    agl2 = c2_df["agl"].to_numpy(dtype=float)[None, :]
    abs_agl_diff = np.abs(agl1 - agl2)

    sd_agl_pooled = float("nan")
    sd_log_size_pooled = float("nan")

    if metric == "agl":
        dist_mat = abs_agl_diff
        valid_mask = abs_agl_diff <= (agl_caliper + 1e-12)
    elif metric == "agl_and_log_size":
        if std_caliper is None:
            raise ValueError("std_caliper must be provided for 'agl_and_log_size' metric.")
        v_agl1 = float(np.var(c1_df["agl"], ddof=1)) if n1 > 1 else 0.0
        v_agl2 = float(np.var(c2_df["agl"], ddof=1)) if n2 > 1 else 0.0
        sd_agl_pooled = float(np.sqrt(0.5 * (v_agl1 + v_agl2)))
        if sd_agl_pooled == 0.0:
            sd_agl_pooled = 1.0

        v_sz1 = float(np.var(c1_df["log_n_test_takers"], ddof=1)) if n1 > 1 else 0.0
        v_sz2 = float(np.var(c2_df["log_n_test_takers"], ddof=1)) if n2 > 1 else 0.0
        sd_log_size_pooled = float(np.sqrt(0.5 * (v_sz1 + v_sz2)))
        if sd_log_size_pooled == 0.0:
            sd_log_size_pooled = 1.0

        log1 = c1_df["log_n_test_takers"].to_numpy(dtype=float)[:, None]
        log2 = c2_df["log_n_test_takers"].to_numpy(dtype=float)[None, :]
        z_agl = abs_agl_diff / sd_agl_pooled
        z_log = np.abs(log1 - log2) / sd_log_size_pooled
        dist_mat = np.sqrt(z_agl ** 2 + z_log ** 2)

        # Enforce BOTH the hard AGL safety caliper and the standardized Euclidean caliper
        valid_mask = (abs_agl_diff <= (agl_caliper + 1e-12)) & (dist_mat <= (std_caliper + 1e-12))
    else:
        raise ValueError(f"Unsupported matching metric: {metric}")

    if not np.any(valid_mask):
        return pd.DataFrame(), {
            "n_c1_pre": n1,
            "n_c2_pre": n2,
            "n_matched_pairs": 0,
            "n_c1_unmatched": n1,
            "n_c2_unmatched": n2,
            "sd_agl_pooled": sd_agl_pooled,
            "sd_log_size_pooled": sd_log_size_pooled,
        }

    # Build (n1 + n2) x (n1 + n2) augmented cost matrix:
    # - Valid pairs get (-BIG_M + dist_mat) so maximum cardinality is prioritized first,
    #   and minimum total distance breaks ties among maximum-cardinality matchings.
    # - Dummy slack blocks (top-right n1 x n1, bottom-left n2 x n2, bottom-right n2 x n1) have 0.0 cost.
    # - Invalid pairs get +BIG_M so they are never selected.
    big_m = 1e6
    total_dim = n1 + n2
    aug_cost = np.zeros((total_dim, total_dim), dtype=float)
    top_left = np.where(valid_mask, -big_m + dist_mat, big_m)
    aug_cost[:n1, :n2] = top_left

    row_ind, col_ind = linear_sum_assignment(aug_cost)

    matched_pairs: List[Tuple[int, int, float, float]] = []
    for r, c in zip(row_ind, col_ind):
        if r < n1 and c < n2 and valid_mask[r, c]:
            matched_pairs.append((int(r), int(c), float(abs_agl_diff[r, c]), float(dist_mat[r, c])))

    # Deterministic ordering by pair mean AGL then school IDs
    matched_pairs.sort(
        key=lambda t: (
            0.5 * (float(c1_df.loc[t[0], "agl"]) + float(c2_df.loc[t[1], "agl"])),
            str(c1_df.loc[t[0], "_std_school_id"]),
            str(c2_df.loc[t[1], "_std_school_id"]),
        )
    )

    records: List[Dict[str, Any]] = []
    for pair_idx, (i1, i2, agl_diff, match_dist) in enumerate(matched_pairs, start=1):
        r1 = c1_df.loc[i1]
        r2 = c2_df.loc[i2]
        rec: Dict[str, Any] = {
            "pair_id": pair_idx,
            "c1_school_id": r1["_std_school_id"],
            "c2_school_id": r2["_std_school_id"],
            "c1_agl": float(r1["agl"]),
            "c2_agl": float(r2["agl"]),
            "c1_agl_pct": float(r1["agl_pct"]),
            "c2_agl_pct": float(r2["agl_pct"]),
            "agl_diff_c2_minus_c1": float(r2["agl"] - r1["agl"]),
            "abs_agl_diff": agl_diff,
            "abs_agl_diff_pp": agl_diff * 100.0,
            "matching_distance": match_dist,
            "c1_n_test_takers": int(r1[DENOMINATOR_COL]),
            "c2_n_test_takers": int(r2[DENOMINATOR_COL]),
            "c1_log_n_test_takers": float(r1["log_n_test_takers"]),
            "c2_log_n_test_takers": float(r2["log_n_test_takers"]),
            "c1_non_agl_total": int(r1["non_agl_total"]),
            "c2_non_agl_total": int(r2["non_agl_total"]),
            "valid_subcomposition_pair": bool(r1["has_positive_non_agl"] and r2["has_positive_non_agl"]),
        }
        for q_col in SUBCOMP_COLS:
            v1 = float(r1[q_col]) if pd.notna(r1[q_col]) else np.nan
            v2 = float(r2[q_col]) if pd.notna(r2[q_col]) else np.nan
            rec[f"c1_{q_col}"] = v1
            rec[f"c2_{q_col}"] = v2
            rec[f"diff_{q_col}_c2_minus_c1"] = (v2 - v1) if (np.isfinite(v1) and np.isfinite(v2)) else np.nan

        if rec["valid_subcomposition_pair"]:
            q1_vec = np.array([rec[f"c1_{q}"] for q in SUBCOMP_COLS], dtype=float)
            q2_vec = np.array([rec[f"c2_{q}"] for q in SUBCOMP_COLS], dtype=float)
            rec["pair_hellinger_distance"] = hellinger_distance_four_band(q2_vec, q1_vec)
        else:
            rec["pair_hellinger_distance"] = np.nan

        records.append(rec)

    pairs_df = pd.DataFrame(records)
    n_matched = len(pairs_df)
    match_info = {
        "n_c1_pre": n1,
        "n_c2_pre": n2,
        "n_matched_pairs": n_matched,
        "n_c1_unmatched": n1 - n_matched,
        "n_c2_unmatched": n2 - n_matched,
        "sd_agl_pooled": sd_agl_pooled,
        "sd_log_size_pooled": sd_log_size_pooled,
    }
    return pairs_df, match_info


def paired_bootstrap_evaluation(
    pairs_df: pd.DataFrame,
    n_replicates: int,
    rng: np.random.Generator,
) -> Tuple[Dict[str, Dict[str, float]], np.ndarray, np.ndarray]:
    """
    Paired bootstrap resampling of matched pairs (resampling whole pairs with replacement)
    to obtain 95% percentile intervals and SEs for:
    - Each of the four non-AGL component mean differences (Cluster 2 - Cluster 1)
    - Hellinger distance between the two matched group mean four-band subcompositions
    """
    valid_df = pairs_df.loc[pairs_df["valid_subcomposition_pair"]].reset_index(drop=True)
    m = len(valid_df)
    if m == 0:
        empty = {
            k: {
                "estimate": float("nan"),
                "boot_mean": float("nan"),
                "boot_se": float("nan"),
                "ci_lower_95": float("nan"),
                "ci_upper_95": float("nan"),
            }
            for k in SUBCOMP_COLS + ["hellinger_group_mean"]
        }
        return empty, np.empty((0, 4)), np.empty((0,))

    q1_mat = valid_df[[f"c1_{q}" for q in SUBCOMP_COLS]].to_numpy(dtype=float)
    q2_mat = valid_df[[f"c2_{q}" for q in SUBCOMP_COLS]].to_numpy(dtype=float)
    diff_mat = q2_mat - q1_mat  # shape (m, 4)

    obs_mean_q1 = np.mean(q1_mat, axis=0)
    obs_mean_q2 = np.mean(q2_mat, axis=0)
    obs_diff = obs_mean_q2 - obs_mean_q1
    obs_hellinger = hellinger_distance_four_band(obs_mean_q2, obs_mean_q1)

    boot_diffs = np.empty((n_replicates, 4), dtype=float)
    boot_hell = np.empty(n_replicates, dtype=float)

    # Chunked resampling keeps peak memory low even for large replicate counts
    chunk_size = 500
    start = 0
    while start < n_replicates:
        end = min(start + chunk_size, n_replicates)
        b_len = end - start
        idx = rng.integers(0, m, size=(b_len, m))

        b_q1_mean = np.mean(q1_mat[idx], axis=1)  # (b_len, 4)
        b_q2_mean = np.mean(q2_mat[idx], axis=1)  # (b_len, 4)
        boot_diffs[start:end] = b_q2_mean - b_q1_mean

        sqrt_diff = np.sqrt(np.clip(b_q2_mean, 0.0, 1.0)) - np.sqrt(np.clip(b_q1_mean, 0.0, 1.0))
        boot_hell[start:end] = np.linalg.norm(sqrt_diff, axis=1) / np.sqrt(2.0)
        start = end

    results: Dict[str, Dict[str, float]] = {}
    for j, q_col in enumerate(SUBCOMP_COLS):
        vals = boot_diffs[:, j]
        results[q_col] = {
            "estimate": float(obs_diff[j]),
            "boot_mean": float(np.mean(vals)),
            "boot_se": float(np.std(vals, ddof=1)),
            "ci_lower_95": float(np.percentile(vals, 2.5)),
            "ci_upper_95": float(np.percentile(vals, 97.5)),
        }

    results["hellinger_group_mean"] = {
        "estimate": float(obs_hellinger),
        "boot_mean": float(np.mean(boot_hell)),
        "boot_se": float(np.std(boot_hell, ddof=1)),
        "ci_lower_95": float(np.percentile(boot_hell, 2.5)),
        "ci_upper_95": float(np.percentile(boot_hell, 97.5)),
    }
    return results, boot_diffs, boot_hell


def evaluate_specification(
    spec_id: str,
    spec_label: str,
    is_primary: bool,
    df_eligible: pd.DataFrame,
    agl_lower: float,
    agl_upper: float,
    min_size: int,
    metric: str,
    agl_caliper: float,
    std_caliper: Optional[float],
    n_boot: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    sub = df_eligible.loc[
        (df_eligible[DENOMINATOR_COL] >= min_size)
        & (df_eligible["agl"] >= (agl_lower - 1e-12))
        & (df_eligible["agl"] <= (agl_upper + 1e-12))
    ].copy()

    pairs_df, match_info = optimal_bipartite_caliper_match(
        df_pop=sub,
        metric=metric,
        agl_caliper=agl_caliper,
        std_caliper=std_caliper,
    )

    n_pairs = match_info["n_matched_pairs"]
    pre_c1 = sub.loc[sub["cluster_num"] == 1]
    pre_c2 = sub.loc[sub["cluster_num"] == 2]

    smd_agl_pre = compute_smd(pre_c2["agl"].to_numpy(), pre_c1["agl"].to_numpy())
    smd_size_pre = compute_smd(
        pre_c2[DENOMINATOR_COL].to_numpy(dtype=float),
        pre_c1[DENOMINATOR_COL].to_numpy(dtype=float),
    )
    smd_log_size_pre = compute_smd(
        pre_c2["log_n_test_takers"].to_numpy(),
        pre_c1["log_n_test_takers"].to_numpy(),
    )

    if n_pairs > 0:
        smd_agl_post = compute_smd(pairs_df["c2_agl"].to_numpy(), pairs_df["c1_agl"].to_numpy())
        smd_size_post = compute_smd(
            pairs_df["c2_n_test_takers"].to_numpy(dtype=float),
            pairs_df["c1_n_test_takers"].to_numpy(dtype=float),
        )
        smd_log_size_post = compute_smd(
            pairs_df["c2_log_n_test_takers"].to_numpy(),
            pairs_df["c1_log_n_test_takers"].to_numpy(),
        )

        abs_diff = pairs_df["abs_agl_diff"].to_numpy()
        mean_abs_agl_diff = float(np.mean(abs_diff))
        median_abs_agl_diff = float(np.median(abs_diff))
        max_abs_agl_diff = float(np.max(abs_diff))
    else:
        smd_agl_post = float("nan")
        smd_size_post = float("nan")
        smd_log_size_post = float("nan")
        mean_abs_agl_diff = float("nan")
        median_abs_agl_diff = float("nan")
        max_abs_agl_diff = float("nan")

    # Balance rows
    balance_rows: List[Dict[str, Any]] = []
    covariate_specs = [
        ("agl", "AGL Proportion", "agl", "c1_agl", "c2_agl", smd_agl_pre, smd_agl_post),
        (
            "n_test_takers",
            "School Size (n_test_takers)",
            DENOMINATOR_COL,
            "c1_n_test_takers",
            "c2_n_test_takers",
            smd_size_pre,
            smd_size_post,
        ),
        (
            "log_n_test_takers",
            "Log School Size log(n_test_takers)",
            "log_n_test_takers",
            "c1_log_n_test_takers",
            "c2_log_n_test_takers",
            smd_log_size_pre,
            smd_log_size_post,
        ),
    ]

    for cov_key, cov_label, raw_col, c1_col, c2_col, smd_pre, smd_post in covariate_specs:
        v1_pre = pre_c1[raw_col].to_numpy(dtype=float)
        v2_pre = pre_c2[raw_col].to_numpy(dtype=float)
        balance_rows.append(
            {
                "spec_id": spec_id,
                "spec_label": spec_label,
                "stage": "pre_matching",
                "covariate": cov_key,
                "covariate_label": cov_label,
                "n_c1": len(v1_pre),
                "n_c2": len(v2_pre),
                "c1_mean": float(np.mean(v1_pre)) if len(v1_pre) else np.nan,
                "c1_sd": float(np.std(v1_pre, ddof=1)) if len(v1_pre) > 1 else np.nan,
                "c1_median": float(np.median(v1_pre)) if len(v1_pre) else np.nan,
                "c1_iqr": float(np.percentile(v1_pre, 75) - np.percentile(v1_pre, 25)) if len(v1_pre) else np.nan,
                "c2_mean": float(np.mean(v2_pre)) if len(v2_pre) else np.nan,
                "c2_sd": float(np.std(v2_pre, ddof=1)) if len(v2_pre) > 1 else np.nan,
                "c2_median": float(np.median(v2_pre)) if len(v2_pre) else np.nan,
                "c2_iqr": float(np.percentile(v2_pre, 75) - np.percentile(v2_pre, 25)) if len(v2_pre) else np.nan,
                "smd_c2_minus_c1": smd_pre,
                "abs_smd": abs(smd_pre) if np.isfinite(smd_pre) else np.nan,
            }
        )

        if n_pairs > 0:
            v1_post = pairs_df[c1_col].to_numpy(dtype=float)
            v2_post = pairs_df[c2_col].to_numpy(dtype=float)
            balance_rows.append(
                {
                    "spec_id": spec_id,
                    "spec_label": spec_label,
                    "stage": "post_matching",
                    "covariate": cov_key,
                    "covariate_label": cov_label,
                    "n_c1": len(v1_post),
                    "n_c2": len(v2_post),
                    "c1_mean": float(np.mean(v1_post)),
                    "c1_sd": float(np.std(v1_post, ddof=1)) if len(v1_post) > 1 else np.nan,
                    "c1_median": float(np.median(v1_post)),
                    "c1_iqr": float(np.percentile(v1_post, 75) - np.percentile(v1_post, 25)),
                    "c2_mean": float(np.mean(v2_post)),
                    "c2_sd": float(np.std(v2_post, ddof=1)) if len(v2_post) > 1 else np.nan,
                    "c2_median": float(np.median(v2_post)),
                    "c2_iqr": float(np.percentile(v2_post, 75) - np.percentile(v2_post, 25)),
                    "smd_c2_minus_c1": smd_post,
                    "abs_smd": abs(smd_post) if np.isfinite(smd_post) else np.nan,
                }
            )

    # Subcomposition analysis (excluding any pair with zero non-AGL denominator)
    valid_pairs = (
        pairs_df.loc[pairs_df["valid_subcomposition_pair"]].reset_index(drop=True)
        if n_pairs > 0
        else pd.DataFrame()
    )
    n_valid_subcomp_pairs = len(valid_pairs)
    n_excluded_zero_non_agl_pairs = n_pairs - n_valid_subcomp_pairs

    boot_stats, boot_diffs, boot_hell = paired_bootstrap_evaluation(
        pairs_df=pairs_df, n_replicates=n_boot, rng=rng
    )

    profile_rows: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []

    if n_valid_subcomp_pairs > 0:
        for band_label, q_col in zip(BAND_LABELS, SUBCOMP_COLS):
            c1_vals = valid_pairs[f"c1_{q_col}"].to_numpy(dtype=float)
            c2_vals = valid_pairs[f"c2_{q_col}"].to_numpy(dtype=float)
            p_diffs = c2_vals - c1_vals

            for clus_num, vals in [(1, c1_vals), (2, c2_vals)]:
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                profile_rows.append(
                    {
                        "spec_id": spec_id,
                        "spec_label": spec_label,
                        "cluster": f"Cluster {clus_num}",
                        "band": band_label,
                        "q_col": q_col,
                        "n_pairs": n_valid_subcomp_pairs,
                        "mean_proportion": float(np.mean(vals)),
                        "mean_pct": float(np.mean(vals) * 100.0),
                        "sd_proportion": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                        "marginal_median_proportion": float(q50),
                        "marginal_q25_proportion": float(q25),
                        "marginal_q75_proportion": float(q75),
                        "marginal_iqr_proportion": float(q75 - q25),
                        "zero_count": int(np.sum(vals == 0.0)),
                        "zero_pct": float(np.mean(vals == 0.0) * 100.0),
                        "summary_note": (
                            "Medians and IQRs are marginal component-wise summaries and "
                            "do not sum to 1.0 across bands."
                        ),
                    }
                )

            b_info = boot_stats[q_col]
            d_q25, d_q50, d_q75 = np.percentile(p_diffs, [25, 50, 75])
            diff_rows.append(
                {
                    "spec_id": spec_id,
                    "spec_label": spec_label,
                    "band": band_label,
                    "q_col": q_col,
                    "is_primary_focus_band": band_label in {"Low Emerging", "Transitioning"},
                    "n_pairs": n_valid_subcomp_pairs,
                    "c1_mean": float(np.mean(c1_vals)),
                    "c2_mean": float(np.mean(c2_vals)),
                    "mean_diff_c2_minus_c1": b_info["estimate"],
                    "mean_diff_pp": b_info["estimate"] * 100.0,
                    "boot_ci_lower_95": b_info["ci_lower_95"],
                    "boot_ci_upper_95": b_info["ci_upper_95"],
                    "boot_ci_lower_95_pp": b_info["ci_lower_95"] * 100.0,
                    "boot_ci_upper_95_pp": b_info["ci_upper_95"] * 100.0,
                    "boot_se": b_info["boot_se"],
                    "paired_median_diff": float(d_q50),
                    "paired_iqr_diff": float(d_q75 - d_q25),
                    "paired_sd_diff": float(np.std(p_diffs, ddof=1)) if len(p_diffs) > 1 else np.nan,
                    "exploratory_ref_shift_pp": EXPLORATORY_SHIFT_PP_REF,
                    "reference_note": (
                        "10 pp reference is an exploratory benchmark only, not a universal cutoff."
                    ),
                }
            )

        # Add Hellinger distance row to diff_rows
        h_info = boot_stats["hellinger_group_mean"]
        pair_h = valid_pairs["pair_hellinger_distance"].to_numpy(dtype=float)
        diff_rows.append(
            {
                "spec_id": spec_id,
                "spec_label": spec_label,
                "band": "Four-Band Hellinger Distance (Group Mean Profiles)",
                "q_col": "hellinger_group_mean",
                "is_primary_focus_band": True,
                "n_pairs": n_valid_subcomp_pairs,
                "c1_mean": np.nan,
                "c2_mean": np.nan,
                "mean_diff_c2_minus_c1": h_info["estimate"],
                "mean_diff_pp": np.nan,
                "boot_ci_lower_95": h_info["ci_lower_95"],
                "boot_ci_upper_95": h_info["ci_upper_95"],
                "boot_ci_lower_95_pp": np.nan,
                "boot_ci_upper_95_pp": np.nan,
                "boot_se": h_info["boot_se"],
                "paired_median_diff": float(np.median(pair_h)),
                "paired_iqr_diff": float(np.percentile(pair_h, 75) - np.percentile(pair_h, 25)),
                "paired_sd_diff": float(np.std(pair_h, ddof=1)) if len(pair_h) > 1 else np.nan,
                "exploratory_ref_shift_pp": np.nan,
                "reference_note": (
                    f"Exploratory Hellinger reference = {EXPLORATORY_HELLINGER_REF:.2f} "
                    "(judgment benchmark only, not an established standard)."
                ),
            }
        )

        for metric_key, b_vals in boot_stats.items():
            boot_rows.append(
                {
                    "spec_id": spec_id,
                    "spec_label": spec_label,
                    "metric": metric_key,
                    "n_pairs": n_valid_subcomp_pairs,
                    "n_replicates": n_boot,
                    "point_estimate": b_vals["estimate"],
                    "bootstrap_mean": b_vals["boot_mean"],
                    "bootstrap_se": b_vals["boot_se"],
                    "ci_lower_95": b_vals["ci_lower_95"],
                    "ci_upper_95": b_vals["ci_upper_95"],
                }
            )

    summary_row = {
        "spec_id": spec_id,
        "spec_label": spec_label,
        "is_primary": is_primary,
        "agl_lower_pct": round(agl_lower * 100.0, 4),
        "agl_upper_pct": round(agl_upper * 100.0, 4),
        "min_school_size": min_size,
        "matching_metric": metric,
        "agl_caliper_prop": agl_caliper,
        "agl_caliper_pp": agl_caliper * 100.0,
        "std_caliper": std_caliper if std_caliper is not None else np.nan,
        "n_c1_pre_matching": match_info["n_c1_pre"],
        "n_c2_pre_matching": match_info["n_c2_pre"],
        "n_matched_pairs": n_pairs,
        "n_c1_unmatched": match_info["n_c1_unmatched"],
        "n_c2_unmatched": match_info["n_c2_unmatched"],
        "n_excluded_zero_non_agl_pairs": n_excluded_zero_non_agl_pairs,
        "n_valid_subcomp_pairs": n_valid_subcomp_pairs,
        "mean_abs_agl_diff_pp": mean_abs_agl_diff * 100.0 if np.isfinite(mean_abs_agl_diff) else np.nan,
        "median_abs_agl_diff_pp": median_abs_agl_diff * 100.0 if np.isfinite(median_abs_agl_diff) else np.nan,
        "max_abs_agl_diff_pp": max_abs_agl_diff * 100.0 if np.isfinite(max_abs_agl_diff) else np.nan,
        "smd_agl_pre": smd_agl_pre,
        "smd_agl_post": smd_agl_post,
        "smd_n_test_takers_pre": smd_size_pre,
        "smd_n_test_takers_post": smd_size_post,
        "smd_log_n_test_takers_pre": smd_log_size_pre,
        "smd_log_n_test_takers_post": smd_log_size_post,
        "low_emerging_diff_pp": (
            boot_stats["q_low_emerging"]["estimate"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "low_emerging_ci_low_pp": (
            boot_stats["q_low_emerging"]["ci_lower_95"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "low_emerging_ci_high_pp": (
            boot_stats["q_low_emerging"]["ci_upper_95"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "high_emerging_diff_pp": (
            boot_stats["q_high_emerging"]["estimate"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "developing_diff_pp": (
            boot_stats["q_developing"]["estimate"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "transitioning_diff_pp": (
            boot_stats["q_transitioning"]["estimate"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "transitioning_ci_low_pp": (
            boot_stats["q_transitioning"]["ci_lower_95"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "transitioning_ci_high_pp": (
            boot_stats["q_transitioning"]["ci_upper_95"] * 100.0
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "hellinger_group_mean": (
            boot_stats["hellinger_group_mean"]["estimate"]
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "hellinger_ci_low": (
            boot_stats["hellinger_group_mean"]["ci_lower_95"]
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
        "hellinger_ci_high": (
            boot_stats["hellinger_group_mean"]["ci_upper_95"]
            if n_valid_subcomp_pairs > 0
            else np.nan
        ),
    }

    return {
        "summary_row": summary_row,
        "balance_rows": balance_rows,
        "pairs_df": pairs_df,
        "profile_rows": profile_rows,
        "diff_rows": diff_rows,
        "boot_rows": boot_rows,
        "sub_df": sub,
    }


def generate_figures(
    fig_dir: Path,
    df_eligible: pd.DataFrame,
    primary_eval: Dict[str, Any],
    sensitivity_df: pd.DataFrame,
    agl_lower: float,
    agl_upper: float,
) -> List[str]:
    saved_figs: List[str] = []
    c1_color = "#1f77b4"
    c2_color = "#d95f02"

    # Figure 1: AGL Overlap & Covariate Balance (Love Plot)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    ax0 = axes[0]
    c1_agl_pct = df_eligible.loc[df_eligible["cluster_num"] == 1, "agl_pct"].to_numpy()
    c2_agl_pct = df_eligible.loc[df_eligible["cluster_num"] == 2, "agl_pct"].to_numpy()
    upper_plot = min(60.0, float(np.percentile(df_eligible["agl_pct"], 99.5)))
    bins = np.linspace(0.0, max(upper_plot, agl_upper * 100.0 + 5.0), 45)

    ax0.hist(c1_agl_pct, bins=bins, alpha=0.55, density=True, color=c1_color, label="Cluster 1")
    ax0.hist(c2_agl_pct, bins=bins, alpha=0.55, density=True, color=c2_color, label="Cluster 2")
    ax0.axvspan(
        agl_lower * 100.0,
        agl_upper * 100.0,
        color="#66a61e",
        alpha=0.18,
        label=f"Primary Window ({agl_lower*100:.1f}%–{agl_upper*100:.1f}%)",
    )
    ax0.set_xlabel("School At Grade Level (AGL, %)")
    ax0.set_ylabel("Density")
    ax0.set_title("A. Cohort AGL Overlap & Boundary Region")
    ax0.legend(frameon=True, fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    ax1 = axes[1]
    bal_df = pd.DataFrame(primary_eval["balance_rows"])
    cov_order = ["agl", "log_n_test_takers", "n_test_takers"]
    cov_labels = ["AGL Proportion", "log(n_test_takers)", "n_test_takers"]
    y_pos = np.arange(len(cov_order))

    pre_vals = [
        float(bal_df.loc[(bal_df["stage"] == "pre_matching") & (bal_df["covariate"] == k), "abs_smd"].iloc[0])
        for k in cov_order
    ]
    post_vals = [
        float(bal_df.loc[(bal_df["stage"] == "post_matching") & (bal_df["covariate"] == k), "abs_smd"].iloc[0])
        for k in cov_order
    ]

    ax1.scatter(pre_vals, y_pos, color="#7570b3", s=70, label="Pre-Matching (Window)", zorder=3)
    ax1.scatter(post_vals, y_pos, color="#1b9e77", s=70, marker="D", label="Post-Matching (1:1)", zorder=4)
    for y_i, x0, x1 in zip(y_pos, pre_vals, post_vals):
        ax1.plot([x0, x1], [y_i, y_i], color="#888888", linestyle="--", linewidth=1.0, zorder=2)
    ax1.axvline(0.10, color="#444444", linestyle=":", linewidth=1.0, label="|SMD| = 0.10 Reference")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cov_labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Absolute Standardized Mean Difference |SMD|")
    ax1.set_title("B. Covariate Balance in Primary Window")
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    f1_path = fig_dir / "fig01_agl_overlap_and_matching.png"
    fig.savefig(f1_path)
    plt.close(fig)
    saved_figs.append(f1_path.name)

    # Figure 2: Matched 4-Band Subcomposition Profiles & Paired Differences
    prof_df = pd.DataFrame(primary_eval["profile_rows"])
    diff_df = pd.DataFrame(primary_eval["diff_rows"])
    comp_diff_df = diff_df.loc[diff_df["q_col"].isin(SUBCOMP_COLS)].copy()

    if not prof_df.empty and not comp_diff_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

        ax0 = axes[0]
        x = np.arange(len(BAND_LABELS))
        width = 0.36
        c1_means = [
            float(prof_df.loc[(prof_df["cluster"] == "Cluster 1") & (prof_df["band"] == b), "mean_pct"].iloc[0])
            for b in BAND_LABELS
        ]
        c2_means = [
            float(prof_df.loc[(prof_df["cluster"] == "Cluster 2") & (prof_df["band"] == b), "mean_pct"].iloc[0])
            for b in BAND_LABELS
        ]
        ax0.bar(x - width / 2, c1_means, width, color=c1_color, label="Cluster 1 (Matched)")
        ax0.bar(x + width / 2, c2_means, width, color=c2_color, label="Cluster 2 (Matched)")
        ax0.set_xticks(x)
        ax0.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
        ax0.set_ylabel("Mean Non-AGL Subcomposition (%)")
        ax0.set_title("A. Matched Four-Band Non-AGL Subcompositions")
        ax0.legend(frameon=True, fontsize=8.5)
        ax0.grid(axis="y", alpha=0.25)

        ax1 = axes[1]
        diffs_pp = [
            float(comp_diff_df.loc[comp_diff_df["band"] == b, "mean_diff_pp"].iloc[0])
            for b in BAND_LABELS
        ]
        ci_lows = [
            float(comp_diff_df.loc[comp_diff_df["band"] == b, "boot_ci_lower_95_pp"].iloc[0])
            for b in BAND_LABELS
        ]
        ci_highs = [
            float(comp_diff_df.loc[comp_diff_df["band"] == b, "boot_ci_upper_95_pp"].iloc[0])
            for b in BAND_LABELS
        ]
        yerr_low = np.array(diffs_pp) - np.array(ci_lows)
        yerr_high = np.array(ci_highs) - np.array(diffs_pp)

        ax1.axhline(0.0, color="#222222", linewidth=1.0)
        ax1.errorbar(
            x,
            diffs_pp,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            color="#e7298a",
            ecolor="#e7298a",
            elinewidth=1.8,
            capsize=4,
            markersize=7,
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
        ax1.set_ylabel("Cluster 2 minus Cluster 1 (Percentage Points)")
        ax1.set_title("B. Paired Mean Differences & 95% Bootstrap CIs")
        ax1.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        f2_path = fig_dir / "fig02_matched_non_agl_profiles.png"
        fig.savefig(f2_path)
        plt.close(fig)
        saved_figs.append(f2_path.name)

    # Figure 3: Sensitivity Comparison Forest Plot
    valid_sens = sensitivity_df.loc[sensitivity_df["n_valid_subcomp_pairs"] > 0].copy()
    if not valid_sens.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=160, sharey=True)
        y_idx = np.arange(len(valid_sens))
        labels = [
            f"{row['spec_label']} (n={int(row['n_valid_subcomp_pairs'])})"
            for _, row in valid_sens.iterrows()
        ]

        ax0 = axes[0]
        ax0.axvline(0.0, color="#333333", linewidth=1.0)
        le_est = valid_sens["low_emerging_diff_pp"].to_numpy()
        le_err = [
            le_est - valid_sens["low_emerging_ci_low_pp"].to_numpy(),
            valid_sens["low_emerging_ci_high_pp"].to_numpy() - le_est,
        ]
        tr_est = valid_sens["transitioning_diff_pp"].to_numpy()
        tr_err = [
            tr_est - valid_sens["transitioning_ci_low_pp"].to_numpy(),
            valid_sens["transitioning_ci_high_pp"].to_numpy() - tr_est,
        ]
        ax0.errorbar(
            le_est, y_idx - 0.14, xerr=le_err, fmt="o", color="#d95f02", capsize=3, label="Low Emerging (C2 - C1)"
        )
        ax0.errorbar(
            tr_est, y_idx + 0.14, xerr=tr_err, fmt="s", color="#1f77b4", capsize=3, label="Transitioning (C2 - C1)"
        )
        ax0.set_yticks(y_idx)
        ax0.set_yticklabels(labels, fontsize=8.5)
        ax0.invert_yaxis()
        ax0.set_xlabel("Paired Mean Shift (Percentage Points, 95% Bootstrap CI)")
        ax0.set_title("A. Key Component Shifts Across Specifications")
        ax0.legend(frameon=True, fontsize=8)
        ax0.grid(axis="x", alpha=0.25)

        ax1 = axes[1]
        h_est = valid_sens["hellinger_group_mean"].to_numpy()
        h_err = [
            h_est - valid_sens["hellinger_ci_low"].to_numpy(),
            valid_sens["hellinger_ci_high"].to_numpy() - h_est,
        ]
        ax1.errorbar(
            h_est, y_idx, xerr=h_err, fmt="D", color="#1b9e77", capsize=3, label="Four-Band Hellinger Distance"
        )
        ax1.axvline(
            EXPLORATORY_HELLINGER_REF,
            color="#666666",
            linestyle="--",
            linewidth=1.0,
            label=f"Exploratory Ref ({EXPLORATORY_HELLINGER_REF:.2f}, non-standard)",
        )
        ax1.set_xlabel("Hellinger Distance Between Mean Subcompositions")
        ax1.set_title("B. Four-Band Profile Separation & 95% CI")
        ax1.legend(frameon=True, fontsize=8)
        ax1.grid(axis="x", alpha=0.25)

        fig.tight_layout()
        f3_path = fig_dir / "fig03_sensitivity_forest.png"
        fig.savefig(f3_path)
        plt.close(fig)
        saved_figs.append(f3_path.name)

    return saved_figs


def main() -> None:
    args = parse_args()

    if args.bootstrap_replicates < 2000:
        raise ValueError(
            f"--bootstrap-replicates must be at least 2000 (got {args.bootstrap_replicates})."
        )
    if not (0.0 <= args.agl_lower < args.agl_upper <= 1.0):
        raise ValueError(
            f"Invalid AGL window [{args.agl_lower}, {args.agl_upper}]. Must satisfy 0 <= lower < upper <= 1."
        )
    if args.agl_caliper <= 0.0:
        raise ValueError("--agl-caliper must be positive.")

    raw_path = Path(args.input)
    assign_path = Path(args.assignments)
    output_root = Path(args.output_root)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CRLA CSV not found: {raw_path}")
    if not assign_path.exists():
        raise FileNotFoundError(f"Assignment CSV not found: {assign_path}")

    run_dir = create_run_directory(output_root)
    logger = setup_logger(run_dir)
    logger.info("Initialized Experiment 01 run directory: %s", run_dir)

    raw_sha256 = compute_sha256(raw_path)
    assign_sha256 = compute_sha256(assign_path)

    df_eligible, cohort_flow_df, cohort_meta = validate_and_merge_cohort(
        raw_path=raw_path,
        assign_path=assign_path,
        school_id_col=args.school_id_col,
        assign_id_col=args.assignment_id_col,
        cluster_col=args.cluster_col,
        c1_label_arg=args.cluster1_label,
        c2_label_arg=args.cluster2_label,
        min_school_size=args.min_school_size,
        logger=logger,
    )

    # Compute adequate common-support AGL overlap bounds across eligible cohort
    c1_agl_all = df_eligible.loc[df_eligible["cluster_num"] == 1, "agl"]
    c2_agl_all = df_eligible.loc[df_eligible["cluster_num"] == 2, "agl"]
    overlap_lower = float(max(c1_agl_all.min(), c2_agl_all.min()))
    overlap_upper = float(min(c1_agl_all.max(), c2_agl_all.max()))
    if overlap_lower >= overlap_upper:
        raise ValueError(
            f"No positive common AGL support between clusters: [{overlap_lower}, {overlap_upper}]."
        )

    # Record pre-matching population counts in cohort_flow.csv
    pop_definitions = [
        ("pop_primary_08_to_14_pct", "Primary AGL boundary window (8%–14%)", args.agl_lower, args.agl_upper, args.min_school_size),
        ("pop_sens_06_to_16_pct", "Sensitivity wider AGL window (6%–16%)", 0.06, 0.16, args.min_school_size),
        ("pop_sens_09_to_13_pct", "Sensitivity narrower AGL window (9%–13%)", 0.09, 0.13, args.min_school_size),
        (
            "pop_sens_adequate_overlap",
            f"All eligible schools in common AGL support ({overlap_lower*100:.2f}%–{overlap_upper*100:.2f}%)",
            overlap_lower,
            overlap_upper,
            args.min_school_size,
        ),
        ("pop_sens_size_ge_30", "Sensitivity n_test_takers >= 30 in 8%–14% AGL", args.agl_lower, args.agl_upper, 30),
        ("pop_sens_size_ge_50", "Sensitivity n_test_takers >= 50 in 8%–14% AGL", args.agl_lower, args.agl_upper, 50),
    ]
    extra_flow_rows: List[Dict[str, Any]] = []
    for pop_id, pop_desc, lo, hi, m_sz in pop_definitions:
        sub_p = df_eligible.loc[
            (df_eligible[DENOMINATOR_COL] >= m_sz)
            & (df_eligible["agl"] >= (lo - 1e-12))
            & (df_eligible["agl"] <= (hi + 1e-12))
        ]
        extra_flow_rows.append(
            {
                "step": pop_id,
                "description": pop_desc,
                "n_total": int(len(sub_p)),
                "n_cluster_1": int((sub_p["cluster_num"] == 1).sum()),
                "n_cluster_2": int((sub_p["cluster_num"] == 2).sum()),
                "excluded_from_prev": int(len(df_eligible) - len(sub_p)),
                "notes": f"Pre-matching subpopulation: AGL [{lo*100:.2f}%, {hi*100:.2f}%], n >= {m_sz}",
            }
        )
    cohort_flow_df = pd.concat([cohort_flow_df, pd.DataFrame(extra_flow_rows)], ignore_index=True)

    # Full specification matrix: Primary + all required sensitivities
    specifications = [
        {
            "spec_id": "S0_primary_8_14_cal005",
            "spec_label": "Primary: 8%-14% AGL, cal=0.50pp, n>=12",
            "is_primary": True,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S1_caliper_025pp",
            "spec_label": "Sens Caliper 0.25pp: 8%-14% AGL, cal=0.25pp",
            "is_primary": False,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": 0.0025,
            "std_caliper": None,
        },
        {
            "spec_id": "S2_caliper_100pp",
            "spec_label": "Sens Caliper 1.00pp: 8%-14% AGL, cal=1.00pp",
            "is_primary": False,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": 0.0100,
            "std_caliper": None,
        },
        {
            "spec_id": "S3_window_6_16",
            "spec_label": "Sens Window 6%-16% AGL, cal=0.50pp",
            "is_primary": False,
            "agl_lower": 0.06,
            "agl_upper": 0.16,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S4_window_9_13",
            "spec_label": "Sens Window 9%-13% AGL, cal=0.50pp",
            "is_primary": False,
            "agl_lower": 0.09,
            "agl_upper": 0.13,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S5_adequate_overlap",
            "spec_label": f"Sens Adequate Overlap ({overlap_lower*100:.1f}%-{overlap_upper*100:.1f}%), cal=0.50pp",
            "is_primary": False,
            "agl_lower": overlap_lower,
            "agl_upper": overlap_upper,
            "min_size": args.min_school_size,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S6_size_ge_30",
            "spec_label": "Sens School Size n>=30: 8%-14% AGL, cal=0.50pp",
            "is_primary": False,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": 30,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S7_size_ge_50",
            "spec_label": "Sens School Size n>=50: 8%-14% AGL, cal=0.50pp",
            "is_primary": False,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": 50,
            "metric": "agl",
            "agl_caliper": args.agl_caliper,
            "std_caliper": None,
        },
        {
            "spec_id": "S8_size_adjusted_log_n",
            "spec_label": f"Sens Size-Adjusted (AGL + log_n, std_cal={args.size_adj_std_caliper:.2f})",
            "is_primary": False,
            "agl_lower": args.agl_lower,
            "agl_upper": args.agl_upper,
            "min_size": args.min_school_size,
            "metric": "agl_and_log_size",
            "agl_caliper": args.agl_caliper,
            "std_caliper": args.size_adj_std_caliper,
        },
    ]

    rng = np.random.default_rng(args.random_seed)

    all_summary_rows: List[Dict[str, Any]] = []
    all_balance_rows: List[Dict[str, Any]] = []
    all_profile_rows: List[Dict[str, Any]] = []
    all_diff_rows: List[Dict[str, Any]] = []
    all_boot_rows: List[Dict[str, Any]] = []
    primary_eval: Optional[Dict[str, Any]] = None

    for spec in specifications:
        logger.info("Running specification: %s", spec["spec_label"])
        res = evaluate_specification(
            spec_id=spec["spec_id"],
            spec_label=spec["spec_label"],
            is_primary=spec["is_primary"],
            df_eligible=df_eligible,
            agl_lower=spec["agl_lower"],
            agl_upper=spec["agl_upper"],
            min_size=spec["min_size"],
            metric=spec["metric"],
            agl_caliper=spec["agl_caliper"],
            std_caliper=spec["std_caliper"],
            n_boot=args.bootstrap_replicates,
            rng=rng,
        )
        all_summary_rows.append(res["summary_row"])
        all_balance_rows.extend(res["balance_rows"])
        all_profile_rows.extend(res["profile_rows"])
        all_diff_rows.extend(res["diff_rows"])
        all_boot_rows.extend(res["boot_rows"])

        if spec["is_primary"]:
            primary_eval = res

    assert primary_eval is not None

    # Evaluate whether school-size-adjusted matching improved balance over primary AGL-only matching
    prim_row = all_summary_rows[0]
    size_adj_row = next(r for r in all_summary_rows if r["spec_id"] == "S8_size_adjusted_log_n")
    log_size_smd_improved = bool(
        abs(size_adj_row["smd_log_n_test_takers_post"]) < abs(prim_row["smd_log_n_test_takers_post"])
    )
    raw_size_smd_improved = bool(
        abs(size_adj_row["smd_n_test_takers_post"]) < abs(prim_row["smd_n_test_takers_post"])
    )
    logger.info(
        "Size-adjusted matching check: |SMD log_n| primary=%.4f vs size-adjusted=%.4f (improved=%s); "
        "|SMD n| primary=%.4f vs size-adjusted=%.4f (improved=%s)",
        abs(prim_row["smd_log_n_test_takers_post"]),
        abs(size_adj_row["smd_log_n_test_takers_post"]),
        log_size_smd_improved,
        abs(prim_row["smd_n_test_takers_post"]),
        abs(size_adj_row["smd_n_test_takers_post"]),
        raw_size_smd_improved,
    )

    # Assemble CSV tables
    tables_dir = run_dir / "tables"
    matching_results_df = pd.DataFrame([prim_row])
    sensitivity_df = pd.DataFrame(all_summary_rows)
    matching_balance_df = pd.DataFrame(all_balance_rows)
    matched_pair_records_df = primary_eval["pairs_df"].copy()
    matched_pair_records_df.insert(0, "spec_id", prim_row["spec_id"])
    matched_group_profiles_df = pd.DataFrame(all_profile_rows)
    paired_component_differences_df = pd.DataFrame(all_diff_rows)
    bootstrap_intervals_df = pd.DataFrame(all_boot_rows)

    table_outputs: Dict[str, pd.DataFrame] = {
        "cohort_flow.csv": cohort_flow_df,
        "matching_results.csv": matching_results_df,
        "matching_balance.csv": matching_balance_df,
        "matched_pair_records.csv": matched_pair_records_df,
        "matched_group_profiles.csv": matched_group_profiles_df,
        "paired_component_differences.csv": paired_component_differences_df,
        "bootstrap_intervals.csv": bootstrap_intervals_df,
        "sensitivity_comparison.csv": sensitivity_df,
    }

    for fname, df_out in table_outputs.items():
        df_out.to_csv(tables_dir / fname, index=False, encoding="utf-8")

    # Generate diagnostic figures
    saved_figs = generate_figures(
        fig_dir=run_dir / "figures",
        df_eligible=df_eligible,
        primary_eval=primary_eval,
        sensitivity_df=sensitivity_df,
        agl_lower=args.agl_lower,
        agl_upper=args.agl_upper,
    )

    # Package version provenance
    import scipy

    package_versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }

    analysis_summary = {
        "experiment": "Experiment 01 — AGL-Matched Comparison of Non-AGL Proficiency Compositions",
        "run_timestamp": datetime.now().isoformat(),
        "cohort_validation": cohort_meta,
        "primary_specification": prim_row,
        "size_balance_diagnostic": {
            "primary_abs_smd_log_n": abs(prim_row["smd_log_n_test_takers_post"]),
            "size_adjusted_abs_smd_log_n": abs(size_adj_row["smd_log_n_test_takers_post"]),
            "log_size_balance_improved": log_size_smd_improved,
            "primary_abs_smd_raw_n": abs(prim_row["smd_n_test_takers_post"]),
            "size_adjusted_abs_smd_raw_n": abs(size_adj_row["smd_n_test_takers_post"]),
            "raw_size_balance_improved": raw_size_smd_improved,
        },
        "sensitivity_summary": all_summary_rows,
        "exploratory_benchmarks_disclaimer": {
            "hellinger_reference": EXPLORATORY_HELLINGER_REF,
            "shift_percentage_points_reference": EXPLORATORY_SHIFT_PP_REF,
            "status": (
                "Exploratory judgment benchmarks only; NOT universal statistical cutoffs "
                "or established standards."
            ),
        },
        "interpretation_safeguards": {
            "study_design": "Conditional descriptive comparison within matched AGL strata.",
            "post_selection_circularity": (
                "All five proficiency bands (including the four non-AGL bands analyzed here) "
                "entered the original Hellinger K=2 K-Means objective. Therefore, post-matching "
                "differences demonstrate descriptive separation conditional on AGL, NOT "
                "independent validation."
            ),
            "prohibited_claims": [
                "Does NOT prove naturally distinct school populations or latent taxa.",
                "Does NOT establish causal effects.",
                "Does NOT constitute independent out-of-sample validation.",
                "Does NOT imply that either cluster is objectively superior.",
                "Does NOT prove non-AGL differences are independent of the clustering algorithm.",
            ],
        },
    }

    with (run_dir / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2)

    # Manifest with input/output hashes and exact configuration
    output_files_manifest: List[Dict[str, Any]] = []
    for rel_sub in ["tables", "figures"]:
        for p in sorted((run_dir / rel_sub).iterdir()):
            if p.is_file():
                output_files_manifest.append(
                    {
                        "relative_path": f"{rel_sub}/{p.name}",
                        "sha256": compute_sha256(p),
                        "bytes": p.stat().st_size,
                    }
                )
    output_files_manifest.append(
        {
            "relative_path": "analysis_summary.json",
            "sha256": compute_sha256(run_dir / "analysis_summary.json"),
            "bytes": (run_dir / "analysis_summary.json").stat().st_size,
        }
    )

    manifest = {
        "script": "scripts/experiments/descriptive_utility/01_agl_matched_composition.py",
        "run_directory": str(run_dir),
        "created_at": datetime.now().isoformat(),
        "environment": {
            "os": platform.platform(),
            "packages": package_versions,
        },
        "inputs": {
            "raw_data_path": str(raw_path),
            "raw_data_sha256": raw_sha256,
            "raw_data_columns": cohort_meta["raw_columns"],
            "assignment_path": str(assign_path),
            "assignment_sha256": assign_sha256,
            "assignment_columns": cohort_meta["assignment_columns"],
        },
        "parameters": {
            "school_id_col": args.school_id_col,
            "assignment_id_col": args.assignment_id_col,
            "cluster_col": args.cluster_col,
            "cluster1_raw_label": cohort_meta["cluster1_raw_label"],
            "cluster2_raw_label": cohort_meta["cluster2_raw_label"],
            "min_school_size": args.min_school_size,
            "primary_agl_lower": args.agl_lower,
            "primary_agl_upper": args.agl_upper,
            "primary_agl_caliper": args.agl_caliper,
            "size_adj_std_caliper": args.size_adj_std_caliper,
            "bootstrap_replicates": args.bootstrap_replicates,
            "random_seed": args.random_seed,
            "adequate_overlap_bounds": [overlap_lower, overlap_upper],
        },
        "cohort_counts": {
            "raw_schools": cohort_meta["raw_row_count"],
            "assigned_schools": cohort_meta["assignment_row_count"],
            "joined_schools": cohort_meta["joined_row_count"],
            "eligible_schools": cohort_meta["eligible_row_count"],
            "eligible_cluster_1": cohort_meta["eligible_cluster_1_count"],
            "eligible_cluster_2": cohort_meta["eligible_cluster_2_count"],
            "zero_non_agl_denominator_exclusions": cohort_meta["zero_non_agl_denominator_count"],
        },
        "figures_generated": saved_figs,
        "outputs": output_files_manifest,
    }

    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Completed Experiment 01 successfully. Outputs saved to: %s", run_dir)


if __name__ == "__main__":
    main()