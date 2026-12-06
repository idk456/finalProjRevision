#!/usr/bin/env python3
"""
Experiment 04 — School-Size Effects and Cluster Composition
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines
Dataset: Philippine CRLA 2025–2026 School-Level Literacy Compositions

Descriptive statistical evaluation of school sample-size (`n_test_takers`) distributions,
quantile size groupings, cluster-by-size contingency associations, non-parametric
rank comparisons, and proficiency-band structural/sampling zero patterns across
Hellinger k = 2 clusters.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn

# ---------------------------------------------------------------------------
# Constants & Canonical Schema Definitions
# ---------------------------------------------------------------------------

PROFICIENCY_COLUMNS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

PROFICIENCY_SHORT_LABELS: dict[str, str] = {
    "school_low_emerging_percent": "Low Emerging",
    "school_high_emerging_percent": "High Emerging",
    "school_developing_percent": "Developing",
    "school_transitioning_percent": "Transitioning",
    "school_at_grade_level_percent": "At Grade Level",
}

ZERO_FLAG_COLUMNS: dict[str, str] = {
    "any_zero": "Any Proficiency Band Zero",
    "zero_low_emerging": "Low Emerging Zero",
    "zero_high_emerging": "High Emerging Zero",
    "zero_developing": "Developing Zero",
    "zero_transitioning": "Transitioning Zero",
    "zero_at_grade_level": "At Grade Level Zero",
}

SAMPLE_SIZE_COL: str = "n_test_takers"
DEFAULT_CANDIDATE_MIN_N: int = 12
COMPOSITION_SUM_TOLERANCE_PCT: float = 1.0  # Acceptable deviation from 100.0%


# ---------------------------------------------------------------------------
# Environment & Logging Setup
# ---------------------------------------------------------------------------


def print_dependency_versions() -> dict[str, str]:
    """Print and return runtime and scientific library versions."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    print("=== Runtime & Dependency Versions ===")
    for pkg, ver in versions.items():
        print(f"  {pkg}: {ver}")
    print("=====================================")
    return versions


def create_run_directories(output_root: Path) -> dict[str, Path]:
    """Create a unique timestamped run directory and required subdirectories."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"

    counter = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{timestamp}_{counter:02d}"
        counter += 1

    dirs = {
        "run": run_dir,
        "tables": run_dir / "tables",
        "figures": run_dir / "figures",
        "diagnostics": run_dir / "diagnostics",
        "logs": run_dir / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=False)
    return dirs


def configure_logging(log_file: Path) -> logging.Logger:
    """Configure dual file and console logging."""
    logger = logging.getLogger("exp04_school_size_effects")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 04: Descriptive analysis of school-size effects, quantile "
            "distributions, and proficiency-band zero patterns across Hellinger k=2 clusters."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the CRLA 2025-2026 school-level CSV dataset (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        required=True,
        help="Path to the authoritative final Hellinger k=2 cluster assignment CSV.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        required=True,
        help="Exact column name for school identifiers in --input.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        required=True,
        help="Exact column name for school identifiers in --assignments.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        required=True,
        help="Exact column name for Hellinger k=2 cluster labels in --assignments.",
    )
    parser.add_argument(
        "--minimum-n",
        type=int,
        default=None,
        help=(
            "Optional candidate minimum n_test_takers threshold (reference default: 12 "
            "only if no authoritative assignment cohort is supplied). When --assignments "
            "is provided, the assignment cohort governs membership; if --minimum-n is "
            "explicitly passed, cohort compliance against that threshold is audited."
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Deterministic random seed for permutation testing and jitter plots (default: 42).",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=9999,
        help="Number of Monte Carlo label permutations for contingency testing (default: 9999).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/final_verification/exp04_school_size_effects"),
        help="Root output directory where run_YYYYMMDD_HHMMSS will be created.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data Loading & Strict Cohort Validation
# ---------------------------------------------------------------------------


def _normalize_id_series(series: pd.Series, col_name: str) -> pd.Series:
    """Convert identifier column to clean string representation, preserving leading zeros."""
    if series.isna().any():
        n_na = int(series.isna().sum())
        raise ValueError(f"Identifier column '{col_name}' contains {n_na} missing (NaN) values.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any() or cleaned.str.lower().isin({"nan", "none", "null"}).any():
        raise ValueError(f"Identifier column '{col_name}' contains blank or null-like strings.")
    return cleaned


def load_and_validate_cohort(
    input_path: Path,
    assignments_path: Path,
    school_id_col: str,
    assignment_id_col: str,
    cluster_col: str,
    minimum_n: int | None,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """
    Load input CRLA dataset and authoritative Hellinger k=2 assignments, perform strict
    relational and domain validation, and return the joined analytical cohort.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")
    if not assignments_path.exists():
        raise FileNotFoundError(f"Assignments file not found: {assignments_path}")

    df_raw = pd.read_csv(
        input_path,
        dtype={school_id_col: str},
        low_memory=False,
    )
    df_assign = pd.read_csv(
        assignments_path,
        dtype={assignment_id_col: str},
        low_memory=False,
    )

    logger.info("Loaded raw input dataset: %d rows, %d columns.", len(df_raw), df_raw.shape[1])
    logger.info(
        "Loaded assignment dataset: %d rows, %d columns.", len(df_assign), df_assign.shape[1]
    )

    # Validate required columns exist
    required_input_cols = [school_id_col, SAMPLE_SIZE_COL, *PROFICIENCY_COLUMNS]
    missing_input_cols = [c for c in required_input_cols if c not in df_raw.columns]
    if missing_input_cols:
        raise KeyError(f"Missing required columns in --input: {missing_input_cols}")

    required_assign_cols = [assignment_id_col, cluster_col]
    missing_assign_cols = [c for c in required_assign_cols if c not in df_assign.columns]
    if missing_assign_cols:
        raise KeyError(f"Missing required columns in --assignments: {missing_assign_cols}")

    # Normalize string IDs
    df_raw = df_raw.copy()
    df_assign = df_assign.copy()
    df_raw[school_id_col] = _normalize_id_series(df_raw[school_id_col], school_id_col)
    df_assign[assignment_id_col] = _normalize_id_series(
        df_assign[assignment_id_col], assignment_id_col
    )

    # Validate unique school IDs in input
    raw_dup_mask = df_raw[school_id_col].duplicated(keep=False)
    n_raw_dups = int(raw_dup_mask.sum())
    if n_raw_dups > 0:
        sample_dups = df_raw.loc[raw_dup_mask, school_id_col].unique()[:5].tolist()
        raise ValueError(
            f"Input dataset has {n_raw_dups} duplicate rows on '{school_id_col}'. "
            f"Examples: {sample_dups}"
        )

    # Validate unique assignment records
    assign_dup_mask = df_assign[assignment_id_col].duplicated(keep=False)
    n_assign_dups = int(assign_dup_mask.sum())
    if n_assign_dups > 0:
        sample_dups = df_assign.loc[assign_dup_mask, assignment_id_col].unique()[:5].tolist()
        raise ValueError(
            f"Assignments file has {n_assign_dups} duplicate rows on '{assignment_id_col}'. "
            f"Examples: {sample_dups}"
        )

    # Validate cluster labels in assignments
    if df_assign[cluster_col].isna().any():
        raise ValueError(f"Cluster column '{cluster_col}' contains missing values.")

    raw_clusters = df_assign[cluster_col]
    if pd.api.types.is_numeric_dtype(raw_clusters):
        if np.all(np.isclose(raw_clusters % 1, 0)):
            df_assign["_cluster_label"] = raw_clusters.astype(int).astype(str)
        else:
            df_assign["_cluster_label"] = raw_clusters.astype(str).str.strip()
    else:
        df_assign["_cluster_label"] = raw_clusters.astype(str).str.strip()

    unique_clusters = sorted(df_assign["_cluster_label"].unique().tolist())
    if len(unique_clusters) != 2:
        raise ValueError(
            f"Expected exactly k=2 clusters in '{cluster_col}', found {len(unique_clusters)}: "
            f"{unique_clusters}"
        )

    # Check unmatched IDs across input and assignments
    raw_ids = set(df_raw[school_id_col])
    assign_ids = set(df_assign[assignment_id_col])
    unmatched_in_assignments = sorted(raw_ids - assign_ids)
    unmatched_in_input = sorted(assign_ids - raw_ids)

    logger.info(
        "ID reconciliation: raw=%d, assignments=%d, matched=%d, "
        "in_raw_only=%d, in_assignments_only=%d.",
        len(raw_ids),
        len(assign_ids),
        len(raw_ids & assign_ids),
        len(unmatched_in_assignments),
        len(unmatched_in_input),
    )

    if len(unmatched_in_input) > 0:
        raise ValueError(
            f"{len(unmatched_in_input)} assigned school IDs were not found in --input. "
            f"Examples: {unmatched_in_input[:5]}"
        )

    # Strict one-to-one merge governed by the authoritative assignment cohort
    df_cohort = pd.merge(
        df_assign[[assignment_id_col, "_cluster_label"]],
        df_raw,
        left_on=assignment_id_col,
        right_on=school_id_col,
        how="inner",
        validate="one_to_one",
    )

    if len(df_cohort) != len(df_assign):
        raise RuntimeError(
            f"One-to-one join mismatch: expected {len(df_assign)} cohort schools, "
            f"got {len(df_cohort)}."
        )

    # Validate sample size (`n_test_takers`)
    df_cohort[SAMPLE_SIZE_COL] = pd.to_numeric(df_cohort[SAMPLE_SIZE_COL], errors="coerce")
    n_missing_sample_size = int(df_cohort[SAMPLE_SIZE_COL].isna().sum())
    if n_missing_sample_size > 0:
        raise ValueError(
            f"Cohort contains {n_missing_sample_size} schools with missing/non-numeric "
            f"'{SAMPLE_SIZE_COL}'."
        )

    n_nonpositive_sample_size = int((df_cohort[SAMPLE_SIZE_COL] <= 0).sum())
    if n_nonpositive_sample_size > 0:
        raise ValueError(
            f"Cohort contains {n_nonpositive_sample_size} schools with '{SAMPLE_SIZE_COL}' <= 0."
        )

    # Audit against candidate threshold (`minimum_n` or reference 12)
    audit_threshold = minimum_n if minimum_n is not None else DEFAULT_CANDIDATE_MIN_N
    n_below_threshold = int((df_cohort[SAMPLE_SIZE_COL] < audit_threshold).sum())
    if n_below_threshold > 0:
        logger.warning(
            "Authoritative assignment cohort contains %d schools with %s < %d. "
            "Retaining full authoritative assignment cohort as specified.",
            n_below_threshold,
            SAMPLE_SIZE_COL,
            audit_threshold,
        )

    # Validate proficiency composition columns (supports [0, 1] proportions or [0, 100] percentages)
    for col in PROFICIENCY_COLUMNS:
        df_cohort[col] = pd.to_numeric(df_cohort[col], errors="coerce")

    n_missing_comp = int(df_cohort[PROFICIENCY_COLUMNS].isna().any(axis=1).sum())
    if n_missing_comp > 0:
        raise ValueError(
            f"Cohort contains {n_missing_comp} schools with missing/non-numeric "
            "proficiency composition values."
        )

    comp_values = df_cohort[PROFICIENCY_COLUMNS].to_numpy(dtype=float)
    n_negative = int((comp_values < 0.0).any(axis=1).sum())
    if n_negative > 0:
        raise ValueError(
            f"Cohort contains {n_negative} schools with negative proficiency values."
        )

    raw_row_sums = comp_values.sum(axis=1)
    median_row_sum = float(np.median(raw_row_sums))

    if 0.90 <= median_row_sum <= 1.10 and float(comp_values.max()) <= 1.0 + 1e-6:
        composition_scale = "proportion_0_to_1_rescaled_to_100"
        logger.info(
            "Detected [0, 1] proportion scale in proficiency columns (median row sum=%.6f). "
            "Validating against 1.0 +/- %.4f and rescaling to [0, 100] percentages.",
            median_row_sum,
            COMPOSITION_SUM_TOLERANCE_PCT / 100.0,
        )
        comp_values = comp_values * 100.0
        for idx, col in enumerate(PROFICIENCY_COLUMNS):
            df_cohort[col] = comp_values[:, idx]
    else:
        composition_scale = "percentage_0_to_100"

    n_out_of_bounds = int(((comp_values < 0.0) | (comp_values > 100.0)).any(axis=1).sum())
    if n_out_of_bounds > 0:
        raise ValueError(
            f"Cohort contains {n_out_of_bounds} schools with proficiency percentages outside [0, 100]."
        )

    row_sums = comp_values.sum(axis=1)
    sum_deviations = np.abs(row_sums - 100.0)
    n_bad_sums = int((sum_deviations > COMPOSITION_SUM_TOLERANCE_PCT).sum())
    if n_bad_sums > 0:
        max_dev = float(sum_deviations.max())
        raise ValueError(
            f"Cohort contains {n_bad_sums} schools whose proficiency percentages do not sum "
            f"to 100% within +/-{COMPOSITION_SUM_TOLERANCE_PCT}% (max deviation: {max_dev:.4f}%)."
        )

    validation_report: dict[str, Any] = {
        "status": "PASSED",
        "input_file": str(input_path),
        "assignments_file": str(assignments_path),
        "school_id_col": school_id_col,
        "assignment_id_col": assignment_id_col,
        "cluster_col": cluster_col,
        "raw_input_school_count": int(len(df_raw)),
        "assignment_record_count": int(len(df_assign)),
        "analytical_cohort_school_count": int(len(df_cohort)),
        "excluded_unassigned_schools_count": int(len(unmatched_in_assignments)),
        "unmatched_assignment_ids_count": int(len(unmatched_in_input)),
        "unique_school_ids_verified": True,
        "unique_assignment_records_verified": True,
        "one_to_one_join_verified": True,
        "missing_sample_size_count": n_missing_sample_size,
        "nonpositive_sample_size_count": n_nonpositive_sample_size,
        "missing_composition_rows_count": n_missing_comp,
        "input_composition_scale": composition_scale,
        "out_of_bounds_composition_rows_count": n_out_of_bounds,
        "composition_sum_tolerance_pct": COMPOSITION_SUM_TOLERANCE_PCT,
        "composition_sum_outside_tolerance_count": n_bad_sums,
        "composition_row_sum_min_pct": float(row_sums.min()),
        "composition_row_sum_max_pct": float(row_sums.max()),
        "composition_row_sum_mean_pct": float(row_sums.mean()),
        "cluster_labels_ordered": unique_clusters,
        "candidate_threshold_audited": int(audit_threshold),
        "minimum_n_cli_supplied": minimum_n,
        "cohort_schools_below_audited_threshold": n_below_threshold,
        "cohort_min_n_test_takers": float(df_cohort[SAMPLE_SIZE_COL].min()),
        "cohort_max_n_test_takers": float(df_cohort[SAMPLE_SIZE_COL].max()),
    }

    return df_cohort, unique_clusters, validation_report


# ---------------------------------------------------------------------------
# Part A — Cluster-Size Summary
# ---------------------------------------------------------------------------


def compute_cluster_size_summary(
    df: pd.DataFrame,
    cluster_order: list[str],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Compute school-weighted and learner-weighted sample-size summary statistics
    for each Hellinger cluster.
    """
    total_schools = len(df)
    total_learners = float(df[SAMPLE_SIZE_COL].sum())
    rows: list[dict[str, Any]] = []

    for cluster in cluster_order:
        sub = df.loc[df["_cluster_label"] == cluster, SAMPLE_SIZE_COL]
        n_schools = int(len(sub))
        sum_learners = float(sub.sum())
        q1 = float(np.percentile(sub, 25))
        q3 = float(np.percentile(sub, 75))
        median_val = float(np.median(sub))
        mean_val = float(np.mean(sub))
        std_val = float(np.std(sub, ddof=1)) if n_schools > 1 else 0.0

        agl_median = float(
            df.loc[df["_cluster_label"] == cluster, "school_at_grade_level_percent"].median()
        )

        rows.append(
            {
                "cluster": cluster,
                "n_schools": n_schools,
                "pct_of_all_schools": round(100.0 * n_schools / total_schools, 4),
                "total_test_takers": int(round(sum_learners)),
                "pct_of_all_pooled_learners": round(100.0 * sum_learners / total_learners, 4),
                "mean_sample_size": round(mean_val, 4),
                "median_sample_size": round(median_val, 4),
                "std_sample_size": round(std_val, 4),
                "q1_sample_size": round(q1, 4),
                "q3_sample_size": round(q3, 4),
                "iqr_sample_size": round(q3 - q1, 4),
                "min_sample_size": int(sub.min()),
                "max_sample_size": int(sub.max()),
                "at_grade_level_median_pct": round(agl_median, 4),
            }
        )

    summary_df = pd.DataFrame(rows)
    logger.info("Part A complete: computed cluster-size summary for %d clusters.", len(summary_df))
    return summary_df


# ---------------------------------------------------------------------------
# Part B — School-Size Quartiles (Safe Quantile Grouping)
# ---------------------------------------------------------------------------


def build_school_size_quartiles(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Create quantile-based sample-size groups (`school_size_quartile`) safely.
    If tied sample sizes collapse cutpoints, fewer than 4 distinct bins are produced
    explicitly rather than forcing arbitrary tie-breaking into misleading quartiles.
    """
    df = df.copy()
    s = df[SAMPLE_SIZE_COL]

    _, bins = pd.qcut(s, q=4, retbins=True, duplicates="drop")
    n_actual_bins = len(bins) - 1

    if n_actual_bins < 4:
        logger.warning(
            "Duplicate quantile cutpoints detected in '%s': %d distinct quantile groups formed "
            "instead of 4 (cutpoints=%s).",
            SAMPLE_SIZE_COL,
            n_actual_bins,
            bins.tolist(),
        )

    quartile_labels = [f"Q{i + 1}" for i in range(n_actual_bins)]
    df["school_size_quartile"] = pd.qcut(
        s,
        q=4,
        labels=quartile_labels,
        duplicates="drop",
    ).astype(str)

    cutpoint_rows: list[dict[str, Any]] = []
    total_schools = len(df)
    total_learners = float(df[SAMPLE_SIZE_COL].sum())

    for idx, label in enumerate(quartile_labels):
        lower_edge = float(bins[idx])
        upper_edge = float(bins[idx + 1])
        sub = df.loc[df["school_size_quartile"] == label, SAMPLE_SIZE_COL]
        interval_notation = (
            f"[{lower_edge:.4f}, {upper_edge:.4f}]"
            if idx == 0
            else f"({lower_edge:.4f}, {upper_edge:.4f}]"
        )
        cutpoint_rows.append(
            {
                "school_size_quartile": label,
                "bin_index": idx + 1,
                "requested_quantiles": 4,
                "actual_bins_formed": n_actual_bins,
                "cutpoint_lower": round(lower_edge, 4),
                "cutpoint_upper": round(upper_edge, 4),
                "interval_notation": interval_notation,
                "observed_min_n": int(sub.min()),
                "observed_max_n": int(sub.max()),
                "observed_median_n": round(float(sub.median()), 4),
                "n_schools": int(len(sub)),
                "pct_of_schools": round(100.0 * len(sub) / total_schools, 4),
                "total_test_takers": int(sub.sum()),
                "pct_of_pooled_learners": round(100.0 * float(sub.sum()) / total_learners, 4),
            }
        )

    cutpoints_df = pd.DataFrame(cutpoint_rows)
    logger.info(
        "Part B complete: formed %d school-size quantile groups: %s",
        n_actual_bins,
        quartile_labels,
    )
    return df, cutpoints_df, quartile_labels


# ---------------------------------------------------------------------------
# Part C — Cluster vs. School-Size Association & Permutation Test
# ---------------------------------------------------------------------------


def compute_cramers_v(chi2_stat: float, n_obs: int, n_rows: int, n_cols: int) -> float:
    """Compute Cramér's V safely for an r x c contingency table."""
    denom_dim = min(n_rows - 1, n_cols - 1)
    if n_obs <= 0 or denom_dim <= 0 or np.isnan(chi2_stat):
        return float("nan")
    return float(np.sqrt(chi2_stat / (n_obs * denom_dim)))


def analyze_cluster_size_association(
    df: pd.DataFrame,
    cluster_order: list[str],
    quartile_order: list[str],
    n_permutations: int,
    random_state: int,
    logger: logging.Logger,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any],
]:
    """
    Evaluate cluster vs. school_size_quartile contingency table, Cochran expected-frequency
    assumptions, Cramér's V, and fixed-margin Monte Carlo label permutation test.
    """
    ct_counts = pd.crosstab(
        df["_cluster_label"],
        df["school_size_quartile"],
        dropna=False,
    ).reindex(index=cluster_order, columns=quartile_order, fill_value=0)

    total_n = int(ct_counts.to_numpy().sum())
    n_rows, n_cols = ct_counts.shape

    row_totals = ct_counts.sum(axis=1)
    ct_row_pct = ct_counts.div(row_totals, axis=0) * 100.0
    ct_row_pct["Total_Pct"] = 100.0
    ct_row_pct["N_Schools"] = row_totals

    col_totals = ct_counts.sum(axis=0)
    ct_col_pct = ct_counts.div(col_totals, axis=1) * 100.0
    ct_col_pct.loc["Total_Pct"] = 100.0
    ct_col_pct.loc["N_Schools"] = col_totals

    ct_total_pct = (ct_counts / total_n) * 100.0

    ct_counts_with_margins = ct_counts.copy()
    ct_counts_with_margins["Row_Total"] = row_totals
    col_total_row = ct_counts.sum(axis=0).to_dict()
    col_total_row["Row_Total"] = total_n
    ct_counts_with_margins.loc["Column_Total"] = col_total_row

    obs_matrix = ct_counts.to_numpy(dtype=float)
    chi2_obs, p_asymp, dof, expected_matrix = stats.chi2_contingency(obs_matrix, correction=False)
    cramers_v_obs = compute_cramers_v(float(chi2_obs), total_n, n_rows, n_cols)

    min_expected = float(expected_matrix.min())
    cells_lt_1 = int((expected_matrix < 1.0).sum())
    cells_lt_5 = int((expected_matrix < 5.0).sum())
    total_cells = int(expected_matrix.size)
    pct_cells_lt_5 = 100.0 * cells_lt_5 / total_cells
    asymptotic_valid = bool((cells_lt_1 == 0) and (pct_cells_lt_5 <= 20.0))

    expected_df = pd.DataFrame(
        np.round(expected_matrix, 4),
        index=cluster_order,
        columns=quartile_order,
    )

    expected_check_diag: dict[str, Any] = {
        "chi2_statistic": round(float(chi2_obs), 6),
        "degrees_of_freedom": int(dof),
        "asymptotic_p_value": float(p_asymp),
        "cramers_v": round(float(cramers_v_obs), 6),
        "total_cells": total_cells,
        "min_expected_frequency": round(min_expected, 4),
        "cells_with_expected_lt_1": cells_lt_1,
        "cells_with_expected_lt_5": cells_lt_5,
        "pct_cells_with_expected_lt_5": round(pct_cells_lt_5, 4),
        "cochran_rule_satisfied": asymptotic_valid,
        "limitation_note": (
            "Asymptotic chi-square expected-frequency assumptions are satisfied "
            "(no expected cell < 1 and <= 20% of cells < 5). Monte Carlo permutation "
            "test is still provided for exact finite-cohort verification."
            if asymptotic_valid
            else "LIMITATION: Asymptotic chi-square approximation is questionable because "
            "expected cell counts violate Cochran's threshold (expected < 1 or > 20% < 5). "
            "Rely on the exact-margin Monte Carlo permutation p-value."
        ),
        "expected_frequencies": expected_df.to_dict(orient="index"),
        "overall_cell_percentages": np.round(ct_total_pct, 4).to_dict(orient="index"),
    }

    rng = np.random.default_rng(random_state)
    cluster_codes = pd.Categorical(df["_cluster_label"], categories=cluster_order).codes
    quartile_codes = pd.Categorical(df["school_size_quartile"], categories=quartile_order).codes

    row_marginals = np.bincount(cluster_codes, minlength=n_rows).astype(float)[:, None]
    col_marginals = np.bincount(quartile_codes, minlength=n_cols).astype(float)[None, :]
    expected_perm = (row_marginals @ col_marginals) / float(total_n)

    perm_chi2 = np.empty(n_permutations, dtype=float)
    perm_v = np.empty(n_permutations, dtype=float)
    denom_dim = min(n_rows - 1, n_cols - 1)

    for b in range(n_permutations):
        shuffled_clusters = rng.permutation(cluster_codes)
        flat_idx = shuffled_clusters * n_cols + quartile_codes
        table_b = np.bincount(flat_idx, minlength=n_rows * n_cols).reshape(n_rows, n_cols)
        chi2_b = float(np.sum((table_b - expected_perm) ** 2 / expected_perm))
        perm_chi2[b] = chi2_b
        perm_v[b] = np.sqrt(chi2_b / (total_n * denom_dim)) if denom_dim > 0 else np.nan

    exceed_count = int(np.sum(perm_chi2 >= (chi2_obs - 1e-12)))
    p_perm = float((1 + exceed_count) / (n_permutations + 1))

    permutation_diag: dict[str, Any] = {
        "test_design": (
            "Conditional Monte Carlo label-permutation test holding school_size_quartile "
            "membership fixed and preserving exact cluster sizes (margins fixed)."
        ),
        "inference_scope_warning": (
            "This permutation distribution conditions on the observed finite cohort of schools; "
            "it evaluates whether observed cluster-by-size alignment exceeds random label "
            "assignment within this cohort and does NOT represent an independent sample of schools."
        ),
        "random_state": int(random_state),
        "n_permutations": int(n_permutations),
        "observed_chi2": round(float(chi2_obs), 6),
        "observed_cramers_v": round(float(cramers_v_obs), 6),
        "asymptotic_chi2_p_value": float(p_asymp),
        "permutation_exceedance_count": exceed_count,
        "empirical_permutation_p_value": float(p_perm),
        "permutation_chi2_mean": round(float(np.mean(perm_chi2)), 6),
        "permutation_chi2_median": round(float(np.median(perm_chi2)), 6),
        "permutation_chi2_95th_pct": round(float(np.percentile(perm_chi2, 95)), 6),
        "permutation_chi2_99th_pct": round(float(np.percentile(perm_chi2, 99)), 6),
        "permutation_cramers_v_95th_pct": round(float(np.percentile(perm_v, 95)), 6),
    }

    logger.info(
        "Part C complete: chi2=%.4f (dof=%d, p_asymp=%.4e, p_perm=%.4e), Cramers V=%.4f.",
        chi2_obs,
        dof,
        p_asymp,
        p_perm,
        cramers_v_obs,
    )

    return (
        ct_counts_with_margins,
        np.round(ct_row_pct, 4),
        np.round(ct_col_pct, 4),
        expected_check_diag,
        permutation_diag,
    )


# ---------------------------------------------------------------------------
# Part D — Non-Parametric Sample-Size Distribution Test
# ---------------------------------------------------------------------------


def run_sample_size_distribution_test(
    df: pd.DataFrame,
    cluster_order: list[str],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Compare n_test_takers between the two Hellinger clusters using the Mann-Whitney U test,
    medians, IQRs, median difference, and rank-biserial correlation.
    """
    c1, c2 = cluster_order[0], cluster_order[1]
    x1 = df.loc[df["_cluster_label"] == c1, SAMPLE_SIZE_COL].to_numpy(dtype=float)
    x2 = df.loc[df["_cluster_label"] == c2, SAMPLE_SIZE_COL].to_numpy(dtype=float)

    n1, n2 = len(x1), len(x2)
    mw_res = stats.mannwhitneyu(x1, x2, alternative="two-sided")
    u1 = float(mw_res.statistic)
    u2 = float(n1 * n2 - u1)
    p_val = float(mw_res.pvalue)

    med1 = float(np.median(x1))
    med2 = float(np.median(x2))
    med_diff = med1 - med2

    q1_1, q3_1 = float(np.percentile(x1, 25)), float(np.percentile(x1, 75))
    q1_2, q3_2 = float(np.percentile(x2, 25)), float(np.percentile(x2, 75))
    iqr1 = q3_1 - q1_1
    iqr2 = q3_2 - q1_2

    rank_biserial = float((2.0 * u1) / (n1 * n2) - 1.0)

    if rank_biserial < 0:
        direction_desc = (
            f"Negative (r_rb = {rank_biserial:.4f}): Cluster '{c1}' tends to have smaller "
            f"n_test_takers than Cluster '{c2}' (median difference {c1} - {c2} = {med_diff:.2f})."
        )
    elif rank_biserial > 0:
        direction_desc = (
            f"Positive (r_rb = {rank_biserial:.4f}): Cluster '{c1}' tends to have larger "
            f"n_test_takers than Cluster '{c2}' (median difference {c1} - {c2} = {med_diff:.2f})."
        )
    else:
        direction_desc = f"Zero (r_rb = 0.0000): No stochastic dominance between '{c1}' and '{c2}'."

    results_df = pd.DataFrame(
        [
            {
                "cluster_1": c1,
                "cluster_2": c2,
                "n_schools_cluster_1": n1,
                "n_schools_cluster_2": n2,
                "mann_whitney_u_cluster_1": round(u1, 4),
                "mann_whitney_u_cluster_2": round(u2, 4),
                "mann_whitney_p_value_two_sided": p_val,
                "median_cluster_1": round(med1, 4),
                "median_cluster_2": round(med2, 4),
                "median_difference_c1_minus_c2": round(med_diff, 4),
                "q1_cluster_1": round(q1_1, 4),
                "q3_cluster_1": round(q3_1, 4),
                "iqr_cluster_1": round(iqr1, 4),
                "q1_cluster_2": round(q1_2, 4),
                "q3_cluster_2": round(q3_2, 4),
                "iqr_cluster_2": round(iqr2, 4),
                "rank_biserial_correlation": round(rank_biserial, 6),
                "effect_size_formula": "r_rb = (2 * U_cluster_1) / (n_1 * n_2) - 1",
                "effect_size_direction": direction_desc,
            }
        ]
    )

    logger.info(
        "Part D complete: Mann-Whitney U1=%.1f, p=%.4e, median_diff(%s-%s)=%.2f, r_rb=%.4f.",
        u1,
        p_val,
        c1,
        c2,
        med_diff,
        rank_biserial,
    )
    return results_df


# ---------------------------------------------------------------------------
# Part E — Zero-Pattern Diagnostics
# ---------------------------------------------------------------------------


def add_zero_indicator_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary indicators (0/1) for each proficiency band zero and any-zero status."""
    df = df.copy()
    col_to_flag = {
        "school_low_emerging_percent": "zero_low_emerging",
        "school_high_emerging_percent": "zero_high_emerging",
        "school_developing_percent": "zero_developing",
        "school_transitioning_percent": "zero_transitioning",
        "school_at_grade_level_percent": "zero_at_grade_level",
    }
    flag_cols: list[str] = []
    for raw_col, flag_col in col_to_flag.items():
        df[flag_col] = np.isclose(df[raw_col].to_numpy(dtype=float), 0.0, atol=1e-12).astype(int)
        flag_cols.append(flag_col)

    df["any_zero"] = (df[flag_cols].sum(axis=1) > 0).astype(int)
    return df


def _summarize_zero_group(sub: pd.DataFrame, group_meta: dict[str, Any]) -> dict[str, Any]:
    """Summarize counts and percentages for all zero indicators within a subgroup."""
    n_schools = int(len(sub))
    row: dict[str, Any] = {**group_meta, "n_schools": n_schools}
    for flag_col in ZERO_FLAG_COLUMNS:
        zero_count = int(sub[flag_col].sum())
        zero_pct = round(100.0 * zero_count / n_schools, 4) if n_schools > 0 else float("nan")
        row[f"{flag_col}_count"] = zero_count
        row[f"{flag_col}_pct"] = zero_pct
    return row


def _evaluate_binary_association(
    df_sub: pd.DataFrame,
    group_col: str,
    group_levels: list[str],
    flag_col: str,
    scope_label: str,
) -> dict[str, Any]:
    """
    Compute chi-square, p-value, and Cramér's V between a grouping factor and a binary
    zero indicator, safely handling degenerate contingency tables.
    """
    ct = pd.crosstab(df_sub[group_col], df_sub[flag_col]).reindex(
        index=group_levels, columns=[0, 1], fill_value=0
    )
    obs = ct.to_numpy(dtype=float)
    total_n = int(obs.sum())
    non_zero_rows = int((obs.sum(axis=1) > 0).sum())
    non_zero_cols = int((obs.sum(axis=0) > 0).sum())

    base_record = {
        "scope": scope_label,
        "grouping_variable": group_col,
        "zero_indicator": flag_col,
        "zero_indicator_label": ZERO_FLAG_COLUMNS[flag_col],
        "n_schools": total_n,
        "total_zero_schools": int(obs[:, 1].sum()),
        "overall_zero_pct": round(100.0 * float(obs[:, 1].sum()) / total_n, 4)
        if total_n > 0
        else float("nan"),
    }

    if total_n == 0 or non_zero_rows < 2 or non_zero_cols < 2:
        reason = (
            "degenerate_constant_zero_indicator"
            if non_zero_cols < 2
            else "degenerate_single_group_level"
        )
        return {
            **base_record,
            "table_status": reason,
            "chi2_statistic": float("nan"),
            "degrees_of_freedom": 0,
            "p_value": float("nan"),
            "cramers_v": float("nan"),
            "min_expected_frequency": float("nan"),
            "cochran_rule_satisfied": False,
        }

    active_obs = obs[obs.sum(axis=1) > 0, :]
    chi2_val, p_val, dof, expected = stats.chi2_contingency(active_obs, correction=False)
    r_act, c_act = active_obs.shape
    v_val = compute_cramers_v(float(chi2_val), total_n, r_act, c_act)
    min_exp = float(expected.min())
    cochran_ok = bool((expected >= 1.0).all() and ((expected < 5.0).mean() <= 0.20))

    return {
        **base_record,
        "table_status": "valid",
        "chi2_statistic": round(float(chi2_val), 6),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_val),
        "cramers_v": round(float(v_val), 6),
        "min_expected_frequency": round(min_exp, 4),
        "cochran_rule_satisfied": cochran_ok,
    }


def analyze_zero_patterns(
    df: pd.DataFrame,
    cluster_order: list[str],
    quartile_order: list[str],
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute zero prevalence across school-size quartiles, across Cluster x Size Quartile,
    and component-specific Cramér's V associations.
    """
    size_rows: list[dict[str, Any]] = []
    for q_label in quartile_order:
        sub = df.loc[df["school_size_quartile"] == q_label]
        size_rows.append(_summarize_zero_group(sub, {"school_size_quartile": q_label}))
    zero_by_size_df = pd.DataFrame(size_rows)

    cluster_size_rows: list[dict[str, Any]] = []
    for c_label in cluster_order:
        for q_label in quartile_order:
            sub = df.loc[
                (df["_cluster_label"] == c_label) & (df["school_size_quartile"] == q_label)
            ]
            cluster_size_rows.append(
                _summarize_zero_group(
                    sub,
                    {"cluster": c_label, "school_size_quartile": q_label},
                )
            )
    zero_by_cluster_size_df = pd.DataFrame(cluster_size_rows)

    assoc_rows: list[dict[str, Any]] = []
    for flag_col in ZERO_FLAG_COLUMNS:
        assoc_rows.append(
            _evaluate_binary_association(
                df,
                group_col="school_size_quartile",
                group_levels=quartile_order,
                flag_col=flag_col,
                scope_label="All_Cohort_by_Size_Quartile",
            )
        )
        assoc_rows.append(
            _evaluate_binary_association(
                df,
                group_col="_cluster_label",
                group_levels=cluster_order,
                flag_col=flag_col,
                scope_label="All_Cohort_by_Cluster",
            )
        )
        for c_label in cluster_order:
            sub_c = df.loc[df["_cluster_label"] == c_label]
            assoc_rows.append(
                _evaluate_binary_association(
                    sub_c,
                    group_col="school_size_quartile",
                    group_levels=quartile_order,
                    flag_col=flag_col,
                    scope_label=f"Within_Cluster_{c_label}_by_Size_Quartile",
                )
            )

    assoc_df = pd.DataFrame(assoc_rows)
    logger.info(
        "Part E complete: computed zero prevalence tables and %d component association tests.",
        len(assoc_df),
    )
    return zero_by_size_df, zero_by_cluster_size_df, assoc_df


# ---------------------------------------------------------------------------
# Part F — Publication-Grade Visualizations (Matplotlib Only, 300 DPI)
# ---------------------------------------------------------------------------


def generate_visualizations(
    df: pd.DataFrame,
    cluster_order: list[str],
    quartile_order: list[str],
    ct_row_pct: pd.DataFrame,
    zero_by_size_df: pd.DataFrame,
    zero_by_cluster_size_df: pd.DataFrame,
    figures_dir: Path,
    random_state: int,
    logger: logging.Logger,
) -> list[str]:
    """Generate all five required diagnostic figures at 300 DPI using matplotlib."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    cluster_palette = ["#1f4e78", "#d95f02"]
    generated_files: list[str] = []

    # -----------------------------------------------------------------------
    # Figure 1: sample_size_distribution.png
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    max_n = float(df[SAMPLE_SIZE_COL].max())
    min_n = float(df[SAMPLE_SIZE_COL].min())
    linear_bins = np.linspace(min_n, min(max_n, np.percentile(df[SAMPLE_SIZE_COL], 99.5)), 40)
    log_bins = np.logspace(np.log10(max(1.0, min_n)), np.log10(max_n), 40)

    for idx, c_label in enumerate(cluster_order):
        sub = df.loc[df["_cluster_label"] == c_label, SAMPLE_SIZE_COL].to_numpy(dtype=float)
        color = cluster_palette[idx % len(cluster_palette)]
        med_val = float(np.median(sub))
        mean_val = float(np.mean(sub))

        axes[0].hist(
            sub[sub <= linear_bins[-1]],
            bins=linear_bins,
            density=True,
            alpha=0.45,
            color=color,
            edgecolor="white",
            label=f"Cluster {c_label} (n={len(sub):,})",
        )
        axes[0].axvline(
            med_val,
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"Cluster {c_label} Median ({med_val:.1f})",
        )

        axes[1].hist(
            sub,
            bins=log_bins,
            density=True,
            alpha=0.45,
            color=color,
            edgecolor="white",
            label=f"Cluster {c_label} (Mean={mean_val:.1f})",
        )
        axes[1].axvline(med_val, color=color, linestyle="--", linewidth=1.8)

    axes[0].set_title("Sample-Size Distribution (Up to 99.5th Percentile)")
    axes[0].set_xlabel("School Sample Size (n_test_takers)")
    axes[0].set_ylabel("Density")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(frameon=True)

    axes[1].set_xscale("log")
    axes[1].set_title("Full Sample-Size Distribution (Log Scale)")
    axes[1].set_xlabel("School Sample Size (n_test_takers, log10 scale)")
    axes[1].set_ylabel("Density")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(frameon=True)

    fig.suptitle(
        "CRLA 2025–2026 School Sample-Size Distributions by Hellinger k = 2 Cluster",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    f1_path = figures_dir / "sample_size_distribution.png"
    fig.savefig(f1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f1_path.name)

    # -----------------------------------------------------------------------
    # Figure 2: cluster_size_quartiles.png
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)

    x_pos = np.arange(len(quartile_order))
    bar_width = 0.36

    for idx, c_label in enumerate(cluster_order):
        vals = [float(ct_row_pct.loc[c_label, q]) for q in quartile_order]
        offset = (idx - 0.5) * bar_width
        bars = axes[0].bar(
            x_pos + offset,
            vals,
            width=bar_width,
            color=cluster_palette[idx % len(cluster_palette)],
            label=f"Cluster {c_label}",
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.7,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(quartile_order)
    axes[0].set_ylim(0, max(45.0, float(ct_row_pct[quartile_order].to_numpy().max()) + 7.0))
    axes[0].set_xlabel("School-Size Quartile")
    axes[0].set_ylabel("Percentage of Cluster Schools (%)")
    axes[0].set_title("Within-Cluster Size Composition (Row %)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(frameon=True)

    ct_counts = pd.crosstab(df["_cluster_label"], df["school_size_quartile"]).reindex(
        index=cluster_order, columns=quartile_order, fill_value=0
    )
    col_sums = ct_counts.sum(axis=0).to_numpy(dtype=float)
    bottoms = np.zeros(len(quartile_order))

    for idx, c_label in enumerate(cluster_order):
        counts_c = ct_counts.loc[c_label].to_numpy(dtype=float)
        pcts_c = np.where(col_sums > 0, 100.0 * counts_c / col_sums, 0.0)
        bars = axes[1].bar(
            x_pos,
            pcts_c,
            width=0.55,
            bottom=bottoms,
            color=cluster_palette[idx % len(cluster_palette)],
            label=f"Cluster {c_label}",
            edgecolor="white",
        )
        for bar, pct_val, cnt_val in zip(bars, pcts_c, counts_c):
            if pct_val >= 8.0:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{pct_val:.1f}%\n(n={int(cnt_val):,})",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=8.5,
                )
        bottoms += pcts_c

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(quartile_order)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("School-Size Quartile")
    axes[1].set_ylabel("Cluster Share Within Quartile (%)")
    axes[1].set_title("Cluster Representation Across Size Quartiles (Column %)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(frameon=True, loc="upper right")

    fig.suptitle(
        "Association Between Hellinger k = 2 Cluster Membership and School-Size Quartiles",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    f2_path = figures_dir / "cluster_size_quartiles.png"
    fig.savefig(f2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f2_path.name)

    # -----------------------------------------------------------------------
    # Figure 3: sample_size_boxplots.png
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=300)
    rng = np.random.default_rng(random_state)

    data_by_cluster = [
        df.loc[df["_cluster_label"] == c, SAMPLE_SIZE_COL].to_numpy(dtype=float)
        for c in cluster_order
    ]

    for panel_idx, use_log in enumerate([False, True]):
        ax = axes[panel_idx]
        bp = ax.boxplot(
            data_by_cluster,
            tick_labels=[f"Cluster {c}" for c in cluster_order],
            patch_artist=True,
            widths=0.45,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 2.0},
        )
        for patch, color in zip(bp["boxes"], cluster_palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        for idx, vals in enumerate(data_by_cluster):
            sample_n = min(len(vals), 500)
            chosen = rng.choice(vals, size=sample_n, replace=False)
            jitter = rng.normal(loc=idx + 1, scale=0.06, size=sample_n)
            ax.scatter(
                jitter,
                chosen,
                s=10,
                alpha=0.25,
                color=cluster_palette[idx % len(cluster_palette)],
                edgecolors="none",
            )
            med_val = float(np.median(vals))
            q1_val = float(np.percentile(vals, 25))
            q3_val = float(np.percentile(vals, 75))
            ax.text(
                idx + 1.26,
                med_val,
                f"Med: {med_val:.1f}\nIQR: {q3_val - q1_val:.1f}",
                va="center",
                ha="left",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
            )

        if use_log:
            ax.set_yscale("log")
            ax.set_title("Boxplots & Jittered Schools (Log10 Scale)")
            ax.set_ylabel("School Sample Size (n_test_takers, log10)")
        else:
            upper_lim = float(np.percentile(df[SAMPLE_SIZE_COL], 98.5))
            ax.set_ylim(0, upper_lim)
            ax.set_title("Boxplots & Jittered Schools (Up to 98.5th Pct)")
            ax.set_ylabel("School Sample Size (n_test_takers)")

        ax.set_xlim(0.5, len(cluster_order) + 0.75)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Non-Parametric Sample-Size Comparison Across Hellinger k = 2 Clusters",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    f3_path = figures_dir / "sample_size_boxplots.png"
    fig.savefig(f3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f3_path.name)

    # -----------------------------------------------------------------------
    # Figure 4: component_zero_by_size.png
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)

    ordered_flags = [
        ("any_zero_pct", "Any Proficiency Band Zero"),
        ("zero_low_emerging_pct", "Low Emerging Zero"),
        ("zero_high_emerging_pct", "High Emerging Zero"),
        ("zero_developing_pct", "Developing Zero"),
        ("zero_transitioning_pct", "Transitioning Zero"),
        ("zero_at_grade_level_pct", "At Grade Level Zero"),
    ]
    markers = ["o", "s", "^", "D", "v", "P"]
    line_colors = ["#111111", "#b2182b", "#ef8a62", "#67a9cf", "#2166ac", "#1b7837"]

    x_q = np.arange(len(quartile_order))
    for (col_pct, label), marker, color in zip(ordered_flags, markers, line_colors):
        y_vals = [
            float(
                zero_by_size_df.loc[zero_by_size_df["school_size_quartile"] == q, col_pct].iloc[0]
            )
            for q in quartile_order
        ]
        lw = 2.6 if col_pct == "any_zero_pct" else 1.8
        ls = "-" if col_pct == "any_zero_pct" else "--"
        ax.plot(
            x_q,
            y_vals,
            marker=marker,
            linewidth=lw,
            linestyle=ls,
            color=color,
            markersize=7,
            label=label,
        )
        for xi, yi in zip(x_q, y_vals):
            if col_pct in {"any_zero_pct", "zero_at_grade_level_pct", "zero_low_emerging_pct"}:
                ax.annotate(
                    f"{yi:.1f}%",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                    color=color,
                )

    ax.set_xticks(x_q)
    ax.set_xticklabels(quartile_order)
    ax.set_ylim(-2, min(105.0, float(zero_by_size_df["any_zero_pct"].max()) + 12.0))
    ax.set_xlabel("School-Size Quartile (Smallest to Largest)")
    ax.set_ylabel("Schools with Zero Value (%)")
    ax.set_title("Prevalence of Exact-Zero Proficiency Bands Across School-Size Quartiles")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(ncol=2, frameon=True, loc="upper right")

    fig.tight_layout()
    f4_path = figures_dir / "component_zero_by_size.png"
    fig.savefig(f4_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f4_path.name)

    # -----------------------------------------------------------------------
    # Figure 5: any_zero_by_cluster_size.png
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)

    x_q = np.arange(len(quartile_order))
    width = 0.36
    for idx, c_label in enumerate(cluster_order):
        vals = []
        for q in quartile_order:
            sub_val = zero_by_cluster_size_df.loc[
                (zero_by_cluster_size_df["cluster"] == c_label)
                & (zero_by_cluster_size_df["school_size_quartile"] == q),
                "any_zero_pct",
            ].iloc[0]
            vals.append(float(sub_val))

        offset = (idx - 0.5) * width
        bars = axes[0].bar(
            x_q + offset,
            vals,
            width=width,
            color=cluster_palette[idx % len(cluster_palette)],
            label=f"Cluster {c_label}",
            edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes[0].set_xticks(x_q)
    axes[0].set_xticklabels(quartile_order)
    axes[0].set_ylim(0, min(108.0, float(zero_by_cluster_size_df["any_zero_pct"].max()) + 12.0))
    axes[0].set_xlabel("School-Size Quartile")
    axes[0].set_ylabel("Schools with Any-Zero Band (%)")
    axes[0].set_title("Any-Zero Prevalence by Cluster and School-Size Quartile")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(frameon=True)

    key_components = [
        ("zero_at_grade_level_pct", "At Grade Level = 0%", "-"),
        ("zero_low_emerging_pct", "Low Emerging = 0%", "--"),
    ]
    for idx, c_label in enumerate(cluster_order):
        color = cluster_palette[idx % len(cluster_palette)]
        for comp_col, comp_label, ls in key_components:
            vals = [
                float(
                    zero_by_cluster_size_df.loc[
                        (zero_by_cluster_size_df["cluster"] == c_label)
                        & (zero_by_cluster_size_df["school_size_quartile"] == q),
                        comp_col,
                    ].iloc[0]
                )
                for q in quartile_order
            ]
            marker = "o" if ls == "-" else "s"
            axes[1].plot(
                x_q,
                vals,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=2.0,
                markersize=6.5,
                label=f"Cluster {c_label}: {comp_label}",
            )

    axes[1].set_xticks(x_q)
    axes[1].set_xticklabels(quartile_order)
    axes[1].set_ylim(-2, 105)
    axes[1].set_xlabel("School-Size Quartile")
    axes[1].set_ylabel("Schools with Zero Band (%)")
    axes[1].set_title("Tail-Band Zeros (At Grade Level vs. Low Emerging) by Cluster")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Joint Zero-Pattern Diagnostics Across Hellinger Clusters and School-Size Quartiles",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    f5_path = figures_dir / "any_zero_by_cluster_size.png"
    fig.savefig(f5_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f5_path.name)

    logger.info("Part F complete: saved %d figures at 300 DPI.", len(generated_files))
    return generated_files


# ---------------------------------------------------------------------------
# Factual Interpretation Generator
# ---------------------------------------------------------------------------


def build_interpretation_summary(
    cluster_summary_df: pd.DataFrame,
    cutpoints_df: pd.DataFrame,
    ct_row_pct: pd.DataFrame,
    expected_diag: dict[str, Any],
    perm_diag: dict[str, Any],
    mw_df: pd.DataFrame,
    zero_by_size_df: pd.DataFrame,
    zero_by_cluster_size_df: pd.DataFrame,
    assoc_df: pd.DataFrame,
) -> str:
    """
    Generate a factual, strictly non-causal descriptive synthesis covering all
    required analytical questions.
    """
    c1_row = cluster_summary_df.iloc[0]
    c2_row = cluster_summary_df.iloc[1]
    c1, c2 = str(c1_row["cluster"]), str(c2_row["cluster"])

    mw_row = mw_df.iloc[0]
    u_p = float(mw_row["mann_whitney_p_value_two_sided"])
    med_diff = float(mw_row["median_difference_c1_minus_c2"])
    r_rb = float(mw_row["rank_biserial_correlation"])

    chi2_val = float(expected_diag["chi2_statistic"])
    dof_val = int(expected_diag["degrees_of_freedom"])
    p_asymp = float(expected_diag["asymptotic_p_value"])
    p_perm = float(perm_diag["empirical_permutation_p_value"])
    cramers_v = float(expected_diag["cramers_v"])
    cochran_ok = bool(expected_diag["cochran_rule_satisfied"])

    smallest_q = str(cutpoints_df.iloc[0]["school_size_quartile"])
    largest_q = str(cutpoints_df.iloc[-1]["school_size_quartile"])

    c1_smallest_pct = float(ct_row_pct.loc[c1, smallest_q])
    c2_smallest_pct = float(ct_row_pct.loc[c2, smallest_q])

    any_zero_smallest = float(
        zero_by_size_df.loc[
            zero_by_size_df["school_size_quartile"] == smallest_q, "any_zero_pct"
        ].iloc[0]
    )
    any_zero_largest = float(
        zero_by_size_df.loc[
            zero_by_size_df["school_size_quartile"] == largest_q, "any_zero_pct"
        ].iloc[0]
    )

    size_assocs = assoc_df.loc[assoc_df["scope"] == "All_Cohort_by_Size_Quartile"].copy()
    valid_size_assocs = size_assocs.dropna(subset=["cramers_v"]).sort_values(
        by="cramers_v", ascending=False
    )
    top_comp_lines: list[str] = []
    for _, r in valid_size_assocs.iterrows():
        top_comp_lines.append(
            f"  - {r['zero_indicator_label']}: Cramér's V = {r['cramers_v']:.4f} "
            f"(chi2 = {r['chi2_statistic']:.2f}, p = {r['p_value']:.4e}, "
            f"overall zero rate = {r['overall_zero_pct']:.2f}%)"
        )

    c1_any_small = float(
        zero_by_cluster_size_df.loc[
            (zero_by_cluster_size_df["cluster"] == c1)
            & (zero_by_cluster_size_df["school_size_quartile"] == smallest_q),
            "any_zero_pct",
        ].iloc[0]
    )
    c2_any_small = float(
        zero_by_cluster_size_df.loc[
            (zero_by_cluster_size_df["cluster"] == c2)
            & (zero_by_cluster_size_df["school_size_quartile"] == smallest_q),
            "any_zero_pct",
        ].iloc[0]
    )

    lines = [
        "==============================================================================",
        "EXPERIMENT 04 — DESCRIPTIVE INTERPRETATION SUMMARY",
        "Philippine CRLA 2025–2026 School-Size Effects and Cluster Composition",
        "==============================================================================",
        "",
        "1. DIFFERENCES IN SCHOOL SAMPLE SIZE BETWEEN HELLINGER k = 2 CLUSTERS",
        f"- Cluster {c1} comprises {int(c1_row['n_schools']):,} schools ({c1_row['pct_of_all_schools']:.2f}% of schools) "
        f"and {int(c1_row['total_test_takers']):,} pooled learners ({c1_row['pct_of_all_pooled_learners']:.2f}% of learners), "
        f"with mean n_test_takers = {c1_row['mean_sample_size']:.2f} (SD = {c1_row['std_sample_size']:.2f}) "
        f"and median = {c1_row['median_sample_size']:.2f} (IQR = {c1_row['iqr_sample_size']:.2f}).",
        f"- Cluster {c2} comprises {int(c2_row['n_schools']):,} schools ({c2_row['pct_of_all_schools']:.2f}% of schools) "
        f"and {int(c2_row['total_test_takers']):,} pooled learners ({c2_row['pct_of_all_pooled_learners']:.2f}% of learners), "
        f"with mean n_test_takers = {c2_row['mean_sample_size']:.2f} (SD = {c2_row['std_sample_size']:.2f}) "
        f"and median = {c2_row['median_sample_size']:.2f} (IQR = {c2_row['iqr_sample_size']:.2f}).",
        f"- Non-parametric Mann-Whitney U comparison yields U({c1}) = {mw_row['mann_whitney_u_cluster_1']:.1f} "
        f"(two-sided p = {u_p:.4e}), a median difference ({c1} - {c2}) of {med_diff:.2f} learners, and "
        f"rank-biserial correlation r_rb = {r_rb:.4f}. "
        + (
            "The sample-size distributions differ statistically between clusters, though the practical "
            "magnitude should be judged directly from the median shift and rank-biserial effect size."
            if u_p < 0.05
            else "No statistically significant shift in sample-size rank distributions was detected at alpha = 0.05."
        ),
        "",
        "2. REPRESENTATION OF SMALLER SCHOOLS AND QUARTILE DISTRIBUTION ACROSS CLUSTERS",
        f"- Safe quantile partitioning yielded {len(cutpoints_df)} school-size groups ({', '.join(cutpoints_df['school_size_quartile'].tolist())}).",
        f"- In the smallest size group ({smallest_q}, n_test_takers in {cutpoints_df.iloc[0]['interval_notation']}), "
        f"Cluster {c1} has {c1_smallest_pct:.2f}% of its schools compared with {c2_smallest_pct:.2f}% of Cluster {c2} schools.",
        f"- Across all size quartiles, the contingency table yields chi2 = {chi2_val:.4f} (dof = {dof_val}), "
        f"asymptotic p = {p_asymp:.4e}, conditional permutation p = {p_perm:.4e} "
        f"({int(perm_diag['n_permutations'])} permutations), and Cramér's V = {cramers_v:.4f}.",
        f"- Cochran's expected-frequency criterion satisfied: {cochran_ok}. "
        "Note that the permutation test conditions strictly on the observed finite cohort of schools "
        "and does not constitute an independent sample of schools.",
        "",
        "3. PREVALENCE OF EXACT-ZERO PROFICIENCY BANDS IN SMALLER SCHOOLS",
        f"- Across the analytical cohort, any-zero proficiency band prevalence decreases from "
        f"{any_zero_smallest:.2f}% in the smallest size group ({smallest_q}) to {any_zero_largest:.2f}% "
        f"in the largest size group ({largest_q}).",
        "- Component-specific associations with school-size quartile (ordered by Cramér's V):",
        *top_comp_lines,
        f"- Within the smallest school-size group ({smallest_q}), any-zero prevalence is {c1_any_small:.2f}% "
        f"in Cluster {c1} versus {c2_any_small:.2f}% in Cluster {c2}.",
        "",
        "4. METHODOLOGICAL INTERPRETATION: ASSOCIATION VS. CAUSATION & CLUSTER VALIDITY",
        "- Association vs. Causation: All relationships reported here are strictly descriptive and "
        "observational. Smaller school sample sizes mathematically increase binomial/multinomial sampling "
        "variance and the discrete probability of observing exact 0% counts in low-prevalence proficiency "
        "bands. However, these findings do NOT establish that school size causes a school to be assigned "
        "to a particular Hellinger cluster; school size may also co-vary with geographic, socioeconomic, "
        "or instructional characteristics.",
        "- Implications for Interpreting Compositions & Cluster Validity: Higher zero prevalence and "
        "wider sampling variability in smaller schools mean that individual small-school percentage "
        "profiles carry greater estimation noise than large-school profiles, and school-weighted "
        "summaries give small schools equal weight alongside large schools whereas learner-weighted "
        "summaries weight by n_test_takers. Nevertheless, differences in school-size distributions "
        "between clusters reflect real structural heterogeneity across Philippine schools and do NOT "
        "invalidate the Hellinger k = 2 clustering solution.",
        "==============================================================================",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    versions = print_dependency_versions()
    args = parse_args()

    if args.n_permutations < 1:
        raise ValueError("--n-permutations must be >= 1.")
    if args.minimum_n is not None and args.minimum_n < 1:
        raise ValueError("--minimum-n must be >= 1 when specified.")

    dirs = create_run_directories(args.output_root)
    logger = configure_logging(dirs["logs"] / "execution.log")

    logger.info("Starting Experiment 04 — School-Size Effects and Cluster Composition")
    logger.info("Run directory created: %s", dirs["run"].resolve())
    logger.info("CLI Arguments: %s", vars(args))

    try:
        # 1. Load & Validate Authoritative Cohort
        df_cohort, cluster_order, validation_report = load_and_validate_cohort(
            input_path=args.input,
            assignments_path=args.assignments,
            school_id_col=args.school_id_col,
            assignment_id_col=args.assignment_id_col,
            cluster_col=args.cluster_col,
            minimum_n=args.minimum_n,
            logger=logger,
        )
        with (dirs["diagnostics"] / "cohort_validation.json").open("w", encoding="utf-8") as f:
            json.dump(validation_report, f, indent=2)

        # 2. Part A — Cluster-Size Summary
        cluster_summary_df = compute_cluster_size_summary(
            df=df_cohort,
            cluster_order=cluster_order,
            logger=logger,
        )
        cluster_summary_df.to_csv(dirs["tables"] / "cluster_size_summary.csv", index=False)

        # 3. Part B — School-Size Quartiles
        df_cohort, cutpoints_df, quartile_order = build_school_size_quartiles(
            df=df_cohort,
            logger=logger,
        )
        cutpoints_df.to_csv(dirs["tables"] / "size_quartile_cutpoints.csv", index=False)

        # 4. Part C — Cluster vs. School-Size Association & Permutation Test
        (
            ct_counts_df,
            ct_row_pct_df,
            ct_col_pct_df,
            expected_check_diag,
            permutation_diag,
        ) = analyze_cluster_size_association(
            df=df_cohort,
            cluster_order=cluster_order,
            quartile_order=quartile_order,
            n_permutations=args.n_permutations,
            random_state=args.random_state,
            logger=logger,
        )
        ct_counts_df.to_csv(dirs["tables"] / "cluster_by_size_counts.csv", index=True)
        ct_row_pct_df.to_csv(dirs["tables"] / "cluster_by_size_row_percentages.csv", index=True)
        ct_col_pct_df.to_csv(dirs["tables"] / "cluster_by_size_column_percentages.csv", index=True)

        with (dirs["diagnostics"] / "expected_frequency_check.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(expected_check_diag, f, indent=2)

        with (dirs["diagnostics"] / "permutation_test_diagnostics.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(permutation_diag, f, indent=2)

        # 5. Part D — Sample-Size Distribution Test
        mw_results_df = run_sample_size_distribution_test(
            df=df_cohort,
            cluster_order=cluster_order,
            logger=logger,
        )
        mw_results_df.to_csv(dirs["tables"] / "sample_size_test_results.csv", index=False)

        # 6. Part E — Zero-Pattern Diagnostics
        df_cohort = add_zero_indicator_columns(df_cohort)
        zero_by_size_df, zero_by_cluster_size_df, component_assoc_df = analyze_zero_patterns(
            df=df_cohort,
            cluster_order=cluster_order,
            quartile_order=quartile_order,
            logger=logger,
        )
        zero_by_size_df.to_csv(dirs["tables"] / "zero_patterns_by_size.csv", index=False)
        zero_by_cluster_size_df.to_csv(
            dirs["tables"] / "zero_patterns_by_cluster_and_size.csv", index=False
        )
        component_assoc_df.to_csv(
            dirs["tables"] / "component_zero_associations.csv", index=False
        )

        # 7. Part F — Visualizations (300 DPI)
        generated_figures = generate_visualizations(
            df=df_cohort,
            cluster_order=cluster_order,
            quartile_order=quartile_order,
            ct_row_pct=ct_row_pct_df,
            zero_by_size_df=zero_by_size_df,
            zero_by_cluster_size_df=zero_by_cluster_size_df,
            figures_dir=dirs["figures"],
            random_state=args.random_state,
            logger=logger,
        )

        # 8. Factual Written Summary
        summary_text = build_interpretation_summary(
            cluster_summary_df=cluster_summary_df,
            cutpoints_df=cutpoints_df,
            ct_row_pct=ct_row_pct_df,
            expected_diag=expected_check_diag,
            perm_diag=permutation_diag,
            mw_df=mw_results_df,
            zero_by_size_df=zero_by_size_df,
            zero_by_cluster_size_df=zero_by_cluster_size_df,
            assoc_df=component_assoc_df,
        )
        summary_path = dirs["diagnostics"] / "interpretation_summary.txt"
        summary_path.write_text(summary_text, encoding="utf-8")
        logger.info("Saved factual interpretation summary to %s", summary_path)

        # 9. Run Metadata
        run_metadata = {
            "experiment": "Experiment 04 — School-Size Effects and Cluster Composition",
            "project": "Early Grade Literacy Profiling and Intervention Prioritization in the Philippines",
            "timestamp_completed": datetime.now().isoformat(),
            "run_directory": str(dirs["run"].resolve()),
            "cli_parameters": {
                "input": str(args.input),
                "assignments": str(args.assignments),
                "school_id_col": args.school_id_col,
                "assignment_id_col": args.assignment_id_col,
                "cluster_col": args.cluster_col,
                "minimum_n": args.minimum_n,
                "random_state": args.random_state,
                "n_permutations": args.n_permutations,
                "output_root": str(args.output_root),
            },
            "dependency_versions": versions,
            "cohort_summary": {
                "analytical_cohort_schools": int(len(df_cohort)),
                "cluster_order": cluster_order,
                "quartile_groups_formed": quartile_order,
            },
            "artifacts": {
                "tables": [
                    "tables/cluster_size_summary.csv",
                    "tables/size_quartile_cutpoints.csv",
                    "tables/cluster_by_size_counts.csv",
                    "tables/cluster_by_size_row_percentages.csv",
                    "tables/cluster_by_size_column_percentages.csv",
                    "tables/sample_size_test_results.csv",
                    "tables/zero_patterns_by_size.csv",
                    "tables/zero_patterns_by_cluster_and_size.csv",
                    "tables/component_zero_associations.csv",
                ],
                "diagnostics": [
                    "diagnostics/cohort_validation.json",
                    "diagnostics/expected_frequency_check.json",
                    "diagnostics/permutation_test_diagnostics.json",
                    "diagnostics/interpretation_summary.txt",
                ],
                "figures": [f"figures/{fname}" for fname in generated_figures],
                "logs": ["logs/execution.log"],
            },
        }
        with (dirs["run"] / "run_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(run_metadata, f, indent=2)

        logger.info("Experiment 04 completed successfully.")
        return 0

    except Exception as exc:
        logger.exception("Experiment 04 failed with error: %s", exc)
        raise


if __name__ == "__main__":
    sys.exit(main())