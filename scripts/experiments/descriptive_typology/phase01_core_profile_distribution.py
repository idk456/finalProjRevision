#!/usr/bin/env python3
"""
Phase 01: Core Five-Band Descriptive Profiling and Distribution Overlap
=======================================================================

Project:
    Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Purpose:
    Produces a rigorous, audit-ready descriptive profile of the authoritative
    k=2 Hellinger-transformed K-Means clustering solution on Philippine DepEd
    CRLA 2025-2026 school-level literacy compositions (5,841 retained schools;
    645,545 test takers).

Key Operations:
1. Strict one-to-one data validation and cohort integrity verification.
2. Independent recalculation and reconciliation against existing k=2 summary tables.
3. School-weighted mean vs. learner-weighted pooled composition analysis.
4. Hellinger-centroid-derived representative composition calculation and comparison.
5. Non-parametric distribution overlap, quantile summaries, and effect sizes
       (rank-biserial correlation and probability of superiority; no hypothesis-test
       p-values used for circular cluster validation).
6. Five publication-quality diagnostic figures and structured markdown/JSON reports.

Usage:
    python scripts/experiments/descriptive_typology/phase01_core_profile_distribution.py
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata

# ---------------------------------------------------------------------------
# Authoritative Constants & Schema Definitions
# ---------------------------------------------------------------------------

EXPECTED_TOTAL_SCHOOLS: int = 5841
EXPECTED_CLUSTER_SCHOOLS: dict[int, int] = {1: 2717, 2: 3124}
EXPECTED_TOTAL_LEARNERS: int = 645545
EXPECTED_CLUSTER_LEARNERS: dict[int, int] = {1: 269559, 2: 375986}

METRIC_SCHOOL_WEIGHTED_MEAN: str = "school_weighted_mean_pp"
METRIC_LEARNER_WEIGHTED_POOLED: str = "learner_weighted_pp"

BAND_SPECS: list[dict[str, str]] = [
    {
        "order": "1",
        "key": "low_emerging",
        "label": "Low Emerging",
        "short_label": "Low\nEmerging",
        "prop_col": "school_low_emerging_percent",
        "count_col": "school_low_emerging_total",
    },
    {
        "order": "2",
        "key": "high_emerging",
        "label": "High Emerging",
        "short_label": "High\nEmerging",
        "prop_col": "school_high_emerging_percent",
        "count_col": "school_high_emerging_total",
    },
    {
        "order": "3",
        "key": "developing",
        "label": "Developing",
        "short_label": "Developing",
        "prop_col": "school_developing_percent",
        "count_col": "school_developing_total",
    },
    {
        "order": "4",
        "key": "transitioning",
        "label": "Transitioning",
        "short_label": "Transitioning",
        "prop_col": "school_transitioning_percent",
        "count_col": "school_transitioning_total",
    },
    {
        "order": "5",
        "key": "at_grade_level",
        "label": "At Grade Level",
        "short_label": "At Grade\nLevel",
        "prop_col": "school_at_grade_level_percent",
        "count_col": "school_at_grade_level_total",
    },
]

PROP_COLS: list[str] = [b["prop_col"] for b in BAND_SPECS]
COUNT_COLS: list[str] = [b["count_col"] for b in BAND_SPECS]
BAND_LABELS: list[str] = [b["label"] for b in BAND_SPECS]
BAND_SHORT_LABELS: list[str] = [b["short_label"] for b in BAND_SPECS]

CLUSTER_COLORS: dict[int, str] = {
    1: "#1b6ca8",  # Deep steel blue
    2: "#d95f02",  # Burnt orange
}
NEUTRAL_COLOR: str = "#4d4d4d"


class DataValidationError(RuntimeError):
    """Raised when strict cohort or schema validation checks fail."""


# ---------------------------------------------------------------------------
# Path Resolution & Environment Setup
# ---------------------------------------------------------------------------


def resolve_project_root() -> Path:
    """
    Resolve the repository root (finalProjRevision/) from this script's location:
    scripts/experiments/descriptive_typology/phase01_core_profile_distribution.py
    -> parents[3] is the repository root.
    """
    script_path = Path(__file__).resolve()
    candidate = script_path.parents[3]
    if (candidate / "data").exists() or (candidate / "scripts").exists():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "data").exists() and (cwd / "outputs").exists():
        return cwd
    return candidate


def parse_args(default_root: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 01: Core Five-Band Descriptive Profiling and Distribution Overlap "
            "for DepEd CRLA 2025-2026 k=2 Hellinger K-Means typology."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Path to the repository root (default: resolved from script path).",
    )
    parser.add_argument(
        "--raw-data",
        type=Path,
        default=None,
        help="Path to raw CRLA CSV (default: <project-root>/data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help=(
            "Path to authoritative cluster assignments CSV "
            "(default: <project-root>/outputs/crla_clustering_results/hellinger_kmeans/"
            "run_20261206_180448/final/cluster_assignments.csv)."
        ),
    )
    parser.add_argument(
        "--existing-tables-dir",
        type=Path,
        default=None,
        help=(
            "Path to existing profile tables directory "
            "(default: <project-root>/outputs/crla_clustering_results/hellinger_kmeans/"
            "run_20261206_180448/tables)."
        ),
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=None,
        help=(
            "Base directory for timestamped Phase 01 runs "
            "(default: <project-root>/outputs/descriptive_typology/phase01_core_profile_distribution)."
        ),
    )
    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=2000,
        help="Number of deterministic bootstrap resamples for effect-size CIs (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for bootstrap resampling (default: 42).",
    )
    return parser.parse_args()


def setup_run_directories(output_base: Path) -> dict[str, Path]:
    """Create a unique timestamped run folder without overwriting prior runs."""
    output_base.mkdir(parents=True, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_base / f"run_{timestamp_str}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_base / f"run_{timestamp_str}_{suffix:02d}"
        suffix += 1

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


def setup_logger(log_file: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    logger = logging.getLogger("phase01_core_profile_distribution")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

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
# Task 1: Strict Data Validation
# ---------------------------------------------------------------------------


def load_and_validate_cohort(
    raw_data_path: Path,
    assignments_path: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Load raw dataset and authoritative cluster assignments with strict schema,
    join cardinality, composition sum, and cohort count verification.
    """
    validation_records: list[dict[str, Any]] = []

    def record_check(
        check_id: str,
        description: str,
        passed: bool,
        observed: Any,
        expected: Any,
        severity: str = "CRITICAL",
    ) -> None:
        status = "PASS" if passed else "FAIL"
        validation_records.append(
            {
                "check_id": check_id,
                "description": description,
                "severity": severity,
                "status": status,
                "observed_value": str(observed),
                "expected_value": str(expected),
            }
        )
        log_fn = logger.info if passed else logger.error
        log_fn("[%s] %s | observed=%s | expected=%s", status, description, observed, expected)
        if not passed and severity == "CRITICAL":
            raise DataValidationError(
                f"Critical validation failure [{check_id}] ({description}): "
                f"observed={observed}, expected={expected}"
            )

    # 1. File existence checks
    record_check(
        "V01_RAW_EXISTS",
        "Raw CRLA dataset file exists",
        raw_data_path.is_file(),
        str(raw_data_path),
        "Existing readable CSV file",
    )
    record_check(
        "V02_ASSIGN_EXISTS",
        "Authoritative cluster assignments file exists",
        assignments_path.is_file(),
        str(assignments_path),
        "Existing readable CSV file",
    )

    # 2. Load with school_id forced as string
    raw_df = pd.read_csv(raw_data_path, dtype={"school_id": str}, low_memory=False)
    assign_df = pd.read_csv(assignments_path, dtype={"school_id": str}, low_memory=False)

    logger.info(
        "Loaded raw dataset (%d rows, %d cols) and assignments (%d rows, %d cols).",
        len(raw_df),
        raw_df.shape[1],
        len(assign_df),
        assign_df.shape[1],
    )

    # 3. Required column checks
    required_raw_cols = {"school_id", "n_test_takers", *PROP_COLS, *COUNT_COLS}
    missing_raw_cols = sorted(required_raw_cols - set(raw_df.columns))
    record_check(
        "V03_RAW_COLUMNS",
        "All required schema columns exist in raw dataset",
        len(missing_raw_cols) == 0,
        f"missing={missing_raw_cols}",
        "missing=[]",
    )

    required_assign_cols = {"school_id", "cluster_k2"}
    missing_assign_cols = sorted(required_assign_cols - set(assign_df.columns))
    record_check(
        "V04_ASSIGN_COLUMNS",
        "Required columns (school_id, cluster_k2) exist in assignment file",
        len(missing_assign_cols) == 0,
        f"missing={missing_assign_cols}",
        "missing=[]",
    )

    # 4. Clean and validate school_id strings
    raw_null_ids = int(raw_df["school_id"].isna().sum())
    assign_null_ids = int(assign_df["school_id"].isna().sum())
    record_check(
        "V05_SCHOOL_ID_NON_NULL",
        "No missing school_id values in raw or assignment files",
        raw_null_ids == 0 and assign_null_ids == 0,
        f"raw_null={raw_null_ids}, assign_null={assign_null_ids}",
        "raw_null=0, assign_null=0",
    )

    raw_df["school_id"] = raw_df["school_id"].str.strip()
    assign_df["school_id"] = assign_df["school_id"].str.strip()

    raw_empty_ids = int((raw_df["school_id"] == "").sum())
    assign_empty_ids = int((assign_df["school_id"] == "").sum())
    record_check(
        "V06_SCHOOL_ID_NON_EMPTY",
        "No empty school_id strings after whitespace stripping",
        raw_empty_ids == 0 and assign_empty_ids == 0,
        f"raw_empty={raw_empty_ids}, assign_empty={assign_empty_ids}",
        "raw_empty=0, assign_empty=0",
    )

    raw_dup_count = int(raw_df["school_id"].duplicated().sum())
    assign_dup_count = int(assign_df["school_id"].duplicated().sum())
    record_check(
        "V07_NO_DUPLICATE_IDS",
        "No duplicate school_id rows in raw or assignment tables",
        raw_dup_count == 0 and assign_dup_count == 0,
        f"raw_dups={raw_dup_count}, assign_dups={assign_dup_count}",
        "raw_dups=0, assign_dups=0",
    )

    # 5. Validate assignment cohort size and cluster labels before join
    record_check(
        "V08_ASSIGN_ROW_COUNT",
        "Authoritative assignment file defines exact retained cohort size",
        len(assign_df) == EXPECTED_TOTAL_SCHOOLS,
        len(assign_df),
        EXPECTED_TOTAL_SCHOOLS,
    )

    assign_cluster_numeric = pd.to_numeric(assign_df["cluster_k2"], errors="coerce")
    invalid_cluster_mask = assign_cluster_numeric.isna() | ~assign_cluster_numeric.isin([1, 2])
    invalid_cluster_count = int(invalid_cluster_mask.sum())
    unique_clusters = sorted(assign_df["cluster_k2"].dropna().unique().tolist())
    record_check(
        "V09_CLUSTER_VALUES",
        "All cluster_k2 values are strictly in {1, 2}",
        invalid_cluster_count == 0,
        f"invalid={invalid_cluster_count}, unique={unique_clusters}",
        "invalid=0, unique=[1, 2]",
    )
    assign_df = assign_df.copy()
    assign_df["cluster_k2"] = assign_cluster_numeric.astype(int)

    # 6. One-to-one join anchored on authoritative assignment cohort
    # Use outer merge with indicator so no row is ever silently dropped.
    assign_subset = assign_df[["school_id", "cluster_k2"]].copy()
    merged_outer = pd.merge(
        assign_subset,
        raw_df,
        on="school_id",
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    unmatched_in_raw = int((merged_outer["_merge"] == "left_only").sum())
    unretained_in_raw = int((merged_outer["_merge"] == "right_only").sum())
    matched_count = int((merged_outer["_merge"] == "both").sum())

    record_check(
        "V10_ALL_ASSIGNMENTS_MATCHED",
        "Every school_id in cluster_assignments.csv matches exactly one raw row",
        unmatched_in_raw == 0 and matched_count == EXPECTED_TOTAL_SCHOOLS,
        f"matched={matched_count}, assign_unmatched={unmatched_in_raw}, raw_unretained={unretained_in_raw}",
        f"matched={EXPECTED_TOTAL_SCHOOLS}, assign_unmatched=0",
    )

    cohort_df = merged_outer.loc[merged_outer["_merge"] == "both"].drop(columns=["_merge"]).copy()
    # Outer join upcasts integer cluster_k2 to float due to NaNs in right_only rows; restore int dtype.
    cohort_df["cluster_k2"] = np.round(cohort_df["cluster_k2"]).astype(int)

    # 7. Verify cluster school counts
    cluster_school_counts = {
        int(k): int(v)
        for k, v in cohort_df["cluster_k2"].value_counts().sort_index().items()
    }
    record_check(
        "V11_CLUSTER_SCHOOL_COUNTS",
        "Cluster school counts match authoritative k=2 sizes",
        cluster_school_counts == EXPECTED_CLUSTER_SCHOOLS,
        cluster_school_counts,
        EXPECTED_CLUSTER_SCHOOLS,
    )

    # 8. Verify numeric integrity of n_test_takers, counts, and proportions
    numeric_cols = ["n_test_takers", *COUNT_COLS, *PROP_COLS]
    for col in numeric_cols:
        cohort_df[col] = pd.to_numeric(cohort_df[col], errors="coerce")

    null_numeric_cells = int(cohort_df[numeric_cols].isna().sum().sum())
    record_check(
        "V12_NUMERIC_NON_NULL",
        "No missing or non-numeric entries in test-taker, count, or proportion columns",
        null_numeric_cells == 0,
        f"null_cells={null_numeric_cells}",
        "null_cells=0",
    )

    # Verify n_test_takers positive integers
    n_non_positive = int((cohort_df["n_test_takers"] <= 0).sum())
    n_non_integer = int(
        (np.abs(cohort_df["n_test_takers"] - np.round(cohort_df["n_test_takers"])) > 1e-6).sum()
    )
    record_check(
        "V13_TEST_TAKERS_POSITIVE_INT",
        "n_test_takers is strictly positive and integer-valued for all retained schools",
        n_non_positive == 0 and n_non_integer == 0,
        f"non_positive={n_non_positive}, non_integer={n_non_integer}",
        "non_positive=0, non_integer=0",
    )
    cohort_df["n_test_takers"] = np.round(cohort_df["n_test_takers"]).astype(np.int64)

    # Verify count columns are nonnegative integers and sum to n_test_takers
    count_matrix = cohort_df[COUNT_COLS].to_numpy(dtype=np.float64)
    neg_counts = int((count_matrix < -1e-6).sum())
    non_int_counts = int((np.abs(count_matrix - np.round(count_matrix)) > 1e-6).sum())
    record_check(
        "V14_COUNTS_NONNEG_INT",
        "All five band count columns are nonnegative integers",
        neg_counts == 0 and non_int_counts == 0,
        f"negative_entries={neg_counts}, non_integer_entries={non_int_counts}",
        "negative_entries=0, non_integer_entries=0",
    )
    for col in COUNT_COLS:
        cohort_df[col] = np.round(cohort_df[col]).astype(np.int64)

    row_count_sums = cohort_df[COUNT_COLS].sum(axis=1)
    count_sum_mismatch = int((row_count_sums != cohort_df["n_test_takers"]).sum())
    max_count_diff = int(np.abs(row_count_sums - cohort_df["n_test_takers"]).max())
    record_check(
        "V15_COUNTS_SUM_TO_N",
        "Five exact count columns sum identically to n_test_takers for every school",
        count_sum_mismatch == 0,
        f"mismatch_schools={count_sum_mismatch}, max_abs_diff={max_count_diff}",
        "mismatch_schools=0, max_abs_diff=0",
    )

    # Verify total and cluster-level learner counts
    total_learners = int(cohort_df["n_test_takers"].sum())
    cluster_learner_counts = {
        int(k): int(v)
        for k, v in cohort_df.groupby("cluster_k2")["n_test_takers"].sum().sort_index().items()
    }
    record_check(
        "V16_TOTAL_AND_CLUSTER_LEARNERS",
        "Total and cluster-level test-taker counts match authoritative cohort totals",
        total_learners == EXPECTED_TOTAL_LEARNERS
        and cluster_learner_counts == EXPECTED_CLUSTER_LEARNERS,
        f"total={total_learners}, by_cluster={cluster_learner_counts}",
        f"total={EXPECTED_TOTAL_LEARNERS}, by_cluster={EXPECTED_CLUSTER_LEARNERS}",
    )

    # Verify raw proportion columns are on [0, 1] scale, nonnegative, and sum approximately to 1
    prop_matrix = cohort_df[PROP_COLS].to_numpy(dtype=np.float64)
    min_prop = float(np.min(prop_matrix))
    max_prop = float(np.max(prop_matrix))
    neg_props = int((prop_matrix < -1e-9).sum())
    above_one_props = int((prop_matrix > 1.0 + 1e-6).sum())
    prop_row_sums = np.sum(prop_matrix, axis=1)
    max_prop_sum_err = float(np.max(np.abs(prop_row_sums - 1.0)))
    sum_outside_tol = int((np.abs(prop_row_sums - 1.0) > 1e-3).sum())

    record_check(
        "V17_PROPORTIONS_UNIT_INTERVAL",
        "Raw proportion columns lie on [0, 1] scale and are nonnegative",
        neg_props == 0 and above_one_props == 0 and max_prop <= 1.0 + 1e-6,
        f"min={min_prop:.6f}, max={max_prop:.6f}, neg={neg_props}, gt1={above_one_props}",
        "min>=0, max<=1, neg=0, gt1=0",
    )
    record_check(
        "V18_PROPORTIONS_SUM_TO_ONE",
        "Raw five-band proportions sum approximately to 1.0 for every school",
        sum_outside_tol == 0,
        f"max_abs_sum_err={max_prop_sum_err:.8f}, schools_gt_1e-3={sum_outside_tol}",
        "schools_gt_1e-3=0",
    )

    # Cross-check raw proportions against count / n_test_takers
    implied_props = cohort_df[COUNT_COLS].to_numpy(dtype=np.float64) / cohort_df[
        "n_test_takers"
    ].to_numpy(dtype=np.float64)[:, None]
    max_prop_vs_count_err = float(np.max(np.abs(prop_matrix - implied_props)))
    record_check(
        "V19_PROPS_MATCH_COUNT_RATIOS",
        "Raw proportion columns agree with exact count / n_test_takers ratios",
        max_prop_vs_count_err <= 1e-3,
        f"max_abs_diff={max_prop_vs_count_err:.8f}",
        "max_abs_diff<=1e-3",
        severity="WARNING",
    )

    # Verify ordering convention: Cluster 1 has lower mean At Grade Level share than Cluster 2
    c1_agl = float(cohort_df.loc[cohort_df["cluster_k2"] == 1, "school_at_grade_level_percent"].mean())
    c2_agl = float(cohort_df.loc[cohort_df["cluster_k2"] == 2, "school_at_grade_level_percent"].mean())
    record_check(
        "V20_CLUSTER_LABEL_ORDERING",
        "Cluster 1 has lower mean At Grade Level share than Cluster 2 (presentation convention)",
        c1_agl < c2_agl,
        f"Cluster1_mean_AGL={c1_agl * 100:.2f}pp, Cluster2_mean_AGL={c2_agl * 100:.2f}pp",
        "Cluster1_mean_AGL < Cluster2_mean_AGL",
    )

    # Add convenient percentage-point columns (*_pp) without mutating raw [0, 1] columns
    for band in BAND_SPECS:
        cohort_df[f"{band['key']}_pp"] = cohort_df[band["prop_col"]] * 100.0

    validation_df = pd.DataFrame(validation_records)
    validation_summary = {
        "raw_total_rows": int(len(raw_df)),
        "raw_unretained_rows_excluded_by_assignment": unretained_in_raw,
        "retained_schools": int(len(cohort_df)),
        "cluster_school_counts": {str(int(k)): int(v) for k, v in cluster_school_counts.items()},
        "retained_learners": total_learners,
        "cluster_learner_counts": {str(int(k)): int(v) for k, v in cluster_learner_counts.items()},
        "max_prop_sum_error": max_prop_sum_err,
        "max_prop_vs_count_ratio_error": max_prop_vs_count_err,
        "all_critical_checks_passed": bool(
            (validation_df.loc[validation_df["severity"] == "CRITICAL", "status"] == "PASS").all()
        ),
    }
    return cohort_df, validation_df, validation_summary


# ---------------------------------------------------------------------------
# Task 2: Recalculate and Reconcile Existing Profile Summaries
# ---------------------------------------------------------------------------


def compute_cluster_profile_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Independently compute comprehensive descriptive statistics (in percentage points)
    for Cluster 1, Cluster 2, and the overall retained cohort across all five bands.
    """
    total_schools = len(df)
    groups: list[tuple[str, int, pd.DataFrame]] = [
        ("Cluster 1", 1, df.loc[df["cluster_k2"] == 1]),
        ("Cluster 2", 2, df.loc[df["cluster_k2"] == 2]),
        ("Overall", 0, df),
    ]

    rows: list[dict[str, Any]] = []
    for group_label, cluster_id, sub in groups:
        n_schools = int(len(sub))
        pct_retained = (n_schools / total_schools) * 100.0
        n_learners = int(sub["n_test_takers"].sum())

        for band in BAND_SPECS:
            vals_pp = sub[f"{band['key']}_pp"].to_numpy(dtype=np.float64)
            counts = sub[band["count_col"]].to_numpy(dtype=np.int64)

            q25, median, q75 = np.percentile(vals_pp, [25.0, 50.0, 75.0])
            iqr = float(q75 - q25)
            zero_schools = int(np.sum(counts == 0))
            zero_pct = (zero_schools / n_schools) * 100.0

            rows.append(
                {
                    "cluster_label": group_label,
                    "cluster_k2": cluster_id,
                    "band_order": int(band["order"]),
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "n_schools": n_schools,
                    "pct_retained_schools": pct_retained,
                    "n_learners": n_learners,
                    "mean_pp": float(np.mean(vals_pp)),
                    "median_pp": float(median),
                    "sd_pp": float(np.std(vals_pp, ddof=1)),
                    "sd_pop_pp": float(np.std(vals_pp, ddof=0)),
                    "q25_pp": float(q25),
                    "q75_pp": float(q75),
                    "iqr_pp": iqr,
                    "min_pp": float(np.min(vals_pp)),
                    "max_pp": float(np.max(vals_pp)),
                    "zero_count_schools": zero_schools,
                    "zero_count_pct": float(zero_pct),
                }
            )

    return pd.DataFrame(rows)


def _normalize_band_token(token: Any) -> str | None:
    """Map varied band column/row strings to canonical band_key."""
    if token is None or (isinstance(token, float) and np.isnan(token)):
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(token).strip().lower()).strip("_")
    mapping = {
        "low_emerging": "low_emerging",
        "school_low_emerging_percent": "low_emerging",
        "school_low_emerging_total": "low_emerging",
        "high_emerging": "high_emerging",
        "school_high_emerging_percent": "high_emerging",
        "school_high_emerging_total": "high_emerging",
        "developing": "developing",
        "school_developing_percent": "developing",
        "school_developing_total": "developing",
        "transitioning": "transitioning",
        "school_transitioning_percent": "transitioning",
        "school_transitioning_total": "transitioning",
        "at_grade_level": "at_grade_level",
        "agl": "at_grade_level",
        "school_at_grade_level_percent": "at_grade_level",
        "school_at_grade_level_total": "at_grade_level",
    }
    if s in mapping:
        return mapping[s]
    for key in ["low_emerging", "high_emerging", "developing", "transitioning", "at_grade_level"]:
        if key in s:
            return key
    return None


def _normalize_cluster_id(val: Any) -> int | None:
    """Map cluster labels like 1, '1', 'Cluster 1', 'cluster_1' to integer 1 or 2."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().lower()
    if s in {"1", "1.0", "cluster 1", "cluster_1", "c1"}:
        return 1
    if s in {"2", "2.0", "cluster 2", "cluster_2", "c2"}:
        return 2
    return None


def _normalize_metric_token(token: Any) -> str | None:
    """Map existing table metric names to explicit canonical metric identifiers."""
    if token is None or (isinstance(token, float) and np.isnan(token)):
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(token).strip().lower()).strip("_")
    metric_map = {
        # Explicit school-weighted arithmetic mean identifiers
        "mean": METRIC_SCHOOL_WEIGHTED_MEAN,
        "mean_pct": METRIC_SCHOOL_WEIGHTED_MEAN,
        "mean_percent": METRIC_SCHOOL_WEIGHTED_MEAN,
        "mean_prop": METRIC_SCHOOL_WEIGHTED_MEAN,
        "mean_proportion": METRIC_SCHOOL_WEIGHTED_MEAN,
        "arithmetic_mean": METRIC_SCHOOL_WEIGHTED_MEAN,
        "arithmetic_mean_pct": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_mean": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_mean_pct": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_weighted": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_weighted_mean": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_weighted_pct": METRIC_SCHOOL_WEIGHTED_MEAN,
        "school_weighted_mean_pp": METRIC_SCHOOL_WEIGHTED_MEAN,
        "unweighted_mean": METRIC_SCHOOL_WEIGHTED_MEAN,
        "mean_pp": METRIC_SCHOOL_WEIGHTED_MEAN,
        # Explicit learner-weighted pooled proportion identifiers
        "learner_weighted": METRIC_LEARNER_WEIGHTED_POOLED,
        "learner_weighted_mean": METRIC_LEARNER_WEIGHTED_POOLED,
        "learner_weighted_pct": METRIC_LEARNER_WEIGHTED_POOLED,
        "learner_weighted_prop": METRIC_LEARNER_WEIGHTED_POOLED,
        "learner_weighted_proportion": METRIC_LEARNER_WEIGHTED_POOLED,
        "learner_weighted_pp": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_pct": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_percent": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_prop": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_proportion": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_mean": METRIC_LEARNER_WEIGHTED_POOLED,
        "pooled_share": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled_pct": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled_percent": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled_prop": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled_proportion": METRIC_LEARNER_WEIGHTED_POOLED,
        "supplementary_pooled_pp": METRIC_LEARNER_WEIGHTED_POOLED,
        # Median and dispersion metrics
        "median": "median_pp",
        "median_pct": "median_pp",
        "p50": "median_pp",
        "p50_pct": "median_pp",
        "q50": "median_pp",
        "q50_pct": "median_pp",
        "median_pp": "median_pp",
        "sd": "sd_pp",
        "sd_pct": "sd_pp",
        "std": "sd_pp",
        "std_pct": "sd_pp",
        "std_dev": "sd_pp",
        "std_dev_pct": "sd_pp",
        "standard_deviation": "sd_pp",
        "sd_pp": "sd_pp",
        "q25": "q25_pp",
        "q25_pct": "q25_pp",
        "p25": "q25_pp",
        "p25_pct": "q25_pp",
        "q1": "q25_pp",
        "q1_pct": "q25_pp",
        "25th_percentile": "q25_pp",
        "q25_pp": "q25_pp",
        "q75": "q75_pp",
        "q75_pct": "q75_pp",
        "p75": "q75_pp",
        "p75_pct": "q75_pp",
        "q3": "q75_pp",
        "q3_pct": "q75_pp",
        "75th_percentile": "q75_pp",
        "q75_pp": "q75_pp",
        "iqr": "iqr_pp",
        "iqr_pct": "iqr_pp",
        "interquartile_range": "iqr_pp",
        "iqr_pp": "iqr_pp",
        "min": "min_pp",
        "min_pct": "min_pp",
        "minimum": "min_pp",
        "min_pp": "min_pp",
        "max": "max_pp",
        "max_pct": "max_pp",
        "maximum": "max_pp",
        "max_pp": "max_pp",
        "zero_count": "zero_count_schools",
        "n_zero": "zero_count_schools",
        "zero_schools": "zero_count_schools",
        "zero_count_schools": "zero_count_schools",
        "zero_pct": "zero_count_pct",
        "zero_percent": "zero_count_pct",
        "pct_zero": "zero_count_pct",
        "zero_share": "zero_count_pct",
        "zero_count_pct": "zero_count_pct",
        "n_schools": "n_schools",
        "school_count": "n_schools",
        "count": "n_schools",
        "n_learners": "n_learners",
        "total_learners": "n_learners",
        "learner_count": "n_learners",
        "pct_schools": "pct_retained_schools",
        "school_pct": "pct_retained_schools",
        "pct_retained_schools": "pct_retained_schools",
    }
    return metric_map.get(s)


def reconcile_existing_profiles(
    summary_df: pd.DataFrame,
    school_df: pd.DataFrame,
    learner_df: pd.DataFrame,
    existing_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Reconcile freshly computed descriptive metrics against existing k=2 records in:
    - cluster_profiles_median.csv
    - cluster_profiles_arithmetic.csv
    - cluster_profile_dispersion.csv

    Handles wide, long, and band-indexed schemas and automatically detects [0, 1]
    vs [0, 100] proportion scaling without hiding discrepancies, using explicit
    metric identifiers so school-weighted arithmetic means and learner-weighted
    pooled shares are never conflated.
    """
    target_files = [
        ("cluster_profiles_median.csv", "median_pp"),
        ("cluster_profiles_arithmetic.csv", None),
        ("cluster_profile_dispersion.csv", None),
    ]

    lookup: dict[tuple[int, str], dict[str, Any]] = {}
    for row in summary_df.loc[summary_df["cluster_k2"].isin([1, 2])].to_dict(orient="records"):
        lookup[(int(row["cluster_k2"]), str(row["band_key"]))] = dict(row)
    for row in school_df.loc[school_df["cluster_k2"].isin([1, 2])].to_dict(orient="records"):
        key = (int(row["cluster_k2"]), str(row["band_key"]))
        if key in lookup:
            lookup[key][METRIC_SCHOOL_WEIGHTED_MEAN] = float(row["school_weighted_mean_pp"])
    for row in learner_df.loc[learner_df["cluster_k2"].isin([1, 2])].to_dict(orient="records"):
        key = (int(row["cluster_k2"]), str(row["band_key"]))
        if key in lookup:
            lookup[key][METRIC_LEARNER_WEIGHTED_POOLED] = float(row["learner_weighted_pp"])

    reconciliation_rows: list[dict[str, Any]] = []
    file_statuses: dict[str, Any] = {}

    for filename, default_metric in target_files:
        fpath = existing_dir / filename
        if not fpath.is_file():
            logger.warning("Existing reference table not found: %s", fpath)
            file_statuses[filename] = {"exists": False, "comparisons": 0}
            reconciliation_rows.append(
                {
                    "source_file": filename,
                    "cluster_k2": np.nan,
                    "band_key": "ALL",
                    "metric": default_metric or "ALL",
                    "existing_raw_value": np.nan,
                    "existing_scaled_value": np.nan,
                    "recalculated_value": np.nan,
                    "signed_diff": np.nan,
                    "abs_diff": np.nan,
                    "detected_scale": "MISSING_FILE",
                    "status": "FILE_NOT_FOUND",
                    "notes": f"Expected file not found at {fpath}",
                }
            )
            continue

        raw_tbl = pd.read_csv(fpath)
        tbl = raw_tbl.copy()

        # Filter to k=2 if a k column exists
        k_cols = [c for c in tbl.columns if c.strip().lower() in {"k", "n_clusters", "num_clusters"}]
        if k_cols:
            k_col = k_cols[0]
            tbl = tbl.loc[pd.to_numeric(tbl[k_col], errors="coerce") == 2].copy()

        # Identify cluster/band/metric columns if present
        cluster_col = next(
            (
                c
                for c in tbl.columns
                if c.strip().lower() in {"cluster_k2", "cluster", "cluster_id", "cluster_label"}
            ),
            None,
        )
        band_col = next(
            (
                c
                for c in tbl.columns
                if c.strip().lower()
                in {"band", "band_key", "band_label", "component", "variable", "proficiency_band"}
            ),
            None,
        )
        metric_col = next(
            (
                c
                for c in tbl.columns
                if c.strip().lower()
                in {"metric", "stat", "statistic", "measure", "weighting", "weight_type", "basis"}
            ),
            None,
        )

        extracted: list[tuple[int, str, str, float, str]] = []
        unmapped_fields: set[str] = set()

        if cluster_col is not None and band_col is not None:
            for _, r in tbl.iterrows():
                cid = _normalize_cluster_id(r[cluster_col])
                bkey = _normalize_band_token(r[band_col])
                if cid is None or bkey is None:
                    continue
                if metric_col is not None and "value" in [c.lower() for c in tbl.columns]:
                    val_col = next(c for c in tbl.columns if c.lower() == "value")
                    mkey = _normalize_metric_token(r[metric_col])
                    val = pd.to_numeric(r[val_col], errors="coerce")
                    if mkey is not None and pd.notna(val):
                        extracted.append((cid, bkey, mkey, float(val), str(r[metric_col])))
                    elif pd.notna(val):
                        unmapped_fields.add(str(r[metric_col]))
                else:
                    row_metric = _normalize_metric_token(r[metric_col]) if metric_col else None
                    for col in tbl.columns:
                        if col in {cluster_col, band_col, metric_col, *k_cols}:
                            continue
                        mkey = row_metric or _normalize_metric_token(col) or default_metric
                        val = pd.to_numeric(r[col], errors="coerce")
                        if mkey is not None and pd.notna(val):
                            extracted.append((cid, bkey, mkey, float(val), col))
                        elif pd.notna(val):
                            unmapped_fields.add(col)

        elif cluster_col is not None and band_col is None:
            for _, r in tbl.iterrows():
                cid = _normalize_cluster_id(r[cluster_col])
                if cid is None:
                    continue
                row_metric = _normalize_metric_token(r[metric_col]) if metric_col else None
                for col in tbl.columns:
                    if col in {cluster_col, metric_col, *k_cols}:
                        continue
                    bkey = _normalize_band_token(col)
                    if bkey is None:
                        continue
                    col_clean = re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")
                    remainder = col_clean
                    for prefix in [
                        "school_low_emerging_percent",
                        "school_high_emerging_percent",
                        "school_developing_percent",
                        "school_transitioning_percent",
                        "school_at_grade_level_percent",
                        "low_emerging",
                        "high_emerging",
                        "developing",
                        "transitioning",
                        "at_grade_level",
                    ]:
                        remainder = remainder.replace(prefix, "").strip("_")
                    mkey = (
                        row_metric
                        or (_normalize_metric_token(remainder) if remainder else None)
                        or default_metric
                    )
                    val = pd.to_numeric(r[col], errors="coerce")
                    if mkey is not None and pd.notna(val):
                        extracted.append((cid, bkey, mkey, float(val), col))
                    elif pd.notna(val):
                        unmapped_fields.add(col)

        elif band_col is not None and cluster_col is None:
            for _, r in tbl.iterrows():
                bkey = _normalize_band_token(r[band_col])
                if bkey is None:
                    continue
                for col in tbl.columns:
                    if col in {band_col, metric_col, *k_cols}:
                        continue
                    col_low = col.strip().lower()
                    cid = None
                    if re.search(r"(^|[^0-9])1([^0-9]|$)", col_low):
                        cid = 1
                    elif re.search(r"(^|[^0-9])2([^0-9]|$)", col_low):
                        cid = 2
                    if cid is None:
                        continue
                    mkey = _normalize_metric_token(r[metric_col]) if metric_col else None
                    if mkey is None:
                        stripped = re.sub(r"cluster[_\s-]*[12]", "", col_low).strip("_- ")
                        mkey = _normalize_metric_token(stripped) or default_metric
                    val = pd.to_numeric(r[col], errors="coerce")
                    if mkey is not None and pd.notna(val):
                        extracted.append((cid, bkey, mkey, float(val), col))
                    elif pd.notna(val):
                        unmapped_fields.add(col)

        if unmapped_fields:
            raise DataValidationError(
                f"Unmapped metric field(s) in {filename}: {sorted(unmapped_fields)}"
            )

        if not extracted:
            logger.warning(
                "Could not automatically map columns in %s (columns=%s). Logged as UNMATCHED_SCHEMA.",
                filename,
                list(raw_tbl.columns),
            )
            file_statuses[filename] = {
                "exists": True,
                "comparisons": 0,
                "columns": list(raw_tbl.columns),
                "status": "UNMATCHED_SCHEMA",
            }
            reconciliation_rows.append(
                {
                    "source_file": filename,
                    "cluster_k2": np.nan,
                    "band_key": "ALL",
                    "metric": default_metric or "ALL",
                    "existing_raw_value": np.nan,
                    "existing_scaled_value": np.nan,
                    "recalculated_value": np.nan,
                    "signed_diff": np.nan,
                    "abs_diff": np.nan,
                    "detected_scale": "UNMATCHED_SCHEMA",
                    "status": "UNMATCHED_SCHEMA",
                    "notes": f"Columns present: {list(raw_tbl.columns)}",
                }
            )
            continue

        prop_metrics = {
            METRIC_SCHOOL_WEIGHTED_MEAN,
            METRIC_LEARNER_WEIGHTED_POOLED,
            "mean_pp",
            "median_pp",
            "sd_pp",
            "q25_pp",
            "q75_pp",
            "iqr_pp",
            "min_pp",
            "max_pp",
            "zero_count_pct",
        }
        prop_vals = [v for (_, _, m, v, _) in extracted if m in prop_metrics]
        is_unit_scale = bool(prop_vals) and (max(prop_vals) <= 1.0001)
        scale_label = "unit_[0,1]_multiplied_by_100" if is_unit_scale else "percentage_points_[0,100]"

        matched_cnt = 0
        discrepancy_cnt = 0
        max_abs_diff = 0.0

        for cid, bkey, mkey, raw_val, source_col in extracted:
            new_row = lookup.get((cid, bkey))
            if new_row is None or mkey not in new_row:
                continue
            recalc_val = float(new_row[mkey])
            scaled_val = raw_val * 100.0 if (is_unit_scale and mkey in prop_metrics) else raw_val
            signed_diff = recalc_val - scaled_val
            abs_diff = abs(signed_diff)
            max_abs_diff = max(max_abs_diff, abs_diff)
            matched_cnt += 1

            note = f"source_field={source_col}"
            if abs_diff <= 1e-4:
                status = "MATCH"
            elif abs_diff <= 1e-2:
                status = "MINOR_ROUNDING_DIFF"
            elif mkey == "sd_pp" and abs(float(new_row["sd_pop_pp"]) - scaled_val) <= 1e-4:
                status = "DD0_VS_DD1_SD_CONVENTION"
                note += "; existing table used population SD (ddof=0) vs sample SD (ddof=1)."
                discrepancy_cnt += 1
            elif (
                mkey == METRIC_SCHOOL_WEIGHTED_MEAN
                and METRIC_LEARNER_WEIGHTED_POOLED in new_row
                and abs(float(new_row[METRIC_LEARNER_WEIGHTED_POOLED]) - scaled_val) <= 1e-4
            ):
                status = "LEARNER_WEIGHTED_VS_SCHOOL_WEIGHTED"
                note += "; existing column matches learner-weighted pooled share rather than school-weighted mean."
                discrepancy_cnt += 1
            elif (
                mkey == METRIC_LEARNER_WEIGHTED_POOLED
                and METRIC_SCHOOL_WEIGHTED_MEAN in new_row
                and abs(float(new_row[METRIC_SCHOOL_WEIGHTED_MEAN]) - scaled_val) <= 1e-4
            ):
                status = "SCHOOL_WEIGHTED_VS_LEARNER_WEIGHTED"
                note += "; existing column matches school-weighted mean rather than learner-weighted pooled share."
                discrepancy_cnt += 1
            else:
                status = "DISCREPANCY"
                discrepancy_cnt += 1
                note += "; difference exceeds 0.01 threshold."

            reconciliation_rows.append(
                {
                    "source_file": filename,
                    "cluster_k2": cid,
                    "band_key": bkey,
                    "metric": mkey,
                    "existing_raw_value": raw_val,
                    "existing_scaled_value": scaled_val,
                    "recalculated_value": recalc_val,
                    "signed_diff": signed_diff,
                    "abs_diff": abs_diff,
                    "detected_scale": scale_label,
                    "status": status,
                    "notes": note,
                }
            )

        file_statuses[filename] = {
            "exists": True,
            "comparisons": matched_cnt,
            "discrepancies": discrepancy_cnt,
            "max_abs_diff": max_abs_diff,
            "detected_scale": scale_label,
        }
        logger.info(
            "Reconciled %s: %d metrics compared, %d discrepancies, max_abs_diff=%.6f (%s)",
            filename,
            matched_cnt,
            discrepancy_cnt,
            max_abs_diff,
            scale_label,
        )

    return pd.DataFrame(reconciliation_rows), file_statuses


def validate_reconciliation_and_compositions(
    cohort_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    school_weighted_df: pd.DataFrame,
    learner_weighted_df: pd.DataFrame,
    reconciliation_df: pd.DataFrame,
    reconciliation_status: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """
    Verify post-reconciliation invariants with explicit floating-point tolerances:
    1. School-weighted five-band composition sums to 100% for each cluster.
    2. Learner-weighted five-band pooled composition sums to 100% for each cluster.
    3. Learner-weighted pooled values equal summed band counts / total learners.
    4. The ten previously misclassified supplementary_pooled_pct_* entries reconcile as MATCH.
    5. School counts and learner counts remain identical to the authoritative cohort.
    6. Existing median and dispersion reconciliations remain unchanged.
    """
    expected_band_keys = {b["key"] for b in BAND_SPECS}

    # 1. School-weighted five-band composition sums to 100% for each cluster
    for cid in (1, 2):
        sw_sub = school_weighted_df.loc[school_weighted_df["cluster_k2"] == cid]
        assert len(sw_sub) == len(BAND_SPECS), (
            f"Cluster {cid} school-weighted table expected {len(BAND_SPECS)} bands, got {len(sw_sub)}"
        )
        sw_sum_pp = float(sw_sub["school_weighted_mean_pp"].sum())
        assert np.isclose(sw_sum_pp, 100.0, atol=1e-6, rtol=0.0), (
            f"Cluster {cid} school-weighted composition sum != 100%: {sw_sum_pp:.8f}%"
        )
        summary_mean_sum_pp = float(
            summary_df.loc[summary_df["cluster_k2"] == cid, "mean_pp"].sum()
        )
        assert np.isclose(summary_mean_sum_pp, 100.0, atol=1e-6, rtol=0.0), (
            f"Cluster {cid} summary mean_pp sum != 100%: {summary_mean_sum_pp:.8f}%"
        )

    # 2. Learner-weighted five-band pooled composition sums to 100% for each cluster
    for cid in (1, 2):
        lw_sub = learner_weighted_df.loc[learner_weighted_df["cluster_k2"] == cid]
        assert len(lw_sub) == len(BAND_SPECS), (
            f"Cluster {cid} learner-weighted table expected {len(BAND_SPECS)} bands, got {len(lw_sub)}"
        )
        lw_sum_pp = float(lw_sub["learner_weighted_pp"].sum())
        assert np.isclose(lw_sum_pp, 100.0, atol=1e-9, rtol=0.0), (
            f"Cluster {cid} learner-weighted pooled composition sum != 100%: {lw_sum_pp:.10f}%"
        )

    # 3. Learner-weighted pooled values equal summed band counts / total learners
    for cid in (1, 2):
        c_mask = cohort_df["cluster_k2"] == cid
        expected_total_learners = int(cohort_df.loc[c_mask, "n_test_takers"].sum())
        for band in BAND_SPECS:
            bkey = band["key"]
            expected_band_learners = int(cohort_df.loc[c_mask, band["count_col"]].sum())
            expected_lw_prop = expected_band_learners / expected_total_learners
            expected_lw_pp = expected_lw_prop * 100.0

            lw_row = learner_weighted_df.loc[
                (learner_weighted_df["cluster_k2"] == cid)
                & (learner_weighted_df["band_key"] == bkey)
            ].iloc[0]

            assert int(lw_row["band_learner_count"]) == expected_band_learners, (
                f"Cluster {cid} {bkey} band_learner_count mismatch: "
                f"{lw_row['band_learner_count']} != {expected_band_learners}"
            )
            assert int(lw_row["total_cluster_learners"]) == expected_total_learners, (
                f"Cluster {cid} {bkey} total_cluster_learners mismatch: "
                f"{lw_row['total_cluster_learners']} != {expected_total_learners}"
            )
            assert np.isclose(
                float(lw_row["learner_weighted_prop"]), expected_lw_prop, atol=1e-12, rtol=0.0
            ), (
                f"Cluster {cid} {bkey} learner_weighted_prop mismatch: "
                f"{lw_row['learner_weighted_prop']:.14f} != {expected_lw_prop:.14f}"
            )
            assert np.isclose(
                float(lw_row["learner_weighted_pp"]), expected_lw_pp, atol=1e-10, rtol=0.0
            ), (
                f"Cluster {cid} {bkey} learner_weighted_pp mismatch: "
                f"{lw_row['learner_weighted_pp']:.12f} != {expected_lw_pp:.12f}"
            )

    # 4. The ten previously misclassified entries now reconcile correctly
    arith_info = reconciliation_status.get("cluster_profiles_arithmetic.csv", {})
    assert arith_info.get("exists") is True, (
        "Reference file cluster_profiles_arithmetic.csv must exist for reconciliation verification."
    )
    arith_recon = reconciliation_df.loc[
        reconciliation_df["source_file"] == "cluster_profiles_arithmetic.csv"
    ]
    lw_recon = arith_recon.loc[arith_recon["metric"] == METRIC_LEARNER_WEIGHTED_POOLED]
    sw_recon = arith_recon.loc[arith_recon["metric"] == METRIC_SCHOOL_WEIGHTED_MEAN]

    expected_pairs = {(cid, bkey) for cid in (1, 2) for bkey in expected_band_keys}
    observed_lw_pairs = {
        (int(r["cluster_k2"]), str(r["band_key"])) for _, r in lw_recon.iterrows()
    }
    observed_sw_pairs = {
        (int(r["cluster_k2"]), str(r["band_key"])) for _, r in sw_recon.iterrows()
    }

    assert len(lw_recon) == 10 and observed_lw_pairs == expected_pairs, (
        f"Expected 10 learner-weighted entries across (cluster, band), got {len(lw_recon)}: {observed_lw_pairs}"
    )
    assert len(sw_recon) == 10 and observed_sw_pairs == expected_pairs, (
        f"Expected 10 school-weighted entries across (cluster, band), got {len(sw_recon)}: {observed_sw_pairs}"
    )
    assert int((reconciliation_df["status"] == "LEARNER_WEIGHTED_VS_SCHOOL_WEIGHTED").sum()) == 0, (
        "Found residual LEARNER_WEIGHTED_VS_SCHOOL_WEIGHTED discrepancy flags."
    )
    assert (lw_recon["status"] == "MATCH").all() and float(lw_recon["abs_diff"].max()) <= 1e-4, (
        f"Learner-weighted pooled entries failed MATCH check (<=1e-4 pp): "
        f"{lw_recon[['cluster_k2', 'band_key', 'abs_diff', 'status']].to_dict(orient='records')}"
    )
    assert (sw_recon["status"] == "MATCH").all() and float(sw_recon["abs_diff"].max()) <= 1e-4, (
        f"School-weighted mean entries failed MATCH check (<=1e-4 pp): "
        f"{sw_recon[['cluster_k2', 'band_key', 'abs_diff', 'status']].to_dict(orient='records')}"
    )
    assert int(arith_info.get("discrepancies", -1)) == 0, (
        f"Expected 0 discrepancies in cluster_profiles_arithmetic.csv, got {arith_info.get('discrepancies')}"
    )

    # 5. School counts and learner counts remain identical to the authoritative cohort
    assert int(len(cohort_df)) == EXPECTED_TOTAL_SCHOOLS, (
        f"Total schools {len(cohort_df)} != {EXPECTED_TOTAL_SCHOOLS}"
    )
    assert int(cohort_df["n_test_takers"].sum()) == EXPECTED_TOTAL_LEARNERS, (
        f"Total learners {int(cohort_df['n_test_takers'].sum())} != {EXPECTED_TOTAL_LEARNERS}"
    )
    for cid in (1, 2):
        c_sub = cohort_df.loc[cohort_df["cluster_k2"] == cid]
        assert int(len(c_sub)) == EXPECTED_CLUSTER_SCHOOLS[cid], (
            f"Cluster {cid} schools {len(c_sub)} != {EXPECTED_CLUSTER_SCHOOLS[cid]}"
        )
        assert int(c_sub["n_test_takers"].sum()) == EXPECTED_CLUSTER_LEARNERS[cid], (
            f"Cluster {cid} learners {int(c_sub['n_test_takers'].sum())} != {EXPECTED_CLUSTER_LEARNERS[cid]}"
        )
        for tbl_name, tbl in [
            ("summary_df", summary_df),
            ("school_weighted_df", school_weighted_df),
            ("learner_weighted_df", learner_weighted_df),
        ]:
            t_sub = tbl.loc[tbl["cluster_k2"] == cid]
            assert (t_sub["n_schools"].astype(int) == EXPECTED_CLUSTER_SCHOOLS[cid]).all(), (
                f"{tbl_name} Cluster {cid} n_schools drifted from {EXPECTED_CLUSTER_SCHOOLS[cid]}"
            )

        sum_sub = summary_df.loc[summary_df["cluster_k2"] == cid]
        assert (sum_sub["n_learners"].astype(int) == EXPECTED_CLUSTER_LEARNERS[cid]).all(), (
            f"summary_df Cluster {cid} n_learners drifted from {EXPECTED_CLUSTER_LEARNERS[cid]}"
        )

        lw_sub = learner_weighted_df.loc[learner_weighted_df["cluster_k2"] == cid]
        assert (
            lw_sub["total_cluster_learners"].astype(int) == EXPECTED_CLUSTER_LEARNERS[cid]
        ).all(), (
            f"learner_weighted_df Cluster {cid} total_cluster_learners drifted from {EXPECTED_CLUSTER_LEARNERS[cid]}"
        )
        assert int(lw_sub["band_learner_count"].sum()) == EXPECTED_CLUSTER_LEARNERS[cid], (
            f"learner_weighted_df Cluster {cid} summed band_learner_count "
            f"{int(lw_sub['band_learner_count'].sum())} != {EXPECTED_CLUSTER_LEARNERS[cid]}"
        )

    # 6. Existing median and dispersion reconciliations remain unchanged
    median_info = reconciliation_status.get("cluster_profiles_median.csv", {})
    assert median_info.get("exists") is True, (
        "Reference file cluster_profiles_median.csv must exist for reconciliation verification."
    )
    median_recon = reconciliation_df.loc[
        reconciliation_df["source_file"] == "cluster_profiles_median.csv"
    ]
    assert len(median_recon) == 10 and int(median_info.get("discrepancies", -1)) == 0, (
        f"Median reconciliation expected 10 MATCH comparisons and 0 discrepancies, got "
        f"comparisons={len(median_recon)}, discrepancies={median_info.get('discrepancies')}"
    )
    assert (median_recon["metric"] == "median_pp").all() and (
        median_recon["status"] == "MATCH"
    ).all(), "Median reconciliation metrics or statuses changed unexpectedly."

    disp_info = reconciliation_status.get("cluster_profile_dispersion.csv", {})
    assert disp_info.get("exists") is True, (
        "Reference file cluster_profile_dispersion.csv must exist for reconciliation verification."
    )
    disp_recon = reconciliation_df.loc[
        reconciliation_df["source_file"] == "cluster_profile_dispersion.csv"
    ]
    assert len(disp_recon) == 110 and int(disp_info.get("discrepancies", -1)) == 0, (
        f"Dispersion reconciliation expected 110 MATCH comparisons and 0 discrepancies, got "
        f"comparisons={len(disp_recon)}, discrepancies={disp_info.get('discrepancies')}"
    )
    assert (disp_recon["status"] == "MATCH").all() and float(disp_recon["abs_diff"].max()) <= 1e-4, (
        "Dispersion reconciliation entries failed MATCH check (<=1e-4 pp)."
    )
    assert METRIC_LEARNER_WEIGHTED_POOLED not in set(disp_recon["metric"].unique()), (
        "Dispersion reconciliation unexpectedly mapped a metric to learner_weighted_pp."
    )

    logger.info(
        "All 6 post-reconciliation validation assertions passed (arithmetic: 20 MATCH / 0 discrepancies; "
        "median: 10 MATCH / 0 discrepancies; dispersion: %d MATCH / 0 discrepancies).",
        len(disp_recon),
    )


# ---------------------------------------------------------------------------
# Task 3: School-Weighted vs. Learner-Weighted Composition
# ---------------------------------------------------------------------------


def compute_weighted_compositions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate:
1. School-weighted arithmetic mean composition (average school composition):
         p_bar_{c,j} = (1 / N_c) * sum_{i in c} p_{i,j}
2. Learner-weighted pooled composition (pooled learner distribution):
         P_{c,j} = (sum_{i in c} x_{i,j}) / (sum_{i in c} n_i)
    Both are reported in percentage points (0-100 scale).
    """
    groups: list[tuple[str, int, pd.DataFrame]] = [
        ("Cluster 1", 1, df.loc[df["cluster_k2"] == 1]),
        ("Cluster 2", 2, df.loc[df["cluster_k2"] == 2]),
        ("Overall", 0, df),
    ]

    school_rows: list[dict[str, Any]] = []
    learner_rows: list[dict[str, Any]] = []

    for group_label, cid, sub in groups:
        n_schools = int(len(sub))
        total_learners = int(sub["n_test_takers"].sum())

        for band in BAND_SPECS:
            sw_mean_prop = float(sub[band["prop_col"]].mean())
            sw_mean_pp = sw_mean_prop * 100.0
            sw_sd_pp = float(sub[f"{band['key']}_pp"].std(ddof=1))
            sw_se_pp = sw_sd_pp / np.sqrt(n_schools)

            band_learners = int(sub[band["count_col"]].sum())
            lw_prop = band_learners / total_learners
            lw_pp = lw_prop * 100.0

            diff_lw_minus_sw_pp = lw_pp - sw_mean_pp
            ratio_lw_to_sw = lw_pp / sw_mean_pp if sw_mean_pp > 0 else np.nan

            school_rows.append(
                {
                    "cluster_label": group_label,
                    "cluster_k2": cid,
                    "n_schools": n_schools,
                    "band_order": int(band["order"]),
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "school_weighted_prop": sw_mean_prop,
                    "school_weighted_mean_pp": sw_mean_pp,
                    "school_sd_pp": sw_sd_pp,
                    "school_se_pp": float(sw_se_pp),
                    "weighting_basis": "Equal weight per school (1 / N_c)",
                }
            )

            learner_rows.append(
                {
                    "cluster_label": group_label,
                    "cluster_k2": cid,
                    "n_schools": n_schools,
                    "total_cluster_learners": total_learners,
                    "band_order": int(band["order"]),
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "band_learner_count": band_learners,
                    "learner_weighted_prop": lw_prop,
                    "learner_weighted_pp": lw_pp,
                    "school_weighted_mean_pp": sw_mean_pp,
                    "diff_learner_minus_school_pp": diff_lw_minus_sw_pp,
                    "ratio_learner_to_school": float(ratio_lw_to_sw),
                    "weighting_basis": "Pooled learner count sum(x_ij) / sum(n_i)",
                }
            )

    return pd.DataFrame(school_rows), pd.DataFrame(learner_rows)


# ---------------------------------------------------------------------------
# Task 4: Hellinger Centroid Interpretation
# ---------------------------------------------------------------------------


def compute_hellinger_centroid_compositions(
    df: pd.DataFrame,
    existing_dir: Path,
    summary_df: pd.DataFrame,
    learner_df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Compute the Hellinger-centroid-derived representative composition for each cluster:
        p_tilde_{c,j} = h_bar_{c,j}^2 / sum_m h_bar_{c,m}^2
    where h_{i,j} = sqrt(p_{i,j}) are the Hellinger coordinates on the unit sphere.
    Also verifies against outputs/.../tables/hellinger_centroids.csv if present and
    compares against school-weighted arithmetic means, medians, and learner-weighted shares.
    """
    stored_centroids: dict[tuple[int, str], float] = {}
    centroid_file = existing_dir / "hellinger_centroids.csv"
    if centroid_file.is_file():
        c_tbl = pd.read_csv(centroid_file)
        k_cols = [c for c in c_tbl.columns if c.strip().lower() in {"k", "n_clusters"}]
        if k_cols:
            c_tbl = c_tbl.loc[pd.to_numeric(c_tbl[k_cols[0]], errors="coerce") == 2].copy()
        cluster_col = next(
            (c for c in c_tbl.columns if c.strip().lower() in {"cluster_k2", "cluster", "cluster_id"}),
            None,
        )
        if cluster_col is not None:
            for _, r in c_tbl.iterrows():
                cid = _normalize_cluster_id(r[cluster_col])
                if cid is None:
                    continue
                for col in c_tbl.columns:
                    if col in {cluster_col, *k_cols}:
                        continue
                    bkey = _normalize_band_token(col)
                    val = pd.to_numeric(r[col], errors="coerce")
                    if bkey is not None and pd.notna(val):
                        stored_centroids[(cid, bkey)] = float(val)
        logger.info(
            "Loaded stored hellinger_centroids.csv (%d cluster-band entries parsed).",
            len(stored_centroids),
        )
    else:
        logger.warning("Reference hellinger_centroids.csv not found at %s", centroid_file)

    rows: list[dict[str, Any]] = []
    for cid in [1, 2]:
        sub = df.loc[df["cluster_k2"] == cid]
        props = sub[PROP_COLS].to_numpy(dtype=np.float64)
        hellinger_coords = np.sqrt(props)
        h_bar = np.mean(hellinger_coords, axis=0)
        h_bar_sq = np.square(h_bar)
        denom = float(np.sum(h_bar_sq))
        p_tilde_prop = h_bar_sq / denom
        p_tilde_pp = p_tilde_prop * 100.0

        for idx, band in enumerate(BAND_SPECS):
            bkey = band["key"]
            sum_row = summary_df.loc[
                (summary_df["cluster_k2"] == cid) & (summary_df["band_key"] == bkey)
            ].iloc[0]
            lw_row = learner_df.loc[
                (learner_df["cluster_k2"] == cid) & (learner_df["band_key"] == bkey)
            ].iloc[0]

            sw_mean_pp = float(sum_row["mean_pp"])
            median_pp = float(sum_row["median_pp"])
            lw_pp = float(lw_row["learner_weighted_pp"])
            rep_pp = float(p_tilde_pp[idx])

            stored_h = stored_centroids.get((cid, bkey), np.nan)
            h_diff = float(h_bar[idx] - stored_h) if pd.notna(stored_h) else np.nan

            rows.append(
                {
                    "cluster_label": f"Cluster {cid}",
                    "cluster_k2": cid,
                    "band_order": int(band["order"]),
                    "band_key": bkey,
                    "band_label": band["label"],
                    "mean_hellinger_coord_h_bar": float(h_bar[idx]),
                    "stored_hellinger_centroid_h_bar": stored_h,
                    "hellinger_coord_diff": h_diff,
                    "squared_centroid_raw": float(h_bar_sq[idx]),
                    "sum_squared_centroid_norm": denom,
                    "hellinger_derived_prop": float(p_tilde_prop[idx]),
                    "hellinger_derived_pp": rep_pp,
                    "school_weighted_mean_pp": sw_mean_pp,
                    "school_median_pp": median_pp,
                    "learner_weighted_pp": lw_pp,
                    "diff_hellinger_minus_school_mean_pp": rep_pp - sw_mean_pp,
                    "diff_hellinger_minus_median_pp": rep_pp - median_pp,
                    "diff_hellinger_minus_learner_pp": rep_pp - lw_pp,
                    "representation_note": (
                        "Normalized squared mean Hellinger coordinate; "
                        "not an arithmetic mean, median, or universal school composition."
                    ),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 5: Distribution Overlap and Effect Sizes
# ---------------------------------------------------------------------------


def _rank_biserial_and_ps(x_c2: np.ndarray, x_c1: np.ndarray) -> tuple[float, float]:
    """
    Compute non-parametric stochastic dominance metrics with explicit sign convention:
        Delta / direction = Cluster 2 minus Cluster 1.
    Returns:
        ps_c2_gt_c1: Probability of superiority P(X_C2 > X_C1) + 0.5 * P(X_C2 == X_C1) in [0, 1].
        r_rb: Signed rank-biserial correlation = 2 * ps_c2_gt_c1 - 1 in [-1, 1].
              Positive values indicate Cluster 2 tends to have higher values than Cluster 1.
    """
    n2 = len(x_c2)
    n1 = len(x_c1)
    combined = np.concatenate([x_c2, x_c1])
    ranks = rankdata(combined, method="average")
    u_c2 = float(np.sum(ranks[:n2]) - (n2 * (n2 + 1)) / 2.0)
    ps_c2_gt_c1 = u_c2 / float(n1 * n2)
    r_rb = 2.0 * ps_c2_gt_c1 - 1.0
    return ps_c2_gt_c1, r_rb


def _empirical_histogram_overlap(x_c1: np.ndarray, x_c2: np.ndarray, bin_width: float = 2.0) -> float:
    """
    Compute the overlapping coefficient OVL = sum_b min(f_1(b), f_2(b)) in [0, 1]
    using fixed-width bins across [0, 100] pp to respect bounded simplex support
    and zero-inflation without Gaussian KDE boundary leakage.
    """
    edges = np.arange(0.0, 100.0 + bin_width, bin_width)
    h1, _ = np.histogram(x_c1, bins=edges)
    h2, _ = np.histogram(x_c2, bins=edges)
    p1 = h1.astype(np.float64) / np.sum(h1)
    p2 = h2.astype(np.float64) / np.sum(h2)
    return float(np.sum(np.minimum(p1, p2)))


def compute_distribution_contrasts(
    df: pd.DataFrame,
    seed: int = 42,
    n_boot: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare Cluster 1 and Cluster 2 distributions across all five bands using
    distribution quantiles, IQRs, overlap coefficients, and non-parametric
    effect sizes (no hypothesis-test p-values).

    Sign convention:
        All differences and signed effect sizes are defined as (Cluster 2 - Cluster 1).
        Positive values mean Cluster 2 tends to have higher values than Cluster 1.
    """
    rng = np.random.default_rng(seed)
    c1_df = df.loc[df["cluster_k2"] == 1]
    c2_df = df.loc[df["cluster_k2"] == 2]
    n1 = len(c1_df)
    n2 = len(c2_df)

    boot_idx_c1 = rng.integers(0, n1, size=(n_boot, n1))
    boot_idx_c2 = rng.integers(0, n2, size=(n_boot, n2))

    quantiles_grid = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    quantile_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []

    for band in BAND_SPECS:
        col_pp = f"{band['key']}_pp"
        x1 = c1_df[col_pp].to_numpy(dtype=np.float64)
        x2 = c2_df[col_pp].to_numpy(dtype=np.float64)

        q1_vals = np.percentile(x1, quantiles_grid)
        q2_vals = np.percentile(x2, quantiles_grid)
        q_all_vals = np.percentile(df[col_pp].to_numpy(dtype=np.float64), quantiles_grid)

        for cname, qvals in [("Cluster 1", q1_vals), ("Cluster 2", q2_vals), ("Overall", q_all_vals)]:
            q_entry: dict[str, Any] = {
                "cluster_label": cname,
                "band_order": int(band["order"]),
                "band_key": band["key"],
                "band_label": band["label"],
            }
            for q_pct, q_val in zip(quantiles_grid, qvals):
                q_entry[f"p{q_pct:02d}_pp"] = float(q_val)
            quantile_rows.append(q_entry)

        q1_map = dict(zip(quantiles_grid, q1_vals))
        q2_map = dict(zip(quantiles_grid, q2_vals))

        med1, med2 = float(q1_map[50]), float(q2_map[50])
        mean1, mean2 = float(np.mean(x1)), float(np.mean(x2))
        iqr1 = float(q1_map[75] - q1_map[25])
        iqr2 = float(q2_map[75] - q2_map[25])

        diff_median_pp = med2 - med1
        diff_mean_pp = mean2 - mean1

        ps_c2_gt_c1, r_rb = _rank_biserial_and_ps(x2, x1)
        ovl_2pp = _empirical_histogram_overlap(x1, x2, bin_width=2.0)

        iqr_overlap_low = max(float(q1_map[25]), float(q2_map[25]))
        iqr_overlap_high = min(float(q1_map[75]), float(q2_map[75]))
        iqr_overlap_pp = max(0.0, iqr_overlap_high - iqr_overlap_low)
        iqr_union_span = max(float(q1_map[75]), float(q2_map[75])) - min(
            float(q1_map[25]), float(q2_map[25])
        )
        iqr_overlap_pct_of_union = (
            (iqr_overlap_pp / iqr_union_span) * 100.0 if iqr_union_span > 0 else 100.0
        )

        b1_samples = x1[boot_idx_c1]
        b2_samples = x2[boot_idx_c2]
        boot_diff_medians = np.median(b2_samples, axis=1) - np.median(b1_samples, axis=1)
        boot_diff_means = np.mean(b2_samples, axis=1) - np.mean(b1_samples, axis=1)

        boot_r_rb = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            _, boot_r_rb[b] = _rank_biserial_and_ps(b2_samples[b], b1_samples[b])

        med_ci_low, med_ci_high = np.percentile(boot_diff_medians, [2.5, 97.5])
        mean_ci_low, mean_ci_high = np.percentile(boot_diff_means, [2.5, 97.5])
        rrb_ci_low, rrb_ci_high = np.percentile(boot_r_rb, [2.5, 97.5])

        contrast_rows.append(
            {
                "band_order": int(band["order"]),
                "band_key": band["key"],
                "band_label": band["label"],
                "sign_convention": "Cluster 2 minus Cluster 1 (+ means Cluster 2 higher)",
                "cluster1_median_pp": med1,
                "cluster2_median_pp": med2,
                "diff_median_c2_minus_c1_pp": diff_median_pp,
                "diff_median_ci95_low_pp": float(med_ci_low),
                "diff_median_ci95_high_pp": float(med_ci_high),
                "cluster1_mean_pp": mean1,
                "cluster2_mean_pp": mean2,
                "diff_mean_c2_minus_c1_pp": diff_mean_pp,
                "diff_mean_ci95_low_pp": float(mean_ci_low),
                "diff_mean_ci95_high_pp": float(mean_ci_high),
                "prob_superiority_c2_gt_c1": float(ps_c2_gt_c1),
                "rank_biserial_r": float(r_rb),
                "rank_biserial_ci95_low": float(rrb_ci_low),
                "rank_biserial_ci95_high": float(rrb_ci_high),
                "abs_rank_biserial_r": float(abs(r_rb)),
                "cluster1_q25_pp": float(q1_map[25]),
                "cluster1_q75_pp": float(q1_map[75]),
                "cluster1_iqr_pp": iqr1,
                "cluster2_q25_pp": float(q2_map[25]),
                "cluster2_q75_pp": float(q2_map[75]),
                "cluster2_iqr_pp": iqr2,
                "iqr_overlap_pp": float(iqr_overlap_pp),
                "iqr_overlap_pct_of_union": float(iqr_overlap_pct_of_union),
                "empirical_overlap_coeff_2pp_bins": float(ovl_2pp),
                "cluster1_p10_pp": float(q1_map[10]),
                "cluster1_p90_pp": float(q1_map[90]),
                "cluster2_p10_pp": float(q2_map[10]),
                "cluster2_p90_pp": float(q2_map[90]),
            }
        )

    return pd.DataFrame(contrast_rows), pd.DataFrame(quantile_rows)


# ---------------------------------------------------------------------------
# Task 6: Publication-Quality Visualizations
# ---------------------------------------------------------------------------


def _apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
            "savefig.dpi": 300,
        }
    )


def plot_five_band_ecdf(
    df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Five-panel ECDF plot comparing Cluster 1 and Cluster 2 across bands."""
    _apply_publication_style()
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.6), sharey=True, constrained_layout=True)

    c1 = df.loc[df["cluster_k2"] == 1]
    c2 = df.loc[df["cluster_k2"] == 2]

    for idx, band in enumerate(BAND_SPECS):
        ax = axes[idx]
        col = f"{band['key']}_pp"
        x1 = np.sort(c1[col].to_numpy(dtype=np.float64))
        x2 = np.sort(c2[col].to_numpy(dtype=np.float64))
        y1 = np.arange(1, len(x1) + 1) / len(x1)
        y2 = np.arange(1, len(x2) + 1) / len(x2)

        ax.step(
            x1,
            y1,
            where="post",
            color=CLUSTER_COLORS[1],
            linewidth=2.0,
            label=f"Cluster 1 (n = {len(x1):,})",
        )
        ax.step(
            x2,
            y2,
            where="post",
            color=CLUSTER_COLORS[2],
            linewidth=2.0,
            label=f"Cluster 2 (n = {len(x2):,})",
        )

        med1 = float(np.median(x1))
        med2 = float(np.median(x2))
        ax.axvline(med1, color=CLUSTER_COLORS[1], linestyle=":", linewidth=1.3, alpha=0.9)
        ax.axvline(med2, color=CLUSTER_COLORS[2], linestyle=":", linewidth=1.3, alpha=0.9)

        crow = contrasts_df.loc[contrasts_df["band_key"] == band["key"]].iloc[0]
        badge = (
            f"Med: {med1:.1f}% vs {med2:.1f}%\n"
            f"ΔMed = {crow['diff_median_c2_minus_c1_pp']:+.1f} pp\n"
            f"r_rb = {crow['rank_biserial_r']:+.2f} | OVL = {crow['empirical_overlap_coeff_2pp_bins']:.2f}"
        )
        ax.text(
            0.97,
            0.05,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
        )

        ax.set_title(band["label"])
        ax.set_xlim(-1.0, 101.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("School Share (%)")
        if idx == 0:
            ax.set_ylabel("Cumulative Proportion of Schools")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=2,
        fontsize=10,
    )
    fig.suptitle(
        "Empirical Cumulative Distribution Functions (ECDF) by Proficiency Band (N = 5,841 Schools)",
        fontsize=13,
        fontweight="bold",
        y=1.13,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_five_band_boxplots(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Five-panel violin + boxplot comparison of school-level distributions."""
    _apply_publication_style()
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.9), sharey=True, constrained_layout=True)

    c1 = df.loc[df["cluster_k2"] == 1]
    c2 = df.loc[df["cluster_k2"] == 2]

    for idx, band in enumerate(BAND_SPECS):
        ax = axes[idx]
        col = f"{band['key']}_pp"
        x1 = c1[col].to_numpy(dtype=np.float64)
        x2 = c2[col].to_numpy(dtype=np.float64)

        parts = ax.violinplot(
            [x1, x2],
            positions=[1, 2],
            widths=0.68,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body, cid in zip(parts["bodies"], [1, 2]):
            body.set_facecolor(CLUSTER_COLORS[cid])
            body.set_edgecolor(CLUSTER_COLORS[cid])
            body.set_alpha(0.26)

        bp = ax.boxplot(
            [x1, x2],
            positions=[1, 2],
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            whis=(10, 90),
            zorder=4,
        )
        for patch, cid in zip(bp["boxes"], [1, 2]):
            patch.set_facecolor(CLUSTER_COLORS[cid])
            patch.set_edgecolor("#222222")
            patch.set_alpha(0.82)
            patch.set_linewidth(1.1)
        for median_line in bp["medians"]:
            median_line.set_color("#ffffff")
            median_line.set_linewidth(2.0)
        for whisker in bp["whiskers"]:
            whisker.set_color("#333333")
            whisker.set_linewidth(1.1)
        for cap in bp["caps"]:
            cap.set_color("#333333")
            cap.set_linewidth(1.1)

        s1 = summary_df.loc[
            (summary_df["cluster_k2"] == 1) & (summary_df["band_key"] == band["key"])
        ].iloc[0]
        s2 = summary_df.loc[
            (summary_df["cluster_k2"] == 2) & (summary_df["band_key"] == band["key"])
        ].iloc[0]

        ax.text(
            1,
            103.0,
            f"0%: {s1['zero_count_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=CLUSTER_COLORS[1],
            fontweight="bold",
        )
        ax.text(
            2,
            103.0,
            f"0%: {s2['zero_count_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=CLUSTER_COLORS[2],
            fontweight="bold",
        )

        ax.set_title(band["label"])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(
            [f"Cluster 1\n(n={len(x1):,})", f"Cluster 2\n(n={len(x2):,})"],
            fontsize=8.8,
        )
        ax.set_ylim(-3.0, 111.0)
        if idx == 0:
            ax.set_ylabel("School Proficiency Share (%)")

    fig.suptitle(
        "School-Level Proficiency Distributions by Cluster (Boxes: IQR & Median; Whiskers: P10–P90)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_school_weighted_mean_profiles(
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: School-weighted arithmetic mean composition comparison with IQR range markers."""
    _apply_publication_style()
    fig, ax = plt.subplots(figsize=(11.0, 5.6), constrained_layout=True)

    x = np.arange(len(BAND_SPECS))
    width = 0.36

    c1_sub = summary_df.loc[summary_df["cluster_k2"] == 1].sort_values("band_order")
    c2_sub = summary_df.loc[summary_df["cluster_k2"] == 2].sort_values("band_order")

    m1 = c1_sub["mean_pp"].to_numpy()
    m2 = c2_sub["mean_pp"].to_numpy()
    q25_1, q75_1 = c1_sub["q25_pp"].to_numpy(), c1_sub["q75_pp"].to_numpy()
    q25_2, q75_2 = c2_sub["q25_pp"].to_numpy(), c2_sub["q75_pp"].to_numpy()

    bars1 = ax.bar(
        x - width / 2,
        m1,
        width=width,
        color=CLUSTER_COLORS[1],
        alpha=0.88,
        label="Cluster 1 Mean (n = 2,717 schools)",
        zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2,
        m2,
        width=width,
        color=CLUSTER_COLORS[2],
        alpha=0.88,
        label="Cluster 2 Mean (n = 3,124 schools)",
        zorder=3,
    )

    for i in range(len(x)):
        ax.plot(
            [x[i] - width / 2, x[i] - width / 2],
            [q25_1[i], q75_1[i]],
            color="#0b2e4a",
            linewidth=1.8,
            zorder=4,
            label="Within-Cluster IQR (P25–P75)" if i == 0 else None,
        )
        ax.plot(
            [x[i] + width / 2, x[i] + width / 2],
            [q25_2[i], q75_2[i]],
            color="#5c2600",
            linewidth=1.8,
            zorder=4,
        )

    for bar, top_iqr in zip(bars1, q75_1):
        val = bar.get_height()
        label_y = max(val, top_iqr) + 1.2
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=CLUSTER_COLORS[1],
            fontweight="bold",
        )

    for bar, top_iqr in zip(bars2, q75_2):
        val = bar.get_height()
        label_y = max(val, top_iqr) + 1.2
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=CLUSTER_COLORS[2],
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(BAND_LABELS, fontsize=10)
    ax.set_ylabel("Mean School Composition (%)")
    ax.set_ylim(0.0, max(float(np.max(q75_1)), float(np.max(q75_2))) + 10.0)
    ax.set_title(
        "School-Weighted Arithmetic Mean Composition by Cluster (Each Cluster Sums to 100%)",
        fontsize=12,
    )
    ax.legend(loc="upper left", fontsize=9.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_school_vs_learner_weighted_profiles(
    learner_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Two-panel comparison of school-weighted mean vs. learner-weighted pooled shares."""
    _apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True, constrained_layout=True)

    x = np.arange(len(BAND_SPECS))
    width = 0.36

    panel_specs = [
        (1, "Cluster 1 (2,717 Schools | 269,559 Learners)", CLUSTER_COLORS[1]),
        (2, "Cluster 2 (3,124 Schools | 375,986 Learners)", CLUSTER_COLORS[2]),
    ]

    max_y = float(
        max(
            learner_df.loc[learner_df["cluster_k2"].isin([1, 2]), "school_weighted_mean_pp"].max(),
            learner_df.loc[learner_df["cluster_k2"].isin([1, 2]), "learner_weighted_pp"].max(),
        )
    )

    for idx, (cid, title, base_color) in enumerate(panel_specs):
        ax = axes[idx]
        sub = learner_df.loc[learner_df["cluster_k2"] == cid].sort_values("band_order")
        sw = sub["school_weighted_mean_pp"].to_numpy()
        lw = sub["learner_weighted_pp"].to_numpy()
        deltas = sub["diff_learner_minus_school_pp"].to_numpy()

        b_sw = ax.bar(
            x - width / 2,
            sw,
            width=width,
            color=base_color,
            alpha=0.50,
            edgecolor=base_color,
            linewidth=1.3,
            label="School-Weighted Mean (Average School)",
        )
        b_lw = ax.bar(
            x + width / 2,
            lw,
            width=width,
            color=base_color,
            alpha=0.95,
            edgecolor="#222222",
            linewidth=0.8,
            label="Learner-Weighted Pooled Share (All Test Takers)",
        )

        for i in range(len(x)):
            ax.text(
                b_sw[i].get_x() + b_sw[i].get_width() / 2,
                sw[i] + 0.8,
                f"{sw[i]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#333333",
            )
            ax.text(
                b_lw[i].get_x() + b_lw[i].get_width() / 2,
                lw[i] + 0.8,
                f"{lw[i]:.1f}%\n({deltas[i]:+.1f})",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
            )

        ax.set_title(title, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_SHORT_LABELS, fontsize=9.5)
        ax.set_ylim(0.0, max_y + 11.0)
        if idx == 0:
            ax.set_ylabel("Proficiency Composition (%)")
        ax.legend(loc="upper left", fontsize=8.8)

    fig.suptitle(
        "School-Weighted Mean vs. Learner-Weighted Pooled Composition (Δ = Learner − School in pp)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hellinger_centroid_profiles(
    hellinger_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Figure 5: Two-panel comparison of Hellinger-centroid-derived composition,
    school-weighted arithmetic mean, and school-level marginal median.
    Uses grouped markers/bars (never a stacked 100% bar of marginal medians).
    """
    _apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), sharey=True, constrained_layout=True)

    x = np.arange(len(BAND_SPECS))
    width = 0.27

    max_val = float(
        hellinger_df[
            ["hellinger_derived_pp", "school_weighted_mean_pp", "school_median_pp"]
        ].to_numpy().max()
    )

    for idx, cid in enumerate([1, 2]):
        ax = axes[idx]
        sub = hellinger_df.loc[hellinger_df["cluster_k2"] == cid].sort_values("band_order")
        h_vals = sub["hellinger_derived_pp"].to_numpy()
        m_vals = sub["school_weighted_mean_pp"].to_numpy()
        med_vals = sub["school_median_pp"].to_numpy()

        b1 = ax.bar(
            x - width,
            h_vals,
            width=width,
            color="#2b5c8f" if cid == 1 else "#b84a00",
            label="Hellinger-Centroid-Derived (p̃_cj, sums to 100%)",
        )
        b2 = ax.bar(
            x,
            m_vals,
            width=width,
            color="#6baed6" if cid == 1 else "#fd8d3c",
            label="School-Weighted Arithmetic Mean (sums to 100%)",
        )
        b3 = ax.bar(
            x + width,
            med_vals,
            width=width,
            color="#969696",
            label="School Marginal Median (sum ≠ 100%)",
        )

        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.7,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    rotation=0,
                )

        n_label = "n = 2,717 schools" if cid == 1 else "n = 3,124 schools"
        med_sum = float(np.sum(med_vals))
        ax.set_title(
            f"Cluster {cid} ({n_label}) — Sum of Marginal Medians = {med_sum:.1f}%",
            fontsize=10.8,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(BAND_SHORT_LABELS, fontsize=9.5)
        ax.set_ylim(0.0, max_val + 9.0)
        if idx == 0:
            ax.set_ylabel("Proficiency Share (%)")
        ax.legend(loc="upper left", fontsize=8.4)

    fig.suptitle(
        "Comparison of Cluster Representative Profiles: Hellinger-Derived vs. Mean vs. Marginal Median",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report & Metadata Writers
# ---------------------------------------------------------------------------


def write_interpretation_summary(
    out_path: Path,
    validation_summary: dict[str, Any],
    summary_df: pd.DataFrame,
    learner_df: pd.DataFrame,
    hellinger_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    reconciliation_status: dict[str, Any],
) -> None:
    """
    Generate a thorough, neutral, report-ready markdown summary adhering strictly
    to the study's descriptive typology framing and interpretation guardrails.
    """
    ranked_contrasts = contrasts_df.sort_values("abs_rank_biserial_r", ascending=False)
    largest_bands = ranked_contrasts.head(2)["band_label"].tolist()
    most_overlapping = contrasts_df.sort_values(
        "empirical_overlap_coeff_2pp_bins", ascending=False
    ).head(2)["band_label"].tolist()

    c1_schools = validation_summary["cluster_school_counts"]["1"]
    c2_schools = validation_summary["cluster_school_counts"]["2"]
    total_schools = validation_summary["retained_schools"]
    c1_learners = validation_summary["cluster_learner_counts"]["1"]
    c2_learners = validation_summary["cluster_learner_counts"]["2"]
    total_learners = validation_summary["retained_learners"]

    lines: list[str] = [
        "# Phase 01: Core Five-Band Descriptive Profiling and Distribution Overlap",
        "",
        "## 1. Analytical Scope and Framing",
        "- **Study:** Early Grade Literacy Profiling and Intervention Prioritization in the Philippines (DepEd CRLA 2025–2026).",
        "- **Authoritative Partition:** Hellinger-transformed K-Means (`k = 2`), ordered by ascending mean *At Grade Level* share for presentation consistency (`Cluster 1` < `Cluster 2`).",
        "- **Typological Interpretation Guardrail:** Cluster labels represent empirical regions of a continuous five-band simplex rather than discrete latent school populations, quality rankings, or causal measures of school or instructional effectiveness.",
        "",
        "## 2. Cohort Validation Summary",
        f"- **Retained analytical cohort:** {total_schools:,} schools and {total_learners:,} test takers.",
        f"- **Cluster 1:** {c1_schools:,} schools ({c1_schools / total_schools * 100:.2f}% of schools) and {c1_learners:,} test takers ({c1_learners / total_learners * 100:.2f}% of learners).",
        f"- **Cluster 2:** {c2_schools:,} schools ({c2_schools / total_schools * 100:.2f}% of schools) and {c2_learners:,} test takers ({c2_learners / total_learners * 100:.2f}% of learners).",
        f"- **Raw rows excluded prior to authoritative assignment:** {validation_summary['raw_unretained_rows_excluded_by_assignment']:,} rows (no assignment rows were excluded).",
        f"- **Maximum simplex composition sum deviation:** `{validation_summary['max_prop_sum_error']:.2e}`.",
        "",
        "## 3. School-Weighted Mean vs. Learner-Weighted Pooled Composition (Percentage Points)",
        "School-weighted means give equal weight ($1/N_c$) to every school, whereas learner-weighted shares pool all test takers ($\\sum x_{ij} / \\sum n_i$) within each cluster:",
        "",
        "| Proficiency Band | C1 School Mean (pp) | C1 Learner Pooled (pp) | C1 Δ (L−S) | C2 School Mean (pp) | C2 Learner Pooled (pp) | C2 Δ (L−S) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for band in BAND_SPECS:
        bkey = band["key"]
        r1 = learner_df.loc[(learner_df["cluster_k2"] == 1) & (learner_df["band_key"] == bkey)].iloc[0]
        r2 = learner_df.loc[(learner_df["cluster_k2"] == 2) & (learner_df["band_key"] == bkey)].iloc[0]
        lines.append(
            f"| {band['label']} | "
            f"{r1['school_weighted_mean_pp']:.2f} | {r1['learner_weighted_pp']:.2f} | {r1['diff_learner_minus_school_pp']:+.2f} | "
            f"{r2['school_weighted_mean_pp']:.2f} | {r2['learner_weighted_pp']:.2f} | {r2['diff_learner_minus_school_pp']:+.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Hellinger-Centroid-Derived Representative Compositions (Percentage Points)",
            "Computed via normalized squared mean Hellinger coordinates ($\\tilde{p}_{cj} = \\bar{h}_{cj}^2 / \\sum_m \\bar{h}_{cm}^2$). "
            "Because square-root transformation dampens right-tail skewness relative to arithmetic averaging, $\\tilde{p}_{cj}$ lies between the school-weighted arithmetic mean and the marginal median:",
            "",
            "| Proficiency Band | C1 Hellinger-Derived (pp) | C1 School Mean (pp) | C1 Median (pp) | C2 Hellinger-Derived (pp) | C2 School Mean (pp) | C2 Median (pp) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for band in BAND_SPECS:
        bkey = band["key"]
        h1 = hellinger_df.loc[(hellinger_df["cluster_k2"] == 1) & (hellinger_df["band_key"] == bkey)].iloc[0]
        h2 = hellinger_df.loc[(hellinger_df["cluster_k2"] == 2) & (hellinger_df["band_key"] == bkey)].iloc[0]
        lines.append(
            f"| {band['label']} | "
            f"{h1['hellinger_derived_pp']:.2f} | {h1['school_weighted_mean_pp']:.2f} | {h1['school_median_pp']:.2f} | "
            f"{h2['hellinger_derived_pp']:.2f} | {h2['school_weighted_mean_pp']:.2f} | {h2['school_median_pp']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Distribution Contrasts and Between-Cluster Overlap",
            "**Sign Convention:** All contrasts are computed as **Cluster 2 minus Cluster 1** "
            "(positive values indicate higher shares in Cluster 2; negative values indicate higher shares in Cluster 1). "
            "Hypothesis-test p-values are omitted because cluster assignments were derived from these five variables.",
            "",
            "| Proficiency Band | Δ Median (C2−C1, pp) | Δ Mean (C2−C1, pp) | Rank-Biserial $r_{rb}$ | Prob. Superiority $P(C2>C1)$ | C1 IQR (pp) | C2 IQR (pp) | Overlap Coeff (OVL) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for _, crow in contrasts_df.iterrows():
        lines.append(
            f"| {crow['band_label']} | "
            f"{crow['diff_median_c2_minus_c1_pp']:+.2f} | "
            f"{crow['diff_mean_c2_minus_c1_pp']:+.2f} | "
            f"{crow['rank_biserial_r']:+.3f} | "
            f"{crow['prob_superiority_c2_gt_c1']:.3f} | "
            f"{crow['cluster1_iqr_pp']:.2f} | "
            f"{crow['cluster2_iqr_pp']:.2f} | "
            f"{crow['empirical_overlap_coeff_2pp_bins']:.3f} |"
        )

    lines.extend(
        [
            "",
            "### Key Structural Observations",
            f"- **Largest distributional separation:** **{largest_bands[0]}** and **{largest_bands[1]}** exhibit the largest absolute rank-biserial effect sizes and median shifts between Cluster 1 and Cluster 2.",
            f"- **Substantial distributional overlap:** **{most_overlapping[0]}** and **{most_overlapping[1]}** retain substantial empirical overlap (`OVL`) across the two clusters, demonstrating that intermediate proficiency shares are widely shared across both groups rather than cleanly partitioned.",
            "- **Zero-count prevalence:** Zero-count school shares vary substantially across bands and clusters (detailed in `tables/cluster_profile_summary.csv`), reflecting both compositional concentration and school-size discretization.",
            "",
            "## 6. Reconciliation with Prior Reference Tables",
        ]
    )

    for fname, info in reconciliation_status.items():
        if not info.get("exists", False):
            lines.append(f"- `{fname}`: Not found at reference location.")
        elif info.get("status") == "UNMATCHED_SCHEMA":
            lines.append(f"- `{fname}`: Loaded but required manual schema inspection (`columns={info.get('columns')}`).")
        else:
            lines.append(
                f"- `{fname}`: {info.get('comparisons', 0)} metrics compared, "
                f"{info.get('discrepancies', 0)} discrepancies (>0.01), "
                f"max absolute difference = `{info.get('max_abs_diff', 0.0):.6f}` "
                f"(detected scale: `{info.get('detected_scale')}`)."
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run_metadata(
    out_path: Path,
    args: argparse.Namespace,
    resolved_paths: dict[str, Path],
    dirs: dict[str, Path],
    validation_summary: dict[str, Any],
    reconciliation_status: dict[str, Any],
    generated_files: list[str],
    elapsed_seconds: float,
) -> None:
    metadata = {
        "phase": "PHASE_01_CORE_PROFILE_DISTRIBUTION",
        "project_title": "Early Grade Literacy Profiling and Intervention Prioritization in the Philippines",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "parameters": {
            "seed": int(args.seed),
            "bootstrap_reps": int(args.bootstrap_reps),
            "authoritative_k": 2,
            "clustering_method": "Hellinger-transformed K-Means (fixed assignment)",
        },
        "inputs": {k: str(v) for k, v in resolved_paths.items()},
        "output_run_dir": str(dirs["run"]),
        "validation_summary": validation_summary,
        "reconciliation_summary": reconciliation_status,
        "generated_artifacts": generated_files,
    }
    out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    start_time = time.perf_counter()
    default_root = resolve_project_root()
    args = parse_args(default_root)

    project_root = args.project_root.resolve()
    raw_data_path = (
        args.raw_data.resolve()
        if args.raw_data is not None
        else project_root / "data" / "CRLA_2025_2026.csv"
    )
    assignments_path = (
        args.assignments.resolve()
        if args.assignments is not None
        else project_root
        / "outputs"
        / "crla_clustering_results"
        / "hellinger_kmeans"
        / "run_20261206_180448"
        / "final"
        / "cluster_assignments.csv"
    )
    existing_tables_dir = (
        args.existing_tables_dir.resolve()
        if args.existing_tables_dir is not None
        else project_root
        / "outputs"
        / "crla_clustering_results"
        / "hellinger_kmeans"
        / "run_20261206_180448"
        / "tables"
    )
    output_base = (
        args.output_base.resolve()
        if args.output_base is not None
        else project_root
        / "outputs"
        / "descriptive_typology"
        / "phase01_core_profile_distribution"
    )

    dirs = setup_run_directories(output_base)
    logger = setup_logger(dirs["logs"] / "phase01_core_profile_distribution.log")

    logger.info("Starting Phase 01 Core Five-Band Descriptive Profiling.")
    logger.info("Project root: %s", project_root)
    logger.info("Run output directory: %s", dirs["run"])

    # Task 1: Strict data validation
    cohort_df, validation_df, validation_summary = load_and_validate_cohort(
        raw_data_path=raw_data_path,
        assignments_path=assignments_path,
        logger=logger,
    )
    validation_out = dirs["tables"] / "cohort_validation.csv"
    validation_df.to_csv(validation_out, index=False)

    # Task 2: Recalculate and reconcile existing profile summaries
    logger.info("Computing independent five-band descriptive summaries...")
    summary_df = compute_cluster_profile_summary(cohort_df)
    summary_out = dirs["tables"] / "cluster_profile_summary.csv"
    summary_df.to_csv(summary_out, index=False)

    # Task 3: School-weighted vs. learner-weighted composition
    logger.info("Computing school-weighted and learner-weighted compositions...")
    school_weighted_df, learner_weighted_df = compute_weighted_compositions(cohort_df)
    sw_out = dirs["tables"] / "school_weighted_composition.csv"
    lw_out = dirs["tables"] / "learner_weighted_composition.csv"
    school_weighted_df.to_csv(sw_out, index=False)
    learner_weighted_df.to_csv(lw_out, index=False)

    logger.info("Reconciling recalculated statistics against existing k=2 reference tables...")
    reconciliation_df, reconciliation_status = reconcile_existing_profiles(
        summary_df=summary_df,
        school_df=school_weighted_df,
        learner_df=learner_weighted_df,
        existing_dir=existing_tables_dir,
        logger=logger,
    )
    reconciliation_out = dirs["tables"] / "profile_reconciliation.csv"
    reconciliation_df.to_csv(reconciliation_out, index=False)

    validate_reconciliation_and_compositions(
        cohort_df=cohort_df,
        summary_df=summary_df,
        school_weighted_df=school_weighted_df,
        learner_weighted_df=learner_weighted_df,
        reconciliation_df=reconciliation_df,
        reconciliation_status=reconciliation_status,
        logger=logger,
    )

    # Task 4: Hellinger centroid interpretation
    logger.info("Computing Hellinger-centroid-derived representative compositions...")
    hellinger_df = compute_hellinger_centroid_compositions(
        df=cohort_df,
        existing_dir=existing_tables_dir,
        summary_df=summary_df,
        learner_df=learner_weighted_df,
        logger=logger,
    )
    hellinger_out = dirs["tables"] / "hellinger_centroid_composition.csv"
    hellinger_df.to_csv(hellinger_out, index=False)

    # Task 5: Distribution overlap and effect sizes
    logger.info(
        "Computing non-parametric distribution contrasts and overlap metrics (seed=%d, boot=%d)...",
        args.seed,
        args.bootstrap_reps,
    )
    contrasts_df, quantiles_df = compute_distribution_contrasts(
        df=cohort_df,
        seed=args.seed,
        n_boot=args.bootstrap_reps,
    )
    contrasts_out = dirs["tables"] / "band_distribution_contrasts.csv"
    quantiles_out = dirs["diagnostics"] / "band_quantile_grid.csv"
    contrasts_df.to_csv(contrasts_out, index=False)
    quantiles_df.to_csv(quantiles_out, index=False)

    # Task 6: Visualizations
    logger.info("Generating five publication-quality diagnostic figures...")
    fig1_out = dirs["figures"] / "five_band_ecdf.png"
    fig2_out = dirs["figures"] / "five_band_distribution_boxplots.png"
    fig3_out = dirs["figures"] / "school_weighted_mean_profiles.png"
    fig4_out = dirs["figures"] / "school_vs_learner_weighted_profiles.png"
    fig5_out = dirs["figures"] / "hellinger_centroid_profiles.png"

    plot_five_band_ecdf(cohort_df, contrasts_df, fig1_out)
    plot_five_band_boxplots(cohort_df, summary_df, fig2_out)
    plot_school_weighted_mean_profiles(summary_df, fig3_out)
    plot_school_vs_learner_weighted_profiles(learner_weighted_df, fig4_out)
    plot_hellinger_centroid_profiles(hellinger_df, fig5_out)

    # Summary report and run metadata
    summary_md_out = dirs["run"] / "interpretation_summary.md"
    write_interpretation_summary(
        out_path=summary_md_out,
        validation_summary=validation_summary,
        summary_df=summary_df,
        learner_df=learner_weighted_df,
        hellinger_df=hellinger_df,
        contrasts_df=contrasts_df,
        reconciliation_status=reconciliation_status,
    )

    generated_artifacts = [
        "tables/cohort_validation.csv",
        "tables/cluster_profile_summary.csv",
        "tables/profile_reconciliation.csv",
        "tables/school_weighted_composition.csv",
        "tables/learner_weighted_composition.csv",
        "tables/hellinger_centroid_composition.csv",
        "tables/band_distribution_contrasts.csv",
        "diagnostics/band_quantile_grid.csv",
        "figures/five_band_ecdf.png",
        "figures/five_band_distribution_boxplots.png",
        "figures/school_weighted_mean_profiles.png",
        "figures/school_vs_learner_weighted_profiles.png",
        "figures/hellinger_centroid_profiles.png",
        "logs/phase01_core_profile_distribution.log",
        "interpretation_summary.md",
        "run_metadata.json",
    ]

    elapsed = time.perf_counter() - start_time
    metadata_out = dirs["run"] / "run_metadata.json"
    write_run_metadata(
        out_path=metadata_out,
        args=args,
        resolved_paths={
            "project_root": project_root,
            "raw_data": raw_data_path,
            "assignments": assignments_path,
            "existing_tables_dir": existing_tables_dir,
        },
        dirs=dirs,
        validation_summary=validation_summary,
        reconciliation_status=reconciliation_status,
        generated_files=generated_artifacts,
        elapsed_seconds=elapsed,
    )

    logger.info("Phase 01 completed successfully in %.2f seconds.", elapsed)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataValidationError as exc:
        logging.getLogger("phase01_core_profile_distribution").critical("ABORTED: %s", exc)
        raise SystemExit(1) from exc