#!/usr/bin/env python3
"""
Phase 02: School-Size-Stratified and Zero-Free Cluster Profiling.

Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines
Purpose:
    Descriptive sensitivity analysis examining whether five-band literacy compositional
    differences between authoritative Hellinger K-Means (k=2) clusters remain visible:
      1. Within fixed school-size quartiles (Q1–Q4 from Experiment 04), and
      2. Within the zero-free cohort (schools with strictly positive counts in all five
         proficiency bands).

Methodological Constraints:
    - Descriptive profiling only; does NOT refit K-Means, relabel clusters, or apply new
      minimum sample-size filters.
    - Reuses authoritative Experiment 04 school-size quartile boundaries verbatim:
      Q1 [12, 36], Q2 (36, 63], Q3 (63, 128], Q4 (128, 2333].
    - School-weighted profiles are primary; learner-weighted pooled profiles are
      supplementary.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import platform
from pathlib import Path
import sys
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

EXPECTED_TOTAL_SCHOOLS = 5841
EXPECTED_TOTAL_LEARNERS = 645545
EXPECTED_C1_SCHOOLS = 2717
EXPECTED_C1_LEARNERS = 269559
EXPECTED_C2_SCHOOLS = 3124
EXPECTED_C2_LEARNERS = 375986
EXPECTED_ZERO_FREE_SCHOOLS = 3747

BAND_SPECS: list[dict[str, str]] = [
    {
        "key": "low_emerging",
        "label": "Low Emerging",
        "short_label": "Low\nEmerging",
        "pct_col": "school_low_emerging_percent",
        "cnt_col": "school_low_emerging_total",
    },
    {
        "key": "high_emerging",
        "label": "High Emerging",
        "short_label": "High\nEmerging",
        "pct_col": "school_high_emerging_percent",
        "cnt_col": "school_high_emerging_total",
    },
    {
        "key": "developing",
        "label": "Developing",
        "short_label": "Developing",
        "pct_col": "school_developing_percent",
        "cnt_col": "school_developing_total",
    },
    {
        "key": "transitioning",
        "label": "Transitioning",
        "short_label": "Transitioning",
        "pct_col": "school_transitioning_percent",
        "cnt_col": "school_transitioning_total",
    },
    {
        "key": "at_grade_level",
        "label": "At Grade Level",
        "short_label": "At Grade\nLevel",
        "pct_col": "school_at_grade_level_percent",
        "cnt_col": "school_at_grade_level_total",
    },
]

PCT_COLS = [b["pct_col"] for b in BAND_SPECS]
CNT_COLS = [b["cnt_col"] for b in BAND_SPECS]
BAND_LABELS = [b["label"] for b in BAND_SPECS]

# Authoritative school-size quartile boundaries from Experiment 04:
# Q1: [12, 36], Q2: (36, 63], Q3: (63, 128], Q4: (128, 2333]
QUARTILE_SPECS: list[dict[str, Any]] = [
    {
        "quartile": "Q1",
        "label": "Q1 (12–36)",
        "interval_notation": "[12, 36]",
        "lower_inclusive": 12,
        "upper_inclusive": 36,
    },
    {
        "quartile": "Q2",
        "label": "Q2 (37–63)",
        "interval_notation": "(36, 63]",
        "lower_inclusive": 37,
        "upper_inclusive": 63,
    },
    {
        "quartile": "Q3",
        "label": "Q3 (64–128)",
        "interval_notation": "(63, 128]",
        "lower_inclusive": 64,
        "upper_inclusive": 128,
    },
    {
        "quartile": "Q4",
        "label": "Q4 (129–2333)",
        "interval_notation": "(128, 2333]",
        "lower_inclusive": 129,
        "upper_inclusive": 2333,
    },
]

STRATUM_ORDER = [
    "Full Cohort",
    "Q1 (12–36)",
    "Q2 (37–63)",
    "Q3 (64–128)",
    "Q4 (129–2333)",
    "Zero-Free Cohort",
]

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "Cluster 1": "#D55E00",  # Vermilion (lower At Grade Level share)
    "Cluster 2": "#0072B2",  # Blue (higher At Grade Level share)
    "Full": "#333333",
    "ZeroFree": "#009E73",   # Bluish green
    "Neutral": "#7F7F7F",
}


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    raw_data: Path
    assignments: Path
    exp04_cutpoints: Path
    exp04_zero_by_size: Path
    exp04_zero_by_cluster_size: Path
    exp05_cohort_comp: Path
    exp05_stability: Path
    existing_zero_free_profiles: Path
    output_run_dir: Path
    tables_dir: Path
    figures_dir: Path
    diagnostics_dir: Path
    logs_dir: Path


# ---------------------------------------------------------------------------
# Path & Logging Setup
# ---------------------------------------------------------------------------


def resolve_project_root(explicit_root: str | None) -> Path:
    """Resolve repository root whether launched from root or another directory."""
    if explicit_root:
        root = Path(explicit_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Specified --project-root does not exist: {root}")
        return root

    # Script sits at <root>/scripts/experiments/descriptive_typology/phase02_size_zero_free_profiles.py
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "data" / "CRLA_2025_2026.csv").exists():
        return candidate

    cwd = Path.cwd().resolve()
    if (cwd / "data" / "CRLA_2025_2026.csv").exists():
        return cwd

    return candidate


def build_paths(args: argparse.Namespace, run_timestamp: str) -> ProjectPaths:
    """Construct all input and timestamped output paths."""
    root = resolve_project_root(args.project_root)
    raw_data = (root / args.raw_data).resolve() if not Path(args.raw_data).is_absolute() else Path(args.raw_data)
    assignments = (root / args.assignments).resolve() if not Path(args.assignments).is_absolute() else Path(args.assignments)
    exp04_cutpoints = (root / args.cutpoints).resolve() if not Path(args.cutpoints).is_absolute() else Path(args.cutpoints)

    output_base = (root / args.output_base).resolve() if not Path(args.output_base).is_absolute() else Path(args.output_base)
    run_dir = output_base / f"run_{run_timestamp}"

    return ProjectPaths(
        project_root=root,
        raw_data=raw_data,
        assignments=assignments,
        exp04_cutpoints=exp04_cutpoints,
        exp04_zero_by_size=root / "outputs/final_verification/exp04_school_size_effects/run_20261207_002534/tables/zero_patterns_by_size.csv",
        exp04_zero_by_cluster_size=root / "outputs/final_verification/exp04_school_size_effects/run_20261207_002534/tables/zero_patterns_by_cluster_and_size.csv",
        exp05_cohort_comp=root / "outputs/final_verification/exp05_clr_vs_hellinger/run_20261207_002743/tables/cohort_comparison.csv",
        exp05_stability=root / "outputs/final_verification/exp05_clr_vs_hellinger/run_20261207_002743/tables/zero_free_membership_stability.csv",
        existing_zero_free_profiles=root / "outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/tables/zero_free_cluster_profiles.csv",
        output_run_dir=run_dir,
        tables_dir=run_dir / "tables",
        figures_dir=run_dir / "figures",
        diagnostics_dir=run_dir / "diagnostics",
        logs_dir=run_dir / "logs",
    )


def setup_logging(log_file: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("phase02_size_zero_free")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Data Normalization & Task 1: Cohort Validation
# ---------------------------------------------------------------------------


def normalize_school_id(series: pd.Series) -> pd.Series:
    """Standardize school_id strings cleanly without losing leading zeros."""
    s = series.astype("string").str.strip()
    # Strip trailing '.0' only if float-parsed integer strings exist
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def normalize_cluster_k2(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Normalize cluster_k2 into integer {1, 2} and label {'Cluster 1', 'Cluster 2'}."""
    raw = series.astype("string").str.strip().str.lower()
    mapping = {
        "1": 1,
        "1.0": 1,
        "cluster 1": 1,
        "cluster_1": 1,
        "c1": 1,
        "2": 2,
        "2.0": 2,
        "cluster 2": 2,
        "cluster_2": 2,
        "c2": 2,
    }
    mapped = raw.map(mapping)
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unexpected values in cluster_k2: {bad_vals}")
    cluster_int = mapped.astype(int)
    cluster_label = cluster_int.map({1: "Cluster 1", 2: "Cluster 2"})
    return cluster_int, cluster_label


def normalize_bool_col(series: pd.Series, col_name: str) -> pd.Series:
    """Parse boolean metadata column across bool/int/string representations."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    raw = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "1.0": True,
        "yes": True,
        "false": False,
        "0": False,
        "0.0": False,
        "no": False,
    }
    mapped = raw.map(mapping)
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unparseable boolean values in {col_name}: {bad_vals}")
    return mapped.astype(bool)


def load_and_validate_cohort(
    paths: ProjectPaths,
    logger: logging.Logger,
    strict: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Task 1: Load raw data and authoritative assignments, perform one-to-one join
    on school_id, and validate cohort invariants without filtering.
    """
    if not paths.raw_data.exists():
        raise FileNotFoundError(f"Raw dataset not found: {paths.raw_data}")
    if not paths.assignments.exists():
        raise FileNotFoundError(f"Authoritative assignments not found: {paths.assignments}")

    logger.info("Loading raw dataset: %s", paths.raw_data)
    raw_df = pd.read_csv(paths.raw_data)
    logger.info("Raw dataset rows=%d, cols=%d", len(raw_df), len(raw_df.columns))

    logger.info("Loading authoritative assignments: %s", paths.assignments)
    assign_df = pd.read_csv(paths.assignments)
    logger.info("Assignment rows=%d, cols=%d", len(assign_df), len(assign_df.columns))

    # Required column checks
    required_raw = {"school_id", "n_test_takers", *PCT_COLS, *CNT_COLS}
    missing_raw = required_raw - set(raw_df.columns)
    if missing_raw:
        raise KeyError(f"Missing required columns in raw dataset: {sorted(missing_raw)}")

    required_assign = {"school_id", "cluster_k2"}
    missing_assign = required_assign - set(assign_df.columns)
    if missing_assign:
        raise KeyError(f"Missing required columns in assignments file: {sorted(missing_assign)}")

    raw_df = raw_df.copy()
    assign_df = assign_df.copy()

    raw_df["school_id"] = normalize_school_id(raw_df["school_id"])
    assign_df["school_id"] = normalize_school_id(assign_df["school_id"])

    raw_dups = int(raw_df["school_id"].duplicated().sum())
    assign_dups = int(assign_df["school_id"].duplicated().sum())
    if raw_dups > 0 or assign_dups > 0:
        raise ValueError(
            f"Duplicate school_id detected before join (raw_dups={raw_dups}, assign_dups={assign_dups})."
        )

    # Resolve overlapping columns cleanly before one-to-one merge
    overlap_cols = [c for c in assign_df.columns if c in raw_df.columns and c != "school_id"]
    if overlap_cols:
        logger.info("Overlapping columns between raw and assignments: %s", overlap_cols)
        assign_renamed = assign_df.rename(columns={c: f"{c}__assign" for c in overlap_cols})
    else:
        assign_renamed = assign_df

    merged = pd.merge(
        assign_renamed,
        raw_df,
        on="school_id",
        how="inner",
        validate="one_to_one",
    )

    unmatched_assign = len(assign_df) - len(merged)
    unmatched_raw = len(raw_df) - len(merged)
    logger.info(
        "One-to-one join completed: matched=%d | unmatched_in_assignments=%d | unmatched_in_raw=%d",
        len(merged),
        unmatched_assign,
        unmatched_raw,
    )

    # If n_test_takers exists in both, verify exact equality
    n_test_takers_mismatch = 0
    if "n_test_takers__assign" in merged.columns:
        n_test_takers_mismatch = int(
            (merged["n_test_takers"].astype(int) != merged["n_test_takers__assign"].astype(int)).sum()
        )
        if n_test_takers_mismatch > 0:
            logger.warning("n_test_takers mismatch between raw and assignments on %d rows.", n_test_takers_mismatch)

    # Normalize cluster labels
    merged["cluster_num"], merged["cluster_label"] = normalize_cluster_k2(merged["cluster_k2"])

    # Numeric conversions for counts and proportions
    merged["n_test_takers"] = pd.to_numeric(merged["n_test_takers"], errors="raise").astype(int)
    for c in CNT_COLS:
        merged[c] = pd.to_numeric(merged[c], errors="raise").astype(int)
    for p in PCT_COLS:
        merged[p] = pd.to_numeric(merged[p], errors="raise").astype(float)

    # Exact count-based checks
    count_sum = merged[CNT_COLS].sum(axis=1)
    count_sum_matches = count_sum == merged["n_test_takers"]
    non_negative_counts = (merged[CNT_COLS] >= 0).all(axis=1) & (merged["n_test_takers"] > 0)

    # Proportion checks
    prop_non_missing = ~merged[PCT_COLS].isna().any(axis=1)
    prop_in_bounds = ((merged[PCT_COLS] >= -1e-9) & (merged[PCT_COLS] <= 1.0 + 1e-9)).all(axis=1)
    prop_sum = merged[PCT_COLS].sum(axis=1)
    prop_sum_valid = (prop_sum - 1.0).abs() <= 1e-4

    # Cross-check raw proportions vs exact counts / n_test_takers
    recomputed_props = merged[CNT_COLS].div(merged["n_test_takers"], axis=0)
    recomputed_props.columns = PCT_COLS
    max_prop_vs_count_diff = float((merged[PCT_COLS] - recomputed_props).abs().max().max())

    # Exact zero-band & zero-free indicators from count columns
    merged["zero_band_count"] = (merged[CNT_COLS] == 0).sum(axis=1).astype(int)
    merged["computed_has_zero_band"] = merged["zero_band_count"] > 0
    merged["is_zero_free"] = merged["zero_band_count"] == 0

    # Cross-check has_zero_band metadata column if present
    has_zero_col = None
    for candidate_col in ("has_zero_band", "has_zero_band__assign"):
        if candidate_col in merged.columns:
            has_zero_col = candidate_col
            break

    if has_zero_col is not None:
        merged["metadata_has_zero_band"] = normalize_bool_col(merged[has_zero_col], has_zero_col)
        has_zero_agrees = merged["metadata_has_zero_band"] == merged["computed_has_zero_band"]
        has_zero_mismatches = int((~has_zero_agrees).sum())
    else:
        merged["metadata_has_zero_band"] = pd.NA
        has_zero_mismatches = -1
        logger.warning("Column 'has_zero_band' not found in merged data; skipped metadata comparison.")

    # Cluster counts, learner counts, and ordering check
    c1_mask = merged["cluster_num"] == 1
    c2_mask = merged["cluster_num"] == 2
    n_c1 = int(c1_mask.sum())
    n_c2 = int(c2_mask.sum())
    learners_total = int(merged["n_test_takers"].sum())
    learners_c1 = int(merged.loc[c1_mask, "n_test_takers"].sum())
    learners_c2 = int(merged.loc[c2_mask, "n_test_takers"].sum())

    c1_mean_agl = float(merged.loc[c1_mask, "school_at_grade_level_percent"].mean() * 100.0)
    c2_mean_agl = float(merged.loc[c2_mask, "school_at_grade_level_percent"].mean() * 100.0)
    n_zero_free = int(merged["is_zero_free"].sum())

    validation_rows = [
        {
            "check_id": "V01_matched_schools",
            "description": "One-to-one matched school count equals authoritative cohort",
            "expected": str(EXPECTED_TOTAL_SCHOOLS),
            "observed": str(len(merged)),
            "passed": bool(len(merged) == EXPECTED_TOTAL_SCHOOLS and unmatched_assign == 0),
        },
        {
            "check_id": "V02_total_learners",
            "description": "Total learners across matched schools equals authoritative total",
            "expected": str(EXPECTED_TOTAL_LEARNERS),
            "observed": str(learners_total),
            "passed": bool(learners_total == EXPECTED_TOTAL_LEARNERS),
        },
        {
            "check_id": "V03_cluster1_schools",
            "description": "Cluster 1 school count matches authoritative count",
            "expected": str(EXPECTED_C1_SCHOOLS),
            "observed": str(n_c1),
            "passed": bool(n_c1 == EXPECTED_C1_SCHOOLS),
        },
        {
            "check_id": "V04_cluster1_learners",
            "description": "Cluster 1 learner count matches authoritative count",
            "expected": str(EXPECTED_C1_LEARNERS),
            "observed": str(learners_c1),
            "passed": bool(learners_c1 == EXPECTED_C1_LEARNERS),
        },
        {
            "check_id": "V05_cluster2_schools",
            "description": "Cluster 2 school count matches authoritative count",
            "expected": str(EXPECTED_C2_SCHOOLS),
            "observed": str(n_c2),
            "passed": bool(n_c2 == EXPECTED_C2_SCHOOLS),
        },
        {
            "check_id": "V06_cluster2_learners",
            "description": "Cluster 2 learner count matches authoritative count",
            "expected": str(EXPECTED_C2_LEARNERS),
            "observed": str(learners_c2),
            "passed": bool(learners_c2 == EXPECTED_C2_LEARNERS),
        },
        {
            "check_id": "V07_cluster_ordering_agl",
            "description": "Cluster 1 mean At Grade Level share < Cluster 2 mean At Grade Level share",
            "expected": "Cluster 1 < Cluster 2",
            "observed": f"{c1_mean_agl:.4f}% < {c2_mean_agl:.4f}%",
            "passed": bool(c1_mean_agl < c2_mean_agl),
        },
        {
            "check_id": "V08_counts_sum_to_n_test_takers",
            "description": "All five proficiency band counts are non-negative and sum exactly to n_test_takers",
            "expected": "0 mismatches",
            "observed": f"{int((~(count_sum_matches & non_negative_counts)).sum())} mismatches",
            "passed": bool((count_sum_matches & non_negative_counts).all()),
        },
        {
            "check_id": "V09_proportions_valid_and_sum_to_1",
            "description": "All five proportions are non-missing, in [0,1], and sum to 1.0 (±1e-4)",
            "expected": "0 invalid rows",
            "observed": f"{int((~(prop_non_missing & prop_in_bounds & prop_sum_valid)).sum())} invalid rows (max |prop - cnt/n|={max_prop_vs_count_diff:.2e})",
            "passed": bool((prop_non_missing & prop_in_bounds & prop_sum_valid).all()),
        },
        {
            "check_id": "V10_has_zero_band_agreement",
            "description": "Assignment metadata has_zero_band agrees with exact count-based zero indicator",
            "expected": "0 mismatches",
            "observed": f"{has_zero_mismatches} mismatches" if has_zero_mismatches >= 0 else "column_missing",
            "passed": bool(has_zero_mismatches == 0),
        },
        {
            "check_id": "V11_zero_free_school_count",
            "description": "Zero-free school count (strictly positive in all 5 bands) matches expected 3,747",
            "expected": str(EXPECTED_ZERO_FREE_SCHOOLS),
            "observed": str(n_zero_free),
            "passed": bool(n_zero_free == EXPECTED_ZERO_FREE_SCHOOLS),
        },
    ]

    val_df = pd.DataFrame(validation_rows)
    for row in validation_rows:
        status = "PASS" if row["passed"] else "FAIL"
        logger.info("[%s] %s: expected=%s | observed=%s", status, row["check_id"], row["expected"], row["observed"])

    failed = val_df[~val_df["passed"]]
    if not failed.empty:
        msg = f"Cohort validation failed on {len(failed)} check(s): {failed['check_id'].tolist()}"
        if strict:
            raise AssertionError(msg)
        logger.warning(msg)

    summary_dict = {
        "total_schools": len(merged),
        "total_learners": learners_total,
        "cluster_1_schools": n_c1,
        "cluster_1_learners": learners_c1,
        "cluster_2_schools": n_c2,
        "cluster_2_learners": learners_c2,
        "cluster_1_mean_at_grade_level_pct": c1_mean_agl,
        "cluster_2_mean_at_grade_level_pct": c2_mean_agl,
        "zero_free_schools": n_zero_free,
        "zero_containing_schools": int((~merged["is_zero_free"]).sum()),
        "has_zero_band_mismatches": has_zero_mismatches,
        "n_test_takers_mismatches": n_test_takers_mismatch,
        "max_proportion_vs_count_ratio_diff": max_prop_vs_count_diff,
        "all_checks_passed": bool(failed.empty),
    }

    return merged, val_df, summary_dict


# ---------------------------------------------------------------------------
# Task 2: Reuse Established School-Size Quartile Boundaries
# ---------------------------------------------------------------------------


def assign_established_quartiles(
    df: pd.DataFrame,
    paths: ProjectPaths,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Task 2: Apply exact Experiment 04 school-size quartile cutpoints:
    Q1: [12, 36], Q2: (36, 63], Q3: (63, 128], Q4: (128, 2333].
    Do NOT recalculate quantiles independently.
    """
    cutpoints_file_exists = paths.exp04_cutpoints.exists()
    cutpoints_raw_records: list[dict[str, Any]] = []
    if cutpoints_file_exists:
        logger.info("Reading reference Experiment 04 cutpoints table: %s", paths.exp04_cutpoints)
        cp_df = pd.read_csv(paths.exp04_cutpoints)
        cutpoints_raw_records = cp_df.to_dict(orient="records")
        logger.info("Loaded cutpoints rows=%d, cols=%s", len(cp_df), list(cp_df.columns))
    else:
        logger.warning(
            "Reference cutpoints CSV not found at %s; applying authoritative hardcoded cutpoints directly.",
            paths.exp04_cutpoints,
        )

    df = df.copy()
    n = df["n_test_takers"]

    conditions = [
        (n >= 12) & (n <= 36),
        (n > 36) & (n <= 63),
        (n > 63) & (n <= 128),
        (n > 128) & (n <= 2333),
    ]
    q_codes = [spec["quartile"] for spec in QUARTILE_SPECS]
    q_labels = [spec["label"] for spec in QUARTILE_SPECS]

    df["size_quartile"] = np.select(conditions, q_codes, default="OUT_OF_RANGE")
    df["size_quartile_label"] = np.select(conditions, q_labels, default="OUT_OF_RANGE")

    out_of_range = int((df["size_quartile"] == "OUT_OF_RANGE").sum())
    if out_of_range > 0:
        bad_vals = df.loc[df["size_quartile"] == "OUT_OF_RANGE", "n_test_takers"].tolist()
        raise ValueError(
            f"{out_of_range} schools fall outside authoritative quartile bounds [12, 2333]: {bad_vals[:10]}"
        )

    q_rows: list[dict[str, Any]] = []
    for spec in QUARTILE_SPECS:
        q = spec["quartile"]
        sub = df[df["size_quartile"] == q]
        c1_sub = sub[sub["cluster_num"] == 1]
        c2_sub = sub[sub["cluster_num"] == 2]
        q_rows.append(
            {
                "quartile": q,
                "quartile_label": spec["label"],
                "interval_notation": spec["interval_notation"],
                "lower_inclusive": spec["lower_inclusive"],
                "upper_inclusive": spec["upper_inclusive"],
                "observed_min_n": int(sub["n_test_takers"].min()),
                "observed_max_n": int(sub["n_test_takers"].max()),
                "total_schools": int(len(sub)),
                "share_of_cohort_schools_pct": float(len(sub) / len(df) * 100.0),
                "total_learners": int(sub["n_test_takers"].sum()),
                "share_of_cohort_learners_pct": float(sub["n_test_takers"].sum() / df["n_test_takers"].sum() * 100.0),
                "cluster_1_schools": int(len(c1_sub)),
                "cluster_1_within_quartile_pct": float(len(c1_sub) / len(sub) * 100.0),
                "cluster_1_learners": int(c1_sub["n_test_takers"].sum()),
                "cluster_2_schools": int(len(c2_sub)),
                "cluster_2_within_quartile_pct": float(len(c2_sub) / len(sub) * 100.0),
                "cluster_2_learners": int(c2_sub["n_test_takers"].sum()),
                "zero_free_schools": int(sub["is_zero_free"].sum()),
                "zero_free_prevalence_pct": float(sub["is_zero_free"].mean() * 100.0),
                "any_zero_schools": int(sub["computed_has_zero_band"].sum()),
                "any_zero_prevalence_pct": float(sub["computed_has_zero_band"].mean() * 100.0),
            }
        )

    q_val_df = pd.DataFrame(q_rows)
    logger.info(
        "Quartile assignment validated across all %d schools: %s",
        len(df),
        {r["quartile"]: r["total_schools"] for r in q_rows},
    )

    meta = {
        "cutpoints_file_path": str(paths.exp04_cutpoints),
        "cutpoints_file_found": cutpoints_file_exists,
        "cutpoints_file_records": cutpoints_raw_records,
        "applied_boundaries": QUARTILE_SPECS,
        "out_of_range_school_count": out_of_range,
    }
    return df, q_val_df, meta


# ---------------------------------------------------------------------------
# Statistical Helpers & Tasks 3, 4, 5
# ---------------------------------------------------------------------------


def compute_cliffs_delta(x1: np.ndarray, x2: np.ndarray) -> float:
    """
    Compute Cliff's delta in [-1, 1]: P(X1 > X2) - P(X1 < X2).
    Uses exact mid-ranks so tied zeros are handled without bias.
    """
    n1 = len(x1)
    n2 = len(x2)
    if n1 == 0 or n2 == 0:
        return float("nan")
    combined = np.concatenate([x1, x2])
    ranks = rankdata(combined, method="average")
    u1 = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
    return float((2.0 * u1) / (n1 * n2) - 1.0)


def compute_hedges_g(x1: np.ndarray, x2: np.ndarray) -> float:
    """Compute bias-corrected standardized mean difference (Hedges' g)."""
    n1 = len(x1)
    n2 = len(x2)
    if n1 < 2 or n2 < 2:
        return float("nan")
    s1_sq = float(np.var(x1, ddof=1))
    s2_sq = float(np.var(x2, ddof=1))
    denom_df = n1 + n2 - 2
    pooled_var = ((n1 - 1) * s1_sq + (n2 - 1) * s2_sq) / denom_df
    if pooled_var <= 0.0:
        return 0.0
    d = float((np.mean(x1) - np.mean(x2)) / np.sqrt(pooled_var))
    correction = 1.0 - (3.0 / (4.0 * (n1 + n2) - 9.0))
    return float(d * correction)


def compute_hellinger_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Compute Hellinger distance in [0, 1] between two probability vectors."""
    p1_clip = np.clip(p1, 0.0, 1.0)
    p2_clip = np.clip(p2, 0.0, 1.0)
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p1_clip) - np.sqrt(p2_clip)) ** 2)))


def summarize_stratum_profiles(
    sub_df: pd.DataFrame,
    stratum_name: str,
    stratum_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute school-weighted profiles, learner-weighted profiles, zero prevalence,
    and Cluster 1 vs Cluster 2 contrasts for a single stratum.
    """
    school_rows: list[dict[str, Any]] = []
    learner_rows: list[dict[str, Any]] = []
    zero_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []

    stratum_schools = len(sub_df)
    stratum_learners = int(sub_df["n_test_takers"].sum())

    for cluster_num, cluster_label in [(1, "Cluster 1"), (2, "Cluster 2")]:
        c_df = sub_df[sub_df["cluster_num"] == cluster_num]
        n_schools = len(c_df)
        total_learners = int(c_df["n_test_takers"].sum())
        any_zero_count = int(c_df["computed_has_zero_band"].sum())
        zero_free_count = int(c_df["is_zero_free"].sum())

        for band_idx, band in enumerate(BAND_SPECS, start=1):
            pct_vals = c_df[band["pct_col"]].to_numpy(dtype=float) * 100.0
            cnt_vals = c_df[band["cnt_col"]].to_numpy(dtype=int)

            mean_pct = float(np.mean(pct_vals)) if n_schools > 0 else float("nan")
            median_pct = float(np.median(pct_vals)) if n_schools > 0 else float("nan")
            sd_pct = float(np.std(pct_vals, ddof=1)) if n_schools > 1 else float("nan")
            q25_pct = float(np.percentile(pct_vals, 25)) if n_schools > 0 else float("nan")
            q75_pct = float(np.percentile(pct_vals, 75)) if n_schools > 0 else float("nan")
            iqr_pct = float(q75_pct - q25_pct) if n_schools > 0 else float("nan")

            zero_count = int((cnt_vals == 0).sum())
            zero_prev_pct = float(zero_count / n_schools * 100.0) if n_schools > 0 else float("nan")

            band_learners = int(cnt_vals.sum())
            lw_pct = float(band_learners / total_learners * 100.0) if total_learners > 0 else float("nan")

            school_rows.append(
                {
                    "stratum": stratum_name,
                    "stratum_type": stratum_type,
                    "cluster_num": cluster_num,
                    "cluster_label": cluster_label,
                    "band_order": band_idx,
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "n_schools": n_schools,
                    "stratum_n_schools": stratum_schools,
                    "within_stratum_school_share_pct": float(n_schools / stratum_schools * 100.0),
                    "mean_pct": mean_pct,
                    "median_pct": median_pct,
                    "sd_pct": sd_pct,
                    "q25_pct": q25_pct,
                    "q75_pct": q75_pct,
                    "iqr_pct": iqr_pct,
                    "zero_school_count": zero_count,
                    "zero_prevalence_pct": zero_prev_pct,
                    "band_learners": band_learners,
                    "total_learners": total_learners,
                    "learner_weighted_pct": lw_pct,
                    "mean_n_test_takers": float(c_df["n_test_takers"].mean()),
                    "median_n_test_takers": float(c_df["n_test_takers"].median()),
                }
            )

            learner_rows.append(
                {
                    "stratum": stratum_name,
                    "stratum_type": stratum_type,
                    "cluster_num": cluster_num,
                    "cluster_label": cluster_label,
                    "band_order": band_idx,
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "n_schools": n_schools,
                    "band_learners": band_learners,
                    "cluster_total_learners": total_learners,
                    "stratum_total_learners": stratum_learners,
                    "within_stratum_learner_share_pct": float(total_learners / stratum_learners * 100.0),
                    "learner_weighted_pct": lw_pct,
                    "school_weighted_mean_pct": mean_pct,
                    "lw_minus_sw_mean_diff_pp": float(lw_pct - mean_pct),
                }
            )

            zero_rows.append(
                {
                    "stratum": stratum_name,
                    "stratum_type": stratum_type,
                    "cluster_num": cluster_num,
                    "cluster_label": cluster_label,
                    "band_order": band_idx,
                    "band_key": band["key"],
                    "band_label": band["label"],
                    "n_schools": n_schools,
                    "band_zero_school_count": zero_count,
                    "band_zero_prevalence_pct": zero_prev_pct,
                    "any_zero_school_count": any_zero_count,
                    "any_zero_prevalence_pct": float(any_zero_count / n_schools * 100.0),
                    "zero_free_school_count": zero_free_count,
                    "zero_free_prevalence_pct": float(zero_free_count / n_schools * 100.0),
                }
            )

    school_df = pd.DataFrame(school_rows)
    learner_df = pd.DataFrame(learner_rows)
    zero_df = pd.DataFrame(zero_rows)

    # Cluster 1 vs Cluster 2 direct contrasts per band
    c1_df = sub_df[sub_df["cluster_num"] == 1]
    c2_df = sub_df[sub_df["cluster_num"] == 2]

    c1_mean_vec = np.array([c1_df[b["pct_col"]].mean() for b in BAND_SPECS], dtype=float)
    c2_mean_vec = np.array([c2_df[b["pct_col"]].mean() for b in BAND_SPECS], dtype=float)
    hellinger_dist_means = compute_hellinger_distance(c1_mean_vec, c2_mean_vec)
    l1_dist_means_pp = float(np.sum(np.abs(c1_mean_vec - c2_mean_vec)) * 100.0)
    l2_dist_means_pp = float(np.sqrt(np.sum(((c1_mean_vec - c2_mean_vec) * 100.0) ** 2)))

    c1_lw_vec = np.array([c1_df[b["cnt_col"]].sum() / c1_df["n_test_takers"].sum() for b in BAND_SPECS], dtype=float)
    c2_lw_vec = np.array([c2_df[b["cnt_col"]].sum() / c2_df["n_test_takers"].sum() for b in BAND_SPECS], dtype=float)
    hellinger_dist_lw = compute_hellinger_distance(c1_lw_vec, c2_lw_vec)

    for band_idx, band in enumerate(BAND_SPECS, start=1):
        x1 = c1_df[band["pct_col"]].to_numpy(dtype=float) * 100.0
        x2 = c2_df[band["pct_col"]].to_numpy(dtype=float) * 100.0

        c1_mean = float(np.mean(x1))
        c2_mean = float(np.mean(x2))
        mean_diff = c1_mean - c2_mean

        c1_med = float(np.median(x1))
        c2_med = float(np.median(x2))
        med_diff = c1_med - c2_med

        c1_lw = float(c1_df[band["cnt_col"]].sum() / c1_df["n_test_takers"].sum() * 100.0)
        c2_lw = float(c2_df[band["cnt_col"]].sum() / c2_df["n_test_takers"].sum() * 100.0)
        lw_diff = c1_lw - c2_lw

        hedges_g = compute_hedges_g(x1, x2)
        cliffs_d = compute_cliffs_delta(x1, x2)

        if mean_diff > 1e-9:
            direction = "C1 > C2"
            sign = 1
        elif mean_diff < -1e-9:
            direction = "C1 < C2"
            sign = -1
        else:
            direction = "C1 = C2"
            sign = 0

        if med_diff > 1e-9:
            med_direction = "C1 > C2"
        elif med_diff < -1e-9:
            med_direction = "C1 < C2"
        else:
            med_direction = "C1 = C2"

        contrast_rows.append(
            {
                "stratum": stratum_name,
                "stratum_type": stratum_type,
                "band_order": band_idx,
                "band_key": band["key"],
                "band_label": band["label"],
                "c1_n_schools": int(len(c1_df)),
                "c2_n_schools": int(len(c2_df)),
                "c1_learners": int(c1_df["n_test_takers"].sum()),
                "c2_learners": int(c2_df["n_test_takers"].sum()),
                "c1_mean_pct": c1_mean,
                "c2_mean_pct": c2_mean,
                "mean_diff_c1_minus_c2_pp": mean_diff,
                "abs_mean_diff_pp": abs(mean_diff),
                "mean_direction": direction,
                "mean_direction_sign": sign,
                "c1_median_pct": c1_med,
                "c2_median_pct": c2_med,
                "median_diff_c1_minus_c2_pp": med_diff,
                "abs_median_diff_pp": abs(med_diff),
                "median_direction": med_direction,
                "c1_learner_weighted_pct": c1_lw,
                "c2_learner_weighted_pct": c2_lw,
                "lw_diff_c1_minus_c2_pp": lw_diff,
                "hedges_g": hedges_g,
                "cliffs_delta": cliffs_d,
                "profile_hellinger_dist_means": hellinger_dist_means,
                "profile_hellinger_dist_lw": hellinger_dist_lw,
                "profile_l1_dist_means_pp": l1_dist_means_pp,
                "profile_l2_dist_means_pp": l2_dist_means_pp,
            }
        )

    contrast_df = pd.DataFrame(contrast_rows)
    return school_df, learner_df, zero_df, contrast_df


def build_full_vs_zero_free_comparison(
    full_profiles: pd.DataFrame,
    zf_profiles: pd.DataFrame,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Task 4: Compare zero-free profiles against corresponding full-cohort profiles
    within each cluster, plus document sample-size selection shift.
    """
    full_sub = full_profiles[full_profiles["stratum"] == "Full Cohort"].copy()
    merged = pd.merge(
        full_sub,
        zf_profiles,
        on=["cluster_num", "cluster_label", "band_order", "band_key", "band_label"],
        suffixes=("_full", "_zero_free"),
    )

    # Compute cluster-level school size stats for full, zero-free, and zero-containing
    size_stats: dict[int, dict[str, float]] = {}
    for c_num in (1, 2):
        c_all = df[df["cluster_num"] == c_num]
        c_zf = c_all[c_all["is_zero_free"]]
        c_zc = c_all[~c_all["is_zero_free"]]
        size_stats[c_num] = {
            "full_mean_n": float(c_all["n_test_takers"].mean()),
            "full_median_n": float(c_all["n_test_takers"].median()),
            "zf_mean_n": float(c_zf["n_test_takers"].mean()),
            "zf_median_n": float(c_zf["n_test_takers"].median()),
            "zc_mean_n": float(c_zc["n_test_takers"].mean()) if len(c_zc) > 0 else float("nan"),
            "zc_median_n": float(c_zc["n_test_takers"].median()) if len(c_zc) > 0 else float("nan"),
            "zf_retention_schools_pct": float(len(c_zf) / len(c_all) * 100.0),
            "zf_retention_learners_pct": float(c_zf["n_test_takers"].sum() / c_all["n_test_takers"].sum() * 100.0),
        }

    rows: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        c_num = int(r["cluster_num"])
        st = size_stats[c_num]
        rows.append(
            {
                "cluster_num": c_num,
                "cluster_label": r["cluster_label"],
                "band_order": int(r["band_order"]),
                "band_key": r["band_key"],
                "band_label": r["band_label"],
                "full_n_schools": int(r["n_schools_full"]),
                "zero_free_n_schools": int(r["n_schools_zero_free"]),
                "zero_free_school_retention_pct": st["zf_retention_schools_pct"],
                "full_total_learners": int(r["total_learners_full"]),
                "zero_free_total_learners": int(r["total_learners_zero_free"]),
                "zero_free_learner_retention_pct": st["zf_retention_learners_pct"],
                "full_mean_pct": float(r["mean_pct_full"]),
                "zero_free_mean_pct": float(r["mean_pct_zero_free"]),
                "mean_shift_zf_minus_full_pp": float(r["mean_pct_zero_free"] - r["mean_pct_full"]),
                "full_median_pct": float(r["median_pct_full"]),
                "zero_free_median_pct": float(r["median_pct_zero_free"]),
                "median_shift_zf_minus_full_pp": float(r["median_pct_zero_free"] - r["median_pct_full"]),
                "full_sd_pct": float(r["sd_pct_full"]),
                "zero_free_sd_pct": float(r["sd_pct_zero_free"]),
                "full_iqr_pct": float(r["iqr_pct_full"]),
                "zero_free_iqr_pct": float(r["iqr_pct_zero_free"]),
                "full_learner_weighted_pct": float(r["learner_weighted_pct_full"]),
                "zero_free_learner_weighted_pct": float(r["learner_weighted_pct_zero_free"]),
                "lw_shift_zf_minus_full_pp": float(r["learner_weighted_pct_zero_free"] - r["learner_weighted_pct_full"]),
                "full_cluster_mean_school_size": st["full_mean_n"],
                "zero_free_cluster_mean_school_size": st["zf_mean_n"],
                "zero_containing_cluster_mean_school_size": st["zc_mean_n"],
                "full_cluster_median_school_size": st["full_median_n"],
                "zero_free_cluster_median_school_size": st["zf_median_n"],
                "zero_containing_cluster_median_school_size": st["zc_median_n"],
            }
        )

    return pd.DataFrame(rows)


def build_directional_consistency_table(all_contrasts: pd.DataFrame) -> pd.DataFrame:
    """
    Task 5: Build a wide & long directional consistency summary across all 6 strata:
    Full Cohort, Q1, Q2, Q3, Q4, and Zero-Free Cohort.
    """
    rows: list[dict[str, Any]] = []
    for band_idx, band in enumerate(BAND_SPECS, start=1):
        b_df = all_contrasts[all_contrasts["band_key"] == band["key"]].copy()
        b_df["stratum_rank"] = b_df["stratum"].map({s: i for i, s in enumerate(STRATUM_ORDER)})
        b_df = b_df.sort_values("stratum_rank")

        signs = b_df["mean_direction_sign"].tolist()
        med_dirs = b_df["median_direction"].tolist()
        all_same_mean_sign = len(set(signs)) == 1 and signs[0] != 0
        all_same_med_dir = len(set(med_dirs)) == 1 and med_dirs[0] != "C1 = C2"

        full_row = b_df[b_df["stratum"] == "Full Cohort"].iloc[0]
        row: dict[str, Any] = {
            "band_order": band_idx,
            "band_key": band["key"],
            "band_label": band["label"],
            "full_cohort_direction": full_row["mean_direction"],
            "consistent_mean_direction_all_6_strata": bool(all_same_mean_sign),
            "consistent_median_direction_all_6_strata": bool(all_same_med_dir),
            "min_abs_mean_diff_pp": float(b_df["abs_mean_diff_pp"].min()),
            "max_abs_mean_diff_pp": float(b_df["abs_mean_diff_pp"].max()),
            "min_cliffs_delta": float(b_df["cliffs_delta"].min()),
            "max_cliffs_delta": float(b_df["cliffs_delta"].max()),
        }

        for _, sr in b_df.iterrows():
            tag = (
                sr["stratum"]
                .lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("–", "_")
                .replace("-", "_")
            )
            row[f"{tag}_mean_diff_pp"] = float(sr["mean_diff_c1_minus_c2_pp"])
            row[f"{tag}_median_diff_pp"] = float(sr["median_diff_c1_minus_c2_pp"])
            row[f"{tag}_lw_diff_pp"] = float(sr["lw_diff_c1_minus_c2_pp"])
            row[f"{tag}_cliffs_delta"] = float(sr["cliffs_delta"])
            row[f"{tag}_hedges_g"] = float(sr["hedges_g"])
            row[f"{tag}_direction"] = sr["mean_direction"]

        rows.append(row)

    return pd.DataFrame(rows)


def crosscheck_existing_outputs(
    paths: ProjectPaths,
    q_val_df: pd.DataFrame,
    zf_profiles_df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Non-blocking diagnostic cross-check comparing computed quartile & zero-free
    numbers against existing reference tables if present on disk.
    """
    checks: list[dict[str, Any]] = []
    ref_files = [
        ("exp04_cutpoints", paths.exp04_cutpoints),
        ("exp04_zero_by_size", paths.exp04_zero_by_size),
        ("exp04_zero_by_cluster_size", paths.exp04_zero_by_cluster_size),
        ("exp05_cohort_comp", paths.exp05_cohort_comp),
        ("exp05_stability", paths.exp05_stability),
        ("existing_zero_free_profiles", paths.existing_zero_free_profiles),
    ]

    for name, fpath in ref_files:
        exists = fpath.exists()
        if not exists:
            checks.append(
                {
                    "reference_name": name,
                    "path": str(fpath),
                    "exists": False,
                    "rows": 0,
                    "columns": "",
                    "note": "Reference file not present at expected path; skipped.",
                }
            )
            continue

        ref_df = pd.read_csv(fpath)
        note = "Loaded successfully."
        if name == "existing_zero_free_profiles":
            # Check total school counts if cluster/n_schools columns exist
            for cand in ("n_schools", "school_count", "count"):
                if cand in ref_df.columns:
                    vals = sorted(ref_df[cand].dropna().unique().tolist())
                    note = f"Loaded successfully; {cand} unique values={vals}"
                    break
        elif name == "exp04_zero_by_size":
            for cand in ("n_schools", "total_schools", "count"):
                if cand in ref_df.columns:
                    vals = ref_df[cand].dropna().tolist()
                    note = f"Loaded successfully; {cand}={vals} vs computed={q_val_df['total_schools'].tolist()}"
                    break

        checks.append(
            {
                "reference_name": name,
                "path": str(fpath),
                "exists": True,
                "rows": int(len(ref_df)),
                "columns": ";".join(ref_df.columns.astype(str)),
                "note": note,
            }
        )
        logger.info("Cross-checked reference [%s]: %s", name, note)

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# Task 6: Visualizations
# ---------------------------------------------------------------------------


def configure_plot_style() -> None:
    """Set consistent publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig01_profiles_by_quartile(
    quartile_profiles: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Five-band cluster profiles by school-size quartile (2x2 grid)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharey=True)
    axes_flat = axes.flatten()
    x = np.arange(len(BAND_SPECS))
    width = 0.37

    for idx, spec in enumerate(QUARTILE_SPECS):
        ax = axes_flat[idx]
        q_label = spec["label"]
        sub = quartile_profiles[quartile_profiles["stratum"] == q_label].sort_values("band_order")

        c1 = sub[sub["cluster_num"] == 1].sort_values("band_order")
        c2 = sub[sub["cluster_num"] == 2].sort_values("band_order")

        n1 = int(c1["n_schools"].iloc[0])
        n2 = int(c2["n_schools"].iloc[0])
        l1 = int(c1["total_learners"].iloc[0])
        l2 = int(c2["total_learners"].iloc[0])

        y1 = c1["mean_pct"].to_numpy()
        y2 = c2["mean_pct"].to_numpy()
        # Show IQR whiskers around median or SD bars around mean; use SD capped at [0, 100]
        sd1 = c1["sd_pct"].to_numpy()
        sd2 = c2["sd_pct"].to_numpy()
        err1 = np.vstack([np.minimum(y1, sd1), np.minimum(100.0 - y1, sd1)])
        err2 = np.vstack([np.minimum(y2, sd2), np.minimum(100.0 - y2, sd2)])

        bars1 = ax.bar(
            x - width / 2,
            y1,
            width,
            label=f"Cluster 1 (n={n1:,} schools; {l1:,} learners)" if idx == 0 else f"Cluster 1 (n={n1:,})",
            color=PALETTE["Cluster 1"],
            alpha=0.9,
            edgecolor="white",
        )
        bars2 = ax.bar(
            x + width / 2,
            y2,
            width,
            label=f"Cluster 2 (n={n2:,} schools; {l2:,} learners)" if idx == 0 else f"Cluster 2 (n={n2:,})",
            color=PALETTE["Cluster 2"],
            alpha=0.9,
            edgecolor="white",
        )

        ax.errorbar(
            x - width / 2,
            y1,
            yerr=err1,
            fmt="none",
            ecolor="#4A2000",
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.75,
        )
        ax.errorbar(
            x + width / 2,
            y2,
            yerr=err2,
            fmt="none",
            ecolor="#002B45",
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.75,
        )

        for b, val in zip(bars1, y1):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#7A3200",
                fontweight="bold",
            )
        for b, val in zip(bars2, y2):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#003E63",
                fontweight="bold",
            )

        ax.set_title(
            f"{q_label}  |  C1: n={n1:,} ({l1:,} learners)  vs.  C2: n={n2:,} ({l2:,} learners)",
            fontsize=10.2,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([b["short_label"] for b in BAND_SPECS])
        ax.set_ylim(0, 78)
        if idx % 2 == 0:
            ax.set_ylabel("School-Weighted Mean Share (%) ± 1 SD")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["Cluster 1"], alpha=0.9),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["Cluster 2"], alpha=0.9),
    ]
    fig.legend(
        handles,
        [
            "Cluster 1 (Lower At Grade Level Profile)",
            "Cluster 2 (Higher At Grade Level Profile)",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
    )
    fig.suptitle(
        "Five-Band Literacy Composition by School-Size Quartile (School-Weighted Mean %, N = 5,841)",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Quartile cutpoints reused from Experiment 04: Q1 [12,36], Q2 (36,63], Q3 (63,128], Q4 (128,2333]. Error bars show ±1 SD (clipped to [0, 100]%).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.91])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_zero_free_vs_full(
    full_profiles: pd.DataFrame,
    zf_profiles: pd.DataFrame,
    all_contrasts: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Zero-free vs. full-cohort cluster profiles and contrast comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    x = np.arange(len(BAND_SPECS))
    width = 0.36

    full_sub = full_profiles[full_profiles["stratum"] == "Full Cohort"]

    # Panel A & B: Cluster 1 and Cluster 2 (Full vs Zero-Free)
    for idx, (c_num, c_label, c_color) in enumerate(
        [(1, "Cluster 1", PALETTE["Cluster 1"]), (2, "Cluster 2", PALETTE["Cluster 2"])]
    ):
        ax = axes[idx]
        f_c = full_sub[full_sub["cluster_num"] == c_num].sort_values("band_order")
        z_c = zf_profiles[zf_profiles["cluster_num"] == c_num].sort_values("band_order")

        n_full = int(f_c["n_schools"].iloc[0])
        n_zf = int(z_c["n_schools"].iloc[0])

        y_full = f_c["mean_pct"].to_numpy()
        y_zf = z_c["mean_pct"].to_numpy()

        b1 = ax.bar(
            x - width / 2,
            y_full,
            width,
            label=f"Full Cohort (n={n_full:,})",
            color="#5C6670",
            alpha=0.88,
        )
        b2 = ax.bar(
            x + width / 2,
            y_zf,
            width,
            label=f"Zero-Free Subset (n={n_zf:,})",
            color=c_color,
            alpha=0.92,
        )

        for bar, val in zip(b1, y_full):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#333333",
            )
        for bar, val in zip(b2, y_zf):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=c_color,
                fontweight="bold",
            )

        ax.set_title(f"{c_label}: Full (n={n_full:,}) vs. Zero-Free (n={n_zf:,})")
        ax.set_xticks(x)
        ax.set_xticklabels([b["short_label"] for b in BAND_SPECS])
        ax.set_ylim(0, 62)
        if idx == 0:
            ax.set_ylabel("School-Weighted Mean Share (%)")
        ax.legend(loc="upper right", frameon=True)

    # Panel C: Cluster 1 - Cluster 2 Mean Difference (pp) in Full vs Zero-Free
    ax_c = axes[2]
    c_full = all_contrasts[all_contrasts["stratum"] == "Full Cohort"].sort_values("band_order")
    c_zf = all_contrasts[all_contrasts["stratum"] == "Zero-Free Cohort"].sort_values("band_order")

    diff_full = c_full["mean_diff_c1_minus_c2_pp"].to_numpy()
    diff_zf = c_zf["mean_diff_c1_minus_c2_pp"].to_numpy()

    b_df = ax_c.bar(
        x - width / 2,
        diff_full,
        width,
        label=f"Full Cohort (N={int(c_full['c1_n_schools'].iloc[0] + c_full['c2_n_schools'].iloc[0]):,})",
        color="#5C6670",
        alpha=0.88,
    )
    b_dz = ax_c.bar(
        x + width / 2,
        diff_zf,
        width,
        label=f"Zero-Free Subset (N={int(c_zf['c1_n_schools'].iloc[0] + c_zf['c2_n_schools'].iloc[0]):,})",
        color=PALETTE["ZeroFree"],
        alpha=0.92,
    )
    ax_c.axhline(0, color="black", linewidth=1.0)

    for bar, val in zip(b_df, diff_full):
        offset = 0.8 if val >= 0 else -1.8
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:+.1f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=7.8,
            color="#333333",
        )
    for bar, val in zip(b_dz, diff_zf):
        offset = 0.8 if val >= 0 else -1.8
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:+.1f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=7.8,
            color="#005A40",
            fontweight="bold",
        )

    ymin = min(float(diff_full.min()), float(diff_zf.min())) - 6.0
    ymax = max(float(diff_full.max()), float(diff_zf.max())) + 6.0
    ax_c.set_ylim(ymin, ymax)
    ax_c.set_title("Cluster Contrast (C1 − C2, pp)")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([b["short_label"] for b in BAND_SPECS])
    ax_c.set_ylabel("Mean Difference: Cluster 1 − Cluster 2 (pp)")
    ax_c.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Sensitivity to Zero-Containing Schools: Full Cohort (N = 5,841) vs. Zero-Free Subset (N = 3,747)",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Caution: The zero-free cohort (N=3,747) is selected toward larger schools because small schools more frequently exhibit structural/sampling zeros.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig03_cluster_sizes_by_quartile(
    q_val_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Cluster school counts, learner counts, and within-quartile shares across Q1–Q4."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x = np.arange(len(q_val_df))
    labels = q_val_df["quartile_label"].tolist()

    # Panel A: School counts & within-quartile %
    ax1 = axes[0]
    c1_s = q_val_df["cluster_1_schools"].to_numpy()
    c2_s = q_val_df["cluster_2_schools"].to_numpy()
    tot_s = q_val_df["total_schools"].to_numpy()

    b1 = ax1.bar(x, c1_s, width=0.55, label="Cluster 1", color=PALETTE["Cluster 1"], alpha=0.92)
    b2 = ax1.bar(x, c2_s, width=0.55, bottom=c1_s, label="Cluster 2", color=PALETTE["Cluster 2"], alpha=0.92)

    for i in range(len(x)):
        p1 = c1_s[i] / tot_s[i] * 100.0
        p2 = c2_s[i] / tot_s[i] * 100.0
        ax1.text(
            x[i],
            c1_s[i] / 2.0,
            f"n={c1_s[i]:,}\n({p1:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
        ax1.text(
            x[i],
            c1_s[i] + c2_s[i] / 2.0,
            f"n={c2_s[i]:,}\n({p2:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
        ax1.text(
            x[i],
            tot_s[i] + 25,
            f"Total={tot_s[i]:,}",
            ha="center",
            va="bottom",
            color="#222222",
            fontsize=8.5,
            fontweight="bold",
        )

    ax1.set_title("A. School Counts & Within-Quartile Shares (N = 5,841)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Number of Schools")
    ax1.set_ylim(0, max(tot_s) * 1.15)
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Learner counts & within-quartile %
    ax2 = axes[1]
    c1_l = q_val_df["cluster_1_learners"].to_numpy()
    c2_l = q_val_df["cluster_2_learners"].to_numpy()
    tot_l = q_val_df["total_learners"].to_numpy()

    ax2.bar(x, c1_l / 1000.0, width=0.55, label="Cluster 1", color=PALETTE["Cluster 1"], alpha=0.92)
    ax2.bar(x, c2_l / 1000.0, width=0.55, bottom=c1_l / 1000.0, label="Cluster 2", color=PALETTE["Cluster 2"], alpha=0.92)

    for i in range(len(x)):
        p1 = c1_l[i] / tot_l[i] * 100.0
        p2 = c2_l[i] / tot_l[i] * 100.0
        ax2.text(
            x[i],
            (c1_l[i] / 1000.0) / 2.0,
            f"{c1_l[i]:,}\n({p1:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.0,
        )
        ax2.text(
            x[i],
            (c1_l[i] + c2_l[i] / 2.0) / 1000.0,
            f"{c2_l[i]:,}\n({p2:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.0,
        )
        ax2.text(
            x[i],
            (tot_l[i] / 1000.0) + 8.0,
            f"Total={tot_l[i]:,}",
            ha="center",
            va="bottom",
            color="#222222",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.set_title("B. Learner Counts & Within-Quartile Shares (N = 645,545)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Total Learners (Thousands)")
    ax2.set_ylim(0, max(tot_l / 1000.0) * 1.15)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Cluster Representation Across School-Size Quartiles (Exp 04 Reference: Cramér's V = 0.051)", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig04_zero_prevalence(
    zero_prev_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Component-specific zero prevalence (%) by school-size quartile and cluster."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), sharey=True)
    axes_flat = axes.flatten()
    x = np.arange(len(BAND_SPECS) + 1)  # 5 bands + Any-Zero summary bar
    width = 0.37

    x_labels = [b["short_label"] for b in BAND_SPECS] + ["Any Band\nZero"]

    for idx, spec in enumerate(QUARTILE_SPECS):
        ax = axes_flat[idx]
        q_label = spec["label"]
        sub = zero_prev_df[zero_prev_df["stratum"] == q_label]

        c1 = sub[sub["cluster_num"] == 1].sort_values("band_order")
        c2 = sub[sub["cluster_num"] == 2].sort_values("band_order")

        n1 = int(c1["n_schools"].iloc[0])
        n2 = int(c2["n_schools"].iloc[0])

        y1 = np.append(c1["band_zero_prevalence_pct"].to_numpy(), float(c1["any_zero_prevalence_pct"].iloc[0]))
        y2 = np.append(c2["band_zero_prevalence_pct"].to_numpy(), float(c2["any_zero_prevalence_pct"].iloc[0]))

        b1 = ax.bar(x - width / 2, y1, width, color=PALETTE["Cluster 1"], alpha=0.9, label=f"Cluster 1 (n={n1:,})")
        b2 = ax.bar(x + width / 2, y2, width, color=PALETTE["Cluster 2"], alpha=0.9, label=f"Cluster 2 (n={n2:,})")

        ax.axvline(len(BAND_SPECS) - 0.5, color="#888888", linestyle=":", linewidth=1.1)

        for bar, val in zip(b1, y1):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#7A3200",
                fontweight="bold",
            )
        for bar, val in zip(b2, y2):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#003E63",
                fontweight="bold",
            )

        ax.set_title(f"{q_label}  |  C1 (n={n1:,}) vs. C2 (n={n2:,})")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, 88)
        if idx % 2 == 0:
            ax.set_ylabel("Schools with Zero Learners in Band (%)")
        ax.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Component-Specific & Any-Band Zero Prevalence (%) by School-Size Quartile and Cluster",
        y=0.985,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Bars left of the dotted line show zero prevalence for each individual band; the rightmost bar shows overall any-zero prevalence.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig05_directional_consistency_heatmap(
    all_contrasts: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Figure 5: Directional consistency heatmap showing signed percentage-point
    cluster differences (Cluster 1 - Cluster 2) and Cliff's delta across all 6 strata.
    """
    df_plot = all_contrasts.copy()
    df_plot["stratum_rank"] = df_plot["stratum"].map({s: i for i, s in enumerate(STRATUM_ORDER)})
    df_plot = df_plot.sort_values(["stratum_rank", "band_order"])

    pivot_diff = df_plot.pivot(
        index="stratum",
        columns="band_label",
        values="mean_diff_c1_minus_c2_pp",
    ).loc[STRATUM_ORDER, BAND_LABELS]

    pivot_delta = df_plot.pivot(
        index="stratum",
        columns="band_label",
        values="cliffs_delta",
    ).loc[STRATUM_ORDER, BAND_LABELS]

    # Build informative y-axis labels with sample sizes
    y_tick_labels: list[str] = []
    for s in STRATUM_ORDER:
        sr = df_plot[df_plot["stratum"] == s].iloc[0]
        n_tot = int(sr["c1_n_schools"] + sr["c2_n_schools"])
        y_tick_labels.append(f"{s}\n(N={n_tot:,} | C1={int(sr['c1_n_schools']):,}, C2={int(sr['c2_n_schools']):,})")

    mat = pivot_diff.to_numpy(dtype=float)
    delta_mat = pivot_delta.to_numpy(dtype=float)
    vmax = float(np.max(np.abs(mat)))

    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(BAND_LABELS)))
    ax.set_xticklabels([b["short_label"] for b in BAND_SPECS], fontweight="bold")
    ax.set_yticks(np.arange(len(STRATUM_ORDER)))
    ax.set_yticklabels(y_tick_labels)
    ax.grid(False)

    # Horizontal divider separating Full Cohort, Quartiles, and Zero-Free Cohort
    ax.axhline(0.5, color="#222222", linewidth=1.4)
    ax.axhline(4.5, color="#222222", linewidth=1.4)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            d_val = delta_mat[i, j]
            arrow = "▲" if val > 1e-9 else ("▼" if val < -1e-9 else "•")
            text_color = "white" if abs(val) > 0.55 * vmax else "#111111"
            ax.text(
                j,
                i,
                f"{arrow} {val:+.1f} pp\n(δ={d_val:+.2f})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.8,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Mean Difference: Cluster 1 − Cluster 2 (Percentage Points)", fontsize=9.5)

    ax.set_title(
        "Directional Consistency Heatmap: Cluster 1 − Cluster 2 Compositional Differences Across Strata",
        pad=14,
    )
    fig.text(
        0.5,
        0.01,
        "Cell values show school-weighted mean difference (Cluster 1 − Cluster 2 in pp) and Cliff's δ effect size. ▲ indicates C1 > C2; ▼ indicates C1 < C2.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interpretation Summary Generator (Strictly Runtime-Data-Driven)
# ---------------------------------------------------------------------------


def write_interpretation_summary(
    out_path: Path,
    val_summary: dict[str, Any],
    q_val_df: pd.DataFrame,
    all_contrasts: pd.DataFrame,
    dir_consistency_df: pd.DataFrame,
    zf_comparison_df: pd.DataFrame,
) -> None:
    """
    Generate interpretation_summary.md populated strictly from runtime calculations
    while honoring all descriptive & non-causal interpretation guardrails.
    """
    full_c = all_contrasts[all_contrasts["stratum"] == "Full Cohort"].sort_values("band_order")
    zf_c = all_contrasts[all_contrasts["stratum"] == "Zero-Free Cohort"].sort_values("band_order")

    consistent_bands = dir_consistency_df[dir_consistency_df["consistent_mean_direction_all_6_strata"]][
        "band_label"
    ].tolist()
    inconsistent_bands = dir_consistency_df[~dir_consistency_df["consistent_mean_direction_all_6_strata"]][
        "band_label"
    ].tolist()

    lines: list[str] = [
        "# Phase 02 Descriptive Sensitivity Summary: School-Size-Stratified and Zero-Free Cluster Profiling",
        "",
        "## 1. Cohort & Quartile Validation",
        f"- **Authoritative Matched Cohort:** {val_summary['total_schools']:,} schools and {val_summary['total_learners']:,} learners.",
        f"- **Cluster 1 (lower At Grade Level share):** {val_summary['cluster_1_schools']:,} schools ({val_summary['cluster_1_learners']:,} learners); mean At Grade Level = {val_summary['cluster_1_mean_at_grade_level_pct']:.2f}%.",
        f"- **Cluster 2 (higher At Grade Level share):** {val_summary['cluster_2_schools']:,} schools ({val_summary['cluster_2_learners']:,} learners); mean At Grade Level = {val_summary['cluster_2_mean_at_grade_level_pct']:.2f}%.",
        f"- **Zero-Free Cohort (strictly positive counts in all 5 bands):** {val_summary['zero_free_schools']:,} schools ({val_summary['zero_free_schools'] / val_summary['total_schools'] * 100.0:.2f}% of cohort); zero-containing schools = {val_summary['zero_containing_schools']:,}.",
        "- **Applied Experiment 04 School-Size Quartiles:** Q1 `[12, 36]`, Q2 `(36, 63]`, Q3 `(63, 128]`, Q4 `(128, 2333]`.",
        "",
        "## 2. School-Size Quartile Composition & Zero Prevalence",
        "| Quartile | Interval | Schools | C1 Share (%) | C2 Share (%) | Any-Zero Prevalence (%) | Zero-Free Prevalence (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, r in q_val_df.iterrows():
        lines.append(
            f"| {r['quartile']} | `{r['interval_notation']}` | {int(r['total_schools']):,} | "
            f"{r['cluster_1_within_quartile_pct']:.1f}% | {r['cluster_2_within_quartile_pct']:.1f}% | "
            f"{r['any_zero_prevalence_pct']:.1f}% | {r['zero_free_prevalence_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Directional Consistency Across All Six Strata (Cluster 1 − Cluster 2)",
            f"- **Bands with identical mean contrast direction across Full Cohort, Q1–Q4, and Zero-Free Cohort ({len(consistent_bands)}/5):** {', '.join(consistent_bands) if consistent_bands else 'None'}.",
            f"- **Bands whose sign flips in at least one stratum ({len(inconsistent_bands)}/5):** {', '.join(inconsistent_bands) if inconsistent_bands else 'None'}.",
            "",
            "| Proficiency Band | Full Diff (pp) | Q1 Diff (pp) | Q2 Diff (pp) | Q3 Diff (pp) | Q4 Diff (pp) | Zero-Free Diff (pp) | All 6 Strata Same Sign? |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )

    for _, r in dir_consistency_df.iterrows():
        lines.append(
            f"| {r['band_label']} | "
            f"{r['full_cohort_mean_diff_pp']:+.2f} | "
            f"{r['q1_12_36_mean_diff_pp']:+.2f} | "
            f"{r['q2_37_63_mean_diff_pp']:+.2f} | "
            f"{r['q3_64_128_mean_diff_pp']:+.2f} | "
            f"{r['q4_129_2333_mean_diff_pp']:+.2f} | "
            f"{r['zero_free_cohort_mean_diff_pp']:+.2f} | "
            f"{'Yes' if r['consistent_mean_direction_all_6_strata'] else 'No'} |"
        )

    full_hellinger = float(full_c["profile_hellinger_dist_means"].iloc[0])
    zf_hellinger = float(zf_c["profile_hellinger_dist_means"].iloc[0])
    q_hellingers = {
        spec["label"]: float(
            all_contrasts[all_contrasts["stratum"] == spec["label"]]["profile_hellinger_dist_means"].iloc[0]
        )
        for spec in QUARTILE_SPECS
    }

    c1_size_row = zf_comparison_df[zf_comparison_df["cluster_num"] == 1].iloc[0]
    c2_size_row = zf_comparison_df[zf_comparison_df["cluster_num"] == 2].iloc[0]

    lines.extend(
        [
            "",
            "## 4. Compositional Separation & Zero-Free Selection Shift",
            f"- **Hellinger Distance Between Cluster Mean Profiles:** Full Cohort = {full_hellinger:.4f}; "
            + "; ".join(f"{k} = {v:.4f}" for k, v in q_hellingers.items())
            + f"; Zero-Free Cohort = {zf_hellinger:.4f}.",
            f"- **Zero-Free Size Selection (Cluster 1):** Mean `n_test_takers` increases from {c1_size_row['full_cluster_mean_school_size']:.1f} (Full) to {c1_size_row['zero_free_cluster_mean_school_size']:.1f} (Zero-Free; median {c1_size_row['full_cluster_median_school_size']:.1f} → {c1_size_row['zero_free_cluster_median_school_size']:.1f}).",
            f"- **Zero-Free Size Selection (Cluster 2):** Mean `n_test_takers` increases from {c2_size_row['full_cluster_mean_school_size']:.1f} (Full) to {c2_size_row['zero_free_cluster_mean_school_size']:.1f} (Zero-Free; median {c2_size_row['full_cluster_median_school_size']:.1f} → {c2_size_row['zero_free_cluster_median_school_size']:.1f}).",
            "",
            "## 5. Methodological & Interpretive Guardrails",
            "1. **Descriptive Typology Only:** These summaries characterize existing Hellinger K-Means (`k=2`) partitions without refitting or altering labels; they do not establish causal effects of school size on literacy outcomes.",
            "2. **Zero-Free Selection Bias:** Conditioning on strictly positive counts across all five bands systematically excludes smaller schools (where integer counts of zero occur more frequently even under identical underlying proficiency rates). Consequently, the zero-free cohort (`N = 3,747`) is not representative of the full school population (`N = 5,841`).",
            "3. **Diagnostic Sensitivity, Not Causal Proof:** Persistence of cluster contrasts within school-size strata and among zero-free schools shows that the two profiles remain descriptively distinguishable under stratification, not that zero-inflation or school size had zero influence on the original Hellinger K-Means partition.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 02: School-Size-Stratified and Zero-Free Cluster Profiling (Descriptive Sensitivity Analysis)."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Path to finalProjRevision/ repository root (defaults to auto-detection from script path).",
    )
    parser.add_argument(
        "--raw-data",
        type=str,
        default="data/CRLA_2025_2026.csv",
        help="Project-root-relative path to raw CRLA dataset.",
    )
    parser.add_argument(
        "--assignments",
        type=str,
        default="outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/final/cluster_assignments.csv",
        help="Project-root-relative path to authoritative Hellinger K-Means k=2 assignments.",
    )
    parser.add_argument(
        "--cutpoints",
        type=str,
        default="outputs/final_verification/exp04_school_size_effects/run_20261207_002534/tables/size_quartile_cutpoints.csv",
        help="Project-root-relative path to Experiment 04 school-size quartile cutpoints CSV.",
    )
    parser.add_argument(
        "--output-base",
        type=str,
        default="outputs/descriptive_typology/phase02_size_zero_free_profiles",
        help="Project-root-relative base directory for timestamped run outputs.",
    )
    parser.add_argument(
        "--allow-validation-warnings",
        action="store_true",
        help="Log validation discrepancies as warnings instead of raising AssertionError.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = build_paths(args, run_timestamp)

    for d in (paths.tables_dir, paths.figures_dir, paths.diagnostics_dir, paths.logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(paths.logs_dir / "phase02_size_zero_free_profiles.log")
    logger.info("Starting Phase 02: School-Size-Stratified and Zero-Free Cluster Profiling")
    logger.info("Project root: %s", paths.project_root)
    logger.info("Output run directory: %s", paths.output_run_dir)

    # Task 1: Cohort validation
    df, cohort_val_df, val_summary = load_and_validate_cohort(
        paths=paths,
        logger=logger,
        strict=not args.allow_validation_warnings,
    )
    cohort_val_df.to_csv(paths.tables_dir / "cohort_validation.csv", index=False)

    # Task 2: Reuse established Experiment 04 quartile boundaries
    df, quartile_val_df, quartile_meta = assign_established_quartiles(
        df=df,
        paths=paths,
        logger=logger,
    )
    quartile_val_df.to_csv(paths.tables_dir / "quartile_validation.csv", index=False)

    # Task 3, Task 4 & Task 5: Summarize Full Cohort, Q1–Q4, and Zero-Free Cohort
    school_tables: list[pd.DataFrame] = []
    learner_tables: list[pd.DataFrame] = []
    zero_tables: list[pd.DataFrame] = []
    contrast_tables: list[pd.DataFrame] = []

    # 1. Full Cohort
    s_full, l_full, z_full, c_full = summarize_stratum_profiles(
        sub_df=df,
        stratum_name="Full Cohort",
        stratum_type="full_cohort",
    )
    school_tables.append(s_full)
    learner_tables.append(l_full)
    zero_tables.append(z_full)
    contrast_tables.append(c_full)

    # 2. School-Size Quartiles Q1–Q4
    for spec in QUARTILE_SPECS:
        q_sub = df[df["size_quartile"] == spec["quartile"]]
        s_q, l_q, z_q, c_q = summarize_stratum_profiles(
            sub_df=q_sub,
            stratum_name=spec["label"],
            stratum_type="school_size_quartile",
        )
        school_tables.append(s_q)
        learner_tables.append(l_q)
        zero_tables.append(z_q)
        contrast_tables.append(c_q)

    # 3. Zero-Free Cohort
    zf_df = df[df["is_zero_free"]].copy()
    logger.info(
        "Zero-free subset isolated: %d schools (%d Cluster 1, %d Cluster 2)",
        len(zf_df),
        int((zf_df["cluster_num"] == 1).sum()),
        int((zf_df["cluster_num"] == 2).sum()),
    )
    s_zf, l_zf, z_zf, c_zf = summarize_stratum_profiles(
        sub_df=zf_df,
        stratum_name="Zero-Free Cohort",
        stratum_type="zero_free_subset",
    )
    school_tables.append(s_zf)
    learner_tables.append(l_zf)
    zero_tables.append(z_zf)
    contrast_tables.append(c_zf)

    all_school_profiles = pd.concat(school_tables, ignore_index=True)
    all_learner_profiles = pd.concat(learner_tables, ignore_index=True)
    all_zero_prevalence = pd.concat(zero_tables, ignore_index=True)
    all_contrasts = pd.concat(contrast_tables, ignore_index=True)

    # Save primary and supplementary tables
    quartile_only_school = all_school_profiles[
        all_school_profiles["stratum_type"].isin(["full_cohort", "school_size_quartile"])
    ]
    quartile_only_learner = all_learner_profiles[
        all_learner_profiles["stratum_type"].isin(["full_cohort", "school_size_quartile"])
    ]
    quartile_only_contrasts = all_contrasts[
        all_contrasts["stratum_type"].isin(["full_cohort", "school_size_quartile"])
    ]
    quartile_only_zeros = all_zero_prevalence[
        all_zero_prevalence["stratum_type"].isin(["full_cohort", "school_size_quartile"])
    ]

    quartile_only_school.to_csv(paths.tables_dir / "cluster_profiles_by_size_quartile.csv", index=False)
    quartile_only_learner.to_csv(paths.tables_dir / "learner_weighted_profiles_by_size_quartile.csv", index=False)
    quartile_only_contrasts.to_csv(paths.tables_dir / "cluster_contrasts_by_size_quartile.csv", index=False)
    quartile_only_zeros.to_csv(paths.tables_dir / "zero_prevalence_by_quartile_cluster.csv", index=False)

    s_zf.to_csv(paths.tables_dir / "zero_free_cluster_profiles.csv", index=False)

    zf_vs_full_df = build_full_vs_zero_free_comparison(
        full_profiles=all_school_profiles,
        zf_profiles=s_zf,
        df=df,
    )
    zf_vs_full_df.to_csv(paths.tables_dir / "full_vs_zero_free_profile_comparison.csv", index=False)

    dir_consistency_df = build_directional_consistency_table(all_contrasts=all_contrasts)
    dir_consistency_df.to_csv(paths.tables_dir / "directional_consistency_across_strata.csv", index=False)

    # Diagnostics: school-level enriched cohort & reference cross-checks
    diag_cols = [
        "school_id",
        "cluster_num",
        "cluster_label",
        "n_test_takers",
        "size_quartile",
        "size_quartile_label",
        "zero_band_count",
        "computed_has_zero_band",
        "metadata_has_zero_band",
        "is_zero_free",
        *CNT_COLS,
        *PCT_COLS,
    ]
    df[diag_cols].to_csv(paths.diagnostics_dir / "cohort_with_strata_and_zero_flags.csv", index=False)

    ref_crosscheck_df = crosscheck_existing_outputs(
        paths=paths,
        q_val_df=quartile_val_df,
        zf_profiles_df=s_zf,
        logger=logger,
    )
    ref_crosscheck_df.to_csv(paths.diagnostics_dir / "existing_outputs_crosscheck.csv", index=False)

    with open(paths.diagnostics_dir / "validation_checks.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cohort_validation_summary": val_summary,
                "quartile_boundaries_metadata": quartile_meta,
            },
            f,
            indent=2,
        )

    # Task 6: Visualizations
    logger.info("Generating figures in %s", paths.figures_dir)
    configure_plot_style()
    plot_fig01_profiles_by_quartile(
        quartile_profiles=all_school_profiles,
        out_path=paths.figures_dir / "fig01_five_band_profiles_by_quartile.png",
    )
    plot_fig02_zero_free_vs_full(
        full_profiles=all_school_profiles,
        zf_profiles=s_zf,
        all_contrasts=all_contrasts,
        out_path=paths.figures_dir / "fig02_zero_free_vs_full_cohort.png",
    )
    plot_fig03_cluster_sizes_by_quartile(
        q_val_df=quartile_val_df,
        out_path=paths.figures_dir / "fig03_cluster_sizes_by_quartile.png",
    )
    plot_fig04_zero_prevalence(
        zero_prev_df=all_zero_prevalence,
        out_path=paths.figures_dir / "fig04_zero_prevalence_by_quartile_cluster.png",
    )
    plot_fig05_directional_consistency_heatmap(
        all_contrasts=all_contrasts,
        out_path=paths.figures_dir / "fig05_directional_consistency_heatmap.png",
    )

    # Write interpretation_summary.md and run_metadata.json
    write_interpretation_summary(
        out_path=paths.output_run_dir / "interpretation_summary.md",
        val_summary=val_summary,
        q_val_df=quartile_val_df,
        all_contrasts=all_contrasts,
        dir_consistency_df=dir_consistency_df,
        zf_comparison_df=zf_vs_full_df,
    )

    run_metadata = {
        "experiment": "phase02_size_zero_free_profiles",
        "description": "Descriptive sensitivity profiling of Hellinger K-Means (k=2) clusters across school-size quartiles and the zero-free cohort.",
        "run_timestamp_local": run_timestamp,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_path": str(Path(__file__).resolve()),
        "project_root": str(paths.project_root),
        "inputs": {
            "raw_data": str(paths.raw_data),
            "authoritative_assignments": str(paths.assignments),
            "exp04_cutpoints_reference": str(paths.exp04_cutpoints),
        },
        "applied_filters_and_rules": {
            "additional_minimum_n_filter_applied": False,
            "kmeans_refitted": False,
            "cluster_labels_modified": False,
            "quartile_boundaries": QUARTILE_SPECS,
            "zero_free_definition": "Strictly positive counts (> 0) across all five proficiency bands.",
        },
        "cohort_counts": val_summary,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
    }

    with open(paths.output_run_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    logger.info("Phase 02 execution complete. All outputs saved to %s", paths.output_run_dir)


if __name__ == "__main__":
    main()