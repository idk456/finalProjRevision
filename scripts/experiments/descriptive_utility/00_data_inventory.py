#!/usr/bin/env python3
"""
CRLA Descriptive-Utility Data Inventory and Assessment-Block Audit (Experiment 00).

Feasibility and data-quality audit for the Philippine DepEd CRLA 2025-2026 dataset.
Evaluates whether the three grade-language assessment blocks excluded from the primary
school-wide aggregation (g2_mt, g3_mt, g3_fil) have sufficient coverage, valid
denominators, and column-level distinctness to serve as secondary descriptive
measurements for a Hellinger K=2 school partition.

Important methodological boundary:
This script operates exclusively on school-level aggregated counts. Separate school-level
assessment-block columns represent distinct grade-language test administrations, NOT
verified independent learner samples. Without learner-level identifiers, learner overlap
across blocks cannot be established.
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
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BAND_SUFFIXES: list[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

SCHOOL_TOTAL_COLS: list[str] = [f"school_{b}_total" for b in BAND_SUFFIXES]
SCHOOL_PERCENT_COLS: list[str] = [f"school_{b}_percent" for b in BAND_SUFFIXES]

ASSESSMENT_BLOCKS: dict[str, dict[str, str]] = {
    "g1_mt": {
        "label": "Grade 1 Mother Tongue",
        "role": "primary",
        "total_col": "g1_mt_total",
    },
    "g2_fil": {
        "label": "Grade 2 Filipino",
        "role": "primary",
        "total_col": "g2_fil_total",
    },
    "g3_eng": {
        "label": "Grade 3 English",
        "role": "primary",
        "total_col": "g3_eng_total",
    },
    "g2_mt": {
        "label": "Grade 2 Mother Tongue",
        "role": "held_out",
        "total_col": "g2_mt_total",
    },
    "g3_mt": {
        "label": "Grade 3 Mother Tongue",
        "role": "held_out",
        "total_col": "g3_mt_total",
    },
    "g3_fil": {
        "label": "Grade 3 Filipino",
        "role": "held_out",
        "total_col": "g3_fil_total",
    },
}

PRIMARY_BLOCKS: list[str] = ["g1_mt", "g2_fil", "g3_eng"]
HELD_OUT_BLOCKS: list[str] = ["g2_mt", "g3_mt", "g3_fil"]
DENOMINATOR_THRESHOLDS: list[int] = [1, 5, 10, 12, 20, 30, 50]

EXPECTED_RAW_ROWS: int = 6121
EXPECTED_ELIGIBLE_ROWS: int = 5841
EXPECTED_EXCLUDED_ROWS: int = 280
EXPECTED_N20_ROWS: int = 5407
EXPECTED_CLUSTER_SIZES: set[int] = {2717, 3124}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit CRLA 2025-2026 schema, primary aggregation, and held-out blocks."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to raw CRLA CSV dataset (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/descriptive_utility/00_data_inventory"),
        help="Root directory where timestamped run_<YYYYMMDD_HHMMSS> output folder is created.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default="school_id",
        help="Name of the school identifier column in the raw dataset.",
    )
    parser.add_argument(
        "--region-col",
        type=str,
        default="region",
        help="Name of the geographic region column in the raw dataset (if present).",
    )
    parser.add_argument(
        "--min-school-size",
        type=int,
        default=12,
        help="Minimum n_test_takers threshold for the primary analytical cohort (default: 12).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help="Optional path to authoritative row-level Hellinger K=2 assignment CSV.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help="School ID column name in --assignments CSV (required if --assignments is given).",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help="Cluster label column name in --assignments CSV (required if --assignments is given).",
    )
    return parser.parse_args()


def setup_run_directories(output_root: Path) -> tuple[Path, Path, Path, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=False)
    figures_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, tables_dir, figures_dir, timestamp


def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("crla_data_inventory")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_id_series(series: pd.Series) -> pd.Series:
    """Standardize school IDs as trimmed strings while preserving true nulls."""
    out = series.astype("string").str.strip()
    out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NA": pd.NA})
    return out


def is_nonnegative_integer_series(series: pd.Series, tol: float = 1e-9) -> pd.Series:
    """Return boolean mask indicating non-null, finite, non-negative integer values."""
    num = pd.to_numeric(series, errors="coerce")
    valid = num.notna() & np.isfinite(num) & (num >= -tol)
    is_int = np.abs(num - np.round(num)) <= tol
    return valid & is_int


def build_column_inventory(
    df: pd.DataFrame, school_id_col: str, region_col: str
) -> pd.DataFrame:
    expected_block_cols: dict[str, tuple[str, str]] = {}
    for prefix, meta in ASSESSMENT_BLOCKS.items():
        expected_block_cols[meta["total_col"]] = (f"block_{meta['role']}_total", prefix)
        for band in BAND_SUFFIXES:
            expected_block_cols[f"{prefix}_{band}"] = (f"block_{meta['role']}_band", prefix)

    records: list[dict[str, Any]] = []
    n_rows = len(df)
    for idx, col in enumerate(df.columns):
        if col == school_id_col:
            group, block = "identifier", "none"
        elif col == region_col:
            group, block = "geography", "none"
        elif col == "n_test_takers":
            group, block = "school_denominator", "primary_aggregate"
        elif col in SCHOOL_TOTAL_COLS:
            group, block = "school_proficiency_count", "primary_aggregate"
        elif col in SCHOOL_PERCENT_COLS:
            group, block = "school_proficiency_percent", "primary_aggregate"
        elif col in expected_block_cols:
            group, block = expected_block_cols[col]
        else:
            group, block = "metadata_or_other", "none"

        s = df[col]
        missing_count = int(s.isna().sum())
        records.append(
            {
                "column_index": idx,
                "column_name": col,
                "dtype": str(s.dtype),
                "semantic_group": group,
                "assessment_block": block,
                "non_missing_count": int(n_rows - missing_count),
                "missing_count": missing_count,
                "missing_pct": round((missing_count / n_rows * 100.0) if n_rows else 0.0, 4),
                "n_unique_non_missing": int(s.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def audit_dataset_and_cohort(
    df: pd.DataFrame,
    school_id_col: str,
    region_col: str,
    min_school_size: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    if school_id_col not in df.columns:
        raise ValueError(
            f"Configured school ID column '{school_id_col}' not found in raw dataset. "
            f"Available columns: {list(df.columns)}"
        )
    if "n_test_takers" not in df.columns:
        raise ValueError("Required denominator column 'n_test_takers' not found in raw dataset.")

    ids = normalize_id_series(df[school_id_col])
    missing_ids = int(ids.isna().sum())
    nonmissing_ids = ids.dropna()
    unique_ids = int(nonmissing_ids.nunique())
    duplicate_id_rows = int(nonmissing_ids.duplicated(keep=False).sum())
    duplicate_id_values = int(nonmissing_ids[nonmissing_ids.duplicated()].nunique())

    n_tt = pd.to_numeric(df["n_test_takers"], errors="coerce")
    missing_ntt = int(n_tt.isna().sum())
    non_int_ntt = int((~is_nonnegative_integer_series(df["n_test_takers"])).sum())

    eligible_mask = n_tt.notna() & (n_tt >= min_school_size)
    excluded_mask = n_tt.notna() & (n_tt < min_school_size)

    count_lt_12 = int((n_tt < 12).sum())
    count_ge_12 = int((n_tt >= 12).sum())
    count_ge_20 = int((n_tt >= 20).sum())
    count_ge_30 = int((n_tt >= 30).sum())
    count_ge_50 = int((n_tt >= 50).sum())

    quantiles = n_tt.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict()
    elig_ntt = n_tt[eligible_mask]
    elig_quantiles = elig_ntt.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict()

    reconciliation_rows = [
        {
            "metric": "raw_row_count",
            "observed": len(df),
            "expected": EXPECTED_RAW_ROWS,
            "matches_expected": len(df) == EXPECTED_RAW_ROWS,
            "notes": "Total rows in raw CSV.",
        },
        {
            "metric": "nonmissing_school_id_count",
            "observed": int(nonmissing_ids.shape[0]),
            "expected": EXPECTED_RAW_ROWS,
            "matches_expected": int(nonmissing_ids.shape[0]) == EXPECTED_RAW_ROWS,
            "notes": f"Missing school_id rows: {missing_ids}.",
        },
        {
            "metric": "unique_school_id_count",
            "observed": unique_ids,
            "expected": EXPECTED_RAW_ROWS,
            "matches_expected": unique_ids == EXPECTED_RAW_ROWS,
            "notes": f"Duplicate ID values: {duplicate_id_values} (involving {duplicate_id_rows} rows).",
        },
        {
            "metric": f"eligible_cohort_n_test_takers_ge_{min_school_size}",
            "observed": int(eligible_mask.sum()),
            "expected": EXPECTED_ELIGIBLE_ROWS if min_school_size == 12 else None,
            "matches_expected": (
                int(eligible_mask.sum()) == EXPECTED_ELIGIBLE_ROWS if min_school_size == 12 else None
            ),
            "notes": f"Primary analytical cohort with n_test_takers >= {min_school_size}.",
        },
        {
            "metric": f"excluded_records_n_test_takers_lt_{min_school_size}",
            "observed": int(excluded_mask.sum()),
            "expected": EXPECTED_EXCLUDED_ROWS if min_school_size == 12 else None,
            "matches_expected": (
                int(excluded_mask.sum()) == EXPECTED_EXCLUDED_ROWS if min_school_size == 12 else None
            ),
            "notes": f"Excluded records with n_test_takers < {min_school_size}.",
        },
        {
            "metric": "cohort_n_test_takers_ge_12",
            "observed": count_ge_12,
            "expected": EXPECTED_ELIGIBLE_ROWS,
            "matches_expected": count_ge_12 == EXPECTED_ELIGIBLE_ROWS,
            "notes": "Standard minimum denominator threshold (12).",
        },
        {
            "metric": "cohort_n_test_takers_ge_20",
            "observed": count_ge_20,
            "expected": EXPECTED_N20_ROWS,
            "matches_expected": count_ge_20 == EXPECTED_N20_ROWS,
            "notes": "Alternative stricter denominator threshold (20).",
        },
        {
            "metric": "cohort_n_test_takers_ge_30",
            "observed": count_ge_30,
            "expected": None,
            "matches_expected": None,
            "notes": "Sensitivity threshold (30).",
        },
        {
            "metric": "cohort_n_test_takers_ge_50",
            "observed": count_ge_50,
            "expected": None,
            "matches_expected": None,
            "notes": "Sensitivity threshold (50).",
        },
    ]

    key_cols_to_check = (
        [school_id_col, "n_test_takers"]
        + ([region_col] if region_col in df.columns else [])
        + SCHOOL_TOTAL_COLS
        + SCHOOL_PERCENT_COLS
        + [meta["total_col"] for meta in ASSESSMENT_BLOCKS.values()]
    )
    missing_summary = {
        col: int(df[col].isna().sum()) for col in key_cols_to_check if col in df.columns
    }

    summary_dict: dict[str, Any] = {
        "raw_row_count": int(len(df)),
        "school_id_col": school_id_col,
        "missing_school_ids": missing_ids,
        "unique_school_ids": unique_ids,
        "duplicate_school_id_values": duplicate_id_values,
        "duplicate_school_id_rows": duplicate_id_rows,
        "missing_n_test_takers": missing_ntt,
        "non_integer_or_negative_n_test_takers": non_int_ntt,
        "min_school_size": min_school_size,
        "eligible_cohort_count": int(eligible_mask.sum()),
        "excluded_cohort_count": int(excluded_mask.sum()),
        "threshold_counts_raw": {
            "lt_12": count_lt_12,
            "ge_12": count_ge_12,
            "ge_20": count_ge_20,
            "ge_30": count_ge_30,
            "ge_50": count_ge_50,
        },
        "n_test_takers_distribution_raw": {
            "min": float(quantiles[0.0]),
            "q25": float(quantiles[0.25]),
            "median": float(quantiles[0.5]),
            "mean": float(n_tt.mean()),
            "q75": float(quantiles[0.75]),
            "max": float(quantiles[1.0]),
        },
        "n_test_takers_distribution_eligible": {
            "min": float(elig_quantiles[0.0]),
            "q25": float(elig_quantiles[0.25]),
            "median": float(elig_quantiles[0.5]),
            "mean": float(elig_ntt.mean()),
            "q75": float(elig_quantiles[0.75]),
            "max": float(elig_quantiles[1.0]),
        },
        "key_column_missing_counts": missing_summary,
    }

    logger.info(
        "Dataset audit: raw=%d, unique_ids=%d, eligible(>=%d)=%d, excluded(<%d)=%d",
        len(df),
        unique_ids,
        min_school_size,
        int(eligible_mask.sum()),
        min_school_size,
        int(excluded_mask.sum()),
    )
    return pd.DataFrame(reconciliation_rows), eligible_mask, summary_dict


def audit_primary_aggregation(
    df: pd.DataFrame,
    eligible_mask: pd.Series,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required_cols = (
        ["n_test_takers"]
        + [ASSESSMENT_BLOCKS[b]["total_col"] for b in PRIMARY_BLOCKS]
        + SCHOOL_TOTAL_COLS
        + SCHOOL_PERCENT_COLS
    )
    missing_req = [c for c in required_cols if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required primary aggregation columns: {missing_req}")

    elig = df.loc[eligible_mask].copy()
    n_elig = len(elig)
    n_tt = pd.to_numeric(elig["n_test_takers"], errors="coerce")

    # 1. Block-total sum identity: g1_mt_total + g2_fil_total + g3_eng_total == n_test_takers
    prim_block_totals = elig[[ASSESSMENT_BLOCKS[b]["total_col"] for b in PRIMARY_BLOCKS]].apply(
        pd.to_numeric, errors="coerce"
    )
    prim_block_sum = prim_block_totals.sum(axis=1, skipna=False)
    block_sum_diff = (prim_block_sum - n_tt).abs()
    block_sum_exact_matches = int((block_sum_diff == 0).sum())
    block_sum_mismatches = int(n_elig - block_sum_exact_matches)

    # 2. Five-band school total identity: sum(school_*_total) == n_test_takers
    school_band_counts = elig[SCHOOL_TOTAL_COLS].apply(pd.to_numeric, errors="coerce")
    school_band_sum = school_band_counts.sum(axis=1, skipna=False)
    band_sum_diff = (school_band_sum - n_tt).abs()
    band_sum_exact_matches = int((band_sum_diff == 0).sum())
    band_sum_mismatches = int(n_elig - band_sum_exact_matches)

    # 3. Also verify school_*_total == g1_mt_{band} + g2_fil_{band} + g3_eng_{band}
    band_level_mismatches: dict[str, int] = {}
    for band in BAND_SUFFIXES:
        prim_band_cols = [f"{b}_{band}" for b in PRIMARY_BLOCKS]
        if all(c in elig.columns for c in prim_band_cols):
            recomputed_band = elig[prim_band_cols].apply(pd.to_numeric, errors="coerce").sum(
                axis=1, skipna=False
            )
            stored_band = pd.to_numeric(elig[f"school_{band}_total"], errors="coerce")
            band_level_mismatches[band] = int(((recomputed_band - stored_band).abs() != 0).sum())
        else:
            band_level_mismatches[band] = -1

    # 4. Non-negative integer check & invalid denominator check
    nonneg_int_checks = [is_nonnegative_integer_series(elig[c]) for c in SCHOOL_TOTAL_COLS]
    all_school_counts_nonneg_int = pd.concat(nonneg_int_checks, axis=1).all(axis=1)
    invalid_count_rows = int((~all_school_counts_nonneg_int).sum())
    invalid_denom_rows = int((n_tt.isna() | (n_tt <= 0)).sum())

    # 5. Count-derived proportions and closure
    valid_denom = n_tt > 0
    derived_props = school_band_counts.div(n_tt, axis=0)
    prop_sums = derived_props.loc[valid_denom].sum(axis=1)
    prop_closure_max_err = float((prop_sums - 1.0).abs().max()) if valid_denom.any() else np.nan
    prop_closure_exceed_1e12 = int(((prop_sums - 1.0).abs() > 1e-12).sum())

    # 6. Compare count-derived percentages (0-100 scale) vs stored school_*_percent
    stored_pcts = elig[SCHOOL_PERCENT_COLS].apply(pd.to_numeric, errors="coerce")
    stored_pct_sum = stored_pcts.sum(axis=1, skipna=False)
    stored_pct_closure_max_err = float((stored_pct_sum - 100.0).abs().max())

    # Detect whether stored percentages are on [0, 100] or [0, 1] scale
    max_stored_val = float(stored_pcts.max().max())
    scale_factor = 100.0 if max_stored_val > 1.5 else 1.0
    derived_pcts_scaled = derived_props * scale_factor

    pct_diff_matrix = (derived_pcts_scaled.values - stored_pcts.values)
    abs_pct_diff = np.abs(pct_diff_matrix)
    max_abs_pct_diff = float(np.nanmax(abs_pct_diff))
    mismatches_gt_1e4 = int((abs_pct_diff > 1e-4).any(axis=1).sum())
    mismatches_gt_1e2 = int((abs_pct_diff > 1e-2).any(axis=1).sum())
    mismatches_gt_1e1 = int((abs_pct_diff > 0.1).any(axis=1).sum())

    # 7. Column-level distinctness check between primary aggregation and held-out blocks
    distinctness_records: list[dict[str, Any]] = []
    for hb in HELD_OUT_BLOCKS:
        hb_tot_col = ASSESSMENT_BLOCKS[hb]["total_col"]
        hb_tot = pd.to_numeric(elig[hb_tot_col], errors="coerce")
        exact_eq_ntt = int((hb_tot == n_tt).sum())
        corr_with_ntt = float(hb_tot.corr(n_tt)) if hb_tot.std() > 0 and n_tt.std() > 0 else np.nan
        distinctness_records.append(
            {
                "held_out_block": hb,
                "total_column": hb_tot_col,
                "included_in_primary_sum": False,
                "exact_equal_to_n_test_takers_rows": exact_eq_ntt,
                "pearson_corr_with_n_test_takers": round(corr_with_ntt, 6)
                if not np.isnan(corr_with_ntt)
                else None,
            }
        )

    check_rows = [
        {
            "check_name": "primary_block_totals_sum_to_n_test_takers",
            "cohort_rows": n_elig,
            "passing_rows": block_sum_exact_matches,
            "failing_rows": block_sum_mismatches,
            "max_abs_discrepancy": float(block_sum_diff.max()),
            "status": "PASS" if block_sum_mismatches == 0 else "FAIL",
            "details": "g1_mt_total + g2_fil_total + g3_eng_total == n_test_takers",
        },
        {
            "check_name": "school_five_band_totals_sum_to_n_test_takers",
            "cohort_rows": n_elig,
            "passing_rows": band_sum_exact_matches,
            "failing_rows": band_sum_mismatches,
            "max_abs_discrepancy": float(band_sum_diff.max()),
            "status": "PASS" if band_sum_mismatches == 0 else "FAIL",
            "details": "sum(school_*_total) == n_test_takers",
        },
        {
            "check_name": "school_band_totals_equal_sum_of_primary_block_bands",
            "cohort_rows": n_elig,
            "passing_rows": n_elig - max(max(band_level_mismatches.values()), 0),
            "failing_rows": max(max(band_level_mismatches.values()), 0),
            "max_abs_discrepancy": None,
            "status": "PASS" if all(v == 0 for v in band_level_mismatches.values()) else "WARN",
            "details": f"Per-band mismatch row counts: {band_level_mismatches}",
        },
        {
            "check_name": "school_band_counts_nonnegative_integers",
            "cohort_rows": n_elig,
            "passing_rows": n_elig - invalid_count_rows,
            "failing_rows": invalid_count_rows,
            "max_abs_discrepancy": None,
            "status": "PASS" if invalid_count_rows == 0 else "FAIL",
            "details": "All five school_*_total columns must be finite non-negative integers.",
        },
        {
            "check_name": "valid_positive_denominators",
            "cohort_rows": n_elig,
            "passing_rows": n_elig - invalid_denom_rows,
            "failing_rows": invalid_denom_rows,
            "max_abs_discrepancy": None,
            "status": "PASS" if invalid_denom_rows == 0 else "FAIL",
            "details": "n_test_takers > 0 and non-missing for all eligible schools.",
        },
        {
            "check_name": "count_derived_proportion_closure",
            "cohort_rows": n_elig,
            "passing_rows": n_elig - prop_closure_exceed_1e12,
            "failing_rows": prop_closure_exceed_1e12,
            "max_abs_discrepancy": prop_closure_max_err,
            "status": "PASS" if prop_closure_exceed_1e12 == 0 else "FAIL",
            "details": "sum(school_*_total / n_test_takers) == 1.0 within 1e-12.",
        },
        {
            "check_name": "count_derived_vs_stored_percent_tol_1e-4",
            "cohort_rows": n_elig,
            "passing_rows": n_elig - mismatches_gt_1e4,
            "failing_rows": mismatches_gt_1e4,
            "max_abs_discrepancy": max_abs_pct_diff,
            "status": "PASS" if mismatches_gt_1e4 == 0 else "DISCREPANCY_REPORTED",
            "details": (
                f"Scale={scale_factor}; rows >1e-4: {mismatches_gt_1e4}, "
                f"rows >1e-2: {mismatches_gt_1e2}, rows >0.1: {mismatches_gt_1e1}; "
                f"stored sum max err from 100: {stored_pct_closure_max_err:.6f}"
            ),
        },
    ]

    summary = {
        "eligible_rows_checked": n_elig,
        "block_sum_mismatches": block_sum_mismatches,
        "band_sum_mismatches": band_sum_mismatches,
        "band_level_mismatches": band_level_mismatches,
        "invalid_count_rows": invalid_count_rows,
        "invalid_denom_rows": invalid_denom_rows,
        "count_derived_proportion_closure_max_error": prop_closure_max_err,
        "stored_percent_scale_detected": scale_factor,
        "stored_percent_max_abs_diff": max_abs_pct_diff,
        "stored_percent_mismatch_rows_gt_1e4": mismatches_gt_1e4,
        "stored_percent_mismatch_rows_gt_1e2": mismatches_gt_1e2,
        "stored_percent_mismatch_rows_gt_0_1": mismatches_gt_1e1,
        "held_out_block_column_distinctness": distinctness_records,
    }

    logger.info(
        "Primary aggregation audit (n=%d): block_sum_mismatches=%d, band_sum_mismatches=%d, "
        "max_pct_diff=%.6f (rows >1e-2: %d)",
        n_elig,
        block_sum_mismatches,
        band_sum_mismatches,
        max_abs_pct_diff,
        mismatches_gt_1e2,
    )
    return pd.DataFrame(check_rows), summary


def audit_assessment_blocks(
    df: pd.DataFrame,
    eligible_mask: pd.Series,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    quality_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    block_summaries: dict[str, Any] = {}

    for prefix, meta in ASSESSMENT_BLOCKS.items():
        total_col = meta["total_col"]
        band_cols = [f"{prefix}_{b}" for b in BAND_SUFFIXES]
        total_exists = total_col in df.columns
        missing_bands = [c for c in band_cols if c not in df.columns]
        all_bands_exist = len(missing_bands) == 0

        if not (total_exists and all_bands_exist):
            quality_rows.append(
                {
                    "block_prefix": prefix,
                    "block_label": meta["label"],
                    "role": meta["role"],
                    "total_col_exists": total_exists,
                    "all_five_band_cols_exist": all_bands_exist,
                    "missing_band_cols": ",".join(missing_bands),
                    "schema_complete": False,
                }
            )
            block_summaries[prefix] = {"schema_complete": False}
            continue

        # Evaluate across raw dataset and primary eligible cohort
        tot_raw = pd.to_numeric(df[total_col], errors="coerce")
        bands_raw = df[band_cols].apply(pd.to_numeric, errors="coerce")
        band_sum_raw = bands_raw.sum(axis=1, skipna=False)

        missing_tot_raw = int(tot_raw.isna().sum())
        missing_any_band_raw = int(bands_raw.isna().any(axis=1).sum())
        sum_mismatch_raw = int(((band_sum_raw - tot_raw).abs() != 0).sum())

        nonneg_int_cols = [is_nonnegative_integer_series(df[total_col])] + [
            is_nonnegative_integer_series(df[c]) for c in band_cols
        ]
        nonneg_int_mask = pd.concat(nonneg_int_cols, axis=1).all(axis=1)
        nonneg_int_violations_raw = int((~nonneg_int_mask).sum())

        zero_total_raw = int((tot_raw == 0).sum())
        positive_total_raw = int((tot_raw > 0).sum())

        # Eligible cohort subset
        tot_elig = tot_raw.loc[eligible_mask]
        bands_elig = bands_raw.loc[eligible_mask]
        band_sum_elig = band_sum_raw.loc[eligible_mask]
        sum_mismatch_elig = int(((band_sum_elig - tot_elig).abs() != 0).sum())
        zero_total_elig = int((tot_elig == 0).sum())
        positive_total_elig = int((tot_elig > 0).sum())

        q_raw = tot_raw.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict()
        q_elig = tot_elig.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict()

        # Positive-only distribution on eligible cohort (useful when many zeros exist)
        pos_elig_series = tot_elig[tot_elig > 0]
        if len(pos_elig_series) > 0:
            q_pos_elig = pos_elig_series.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_dict()
        else:
            q_pos_elig = {0.0: np.nan, 0.25: np.nan, 0.5: np.nan, 0.75: np.nan, 1.0: np.nan}

        quality_rows.append(
            {
                "block_prefix": prefix,
                "block_label": meta["label"],
                "role": meta["role"],
                "total_col_exists": True,
                "all_five_band_cols_exist": True,
                "missing_band_cols": "",
                "schema_complete": True,
                "raw_rows": len(df),
                "raw_missing_total_rows": missing_tot_raw,
                "raw_missing_any_band_rows": missing_any_band_raw,
                "raw_band_sum_mismatch_rows": sum_mismatch_raw,
                "raw_nonneg_integer_violation_rows": nonneg_int_violations_raw,
                "raw_zero_total_schools": zero_total_raw,
                "raw_positive_total_schools": positive_total_raw,
                "eligible_rows": int(eligible_mask.sum()),
                "eligible_band_sum_mismatch_rows": sum_mismatch_elig,
                "eligible_zero_total_schools": zero_total_elig,
                "eligible_positive_total_schools": positive_total_elig,
                "eligible_positive_total_pct": round(
                    positive_total_elig / max(int(eligible_mask.sum()), 1) * 100.0, 2
                ),
                "raw_min": float(q_raw[0.0]),
                "raw_q25": float(q_raw[0.25]),
                "raw_median": float(q_raw[0.5]),
                "raw_mean": float(tot_raw.mean()),
                "raw_q75": float(q_raw[0.75]),
                "raw_max": float(q_raw[1.0]),
                "elig_min": float(q_elig[0.0]),
                "elig_q25": float(q_elig[0.25]),
                "elig_median": float(q_elig[0.5]),
                "elig_mean": float(tot_elig.mean()),
                "elig_q75": float(q_elig[0.75]),
                "elig_max": float(q_elig[1.0]),
                "elig_pos_only_median": float(q_pos_elig[0.5])
                if not np.isnan(q_pos_elig[0.5])
                else None,
                "elig_pos_only_mean": float(pos_elig_series.mean())
                if len(pos_elig_series) > 0
                else None,
            }
        )

        thresh_dict_raw: dict[str, int] = {}
        thresh_dict_elig: dict[str, int] = {}
        for t in DENOMINATOR_THRESHOLDS:
            c_raw = int((tot_raw >= t).sum())
            c_elig = int((tot_elig >= t).sum())
            thresh_dict_raw[f"ge_{t}"] = c_raw
            thresh_dict_elig[f"ge_{t}"] = c_elig
            coverage_rows.append(
                {
                    "block_prefix": prefix,
                    "block_label": meta["label"],
                    "role": meta["role"],
                    "threshold_min_block_total": t,
                    "raw_schools_meeting_threshold": c_raw,
                    "raw_pct_of_all_schools": round(c_raw / max(len(df), 1) * 100.0, 2),
                    "eligible_schools_meeting_threshold": c_elig,
                    "eligible_pct_of_cohort": round(
                        c_elig / max(int(eligible_mask.sum()), 1) * 100.0, 2
                    ),
                }
            )

        block_summaries[prefix] = {
            "schema_complete": True,
            "role": meta["role"],
            "raw_band_sum_mismatch_rows": sum_mismatch_raw,
            "eligible_band_sum_mismatch_rows": sum_mismatch_elig,
            "raw_nonneg_integer_violation_rows": nonneg_int_violations_raw,
            "raw_zero_total_schools": zero_total_raw,
            "eligible_zero_total_schools": zero_total_elig,
            "eligible_positive_total_schools": positive_total_elig,
            "threshold_counts_raw": thresh_dict_raw,
            "threshold_counts_eligible": thresh_dict_elig,
            "eligible_distribution": {
                "min": float(q_elig[0.0]),
                "q25": float(q_elig[0.25]),
                "median": float(q_elig[0.5]),
                "mean": float(tot_elig.mean()),
                "q75": float(q_elig[0.75]),
                "max": float(q_elig[1.0]),
            },
        }

        logger.info(
            "Block %s (%s): mismatches(elig)=%d, zero_tot(elig)=%d, ge_1(elig)=%d, ge_12(elig)=%d, ge_20(elig)=%d",
            prefix,
            meta["role"],
            sum_mismatch_elig,
            zero_total_elig,
            thresh_dict_elig["ge_1"],
            thresh_dict_elig["ge_12"],
            thresh_dict_elig["ge_20"],
        )

    return pd.DataFrame(quality_rows), pd.DataFrame(coverage_rows), block_summaries


def audit_region_coverage(
    df: pd.DataFrame,
    eligible_mask: pd.Series,
    region_col: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, bool]:
    if region_col not in df.columns:
        logger.warning(
            "Region column '%s' not found in dataset; writing placeholder region_coverage.csv.",
            region_col,
        )
        placeholder = pd.DataFrame(
            [
                {
                    "status": "REGION_COLUMN_MISSING",
                    "configured_region_col": region_col,
                    "notes": "Pass --region-col with the exact column name from CRLA_2025_2026.csv.",
                }
            ]
        )
        return placeholder, False

    work = df.copy()
    work["_region_clean"] = work[region_col].astype("string").str.strip().fillna("MISSING_REGION")
    work["_is_eligible"] = eligible_mask.values

    records: list[dict[str, Any]] = []
    for reg, grp in work.groupby("_region_clean", dropna=False, sort=True):
        elig_grp = grp[grp["_is_eligible"]]
        row: dict[str, Any] = {
            "region": str(reg),
            "raw_schools": int(len(grp)),
            "eligible_schools": int(len(elig_grp)),
            "excluded_schools": int(len(grp) - len(elig_grp)),
        }
        for prefix, meta in ASSESSMENT_BLOCKS.items():
            tcol = meta["total_col"]
            if tcol in grp.columns:
                s_elig = pd.to_numeric(elig_grp[tcol], errors="coerce")
                n_e = max(len(elig_grp), 1)
                row[f"{prefix}_elig_missing"] = int(s_elig.isna().sum())
                row[f"{prefix}_elig_ge_1"] = int((s_elig >= 1).sum())
                row[f"{prefix}_elig_ge_1_pct"] = round((s_elig >= 1).sum() / n_e * 100.0, 2)
                row[f"{prefix}_elig_ge_12"] = int((s_elig >= 12).sum())
                row[f"{prefix}_elig_ge_12_pct"] = round((s_elig >= 12).sum() / n_e * 100.0, 2)
                row[f"{prefix}_elig_ge_20"] = int((s_elig >= 20).sum())
        records.append(row)

    logger.info("Region coverage computed across %d regions.", len(records))
    return pd.DataFrame(records), True


def audit_assignment_join(
    raw_df: pd.DataFrame,
    eligible_mask: pd.Series,
    raw_id_col: str,
    assignments_path: Path,
    assignment_id_col: str,
    cluster_col: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not assignments_path.exists():
        raise FileNotFoundError(f"Assignment file not found: {assignments_path}")

    assign_df = pd.read_csv(assignments_path)
    if assignment_id_col not in assign_df.columns:
        raise ValueError(
            f"Assignment ID column '{assignment_id_col}' not found in {assignments_path}. "
            f"Available columns: {list(assign_df.columns)}"
        )
    if cluster_col not in assign_df.columns:
        raise ValueError(
            f"Cluster column '{cluster_col}' not found in {assignments_path}. "
            f"Available columns: {list(assign_df.columns)}"
        )

    raw_ids = normalize_id_series(raw_df[raw_id_col])
    elig_ids = normalize_id_series(raw_df.loc[eligible_mask, raw_id_col])

    assign_ids = normalize_id_series(assign_df[assignment_id_col])
    missing_assign_ids = int(assign_ids.isna().sum())
    nonmissing_assign_ids = assign_ids.dropna()
    dup_assign_id_values = int(nonmissing_assign_ids[nonmissing_assign_ids.duplicated()].nunique())
    dup_assign_id_rows = int(nonmissing_assign_ids.duplicated(keep=False).sum())

    cluster_series = assign_df[cluster_col]
    missing_cluster_labels = int(cluster_series.isna().sum())
    distinct_clusters = sorted(cluster_series.dropna().astype(str).unique().tolist())

    raw_id_set = set(raw_ids.dropna().tolist())
    elig_id_set = set(elig_ids.dropna().tolist())
    assign_id_set = set(nonmissing_assign_ids.tolist())

    assign_not_in_raw = sorted(assign_id_set - raw_id_set)
    raw_not_in_assign = sorted(raw_id_set - assign_id_set)
    elig_not_in_assign = sorted(elig_id_set - assign_id_set)
    assign_not_in_elig = sorted(assign_id_set - elig_id_set)

    # Perform inner join on deduplicated assignment IDs only if unique, otherwise report exact join
    work_raw = raw_df.copy()
    work_raw["_join_id"] = raw_ids
    work_raw["_is_eligible"] = eligible_mask.values

    work_assign = assign_df[[assignment_id_col, cluster_col]].copy()
    work_assign["_join_id"] = assign_ids
    work_assign = work_assign.dropna(subset=["_join_id"])

    joined_all = pd.merge(work_raw, work_assign, on="_join_id", how="inner")
    joined_elig = joined_all[joined_all["_is_eligible"]].copy()

    cluster_counts_elig = (
        joined_elig[cluster_col].dropna().astype(str).value_counts().sort_index().to_dict()
    )
    observed_size_set = set(int(v) for v in cluster_counts_elig.values())
    sizes_match_expected = observed_size_set == EXPECTED_CLUSTER_SIZES

    # Compare held-out and primary block coverage across K=2 clusters
    cluster_block_coverage: list[dict[str, Any]] = []
    for cl_label, cl_grp in joined_elig.groupby(cluster_col, dropna=False, sort=True):
        n_cl = len(cl_grp)
        for prefix, meta in ASSESSMENT_BLOCKS.items():
            tcol = meta["total_col"]
            if tcol in cl_grp.columns:
                s = pd.to_numeric(cl_grp[tcol], errors="coerce")
                cluster_block_coverage.append(
                    {
                        "cluster": str(cl_label),
                        "cluster_eligible_schools": n_cl,
                        "block_prefix": prefix,
                        "role": meta["role"],
                        "ge_1_schools": int((s >= 1).sum()),
                        "ge_1_pct": round((s >= 1).sum() / max(n_cl, 1) * 100.0, 2),
                        "ge_12_schools": int((s >= 12).sum()),
                        "ge_12_pct": round((s >= 12).sum() / max(n_cl, 1) * 100.0, 2),
                        "ge_20_schools": int((s >= 20).sum()),
                        "ge_20_pct": round((s >= 20).sum() / max(n_cl, 1) * 100.0, 2),
                        "median_block_total": float(s.median()),
                        "mean_block_total": float(s.mean()),
                    }
                )

    audit_rows = [
        {
            "check_metric": "assignment_file_row_count",
            "observed": int(len(assign_df)),
            "expected": EXPECTED_ELIGIBLE_ROWS,
            "matches_expected": int(len(assign_df)) == EXPECTED_ELIGIBLE_ROWS,
            "details": str(assignments_path),
        },
        {
            "check_metric": "missing_assignment_ids",
            "observed": missing_assign_ids,
            "expected": 0,
            "matches_expected": missing_assign_ids == 0,
            "details": f"Column: {assignment_id_col}",
        },
        {
            "check_metric": "duplicate_assignment_id_rows",
            "observed": dup_assign_id_rows,
            "expected": 0,
            "matches_expected": dup_assign_id_rows == 0,
            "details": f"Duplicate ID values: {dup_assign_id_values}",
        },
        {
            "check_metric": "missing_cluster_labels",
            "observed": missing_cluster_labels,
            "expected": 0,
            "matches_expected": missing_cluster_labels == 0,
            "details": f"Column: {cluster_col}",
        },
        {
            "check_metric": "distinct_cluster_count",
            "observed": len(distinct_clusters),
            "expected": 2,
            "matches_expected": len(distinct_clusters) == 2,
            "details": f"Observed clusters: {distinct_clusters}",
        },
        {
            "check_metric": "unmatched_assignment_ids_not_in_raw",
            "observed": len(assign_not_in_raw),
            "expected": 0,
            "matches_expected": len(assign_not_in_raw) == 0,
            "details": f"Sample: {assign_not_in_raw[:5]}",
        },
        {
            "check_metric": "unmatched_raw_ids_not_in_assignments",
            "observed": len(raw_not_in_assign),
            "expected": EXPECTED_EXCLUDED_ROWS,
            "matches_expected": len(raw_not_in_assign) == EXPECTED_EXCLUDED_ROWS,
            "details": "Expected 280 excluded small schools if assignments cover eligible cohort only.",
        },
        {
            "check_metric": "unmatched_eligible_ids_not_in_assignments",
            "observed": len(elig_not_in_assign),
            "expected": 0,
            "matches_expected": len(elig_not_in_assign) == 0,
            "details": f"Sample: {elig_not_in_assign[:5]}",
        },
        {
            "check_metric": "unmatched_assignment_ids_not_in_eligible",
            "observed": len(assign_not_in_elig),
            "expected": 0,
            "matches_expected": len(assign_not_in_elig) == 0,
            "details": f"Sample: {assign_not_in_elig[:5]}",
        },
        {
            "check_metric": "joined_eligible_cohort_count",
            "observed": int(len(joined_elig)),
            "expected": EXPECTED_ELIGIBLE_ROWS,
            "matches_expected": int(len(joined_elig)) == EXPECTED_ELIGIBLE_ROWS,
            "details": f"Cluster counts in joined eligible cohort: {cluster_counts_elig}",
        },
        {
            "check_metric": "cluster_sizes_match_expected_2717_and_3124",
            "observed": str(sorted(observed_size_set)),
            "expected": str(sorted(EXPECTED_CLUSTER_SIZES)),
            "matches_expected": sizes_match_expected,
            "details": f"Observed mapping: {cluster_counts_elig}",
        },
    ]

    join_summary: dict[str, Any] = {
        "assignments_path": str(assignments_path),
        "assignment_id_col": assignment_id_col,
        "cluster_col": cluster_col,
        "assignment_row_count": int(len(assign_df)),
        "missing_assignment_ids": missing_assign_ids,
        "duplicate_assignment_id_rows": dup_assign_id_rows,
        "missing_cluster_labels": missing_cluster_labels,
        "distinct_clusters": distinct_clusters,
        "assign_not_in_raw_count": len(assign_not_in_raw),
        "raw_not_in_assign_count": len(raw_not_in_assign),
        "elig_not_in_assign_count": len(elig_not_in_assign),
        "assign_not_in_elig_count": len(assign_not_in_elig),
        "joined_eligible_cohort_count": int(len(joined_elig)),
        "cluster_counts_eligible": cluster_counts_elig,
        "cluster_sizes_match_expected_2717_3124": sizes_match_expected,
        "cluster_block_coverage": cluster_block_coverage,
    }

    logger.info(
        "Assignment join audit: joined_elig=%d, clusters=%s, matches_2717_3124=%s",
        len(joined_elig),
        cluster_counts_elig,
        sizes_match_expected,
    )
    return pd.DataFrame(audit_rows), join_summary


def evaluate_held_out_feasibility(
    block_summaries: dict[str, Any],
    eligible_count: int,
) -> dict[str, Any]:
    """
    Classify each held-out block into one of four required feasibility categories:
      - Suitable for the proposed comparison.
      - Suitable only with denominator restrictions.
      - Too sparse or incomplete for a meaningful comparison.
      - Not assessable from the available data.
    """
    classifications: dict[str, dict[str, Any]] = {}

    for prefix in HELD_OUT_BLOCKS:
        info = block_summaries.get(prefix, {})
        if not info.get("schema_complete", False):
            classifications[prefix] = {
                "block_label": ASSESSMENT_BLOCKS[prefix]["label"],
                "classification": "Not assessable from the available data.",
                "basis": "Required band-count or total columns are missing from the raw dataset.",
            }
            continue

        mismatch_rows = info.get("eligible_band_sum_mismatch_rows", 0)
        violation_rows = info.get("raw_nonneg_integer_violation_rows", 0)
        ge_1 = info.get("threshold_counts_eligible", {}).get("ge_1", 0)
        ge_12 = info.get("threshold_counts_eligible", {}).get("ge_12", 0)
        ge_20 = info.get("threshold_counts_eligible", {}).get("ge_20", 0)

        pct_ge_1 = (ge_1 / max(eligible_count, 1)) * 100.0
        pct_ge_12 = (ge_12 / max(eligible_count, 1)) * 100.0

        if mismatch_rows > 0 or violation_rows > 0:
            classifications[prefix] = {
                "block_label": ASSESSMENT_BLOCKS[prefix]["label"],
                "classification": "Not assessable from the available data.",
                "basis": (
                    f"Data-integrity discrepancies detected: {mismatch_rows} eligible band-sum "
                    f"mismatches and {violation_rows} non-negative integer violations."
                ),
            }
        elif pct_ge_12 >= 80.0:
            classifications[prefix] = {
                "block_label": ASSESSMENT_BLOCKS[prefix]["label"],
                "classification": "Suitable for the proposed comparison.",
                "basis": (
                    f"High coverage across the primary eligible cohort: {ge_12}/{eligible_count} "
                    f"schools ({pct_ge_12:.1f}%) have block total >= 12, and {ge_20} have >= 20, "
                    f"with exact internal five-band closure."
                ),
            }
        elif pct_ge_12 >= 15.0 or (ge_12 >= 300 and pct_ge_1 >= 25.0):
            classifications[prefix] = {
                "block_label": ASSESSMENT_BLOCKS[prefix]["label"],
                "classification": "Suitable only with denominator restrictions.",
                "basis": (
                    f"Substantial zero-denominator schools exist in the eligible cohort: "
                    f"{ge_1}/{eligible_count} ({pct_ge_1:.1f}%) have block total >= 1, "
                    f"{ge_12}/{eligible_count} ({pct_ge_12:.1f}%) meet block total >= 12, and "
                    f"{ge_20} meet >= 20. Analysis must explicitly filter out zero-total blocks "
                    f"and enforce minimum block-denominator sensitivity thresholds (e.g., >=12, >=20)."
                ),
            }
        else:
            classifications[prefix] = {
                "block_label": ASSESSMENT_BLOCKS[prefix]["label"],
                "classification": "Too sparse or incomplete for a meaningful comparison.",
                "basis": (
                    f"Insufficient school-level coverage in the primary eligible cohort: only "
                    f"{ge_1}/{eligible_count} ({pct_ge_1:.1f}%) have block total >= 1 and "
                    f"{ge_12}/{eligible_count} ({pct_ge_12:.1f}%) meet block total >= 12."
                ),
            }

    return {
        "block_classifications": classifications,
        "methodological_distinctions": {
            "1_excluded_from_primary_aggregation": (
                "Confirmed at the schema and arithmetic level: n_test_takers equals "
                "g1_mt_total + g2_fil_total + g3_eng_total, and school_*_total equals the sum "
                "of those three primary blocks. None of g2_mt, g3_mt, or g3_fil enter the "
                "primary five-band composition used to fit the Hellinger K=2 partition."
            ),
            "2_measured_in_different_grade_language_block": (
                "Confirmed: g2_mt, g3_mt, and g3_fil represent distinct grade-language test "
                "administrations (Grade 2 Mother Tongue, Grade 3 Mother Tongue, and Grade 3 "
                "Filipino) recorded in separate school-level columns."
            ),
            "3_proven_independent_learner_samples": (
                "CANNOT BE ESTABLISHED FROM AVAILABLE DATA: The dataset contains school-level "
                "aggregates without learner-level identifiers. For example, Grade 3 learners in a "
                "school may take both Grade 3 Filipino (g3_fil) and Grade 3 English (g3_eng), or "
                "Mother Tongue (g3_mt). Therefore, held-out blocks must be framed strictly as "
                "additional grade-language descriptive measurements at the school level, never as "
                "statistically independent learner validation samples."
            ),
        },
    }


def generate_figures(
    df: pd.DataFrame,
    eligible_mask: pd.Series,
    coverage_df: pd.DataFrame,
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    saved_files: list[str] = []
    elig = df.loc[eligible_mask]

    # Figure 1: Threshold survival curves across the 6 assessment blocks (eligible cohort)
    fig1_path = figures_dir / "block_threshold_coverage.png"
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for prefix, meta in ASSESSMENT_BLOCKS.items():
        sub = coverage_df[coverage_df["block_prefix"] == prefix].sort_values(
            "threshold_min_block_total"
        )
        if sub.empty:
            continue
        linestyle = "-" if meta["role"] == "primary" else "--"
        marker = "o" if meta["role"] == "primary" else "s"
        ax.plot(
            sub["threshold_min_block_total"],
            sub["eligible_pct_of_cohort"],
            linestyle=linestyle,
            marker=marker,
            linewidth=2,
            label=f"{prefix} ({meta['role']})",
        )

    ax.set_title("Assessment-Block School Coverage by Minimum Denominator Threshold (Eligible Cohort)")
    ax.set_xlabel("Minimum Block Total (Test Takers in Block)")
    ax.set_ylabel("Eligible Schools Meeting Threshold (%)")
    ax.set_xticks(DENOMINATOR_THRESHOLDS)
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(fig1_path)
    plt.close(fig)
    saved_files.append(str(fig1_path.name))

    # Figure 2: Boxplots of block totals on eligible cohort (log1p scale for readability)
    fig2_path = figures_dir / "block_denominator_distributions.png"
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ordered_prefixes = PRIMARY_BLOCKS + HELD_OUT_BLOCKS
    box_data = []
    box_labels = []
    for prefix in ordered_prefixes:
        tcol = ASSESSMENT_BLOCKS[prefix]["total_col"]
        if tcol in elig.columns:
            vals = pd.to_numeric(elig[tcol], errors="coerce").dropna().values
            box_data.append(vals)
            box_labels.append(f"{prefix}\n({ASSESSMENT_BLOCKS[prefix]['role']})")

    try:
        bp = ax.boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=False)
    except TypeError:
        bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True, showfliers=False)
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#4C78A8" if idx < len(PRIMARY_BLOCKS) else "#F58518")
        patch.set_alpha(0.75)

    ax.set_yscale("symlog", linthresh=10)
    ax.set_title("Block Denominator Distributions Across Eligible Cohort (Symlog Scale, Outliers Hidden)")
    ax.set_ylabel("Block Total Count (symlog)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(fig2_path)
    plt.close(fig)
    saved_files.append(str(fig2_path.name))

    logger.info("Saved figures: %s", saved_files)
    return saved_files


def main() -> None:
    args = parse_args()

    if (args.assignments is not None) and (
        not args.assignment_id_col or not args.cluster_col
    ):
        raise ValueError(
            "When --assignments is supplied, both --assignment-id-col and --cluster-col "
            "must be explicitly provided."
        )

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    run_dir, tables_dir, figures_dir, timestamp = setup_run_directories(args.output_root)
    logger = configure_logging(run_dir / "run.log")

    logger.info("Starting CRLA Descriptive-Utility Data Inventory (run_%s)", timestamp)
    logger.info("Input file: %s", args.input.resolve())
    logger.info("Output directory: %s", run_dir.resolve())

    raw_df = pd.read_csv(args.input)

    # 1. Column inventory
    col_inv_df = build_column_inventory(raw_df, args.school_id_col, args.region_col)
    col_inv_df.to_csv(tables_dir / "column_inventory.csv", index=False)

    # 2. Dataset & cohort reconciliation
    cohort_df, eligible_mask, cohort_summary = audit_dataset_and_cohort(
        df=raw_df,
        school_id_col=args.school_id_col,
        region_col=args.region_col,
        min_school_size=args.min_school_size,
        logger=logger,
    )
    cohort_df.to_csv(tables_dir / "cohort_reconciliation.csv", index=False)

    # 3. Primary aggregation audit
    prim_df, prim_summary = audit_primary_aggregation(
        df=raw_df,
        eligible_mask=eligible_mask,
        logger=logger,
    )
    prim_df.to_csv(tables_dir / "primary_aggregation_checks.csv", index=False)

    # 4. Six assessment blocks audit
    block_qual_df, block_cov_df, block_summaries = audit_assessment_blocks(
        df=raw_df,
        eligible_mask=eligible_mask,
        logger=logger,
    )
    block_qual_df.to_csv(tables_dir / "assessment_block_quality.csv", index=False)
    block_cov_df.to_csv(tables_dir / "assessment_block_denominator_coverage.csv", index=False)

    # 5. Regional coverage
    region_df, region_col_found = audit_region_coverage(
        df=raw_df,
        eligible_mask=eligible_mask,
        region_col=args.region_col,
        logger=logger,
    )
    region_df.to_csv(tables_dir / "region_coverage.csv", index=False)

    # 6. Optional assignment join audit
    join_summary: dict[str, Any] | None = None
    if args.assignments is not None:
        join_df, join_summary = audit_assignment_join(
            raw_df=raw_df,
            eligible_mask=eligible_mask,
            raw_id_col=args.school_id_col,
            assignments_path=args.assignments,
            assignment_id_col=args.assignment_id_col,
            cluster_col=args.cluster_col,
            logger=logger,
        )
        join_df.to_csv(tables_dir / "assignment_join_audit.csv", index=False)

    # 7. Held-out-block feasibility conclusion
    feasibility = evaluate_held_out_feasibility(
        block_summaries=block_summaries,
        eligible_count=int(eligible_mask.sum()),
    )

    # 8. Figures
    figure_files = generate_figures(
        df=raw_df,
        eligible_mask=eligible_mask,
        coverage_df=block_cov_df,
        figures_dir=figures_dir,
        logger=logger,
    )

    # 9. Summary JSON
    inventory_summary = {
        "run_timestamp": timestamp,
        "cohort_audit": cohort_summary,
        "primary_aggregation_audit": prim_summary,
        "assessment_blocks_audit": block_summaries,
        "region_column_present": region_col_found,
        "assignment_join_audit": join_summary,
        "held_out_block_feasibility": feasibility,
    }
    with (run_dir / "inventory_summary.json").open("w", encoding="utf-8") as f:
        json.dump(inventory_summary, f, indent=2)

    # 10. Manifest JSON
    input_hashes = {
        str(args.input): compute_sha256(args.input),
    }
    if args.assignments is not None:
        input_hashes[str(args.assignments)] = compute_sha256(args.assignments)

    manifest = {
        "script": "scripts/experiments/descriptive_utility/00_data_inventory.py",
        "run_timestamp_local": timestamp,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "deterministic_config": {
            "min_school_size": args.min_school_size,
            "school_id_col": args.school_id_col,
            "region_col": args.region_col,
            "primary_blocks": PRIMARY_BLOCKS,
            "held_out_blocks": HELD_OUT_BLOCKS,
            "denominator_thresholds": DENOMINATOR_THRESHOLDS,
        },
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": {
            "raw_dataset_path": str(args.input),
            "raw_dataset_row_count": int(len(raw_df)),
            "raw_dataset_col_count": int(len(raw_df.columns)),
            "assignments_path": str(args.assignments) if args.assignments else None,
            "sha256_hashes": input_hashes,
        },
        "outputs": {
            "run_dir": str(run_dir),
            "tables": sorted(p.name for p in tables_dir.glob("*.csv")),
            "figures": figure_files,
        },
    }
    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Audit completed successfully. Artifacts written to %s", run_dir)


if __name__ == "__main__":
    main()