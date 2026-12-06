#!/usr/bin/env python3
"""
Experiment 02 — Multinomial Sampling-Zero Null Simulation.

Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines.
Purpose: Evaluate whether observed zero frequencies across five CRLA literacy proficiency
         bands (and overall any-zero / all-positive indicators) are consistent with ordinary
         multinomial sampling conditional on school sample size (n_test_takers) and pooled
         Hellinger k-means cluster compositions, or whether specific bands exhibit excess zeros.

Usage:
    python "scripts/experiments/final_verification/exp02_multinomial_zero_null.py" \
      --input "data/CRLA_2025_2026.csv" \
      --assignments "<PATH_TO_FINAL_HELLINGER_K2_ASSIGNMENT.csv>" \
      --school-id-col "<SCHOOL_ID_COLUMN>" \
      --assignment-id-col "<ASSIGNMENT_ID_COLUMN>" \
      --cluster-col "<CLUSTER_COLUMN>" \
      --n-simulations 10000 \
      --random-state 42
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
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
from scipy.stats import chi2_contingency

# ---------------------------------------------------------------------------
# Constants & Canonical Column Specifications
# ---------------------------------------------------------------------------

COMPOSITION_PERCENT_COLS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

COMPONENT_LABELS: list[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

COMPONENT_SHORT_KEYS: list[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

SAMPLE_SIZE_COL: str = "n_test_takers"
DEFAULT_OUTPUT_ROOT: Path = Path("outputs/final_verification/exp02_multinomial_zero_null")
ROW_SUM_TOLERANCE_PCT: float = 0.5     # Tolerance on [0, 100] percentage scale (99.5% to 100.5%)
ROW_SUM_TOLERANCE_PROP: float = 0.005  # Tolerance on [0, 1] proportion scale (0.995 to 1.005)
PROB_SUM_TOLERANCE: float = 1e-6


# ---------------------------------------------------------------------------
# Utility & Setup Functions
# ---------------------------------------------------------------------------

def check_environment_versions() -> dict[str, str]:
    """Record Python and scientific library versions without installing anything."""
    return {
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 checksum of an input file for reproducibility tracking."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_run_directories(output_root: Path) -> dict[str, Path]:
    """Create a unique, non-overwriting timestamped run directory structure."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"

    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{timestamp}_{suffix:02d}"
        suffix += 1

    dirs = {
        "run_dir": run_dir,
        "tables": run_dir / "tables",
        "figures": run_dir / "figures",
        "diagnostics": run_dir / "diagnostics",
        "logs": run_dir / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=False)

    return dirs


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure file and console logging."""
    logger = logging.getLogger("exp02_multinomial_zero_null")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def parse_args() -> argparse.Namespace:
    """Parse and validate CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Experiment 02: Multinomial Sampling-Zero Null Simulation for CRLA Literacy Profiles."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the primary CRLA dataset CSV (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        required=True,
        help="Path to the authoritative Hellinger k-means cluster assignment CSV.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        required=True,
        help="Name of the school identifier column in --input.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        required=True,
        help="Name of the school identifier column in --assignments.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        required=True,
        help="Name of the cluster label column in --assignments.",
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=10000,
        help="Number of Monte Carlo multinomial replicates (default: 10000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for NumPy Generator (default: 42).",
    )
    parser.add_argument(
        "--minimum-n",
        type=int,
        default=12,
        help=(
            "Minimum n_test_takers filter applied ONLY if an authoritative assignment cohort "
            "is unavailable (default: 12)."
        ),
    )
    parser.add_argument(
        "--count-columns",
        nargs=5,
        type=str,
        default=None,
        metavar=("C1", "C2", "C3", "C4", "C5"),
        help=(
            "Optional 5 exact learner count columns in canonical order "
            "(Low Emerging, High Emerging, Developing, Transitioning, At Grade Level)."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root output directory (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def cramers_v_and_p(contingency_table: pd.DataFrame) -> tuple[float, float, float]:
    """Compute Cramér's V, chi-square statistic, and p-value from a 2D contingency table."""
    if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
        return float("nan"), float("nan"), float("nan")
    chi2, p_val, _, _ = chi2_contingency(contingency_table.to_numpy(), correction=False)
    n = contingency_table.to_numpy().sum()
    min_dim = min(contingency_table.shape) - 1
    if n <= 0 or min_dim <= 0:
        return float("nan"), float(chi2), float(p_val)
    v = float(np.sqrt(chi2 / (n * min_dim)))
    return v, float(chi2), float(p_val)


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """
    Apply Holm-Bonferroni step-down multiplicity correction to a 1D array of p-values.
    Returns adjusted p-values clipped to [0.0, 1.0] in the original input order.
    """
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    multipliers = np.arange(m, 0, -1, dtype=float)
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def sample_multinomial_sequential_binomial(
    rng: np.random.Generator,
    n_trials: np.ndarray,
    probs: np.ndarray,
) -> np.ndarray:
    """
    Exact vectorized multinomial sampling using sequential conditional binomial draws.

    For each school i with sample size n_i and probability vector (p_{i1}, ..., p_{i5}):
      X_{i1} ~ Binomial(n_i, p_{i1})
      X_{i2} | X_{i1} ~ Binomial(n_i - X_{i1}, p_{i2} / (1 - p_{i1}))
      ...
      X_{i5} = n_i - sum_{j=1}^4 X_{ij}

    Preserves exact joint multinomial dependence across all 5 components while allowing
    vectorization across all schools with heterogeneous n_i and p_{ij}.
    """
    n_schools, n_cats = probs.shape
    counts = np.zeros((n_schools, n_cats), dtype=np.int64)
    remaining_n = n_trials.astype(np.int64).copy()
    remaining_prob = np.ones(n_schools, dtype=np.float64)

    for j in range(n_cats - 1):
        p_j = probs[:, j]
        cond_p = np.zeros(n_schools, dtype=np.float64)
        valid_mask = (remaining_n > 0) & (remaining_prob > 0.0)
        cond_p[valid_mask] = np.clip(p_j[valid_mask] / remaining_prob[valid_mask], 0.0, 1.0)

        draw = rng.binomial(remaining_n, cond_p)
        counts[:, j] = draw
        remaining_n -= draw
        remaining_prob = np.maximum(0.0, remaining_prob - p_j)

    counts[:, -1] = remaining_n
    return counts


# ---------------------------------------------------------------------------
# Part A — Data Loading & Validation
# ---------------------------------------------------------------------------

def detect_composition_scale(
    comp_df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[str, float, float, float]:
    """
    Determine whether the five composition columns are encoded on the [0, 100]
    percentage scale or already on the [0, 1] proportion scale.

    Returns (scale_name, expected_row_sum, tolerance, divisor_to_proportion).
    Never silently renormalizes invalid compositions.
    """
    complete_rows = comp_df.dropna()
    if complete_rows.empty:
        raise ValueError("All rows have missing values in the five proficiency composition columns.")

    row_sums = complete_rows.sum(axis=1)
    median_sum = float(row_sums.median())
    min_sum = float(row_sums.min())
    max_sum = float(row_sums.max())

    logger.info(
        "Composition column raw row-sum diagnostics: min=%.6f, median=%.6f, max=%.6f",
        min_sum,
        median_sum,
        max_sum,
    )

    if abs(median_sum - 100.0) <= 5.0:
        logger.info("Detected [0, 100] percentage scale; dividing by 100.0 to obtain proportions.")
        return "percentage_0_to_100", 100.0, ROW_SUM_TOLERANCE_PCT, 100.0

    if abs(median_sum - 1.0) <= 0.05:
        logger.info(
            "Detected [0, 1] proportion scale in composition columns (median row sum = %.6f); "
            "using values directly as proportions without dividing by 100.",
            median_sum,
        )
        return "proportion_0_to_1", 1.0, ROW_SUM_TOLERANCE_PROP, 1.0

    raise ValueError(
        f"Unrecognized composition scale: median row sum is {median_sum:.6f} "
        f"(min={min_sum:.6f}, max={max_sum:.6f}), expected near 100.0 or 1.0."
    )


def load_and_validate_data(
    args: argparse.Namespace,
    logs_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """
    Load primary dataset and assignment file, validate IDs, sample sizes, cluster labels,
    and five-component compositions, and return the validated analysis cohort.
    """
    if not args.input.exists():
        raise FileNotFoundError(f"Primary input file not found: {args.input}")
    if not args.assignments.exists():
        raise FileNotFoundError(f"Assignments file not found: {args.assignments}")

    logger.info("Loading primary dataset from %s", args.input)
    df_raw = pd.read_csv(
        args.input,
        dtype={args.school_id_col: "string"},
        low_memory=False,
    )
    logger.info("Primary dataset rows loaded: %d", len(df_raw))

    logger.info("Loading Hellinger assignments from %s", args.assignments)
    df_assign_raw = pd.read_csv(
        args.assignments,
        dtype={args.assignment_id_col: "string"},
        low_memory=False,
    )
    logger.info("Assignment rows loaded: %d", len(df_assign_raw))

    # Verify required columns exist
    required_input_cols = [args.school_id_col, SAMPLE_SIZE_COL, *COMPOSITION_PERCENT_COLS]
    if args.count_columns is not None:
        required_input_cols.extend(args.count_columns)

    missing_input_cols = [c for c in required_input_cols if c not in df_raw.columns]
    if missing_input_cols:
        raise ValueError(f"Missing required columns in --input: {missing_input_cols}")

    required_assign_cols = [args.assignment_id_col, args.cluster_col]
    missing_assign_cols = [c for c in required_assign_cols if c not in df_assign_raw.columns]
    if missing_assign_cols:
        raise ValueError(f"Missing required columns in --assignments: {missing_assign_cols}")

    # Normalize IDs as stripped strings and validate uniqueness
    df_raw = df_raw.copy()
    df_assign_raw = df_assign_raw.copy()

    df_raw["_school_id"] = df_raw[args.school_id_col].astype("string").str.strip()
    df_assign_raw["_school_id"] = df_assign_raw[args.assignment_id_col].astype("string").str.strip()

    if df_raw["_school_id"].isna().any() or (df_raw["_school_id"] == "").any():
        n_bad = int((df_raw["_school_id"].isna() | (df_raw["_school_id"] == "")).sum())
        raise ValueError(f"Primary dataset contains {n_bad} missing/blank school IDs.")

    if df_assign_raw["_school_id"].isna().any() or (df_assign_raw["_school_id"] == "").any():
        n_bad = int((df_assign_raw["_school_id"].isna() | (df_assign_raw["_school_id"] == "")).sum())
        raise ValueError(f"Assignments file contains {n_bad} missing/blank school IDs.")

    dup_input_ids = df_raw["_school_id"][df_raw["_school_id"].duplicated()].unique().tolist()
    if dup_input_ids:
        raise ValueError(
            f"Primary dataset has {len(dup_input_ids)} duplicate school IDs (e.g., {dup_input_ids[:5]})."
        )

    dup_assign_ids = df_assign_raw["_school_id"][df_assign_raw["_school_id"].duplicated()].unique().tolist()
    if dup_assign_ids:
        raise ValueError(
            f"Assignments file has {len(dup_assign_ids)} duplicate school IDs (e.g., {dup_assign_ids[:5]})."
        )

    # Validate one-to-one join against authoritative assignment cohort
    assign_ids = set(df_assign_raw["_school_id"].tolist())
    input_ids = set(df_raw["_school_id"].tolist())

    missing_from_input = sorted(assign_ids - input_ids)
    unassigned_in_input = sorted(input_ids - assign_ids)

    if missing_from_input:
        raise ValueError(
            f"{len(missing_from_input)} school IDs in --assignments were not found in --input "
            f"(e.g., {missing_from_input[:5]}). Cannot proceed without complete cohort match."
        )

    logger.info(
        "Cohort alignment: %d authoritative assignment schools matched 1-to-1; "
        "%d unassigned schools in primary dataset excluded from cohort.",
        len(assign_ids),
        len(unassigned_in_input),
    )

    df_cohort = pd.merge(
        df_assign_raw[["_school_id", args.cluster_col]],
        df_raw,
        on="_school_id",
        how="inner",
        validate="one_to_one",
    )

    exclusion_records: list[dict[str, str]] = []
    for sid in unassigned_in_input:
        exclusion_records.append(
            {"school_id": sid, "reason": "Not present in authoritative assignment cohort"}
        )

    # Validate cluster assignments
    valid_mask = pd.Series(True, index=df_cohort.index)

    missing_cluster = df_cohort[args.cluster_col].isna() | (
        df_cohort[args.cluster_col].astype("string").str.strip() == ""
    )
    if missing_cluster.any():
        for sid in df_cohort.loc[missing_cluster, "_school_id"]:
            exclusion_records.append({"school_id": str(sid), "reason": "Missing cluster assignment"})
        valid_mask &= ~missing_cluster

    # Coerce numeric columns cleanly and check missingness
    numeric_cols = [SAMPLE_SIZE_COL, *COMPOSITION_PERCENT_COLS]
    if args.count_columns is not None:
        numeric_cols.extend(args.count_columns)

    for col in numeric_cols:
        df_cohort[col] = pd.to_numeric(df_cohort[col], errors="coerce")

    missing_numeric = df_cohort[numeric_cols].isna().any(axis=1)
    if missing_numeric.any():
        for sid in df_cohort.loc[missing_numeric, "_school_id"]:
            exclusion_records.append(
                {"school_id": str(sid), "reason": "Missing or non-numeric sample size / composition value"}
            )
        valid_mask &= ~missing_numeric

    # Validate positive integer sample sizes
    non_positive_n = df_cohort[SAMPLE_SIZE_COL] <= 0
    non_integer_n = (df_cohort[SAMPLE_SIZE_COL] % 1) != 0
    bad_n = valid_mask & (non_positive_n | non_integer_n)
    if bad_n.any():
        for sid in df_cohort.loc[bad_n, "_school_id"]:
            exclusion_records.append(
                {"school_id": str(sid), "reason": "Non-positive or non-integer n_test_takers"}
            )
        valid_mask &= ~bad_n

    # Detect whether composition columns are encoded in [0, 100] or [0, 1]
    scale_name, expected_sum, row_tol, scale_divisor = detect_composition_scale(
        df_cohort.loc[valid_mask, COMPOSITION_PERCENT_COLS], logger
    )

    comp_matrix = df_cohort[COMPOSITION_PERCENT_COLS]
    out_of_bounds = ((comp_matrix < 0.0) | (comp_matrix > expected_sum)).any(axis=1)
    bad_bounds = valid_mask & out_of_bounds
    if bad_bounds.any():
        for sid in df_cohort.loc[bad_bounds, "_school_id"]:
            exclusion_records.append(
                {
                    "school_id": str(sid),
                    "reason": f"Component value outside [0, {expected_sum:g}]",
                }
            )
        valid_mask &= ~bad_bounds

    row_sums = comp_matrix.sum(axis=1)
    bad_row_sum = valid_mask & ((row_sums - expected_sum).abs() > row_tol)
    if bad_row_sum.any():
        for sid, rsum in zip(
            df_cohort.loc[bad_row_sum, "_school_id"],
            row_sums.loc[bad_row_sum],
        ):
            exclusion_records.append(
                {
                    "school_id": str(sid),
                    "reason": (
                        f"Composition row sum {rsum:.6f} deviates from {expected_sum:g} "
                        f"beyond +/-{row_tol:g}"
                    ),
                }
            )
        valid_mask &= ~bad_row_sum

    # If optional count columns are provided, verify non-negative integers summing to n_test_takers
    if args.count_columns is not None:
        cnt_matrix = df_cohort[args.count_columns]
        bad_cnt = valid_mask & (
            (cnt_matrix < 0).any(axis=1)
            | ((cnt_matrix % 1) != 0).any(axis=1)
            | (cnt_matrix.sum(axis=1) != df_cohort[SAMPLE_SIZE_COL])
        )
        if bad_cnt.any():
            for sid in df_cohort.loc[bad_cnt, "_school_id"]:
                exclusion_records.append(
                    {
                        "school_id": str(sid),
                        "reason": "Exact count columns invalid or do not sum to n_test_takers",
                    }
                )
            valid_mask &= ~bad_cnt

    exclusions_df = pd.DataFrame(exclusion_records, columns=["school_id", "reason"])
    if len(exclusions_df) > 0:
        exclusions_path = logs_dir / "excluded_schools.csv"
        exclusions_df.to_csv(exclusions_path, index=False)
        reason_counts = Counter(exclusions_df["reason"].tolist())
        logger.info("Exclusion breakdown saved to %s: %s", exclusions_path, dict(reason_counts))

    df_valid = df_cohort.loc[valid_mask].copy()
    if df_valid.empty:
        raise ValueError(
            f"No valid schools remained after data validation. Check {logs_dir / 'excluded_schools.csv'}."
        )

    # Convert to [0, 1] proportions without silently renormalizing invalid rows
    df_valid[SAMPLE_SIZE_COL] = df_valid[SAMPLE_SIZE_COL].astype(np.int64)
    df_valid["_cluster"] = df_valid[args.cluster_col].astype("string").str.strip()

    prop_cols: list[str] = []
    for comp_col, short_key in zip(COMPOSITION_PERCENT_COLS, COMPONENT_SHORT_KEYS):
        p_col = f"prop_{short_key}"
        df_valid[p_col] = df_valid[comp_col].astype(np.float64) / scale_divisor
        prop_cols.append(p_col)

    # Sort clusters deterministically
    unique_clusters = df_valid["_cluster"].unique().tolist()
    try:
        unique_clusters = sorted(unique_clusters, key=lambda x: int(float(x)))
    except ValueError:
        unique_clusters = sorted(unique_clusters)

    df_valid["_cluster"] = pd.Categorical(df_valid["_cluster"], categories=unique_clusters, ordered=True)
    df_valid = df_valid.sort_values(["_cluster", "_school_id"]).reset_index(drop=True)

    # Zero indicators:
    # Use exact learner counts == 0 if supplied; otherwise exact 0.0 proportion.
    for j, (p_col, short_key) in enumerate(zip(prop_cols, COMPONENT_SHORT_KEYS)):
        z_col = f"zero_{short_key}"
        if args.count_columns is not None:
            df_valid[z_col] = (df_valid[args.count_columns[j]].astype(np.int64) == 0)
        else:
            df_valid[z_col] = (df_valid[p_col].astype(np.float64) == 0.0)

    zero_cols = [f"zero_{k}" for k in COMPONENT_SHORT_KEYS]
    df_valid["any_zero"] = df_valid[zero_cols].any(axis=1)
    df_valid["all_positive"] = ~df_valid["any_zero"]

    n_excluded_within_cohort = int((~valid_mask).sum())

    validation_summary = {
        "primary_dataset_rows": int(len(df_raw)),
        "assignment_cohort_rows": int(len(df_assign_raw)),
        "unassigned_primary_rows_excluded": int(len(unassigned_in_input)),
        "cohort_rows_excluded_validation": n_excluded_within_cohort,
        "validated_cohort_schools": int(len(df_valid)),
        "total_pooled_learners": int(df_valid[SAMPLE_SIZE_COL].sum()),
        "clusters_detected": [str(c) for c in unique_clusters],
        "detected_composition_scale": scale_name,
        "scale_divisor_applied": scale_divisor,
        "used_exact_count_columns": args.count_columns is not None,
        "minimum_n_fallback_applied": False,
        "observed_min_n_test_takers": int(df_valid[SAMPLE_SIZE_COL].min()),
        "observed_median_n_test_takers": float(df_valid[SAMPLE_SIZE_COL].median()),
        "observed_max_n_test_takers": int(df_valid[SAMPLE_SIZE_COL].max()),
        "max_abs_prop_row_sum_deviation": float((df_valid[prop_cols].sum(axis=1) - 1.0).abs().max()),
    }

    logger.info(
        "Validated cohort: %d schools (%d excluded within cohort), %d total learners across %d clusters: %s",
        validation_summary["validated_cohort_schools"],
        n_excluded_within_cohort,
        validation_summary["total_pooled_learners"],
        len(unique_clusters),
        [str(c) for c in unique_clusters],
    )
    if n_excluded_within_cohort > 0:
        logger.warning(
            "Excluded %d cohort schools during validation; see %s",
            n_excluded_within_cohort,
            logs_dir / "excluded_schools.csv",
        )

    return df_valid, validation_summary, exclusions_df


# ---------------------------------------------------------------------------
# Parts B & C — Cluster Compositions & Theoretical Marginal Zero Expectations
# ---------------------------------------------------------------------------

def estimate_cluster_compositions_and_expectations(
    df_valid: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """
    Part B: Estimate pooled sample-size-weighted proficiency composition p_{cj} per cluster.
    Part C: Compute theoretical marginal zero probabilities P(X_{ij}=0) = (1 - p_{cj})^{n_i}
            and expected zero counts per cluster and component.
    """
    clusters = [str(c) for c in df_valid["_cluster"].cat.categories]
    prop_cols = [f"prop_{k}" for k in COMPONENT_SHORT_KEYS]

    fitted_compositions: dict[str, Any] = {
        "estimation_formula": "p_{cj} = sum_{i in c} (n_i * p_{ij}) / sum_{i in c} n_i",
        "clusters": {},
    }

    obs_rows: list[dict[str, Any]] = []
    exp_rows: list[dict[str, Any]] = []

    for cluster_id in clusters:
        sub = df_valid[df_valid["_cluster"] == cluster_id]
        n_schools = int(len(sub))
        n_vec = sub[SAMPLE_SIZE_COL].to_numpy(dtype=np.float64)
        total_learners = float(n_vec.sum())

        p_mat = sub[prop_cols].to_numpy(dtype=np.float64)
        weighted_learners_per_band = (n_vec[:, None] * p_mat).sum(axis=0)
        p_c = weighted_learners_per_band / total_learners

        prob_sum = float(p_c.sum())
        if abs(prob_sum - 1.0) > PROB_SUM_TOLERANCE:
            raise ValueError(
                f"Estimated pooled probabilities for cluster '{cluster_id}' sum to {prob_sum:.8f}, "
                f"exceeding tolerance +/-{PROB_SUM_TOLERANCE}."
            )
        p_c = p_c / p_c.sum()

        fitted_compositions["clusters"][cluster_id] = {
            "n_schools": n_schools,
            "pooled_learners": int(round(total_learners)),
            "mean_school_size": float(n_vec.mean()),
            "median_school_size": float(np.median(n_vec)),
            "probabilities": {
                label: float(prob) for label, prob in zip(COMPONENT_LABELS, p_c)
            },
            "percentages": {
                label: float(prob * 100.0) for label, prob in zip(COMPONENT_LABELS, p_c)
            },
            "probability_sum": float(p_c.sum()),
        }

        logger.info(
            "Cluster %s (N=%d schools, %d learners) pooled probabilities: %s",
            cluster_id,
            n_schools,
            int(round(total_learners)),
            {k: round(float(v), 5) for k, v in zip(COMPONENT_SHORT_KEYS, p_c)},
        )

        # Component-level observed and theoretical expected zeros
        for j, (label, short_key) in enumerate(zip(COMPONENT_LABELS, COMPONENT_SHORT_KEYS)):
            z_col = f"zero_{short_key}"
            obs_zero_count = int(sub[z_col].sum())
            obs_zero_pct = (obs_zero_count / n_schools) * 100.0

            # P(X_{ij} = 0) = (1 - p_{cj})^{n_i}
            school_zero_probs = np.power(1.0 - p_c[j], n_vec)
            exp_zero_count = float(school_zero_probs.sum())
            exp_zero_pct = (exp_zero_count / n_schools) * 100.0

            obs_rows.append(
                {
                    "cluster": cluster_id,
                    "component": label,
                    "component_key": short_key,
                    "n_schools": n_schools,
                    "pooled_learners": int(round(total_learners)),
                    "pooled_probability": float(p_c[j]),
                    "observed_zero_count": obs_zero_count,
                    "observed_zero_pct": obs_zero_pct,
                }
            )
            exp_rows.append(
                {
                    "cluster": cluster_id,
                    "component": label,
                    "component_key": short_key,
                    "n_schools": n_schools,
                    "pooled_learners": int(round(total_learners)),
                    "pooled_probability": float(p_c[j]),
                    "expected_zero_count": exp_zero_count,
                    "expected_zero_pct": exp_zero_pct,
                }
            )

        # Any-zero and all-positive observed and exact inclusion-exclusion expected values
        obs_any_zero_count = int(sub["any_zero"].sum())
        obs_all_pos_count = int(sub["all_positive"].sum())

        school_any_zero_prob = np.zeros(n_schools, dtype=np.float64)
        for mask_int in range(1, 32):
            bits = [(mask_int >> bit) & 1 for bit in range(5)]
            subset_size = sum(bits)
            subset_prob_sum = sum(p_c[bit] for bit, active in enumerate(bits) if active)
            sign = 1.0 if (subset_size % 2 == 1) else -1.0
            school_any_zero_prob += sign * np.power(np.maximum(0.0, 1.0 - subset_prob_sum), n_vec)

        school_any_zero_prob = np.clip(school_any_zero_prob, 0.0, 1.0)
        exp_any_zero_count = float(school_any_zero_prob.sum())
        exp_all_pos_count = float((1.0 - school_any_zero_prob).sum())

        obs_rows.append(
            {
                "cluster": cluster_id,
                "component": "Any Zero (>=1 band zero)",
                "component_key": "any_zero",
                "n_schools": n_schools,
                "pooled_learners": int(round(total_learners)),
                "pooled_probability": float("nan"),
                "observed_zero_count": obs_any_zero_count,
                "observed_zero_pct": (obs_any_zero_count / n_schools) * 100.0,
            }
        )
        exp_rows.append(
            {
                "cluster": cluster_id,
                "component": "Any Zero (>=1 band zero)",
                "component_key": "any_zero",
                "n_schools": n_schools,
                "pooled_learners": int(round(total_learners)),
                "pooled_probability": float("nan"),
                "expected_zero_count": exp_any_zero_count,
                "expected_zero_pct": (exp_any_zero_count / n_schools) * 100.0,
            }
        )

        obs_rows.append(
            {
                "cluster": cluster_id,
                "component": "All Five Components Positive",
                "component_key": "all_positive",
                "n_schools": n_schools,
                "pooled_learners": int(round(total_learners)),
                "pooled_probability": float("nan"),
                "observed_zero_count": obs_all_pos_count,
                "observed_zero_pct": (obs_all_pos_count / n_schools) * 100.0,
            }
        )
        exp_rows.append(
            {
                "cluster": cluster_id,
                "component": "All Five Components Positive",
                "component_key": "all_positive",
                "n_schools": n_schools,
                "pooled_learners": int(round(total_learners)),
                "pooled_probability": float("nan"),
                "expected_zero_count": exp_all_pos_count,
                "expected_zero_pct": (exp_all_pos_count / n_schools) * 100.0,
            }
        )

    obs_df = pd.DataFrame(obs_rows)
    exp_df = pd.DataFrame(exp_rows)
    return fitted_compositions, obs_df, exp_df


# ---------------------------------------------------------------------------
# Part D & E — Full Multinomial Simulation & Inference Summaries
# ---------------------------------------------------------------------------

def run_multinomial_simulation(
    df_valid: pd.DataFrame,
    fitted_compositions: dict[str, Any],
    obs_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    n_simulations: int,
    random_state: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Part D: Incrementally simulate B full 5-category multinomial datasets preserving each
            school's actual n_test_takers and cluster membership.
    Part E: Summarize simulated medians, 95% prediction intervals, observed-minus-expected
            differences, Monte Carlo upper-tail p-values, and Holm-adjusted p-values.
    """
    if n_simulations < 1:
        raise ValueError("--n-simulations must be >= 1.")

    rng = np.random.default_rng(random_state)
    clusters = [str(c) for c in df_valid["_cluster"].cat.categories]
    n_clusters = len(clusters)
    n_schools_total = len(df_valid)

    n_trials = df_valid[SAMPLE_SIZE_COL].to_numpy(dtype=np.int64)
    school_probs = np.zeros((n_schools_total, 5), dtype=np.float64)
    cluster_indices: dict[str, np.ndarray] = {}

    for cluster_id in clusters:
        mask = (df_valid["_cluster"] == cluster_id).to_numpy()
        cluster_indices[cluster_id] = np.where(mask)[0]
        p_vec = np.array(
            [fitted_compositions["clusters"][cluster_id]["probabilities"][lbl] for lbl in COMPONENT_LABELS],
            dtype=np.float64,
        )
        school_probs[mask, :] = p_vec[None, :]

    sim_comp_zeros = np.zeros((n_simulations, n_clusters, 5), dtype=np.int32)
    sim_any_zeros = np.zeros((n_simulations, n_clusters), dtype=np.int32)
    sim_all_pos = np.zeros((n_simulations, n_clusters), dtype=np.int32)

    sim_cohort_any_zeros = np.zeros(n_simulations, dtype=np.int32)
    sim_cohort_all_pos = np.zeros(n_simulations, dtype=np.int32)

    logger.info(
        "Starting incremental multinomial simulation: B=%d replicates, N=%d schools, seed=%d",
        n_simulations,
        n_schools_total,
        random_state,
    )

    log_interval = max(1, n_simulations // 10)
    for b in range(n_simulations):
        counts = sample_multinomial_sequential_binomial(rng, n_trials, school_probs)
        zero_mat = (counts == 0)
        any_zero_vec = zero_mat.any(axis=1)

        sim_cohort_any_zeros[b] = int(any_zero_vec.sum())
        sim_cohort_all_pos[b] = int((~any_zero_vec).sum())

        for c_idx, cluster_id in enumerate(clusters):
            idx = cluster_indices[cluster_id]
            sim_comp_zeros[b, c_idx, :] = zero_mat[idx, :].sum(axis=0)
            n_any = int(any_zero_vec[idx].sum())
            sim_any_zeros[b, c_idx] = n_any
            sim_all_pos[b, c_idx] = len(idx) - n_any

        if (b + 1) % log_interval == 0 or (b + 1) == n_simulations:
            logger.info("Completed %d / %d replicates (%.0f%%)", b + 1, n_simulations, 100.0 * (b + 1) / n_simulations)

    comp_records: list[dict[str, Any]] = []
    for c_idx, cluster_id in enumerate(clusters):
        n_schools = len(cluster_indices[cluster_id])
        for j, (label, short_key) in enumerate(zip(COMPONENT_LABELS, COMPONENT_SHORT_KEYS)):
            obs_row = obs_df[
                (obs_df["cluster"] == cluster_id) & (obs_df["component_key"] == short_key)
            ].iloc[0]
            exp_row = exp_df[
                (exp_df["cluster"] == cluster_id) & (exp_df["component_key"] == short_key)
            ].iloc[0]

            obs_cnt = int(obs_row["observed_zero_count"])
            obs_pct = float(obs_row["observed_zero_pct"])
            exp_cnt = float(exp_row["expected_zero_count"])
            exp_pct = float(exp_row["expected_zero_pct"])
            pooled_prob = float(obs_row["pooled_probability"])

            sim_dist = sim_comp_zeros[:, c_idx, j]
            sim_median = float(np.median(sim_dist))
            sim_mean = float(np.mean(sim_dist))
            sim_sd = float(np.std(sim_dist, ddof=1)) if n_simulations > 1 else 0.0
            pi_low, pi_high = np.percentile(sim_dist, [2.5, 97.5])

            diff_cnt = float(obs_cnt - exp_cnt)
            diff_pct = float(obs_pct - exp_pct)
            ratio_obs_exp = float(obs_cnt / exp_cnt) if exp_cnt > 0 else float("nan")

            n_ge = int(np.sum(sim_dist >= obs_cnt))
            p_upper = float((1 + n_ge) / (n_simulations + 1))

            comp_records.append(
                {
                    "cluster": cluster_id,
                    "component": label,
                    "component_key": short_key,
                    "n_schools": n_schools,
                    "pooled_learners": int(obs_row["pooled_learners"]),
                    "pooled_probability": pooled_prob,
                    "observed_zero_count": obs_cnt,
                    "observed_zero_pct": obs_pct,
                    "expected_zero_count": exp_cnt,
                    "expected_zero_pct": exp_pct,
                    "sim_mean_zero_count": sim_mean,
                    "sim_sd_zero_count": sim_sd,
                    "sim_median_zero_count": sim_median,
                    "sim_median_zero_pct": (sim_median / n_schools) * 100.0,
                    "pi_95_lower_count": float(pi_low),
                    "pi_95_upper_count": float(pi_high),
                    "pi_95_lower_pct": (float(pi_low) / n_schools) * 100.0,
                    "pi_95_upper_pct": (float(pi_high) / n_schools) * 100.0,
                    "obs_minus_exp_count": diff_cnt,
                    "obs_minus_exp_pct": diff_pct,
                    "obs_to_exp_ratio": ratio_obs_exp,
                    "mc_exceedances": n_ge,
                    "n_simulations": n_simulations,
                    "p_value_upper": p_upper,
                }
            )

    comp_results_df = pd.DataFrame(comp_records)

    family_size = len(comp_results_df)
    comp_results_df["holm_family_size"] = family_size
    comp_results_df["p_value_holm"] = holm_bonferroni(comp_results_df["p_value_upper"].to_numpy())
    comp_results_df["significant_holm_0_05"] = comp_results_df["p_value_holm"] < 0.05
    comp_results_df["exceeds_95_pi_upper"] = (
        comp_results_df["observed_zero_count"] > comp_results_df["pi_95_upper_count"]
    )
    comp_results_df["below_95_pi_lower"] = (
        comp_results_df["observed_zero_count"] < comp_results_df["pi_95_lower_count"]
    )

    any_zero_records: list[dict[str, Any]] = []
    for c_idx, cluster_id in enumerate(clusters):
        n_schools = len(cluster_indices[cluster_id])
        for metric_key, metric_label, sim_arr in [
            ("any_zero", "Any Zero (>=1 band zero)", sim_any_zeros[:, c_idx]),
            ("all_positive", "All Five Components Positive", sim_all_pos[:, c_idx]),
        ]:
            obs_row = obs_df[
                (obs_df["cluster"] == cluster_id) & (obs_df["component_key"] == metric_key)
            ].iloc[0]
            exp_row = exp_df[
                (exp_df["cluster"] == cluster_id) & (exp_df["component_key"] == metric_key)
            ].iloc[0]

            obs_cnt = int(obs_row["observed_zero_count"])
            obs_pct = float(obs_row["observed_zero_pct"])
            exp_cnt = float(exp_row["expected_zero_count"])
            exp_pct = float(exp_row["expected_zero_pct"])

            sim_median = float(np.median(sim_arr))
            sim_mean = float(np.mean(sim_arr))
            sim_sd = float(np.std(sim_arr, ddof=1)) if n_simulations > 1 else 0.0
            pi_low, pi_high = np.percentile(sim_arr, [2.5, 97.5])

            n_ge = int(np.sum(sim_arr >= obs_cnt))
            p_upper = float((1 + n_ge) / (n_simulations + 1))

            any_zero_records.append(
                {
                    "scope": f"Cluster {cluster_id}",
                    "cluster": cluster_id,
                    "metric": metric_label,
                    "metric_key": metric_key,
                    "n_schools": n_schools,
                    "pooled_learners": int(obs_row["pooled_learners"]),
                    "observed_count": obs_cnt,
                    "observed_pct": obs_pct,
                    "expected_count": exp_cnt,
                    "expected_pct": exp_pct,
                    "sim_mean_count": sim_mean,
                    "sim_sd_count": sim_sd,
                    "sim_median_count": sim_median,
                    "sim_median_pct": (sim_median / n_schools) * 100.0,
                    "pi_95_lower_count": float(pi_low),
                    "pi_95_upper_count": float(pi_high),
                    "pi_95_lower_pct": (float(pi_low) / n_schools) * 100.0,
                    "pi_95_upper_pct": (float(pi_high) / n_schools) * 100.0,
                    "obs_minus_exp_count": float(obs_cnt - exp_cnt),
                    "obs_minus_exp_pct": float(obs_pct - exp_pct),
                    "mc_exceedances": n_ge,
                    "n_simulations": n_simulations,
                    "p_value_upper": p_upper,
                }
            )

    for metric_key, metric_label, sim_arr in [
        ("any_zero", "Any Zero (>=1 band zero)", sim_cohort_any_zeros),
        ("all_positive", "All Five Components Positive", sim_cohort_all_pos),
    ]:
        sub_obs = obs_df[obs_df["component_key"] == metric_key]
        sub_exp = exp_df[exp_df["component_key"] == metric_key]
        obs_cnt = int(sub_obs["observed_zero_count"].sum())
        exp_cnt = float(sub_exp["expected_zero_count"].sum())
        obs_pct = (obs_cnt / n_schools_total) * 100.0
        exp_pct = (exp_cnt / n_schools_total) * 100.0

        sim_median = float(np.median(sim_arr))
        sim_mean = float(np.mean(sim_arr))
        sim_sd = float(np.std(sim_arr, ddof=1)) if n_simulations > 1 else 0.0
        pi_low, pi_high = np.percentile(sim_arr, [2.5, 97.5])
        n_ge = int(np.sum(sim_arr >= obs_cnt))
        p_upper = float((1 + n_ge) / (n_simulations + 1))

        any_zero_records.append(
            {
                "scope": "All Clusters Combined",
                "cluster": "ALL",
                "metric": metric_label,
                "metric_key": metric_key,
                "n_schools": n_schools_total,
                "pooled_learners": int(df_valid[SAMPLE_SIZE_COL].sum()),
                "observed_count": obs_cnt,
                "observed_pct": obs_pct,
                "expected_count": exp_cnt,
                "expected_pct": exp_pct,
                "sim_mean_count": sim_mean,
                "sim_sd_count": sim_sd,
                "sim_median_count": sim_median,
                "sim_median_pct": (sim_median / n_schools_total) * 100.0,
                "pi_95_lower_count": float(pi_low),
                "pi_95_upper_count": float(pi_high),
                "pi_95_lower_pct": (float(pi_low) / n_schools_total) * 100.0,
                "pi_95_upper_pct": (float(pi_high) / n_schools_total) * 100.0,
                "obs_minus_exp_count": float(obs_cnt - exp_cnt),
                "obs_minus_exp_pct": float(obs_pct - exp_pct),
                "mc_exceedances": n_ge,
                "n_simulations": n_simulations,
                "p_value_upper": p_upper,
            }
        )

    any_zero_df = pd.DataFrame(any_zero_records)

    association_diagnostics: dict[str, Any] = {}
    if len(clusters) >= 2:
        for indicator_col, label in [
            ("any_zero", "Any Zero (>=1 band zero)"),
            ("all_positive", "All Five Components Positive"),
            *[(f"zero_{k}", f"{lbl} Zero") for k, lbl in zip(COMPONENT_SHORT_KEYS, COMPONENT_LABELS)],
        ]:
            ct = pd.crosstab(df_valid["_cluster"], df_valid[indicator_col])
            v_obs, chi2_obs, p_chi2 = cramers_v_and_p(ct)
            association_diagnostics[indicator_col] = {
                "label": label,
                "observed_cramers_v": v_obs,
                "observed_chi2": chi2_obs,
                "observed_chi2_p_value": p_chi2,
            }

    unified_rows: list[dict[str, Any]] = []
    for _, r in comp_results_df.iterrows():
        unified_rows.append(
            {
                "category_type": "Proficiency Component",
                "cluster": r["cluster"],
                "indicator": r["component"],
                "indicator_key": r["component_key"],
                "n_schools": int(r["n_schools"]),
                "pooled_learners": int(r["pooled_learners"]),
                "pooled_probability": r["pooled_probability"],
                "observed_count": int(r["observed_zero_count"]),
                "observed_pct": r["observed_zero_pct"],
                "expected_count": r["expected_zero_count"],
                "expected_pct": r["expected_zero_pct"],
                "sim_median_count": r["sim_median_zero_count"],
                "pi_95_lower_count": r["pi_95_lower_count"],
                "pi_95_upper_count": r["pi_95_upper_count"],
                "obs_minus_exp_count": r["obs_minus_exp_count"],
                "obs_minus_exp_pct": r["obs_minus_exp_pct"],
                "p_value_upper": r["p_value_upper"],
                "p_value_holm": r["p_value_holm"],
                "significant_holm_0_05": bool(r["significant_holm_0_05"]),
            }
        )
    for _, r in any_zero_df.iterrows():
        unified_rows.append(
            {
                "category_type": "Aggregate Zero Status",
                "cluster": r["cluster"],
                "indicator": r["metric"],
                "indicator_key": r["metric_key"],
                "n_schools": int(r["n_schools"]),
                "pooled_learners": int(r["pooled_learners"]),
                "pooled_probability": np.nan,
                "observed_count": int(r["observed_count"]),
                "observed_pct": r["observed_pct"],
                "expected_count": r["expected_count"],
                "expected_pct": r["expected_pct"],
                "sim_median_count": r["sim_median_count"],
                "pi_95_lower_count": r["pi_95_lower_count"],
                "pi_95_upper_count": r["pi_95_upper_count"],
                "obs_minus_exp_count": r["obs_minus_exp_count"],
                "obs_minus_exp_pct": r["obs_minus_exp_pct"],
                "p_value_upper": r["p_value_upper"],
                "p_value_holm": np.nan,
                "significant_holm_0_05": pd.NA,
            }
        )
    simulation_summary_df = pd.DataFrame(unified_rows)

    adjusted_p_df = comp_results_df[
        [
            "cluster",
            "component",
            "component_key",
            "observed_zero_count",
            "expected_zero_count",
            "obs_minus_exp_count",
            "mc_exceedances",
            "n_simulations",
            "p_value_upper",
            "holm_family_size",
            "p_value_holm",
            "significant_holm_0_05",
        ]
    ].sort_values(["p_value_holm", "p_value_upper", "cluster", "component"]).reset_index(drop=True)
    adjusted_p_df["holm_rank"] = np.arange(1, len(adjusted_p_df) + 1)
    adjusted_p_df["test_family_definition"] = (
        f"All {family_size} cluster-by-proficiency-band upper-tail tests "
        f"(H1: observed zero count > multinomial null expectation)"
    )

    return {
        "clusters": clusters,
        "comp_results_df": comp_results_df,
        "any_zero_df": any_zero_df,
        "simulation_summary_df": simulation_summary_df,
        "adjusted_p_df": adjusted_p_df,
        "sim_comp_zeros": sim_comp_zeros,
        "sim_any_zeros": sim_any_zeros,
        "sim_cohort_any_zeros": sim_cohort_any_zeros,
        "association_diagnostics": association_diagnostics,
    }


# ---------------------------------------------------------------------------
# Visualizations (Matplotlib Only, 300 DPI)
# ---------------------------------------------------------------------------

def generate_figures(
    sim_out: dict[str, Any],
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate the four required publication-quality figures at 300 DPI using Matplotlib."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    clusters: list[str] = sim_out["clusters"]
    comp_df: pd.DataFrame = sim_out["comp_results_df"]
    any_df: pd.DataFrame = sim_out["any_zero_df"]
    sim_comp_zeros: np.ndarray = sim_out["sim_comp_zeros"]
    sim_any_zeros: np.ndarray = sim_out["sim_any_zeros"]
    sim_cohort_any_zeros: np.ndarray = sim_out["sim_cohort_any_zeros"]

    n_clusters = len(clusters)
    saved_files: list[str] = []

    # -----------------------------------------------------------------------
    # Figure 1: Observed vs. Theoretical Expected Zero Rates (%)
    # -----------------------------------------------------------------------
    fig1, axes1 = plt.subplots(
        1,
        n_clusters,
        figsize=(6.2 * n_clusters, 4.8),
        squeeze=False,
        sharey=True,
    )
    x = np.arange(len(COMPONENT_LABELS))
    bar_width = 0.36

    for idx, cluster_id in enumerate(clusters):
        ax = axes1[0, idx]
        sub = comp_df[comp_df["cluster"] == cluster_id].set_index("component").loc[COMPONENT_LABELS]

        obs_pct = sub["observed_zero_pct"].to_numpy()
        exp_pct = sub["expected_zero_pct"].to_numpy()
        pi_low_pct = sub["pi_95_lower_pct"].to_numpy()
        pi_high_pct = sub["pi_95_upper_pct"].to_numpy()

        ax.bar(
            x - bar_width / 2,
            obs_pct,
            width=bar_width,
            label="Observed Zero %",
            color="#1f4e78",
            edgecolor="black",
            linewidth=0.6,
        )
        ax.bar(
            x + bar_width / 2,
            exp_pct,
            width=bar_width,
            label="Multinomial Expected Zero %",
            color="#9dc3e6",
            edgecolor="black",
            linewidth=0.6,
        )
        yerr_low = np.maximum(0.0, exp_pct - pi_low_pct)
        yerr_high = np.maximum(0.0, pi_high_pct - exp_pct)
        ax.errorbar(
            x + bar_width / 2,
            exp_pct,
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.1,
            capsize=3,
            label="95% Prediction Interval" if idx == 0 else None,
        )

        ax.set_title(f"Cluster {cluster_id} (N = {int(sub['n_schools'].iloc[0])} schools)")
        ax.set_xticks(x)
        ax.set_xticklabels(COMPONENT_LABELS, rotation=22, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if idx == 0:
            ax.set_ylabel("Schools with Zero Learners (%)")
            ax.legend(loc="upper right", frameon=True)

    fig1.suptitle(
        "Observed vs. Multinomial Expected Zero Percentages by Cluster and Proficiency Band",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig1.tight_layout(rect=[0, 0, 1, 0.94])
    f1_path = figures_dir / "observed_expected_zero_rates.png"
    fig1.savefig(f1_path, dpi=300)
    plt.close(fig1)
    saved_files.append(f1_path.name)

    # -----------------------------------------------------------------------
    # Figure 2: Separate Simulation Distributions by Component & Cluster
    # -----------------------------------------------------------------------
    fig2, axes2 = plt.subplots(
        n_clusters,
        5,
        figsize=(16.5, 3.6 * n_clusters),
        squeeze=False,
    )

    for c_idx, cluster_id in enumerate(clusters):
        for j, (label, short_key) in enumerate(zip(COMPONENT_LABELS, COMPONENT_SHORT_KEYS)):
            ax = axes2[c_idx, j]
            row = comp_df[
                (comp_df["cluster"] == cluster_id) & (comp_df["component_key"] == short_key)
            ].iloc[0]
            sim_vals = sim_comp_zeros[:, c_idx, j]
            obs_val = int(row["observed_zero_count"])
            exp_val = float(row["expected_zero_count"])
            pi_lo = float(row["pi_95_lower_count"])
            pi_hi = float(row["pi_95_upper_count"])
            p_holm = float(row["p_value_holm"])

            min_bin = int(min(sim_vals.min(), obs_val))
            max_bin = int(max(sim_vals.max(), obs_val))
            n_bins = min(35, max(10, max_bin - min_bin + 1))

            ax.hist(
                sim_vals,
                bins=n_bins,
                color="#b4c7e7",
                edgecolor="#44546a",
                linewidth=0.5,
                alpha=0.85,
                label="Simulated Null",
            )
            ax.axvspan(pi_lo, pi_hi, color="#d9e1f2", alpha=0.45, zorder=0, label="95% PI")
            ax.axvline(exp_val, color="#2e75b6", linestyle="--", linewidth=1.4, label="Expected")
            ax.axvline(obs_val, color="#c00000", linestyle="-", linewidth=1.8, label="Observed")

            ax.set_title(
                f"Cluster {cluster_id}: {label}\n"
                f"Obs={obs_val}, Exp={exp_val:.1f}, p_Holm={p_holm:.4f}",
                fontsize=9.5,
            )
            ax.set_xlabel("Zero-Count Schools")
            if j == 0:
                ax.set_ylabel("Simulation Replicates")
            ax.grid(axis="y", linestyle=":", alpha=0.4)
            if c_idx == 0 and j == 4:
                ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig2.suptitle(
        "Multinomial Null Simulation Distributions vs. Observed Zero Counts by Component",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    f2_path = figures_dir / "simulation_distributions.png"
    fig2.savefig(f2_path, dpi=300)
    plt.close(fig2)
    saved_files.append(f2_path.name)

    # -----------------------------------------------------------------------
    # Figure 3: Any-Zero Observed vs. Simulated Distribution
    # -----------------------------------------------------------------------
    n_panels_any = n_clusters + 1
    fig3, axes3 = plt.subplots(
        1,
        n_panels_any,
        figsize=(5.3 * n_panels_any, 4.4),
        squeeze=False,
    )

    panel_specs: list[tuple[str, str, np.ndarray]] = [
        (f"Cluster {cid}", cid, sim_any_zeros[:, idx]) for idx, cid in enumerate(clusters)
    ] + [("All Clusters Combined", "ALL", sim_cohort_any_zeros)]

    for p_idx, (title_prefix, cl_key, sim_arr) in enumerate(panel_specs):
        ax = axes3[0, p_idx]
        row = any_df[(any_df["cluster"] == cl_key) & (any_df["metric_key"] == "any_zero")].iloc[0]
        obs_val = int(row["observed_count"])
        exp_val = float(row["expected_count"])
        pi_lo = float(row["pi_95_lower_count"])
        pi_hi = float(row["pi_95_upper_count"])
        p_up = float(row["p_value_upper"])

        min_bin = int(min(sim_arr.min(), obs_val))
        max_bin = int(max(sim_arr.max(), obs_val))
        n_bins = min(35, max(12, max_bin - min_bin + 1))

        ax.hist(
            sim_arr,
            bins=n_bins,
            color="#a9d18e",
            edgecolor="#385723",
            linewidth=0.5,
            alpha=0.85,
            label="Simulated Null",
        )
        ax.axvspan(pi_lo, pi_hi, color="#e2efda", alpha=0.5, zorder=0, label="95% Prediction Interval")
        ax.axvline(exp_val, color="#2f5597", linestyle="--", linewidth=1.5, label=f"Expected ({exp_val:.1f})")
        ax.axvline(obs_val, color="#c00000", linestyle="-", linewidth=2.0, label=f"Observed ({obs_val})")

        ax.set_title(
            f"{title_prefix} — Any-Zero Schools\n"
            f"Obs={obs_val} ({row['observed_pct']:.1f}%), Exp={exp_val:.1f} ({row['expected_pct']:.1f}%), p={p_up:.4f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Schools with >= 1 Zero Band")
        if p_idx == 0:
            ax.set_ylabel("Simulation Replicates")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig3.suptitle(
        "Any-Zero School Counts: Observed vs. Full Multinomial Simulation",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig3.tight_layout(rect=[0, 0, 1, 0.93])
    f3_path = figures_dir / "any_zero_simulation.png"
    fig3.savefig(f3_path, dpi=300)
    plt.close(fig3)
    saved_files.append(f3_path.name)

    # -----------------------------------------------------------------------
    # Figure 4: Observed-Minus-Expected Component Heatmap
    # -----------------------------------------------------------------------
    pivot_diff_pct = (
        comp_df.pivot(index="cluster", columns="component", values="obs_minus_exp_pct")
        .reindex(index=clusters, columns=COMPONENT_LABELS)
    )
    pivot_diff_cnt = (
        comp_df.pivot(index="cluster", columns="component", values="obs_minus_exp_count")
        .reindex(index=clusters, columns=COMPONENT_LABELS)
    )
    pivot_holm = (
        comp_df.pivot(index="cluster", columns="component", values="p_value_holm")
        .reindex(index=clusters, columns=COMPONENT_LABELS)
    )

    matrix_pct = pivot_diff_pct.to_numpy(dtype=float)
    vmax = max(1.0, float(np.nanmax(np.abs(matrix_pct))))

    fig4, ax4 = plt.subplots(figsize=(9.5, max(3.6, 1.45 * n_clusters + 1.8)))
    im = ax4.imshow(matrix_pct, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax4.set_xticks(np.arange(len(COMPONENT_LABELS)))
    ax4.set_xticklabels(COMPONENT_LABELS, rotation=20, ha="right")
    ax4.set_yticks(np.arange(len(clusters)))
    ax4.set_yticklabels([f"Cluster {c}" for c in clusters])

    for i in range(len(clusters)):
        for j in range(len(COMPONENT_LABELS)):
            d_pct = matrix_pct[i, j]
            d_cnt = pivot_diff_cnt.to_numpy(dtype=float)[i, j]
            p_h = pivot_holm.to_numpy(dtype=float)[i, j]
            sig_marker = "*" if p_h < 0.05 else ""
            text_color = "white" if abs(d_pct) > 0.6 * vmax else "black"
            ax4.text(
                j,
                i,
                f"{d_pct:+.2f} pp{sig_marker}\n({d_cnt:+.1f} schools)\np_Holm={p_h:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5,
                fontweight="bold" if p_h < 0.05 else "normal",
            )

    cbar = fig4.colorbar(im, ax=ax4, fraction=0.03, pad=0.03)
    cbar.set_label("Observed minus Expected Zero Rate (percentage points)")
    ax4.set_title(
        "Observed minus Multinomial Expected Zero Rates by Cluster and Proficiency Band\n"
        "(* indicates Holm-adjusted upper-tail p < 0.05 across all cluster-band tests)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    fig4.tight_layout()
    f4_path = figures_dir / "component_zero_heatmap.png"
    fig4.savefig(f4_path, dpi=300)
    plt.close(fig4)
    saved_files.append(f4_path.name)

    logger.info("Saved %d figures at 300 DPI to %s", len(saved_files), figures_dir)
    return saved_files


# ---------------------------------------------------------------------------
# Diagnostics & Automated Factual Interpretation Summary
# ---------------------------------------------------------------------------

def build_interpretation_summary(
    validation_summary: dict[str, Any],
    fitted_compositions: dict[str, Any],
    sim_out: dict[str, Any],
) -> str:
    """
    Generate a factual, non-speculative interpretation report grounded strictly in
    the observed vs. multinomial simulation diagnostics.
    """
    comp_df: pd.DataFrame = sim_out["comp_results_df"]
    any_df: pd.DataFrame = sim_out["any_zero_df"]
    assoc: dict[str, Any] = sim_out["association_diagnostics"]
    clusters: list[str] = sim_out["clusters"]

    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("EXPERIMENT 02 — MULTINOMIAL SAMPLING-ZERO NULL SIMULATION: INTERPRETATION SUMMARY")
    lines.append("=" * 84)
    lines.append("")

    # 1. Cohort & Theoretical Context
    lines.append("1. COHORT OVERVIEW AND SAMPLING-ZERO MECHANISM")
    lines.append(
        f"- Validated cohort size: {validation_summary['validated_cohort_schools']} schools "
        f"({validation_summary['total_pooled_learners']:,} pooled learners) across "
        f"{len(clusters)} Hellinger cluster(s): {', '.join(clusters)}."
    )
    lines.append(
        "- Under ordinary multinomial sampling with cluster-level probability p_{cj} and "
        "school sample size n_i, the probability of observing zero learners in band j is "
        "P(X_{ij} = 0) = (1 - p_{cj})^{n_i}. For example, when p = 0.05 and n = 20, "
        "P(X = 0) = 0.95^20 ≈ 0.3585 (35.8%), so zero counts arise naturally in finite samples "
        "without implying missing data or reporting errors."
    )
    lines.append("")

    # 2. Cluster Pooled Profiles
    lines.append("2. ESTIMATED POOLED CLUSTER PROFICIENCY COMPOSITIONS (PART B)")
    for cid in clusters:
        cinfo = fitted_compositions["clusters"][cid]
        probs_str = ", ".join(
            f"{lbl}: {cinfo['percentages'][lbl]:.2f}%" for lbl in COMPONENT_LABELS
        )
        lines.append(
            f"- Cluster {cid} (N = {cinfo['n_schools']} schools, "
            f"{cinfo['pooled_learners']:,} learners, median n_i = {cinfo['median_school_size']:.1f}): "
            f"{probs_str}."
        )
    lines.append("")

    # 3. Component-Specific Consistency vs. Excess Zeros
    lines.append("3. COMPONENT-SPECIFIC ZERO FREQUENCIES VS. MULTINOMIAL NULL (PARTS C–E)")
    excess_rows = comp_df[comp_df["significant_holm_0_05"]]
    consistent_rows = comp_df[~comp_df["significant_holm_0_05"]]

    lines.append(
        f"- Multiple-testing family: {len(comp_df)} upper-tail tests "
        f"(all cluster-by-proficiency-band combinations), controlled via Holm-Bonferroni at alpha = 0.05."
    )

    if len(excess_rows) > 0:
        lines.append("- Cluster-band cells exhibiting statistically significant excess zeros (p_Holm < 0.05):")
        for _, r in excess_rows.sort_values("p_value_holm").iterrows():
            lines.append(
                f"  * Cluster {r['cluster']} — {r['component']}: "
                f"Observed = {int(r['observed_zero_count'])} ({r['observed_zero_pct']:.2f}%), "
                f"Expected = {r['expected_zero_count']:.1f} ({r['expected_zero_pct']:.2f}%), "
                f"Diff = {r['obs_minus_exp_count']:+.1f} ({r['obs_minus_exp_pct']:+.2f} pp), "
                f"95% PI = [{r['pi_95_lower_count']:.0f}, {r['pi_95_upper_count']:.0f}], "
                f"p_upper = {r['p_value_upper']:.4g}, p_Holm = {r['p_value_holm']:.4g}."
            )
    else:
        lines.append(
            "- No cluster-by-band combination exceeded the multinomial null upper-tail threshold "
            "after Holm-Bonferroni correction (all p_Holm >= 0.05)."
        )

    if len(consistent_rows) > 0:
        lines.append("- Cluster-band cells not exceeding the upper-tail threshold (p_Holm >= 0.05):")
        for _, r in consistent_rows.iterrows():
            direction = "above" if r["obs_minus_exp_count"] > 0 else "at or below"
            lines.append(
                f"  * Cluster {r['cluster']} — {r['component']}: "
                f"Observed = {int(r['observed_zero_count'])} ({r['observed_zero_pct']:.2f}%), "
                f"Expected = {r['expected_zero_count']:.1f} ({r['expected_zero_pct']:.2f}%), "
                f"Diff = {r['obs_minus_exp_count']:+.1f} ({direction} expectation), "
                f"95% PI = [{r['pi_95_lower_count']:.0f}, {r['pi_95_upper_count']:.0f}], "
                f"p_Holm = {r['p_value_holm']:.4g}."
            )
    lines.append("")

    # 4. Between-Cluster Differences & Any-Zero Aggregation Effects
    lines.append("4. BETWEEN-CLUSTER PATTERNS AND ANY-ZERO AGGREGATION")
    for _, r in any_df[any_df["metric_key"] == "any_zero"].iterrows():
        lines.append(
            f"- {r['scope']} — Any-Zero (>=1 zero band): "
            f"Observed = {int(r['observed_count'])} ({r['observed_pct']:.2f}%), "
            f"Expected = {r['expected_count']:.1f} ({r['expected_pct']:.2f}%), "
            f"Diff = {r['obs_minus_exp_count']:+.1f} ({r['obs_minus_exp_pct']:+.2f} pp), "
            f"95% PI = [{r['pi_95_lower_count']:.0f}, {r['pi_95_upper_count']:.0f}], "
            f"p_upper = {r['p_value_upper']:.4g}."
        )

    for _, r in any_df[any_df["metric_key"] == "all_positive"].iterrows():
        lines.append(
            f"- {r['scope']} — All Five Components Positive: "
            f"Observed = {int(r['observed_count'])} ({r['observed_pct']:.2f}%), "
            f"Expected = {r['expected_count']:.1f} ({r['expected_pct']:.2f}%), "
            f"Diff = {r['obs_minus_exp_count']:+.1f} ({r['obs_minus_exp_pct']:+.2f} pp)."
        )

    if assoc:
        lines.append("- Observed cross-cluster association (Cramér's V) on binary zero indicators:")
        for key, d in assoc.items():
            lines.append(
                f"  * {d['label']}: Cramér's V = {d['observed_cramers_v']:.4f} "
                f"(chi2 = {d['observed_chi2']:.2f}, p = {d['observed_chi2_p_value']:.4g})."
            )
        if "any_zero" in assoc:
            v_any = assoc["any_zero"]["observed_cramers_v"]
            comp_vs = {
                d["label"]: d["observed_cramers_v"]
                for k, d in assoc.items()
                if k.startswith("zero_")
            }
            max_comp_label = max(comp_vs, key=comp_vs.get)
            max_comp_v = comp_vs[max_comp_label]
            lines.append(
                f"- Comparison of aggregate vs. component-specific Cramér's V: "
                f"Any-zero V = {v_any:.4f}, whereas the largest component-specific V is "
                f"{max_comp_label} (V = {max_comp_v:.4f}). Because different clusters have higher "
                f"zero rates in opposite proficiency tails (e.g., low-proficiency vs. high-proficiency "
                f"bands), collapsing all five bands into a single 'any-zero' indicator can mask "
                f"opposing component-specific zero patterns."
            )
    lines.append("")

    # 5. Methodological Scope, Intervals, and Limitations
    lines.append("5. METHODOLOGICAL NOTES AND LIMITATIONS")
    lines.append(
        "- Prediction Intervals vs. Confidence Intervals: The reported 95% intervals "
        "[2.5th, 97.5th simulation percentiles] are prediction intervals for finite-sample "
        "zero counts under the null model, NOT confidence intervals for an unknown population parameter."
    )
    lines.append(
        "- Plug-in Parameter Limitation: The simulation treats the pooled cluster probabilities "
        "p_{cj} as fixed known constants and does not propagate estimation uncertainty in p_{cj}."
    )
    lines.append(
        "- Single Common Cluster Composition Limitation: Modeling each cluster with a single "
        "pooled multinomial vector p_c assumes homogeneous proficiency probabilities across all "
        "schools within cluster c. Excess zeros relative to this null indicate departure from "
        "homogeneous multinomial sampling—which can arise from true between-school heterogeneity "
        "(Dirichlet-multinomial overdispersion), structural zeros in specific school contexts, "
        "model misspecification, or potential data-construction/reporting issues—and do NOT by "
        "themselves prove reporting errors. Conversely, nonsignificant upper-tail results indicate "
        "consistency with multinomial sampling expectations and do not prove statistical independence."
    )
    lines.append("=" * 84)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    dirs = create_run_directories(args.output_root)
    logger = setup_logger(dirs["logs"] / "execution.log")

    env_versions = check_environment_versions()
    logger.info("Initialized Experiment 02 run directory: %s", dirs["run_dir"])
    logger.info("Environment versions: %s", json.dumps(env_versions))

    try:
        # Part A — Load & Validate
        df_valid, validation_summary, exclusions_df = load_and_validate_data(
            args, dirs["logs"], logger
        )

        # Part B & C — Cluster Compositions & Theoretical Marginal Expectations
        fitted_compositions, obs_df, exp_df = estimate_cluster_compositions_and_expectations(
            df_valid, logger
        )

        # Part D & E — Full Multinomial Simulation & Inference Summaries
        sim_out = run_multinomial_simulation(
            df_valid=df_valid,
            fitted_compositions=fitted_compositions,
            obs_df=obs_df,
            exp_df=exp_df,
            n_simulations=args.n_simulations,
            random_state=args.random_state,
            logger=logger,
        )

        # Write required CSV tables under tables/
        obs_df.to_csv(dirs["tables"] / "observed_zero_frequencies.csv", index=False)
        exp_df.to_csv(dirs["tables"] / "expected_zero_frequencies.csv", index=False)
        sim_out["simulation_summary_df"].to_csv(
            dirs["tables"] / "simulation_summary.csv", index=False
        )
        sim_out["comp_results_df"].to_csv(
            dirs["tables"] / "component_cluster_results.csv", index=False
        )
        sim_out["any_zero_df"].to_csv(
            dirs["tables"] / "any_zero_results.csv", index=False
        )
        sim_out["adjusted_p_df"].to_csv(
            dirs["tables"] / "adjusted_p_values.csv", index=False
        )
        logger.info("Saved all 6 CSV output tables to %s", dirs["tables"])

        # Write diagnostics under diagnostics/
        with (dirs["diagnostics"] / "fitted_cluster_compositions.json").open("w", encoding="utf-8") as f:
            json.dump(fitted_compositions, f, indent=2)

        sim_validation_payload = {
            "validation_summary": validation_summary,
            "simulation_parameters": {
                "n_simulations": args.n_simulations,
                "random_state": args.random_state,
                "sampling_method": "Exact vectorized sequential-binomial multinomial draw",
                "monte_carlo_p_value_formula": "(1 + count(T_b >= T_obs)) / (B + 1)",
                "multiple_testing_correction": "Holm-Bonferroni step-down across all cluster x component upper-tail tests",
                "interval_type": "95% finite-sample prediction interval [2.5th, 97.5th simulation percentiles]",
            },
            "cross_cluster_association_diagnostics": sim_out["association_diagnostics"],
            "statistical_example_reference": {
                "formula": "P(X = 0) = (1 - p)^n",
                "example_p": 0.05,
                "example_n": 20,
                "example_zero_probability": float(0.95 ** 20),
            },
        }
        with (dirs["diagnostics"] / "simulation_validation.json").open("w", encoding="utf-8") as f:
            json.dump(sim_validation_payload, f, indent=2)

        interpretation_text = build_interpretation_summary(
            validation_summary=validation_summary,
            fitted_compositions=fitted_compositions,
            sim_out=sim_out,
        )
        with (dirs["diagnostics"] / "interpretation_summary.txt").open("w", encoding="utf-8") as f:
            f.write(interpretation_text + "\n")
        logger.info("Saved diagnostics JSON and interpretation summary to %s", dirs["diagnostics"])

        # Generate 300 DPI figures under figures/
        saved_figures = generate_figures(
            sim_out=sim_out,
            figures_dir=dirs["figures"],
            logger=logger,
        )

        # Write run_metadata.json at the run root
        run_metadata = {
            "experiment": "Experiment 02 — Multinomial Sampling-Zero Null Simulation",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(dirs["run_dir"]),
            "command_line_args": {
                "input": str(args.input),
                "assignments": str(args.assignments),
                "school_id_col": args.school_id_col,
                "assignment_id_col": args.assignment_id_col,
                "cluster_col": args.cluster_col,
                "n_simulations": args.n_simulations,
                "random_state": args.random_state,
                "minimum_n": args.minimum_n,
                "count_columns": args.count_columns,
                "output_root": str(args.output_root),
            },
            "input_file_hashes_sha256": {
                "input": compute_sha256(args.input),
                "assignments": compute_sha256(args.assignments),
            },
            "environment": env_versions,
            "cohort_summary": validation_summary,
            "generated_artifacts": {
                "tables": [
                    "tables/observed_zero_frequencies.csv",
                    "tables/expected_zero_frequencies.csv",
                    "tables/simulation_summary.csv",
                    "tables/component_cluster_results.csv",
                    "tables/any_zero_results.csv",
                    "tables/adjusted_p_values.csv",
                ],
                "diagnostics": [
                    "diagnostics/fitted_cluster_compositions.json",
                    "diagnostics/simulation_validation.json",
                    "diagnostics/interpretation_summary.txt",
                ],
                "figures": [f"figures/{name}" for name in saved_figures],
                "logs": ["logs/execution.log"]
                + (["logs/excluded_schools.csv"] if len(exclusions_df) > 0 else []),
            },
        }
        with (dirs["run_dir"] / "run_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(run_metadata, f, indent=2)

        logger.info("Experiment 02 completed successfully. All artifacts saved under %s", dirs["run_dir"])
        return 0

    except Exception as exc:
        logger.exception("Experiment 02 failed due to error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())