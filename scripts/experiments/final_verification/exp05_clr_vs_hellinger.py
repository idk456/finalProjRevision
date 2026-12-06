#!/usr/bin/env python3
"""
EXPERIMENT 05 — CLR VERSUS HELLINGER ON IDENTICAL ZERO-FREE SCHOOLS
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Purpose:
    Isolate the pure geometric effect of Centered Log-Ratio (CLR) versus Hellinger
    transformations on K-Means school clustering by evaluating both representations
    on the exact same strictly positive (zero-free) school subset without any zero
    replacement, pseudocounts, or post-transformation standardization. Separately
    quantify partition sensitivity to removing zero-containing schools in Hellinger
    space, and verify reproduction against an authoritative k = 2 Hellinger
    assignment file when supplied.

Compatibility:
    Python 3.11+ / 3.14.5, pandas, numpy, scipy, scikit-learn, matplotlib.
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

matplotlib.use("Agg")  # Non-interactive backend for reproducible headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Schema
# ---------------------------------------------------------------------------
EXPERIMENT_ID = "EXP05_CLR_VS_HELLINGER_ZERO_FREE"
DEFAULT_OUTPUT_ROOT = Path("outputs/final_verification/exp05_clr_vs_hellinger")

PROFICIENCY_COLS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

BAND_SHORT_LABELS: list[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

DEFAULT_SAMPLE_SIZE_COL = "n_test_takers"
DEFAULT_K_VALUES: list[int] = [2, 3, 4, 5, 6, 7, 8]
COMPOSITION_SUM_TOL = 1e-2  # Accommodates 2-decimal rounding on [0, 1] or [0, 100]
CLR_ZERO_SUM_TOL = 1e-12


# ---------------------------------------------------------------------------
# CLI & Logging Setup
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 05: Compare CLR vs. Hellinger K-Means clustering on "
            "identical zero-free schools without zero replacement."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to source CRLA CSV dataset (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory for timestamped experiment outputs.",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help=(
            "Optional path to authoritative final Hellinger k=2 assignment CSV. "
            "If supplied, defines Cohort A and triggers reproduction verification."
        ),
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default=None,
        help="School identifier column name in --input (required if --assignments is used).",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help="School identifier column name in --assignments (required if --assignments is used).",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help="Cluster label column name in --assignments (required if --assignments is used).",
    )
    parser.add_argument(
        "--sample-size-col",
        type=str,
        default=DEFAULT_SAMPLE_SIZE_COL,
        help=f"Column containing school learner count (default: {DEFAULT_SAMPLE_SIZE_COL}).",
    )
    parser.add_argument(
        "--min-sample-size",
        type=int,
        default=12,
        help=(
            "Minimum n_test_takers threshold used to define Cohort A ONLY when "
            "--assignments is not supplied (default: 12)."
        ),
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="Cluster counts k to evaluate (default: 2 3 4 5 6 7 8).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Deterministic random seed for K-Means and subsampling (default: 42).",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=50,
        help="Number of K-Means centroid initializations (default: 50).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=500,
        help="Maximum K-Means iterations per run (default: 500).",
    )
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=None,
        help=(
            "Optional subsample size for Silhouette score calculation. When set and "
            "smaller than cohort N, identical school indices are used across geometries."
        ),
    )
    return parser.parse_args()


def create_run_directories(output_root: Path) -> dict[str, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists and will not be overwritten: {run_dir}"
        )

    paths = {
        "run_dir": run_dir,
        "tables": run_dir / "tables",
        "figures": run_dir / "figures",
        "diagnostics": run_dir / "diagnostics",
        "logs": run_dir / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    return paths


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(EXPERIMENT_ID)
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


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Data Loading, Validation & Cohort Construction
# ---------------------------------------------------------------------------
def validate_cli_arguments(args: argparse.Namespace) -> None:
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    if args.assignments is not None:
        if not args.assignments.exists():
            raise FileNotFoundError(f"Assignments file not found: {args.assignments}")
        missing_flags = [
            flag
            for flag, val in [
                ("--school-id-col", args.school_id_col),
                ("--assignment-id-col", args.assignment_id_col),
                ("--cluster-col", args.cluster_col),
            ]
            if not val
        ]
        if missing_flags:
            raise ValueError(
                "When --assignments is supplied, you must also provide: "
                + ", ".join(missing_flags)
            )
    else:
        if args.min_sample_size is None or args.min_sample_size < 1:
            raise ValueError(
                "--min-sample-size must be a positive integer when --assignments is omitted."
            )

    if sorted(set(args.k_values)) != sorted(args.k_values) or any(k < 2 for k in args.k_values):
        raise ValueError("--k-values must contain unique integers >= 2.")
    if 2 not in args.k_values:
        raise ValueError("--k-values must include 2 for required k=2 cluster profiling.")
    if args.n_init < 1 or args.max_iter < 1:
        raise ValueError("--n-init and --max-iter must be positive integers.")
    if args.silhouette_sample_size is not None and args.silhouette_sample_size < 2:
        raise ValueError("--silhouette-sample-size must be >= 2 when specified.")


def normalize_id_series(series: pd.Series, col_name: str) -> pd.Series:
    if series.isna().any():
        n_na = int(series.isna().sum())
        raise ValueError(f"Identifier column '{col_name}' contains {n_na} null values.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any() or (cleaned.str.lower() == "nan").any():
        raise ValueError(f"Identifier column '{col_name}' contains blank or 'nan' strings.")
    if cleaned.duplicated().any():
        n_dup = int(cleaned.duplicated().sum())
        raise ValueError(
            f"Identifier column '{col_name}' has {n_dup} duplicate IDs; 1-to-1 school keys required."
        )
    return cleaned


def load_and_validate_cohort(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    logger.info("Loading source dataset from %s", args.input)

    read_dtype: dict[str, Any] = {}
    if args.school_id_col:
        read_dtype[args.school_id_col] = str

    df_raw = pd.read_csv(args.input, dtype=read_dtype)
    raw_row_count = len(df_raw)
    logger.info("Loaded %d rows and %d columns.", raw_row_count, df_raw.shape[1])

    required_cols = PROFICIENCY_COLS + [args.sample_size_col]
    if args.school_id_col:
        required_cols.append(args.school_id_col)

    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns in source dataset: {missing_cols}")

    df = df_raw.copy()
    if args.school_id_col:
        df["_school_id"] = normalize_id_series(df[args.school_id_col], args.school_id_col)
    else:
        df["_school_id"] = [f"ROW_{i:06d}" for i in range(len(df))]
        logger.warning(
            "No --school-id-col supplied; using deterministic positional surrogate IDs."
        )

    # Convert numeric columns strictly
    for col in PROFICIENCY_COLS + [args.sample_size_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    cohort_meta: dict[str, Any] = {
        "raw_dataset_rows": raw_row_count,
        "cohort_definition_method": None,
        "assignments_file_used": args.assignments is not None,
    }

    if args.assignments is not None:
        logger.info("Loading authoritative Hellinger k=2 assignments from %s", args.assignments)
        df_assign = pd.read_csv(
            args.assignments,
            dtype={args.assignment_id_col: str},
        )
        for req_a_col in [args.assignment_id_col, args.cluster_col]:
            if req_a_col not in df_assign.columns:
                raise KeyError(
                    f"Missing required column '{req_a_col}' in assignments file {args.assignments}."
                )

        df_assign = df_assign.copy()
        df_assign["_school_id"] = normalize_id_series(
            df_assign[args.assignment_id_col], args.assignment_id_col
        )
        if df_assign[args.cluster_col].isna().any():
            raise ValueError(
                f"Assignments column '{args.cluster_col}' contains null cluster labels."
            )

        assign_ids = set(df_assign["_school_id"])
        source_ids = set(df["_school_id"])
        missing_in_source = sorted(assign_ids - source_ids)
        extra_in_source = sorted(source_ids - assign_ids)

        if missing_in_source:
            raise ValueError(
                f"{len(missing_in_source)} school IDs in --assignments were not found in --input. "
                f"Examples: {missing_in_source[:5]}"
            )

        cohort_a = df.merge(
            df_assign[["_school_id", args.cluster_col]].rename(
                columns={args.cluster_col: "authoritative_cluster"}
            ),
            on="_school_id",
            how="inner",
            validate="one_to_one",
        )
        cohort_a = cohort_a.reset_index(drop=True)

        cohort_meta["cohort_definition_method"] = "authoritative_assignment_membership"
        cohort_meta["assignments_rows"] = len(df_assign)
        cohort_meta["source_rows_excluded_not_in_assignments"] = len(extra_in_source)
        logger.info(
            "Authoritative assignment join verified 1-to-1: Cohort A has %d schools "
            "(%d source rows outside assignment set).",
            len(cohort_a),
            len(extra_in_source),
        )
    else:
        invalid_n = df[args.sample_size_col].isna() | (df[args.sample_size_col] < args.min_sample_size)
        cohort_a = df.loc[~invalid_n].copy().reset_index(drop=True)
        cohort_meta["cohort_definition_method"] = f"sample_size_threshold >= {args.min_sample_size}"
        cohort_meta["min_sample_size_threshold"] = int(args.min_sample_size)
        cohort_meta["source_rows_excluded_below_threshold_or_na"] = int(invalid_n.sum())
        logger.info(
            "No assignments file supplied; applied explicit threshold %s >= %d -> Cohort A has %d schools.",
            args.sample_size_col,
            args.min_sample_size,
            len(cohort_a),
        )

    if len(cohort_a) < max(args.k_values):
        raise ValueError(
            f"Cohort A size ({len(cohort_a)}) is smaller than max k ({max(args.k_values)})."
        )

    # Validate absence of NaNs and negative values in Cohort A
    if cohort_a[PROFICIENCY_COLS + [args.sample_size_col]].isna().any().any():
        na_counts = cohort_a[PROFICIENCY_COLS + [args.sample_size_col]].isna().sum().to_dict()
        raise ValueError(f"Cohort A contains missing numeric values: {na_counts}")

    if (cohort_a[args.sample_size_col] <= 0).any():
        raise ValueError(f"Cohort A contains non-positive values in '{args.sample_size_col}'.")

    raw_matrix = cohort_a[PROFICIENCY_COLS].to_numpy(dtype=np.float64)
    if (raw_matrix < 0.0).any():
        min_val = float(raw_matrix.min())
        raise ValueError(
            f"Cohort A contains negative proficiency values (min={min_val:.6f})."
        )

    # Detect whether raw proficiency columns are stored on [0, 1] or [0, 100]
    raw_row_sums = raw_matrix.sum(axis=1)
    median_raw_sum = float(np.median(raw_row_sums))
    if np.isclose(median_raw_sum, 100.0, atol=5.0):
        scale_divisor = 100.0
        detected_input_scale = "percentage_0_to_100"
    elif np.isclose(median_raw_sum, 1.0, atol=0.05):
        scale_divisor = 1.0
        detected_input_scale = "proportion_0_to_1"
    else:
        raise ValueError(
            f"Unrecognized proficiency column scale: median row sum is {median_raw_sum:.6f} "
            f"(expected ~1.0 for proportions or ~100.0 for percentages)."
        )

    logger.info(
        "Detected proficiency input scale '%s' (median raw row sum = %.6f; divisor = %.1f).",
        detected_input_scale,
        median_raw_sum,
        scale_divisor,
    )

    # Convert to proportions and validate simplex closure (~1.0)
    prop_matrix = raw_matrix / scale_divisor
    row_sums = prop_matrix.sum(axis=1)
    max_abs_dev = float(np.max(np.abs(row_sums - 1.0)))
    mean_abs_dev = float(np.mean(np.abs(row_sums - 1.0)))

    if max_abs_dev > COMPOSITION_SUM_TOL:
        bad_idx = np.where(np.abs(row_sums - 1.0) > COMPOSITION_SUM_TOL)[0]
        sample_bad = [
            (cohort_a.loc[i, "_school_id"], float(row_sums[i])) for i in bad_idx[:5]
        ]
        raise ValueError(
            f"Compositions do not sum to 1.0 within tolerance {COMPOSITION_SUM_TOL}. "
            f"Max deviation={max_abs_dev:.6f}. Examples: {sample_bad}"
        )

    prop_cols = [c.replace("_percent", "_prop") for c in PROFICIENCY_COLS]
    for idx, p_col in enumerate(prop_cols):
        cohort_a[p_col] = prop_matrix[:, idx]
    cohort_a["composition_prop_sum"] = row_sums

    # Identify Cohort B (strictly positive compositions: p_ij > 0 for all j)
    zero_free_mask = (prop_matrix > 0.0).all(axis=1)
    cohort_a["is_zero_free"] = zero_free_mask
    cohort_a["n_zero_bands"] = (prop_matrix == 0.0).sum(axis=1)

    cohort_b = cohort_a.loc[zero_free_mask].copy().reset_index(drop=True)
    if len(cohort_b) < max(args.k_values):
        raise ValueError(
            f"Zero-free Cohort B size ({len(cohort_b)}) is smaller than max k ({max(args.k_values)})."
        )

    n_total = len(cohort_a)
    n_zero_free = len(cohort_b)
    n_excluded = n_total - n_zero_free
    pct_retained = 100.0 * n_zero_free / n_total

    # Per-band zero incidence diagnostics
    band_zero_stats: dict[str, Any] = {}
    for idx, col in enumerate(PROFICIENCY_COLS):
        z_count = int((prop_matrix[:, idx] == 0.0).sum())
        band_zero_stats[col] = {
            "zero_school_count": z_count,
            "zero_school_pct": round(100.0 * z_count / n_total, 4),
        }

    # School-size distribution summary for retained vs excluded
    def size_summary(series: pd.Series) -> dict[str, float]:
        if len(series) == 0:
            return {
                "count": 0,
                "mean": float("nan"),
                "sd": float("nan"),
                "min": float("nan"),
                "q25": float("nan"),
                "median": float("nan"),
                "q75": float("nan"),
                "iqr": float("nan"),
                "max": float("nan"),
                "total_learners": 0.0,
            }
        q25 = float(np.percentile(series, 25))
        q50 = float(np.percentile(series, 50))
        q75 = float(np.percentile(series, 75))
        return {
            "count": int(len(series)),
            "mean": float(series.mean()),
            "sd": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "min": float(series.min()),
            "q25": q25,
            "median": q50,
            "q75": q75,
            "iqr": q75 - q25,
            "max": float(series.max()),
            "total_learners": float(series.sum()),
        }

    retained_sizes = cohort_a.loc[zero_free_mask, args.sample_size_col]
    excluded_sizes = cohort_a.loc[~zero_free_mask, args.sample_size_col]
    all_sizes = cohort_a[args.sample_size_col]

    cohort_validation = {
        **cohort_meta,
        "proficiency_columns_order": PROFICIENCY_COLS,
        "detected_input_scale": detected_input_scale,
        "scale_divisor_applied": scale_divisor,
        "median_raw_row_sum": median_raw_sum,
        "proportion_sum_validation": {
            "tolerance": COMPOSITION_SUM_TOL,
            "max_abs_deviation_from_one": max_abs_dev,
            "mean_abs_deviation_from_one": mean_abs_dev,
            "min_prop_sum": float(row_sums.min()),
            "max_prop_sum": float(row_sums.max()),
            "all_valid": True,
        },
        "cohort_counts": {
            "total_eligible_schools_cohort_a": n_total,
            "zero_free_schools_cohort_b": n_zero_free,
            "excluded_zero_containing_schools": n_excluded,
            "percentage_retained": round(pct_retained, 4),
            "percentage_excluded": round(100.0 - pct_retained, 4),
        },
        "zero_replacement_applied": False,
        "band_zero_incidence_in_cohort_a": band_zero_stats,
        "sample_size_distribution": {
            "cohort_a_all_eligible": size_summary(all_sizes),
            "cohort_b_zero_free_retained": size_summary(retained_sizes),
            "excluded_zero_containing": size_summary(excluded_sizes),
        },
    }

    logger.info(
        "Cohort A: %d schools | Cohort B (zero-free): %d schools (%.2f%% retained) | Excluded: %d schools.",
        n_total,
        n_zero_free,
        pct_retained,
        n_excluded,
    )
    return cohort_a, cohort_b, cohort_validation


# ---------------------------------------------------------------------------
# Compositional Transformations & Alignment Validation
# ---------------------------------------------------------------------------
def compute_transformations(
    cohort_a: pd.DataFrame,
    cohort_b: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    prop_cols = [c.replace("_percent", "_prop") for c in PROFICIENCY_COLS]

    P_a = cohort_a[prop_cols].to_numpy(dtype=np.float64)
    P_b = cohort_b[prop_cols].to_numpy(dtype=np.float64)

    # Strict positivity check for Cohort B before CLR
    if not (P_b > 0.0).all():
        raise AssertionError("Cohort B contains non-positive entries; cannot apply exact CLR.")

    # Part A: Exact CLR on strictly positive Cohort B (no standardization)
    log_P_b = np.log(P_b)
    row_log_mean = np.mean(log_P_b, axis=1, keepdims=True)
    X_clr_b = log_P_b - row_log_mean

    if not np.isfinite(X_clr_b).all():
        raise ValueError("Non-finite values encountered in CLR transformation.")

    clr_row_sums = X_clr_b.sum(axis=1)
    max_clr_row_sum = float(np.max(np.abs(clr_row_sums)))
    if max_clr_row_sum > CLR_ZERO_SUM_TOL:
        raise ValueError(
            f"CLR vectors failed zero-sum validation (max |sum| = {max_clr_row_sum:.3e} > {CLR_ZERO_SUM_TOL})."
        )

    clr_validation = {
        "n_schools": int(X_clr_b.shape[0]),
        "n_components": int(X_clr_b.shape[1]),
        "component_order": PROFICIENCY_COLS,
        "strictly_positive_verified": True,
        "min_input_proportion": float(P_b.min()),
        "zero_replacement_used": False,
        "post_transform_standardization": False,
        "zero_sum_tolerance": CLR_ZERO_SUM_TOL,
        "max_abs_row_sum": max_clr_row_sum,
        "mean_abs_row_sum": float(np.mean(np.abs(clr_row_sums))),
        "zero_sum_validated": True,
        "component_means": {
            PROFICIENCY_COLS[j]: float(X_clr_b[:, j].mean()) for j in range(len(PROFICIENCY_COLS))
        },
        "component_stds": {
            PROFICIENCY_COLS[j]: float(X_clr_b[:, j].std(ddof=1))
            for j in range(len(PROFICIENCY_COLS))
        },
    }

    # Part B: Hellinger transformation (sqrt(p_ij)) without standardization
    X_hel_b = np.sqrt(P_b)
    X_hel_a = np.sqrt(P_a)

    if not (np.isfinite(X_hel_b).all() and np.isfinite(X_hel_a).all()):
        raise ValueError("Non-finite values encountered in Hellinger transformation.")

    # Verify exact school alignment between X_clr_b and X_hel_b
    ids_b = cohort_b["_school_id"].tolist()
    ids_a = cohort_a["_school_id"].tolist()
    zero_free_indices_in_a = np.where(cohort_a["is_zero_free"].to_numpy())[0]
    aligned_ids_from_a = [ids_a[i] for i in zero_free_indices_in_a]

    if ids_b != aligned_ids_from_a:
        raise AssertionError("School ID ordering mismatch between Cohort B and Cohort A subset.")
    if X_clr_b.shape != X_hel_b.shape:
        raise AssertionError(
            f"Feature matrix shape mismatch: CLR {X_clr_b.shape} vs Hellinger {X_hel_b.shape}."
        )

    alignment_validation = {
        "cohort_b_school_count": len(ids_b),
        "clr_matrix_shape": list(X_clr_b.shape),
        "hellinger_zero_free_matrix_shape": list(X_hel_b.shape),
        "hellinger_full_cohort_matrix_shape": list(X_hel_a.shape),
        "identical_school_ids_verified": True,
        "identical_row_ordering_verified": True,
        "identical_component_order_verified": True,
        "first_5_school_ids": ids_b[:5],
        "last_5_school_ids": ids_b[-5:],
    }

    logger.info(
        "Transformations validated: CLR max |row_sum|=%.3e; aligned Cohort B shape=%s.",
        max_clr_row_sum,
        X_clr_b.shape,
    )
    return X_clr_b, X_hel_b, X_hel_a, clr_validation, alignment_validation


# ---------------------------------------------------------------------------
# Clustering, Internal Metrics & Label Alignment Helpers
# ---------------------------------------------------------------------------
def fit_kmeans(
    X: np.ndarray,
    k: int,
    random_state: int,
    n_init: int,
    max_iter: int,
) -> tuple[np.ndarray, float, int]:
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    labels = model.fit_predict(X)
    return labels, float(model.inertia_), int(model.n_iter_)


def compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    inertia: float,
    sil_indices: np.ndarray | None,
) -> dict[str, float]:
    n_unique = len(np.unique(labels))
    if n_unique < 2:
        return {
            "silhouette_score": float("nan"),
            "calinski_harabasz_index": float("nan"),
            "davies_bouldin_index": float("nan"),
            "inertia_wss": inertia,
            "n_clusters_found": int(n_unique),
        }

    if sil_indices is not None:
        sil = float(silhouette_score(X[sil_indices], labels[sil_indices], metric="euclidean"))
    else:
        sil = float(silhouette_score(X, labels, metric="euclidean"))

    ch = float(calinski_harabasz_score(X, labels))
    db = float(davies_bouldin_score(X, labels))

    return {
        "silhouette_score": sil,
        "calinski_harabasz_index": ch,
        "davies_bouldin_index": db,
        "inertia_wss": inertia,
        "n_clusters_found": int(n_unique),
    }


def hungarian_align_labels(
    reference_labels: np.ndarray,
    target_labels: np.ndarray,
    k: int,
) -> tuple[np.ndarray, dict[int, int], float]:
    """
    Map target_labels onto reference_labels via optimal bipartite matching
    solely for readable cross-tabulations and profile comparisons.
    Does not affect label-invariant metrics (ARI, NMI).
    """
    confusion = np.zeros((k, k), dtype=np.int64)
    for r, t in zip(reference_labels, target_labels):
        if 0 <= r < k and 0 <= t < k:
            confusion[r, t] += 1

    row_ind, col_ind = linear_sum_assignment(-confusion)
    target_to_ref = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    aligned = np.array([target_to_ref.get(int(lbl), int(lbl)) for lbl in target_labels])
    matched_count = int(confusion[row_ind, col_ind].sum())
    agreement_pct = 100.0 * matched_count / len(reference_labels)
    return aligned, target_to_ref, agreement_pct


def format_cluster_sizes(labels: np.ndarray, k: int) -> str:
    counts = [(c, int((labels == c).sum())) for c in range(k)]
    return "; ".join(f"C{c}:{cnt}" for c, cnt in counts)


def serialize_crosstab(labels_row: np.ndarray, labels_col: np.ndarray) -> str:
    ct = pd.crosstab(
        pd.Series(labels_row, name="row"),
        pd.Series(labels_col, name="col"),
    )
    return json.dumps(ct.to_dict())


# ---------------------------------------------------------------------------
# Cluster Profile Analysis (Untransformed Compositions)
# ---------------------------------------------------------------------------
def build_cluster_profiles(
    cohort_b: pd.DataFrame,
    clr_labels_by_k: dict[int, np.ndarray],
    hel_labels_by_k: dict[int, np.ndarray],
    sample_size_col: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    prop_cols = [c.replace("_percent", "_prop") for c in PROFICIENCY_COLS]
    total_schools = len(cohort_b)
    total_learners = float(cohort_b[sample_size_col].sum())

    profile_rows: list[dict[str, Any]] = []

    for k in sorted(clr_labels_by_k.keys()):
        clr_lbls = clr_labels_by_k[k]
        hel_lbls = hel_labels_by_k[k]
        clr_aligned, clr_to_hel_map, _ = hungarian_align_labels(hel_lbls, clr_lbls, k)

        for geom_name, raw_lbls, aligned_lbls in [
            ("Hellinger_ZeroFree", hel_lbls, hel_lbls),
            ("CLR_ZeroFree", clr_lbls, clr_aligned),
        ]:
            for orig_c in range(k):
                mask = raw_lbls == orig_c
                sub = cohort_b.loc[mask]
                n_schools = int(mask.sum())
                pooled_learners = float(sub[sample_size_col].sum()) if n_schools > 0 else 0.0
                aligned_c = (
                    int(clr_to_hel_map.get(orig_c, orig_c))
                    if geom_name == "CLR_ZeroFree"
                    else orig_c
                )

                row: dict[str, Any] = {
                    "k": k,
                    "detail_level": "detailed_k2" if k == 2 else "summary_k3_to_k8",
                    "geometry": geom_name,
                    "original_cluster_id": orig_c,
                    "aligned_to_hellinger_cluster_id": aligned_c,
                    "school_count": n_schools,
                    "school_pct": round(100.0 * n_schools / total_schools, 4),
                    "pooled_learner_count": int(round(pooled_learners)),
                    "pooled_learner_pct": round(100.0 * pooled_learners / total_learners, 4),
                    "sample_size_mean": float(sub[sample_size_col].mean()) if n_schools > 0 else float("nan"),
                    "sample_size_median": float(sub[sample_size_col].median()) if n_schools > 0 else float("nan"),
                    "sample_size_iqr": (
                        float(
                            np.percentile(sub[sample_size_col], 75)
                            - np.percentile(sub[sample_size_col], 25)
                        )
                        if n_schools > 0
                        else float("nan")
                    ),
                }

                for band_short, p_col in zip(BAND_SHORT_LABELS, prop_cols):
                    slug = band_short.lower().replace(" ", "_")
                    if n_schools > 0:
                        vals = sub[p_col].to_numpy(dtype=np.float64)
                        q25 = float(np.percentile(vals, 25))
                        med = float(np.percentile(vals, 50))
                        q75 = float(np.percentile(vals, 75))
                        row[f"{slug}_prop_mean"] = float(np.mean(vals))
                        row[f"{slug}_prop_median"] = med
                        row[f"{slug}_prop_q25"] = q25
                        row[f"{slug}_prop_q75"] = q75
                        row[f"{slug}_prop_iqr"] = q75 - q25
                    else:
                        row[f"{slug}_prop_mean"] = float("nan")
                        row[f"{slug}_prop_median"] = float("nan")
                        row[f"{slug}_prop_q25"] = float("nan")
                        row[f"{slug}_prop_q75"] = float("nan")
                        row[f"{slug}_prop_iqr"] = float("nan")

                profile_rows.append(row)

    df_profiles = pd.DataFrame(profile_rows)
    logger.info(
        "Built untransformed compositional cluster profiles across k=%s.",
        sorted(clr_labels_by_k.keys()),
    )
    return df_profiles


# ---------------------------------------------------------------------------
# Existing Final Hellinger k = 2 Verification
# ---------------------------------------------------------------------------
def verify_final_hellinger_model(
    cohort_a: pd.DataFrame,
    X_hel_a: np.ndarray,
    recomputed_hel_a_k2: np.ndarray,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> pd.DataFrame:
    auth_raw = cohort_a["authoritative_cluster"]
    auth_codes, auth_uniques = pd.factorize(auth_raw, sort=True)
    if len(auth_uniques) != 2:
        logger.warning(
            "Supplied authoritative cluster column has %d unique values (expected 2 for k=2).",
            len(auth_uniques),
        )

    ari_main = float(adjusted_rand_score(auth_codes, recomputed_hel_a_k2))
    nmi_main = float(normalized_mutual_info_score(auth_codes, recomputed_hel_a_k2))
    k_match = max(2, len(auth_uniques))
    aligned_recomp, label_map, agreement_pct = hungarian_align_labels(
        auth_codes, recomputed_hel_a_k2, k_match
    )
    n_mismatches = int((auth_codes != aligned_recomp).sum())

    rows: list[dict[str, Any]] = [
        {
            "check_type": "primary_recomputation",
            "setting_description": (
                f"Hellinger sqrt(p), unstandardized, k=2, init=k-means++, "
                f"random_state={args.random_state}, n_init={args.n_init}, max_iter={args.max_iter}"
            ),
            "n_schools_compared": len(cohort_a),
            "ari_vs_authoritative": ari_main,
            "nmi_vs_authoritative": nmi_main,
            "aligned_agreement_pct": round(agreement_pct, 4),
            "membership_mismatches": n_mismatches,
            "exact_reproduction_verified": bool(n_mismatches == 0 and np.isclose(ari_main, 1.0)),
            "label_mapping_recomp_to_auth": json.dumps(label_map),
        }
    ]

    diagnostic_configs = [
        (
            "seed_sensitivity_rs0_ninit10",
            {"init": "k-means++", "random_state": 0, "n_init": 10},
            X_hel_a,
        ),
        (
            "seed_sensitivity_rs123_ninit100",
            {"init": "k-means++", "random_state": 123, "n_init": 100},
            X_hel_a,
        ),
        (
            "init_sensitivity_random_rs42",
            {"init": "random", "random_state": 42, "n_init": 50},
            X_hel_a,
        ),
        (
            "preprocessing_zscore_hellinger_rs42",
            {"init": "k-means++", "random_state": 42, "n_init": 50},
            (X_hel_a - X_hel_a.mean(axis=0))
            / np.where(X_hel_a.std(axis=0) == 0, 1.0, X_hel_a.std(axis=0)),
        ),
    ]

    for desc, km_kwargs, feat_mat in diagnostic_configs:
        km = KMeans(n_clusters=2, max_iter=args.max_iter, **km_kwargs)
        cand_lbls = km.fit_predict(feat_mat)
        cand_ari = float(adjusted_rand_score(auth_codes, cand_lbls))
        cand_nmi = float(normalized_mutual_info_score(auth_codes, cand_lbls))
        cand_aligned, cand_map, cand_agree = hungarian_align_labels(auth_codes, cand_lbls, k_match)
        cand_mismatch = int((auth_codes != cand_aligned).sum())
        rows.append(
            {
                "check_type": "diagnostic_sensitivity",
                "setting_description": desc,
                "n_schools_compared": len(cohort_a),
                "ari_vs_authoritative": cand_ari,
                "nmi_vs_authoritative": cand_nmi,
                "aligned_agreement_pct": round(cand_agree, 4),
                "membership_mismatches": cand_mismatch,
                "exact_reproduction_verified": bool(
                    cand_mismatch == 0 and np.isclose(cand_ari, 1.0)
                ),
                "label_mapping_recomp_to_auth": json.dumps(cand_map),
            }
        )

    logger.info(
        "Authoritative Hellinger k=2 verification: ARI=%.6f, NMI=%.6f, mismatches=%d/%d (%.2f%% agreement).",
        ari_main,
        nmi_main,
        n_mismatches,
        len(cohort_a),
        agreement_pct,
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualizations (Matplotlib Only)
# ---------------------------------------------------------------------------
def generate_figures(
    figures_dir: Path,
    cohort_a: pd.DataFrame,
    cohort_b: pd.DataFrame,
    cohort_validation: dict[str, Any],
    df_geom_ari: pd.DataFrame,
    df_stability: pd.DataFrame,
    df_clr_metrics: pd.DataFrame,
    df_hel_metrics: pd.DataFrame,
    df_profiles: pd.DataFrame,
    sample_size_col: str,
    logger: logging.Logger,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )

    ks = df_geom_ari["k"].to_numpy()

    # 1. geometry_ari_by_k.png
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(
        ks,
        df_geom_ari["ari_clr_vs_hellinger"],
        marker="o",
        linewidth=2.2,
        color="#1b4965",
        label="Adjusted Rand Index (ARI)",
    )
    ax.plot(
        ks,
        df_geom_ari["nmi_clr_vs_hellinger"],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#d97706",
        label="Normalized Mutual Information (NMI)",
    )
    for x_val, y_val in zip(ks, df_geom_ari["ari_clr_vs_hellinger"]):
        ax.annotate(
            f"{y_val:.3f}",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color="#1b4965",
        )
    ax.set_xticks(ks)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Partition Agreement Score")
    ax.set_title(
        f"Geometry Effect Only: CLR vs. Hellinger Partition Agreement on Zero-Free Schools (n = {len(cohort_b):,})"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / "geometry_ari_by_k.png")
    plt.close(fig)

    # 2. metric_comparison.png
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    metric_specs = [
        ("silhouette_score", "Silhouette Score (Higher = Tighter Separation)", axes[0, 0]),
        ("calinski_harabasz_index", "Calinski-Harabasz Index (Higher = Stronger Variance Ratio)", axes[0, 1]),
        ("davies_bouldin_index", "Davies-Bouldin Index (Lower = Better Separation)", axes[1, 0]),
        ("inertia_wss", "Within-Cluster Sum of Squares / Inertia (Space-Specific Scale)", axes[1, 1]),
    ]
    for col_name, title, ax in metric_specs:
        ax.plot(
            df_clr_metrics["k"],
            df_clr_metrics[col_name],
            marker="o",
            linewidth=2.0,
            color="#7c2d12",
            label="CLR (Zero-Free Space)",
        )
        ax.plot(
            df_hel_metrics["k"],
            df_hel_metrics[col_name],
            marker="^",
            linewidth=2.0,
            color="#0f766e",
            label="Hellinger (Zero-Free Space)",
        )
        ax.set_xticks(ks)
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel(col_name.replace("_", " ").title())
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle(
        "Internal Clustering Metrics Across k (Evaluated Within Each Representation's Own Feature Space)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.005,
        "Note: Raw inertia magnitudes reflect distinct coordinate scales (Aitchison log-ratio vs. Hellinger root-proportion) and are not directly commensurate.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#374151",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.96])
    fig.savefig(figures_dir / "metric_comparison.png")
    plt.close(fig)

    # 3. cluster_sizes_by_geometry.png
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    palette = [
        "#1b4965",
        "#5fa8d3",
        "#62b6cb",
        "#bee9e8",
        "#f4a261",
        "#e76f51",
        "#2a9d8f",
        "#264653",
    ]
    for ax, (geom_label, col_sizes) in zip(
        axes,
        [
            ("CLR Geometry (Zero-Free Cohort)", "clr_cluster_sizes"),
            ("Hellinger Geometry (Zero-Free Cohort)", "hellinger_cluster_sizes"),
        ],
    ):
        bottoms = np.zeros(len(ks))
        max_k = int(max(ks))
        size_matrix = np.zeros((len(ks), max_k))
        for row_idx, size_str in enumerate(df_geom_ari[col_sizes]):
            parts = [int(item.split(":")[1]) for item in size_str.split("; ")]
            parts_sorted = sorted(parts, reverse=True)
            for c_idx, val in enumerate(parts_sorted):
                size_matrix[row_idx, c_idx] = 100.0 * val / len(cohort_b)

        for rank_idx in range(max_k):
            ax.bar(
                ks,
                size_matrix[:, rank_idx],
                bottom=bottoms,
                color=palette[rank_idx % len(palette)],
                edgecolor="white",
                linewidth=0.6,
                label=f"Rank-{rank_idx + 1} Cluster",
            )
            bottoms += size_matrix[:, rank_idx]

        ax.set_xticks(ks)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_title(geom_label)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    axes[0].set_ylabel("Share of Zero-Free Schools (%)")
    axes[1].legend(
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
        fontsize=8.5,
        title="Sorted Cluster Rank",
    )
    fig.suptitle(
        f"Cluster Size Balance by Compositional Geometry (Identical Zero-Free Schools, n = {len(cohort_b):,})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "cluster_sizes_by_geometry.png")
    plt.close(fig)

    # 4. zero_free_cohort.png
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    n_ret = len(cohort_b)
    n_exc = len(cohort_a) - n_ret
    bars = axes[0].bar(
        ["Retained\n(Zero-Free)", "Excluded\n(>=1 Zero Band)"],
        [n_ret, n_exc],
        color=["#0f766e", "#9ca3af"],
        width=0.55,
    )
    for bar in bars:
        h = bar.get_height()
        axes[0].annotate(
            f"{int(h):,}\n({100.0 * h / len(cohort_a):.1f}%)",
            (bar.get_x() + bar.get_width() / 2.0, h),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_ylim(0, len(cohort_a) * 1.18)
    axes[0].set_ylabel("Number of Schools")
    axes[0].set_title("A. Cohort A -> Cohort B Retention")

    band_zero_pcts = [
        cohort_validation["band_zero_incidence_in_cohort_a"][c]["zero_school_pct"]
        for c in PROFICIENCY_COLS
    ]
    y_pos = np.arange(len(BAND_SHORT_LABELS))
    axes[1].barh(y_pos, band_zero_pcts, color="#b45309", height=0.58)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(BAND_SHORT_LABELS)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Schools with Exact 0 (%)")
    axes[1].set_title("B. Zero Incidence by Proficiency Band")
    for idx, val in enumerate(band_zero_pcts):
        axes[1].annotate(
            f"{val:.1f}%",
            (val + max(band_zero_pcts + [1.0]) * 0.02, idx),
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max(band_zero_pcts + [1.0]) * 1.22)

    ret_n = cohort_a.loc[cohort_a["is_zero_free"], sample_size_col].to_numpy()
    exc_n = cohort_a.loc[~cohort_a["is_zero_free"], sample_size_col].to_numpy()
    box_data = [ret_n] if len(exc_n) == 0 else [ret_n, exc_n]
    box_labels = (
        ["Retained\n(Zero-Free)"]
        if len(exc_n) == 0
        else ["Retained\n(Zero-Free)", "Excluded\n(>=1 Zero)"]
    )
    bp = axes[2].boxplot(
        box_data,
        tick_labels=box_labels,
        patch_artist=True,
        showfliers=False,
        widths=0.45,
    )
    box_colors = ["#0f766e", "#9ca3af"]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median_line in bp["medians"]:
        median_line.set_color("#111827")
        median_line.set_linewidth(1.8)
    axes[2].set_ylabel(f"School Sample Size ({sample_size_col})")
    axes[2].set_title("C. Sample Size Distribution (Outliers Hidden)")

    fig.suptitle(
        f"Analytical Cohort Selection Diagnostics (Cohort A n = {len(cohort_a):,} -> Zero-Free Cohort B n = {n_ret:,})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "zero_free_cohort.png")
    plt.close(fig)

    # 5. profile_comparison.png (k = 2 median + IQR of original proportions)
    prof_k2 = df_profiles[df_profiles["k"] == 2].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    x = np.arange(len(BAND_SHORT_LABELS))
    width = 0.36

    for ax, c_id in zip(axes, [0, 1]):
        hel_sub = prof_k2[
            (prof_k2["geometry"] == "Hellinger_ZeroFree")
            & (prof_k2["aligned_to_hellinger_cluster_id"] == c_id)
        ]
        clr_sub = prof_k2[
            (prof_k2["geometry"] == "CLR_ZeroFree")
            & (prof_k2["aligned_to_hellinger_cluster_id"] == c_id)
        ]

        if len(hel_sub) == 1 and len(clr_sub) == 1:
            hel_row = hel_sub.iloc[0]
            clr_row = clr_sub.iloc[0]

            hel_meds = np.array(
                [hel_row[f"{b.lower().replace(' ', '_')}_prop_median"] for b in BAND_SHORT_LABELS]
            )
            hel_q25 = np.array(
                [hel_row[f"{b.lower().replace(' ', '_')}_prop_q25"] for b in BAND_SHORT_LABELS]
            )
            hel_q75 = np.array(
                [hel_row[f"{b.lower().replace(' ', '_')}_prop_q75"] for b in BAND_SHORT_LABELS]
            )

            clr_meds = np.array(
                [clr_row[f"{b.lower().replace(' ', '_')}_prop_median"] for b in BAND_SHORT_LABELS]
            )
            clr_q25 = np.array(
                [clr_row[f"{b.lower().replace(' ', '_')}_prop_q25"] for b in BAND_SHORT_LABELS]
            )
            clr_q75 = np.array(
                [clr_row[f"{b.lower().replace(' ', '_')}_prop_q75"] for b in BAND_SHORT_LABELS]
            )

            ax.bar(
                x - width / 2,
                hel_meds,
                width=width,
                color="#0f766e",
                alpha=0.88,
                label=f"Hellinger C{c_id} (n={int(hel_row['school_count']):,}, {hel_row['school_pct']:.1f}%)",
            )
            ax.errorbar(
                x - width / 2,
                hel_meds,
                yerr=[hel_meds - hel_q25, hel_q75 - hel_meds],
                fmt="none",
                ecolor="#111827",
                elinewidth=1.2,
                capsize=3,
            )

            ax.bar(
                x + width / 2,
                clr_meds,
                width=width,
                color="#b45309",
                alpha=0.88,
                label=(
                    f"CLR C{int(clr_row['original_cluster_id'])}->C{c_id} "
                    f"(n={int(clr_row['school_count']):,}, {clr_row['school_pct']:.1f}%)"
                ),
            )
            ax.errorbar(
                x + width / 2,
                clr_meds,
                yerr=[clr_meds - clr_q25, clr_q75 - clr_meds],
                fmt="none",
                ecolor="#111827",
                elinewidth=1.2,
                capsize=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(BAND_SHORT_LABELS, rotation=18, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_title(f"Matched Cluster {c_id} (Median & IQR of Untransformed Proportions)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    axes[0].set_ylabel("Proficiency Band Proportion (0 to 1)")
    fig.suptitle(
        "k = 2 Untransformed Proficiency Profiles on Identical Zero-Free Schools (Hungarian-Aligned)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "profile_comparison.png")
    plt.close(fig)

    # 6. zero_free_hellinger_stability.png
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(
        df_stability["k"],
        df_stability["ari_full_vs_zerofree_hellinger"],
        marker="D",
        linewidth=2.2,
        color="#0f766e",
        label="ARI: Full-Cohort Hellinger (Restricted to Zero-Free) vs. Refitted Zero-Free Hellinger",
    )
    ax.plot(
        df_stability["k"],
        df_stability["nmi_full_vs_zerofree_hellinger"],
        marker="o",
        linestyle="--",
        linewidth=2.0,
        color="#4338ca",
        label="NMI: Full-Cohort Hellinger (Restricted to Zero-Free) vs. Refitted Zero-Free Hellinger",
    )
    for x_val, y_val in zip(
        df_stability["k"], df_stability["ari_full_vs_zerofree_hellinger"]
    ):
        ax.annotate(
            f"{y_val:.3f}",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color="#0f766e",
        )
    ax.set_xticks(ks)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Partition Stability Score")
    ax.set_title(
        "Sample-Restriction Sensitivity Only: Hellinger Stability After Removing Zero-Containing Schools"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "zero_free_hellinger_stability.png")
    plt.close(fig)

    logger.info("Saved all 6 diagnostic and comparison figures to %s.", figures_dir)


# ---------------------------------------------------------------------------
# Objective Interpretation Summary Generator
# ---------------------------------------------------------------------------
def build_interpretation_summary(
    cohort_validation: dict[str, Any],
    df_geom_ari: pd.DataFrame,
    df_stability: pd.DataFrame,
    df_repro: pd.DataFrame | None,
) -> str:
    n_a = cohort_validation["cohort_counts"]["total_eligible_schools_cohort_a"]
    n_b = cohort_validation["cohort_counts"]["zero_free_schools_cohort_b"]
    n_exc = cohort_validation["cohort_counts"]["excluded_zero_containing_schools"]
    pct_ret = cohort_validation["cohort_counts"]["percentage_retained"]

    k2_geom = df_geom_ari.loc[df_geom_ari["k"] == 2].iloc[0]
    min_geom_row = df_geom_ari.loc[df_geom_ari["ari_clr_vs_hellinger"].idxmin()]
    max_geom_row = df_geom_ari.loc[df_geom_ari["ari_clr_vs_hellinger"].idxmax()]

    k2_stab = df_stability.loc[df_stability["k"] == 2].iloc[0]
    min_stab_row = df_stability.loc[df_stability["ari_full_vs_zerofree_hellinger"].idxmin()]
    max_stab_row = df_stability.loc[df_stability["ari_full_vs_zerofree_hellinger"].idxmax()]

    lines: list[str] = [
        "EXPERIMENT 05 — OBJECTIVE STATISTICAL INTERPRETATION SUMMARY",
        "=" * 72,
        "",
        "1. COHORT SELECTION & REPRESENTATIVENESS",
        f"- Cohort A (full eligible analytical cohort): {n_a:,} schools.",
        f"- Cohort B (strictly positive zero-free subset, p_ij > 0 for all 5 bands): "
        f"{n_b:,} schools ({pct_ret:.2f}% retained; {n_exc:,} schools excluded due to >= 1 zero band).",
        "- Zero replacement, pseudocounts, and post-transformation standardization were strictly omitted.",
        "- Caveat on selection bias: Zero-free schools constitute a non-random subset of the school population. "
        "Schools with small test-taker counts or extreme proficiency concentrations are disproportionately likely to "
        "record exact zeros in at least one band. Consequently, findings on Cohort B isolate geometric behavior on "
        "strictly positive compositions but do not directly generalize to zero-containing schools.",
        "",
        "2. PURE GEOMETRIC EFFECT: CLR VS. HELLINGER ON IDENTICAL ZERO-FREE SCHOOLS (COHORT B)",
        f"- At k = 2, CLR vs. Hellinger yields ARI = {k2_geom['ari_clr_vs_hellinger']:.4f} "
        f"(NMI = {k2_geom['nmi_clr_vs_hellinger']:.4f}; CLR sizes = [{k2_geom['clr_cluster_sizes']}]; "
        f"Hellinger sizes = [{k2_geom['hellinger_cluster_sizes']}]).",
        f"- Across k = {int(df_geom_ari['k'].min())}..{int(df_geom_ari['k'].max())}, geometry-dependent ARI ranges "
        f"from {min_geom_row['ari_clr_vs_hellinger']:.4f} (at k = {int(min_geom_row['k'])}) to "
        f"{max_geom_row['ari_clr_vs_hellinger']:.4f} (at k = {int(max_geom_row['k'])}).",
        "- Methodological interpretation: Even with zero replacement completely eliminated, CLR (Aitchison "
        "log-ratio geometry, which amplifies relative ratios near boundary values via log(p_ij)) and Hellinger "
        "(square-root simplex geometry, which bounds coordinate sensitivity near 0) weight compositional differences "
        "differently and therefore induce non-identical school partitions.",
        "",
        "3. SEPARATING ZERO-REPLACEMENT ARTIFACTS FROM GEOMETRIC CHOICE",
        "- Previously reported GBM-CLR vs. Hellinger ARI on zero-free schools was 0.0009 alongside Cramér's V = 0.80 "
        "with any-zero status and 97.9% cap saturation.",
        f"- Comparing the unreplaced zero-free CLR vs. Hellinger ARI at k = 2 ({k2_geom['ari_clr_vs_hellinger']:.4f}) "
        "against the legacy replacement-driven result (0.0009) separates two distinct mechanisms: (a) distortion "
        "caused by fitting centroids across imputed zero-replacement caps, and (b) intrinsic metric differences "
        "between Aitchison and Hellinger distances on positive compositions.",
        "- Neither geometry is mathematically invalid: CLR satisfies scale invariance and subcompositional coherence "
        "on the open simplex, whereas Hellinger embeds the closed simplex onto the positive orthant of a hypersphere "
        "and naturally accommodates boundary zeros without imputation.",
        "",
        "4. SAMPLE-RESTRICTION SENSITIVITY: FULL-COHORT VS. ZERO-FREE HELLINGER",
        f"- At k = 2, restricting full-cohort Hellinger assignments to Cohort B vs. refitting Hellinger directly "
        f"on Cohort B yields ARI = {k2_stab['ari_full_vs_zerofree_hellinger']:.4f} "
        f"(NMI = {k2_stab['nmi_full_vs_zerofree_hellinger']:.4f}).",
        f"- Across k = {int(df_stability['k'].min())}..{int(df_stability['k'].max())}, Hellinger subset-refit "
        f"stability ARI ranges from {min_stab_row['ari_full_vs_zerofree_hellinger']:.4f} "
        f"(at k = {int(min_stab_row['k'])}) to {max_stab_row['ari_full_vs_zerofree_hellinger']:.4f} "
        f"(at k = {int(max_stab_row['k'])}).",
        "- This comparison measures centroid drift from removing zero-containing schools within a fixed geometry, "
        "which is conceptually distinct from comparing CLR vs. Hellinger on a fixed school set.",
    ]

    if df_repro is not None:
        prim = df_repro.loc[df_repro["check_type"] == "primary_recomputation"].iloc[0]
        lines.extend(
            [
                "",
                "5. AUTHORITATIVE FINAL HELLINGER k = 2 VERIFICATION",
                f"- Primary recomputation vs. supplied assignments (n = {int(prim['n_schools_compared']):,}): "
                f"ARI = {prim['ari_vs_authoritative']:.6f}, NMI = {prim['nmi_vs_authoritative']:.6f}, "
                f"membership mismatches = {int(prim['membership_mismatches'])} "
                f"({prim['aligned_agreement_pct']:.2f}% aligned agreement).",
                f"- Exact reproduction verified: {bool(prim['exact_reproduction_verified'])}.",
            ]
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    validate_cli_arguments(args)

    paths = create_run_directories(args.output_root)
    logger = setup_logger(paths["logs"] / "execution.log")
    logger.info("Initialized Experiment 05 run at %s", paths["run_dir"])

    # 1. Load & validate analytical cohorts
    cohort_a, cohort_b, cohort_validation = load_and_validate_cohort(args, logger)

    # Save cohort_comparison.csv
    s_all = cohort_validation["sample_size_distribution"]["cohort_a_all_eligible"]
    s_ret = cohort_validation["sample_size_distribution"]["cohort_b_zero_free_retained"]
    s_exc = cohort_validation["sample_size_distribution"]["excluded_zero_containing"]
    total_a = cohort_validation["cohort_counts"]["total_eligible_schools_cohort_a"]

    df_cohort_comp = pd.DataFrame(
        [
            {
                "cohort_label": "Cohort_A_Full_Eligible",
                "school_count": s_all["count"],
                "pct_of_cohort_a": 100.0,
                "total_learners": int(round(s_all["total_learners"])),
                "sample_size_mean": s_all["mean"],
                "sample_size_sd": s_all["sd"],
                "sample_size_min": s_all["min"],
                "sample_size_q25": s_all["q25"],
                "sample_size_median": s_all["median"],
                "sample_size_q75": s_all["q75"],
                "sample_size_iqr": s_all["iqr"],
                "sample_size_max": s_all["max"],
            },
            {
                "cohort_label": "Cohort_B_Zero_Free_Retained",
                "school_count": s_ret["count"],
                "pct_of_cohort_a": round(100.0 * s_ret["count"] / total_a, 4),
                "total_learners": int(round(s_ret["total_learners"])),
                "sample_size_mean": s_ret["mean"],
                "sample_size_sd": s_ret["sd"],
                "sample_size_min": s_ret["min"],
                "sample_size_q25": s_ret["q25"],
                "sample_size_median": s_ret["median"],
                "sample_size_q75": s_ret["q75"],
                "sample_size_iqr": s_ret["iqr"],
                "sample_size_max": s_ret["max"],
            },
            {
                "cohort_label": "Excluded_Zero_Containing",
                "school_count": s_exc["count"],
                "pct_of_cohort_a": round(100.0 * s_exc["count"] / total_a, 4),
                "total_learners": int(round(s_exc["total_learners"])),
                "sample_size_mean": s_exc["mean"],
                "sample_size_sd": s_exc["sd"],
                "sample_size_min": s_exc["min"],
                "sample_size_q25": s_exc["q25"],
                "sample_size_median": s_exc["median"],
                "sample_size_q75": s_exc["q75"],
                "sample_size_iqr": s_exc["iqr"],
                "sample_size_max": s_exc["max"],
            },
        ]
    )
    df_cohort_comp.to_csv(paths["tables"] / "cohort_comparison.csv", index=False)

    # 2. Transformations & alignment checks
    X_clr_b, X_hel_b, X_hel_a, clr_validation, alignment_validation = compute_transformations(
        cohort_a, cohort_b, logger
    )

    (paths["diagnostics"] / "zero_free_cohort_validation.json").write_text(
        json.dumps(cohort_validation, indent=2), encoding="utf-8"
    )
    (paths["diagnostics"] / "clr_transform_validation.json").write_text(
        json.dumps(clr_validation, indent=2), encoding="utf-8"
    )
    (paths["diagnostics"] / "feature_alignment_validation.json").write_text(
        json.dumps(alignment_validation, indent=2), encoding="utf-8"
    )

    # Deterministic Silhouette subsample indices (if requested and smaller than Cohort B)
    sil_indices_b: np.ndarray | None = None
    if args.silhouette_sample_size is not None and args.silhouette_sample_size < len(cohort_b):
        rng = np.random.default_rng(args.random_state)
        sil_indices_b = np.sort(
            rng.choice(len(cohort_b), size=args.silhouette_sample_size, replace=False)
        )
        logger.info(
            "Using deterministic Silhouette subsample of %d/%d zero-free schools across both geometries.",
            len(sil_indices_b),
            len(cohort_b),
        )

    # 3. Clustering across k = 2..8
    k_values = sorted(args.k_values)
    zero_free_mask_a = cohort_a["is_zero_free"].to_numpy()

    clr_metrics_rows: list[dict[str, Any]] = []
    hel_metrics_rows: list[dict[str, Any]] = []
    geom_ari_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []

    clr_labels_by_k: dict[int, np.ndarray] = {}
    hel_b_labels_by_k: dict[int, np.ndarray] = {}
    hel_a_labels_by_k: dict[int, np.ndarray] = {}

    for k in k_values:
        logger.info(
            "Fitting K-Means for k=%d (random_state=%d, n_init=%d, max_iter=%d)...",
            k,
            args.random_state,
            args.n_init,
            args.max_iter,
        )

        # Fit on identical zero-free schools (Cohort B)
        lbl_clr_b, inertia_clr_b, iter_clr_b = fit_kmeans(
            X_clr_b, k, args.random_state, args.n_init, args.max_iter
        )
        lbl_hel_b, inertia_hel_b, iter_hel_b = fit_kmeans(
            X_hel_b, k, args.random_state, args.n_init, args.max_iter
        )

        # Fit Hellinger on full Cohort A for stability & reproduction analyses
        lbl_hel_a, inertia_hel_a, iter_hel_a = fit_kmeans(
            X_hel_a, k, args.random_state, args.n_init, args.max_iter
        )
        lbl_hel_a_restricted_to_b = lbl_hel_a[zero_free_mask_a]

        clr_labels_by_k[k] = lbl_clr_b
        hel_b_labels_by_k[k] = lbl_hel_b
        hel_a_labels_by_k[k] = lbl_hel_a

        # Internal metrics in each representation's own space
        m_clr_b = compute_internal_metrics(X_clr_b, lbl_clr_b, inertia_clr_b, sil_indices_b)
        clr_metrics_rows.append(
            {
                "k": k,
                "cohort": "Cohort_B_Zero_Free",
                "representation": "CLR_Unstandardized",
                "n_schools": len(cohort_b),
                "silhouette_sample_n": (
                    len(sil_indices_b) if sil_indices_b is not None else len(cohort_b)
                ),
                **m_clr_b,
                "n_iter_converged": iter_clr_b,
                "cluster_sizes": format_cluster_sizes(lbl_clr_b, k),
            }
        )

        m_hel_b = compute_internal_metrics(X_hel_b, lbl_hel_b, inertia_hel_b, sil_indices_b)
        m_hel_a = compute_internal_metrics(X_hel_a, lbl_hel_a, inertia_hel_a, None)
        hel_metrics_rows.append(
            {
                "k": k,
                "cohort": "Cohort_B_Zero_Free",
                "representation": "Hellinger_Unstandardized",
                "n_schools": len(cohort_b),
                "silhouette_sample_n": (
                    len(sil_indices_b) if sil_indices_b is not None else len(cohort_b)
                ),
                **m_hel_b,
                "n_iter_converged": iter_hel_b,
                "cluster_sizes": format_cluster_sizes(lbl_hel_b, k),
                "full_cohort_a_n_schools": len(cohort_a),
                "full_cohort_a_silhouette": m_hel_a["silhouette_score"],
                "full_cohort_a_calinski_harabasz": m_hel_a["calinski_harabasz_index"],
                "full_cohort_a_davies_bouldin": m_hel_a["davies_bouldin_index"],
                "full_cohort_a_inertia_wss": m_hel_a["inertia_wss"],
                "full_cohort_a_n_iter": iter_hel_a,
                "full_cohort_a_cluster_sizes": format_cluster_sizes(lbl_hel_a, k),
            }
        )

        # Comparison 1: Geometry effect on identical zero-free schools
        ari_geom = float(adjusted_rand_score(lbl_clr_b, lbl_hel_b))
        nmi_geom = float(normalized_mutual_info_score(lbl_clr_b, lbl_hel_b))
        _, _, aligned_agree_geom = hungarian_align_labels(lbl_hel_b, lbl_clr_b, k)

        geom_ari_rows.append(
            {
                "k": k,
                "n_zero_free_schools": len(cohort_b),
                "ari_clr_vs_hellinger": ari_geom,
                "nmi_clr_vs_hellinger": nmi_geom,
                "hungarian_aligned_agreement_pct": round(aligned_agree_geom, 4),
                "clr_cluster_sizes": format_cluster_sizes(lbl_clr_b, k),
                "hellinger_cluster_sizes": format_cluster_sizes(lbl_hel_b, k),
                "crosstab_clr_rows_vs_hellinger_cols_json": serialize_crosstab(
                    lbl_clr_b, lbl_hel_b
                ),
            }
        )

        # Comparison 2: Sample-restriction stability (Full Hellinger restricted to B vs Refitted B)
        ari_stab = float(adjusted_rand_score(lbl_hel_a_restricted_to_b, lbl_hel_b))
        nmi_stab = float(normalized_mutual_info_score(lbl_hel_a_restricted_to_b, lbl_hel_b))
        _, _, aligned_agree_stab = hungarian_align_labels(
            lbl_hel_a_restricted_to_b, lbl_hel_b, k
        )

        stability_rows.append(
            {
                "k": k,
                "n_full_cohort_schools": len(cohort_a),
                "n_zero_free_schools": len(cohort_b),
                "ari_full_vs_zerofree_hellinger": ari_stab,
                "nmi_full_vs_zerofree_hellinger": nmi_stab,
                "hungarian_aligned_agreement_pct": round(aligned_agree_stab, 4),
                "full_hellinger_restricted_sizes": format_cluster_sizes(
                    lbl_hel_a_restricted_to_b, k
                ),
                "refitted_zerofree_hellinger_sizes": format_cluster_sizes(lbl_hel_b, k),
                "crosstab_full_restricted_rows_vs_refitted_cols_json": serialize_crosstab(
                    lbl_hel_a_restricted_to_b, lbl_hel_b
                ),
            }
        )

        logger.info(
            "k=%d | Geometry ARI (CLR vs Hellinger)=%.4f (NMI=%.4f) | "
            "Hellinger Subset-Refit Stability ARI=%.4f (NMI=%.4f)",
            k,
            ari_geom,
            nmi_geom,
            ari_stab,
            nmi_stab,
        )

    df_clr_metrics = pd.DataFrame(clr_metrics_rows)
    df_hel_metrics = pd.DataFrame(hel_metrics_rows)
    df_geom_ari = pd.DataFrame(geom_ari_rows)
    df_stability = pd.DataFrame(stability_rows)

    df_clr_metrics.to_csv(paths["tables"] / "clr_clustering_metrics.csv", index=False)
    df_hel_metrics.to_csv(paths["tables"] / "hellinger_clustering_metrics.csv", index=False)
    df_geom_ari.to_csv(paths["tables"] / "geometry_ari_comparison.csv", index=False)
    df_stability.to_csv(paths["tables"] / "zero_free_membership_stability.csv", index=False)

    # 4. Untransformed compositional cluster profiles
    df_profiles = build_cluster_profiles(
        cohort_b=cohort_b,
        clr_labels_by_k=clr_labels_by_k,
        hel_labels_by_k=hel_b_labels_by_k,
        sample_size_col=args.sample_size_col,
        logger=logger,
    )
    df_profiles.to_csv(paths["tables"] / "cluster_profile_comparison.csv", index=False)

    # 5. Authoritative Hellinger k = 2 verification (if --assignments supplied)
    df_repro: pd.DataFrame | None = None
    if args.assignments is not None:
        df_repro = verify_final_hellinger_model(
            cohort_a=cohort_a,
            X_hel_a=X_hel_a,
            recomputed_hel_a_k2=hel_a_labels_by_k[2],
            args=args,
            logger=logger,
        )
        df_repro.to_csv(paths["tables"] / "final_hellinger_reproduction_check.csv", index=False)

    # 6. Visualizations
    generate_figures(
        figures_dir=paths["figures"],
        cohort_a=cohort_a,
        cohort_b=cohort_b,
        cohort_validation=cohort_validation,
        df_geom_ari=df_geom_ari,
        df_stability=df_stability,
        df_clr_metrics=df_clr_metrics,
        df_hel_metrics=df_hel_metrics,
        df_profiles=df_profiles,
        sample_size_col=args.sample_size_col,
        logger=logger,
    )

    # 7. Interpretation summary & run metadata
    summary_text = build_interpretation_summary(
        cohort_validation=cohort_validation,
        df_geom_ari=df_geom_ari,
        df_stability=df_stability,
        df_repro=df_repro,
    )
    (paths["diagnostics"] / "interpretation_summary.txt").write_text(
        summary_text, encoding="utf-8"
    )

    run_metadata: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(paths["run_dir"]),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy.__version__,
            "scikit_learn_version": sklearn.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "inputs": {
            "input_path": str(args.input),
            "input_sha256": compute_sha256(args.input),
            "detected_input_scale": cohort_validation["detected_input_scale"],
            "scale_divisor_applied": cohort_validation["scale_divisor_applied"],
            "assignments_path": str(args.assignments) if args.assignments else None,
            "assignments_sha256": compute_sha256(args.assignments) if args.assignments else None,
            "school_id_col": args.school_id_col,
            "assignment_id_col": args.assignment_id_col,
            "cluster_col": args.cluster_col,
            "sample_size_col": args.sample_size_col,
            "min_sample_size_fallback": args.min_sample_size if args.assignments is None else None,
        },
        "clustering_hyperparameters": {
            "k_values": k_values,
            "random_state": args.random_state,
            "n_init": args.n_init,
            "max_iter": args.max_iter,
            "silhouette_sample_size": args.silhouette_sample_size,
            "zero_replacement": None,
            "post_transform_standardization": False,
        },
        "headline_results": {
            "cohort_a_schools": int(len(cohort_a)),
            "cohort_b_zero_free_schools": int(len(cohort_b)),
            "k2_geometry_ari_clr_vs_hellinger": float(
                df_geom_ari.loc[df_geom_ari["k"] == 2, "ari_clr_vs_hellinger"].iloc[0]
            ),
            "k2_geometry_nmi_clr_vs_hellinger": float(
                df_geom_ari.loc[df_geom_ari["k"] == 2, "nmi_clr_vs_hellinger"].iloc[0]
            ),
            "k2_hellinger_subset_refit_stability_ari": float(
                df_stability.loc[df_stability["k"] == 2, "ari_full_vs_zerofree_hellinger"].iloc[0]
            ),
            "k2_hellinger_subset_refit_stability_nmi": float(
                df_stability.loc[df_stability["k"] == 2, "nmi_full_vs_zerofree_hellinger"].iloc[0]
            ),
        },
    }
    (paths["run_dir"] / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )

    logger.info("Experiment 05 completed successfully. All artifacts written to %s", paths["run_dir"])


if __name__ == "__main__":
    main()