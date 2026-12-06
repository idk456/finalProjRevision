#!/usr/bin/env python3
"""
EXPERIMENT 07 — K-RANGE ZERO-ASSOCIATION AND MEMBERSHIP-STABILITY AUDIT
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Evaluates across k = 2..8 under Hellinger K-Means (h_ij = sqrt(p_ij)):
  Part A: Construction of six binary zero-status indicators without zero replacement.
  Part B: Contingency-table association (chi-square, Cramér's V, expected-frequency checks,
          deterministic Monte Carlo permutation tests, and Holm multiple-testing corrections).
  Part C: Within-Hellinger membership stability on strictly zero-free schools (full-cohort
          restricted labels vs. zero-free-refitted model labels).
  Part D: Optional historical GBM-CLR vs. Hellinger agreement on identical zero-free schools.
  Part E: Cluster-size diagnostics (school counts/shares and pooled learner counts/shares).
  Part F: Publication-grade 300-DPI Matplotlib diagnostics figures.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


COMPOSITIONAL_COLS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

COMPONENT_LABELS: dict[str, str] = {
    "school_low_emerging_percent": "Low Emerging",
    "school_high_emerging_percent": "High Emerging",
    "school_developing_percent": "Developing",
    "school_transitioning_percent": "Transitioning",
    "school_at_grade_level_percent": "At Grade Level",
}

ZERO_INDICATORS: list[tuple[str, str]] = [
    ("any_zero", "Any Zero"),
    ("zero_low_emerging", "Low Emerging Zero"),
    ("zero_high_emerging", "High Emerging Zero"),
    ("zero_developing", "Developing Zero"),
    ("zero_transitioning", "Transitioning Zero"),
    ("zero_at_grade_level", "At Grade Level Zero"),
]

SIZE_COL: str = "n_test_takers"
K_RANGE: list[int] = [2, 3, 4, 5, 6, 7, 8]


def print_environment_versions() -> dict[str, str]:
    """Print and return runtime library versions at startup."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    print("=== Runtime Dependency Versions ===")
    for pkg, ver in versions.items():
        print(f"  {pkg}: {ver}")
    print("===================================")
    return versions


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Experiment 07: K-Range Zero-Association and Membership-Stability Audit"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input CRLA dataset CSV (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/final_verification/exp07_k_range_zero_diagnostics"),
        help="Root directory for timestamped experiment outputs.",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help="Optional path to authoritative final Hellinger assignment CSV (e.g., k=2).",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default=None,
        help="School identifier column name in --input (required when joining external assignment files).",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help="School identifier column name in --assignments.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help="Cluster assignment column name in --assignments.",
    )
    parser.add_argument(
        "--minimum-n",
        type=int,
        default=12,
        help="Minimum n_test_takers filter when --assignments is not supplied (default: 12).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Deterministic random seed for K-Means and permutation tests (default: 42).",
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
        help="Maximum iterations per K-Means run (default: 500).",
    )
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=1000,
        help="Sample size for silhouette score estimation when N exceeds threshold (default: 1000).",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=2000,
        help="Number of Monte Carlo label permutations when chi-square assumptions are flagged (default: 2000).",
    )
    parser.add_argument(
        "--gbmclr-assignments",
        type=Path,
        default=None,
        help="Optional path to historical long-format GBM-CLR assignments CSV.",
    )
    parser.add_argument(
        "--gbmclr-id-col",
        type=str,
        default=None,
        help="School identifier column name in --gbmclr-assignments.",
    )
    parser.add_argument(
        "--gbmclr-k-col",
        type=str,
        default=None,
        help="Cluster count (k) column name in --gbmclr-assignments.",
    )
    parser.add_argument(
        "--gbmclr-cluster-col",
        type=str,
        default=None,
        help="Cluster label column name in --gbmclr-assignments.",
    )
    return parser.parse_args()


def create_run_directories(output_root: Path) -> dict[str, Path]:
    """Create a unique timestamped run directory without overwriting existing runs."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    if run_dir.exists():
        micro_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = output_root / f"run_{micro_ts}"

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
    """Configure dual file and console logging."""
    logger = logging.getLogger("exp07_k_range_zero_diagnostics")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def normalize_id_series(series: pd.Series, label: str) -> pd.Series:
    """Preserve school IDs strictly as cleaned non-empty strings."""
    if series.isna().any():
        n_na = int(series.isna().sum())
        raise ValueError(f"{label} contains {n_na} missing/NaN identifier values.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any() or (cleaned.str.lower() == "nan").any():
        raise ValueError(f"{label} contains empty or 'nan' string identifiers.")
    return cleaned


def validate_unique_ids(ids: pd.Series, label: str) -> None:
    """Ensure identifiers are strictly unique for 1-to-1 joins."""
    dup_mask = ids.duplicated(keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        sample_dups = ids[dup_mask].unique()[:5].tolist()
        raise ValueError(
            f"{label} contains {n_dups} duplicate identifier rows (sample: {sample_dups}). "
            "One-to-one join cannot proceed safely."
        )


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """
    Apply Holm-Bonferroni step-down multiple testing correction.
    NaN p-values remain NaN and are excluded from the family test count m.
    """
    p_arr = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_arr, np.nan, dtype=float)
    valid_mask = ~np.isnan(p_arr)
    valid_p = p_arr[valid_mask]
    m = len(valid_p)
    if m == 0:
        return adjusted

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]
    multipliers = np.arange(m, 0, -1, dtype=float)
    raw_adj = sorted_p * multipliers
    monotone_adj = np.minimum(1.0, np.maximum.accumulate(raw_adj))

    unsorted_adj = np.empty_like(monotone_adj)
    unsorted_adj[order] = monotone_adj
    adjusted[valid_mask] = unsorted_adj
    return adjusted


def load_and_validate_cohort(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame | None, dict[str, Any]]:
    """
    Load CRLA input data, validate proportions and sample sizes, construct the
    authoritative analytical cohort, and compute Hellinger coordinates.
    """
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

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
                f"When --assignments is supplied, you must also specify: {', '.join(missing_flags)}"
            )

    if args.gbmclr_assignments is not None:
        if not args.gbmclr_assignments.exists():
            raise FileNotFoundError(
                f"Historical GBM-CLR file not found: {args.gbmclr_assignments}"
            )
        missing_gbm_flags = [
            flag
            for flag, val in [
                ("--school-id-col", args.school_id_col),
                ("--gbmclr-id-col", args.gbmclr_id_col),
                ("--gbmclr-k-col", args.gbmclr_k_col),
                ("--gbmclr-cluster-col", args.gbmclr_cluster_col),
            ]
            if not val
        ]
        if missing_gbm_flags:
            raise ValueError(
                "When --gbmclr-assignments is supplied, you must also specify: "
                + ", ".join(missing_gbm_flags)
            )

    dtype_map: dict[str, Any] = {}
    if args.school_id_col:
        dtype_map[args.school_id_col] = str

    raw_df = pd.read_csv(args.input, dtype=dtype_map)
    logger.info(f"Loaded input dataset: {args.input} ({len(raw_df):,} rows, {len(raw_df.columns)} columns)")

    required_cols = COMPOSITIONAL_COLS + [SIZE_COL]
    if args.school_id_col:
        required_cols.append(args.school_id_col)
    missing_cols = [c for c in required_cols if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {args.input}: {missing_cols}")

    df = raw_df.copy()
    if args.school_id_col:
        df["school_id"] = normalize_id_series(df[args.school_id_col], f"--input[{args.school_id_col}]")
        validate_unique_ids(df["school_id"], f"--input[{args.school_id_col}]")
    else:
        df["school_id"] = [f"ROW_{i:06d}" for i in range(len(df))]
        logger.warning(
            "No --school-id-col provided; generated synthetic row IDs (ROW_000000..). "
            "Pass --school-id-col if joining external assignment files."
        )

    # Validate n_test_takers
    df[SIZE_COL] = pd.to_numeric(df[SIZE_COL], errors="raise")
    if df[SIZE_COL].isna().any() or (df[SIZE_COL] <= 0).any():
        raise ValueError(f"Column '{SIZE_COL}' contains NaN or non-positive values.")

    # Validate compositional percentages and convert to proportions
    pct_matrix = df[COMPOSITIONAL_COLS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isnan(pct_matrix).any():
        raise ValueError("Compositional columns contain NaN values.")
    if (pct_matrix < 0.0).any():
        neg_count = int((pct_matrix < 0.0).sum())
        raise ValueError(
            f"Compositional columns contain {neg_count} negative entries. "
            "Negative proportions are invalid and must not be classified as zeros."
        )
    if (pct_matrix > 100.0 + 1e-6).any():
        over_count = int((pct_matrix > 100.0 + 1e-6).sum())
        raise ValueError(f"Compositional columns contain {over_count} entries exceeding 100%.")

    prop_matrix = pct_matrix / 100.0
    row_sums = prop_matrix.sum(axis=1)
    max_sum_dev = float(np.max(np.abs(row_sums - 1.0)))
    n_outside_1pct = int(np.sum(np.abs(row_sums - 1.0) > 0.01))
    logger.info(
        f"Compositional proportion sum check: mean={row_sums.mean():.6f}, "
        f"min={row_sums.min():.6f}, max={row_sums.max():.6f}, "
        f"max_abs_dev_from_1={max_sum_dev:.6f}, rows_outside_1pct={n_outside_1pct}"
    )

    matching_validation: dict[str, Any] = {
        "input_total_rows": int(len(df)),
        "row_sum_mean": float(row_sums.mean()),
        "row_sum_min": float(row_sums.min()),
        "row_sum_max": float(row_sums.max()),
        "max_abs_deviation_from_unity": max_sum_dev,
        "rows_with_sum_deviation_gt_0_01": n_outside_1pct,
        "authoritative_cohort_source": None,
        "hellinger_reference_file": None,
        "gbmclr_comparison_status": "not_requested",
    }

    ref_assignments_df: pd.DataFrame | None = None

    if args.assignments is not None:
        assign_raw = pd.read_csv(
            args.assignments,
            dtype={args.assignment_id_col: str},
        )
        for req_a_col in [args.assignment_id_col, args.cluster_col]:
            if req_a_col not in assign_raw.columns:
                raise ValueError(f"Column '{req_a_col}' not found in {args.assignments}")

        assign_df = pd.DataFrame(
            {
                "school_id": normalize_id_series(
                    assign_raw[args.assignment_id_col],
                    f"--assignments[{args.assignment_id_col}]",
                ),
                "reference_cluster": assign_raw[args.cluster_col],
            }
        )
        if assign_df["reference_cluster"].isna().any():
            raise ValueError(f"Column '{args.cluster_col}' in {args.assignments} contains NaN values.")
        validate_unique_ids(assign_df["school_id"], f"--assignments[{args.assignment_id_col}]")

        input_id_set = set(df["school_id"])
        assign_id_set = set(assign_df["school_id"])
        missing_in_input = sorted(assign_id_set - input_id_set)
        excluded_from_input = sorted(input_id_set - assign_id_set)

        matching_validation["authoritative_cohort_source"] = "assignments_file"
        matching_validation["hellinger_reference_file"] = {
            "path": str(args.assignments),
            "assignment_rows": int(len(assign_df)),
            "matched_in_input": int(len(assign_id_set & input_id_set)),
            "in_assignments_missing_from_input": int(len(missing_in_input)),
            "sample_missing_from_input": missing_in_input[:10],
            "in_input_excluded_from_cohort": int(len(excluded_from_input)),
            "reference_unique_clusters": int(assign_df["reference_cluster"].nunique()),
        }

        if missing_in_input:
            raise ValueError(
                f"{len(missing_in_input)} school IDs in --assignments were not found in --input "
                f"(sample: {missing_in_input[:5]}). Refusing partial silent join."
            )

        # Preserve authoritative cohort membership and order from assignment file
        merged = assign_df.merge(df, on="school_id", how="inner", validate="one_to_one")
        cohort_df = merged.drop(columns=["reference_cluster"]).reset_index(drop=True)
        ref_assignments_df = merged[["school_id", "reference_cluster"]].reset_index(drop=True)
        logger.info(
            f"Authoritative cohort established from --assignments: {len(cohort_df):,} schools "
            f"(excluded {len(excluded_from_input):,} non-cohort rows from raw input)."
        )
    else:
        cohort_mask = df[SIZE_COL] >= args.minimum_n
        cohort_df = df.loc[cohort_mask].reset_index(drop=True)
        matching_validation["authoritative_cohort_source"] = f"minimum_n_filter (>={args.minimum_n})"
        matching_validation["minimum_n_threshold"] = int(args.minimum_n)
        matching_validation["rows_excluded_below_minimum_n"] = int((~cohort_mask).sum())
        logger.info(
            f"Cohort established via {SIZE_COL} >= {args.minimum_n}: {len(cohort_df):,} schools "
            f"(excluded {int((~cohort_mask).sum()):,} rows)."
        )

    if len(cohort_df) <= max(K_RANGE):
        raise ValueError(
            f"Analytical cohort size ({len(cohort_df)}) is too small for k up to {max(K_RANGE)}."
        )

    P = cohort_df[COMPOSITIONAL_COLS].to_numpy(dtype=float) / 100.0
    # Guard against negative values again on analytical cohort
    if (P < 0.0).any():
        raise ValueError("Analytical cohort contains negative proportions.")
    # Exact zero stays exact zero; no zero replacement is applied
    H = np.sqrt(P)
    matching_validation["analytical_cohort_size"] = int(len(cohort_df))
    matching_validation["total_pooled_learners"] = int(cohort_df[SIZE_COL].sum())

    return cohort_df, P, H, ref_assignments_df, matching_validation


def construct_zero_indicators(P: np.ndarray) -> pd.DataFrame:
    """
    PART A: Construct six binary zero-status indicators (1 = exact zero proportion, 0 = positive).
    Validates that no negative proportions exist before evaluating P == 0.0.
    """
    if (P < 0.0).any():
        raise ValueError("Cannot construct zero indicators: negative proportions detected.")

    zero_bool = P == 0.0
    zero_df = pd.DataFrame(
        {
            "any_zero": zero_bool.any(axis=1).astype(int),
            "zero_low_emerging": zero_bool[:, 0].astype(int),
            "zero_high_emerging": zero_bool[:, 1].astype(int),
            "zero_developing": zero_bool[:, 2].astype(int),
            "zero_transitioning": zero_bool[:, 3].astype(int),
            "zero_at_grade_level": zero_bool[:, 4].astype(int),
        }
    )
    return zero_df


def fit_hellinger_kmeans(
    H: np.ndarray,
    k: int,
    random_state: int,
    n_init: int,
    max_iter: int,
) -> tuple[np.ndarray, float]:
    """Fit Hellinger K-Means with identical deterministic parameters."""
    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=n_init,
        max_iter=max_iter,
    )
    labels = model.fit_predict(H)
    return labels, float(model.inertia_)


def validate_k2_reproduction(
    cohort_df: pd.DataFrame,
    labels_k2: np.ndarray,
    ref_assignments_df: pd.DataFrame,
    matching_validation: dict[str, Any],
    logger: logging.Logger,
) -> pd.DataFrame | None:
    """
    Compare recomputed full-cohort k=2 Hellinger assignments against supplied
    final k=2 Hellinger assignment file.
    """
    ref_labels = ref_assignments_df["reference_cluster"].to_numpy()
    unique_ref = pd.unique(ref_labels)
    n_ref_clusters = len(unique_ref)

    if n_ref_clusters != 2:
        msg = (
            f"Supplied assignment file has {n_ref_clusters} unique cluster labels "
            "(expected 2 for k=2 reproduction check). Reporting ARI without forced 2x2 alignment."
        )
        logger.warning(msg)
        ari = float(adjusted_rand_score(ref_labels, labels_k2))
        nmi = float(normalized_mutual_info_score(ref_labels, labels_k2))
        matching_validation["k2_reproduction_check"] = {
            "status": "non_k2_reference_file",
            "reference_unique_clusters": int(n_ref_clusters),
            "ari": ari,
            "nmi": nmi,
            "exact_reproduction_verified": False,
        }
        return pd.DataFrame(
            [
                {
                    "k_recomputed": 2,
                    "reference_unique_clusters": int(n_ref_clusters),
                    "n_schools": int(len(cohort_df)),
                    "ari": ari,
                    "nmi": nmi,
                    "n_mismatches": np.nan,
                    "mismatch_rate": np.nan,
                    "exact_reproduction_verified": False,
                }
            ]
        )

    # Optimal 1-to-1 cluster alignment via Hungarian algorithm
    ct = pd.crosstab(
        pd.Series(ref_labels, name="reference"),
        pd.Series(labels_k2, name="recomputed"),
    )
    row_ind, col_ind = linear_sum_assignment(-ct.to_numpy())
    mapping = {
        int(ct.columns[c]): ct.index[r]
        for r, c in zip(row_ind, col_ind)
    }
    aligned_recomputed = np.array([mapping[int(lbl)] for lbl in labels_k2], dtype=object)
    mismatches = aligned_recomputed != ref_labels
    n_mismatches = int(mismatches.sum())
    mismatch_rate = float(n_mismatches / len(ref_labels))
    ari = float(adjusted_rand_score(ref_labels, labels_k2))
    nmi = float(normalized_mutual_info_score(ref_labels, labels_k2))
    verified = bool(n_mismatches == 0 and np.isclose(ari, 1.0))

    matching_validation["k2_reproduction_check"] = {
        "status": "completed",
        "n_schools": int(len(cohort_df)),
        "ari": ari,
        "nmi": nmi,
        "n_mismatches": n_mismatches,
        "mismatch_rate": mismatch_rate,
        "label_mapping_recomputed_to_reference": {str(k_): str(v_) for k_, v_ in mapping.items()},
        "exact_reproduction_verified": verified,
    }
    logger.info(
        f"k=2 reference comparison: ARI={ari:.6f}, NMI={nmi:.6f}, "
        f"mismatches={n_mismatches}/{len(ref_labels)} ({mismatch_rate:.4%}), "
        f"exact_reproduction_verified={verified}"
    )

    repro_df = pd.DataFrame(
        [
            {
                "k_recomputed": 2,
                "reference_unique_clusters": 2,
                "n_schools": int(len(cohort_df)),
                "ari": ari,
                "nmi": nmi,
                "n_mismatches": n_mismatches,
                "mismatch_rate": mismatch_rate,
                "label_mapping": json.dumps({str(k_): str(v_) for k_, v_ in mapping.items()}),
                "contingency_table_json": json.dumps(ct.to_dict()),
                "exact_reproduction_verified": verified,
            }
        ]
    )
    return repro_df


def monte_carlo_chi2_permutation(
    labels: np.ndarray,
    zero_binary: np.ndarray,
    k: int,
    obs_chi2: float,
    n_permutations: int,
    seed: int,
) -> float:
    """
    Deterministic Monte Carlo permutation test for k x 2 contingency table:
    - Preserves exact cluster sizes (labels array fixed)
    - Preserves exact marginal zero-status count (randomly permutes zero_binary)
    - Computes empirical p-value with +1 Monte Carlo continuity correction:
      (1 + count(chi2_perm >= obs_chi2)) / (1 + n_permutations)
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    cluster_sizes = np.bincount(labels, minlength=k).astype(float)
    total_ones = float(zero_binary.sum())
    total_zeros = float(n - total_ones)

    if total_ones == 0.0 or total_zeros == 0.0 or np.any(cluster_sizes == 0.0):
        return float("nan")

    exp_ones = cluster_sizes * (total_ones / n)
    exp_zeros = cluster_sizes * (total_zeros / n)

    exceed_count = 0
    batch_size = min(500, n_permutations)
    remaining = n_permutations

    while remaining > 0:
        b = min(batch_size, remaining)
        # Generate b random permutations of zero_binary
        noise = rng.random((b, n))
        perm_idx = np.argsort(noise, axis=1)
        perm_z = zero_binary[perm_idx]  # shape (b, n)

        # Count ones per cluster in each permutation
        obs_ones = np.zeros((b, k), dtype=float)
        for c in range(k):
            mask_c = labels == c
            obs_ones[:, c] = perm_z[:, mask_c].sum(axis=1)

        obs_zeros = cluster_sizes[None, :] - obs_ones
        chi2_perm = np.sum(
            ((obs_ones - exp_ones[None, :]) ** 2) / exp_ones[None, :]
            + ((obs_zeros - exp_zeros[None, :]) ** 2) / exp_zeros[None, :],
            axis=1,
        )
        exceed_count += int(np.sum(chi2_perm >= (obs_chi2 - 1e-12)))
        remaining -= b

    return float((1 + exceed_count) / (1 + n_permutations))


def evaluate_zero_associations(
    cluster_assignments: dict[int, np.ndarray],
    zero_df: pd.DataFrame,
    random_state: int,
    n_permutations: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    PART B: Evaluate contingency-table association between cluster membership and all
    six zero indicators across k = 2..8, with assumption checks, permutation p-values,
    and separate Holm-Bonferroni corrections.
    """
    records: list[dict[str, Any]] = []
    rate_records: list[dict[str, Any]] = []

    for k in K_RANGE:
        labels = cluster_assignments[k]
        for ind_idx, (ind_col, ind_label) in enumerate(ZERO_INDICATORS):
            z = zero_df[ind_col].to_numpy(dtype=int)
            ct_df = pd.crosstab(
                pd.Series(labels, name="cluster"),
                pd.Series(z, name="zero_status"),
            ).reindex(index=range(k), columns=[0, 1], fill_value=0)

            obs = ct_df.to_numpy(dtype=float)
            row_sums = obs.sum(axis=1)
            col_sums = obs.sum(axis=0)
            active_rows = int(np.sum(row_sums > 0))
            active_cols = int(np.sum(col_sums > 0))

            # Cluster-level zero counts and percentages
            cluster_zero_counts: dict[str, int] = {}
            cluster_zero_pcts: dict[str, float] = {}
            for c in range(k):
                n_c = int(row_sums[c])
                z_c = int(obs[c, 1])
                pct_c = float((z_c / n_c) * 100.0) if n_c > 0 else float("nan")
                cluster_zero_counts[f"cluster_{c}"] = z_c
                cluster_zero_pcts[f"cluster_{c}"] = pct_c
                rate_records.append(
                    {
                        "k": k,
                        "indicator": ind_col,
                        "indicator_label": ind_label,
                        "cluster": c,
                        "cluster_n_schools": n_c,
                        "cluster_zero_count": z_c,
                        "cluster_zero_pct": pct_c,
                    }
                )

            valid_pcts = [v for v in cluster_zero_pcts.values() if not np.isnan(v)]
            min_cluster_zero_pct = float(min(valid_pcts)) if valid_pcts else float("nan")
            max_cluster_zero_pct = float(max(valid_pcts)) if valid_pcts else float("nan")
            range_cluster_zero_pct = (
                float(max_cluster_zero_pct - min_cluster_zero_pct)
                if valid_pcts
                else float("nan")
            )

            # Degenerate contingency table handling: never emit artificial 0 association
            if active_rows < 2 or active_cols < 2:
                reason = (
                    "zero_indicator_has_no_variation"
                    if active_cols < 2
                    else "fewer_than_two_nonempty_clusters"
                )
                logger.warning(
                    f"k={k}, indicator={ind_col}: degenerate contingency table ({reason}); "
                    "Cramér's V and chi-square set to NaN."
                )
                records.append(
                    {
                        "k": k,
                        "indicator": ind_col,
                        "indicator_label": ind_label,
                        "testing_family": (
                            "any_zero_family_7" if ind_col == "any_zero" else "component_family_35"
                        ),
                        "n_schools": int(obs.sum()),
                        "total_zero_schools": int(col_sums[1]),
                        "overall_zero_pct": float((col_sums[1] / obs.sum()) * 100.0),
                        "degenerate_table": True,
                        "degenerate_reason": reason,
                        "chi2_statistic": np.nan,
                        "dof": np.nan,
                        "p_value_chi2_unadjusted": np.nan,
                        "cramers_v": np.nan,
                        "min_expected_freq": np.nan,
                        "pct_expected_lt_5": np.nan,
                        "chi2_assumption_flagged": True,
                        "assumption_flag_reason": reason,
                        "p_value_permutation_unadjusted": np.nan,
                        "n_permutations": 0,
                        "min_cluster_zero_pct": min_cluster_zero_pct,
                        "max_cluster_zero_pct": max_cluster_zero_pct,
                        "cluster_zero_pct_spread": range_cluster_zero_pct,
                        "cluster_zero_counts_json": json.dumps(cluster_zero_counts),
                        "cluster_zero_pcts_json": json.dumps(cluster_zero_pcts),
                        "contingency_table_json": json.dumps(ct_df.to_dict(orient="index")),
                        "expected_frequencies_json": json.dumps({}),
                    }
                )
                continue

            # Restrict to active rows/cols if any cluster were completely empty
            active_obs = obs[row_sums > 0][:, col_sums > 0]
            chi2_stat, p_val, dof, expected = chi2_contingency(active_obs, correction=False)
            n_total = float(active_obs.sum())
            r_act, c_act = active_obs.shape
            denom = n_total * min(r_act - 1, c_act - 1)
            cramers_v = float(np.sqrt(chi2_stat / denom)) if denom > 0 else float("nan")

            min_exp = float(np.min(expected))
            pct_exp_lt5 = float(np.mean(expected < 5.0) * 100.0)
            flag_reasons: list[str] = []
            if min_exp < 1.0:
                flag_reasons.append(f"min_expected={min_exp:.3f}<1")
            if pct_exp_lt5 > 20.0:
                flag_reasons.append(f"pct_expected_lt_5={pct_exp_lt5:.1f}%>20%")
            assumption_flagged = len(flag_reasons) > 0

            # Run deterministic Monte Carlo permutation test whenever assumptions are flagged
            # (and also when chi2_stat > 0 with small cells)
            if assumption_flagged:
                perm_seed = int(random_state + k * 100 + ind_idx)
                p_perm = monte_carlo_chi2_permutation(
                    labels=labels,
                    zero_binary=z,
                    k=k,
                    obs_chi2=float(chi2_stat),
                    n_permutations=n_permutations,
                    seed=perm_seed,
                )
                used_perms = int(n_permutations)
            else:
                p_perm = float("nan")
                used_perms = 0

            exp_df = pd.DataFrame(
                expected,
                index=[f"cluster_{c}" for c in range(k) if row_sums[c] > 0],
                columns=[f"zero_{col}" for col in [0, 1] if col_sums[col] > 0],
            )

            records.append(
                {
                    "k": k,
                    "indicator": ind_col,
                    "indicator_label": ind_label,
                    "testing_family": (
                        "any_zero_family_7" if ind_col == "any_zero" else "component_family_35"
                    ),
                    "n_schools": int(n_total),
                    "total_zero_schools": int(col_sums[1]),
                    "overall_zero_pct": float((col_sums[1] / n_total) * 100.0),
                    "degenerate_table": False,
                    "degenerate_reason": "",
                    "chi2_statistic": float(chi2_stat),
                    "dof": int(dof),
                    "p_value_chi2_unadjusted": float(p_val),
                    "cramers_v": cramers_v,
                    "min_expected_freq": min_exp,
                    "pct_expected_lt_5": pct_exp_lt5,
                    "chi2_assumption_flagged": assumption_flagged,
                    "assumption_flag_reason": "; ".join(flag_reasons),
                    "p_value_permutation_unadjusted": p_perm,
                    "n_permutations": used_perms,
                    "min_cluster_zero_pct": min_cluster_zero_pct,
                    "max_cluster_zero_pct": max_cluster_zero_pct,
                    "cluster_zero_pct_spread": range_cluster_zero_pct,
                    "cluster_zero_counts_json": json.dumps(cluster_zero_counts),
                    "cluster_zero_pcts_json": json.dumps(cluster_zero_pcts),
                    "contingency_table_json": json.dumps(ct_df.to_dict(orient="index")),
                    "expected_frequencies_json": json.dumps(exp_df.round(4).to_dict(orient="index")),
                }
            )

    assoc_df = pd.DataFrame(records)
    rates_df = pd.DataFrame(rate_records)

    # Multiple testing correction: two strictly separate Holm families
    comp_mask = assoc_df["testing_family"] == "component_family_35"
    any_mask = assoc_df["testing_family"] == "any_zero_family_7"

    assoc_df["p_value_chi2_holm"] = np.nan
    assoc_df.loc[comp_mask, "p_value_chi2_holm"] = holm_bonferroni(
        assoc_df.loc[comp_mask, "p_value_chi2_unadjusted"].to_numpy()
    )
    assoc_df.loc[any_mask, "p_value_chi2_holm"] = holm_bonferroni(
        assoc_df.loc[any_mask, "p_value_chi2_unadjusted"].to_numpy()
    )

    # Combined effective p-value (uses Monte Carlo permutation p-value where chi-square was flagged)
    assoc_df["p_value_effective_unadjusted"] = np.where(
        assoc_df["chi2_assumption_flagged"] & assoc_df["p_value_permutation_unadjusted"].notna(),
        assoc_df["p_value_permutation_unadjusted"],
        assoc_df["p_value_chi2_unadjusted"],
    )
    assoc_df["p_value_effective_holm"] = np.nan
    assoc_df.loc[comp_mask, "p_value_effective_holm"] = holm_bonferroni(
        assoc_df.loc[comp_mask, "p_value_effective_unadjusted"].to_numpy()
    )
    assoc_df.loc[any_mask, "p_value_effective_holm"] = holm_bonferroni(
        assoc_df.loc[any_mask, "p_value_effective_unadjusted"].to_numpy()
    )

    any_zero_df = assoc_df.loc[any_mask].reset_index(drop=True)

    mt_validation = {
        "component_family": {
            "description": "5 proficiency components x 7 cluster counts (k = 2..8)",
            "nominal_family_size": 35,
            "valid_nondegenerate_tests": int(
                assoc_df.loc[comp_mask, "p_value_chi2_unadjusted"].notna().sum()
            ),
            "degenerate_tests": int(
                assoc_df.loc[comp_mask, "degenerate_table"].sum()
            ),
            "chi2_assumption_flagged_tests": int(
                assoc_df.loc[comp_mask, "chi2_assumption_flagged"].sum()
            ),
            "holm_significant_alpha_0_05_chi2": int(
                (assoc_df.loc[comp_mask, "p_value_chi2_holm"] < 0.05).sum()
            ),
            "holm_significant_alpha_0_05_effective": int(
                (assoc_df.loc[comp_mask, "p_value_effective_holm"] < 0.05).sum()
            ),
        },
        "any_zero_family": {
            "description": "Any-zero binary indicator x 7 cluster counts (k = 2..8)",
            "nominal_family_size": 7,
            "valid_nondegenerate_tests": int(
                assoc_df.loc[any_mask, "p_value_chi2_unadjusted"].notna().sum()
            ),
            "degenerate_tests": int(
                assoc_df.loc[any_mask, "degenerate_table"].sum()
            ),
            "chi2_assumption_flagged_tests": int(
                assoc_df.loc[any_mask, "chi2_assumption_flagged"].sum()
            ),
            "holm_significant_alpha_0_05_chi2": int(
                (assoc_df.loc[any_mask, "p_value_chi2_holm"] < 0.05).sum()
            ),
            "holm_significant_alpha_0_05_effective": int(
                (assoc_df.loc[any_mask, "p_value_effective_holm"] < 0.05).sum()
            ),
        },
        "permutation_procedure": {
            "method": "Monte Carlo contingency permutation preserving cluster sizes and marginal zero counts",
            "n_permutations_when_flagged": int(n_permutations),
            "p_value_formula": "(1 + count(chi2_perm >= chi2_obs)) / (1 + n_permutations)",
        },
    }

    return assoc_df, rates_df, any_zero_df, mt_validation


def evaluate_zero_free_stability(
    cohort_df: pd.DataFrame,
    P: np.ndarray,
    H: np.ndarray,
    cluster_assignments: dict[int, np.ndarray],
    random_state: int,
    n_init: int,
    max_iter: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any], np.ndarray]:
    """
    PART C: Evaluate within-Hellinger membership stability on strictly zero-free schools
    (all five proficiency proportions > 0).
    Compares:
      (1) Full-data Hellinger K-Means labels restricted to zero-free schools
      (2) Zero-free-refitted Hellinger K-Means labels on zero-free schools only
    """
    zero_free_mask = (P > 0.0).all(axis=1)
    n_total = int(len(cohort_df))
    n_zf = int(zero_free_mask.sum())
    pct_retained = float((n_zf / n_total) * 100.0)
    H_zf = H[zero_free_mask]
    n_distinct_zf = int(np.unique(np.round(H_zf, decimals=12), axis=0).shape[0])

    zf_validation: dict[str, Any] = {
        "analytical_cohort_schools": n_total,
        "zero_free_schools": n_zf,
        "zero_containing_schools": int(n_total - n_zf),
        "pct_cohort_zero_free": pct_retained,
        "distinct_zero_free_compositions": n_distinct_zf,
        "zero_free_total_learners": int(cohort_df.loc[zero_free_mask, SIZE_COL].sum()),
        "zero_free_mean_school_size": (
            float(cohort_df.loc[zero_free_mask, SIZE_COL].mean()) if n_zf > 0 else None
        ),
        "zero_free_median_school_size": (
            float(cohort_df.loc[zero_free_mask, SIZE_COL].median()) if n_zf > 0 else None
        ),
        "k_evaluations": {},
    }

    logger.info(
        f"Zero-free cohort: {n_zf:,}/{n_total:,} schools ({pct_retained:.2f}%), "
        f"distinct compositions={n_distinct_zf:,}"
    )

    stability_rows: list[dict[str, Any]] = []

    for k in K_RANGE:
        if n_zf < k or n_distinct_zf < k:
            reason = (
                f"insufficient_zero_free_schools (n_zf={n_zf} < k={k})"
                if n_zf < k
                else f"insufficient_distinct_compositions (n_distinct={n_distinct_zf} < k={k})"
            )
            logger.warning(f"k={k}: cannot refit zero-free Hellinger K-Means ({reason}).")
            zf_validation["k_evaluations"][str(k)] = {
                "status": "failed",
                "reason": reason,
            }
            stability_rows.append(
                {
                    "k": k,
                    "status": "failed",
                    "failure_reason": reason,
                    "n_zero_free_schools": n_zf,
                    "pct_cohort_retained": pct_retained,
                    "within_hellinger_zero_free_ari": np.nan,
                    "within_hellinger_zero_free_nmi": np.nan,
                    "full_model_cluster_sizes_in_zf_json": json.dumps({}),
                    "refit_zf_cluster_sizes_json": json.dumps({}),
                    "contingency_table_json": json.dumps({}),
                }
            )
            continue

        full_labels_zf = cluster_assignments[k][zero_free_mask]
        refit_labels_zf, refit_inertia = fit_hellinger_kmeans(
            H=H_zf,
            k=k,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
        )

        ari = float(adjusted_rand_score(full_labels_zf, refit_labels_zf))
        nmi = float(normalized_mutual_info_score(full_labels_zf, refit_labels_zf))

        ct_df = pd.crosstab(
            pd.Series(full_labels_zf, name="full_model_restricted"),
            pd.Series(refit_labels_zf, name="zero_free_refit"),
        ).reindex(index=range(k), columns=range(k), fill_value=0)

        full_sizes_zf = {
            f"cluster_{c}": int(np.sum(full_labels_zf == c)) for c in range(k)
        }
        refit_sizes_zf = {
            f"cluster_{c}": int(np.sum(refit_labels_zf == c)) for c in range(k)
        }

        zf_validation["k_evaluations"][str(k)] = {
            "status": "completed",
            "within_hellinger_zero_free_ari": ari,
            "within_hellinger_zero_free_nmi": nmi,
            "refit_inertia": refit_inertia,
        }

        stability_rows.append(
            {
                "k": k,
                "status": "completed",
                "failure_reason": "",
                "n_zero_free_schools": n_zf,
                "pct_cohort_retained": pct_retained,
                "within_hellinger_zero_free_ari": ari,
                "within_hellinger_zero_free_nmi": nmi,
                "full_model_cluster_sizes_in_zf_json": json.dumps(full_sizes_zf),
                "refit_zf_cluster_sizes_json": json.dumps(refit_sizes_zf),
                "contingency_table_json": json.dumps(ct_df.to_dict(orient="index")),
            }
        )

    return pd.DataFrame(stability_rows), zf_validation, zero_free_mask


def evaluate_gbmclr_comparison(
    args: argparse.Namespace,
    cohort_df: pd.DataFrame,
    zero_free_mask: np.ndarray,
    cluster_assignments: dict[int, np.ndarray],
    matching_validation: dict[str, Any],
    logger: logging.Logger,
) -> pd.DataFrame | None:
    """
    PART D: Optional historical GBM-CLR vs. Hellinger comparison on identical zero-free schools.
    Never substitutes within-Hellinger stability for GBM-CLR agreement.
    """
    if args.gbmclr_assignments is None:
        return None

    gbm_raw = pd.read_csv(
        args.gbmclr_assignments,
        dtype={args.gbmclr_id_col: str},
    )
    req_cols = [args.gbmclr_id_col, args.gbmclr_k_col, args.gbmclr_cluster_col]
    missing = [c for c in req_cols if c not in gbm_raw.columns]
    if missing:
        raise ValueError(f"Missing columns in --gbmclr-assignments: {missing}")

    gbm_df = pd.DataFrame(
        {
            "school_id": normalize_id_series(
                gbm_raw[args.gbmclr_id_col],
                f"--gbmclr-assignments[{args.gbmclr_id_col}]",
            ),
            "k": pd.to_numeric(gbm_raw[args.gbmclr_k_col], errors="raise").astype(int),
            "gbmclr_cluster": gbm_raw[args.gbmclr_cluster_col],
        }
    )
    if gbm_df["gbmclr_cluster"].isna().any():
        raise ValueError(f"Column '{args.gbmclr_cluster_col}' in --gbmclr-assignments contains NaNs.")

    # Validate no duplicate (school_id, k) pairs
    dup_mask = gbm_df.duplicated(subset=["school_id", "k"], keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        sample_dups = gbm_df.loc[dup_mask, ["school_id", "k"]].head(5).to_dict(orient="records")
        raise ValueError(
            f"--gbmclr-assignments contains {n_dups} duplicate (school_id, k) rows "
            f"(sample: {sample_dups})."
        )

    cohort_ids = set(cohort_df["school_id"])
    gbm_ids = set(gbm_df["school_id"])
    matched_ids = cohort_ids & gbm_ids
    unmatched_in_gbm = sorted(gbm_ids - cohort_ids)
    unmatched_in_hellinger = sorted(cohort_ids - gbm_ids)

    available_k = sorted(gbm_df["k"].unique().tolist())
    matching_validation["gbmclr_comparison_status"] = "completed"
    matching_validation["gbmclr_validation"] = {
        "path": str(args.gbmclr_assignments),
        "total_rows": int(len(gbm_df)),
        "unique_gbmclr_schools": int(len(gbm_ids)),
        "matched_cohort_schools": int(len(matched_ids)),
        "unmatched_schools_in_gbmclr_only": int(len(unmatched_in_gbm)),
        "sample_unmatched_in_gbmclr_only": unmatched_in_gbm[:10],
        "unmatched_schools_in_hellinger_only": int(len(unmatched_in_hellinger)),
        "sample_unmatched_in_hellinger_only": unmatched_in_hellinger[:10],
        "available_k_values": available_k,
    }

    if len(matched_ids) == 0:
        logger.warning(
            "No school IDs matched between --gbmclr-assignments and the Hellinger cohort. "
            "GBM-CLR comparison cannot be computed."
        )
        matching_validation["gbmclr_comparison_status"] = "failed_zero_id_overlap"
        return None

    zf_cohort_df = pd.DataFrame(
        {
            "school_id": cohort_df["school_id"],
            "is_zero_free": zero_free_mask,
        }
    )

    comp_rows: list[dict[str, Any]] = []
    for k in K_RANGE:
        gbm_k = gbm_df.loc[gbm_df["k"] == k, ["school_id", "gbmclr_cluster"]].copy()
        if gbm_k.empty:
            logger.info(f"k={k}: no historical GBM-CLR assignments present; skipping k={k}.")
            comp_rows.append(
                {
                    "k": k,
                    "status": "not_available_in_gbmclr",
                    "n_matched_all_schools": 0,
                    "n_matched_zero_free_schools": 0,
                    "n_unmatched_gbmclr_schools": int(len(unmatched_in_gbm)),
                    "n_unmatched_hellinger_schools": int(len(unmatched_in_hellinger)),
                    "gbmclr_vs_hellinger_zero_free_ari": np.nan,
                    "gbmclr_vs_hellinger_zero_free_nmi": np.nan,
                }
            )
            continue

        hell_k = pd.DataFrame(
            {
                "school_id": cohort_df["school_id"],
                "hellinger_cluster": cluster_assignments[k],
            }
        )
        joined = (
            hell_k.merge(zf_cohort_df, on="school_id", how="inner")
            .merge(gbm_k, on="school_id", how="inner", validate="one_to_one")
        )
        n_matched_all = int(len(joined))
        joined_zf = joined.loc[joined["is_zero_free"]].reset_index(drop=True)
        n_matched_zf = int(len(joined_zf))

        if n_matched_zf < 2:
            logger.warning(
                f"k={k}: fewer than 2 matched zero-free schools ({n_matched_zf}); ARI undefined."
            )
            comp_rows.append(
                {
                    "k": k,
                    "status": "insufficient_matched_zero_free_schools",
                    "n_matched_all_schools": n_matched_all,
                    "n_matched_zero_free_schools": n_matched_zf,
                    "n_unmatched_gbmclr_schools": int(len(gbm_k) - n_matched_all),
                    "n_unmatched_hellinger_schools": int(len(hell_k) - n_matched_all),
                    "gbmclr_vs_hellinger_zero_free_ari": np.nan,
                    "gbmclr_vs_hellinger_zero_free_nmi": np.nan,
                }
            )
            continue

        ari = float(
            adjusted_rand_score(
                joined_zf["gbmclr_cluster"].to_numpy(),
                joined_zf["hellinger_cluster"].to_numpy(),
            )
        )
        nmi = float(
            normalized_mutual_info_score(
                joined_zf["gbmclr_cluster"].to_numpy(),
                joined_zf["hellinger_cluster"].to_numpy(),
            )
        )
        logger.info(
            f"k={k} GBM-CLR vs Hellinger (zero-free n={n_matched_zf:,}): "
            f"ARI={ari:.6f}, NMI={nmi:.6f}"
        )
        comp_rows.append(
            {
                "k": k,
                "status": "completed",
                "n_matched_all_schools": n_matched_all,
                "n_matched_zero_free_schools": n_matched_zf,
                "n_unmatched_gbmclr_schools": int(len(gbm_k) - n_matched_all),
                "n_unmatched_hellinger_schools": int(len(hell_k) - n_matched_all),
                "gbmclr_vs_hellinger_zero_free_ari": ari,
                "gbmclr_vs_hellinger_zero_free_nmi": nmi,
            }
        )

    return pd.DataFrame(comp_rows)


def compute_cluster_sizes(
    cohort_df: pd.DataFrame,
    cluster_assignments: dict[int, np.ndarray],
) -> pd.DataFrame:
    """
    PART E: Compute school counts/shares and pooled learner counts/shares per cluster
    for every k in 2..8.
    """
    total_schools = int(len(cohort_df))
    sizes = cohort_df[SIZE_COL].to_numpy(dtype=float)
    total_learners = float(sizes.sum())

    rows: list[dict[str, Any]] = []
    for k in K_RANGE:
        labels = cluster_assignments[k]
        for c in range(k):
            mask = labels == c
            n_c = int(mask.sum())
            pct_schools = float((n_c / total_schools) * 100.0)
            if n_c > 0:
                c_sizes = sizes[mask]
                learners_c = int(c_sizes.sum())
                pct_learners = float((learners_c / total_learners) * 100.0)
                mean_size = float(c_sizes.mean())
                median_size = float(np.median(c_sizes))
            else:
                learners_c = 0
                pct_learners = 0.0
                mean_size = float("nan")
                median_size = float("nan")

            rows.append(
                {
                    "k": k,
                    "cluster": c,
                    "n_schools": n_c,
                    "pct_schools": pct_schools,
                    "total_pooled_learners": learners_c,
                    "pct_pooled_learners": pct_learners,
                    "mean_school_size": mean_size,
                    "median_school_size": median_size,
                }
            )
    return pd.DataFrame(rows)


def create_figures(
    assoc_df: pd.DataFrame,
    any_zero_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    cluster_sizes_df: pd.DataFrame,
    gbmclr_df: pd.DataFrame | None,
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """
    PART F: Generate 300-DPI Matplotlib diagnostic figures.
    Strictly keeps within-Hellinger zero-free stability separate from historical
    GBM-CLR vs. Hellinger agreement.
    """
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    saved_figures: list[str] = []

    # 1. zero_association_heatmap.png
    ind_order = [col for col, _ in ZERO_INDICATORS]
    ind_names = [lbl for _, lbl in ZERO_INDICATORS]
    piv_v = (
        assoc_df.pivot(index="indicator", columns="k", values="cramers_v")
        .reindex(index=ind_order, columns=K_RANGE)
    )
    mat = piv_v.to_numpy(dtype=float)
    masked_mat = np.ma.masked_invalid(mat)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#E5E7EB")
    vmax = float(np.nanmax(mat)) if np.isfinite(mat).any() else 1.0
    vmax = max(vmax, 0.05)
    im = ax.imshow(masked_mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax)

    ax.set_xticks(range(len(K_RANGE)))
    ax.set_xticklabels([f"k = {k}" for k in K_RANGE])
    ax.set_yticks(range(len(ind_names)))
    ax.set_yticklabels(ind_names)
    ax.set_title("Hellinger K-Means Zero-Status Association (Cramér's V) Across k = 2..8")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                txt = "N/A"
                color = "#374151"
            else:
                txt = f"{val:.3f}"
                color = "white" if val > 0.65 * vmax else "#111827"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=color, fontweight="bold")

    ax.axhline(0.5, color="#111827", linewidth=1.2, linestyle="--")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Cramér's V")
    fig.tight_layout()
    fig1_path = figures_dir / "zero_association_heatmap.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    saved_figures.append(fig1_path.name)

    # 2. any_zero_association_by_k.png
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)
    ks = any_zero_df["k"].to_numpy()
    vs = any_zero_df["cramers_v"].to_numpy(dtype=float)
    p_holm = any_zero_df["p_value_effective_holm"].to_numpy(dtype=float)

    ax.plot(ks, vs, marker="o", linewidth=2.2, markersize=7, color="#1D4ED8", label="Any-Zero Cramér's V")
    for x_val, y_val, p_val in zip(ks, vs, p_holm):
        if np.isfinite(y_val):
            p_str = f"p_H={p_val:.2g}" if np.isfinite(p_val) else "p_H=N/A"
            ax.annotate(
                f"{y_val:.3f}\n({p_str})",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(K_RANGE)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Cramér's V (Any-Zero Status vs. Cluster)")
    ax.set_title("Any-Zero Status Association Strength Across k = 2..8 (Hellinger K-Means)")
    if np.isfinite(vs).any():
        ax.set_ylim(0.0, max(0.15, float(np.nanmax(vs)) * 1.28))
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig2_path = figures_dir / "any_zero_association_by_k.png"
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    saved_figures.append(fig2_path.name)

    # 3. component_zero_rates_by_k.png
    comp_only = assoc_df.loc[assoc_df["indicator"] != "any_zero"].copy()
    palette = ["#DC2626", "#D97706", "#059669", "#2563EB", "#7C3AED"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    for idx, (ind_col, ind_lbl) in enumerate(ZERO_INDICATORS[1:]):
        sub = comp_only.loc[comp_only["indicator"] == ind_col].sort_values("k")
        axes[0].plot(
            sub["k"],
            sub["cramers_v"],
            marker="o",
            linewidth=1.9,
            color=palette[idx],
            label=ind_lbl,
        )
        axes[1].plot(
            sub["k"],
            sub["cluster_zero_pct_spread"],
            marker="s",
            linewidth=1.9,
            color=palette[idx],
            label=ind_lbl,
        )

    axes[0].set_xticks(K_RANGE)
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Cramér's V")
    axes[0].set_title("Component-Specific Cramér's V Across k")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    axes[1].set_xticks(K_RANGE)
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Max - Min Cluster Zero Rate (Percentage Points)")
    axes[1].set_title("Between-Cluster Zero-Rate Spread by Component")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(loc="best", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig3_path = figures_dir / "component_zero_rates_by_k.png"
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)
    saved_figures.append(fig3_path.name)

    # 4. zero_free_ari_by_k.png (Within-Hellinger stability ONLY)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=300)
    valid_stab = stability_df.loc[stability_df["status"] == "completed"].copy()
    if not valid_stab.empty:
        ax.plot(
            valid_stab["k"],
            valid_stab["within_hellinger_zero_free_ari"],
            marker="o",
            linewidth=2.2,
            color="#0F766E",
            label="Within-Hellinger Zero-Free Stability (ARI)",
        )
        ax.plot(
            valid_stab["k"],
            valid_stab["within_hellinger_zero_free_nmi"],
            marker="^",
            linewidth=1.8,
            linestyle="--",
            color="#0369A1",
            label="Within-Hellinger Zero-Free Stability (NMI)",
        )
        for _, row in valid_stab.iterrows():
            ax.annotate(
                f"{row['within_hellinger_zero_free_ari']:.3f}",
                (row["k"], row["within_hellinger_zero_free_ari"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="#0F766E",
            )
    ax.set_xticks(K_RANGE)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Partition Agreement Score")
    ax.set_title(
        "Within-Hellinger Zero-Free Membership Stability\n"
        "(Full-Data Hellinger Restricted to Zero-Free Schools vs. Zero-Free-Refitted Hellinger)"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig4_path = figures_dir / "zero_free_ari_by_k.png"
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)
    saved_figures.append(fig4_path.name)

    # 5. gbmclr_hellinger_ari_by_k.png (ONLY when historical GBM-CLR assignments are supplied)
    if gbmclr_df is not None:
        valid_gbm = gbmclr_df.loc[gbmclr_df["status"] == "completed"].copy()
        if not valid_gbm.empty:
            fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=300)
            ax.plot(
                valid_gbm["k"],
                valid_gbm["gbmclr_vs_hellinger_zero_free_ari"],
                marker="D",
                linewidth=2.2,
                color="#B45309",
                label="Historical GBM-CLR vs. Hellinger (ARI on Zero-Free Schools)",
            )
            ax.plot(
                valid_gbm["k"],
                valid_gbm["gbmclr_vs_hellinger_zero_free_nmi"],
                marker="s",
                linewidth=1.8,
                linestyle="--",
                color="#9A3412",
                label="Historical GBM-CLR vs. Hellinger (NMI on Zero-Free Schools)",
            )
            for _, row in valid_gbm.iterrows():
                ax.annotate(
                    f"{row['gbmclr_vs_hellinger_zero_free_ari']:.4f}",
                    (row["k"], row["gbmclr_vs_hellinger_zero_free_ari"]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                    color="#B45309",
                )
            ax.set_xticks(K_RANGE)
            ax.set_ylim(-0.05, 1.08)
            ax.set_xlabel("Number of Clusters (k)")
            ax.set_ylabel("Cross-Method Agreement Score")
            ax.set_title(
                "Historical GBM-CLR vs. Hellinger Agreement on Identical Zero-Free Schools"
            )
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="best", frameon=True)
            fig.tight_layout()
            fig5_path = figures_dir / "gbmclr_hellinger_ari_by_k.png"
            fig.savefig(fig5_path, dpi=300)
            plt.close(fig)
            saved_figures.append(fig5_path.name)

    # 6. cluster_sizes_by_k.png
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)
    cluster_colors = [
        "#1E3A8A",
        "#0D9488",
        "#D97706",
        "#DC2626",
        "#7C3AED",
        "#2563EB",
        "#059669",
        "#6B7280",
    ]
    for k_idx, k in enumerate(K_RANGE):
        sub = cluster_sizes_df.loc[cluster_sizes_df["k"] == k].sort_values("cluster")
        bottom_schools = 0.0
        bottom_learners = 0.0
        for _, r in sub.iterrows():
            c = int(r["cluster"])
            s_pct = float(r["pct_schools"])
            l_pct = float(r["pct_pooled_learners"])
            axes[0].bar(k_idx, s_pct, bottom=bottom_schools, color=cluster_colors[c], edgecolor="white", width=0.62)
            axes[1].bar(k_idx, l_pct, bottom=bottom_learners, color=cluster_colors[c], edgecolor="white", width=0.62)
            if s_pct >= 7.0:
                axes[0].text(
                    k_idx,
                    bottom_schools + s_pct / 2.0,
                    f"C{c}\n{s_pct:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                )
            if l_pct >= 7.0:
                axes[1].text(
                    k_idx,
                    bottom_learners + l_pct / 2.0,
                    f"C{c}\n{l_pct:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                )
            bottom_schools += s_pct
            bottom_learners += l_pct

    for ax, title_str, ylab in [
        (axes[0], "Share of Schools by Cluster (%)", "Percentage of Analytical Cohort Schools"),
        (axes[1], "Share of Pooled Learners by Cluster (%)", "Percentage of Total Test Takers"),
    ]:
        ax.set_xticks(range(len(K_RANGE)))
        ax.set_xticklabels([f"k = {k}" for k in K_RANGE])
        ax.set_ylim(0, 102)
        ax.set_ylabel(ylab)
        ax.set_title(title_str)

    fig.tight_layout()
    fig6_path = figures_dir / "cluster_sizes_by_k.png"
    fig.savefig(fig6_path, dpi=300)
    plt.close(fig)
    saved_figures.append(fig6_path.name)

    logger.info(f"Saved {len(saved_figures)} figures at 300 DPI: {saved_figures}")
    return saved_figures


def build_interpretation_summary(
    cohort_df: pd.DataFrame,
    assoc_df: pd.DataFrame,
    any_zero_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    zf_validation: dict[str, Any],
    gbmclr_df: pd.DataFrame | None,
    repro_df: pd.DataFrame | None,
) -> str:
    """
    Generate a factual, strictly calibrated written interpretation covering all five
    research questions while honoring all statistical interpretation guardrails.
    """
    n_cohort = len(cohort_df)
    n_zf = zf_validation["zero_free_schools"]
    pct_zf = zf_validation["pct_cohort_zero_free"]

    # RQ1 & RQ4: Any-zero association across k=2..8
    valid_any = any_zero_df.dropna(subset=["cramers_v"])
    if not valid_any.empty:
        min_v_any = valid_any["cramers_v"].min()
        max_v_any = valid_any["cramers_v"].max()
        k_min_any = int(valid_any.loc[valid_any["cramers_v"].idxmin(), "k"])
        k_max_any = int(valid_any.loc[valid_any["cramers_v"].idxmax(), "k"])
        v_k2_any = float(valid_any.loc[valid_any["k"] == 2, "cramers_v"].iloc[0])
        v_k8_any = float(valid_any.loc[valid_any["k"] == 8, "cramers_v"].iloc[0])
        n_sig_any = int((valid_any["p_value_effective_holm"] < 0.05).sum())
        rq1_text = (
            f"Across k = 2..8 on the analytical cohort (N = {n_cohort:,} schools), Any-Zero status "
            f"shows Cramér's V ranging from {min_v_any:.4f} (at k = {k_min_any}) to {max_v_any:.4f} "
            f"(at k = {k_max_any}), with {n_sig_any}/7 tests surviving Holm-Bonferroni correction at "
            f"alpha = 0.05. Between k = 2 (V = {v_k2_any:.4f}) and k = 8 (V = {v_k8_any:.4f}), "
            f"the Any-Zero association {'increases' if v_k8_any > v_k2_any else 'decreases or remains stable'} "
            f"(delta V = {v_k8_any - v_k2_any:+.4f})."
        )
    else:
        rq1_text = "Any-Zero contingency tables were degenerate across all evaluated k values."

    # RQ2 & RQ3 (concealment): Component-specific associations
    comp_df = assoc_df.loc[assoc_df["indicator"] != "any_zero"].copy()
    comp_summary = (
        comp_df.groupby(["indicator", "indicator_label"], as_index=False)
        .agg(
            mean_v=("cramers_v", "mean"),
            max_v=("cramers_v", "max"),
            min_v=("cramers_v", "min"),
            n_holm_sig=("p_value_effective_holm", lambda s: int((s < 0.05).sum())),
        )
        .sort_values("mean_v", ascending=False)
    )
    comp_lines = [
        f"  - {row['indicator_label']}: mean Cramér's V = {row['mean_v']:.4f} "
        f"(range {row['min_v']:.4f} to {row['max_v']:.4f}), Holm-significant in {row['n_holm_sig']}/7 k-values."
        for _, row in comp_summary.iterrows()
    ]
    top_comp = comp_summary.iloc[0]
    conceal_note = (
        f"Component-level analysis confirms that aggregating all zeros into a single Any-Zero indicator "
        f"can mask heterogeneous component behavior: {top_comp['indicator_label']} exhibits the highest "
        f"mean Cramér's V ({top_comp['mean_v']:.4f}, max {top_comp['max_v']:.4f}), whereas lower-prevalence "
        f"or more evenly distributed zero indicators exhibit weaker association strengths."
    )

    # RQ3: Zero-free membership stability
    valid_stab = stability_df.loc[stability_df["status"] == "completed"]
    if not valid_stab.empty:
        ari_k2 = float(valid_stab.loc[valid_stab["k"] == 2, "within_hellinger_zero_free_ari"].iloc[0])
        min_ari = float(valid_stab["within_hellinger_zero_free_ari"].min())
        max_ari = float(valid_stab["within_hellinger_zero_free_ari"].max())
        k_min_ari = int(valid_stab.loc[valid_stab["within_hellinger_zero_free_ari"].idxmin(), "k"])
        k_max_ari = int(valid_stab.loc[valid_stab["within_hellinger_zero_free_ari"].idxmax(), "k"])
        rq3_text = (
            f"Restricting to strictly zero-free schools retains {n_zf:,}/{n_cohort:,} schools "
            f"({pct_zf:.2f}%). Within-Hellinger zero-free membership stability (ARI between full-cohort "
            f"Hellinger labels restricted to zero-free schools and zero-free-refitted Hellinger labels) "
            f"is {ari_k2:.4f} at k = 2 and spans {min_ari:.4f} (k = {k_min_ari}) to {max_ari:.4f} "
            f"(k = {k_max_ari}) across k = 2..8."
        )
    else:
        rq3_text = "Zero-free refitting could not be completed due to insufficient zero-free schools."

    # RQ5: Historical GBM-CLR comparison
    if gbmclr_df is not None and (gbmclr_df["status"] == "completed").any():
        valid_gbm = gbmclr_df.loc[gbmclr_df["status"] == "completed"]
        gbm_lines = [
            f"  - k = {int(r['k'])} (matched zero-free n = {int(r['n_matched_zero_free_schools']):,}): "
            f"GBM-CLR vs. Hellinger ARI = {r['gbmclr_vs_hellinger_zero_free_ari']:.4f}, "
            f"NMI = {r['gbmclr_vs_hellinger_zero_free_nmi']:.4f}"
            for _, r in valid_gbm.iterrows()
        ]
        rq5_text = (
            "Historical GBM-CLR vs. Hellinger agreement on identical zero-free schools:\n"
            + "\n".join(gbm_lines)
        )
    else:
        rq5_text = (
            "Historical GBM-CLR vs. Hellinger comparison was not performed (no valid --gbmclr-assignments "
            "file with matching k values was supplied)."
        )

    repro_note = ""
    if repro_df is not None and not repro_df.empty:
        r0 = repro_df.iloc[0]
        repro_note = (
            f"\nReference Assignment Check (k = 2): ARI = {r0['ari']:.6f}, "
            f"mismatches = {r0['n_mismatches']}, exact_reproduction_verified = {r0['exact_reproduction_verified']}.\n"
        )

    summary = (
        "EXPERIMENT 07 — K-RANGE ZERO-ASSOCIATION AND MEMBERSHIP-STABILITY AUDIT\n"
        "=======================================================================\n\n"
        "1. Overall Zero-Status Association Across k = 2..8 (Research Questions 1 & 4)\n"
        f"{rq1_text}\n\n"
        "2. Component-Specific Zero Associations & Any-Zero Aggregation Effects (Research Question 2)\n"
        + "\n".join(comp_lines)
        + f"\n{conceal_note}\n\n"
        "3. Within-Hellinger Zero-Free Membership Stability (Research Question 3)\n"
        f"{rq3_text}\n\n"
        "4. Historical GBM-CLR vs. Hellinger Comparison on Zero-Free Schools (Research Question 5)\n"
        f"{rq5_text}\n"
        f"{repro_note}\n"
        "5. Methodological Scope & Interpretation Guardrails\n"
        "- Statistical significance (Holm-adjusted p-values) reflects sample-size sensitivity and must "
        "not be conflated with association magnitude (Cramér's V).\n"
        "- Non-significant p-values do not prove statistical independence between cluster membership "
        "and zero-valued proficiency components.\n"
        "- Observed zero associations under Hellinger K-Means reflect real boundary compositions on the "
        "simplex (e.g., schools with 0% Low Emerging or 0% At Grade Level learners) and should not be "
        "presumed to be mathematical artifacts without external domain validation.\n"
        "- Lower within-Hellinger zero-free ARI indicates boundary sensitivity when boundary-located "
        "zero-containing schools are removed prior to centroid estimation; it does not automatically "
        "invalidate the full-cohort Hellinger typology.\n"
        "- Divergence (low ARI) between historical GBM-CLR and Hellinger partitions on zero-free schools "
        "demonstrates non-equivalence of the two geometries, not automatic proof that Hellinger is superior.\n"
    )
    return summary


def main() -> None:
    versions = print_environment_versions()
    args = parse_args()
    dirs = create_run_directories(args.output_root)
    logger = setup_logger(dirs["logs"] / "execution.log")

    logger.info(f"Initialized Experiment 07 run directory: {dirs['run']}")
    logger.info(
        f"Hyperparameters: random_state={args.random_state}, n_init={args.n_init}, "
        f"max_iter={args.max_iter}, silhouette_sample_size={args.silhouette_sample_size}, "
        f"n_permutations={args.n_permutations}"
    )

    cohort_df, P, H, ref_assignments_df, matching_validation = load_and_validate_cohort(
        args=args,
        logger=logger,
    )

    # Part A: Zero-status construction
    zero_df = construct_zero_indicators(P)
    logger.info(
        "Constructed 6 binary zero indicators. Cohort zero prevalence: "
        + ", ".join(
            f"{col}={int(zero_df[col].sum())} ({zero_df[col].mean()*100:.2f}%)"
            for col, _ in ZERO_INDICATORS
        )
    )

    # Fit Hellinger K-Means identically across k = 2..8
    cluster_assignments: dict[int, np.ndarray] = {}
    model_diagnostics: list[dict[str, Any]] = []
    assign_export = pd.DataFrame({"school_id": cohort_df["school_id"]})
    for col, _ in ZERO_INDICATORS:
        assign_export[col] = zero_df[col].to_numpy()

    for k in K_RANGE:
        labels, inertia = fit_hellinger_kmeans(
            H=H,
            k=k,
            random_state=args.random_state,
            n_init=args.n_init,
            max_iter=args.max_iter,
        )
        cluster_assignments[k] = labels
        assign_export[f"hellinger_k{k}_cluster"] = labels

        sample_sz = (
            min(args.silhouette_sample_size, len(H))
            if args.silhouette_sample_size and args.silhouette_sample_size > 0
            else None
        )
        sil = float(
            silhouette_score(
                H,
                labels,
                metric="euclidean",
                sample_size=sample_sz,
                random_state=args.random_state,
            )
        )
        model_diagnostics.append(
            {
                "k": k,
                "inertia": inertia,
                "silhouette_euclidean_on_hellinger": sil,
                "silhouette_sample_size_used": sample_sz if sample_sz is not None else len(H),
            }
        )
        logger.info(f"Fitted Hellinger K-Means k={k}: inertia={inertia:.4f}, silhouette={sil:.4f}")

    assign_export.to_csv(
        dirs["tables"] / "full_data_hellinger_assignments_by_k.csv",
        index=False,
    )

    # Validate k=2 reproduction if authoritative assignment file was supplied
    repro_df: pd.DataFrame | None = None
    if ref_assignments_df is not None:
        repro_df = validate_k2_reproduction(
            cohort_df=cohort_df,
            labels_k2=cluster_assignments[2],
            ref_assignments_df=ref_assignments_df,
            matching_validation=matching_validation,
            logger=logger,
        )
        if repro_df is not None:
            repro_df.to_csv(
                dirs["tables"] / "assignment_reproduction_check.csv",
                index=False,
            )

    # Part B: Zero association across k = 2..8
    assoc_df, rates_df, any_zero_df, mt_validation = evaluate_zero_associations(
        cluster_assignments=cluster_assignments,
        zero_df=zero_df,
        random_state=args.random_state,
        n_permutations=args.n_permutations,
        logger=logger,
    )
    assoc_df.to_csv(dirs["tables"] / "zero_associations_by_k.csv", index=False)
    rates_df.to_csv(dirs["tables"] / "component_zero_rates_by_k.csv", index=False)
    any_zero_df.to_csv(dirs["tables"] / "any_zero_associations_by_k.csv", index=False)

    # Part C: Zero-free membership stability across k = 2..8
    stability_df, zf_validation, zero_free_mask = evaluate_zero_free_stability(
        cohort_df=cohort_df,
        P=P,
        H=H,
        cluster_assignments=cluster_assignments,
        random_state=args.random_state,
        n_init=args.n_init,
        max_iter=args.max_iter,
        logger=logger,
    )
    stability_df.to_csv(
        dirs["tables"] / "zero_free_membership_stability_by_k.csv",
        index=False,
    )

    # Part D: Optional historical GBM-CLR comparison
    gbmclr_df = evaluate_gbmclr_comparison(
        args=args,
        cohort_df=cohort_df,
        zero_free_mask=zero_free_mask,
        cluster_assignments=cluster_assignments,
        matching_validation=matching_validation,
        logger=logger,
    )
    if gbmclr_df is not None:
        gbmclr_df.to_csv(dirs["tables"] / "gbmclr_hellinger_ari_by_k.csv", index=False)

    # Part E: Cluster-size diagnostics
    cluster_sizes_df = compute_cluster_sizes(
        cohort_df=cohort_df,
        cluster_assignments=cluster_assignments,
    )
    cluster_sizes_df.to_csv(dirs["tables"] / "cluster_sizes_by_k.csv", index=False)

    # Part F: Visualizations
    saved_figures = create_figures(
        assoc_df=assoc_df,
        any_zero_df=any_zero_df,
        stability_df=stability_df,
        cluster_sizes_df=cluster_sizes_df,
        gbmclr_df=gbmclr_df,
        figures_dir=dirs["figures"],
        logger=logger,
    )

    # Diagnostics JSONs and interpretation summary
    (dirs["diagnostics"] / "zero_free_cohort_validation.json").write_text(
        json.dumps(zf_validation, indent=2),
        encoding="utf-8",
    )
    (dirs["diagnostics"] / "assignment_matching_validation.json").write_text(
        json.dumps(matching_validation, indent=2),
        encoding="utf-8",
    )
    (dirs["diagnostics"] / "multiple_testing_validation.json").write_text(
        json.dumps(mt_validation, indent=2),
        encoding="utf-8",
    )

    interpretation_text = build_interpretation_summary(
        cohort_df=cohort_df,
        assoc_df=assoc_df,
        any_zero_df=any_zero_df,
        stability_df=stability_df,
        zf_validation=zf_validation,
        gbmclr_df=gbmclr_df,
        repro_df=repro_df,
    )
    (dirs["diagnostics"] / "interpretation_summary.txt").write_text(
        interpretation_text,
        encoding="utf-8",
    )

    run_metadata = {
        "experiment": "EXP07_K_RANGE_ZERO_DIAGNOSTICS",
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "run_directory": str(dirs["run"]),
        "environment_versions": versions,
        "parameters": {
            "input": str(args.input),
            "assignments": str(args.assignments) if args.assignments else None,
            "school_id_col": args.school_id_col,
            "assignment_id_col": args.assignment_id_col,
            "cluster_col": args.cluster_col,
            "minimum_n": args.minimum_n,
            "random_state": args.random_state,
            "n_init": args.n_init,
            "max_iter": args.max_iter,
            "silhouette_sample_size": args.silhouette_sample_size,
            "n_permutations": args.n_permutations,
            "gbmclr_assignments": str(args.gbmclr_assignments) if args.gbmclr_assignments else None,
            "gbmclr_id_col": args.gbmclr_id_col,
            "gbmclr_k_col": args.gbmclr_k_col,
            "gbmclr_cluster_col": args.gbmclr_cluster_col,
            "k_range": K_RANGE,
        },
        "model_diagnostics_by_k": model_diagnostics,
        "generated_figures": saved_figures,
    }
    (dirs["run"] / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )

    logger.info(f"Experiment 07 completed successfully. Outputs saved to: {dirs['run']}")


if __name__ == "__main__":
    main()