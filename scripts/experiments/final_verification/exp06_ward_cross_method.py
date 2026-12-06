#!/usr/bin/env python3
"""
Experiment 06: Ward Hierarchical Clustering Cross-Method Validation.

Evaluates algorithm sensitivity by applying Ward hierarchical clustering
(Euclidean distance on Hellinger-transformed proficiency compositions) alongside
Hellinger K-Means across k = 2..8 on the exact same analytical cohort and
five-component Hellinger coordinate matrix.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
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
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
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

try:
    import psutil
except ImportError:  # psutil is optional per specification
    psutil = None  # type: ignore[assignment]


PROFICIENCY_COLS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

SHORT_COMPONENT_LABELS: list[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

SAMPLE_SIZE_COL: str = "n_test_takers"
K_VALUES: list[int] = [2, 3, 4, 5, 6, 7, 8]
ROW_SUM_TOLERANCE_PCT: float = 1.0  # Acceptable deviation from 100.0% (or 0.01 on [0, 1] scale)


def get_dependency_versions() -> dict[str, str]:
    """Collect exact runtime and scientific Python dependency versions."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "psutil": psutil.__version__ if psutil is not None else "not_installed",
    }


def print_dependency_versions(versions: dict[str, str]) -> None:
    """Print dependency versions to stdout immediately on startup."""
    print("=== Runtime & Dependency Versions ===")
    for pkg, ver in versions.items():
        print(f"  {pkg}: {ver}")
    print("=====================================")


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 06: Cross-method validation comparing Hellinger K-Means "
            "and Ward hierarchical clustering across k = 2..8."
        )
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
        default=Path("outputs/final_verification/exp06_ward_cross_method"),
        help="Root directory for timestamped experiment runs.",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help=(
            "Path to existing final Hellinger k=2 assignment CSV. "
            "When supplied, defines the authoritative analytical cohort."
        ),
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default=None,
        help="School identifier column name in --input (required when --assignments is used).",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help="School identifier column name in --assignments (required when --assignments is used).",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help="Existing k=2 cluster assignment column name in --assignments.",
    )
    parser.add_argument(
        "--min-test-takers",
        type=int,
        default=None,
        help=(
            "Explicit minimum n_test_takers threshold (e.g., 12). "
            "Required if --assignments is not supplied; prohibited from silently "
            "filtering when --assignments defines the cohort."
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for K-Means and deterministic silhouette subsampling (default: 42).",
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
        "--memory-limit-gb",
        type=float,
        default=8.0,
        help=(
            "Maximum allowed estimated working memory (in GiB) for Ward linkage "
            "before aborting safely (default: 8.0)."
        ),
    )
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=None,
        help=(
            "Optional fixed sample size for silhouette computation across all k and "
            "algorithms. If omitted, full-cohort silhouette is computed."
        ),
    )
    parser.add_argument(
        "--dendrogram-leaf-limit",
        type=int,
        default=30,
        help="Number of truncated terminal branches to display in ward_dendrogram.png (default: 30).",
    )

    args = parser.parse_args()

    if args.assignments is not None:
        missing_join_args = [
            flag
            for flag, val in [
                ("--school-id-col", args.school_id_col),
                ("--assignment-id-col", args.assignment_id_col),
                ("--cluster-col", args.cluster_col),
            ]
            if not val
        ]
        if missing_join_args:
            parser.error(
                f"--assignments was provided, so {', '.join(missing_join_args)} must also be specified."
            )
    else:
        if args.min_test_takers is None:
            parser.error(
                "When --assignments is absent, you must explicitly specify --min-test-takers "
                "(e.g., --min-test-takers 12) to define the analytical cohort."
            )
        if args.min_test_takers < 1:
            parser.error("--min-test-takers must be >= 1.")

    if args.memory_limit_gb <= 0:
        parser.error("--memory-limit-gb must be > 0.")
    if args.n_init < 1 or args.max_iter < 1:
        parser.error("--n-init and --max-iter must be >= 1.")
    if args.silhouette_sample_size is not None and args.silhouette_sample_size < 10:
        parser.error("--silhouette-sample-size must be >= 10 when specified.")
    if args.dendrogram_leaf_limit < 4:
        parser.error("--dendrogram-leaf-limit must be >= 4.")

    return args


def create_run_directories(output_root: Path) -> dict[str, Path]:
    """Create a unique timestamped run directory without overwriting existing outputs."""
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
    """Configure dual file and console logging."""
    logger = logging.getLogger("exp06_ward_cross_method")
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


def normalize_id_series(series: pd.Series, col_name: str) -> pd.Series:
    """Preserve school identifiers strictly as stripped strings."""
    if series.isna().any():
        n_na = int(series.isna().sum())
        raise ValueError(f"Identifier column '{col_name}' contains {n_na} missing values.")
    cleaned = series.astype(str).str.strip()
    if (cleaned == "").any() or (cleaned.str.lower() == "nan").any():
        raise ValueError(f"Identifier column '{col_name}' contains empty or 'nan' string values.")
    return cleaned


def load_and_validate_cohort(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load dataset, align authoritative cohort, and build Hellinger matrix."""
    if not args.input.exists():
        raise FileNotFoundError(f"Input dataset not found: {args.input}")

    read_dtypes: dict[str, Any] = {}
    if args.school_id_col:
        read_dtypes[args.school_id_col] = str

    df_raw = pd.read_csv(args.input, dtype=read_dtypes, low_memory=False)
    logger.info("Loaded raw dataset '%s' with %d rows and %d columns.", args.input, len(df_raw), df_raw.shape[1])

    required_cols = list(PROFICIENCY_COLS) + [SAMPLE_SIZE_COL]
    if args.school_id_col:
        required_cols.append(args.school_id_col)

    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns in input dataset: {missing_cols}")

    cohort_diag: dict[str, Any] = {
        "input_path": str(args.input),
        "raw_row_count": int(len(df_raw)),
        "cohort_mode": "assignment_file" if args.assignments is not None else "explicit_threshold",
    }

    if args.assignments is not None:
        if not args.assignments.exists():
            raise FileNotFoundError(f"Assignment file not found: {args.assignments}")

        df_assign = pd.read_csv(
            args.assignments,
            dtype={args.assignment_id_col: str},
            low_memory=False,
        )
        logger.info(
            "Loaded assignment file '%s' with %d rows and %d columns.",
            args.assignments,
            len(df_assign),
            df_assign.shape[1],
        )

        for req_a_col in (args.assignment_id_col, args.cluster_col):
            if req_a_col not in df_assign.columns:
                raise KeyError(f"Column '{req_a_col}' not found in assignment file '{args.assignments}'.")

        df_raw = df_raw.copy()
        df_assign = df_assign.copy()
        df_raw["_join_school_id"] = normalize_id_series(df_raw[args.school_id_col], args.school_id_col)
        df_assign["_join_school_id"] = normalize_id_series(
            df_assign[args.assignment_id_col], args.assignment_id_col
        )

        dup_raw = int(df_raw["_join_school_id"].duplicated().sum())
        dup_assign = int(df_assign["_join_school_id"].duplicated().sum())
        if dup_raw > 0:
            raise ValueError(f"Input dataset contains {dup_raw} duplicate school IDs in '{args.school_id_col}'.")
        if dup_assign > 0:
            raise ValueError(
                f"Assignment file contains {dup_assign} duplicate school IDs in '{args.assignment_id_col}'."
            )

        raw_ids = set(df_raw["_join_school_id"])
        assign_ids = set(df_assign["_join_school_id"])
        unmatched_in_raw = sorted(assign_ids - raw_ids)
        unassigned_in_raw = len(raw_ids - assign_ids)

        if unmatched_in_raw:
            raise ValueError(
                f"{len(unmatched_in_raw)} school IDs in assignment file were not found in input dataset "
                f"(first 5: {unmatched_in_raw[:5]})."
            )

        assign_subset = df_assign[["_join_school_id", args.cluster_col]].rename(
            columns={args.cluster_col: "reference_k2_cluster"}
        )
        if assign_subset["reference_k2_cluster"].isna().any():
            raise ValueError(f"Reference cluster column '{args.cluster_col}' contains missing values.")

        df_cohort = pd.merge(
            df_raw,
            assign_subset,
            on="_join_school_id",
            how="inner",
            validate="one_to_one",
        )
        order_map = {sid: idx for idx, sid in enumerate(df_assign["_join_school_id"])}
        df_cohort["_assign_order"] = df_cohort["_join_school_id"].map(order_map)
        df_cohort = df_cohort.sort_values("_assign_order").drop(columns=["_assign_order"]).reset_index(drop=True)

        if args.min_test_takers is not None:
            below_thresh = int(
                (pd.to_numeric(df_cohort[SAMPLE_SIZE_COL], errors="coerce") < args.min_test_takers).sum()
            )
            logger.info(
                "Authoritative assignment file used; --min-test-takers=%d is logged only "
                "(schools below threshold in assignment cohort: %d) and NOT applied to alter cohort.",
                args.min_test_takers,
                below_thresh,
            )

        cohort_diag.update(
            {
                "assignments_path": str(args.assignments),
                "assignment_row_count": int(len(df_assign)),
                "matched_cohort_count": int(len(df_cohort)),
                "unmatched_assignment_ids": 0,
                "raw_schools_excluded_by_cohort": int(unassigned_in_raw),
                "reference_k2_cluster_counts": {
                    str(k): int(v)
                    for k, v in df_cohort["reference_k2_cluster"].value_counts().sort_index().items()
                },
            }
        )
    else:
        df_cohort = df_raw.copy()
        if args.school_id_col:
            df_cohort["_join_school_id"] = normalize_id_series(df_cohort[args.school_id_col], args.school_id_col)
            dup_raw = int(df_cohort["_join_school_id"].duplicated().sum())
            if dup_raw > 0:
                raise ValueError(f"Input dataset contains {dup_raw} duplicate school IDs in '{args.school_id_col}'.")
        else:
            df_cohort["_join_school_id"] = [f"row_{i:06d}" for i in range(len(df_cohort))]

        df_cohort[SAMPLE_SIZE_COL] = pd.to_numeric(df_cohort[SAMPLE_SIZE_COL], errors="raise")
        if df_cohort[SAMPLE_SIZE_COL].isna().any():
            raise ValueError(f"Column '{SAMPLE_SIZE_COL}' contains missing values.")

        before_count = len(df_cohort)
        df_cohort = df_cohort.loc[df_cohort[SAMPLE_SIZE_COL] >= args.min_test_takers].reset_index(drop=True)
        cohort_diag.update(
            {
                "min_test_takers_threshold": int(args.min_test_takers),
                "before_threshold_count": int(before_count),
                "matched_cohort_count": int(len(df_cohort)),
                "excluded_below_threshold": int(before_count - len(df_cohort)),
            }
        )

    if len(df_cohort) < max(K_VALUES):
        raise ValueError(
            f"Analytical cohort has only {len(df_cohort)} schools, which is insufficient for k up to {max(K_VALUES)}."
        )

    # Validate sample sizes
    df_cohort[SAMPLE_SIZE_COL] = pd.to_numeric(df_cohort[SAMPLE_SIZE_COL], errors="raise")
    if df_cohort[SAMPLE_SIZE_COL].isna().any() or (df_cohort[SAMPLE_SIZE_COL] <= 0).any():
        raise ValueError(f"Column '{SAMPLE_SIZE_COL}' must contain strictly positive non-null values.")

    # Extract and validate the 5 proficiency compositions in exact order
    comp_df = df_cohort[PROFICIENCY_COLS].apply(pd.to_numeric, errors="raise")
    if comp_df.isna().any().any():
        na_counts = comp_df.isna().sum().to_dict()
        raise ValueError(f"Proficiency columns contain missing values in analytical cohort: {na_counts}")

    raw_vals = comp_df.to_numpy(dtype=np.float64)
    raw_row_sums = raw_vals.sum(axis=1)
    median_raw_sum = float(np.median(raw_row_sums))

    # Detect whether input columns are stored as [0, 1] proportions or [0, 100] percentages
    if 0.90 <= median_raw_sum <= 1.10 and float(np.max(raw_vals)) <= 1.0 + 1e-6:
        detected_input_scale = "proportion_0_to_1"
        if np.any(raw_vals < -1e-9) or np.any(raw_vals > 1.0 + 1e-9):
            raise ValueError("Proficiency proportions must lie within [0, 1].")
        proportions = np.clip(raw_vals, 0.0, 1.0)
        comp_pct = proportions * 100.0
    elif 90.0 <= median_raw_sum <= 110.0:
        detected_input_scale = "percentage_0_to_100"
        if np.any(raw_vals < -1e-9) or np.any(raw_vals > 100.0 + 1e-9):
            raise ValueError("Proficiency percentages must lie within [0, 100].")
        comp_pct = np.clip(raw_vals, 0.0, 100.0)
        proportions = comp_pct / 100.0
    else:
        raise ValueError(
            f"Unrecognized proficiency scale: row sums have min={float(np.min(raw_row_sums)):.4f}, "
            f"median={median_raw_sum:.4f}, max={float(np.max(raw_row_sums)):.4f} "
            "(expected ~1.0 for proportions or ~100.0 for percentages)."
        )

    row_sums_pct = comp_pct.sum(axis=1)
    max_abs_dev_pct = float(np.max(np.abs(row_sums_pct - 100.0)))
    mean_sum_pct = float(np.mean(row_sums_pct))
    min_sum_pct = float(np.min(row_sums_pct))
    max_sum_pct = float(np.max(row_sums_pct))

    if max_abs_dev_pct > ROW_SUM_TOLERANCE_PCT:
        raise ValueError(
            f"Proficiency row sums deviate from 100% by up to {max_abs_dev_pct:.4f} percentage points "
            f"(allowed tolerance: +/- {ROW_SUM_TOLERANCE_PCT:.2f}%)."
        )

    # Standardize df_cohort proficiency columns to 0-100% for descriptive reporting
    df_cohort[PROFICIENCY_COLS] = comp_pct

    # Apply Hellinger square-root transform on proportions p_ij in [0, 1]
    # Zero components remain 0.0; no zero replacement, no standardization, no CLR/Aitchison.
    hellinger_matrix = np.sqrt(proportions)

    zero_cells = int(np.sum(proportions == 0.0))
    rows_with_zeros = int(np.sum(np.any(proportions == 0.0, axis=1)))

    cohort_diag.update(
        {
            "final_n_schools": int(len(df_cohort)),
            "total_pooled_test_takers": int(df_cohort[SAMPLE_SIZE_COL].sum()),
            "proficiency_columns": PROFICIENCY_COLS,
            "detected_input_scale": detected_input_scale,
            "raw_row_sum_median": median_raw_sum,
            "row_sum_pct_min": min_sum_pct,
            "row_sum_pct_mean": mean_sum_pct,
            "row_sum_pct_max": max_sum_pct,
            "row_sum_pct_max_abs_deviation": max_abs_dev_pct,
            "zero_component_cells": zero_cells,
            "schools_with_at_least_one_zero": rows_with_zeros,
            "transformation": "h_ij = sqrt(p_ij), p_ij in [0, 1], unstandardized, no zero replacement",
        }
    )

    logger.info(
        "Validated analytical cohort: N=%d schools, pooled n_test_takers=%d, "
        "input_scale=%s, normalized row sum range=[%.4f%%, %.4f%%], schools with zeros=%d.",
        len(df_cohort),
        int(df_cohort[SAMPLE_SIZE_COL].sum()),
        detected_input_scale,
        min_sum_pct,
        max_sum_pct,
        rows_with_zeros,
    )
    return df_cohort, hellinger_matrix, cohort_diag


def estimate_and_check_ward_memory(
    n_samples: int,
    n_features: int,
    memory_limit_gb: float,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Estimate condensed distance matrix and conservative working memory for SciPy Ward linkage.

    SciPy's `linkage(X, method='ward', metric='euclidean')` computes a condensed
    pairwise distance vector of length N*(N-1)/2 in float64 (8 bytes/entry),
    plus temporary squared-difference buffers, linkage tree output (N-1 x 4 float64),
    and internal nearest-neighbor chain / heap structures.
    """
    bytes_per_gib = float(1024**3)
    n_pairs = (n_samples * (n_samples - 1)) // 2

    condensed_bytes = n_pairs * 8
    feature_matrix_bytes = n_samples * n_features * 8
    linkage_tree_bytes = (n_samples - 1) * 4 * 8
    conservative_working_bytes = int(
        math.ceil(3.5 * condensed_bytes + feature_matrix_bytes + linkage_tree_bytes + 64 * 1024 * 1024)
    )

    condensed_gb = condensed_bytes / bytes_per_gib
    conservative_gb = conservative_working_bytes / bytes_per_gib

    system_mem_info: dict[str, Any] = {"psutil_available": psutil is not None}
    system_available_gb: float | None = None
    if psutil is not None:
        vm = psutil.virtual_memory()
        system_available_gb = vm.available / bytes_per_gib
        system_mem_info.update(
            {
                "total_ram_gb": round(vm.total / bytes_per_gib, 4),
                "available_ram_gb": round(system_available_gb, 4),
                "percent_used": float(vm.percent),
            }
        )

    exceeds_user_budget = conservative_gb > memory_limit_gb
    exceeds_system_available = (
        system_available_gb is not None and conservative_gb > (0.90 * system_available_gb)
    )

    estimates: dict[str, Any] = {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "condensed_pair_count": int(n_pairs),
        "condensed_distance_bytes": int(condensed_bytes),
        "condensed_distance_gb": round(condensed_gb, 6),
        "conservative_working_bytes": int(conservative_working_bytes),
        "conservative_working_gb": round(conservative_gb, 6),
        "configured_memory_limit_gb": float(memory_limit_gb),
        "exceeds_configured_budget": bool(exceeds_user_budget),
        "exceeds_90pct_system_available_ram": bool(exceeds_system_available),
        "system_memory": system_mem_info,
        "estimation_formula": (
            "condensed = N*(N-1)/2 * 8 bytes; "
            "conservative_working = 3.5 * condensed + N*D*8 + (N-1)*4*8 + 64 MiB"
        ),
    }

    logger.info(
        "Ward memory preflight (N=%d): condensed=%.4f GiB, conservative_working=%.4f GiB, "
        "configured_limit=%.4f GiB%s.",
        n_samples,
        condensed_gb,
        conservative_gb,
        memory_limit_gb,
        f", system_available={system_available_gb:.2f} GiB" if system_available_gb is not None else "",
    )

    if exceeds_user_budget:
        raise MemoryError(
            f"Aborting before Ward linkage: estimated working memory ({conservative_gb:.4f} GiB) "
            f"exceeds configured --memory-limit-gb ({memory_limit_gb:.4f} GiB). "
            "Re-run with a higher --memory-limit-gb only if your machine has sufficient RAM."
        )

    if exceeds_system_available:
        raise MemoryError(
            f"Aborting before Ward linkage: estimated working memory ({conservative_gb:.4f} GiB) "
            f"exceeds 90% of currently available system RAM ({system_available_gb:.4f} GiB)."
        )

    return estimates


def compute_partition_wss(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute descriptive within-cluster sum of squared Euclidean distances (WSS)."""
    wss = 0.0
    for cluster_id in np.unique(labels):
        members = X[labels == cluster_id]
        centroid = members.mean(axis=0)
        diffs = members - centroid
        wss += float(np.sum(diffs * diffs))
    return wss


def evaluate_clustering_solution(
    X: np.ndarray,
    labels: np.ndarray,
    silhouette_indices: np.ndarray | None,
) -> dict[str, Any]:
    """Compute internal validation indices and cluster size distribution."""
    wss = compute_partition_wss(X, labels)
    ch_score = float(calinski_harabasz_score(X, labels))
    db_score = float(davies_bouldin_score(X, labels))

    if silhouette_indices is not None:
        sil_score = float(silhouette_score(X[silhouette_indices], labels[silhouette_indices], metric="euclidean"))
        sil_n = int(len(silhouette_indices))
    else:
        sil_score = float(silhouette_score(X, labels, metric="euclidean"))
        sil_n = int(len(X))

    unique_labels, counts = np.unique(labels, return_counts=True)
    size_dict = {int(lbl): int(cnt) for lbl, cnt in zip(unique_labels, counts)}

    return {
        "wss_hellinger": wss,
        "silhouette": sil_score,
        "silhouette_sample_size": sil_n,
        "calinski_harabasz": ch_score,
        "davies_bouldin": db_score,
        "cluster_sizes": size_dict,
        "min_cluster_size": int(np.min(counts)),
        "max_cluster_size": int(np.max(counts)),
    }


def align_labels_to_reference(
    reference_labels: np.ndarray,
    target_labels: np.ndarray,
) -> tuple[np.ndarray, dict[int, int], pd.DataFrame]:
    """
    Find optimal one-to-one label permutation maximizing overlap via Hungarian algorithm.

    Used strictly for descriptive alignment of cluster sizes and profiles so label
    switching does not distort side-by-side comparisons. ARI and NMI are label-invariant.
    """
    ref_classes = np.sort(np.unique(reference_labels))
    tgt_classes = np.sort(np.unique(target_labels))
    contingency = pd.crosstab(
        pd.Series(reference_labels, name="kmeans_cluster"),
        pd.Series(target_labels, name="ward_cluster"),
    ).reindex(index=ref_classes, columns=tgt_classes, fill_value=0)

    row_ind, col_ind = linear_sum_assignment(-contingency.to_numpy())
    tgt_to_ref: dict[int, int] = {
        int(tgt_classes[c]): int(ref_classes[r]) for r, c in zip(row_ind, col_ind)
    }
    aligned_target = np.array([tgt_to_ref[int(lbl)] for lbl in target_labels], dtype=int)
    return aligned_target, tgt_to_ref, contingency


def build_k2_profile_table(
    df_cohort: pd.DataFrame,
    kmeans_labels: np.ndarray,
    ward_labels_raw: np.ndarray,
    ward_labels_aligned: np.ndarray,
    ward_to_km_map: dict[int, int],
) -> pd.DataFrame:
    """Compute detailed k=2 descriptive statistics on original proficiency compositions."""
    total_schools = len(df_cohort)
    total_learners = float(df_cohort[SAMPLE_SIZE_COL].sum())
    km_to_ward_map = {v: k for k, v in ward_to_km_map.items()}

    rows: list[dict[str, Any]] = []
    for algorithm_name, aligned_arr in [
        ("Hellinger_KMeans", kmeans_labels),
        ("Ward_Hierarchical", ward_labels_aligned),
    ]:
        for aligned_cid in sorted(np.unique(aligned_arr)):
            mask = aligned_arr == aligned_cid
            sub = df_cohort.loc[mask]
            n_schools = int(mask.sum())
            cluster_learners = int(sub[SAMPLE_SIZE_COL].sum())
            raw_cid = (
                int(aligned_cid)
                if algorithm_name == "Hellinger_KMeans"
                else int(km_to_ward_map[int(aligned_cid)])
            )

            row: dict[str, Any] = {
                "algorithm": algorithm_name,
                "aligned_cluster_id": int(aligned_cid),
                "native_cluster_id": raw_cid,
                "n_schools": n_schools,
                "pct_schools": round(100.0 * n_schools / total_schools, 4),
                "total_test_takers": cluster_learners,
                "pct_pooled_learners": round(100.0 * cluster_learners / total_learners, 4),
                "mean_sample_size": round(float(sub[SAMPLE_SIZE_COL].mean()), 4),
                "median_sample_size": round(float(sub[SAMPLE_SIZE_COL].median()), 4),
            }

            for col in PROFICIENCY_COLS:
                vals = sub[col].to_numpy(dtype=np.float64)
                row[f"{col}__mean"] = round(float(np.mean(vals)), 4)
                row[f"{col}__median"] = round(float(np.median(vals)), 4)
                row[f"{col}__q1"] = round(float(np.percentile(vals, 25)), 4)
                row[f"{col}__q3"] = round(float(np.percentile(vals, 75)), 4)

            rows.append(row)

    return pd.DataFrame(rows)


def build_multik_concise_profiles(
    df_cohort: pd.DataFrame,
    partitions_by_k: dict[int, dict[str, np.ndarray]],
    alignments_by_k: dict[int, dict[int, int]],
) -> pd.DataFrame:
    """Compute concise cluster profiles on original compositions for k = 3..8."""
    total_schools = len(df_cohort)
    total_learners = float(df_cohort[SAMPLE_SIZE_COL].sum())
    rows: list[dict[str, Any]] = []

    for k in [val for val in K_VALUES if val >= 3]:
        km_labels = partitions_by_k[k]["kmeans"]
        ward_aligned = partitions_by_k[k]["ward_aligned"]
        km_to_ward = {v: u for u, v in alignments_by_k[k].items()}

        for algorithm_name, aligned_arr in [
            ("Hellinger_KMeans", km_labels),
            ("Ward_Hierarchical", ward_aligned),
        ]:
            for aligned_cid in sorted(np.unique(aligned_arr)):
                mask = aligned_arr == aligned_cid
                sub = df_cohort.loc[mask]
                n_schools = int(mask.sum())
                cluster_learners = int(sub[SAMPLE_SIZE_COL].sum())
                raw_cid = (
                    int(aligned_cid)
                    if algorithm_name == "Hellinger_KMeans"
                    else int(km_to_ward[int(aligned_cid)])
                )

                row: dict[str, Any] = {
                    "k": int(k),
                    "algorithm": algorithm_name,
                    "aligned_cluster_id": int(aligned_cid),
                    "native_cluster_id": raw_cid,
                    "n_schools": n_schools,
                    "pct_schools": round(100.0 * n_schools / total_schools, 4),
                    "total_test_takers": cluster_learners,
                    "pct_pooled_learners": round(100.0 * cluster_learners / total_learners, 4),
                    "mean_sample_size": round(float(sub[SAMPLE_SIZE_COL].mean()), 4),
                    "median_sample_size": round(float(sub[SAMPLE_SIZE_COL].median()), 4),
                }
                for col in PROFICIENCY_COLS:
                    vals = sub[col].to_numpy(dtype=np.float64)
                    row[f"{col}__mean"] = round(float(np.mean(vals)), 4)
                    row[f"{col}__median"] = round(float(np.median(vals)), 4)
                rows.append(row)

    return pd.DataFrame(rows)


def plot_ari_and_nmi(
    ari_df: pd.DataFrame,
    nmi_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 300 DPI line chart of ARI and NMI between Ward and K-Means across k=2..8."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    k_vals = ari_df["k"].to_numpy()
    ari_vals = ari_df["adjusted_rand_index"].to_numpy()
    nmi_vals = nmi_df["normalized_mutual_info"].to_numpy()

    ax.plot(k_vals, ari_vals, marker="o", linewidth=2.2, markersize=7, color="#1f4e78", label="Adjusted Rand Index (ARI)")
    ax.plot(k_vals, nmi_vals, marker="s", linewidth=2.0, linestyle="--", markersize=6, color="#c55a11", label="Normalized Mutual Information (NMI)")

    for x, y in zip(k_vals, ari_vals):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1f4e78")
    for x, y in zip(k_vals, nmi_vals):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#c55a11")

    ax.set_title("Cross-Method Partition Agreement: Hellinger K-Means vs. Ward Linkage", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Clusters (k)", fontsize=10.5)
    ax.set_ylabel("Agreement Score", fontsize=10.5)
    ax.set_xticks(k_vals)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cluster_size_comparison(
    sizes_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 300 DPI multi-panel comparison of aligned cluster sizes for k=2..8."""
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2), dpi=300)
    axes_flat = axes.flatten()

    for idx, k in enumerate(K_VALUES):
        ax = axes_flat[idx]
        sub = sizes_df.loc[sizes_df["k"] == k].sort_values("aligned_cluster_id")
        x = np.arange(len(sub))
        width = 0.38

        ax.bar(x - width / 2, sub["kmeans_n_schools"], width=width, color="#1f4e78", label="K-Means")
        ax.bar(x + width / 2, sub["ward_aligned_n_schools"], width=width, color="#4f81bd", alpha=0.85, label="Ward (Aligned)")

        ax.set_title(f"k = {k}", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{c}" for c in sub["aligned_cluster_id"]], fontsize=8.5)
        ax.set_ylabel("Schools" if idx % 4 == 0 else "", fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(fontsize=8, frameon=True)

    axes_flat[-1].axis("off")
    axes_flat[-1].text(
        0.05,
        0.5,
        "Note:\nWard cluster IDs are matched\n1-to-1 to K-Means clusters\nvia optimal contingency\noverlap for size comparison.",
        fontsize=9,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f6f8", edgecolor="#cccccc"),
    )

    fig.suptitle(
        "Cluster Size Distribution by Algorithm Across k = 2 to 8 (Hellinger Space)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_k2_profile_comparison(
    k2_profile_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create 300 DPI grouped composition profile comparison for k=2 (median & IQR + mean)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300, sharey=True)
    x = np.arange(len(PROFICIENCY_COLS))
    width = 0.36

    for cluster_idx in [0, 1]:
        ax = axes[cluster_idx]
        for alg_offset, (alg_name, label, color) in enumerate(
            [
                ("Hellinger_KMeans", "Hellinger K-Means", "#1f4e78"),
                ("Ward_Hierarchical", "Ward Hierarchical", "#c55a11"),
            ]
        ):
            row = k2_profile_df.loc[
                (k2_profile_df["aligned_cluster_id"] == cluster_idx)
                & (k2_profile_df["algorithm"] == alg_name)
            ].iloc[0]

            medians = np.array([row[f"{c}__median"] for c in PROFICIENCY_COLS])
            q1 = np.array([row[f"{c}__q1"] for c in PROFICIENCY_COLS])
            q3 = np.array([row[f"{c}__q3"] for c in PROFICIENCY_COLS])
            means = np.array([row[f"{c}__mean"] for c in PROFICIENCY_COLS])

            pos = x + (-width / 2 if alg_offset == 0 else width / 2)
            yerr_low = np.maximum(0.0, medians - q1)
            yerr_high = np.maximum(0.0, q3 - medians)

            ax.bar(
                pos,
                medians,
                width=width,
                color=color,
                alpha=0.82,
                label=f"{label} Median (n={int(row['n_schools'])})",
            )
            ax.errorbar(
                pos,
                medians,
                yerr=[yerr_low, yerr_high],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.1,
                capsize=3,
                label="IQR (Q1-Q3)" if alg_offset == 0 else None,
            )
            ax.scatter(
                pos,
                means,
                color="#ffffff",
                edgecolor="#111111",
                s=28,
                zorder=5,
                label="Mean" if alg_offset == 0 else None,
            )

        ax.set_title(f"Aligned Cluster {cluster_idx} Proficiency Profile (k = 2)", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_COMPONENT_LABELS, rotation=18, ha="right", fontsize=9.5)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.2, frameon=True)
        if cluster_idx == 0:
            ax.set_ylabel("School Proficiency Percentage (%)", fontsize=10.5)

    fig.suptitle(
        "k = 2 Original Proficiency Composition Comparison: Median (Bars), IQR (Whiskers), and Mean (Dots)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_truncated_ward_dendrogram(
    Z: np.ndarray,
    n_schools: int,
    leaf_limit: int,
    out_path: Path,
) -> None:
    """Create 300 DPI truncated Ward dendrogram showing upper-level merge structure."""
    fig, ax = plt.subplots(figsize=(13.0, 5.8), dpi=300)

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=leaf_limit,
        leaf_rotation=90.0,
        leaf_font_size=8.0,
        show_contracted=True,
        ax=ax,
        color_threshold=0.0,
        above_threshold_color="#1f4e78",
    )

    if Z.shape[0] >= 2:
        k2_cut_height = 0.5 * (float(Z[-1, 2]) + float(Z[-2, 2]))
        ax.axhline(
            y=k2_cut_height,
            color="#c55a11",
            linestyle="--",
            linewidth=1.5,
            label=f"k = 2 Cut Reference (Height = {k2_cut_height:.2f})",
        )
        ax.legend(loc="upper right", fontsize=9.5, frameon=True)

    ax.set_title(
        f"Truncated Ward Hierarchical Dendrogram (Top {leaf_limit} Merged Branches of N = {n_schools:,} Schools)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(
        "Truncated Terminal Cluster Branches (Parenthetical Counts Show Schools per Collapsed Branch; Individual Schools Not Shown)",
        fontsize=9.5,
    )
    ax.set_ylabel("Ward Linkage Merge Distance (Hellinger Space)", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_interpretation_summary(
    ari_df: pd.DataFrame,
    nmi_df: pd.DataFrame,
    k2_profile_df: pd.DataFrame,
    ref_check: dict[str, Any] | None,
) -> str:
    """Generate dynamic, methodologically guarded interpretation summary text."""
    k2_ari = float(ari_df.loc[ari_df["k"] == 2, "adjusted_rand_index"].iloc[0])
    k2_nmi = float(nmi_df.loc[nmi_df["k"] == 2, "normalized_mutual_info"].iloc[0])
    best_k_row = ari_df.sort_values("adjusted_rand_index", ascending=False).iloc[0]
    worst_k_row = ari_df.sort_values("adjusted_rand_index", ascending=True).iloc[0]

    lines: list[str] = [
        "EXPERIMENT 06: WARD HIERARCHICAL CLUSTERING CROSS-METHOD VALIDATION",
        "=" * 72,
        "",
        "1. OVERALL CROSS-METHOD AGREEMENT (HELLINGER K-MEANS VS. WARD LINKAGE)",
        f"- At k = 2, Adjusted Rand Index (ARI) = {k2_ari:.4f} and Normalized Mutual Information (NMI) = {k2_nmi:.4f}.",
        f"- Across k = 2..8, highest ARI occurs at k = {int(best_k_row['k'])} (ARI = {best_k_row['adjusted_rand_index']:.4f}) "
        f"and lowest ARI occurs at k = {int(worst_k_row['k'])} (ARI = {worst_k_row['adjusted_rand_index']:.4f}).",
    ]

    if ref_check is not None:
        lines.append(
            f"- Reproducibility check against supplied k = 2 reference assignments: "
            f"ARI = {ref_check['ari_vs_reference']:.6f}, exact match rate after optimal label alignment = "
            f"{ref_check['aligned_agreement_pct']:.2f}%."
        )

    lines.extend(
        [
            "",
            "2. k = 2 CLUSTER SIZE AND PROFICIENCY PROFILE COMPARISON",
        ]
    )

    for cid in [0, 1]:
        km_r = k2_profile_df.loc[
            (k2_profile_df["aligned_cluster_id"] == cid)
            & (k2_profile_df["algorithm"] == "Hellinger_KMeans")
        ].iloc[0]
        wd_r = k2_profile_df.loc[
            (k2_profile_df["aligned_cluster_id"] == cid)
            & (k2_profile_df["algorithm"] == "Ward_Hierarchical")
        ].iloc[0]
        lines.append(
            f"- Aligned Cluster {cid}: K-Means assigns {int(km_r['n_schools'])} schools ({km_r['pct_schools']:.2f}%), "
            f"whereas Ward assigns {int(wd_r['n_schools'])} schools ({wd_r['pct_schools']:.2f}%)."
        )

    lines.extend(
        [
            "",
            "3. METHODOLOGICAL INTERPRETATION & GUARDRAILS",
            "- Algorithm Sensitivity: Comparing K-Means and Ward on the identical Hellinger coordinate matrix "
            "isolates sensitivity to the partitioning objective (iterative centroid relocation vs. agglomerative "
            "minimum-variance merging), because both methods minimize squared Euclidean within-cluster variance.",
            "- Substantive Caveat: High cross-method agreement (when observed) indicates that the partition is "
            "structurally stable across two variance-minimizing algorithms in Hellinger space, supporting its use "
            "as a robust descriptive summary for school profiling and resource stratification.",
            "- Limits of Inference: Algorithm agreement does NOT prove that the school population naturally separates "
            "into discrete, well-isolated clusters, nor does it establish substantive or policy validity on its own. "
            "Continuous compositional gradients can still yield high agreement between K-Means and Ward.",
            "- Model Selection Discipline: Neither algorithm is selected merely for producing higher internal separation "
            "metrics; both serve as complementary diagnostics for evaluating partition stability.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Execute Experiment 06 end-to-end."""
    versions = get_dependency_versions()
    print_dependency_versions(versions)

    args = parse_args()
    dirs = create_run_directories(args.output_root)
    logger = setup_logger(dirs["logs"] / "execution.log")

    logger.info("Initialized Experiment 06 run directory: %s", dirs["run_dir"])

    try:
        # 1. Load and validate cohort + Hellinger representation
        df_cohort, H, cohort_diag = load_and_validate_cohort(args, logger)
        with (dirs["diagnostics"] / "cohort_validation.json").open("w", encoding="utf-8") as f:
            json.dump(cohort_diag, f, indent=2)

        n_schools, n_features = H.shape

        # 2. Preflight memory estimation for Ward hierarchical clustering
        mem_estimates = estimate_and_check_ward_memory(
            n_samples=n_schools,
            n_features=n_features,
            memory_limit_gb=args.memory_limit_gb,
            logger=logger,
        )
        with (dirs["diagnostics"] / "memory_estimates.json").open("w", encoding="utf-8") as f:
            json.dump(mem_estimates, f, indent=2)

        # Deterministic silhouette sample indices (shared across ALL k and BOTH methods)
        silhouette_indices: np.ndarray | None = None
        if args.silhouette_sample_size is not None and args.silhouette_sample_size < n_schools:
            rng = np.random.default_rng(args.random_state)
            silhouette_indices = np.sort(
                rng.choice(n_schools, size=args.silhouette_sample_size, replace=False)
            )
            logger.info(
                "Using fixed deterministic silhouette sample of %d schools across all methods and k.",
                len(silhouette_indices),
            )
        else:
            logger.info("Computing silhouette score on the full cohort (N=%d).", n_schools)

        # 3. Method B: Construct Ward hierarchical linkage tree ONCE on Hellinger matrix
        logger.info("Running scipy.cluster.hierarchy.linkage(method='ward', metric='euclidean')...")
        Z = linkage(H, method="ward", metric="euclidean")

        merge_heights = Z[:, 2]
        is_monotonic = bool(np.all(np.diff(merge_heights) >= -1e-12))
        if not is_monotonic or np.any(merge_heights < 0):
            raise RuntimeError("Ward linkage tree failed monotonicity or non-negativity validation.")

        raw_cuts = cut_tree(Z, n_clusters=K_VALUES)
        if raw_cuts.ndim == 1:
            raw_cuts = raw_cuts.reshape(-1, 1)

        ward_labels_by_k: dict[int, np.ndarray] = {}
        for idx, k in enumerate(K_VALUES):
            lbls = raw_cuts[:, idx].astype(int)
            n_unique = len(np.unique(lbls))
            if n_unique != k:
                raise RuntimeError(f"Expected {k} Ward clusters from cut_tree, got {n_unique}.")
            ward_labels_by_k[k] = lbls

        logger.info("Constructed Ward linkage tree and extracted partitions for k = %s.", K_VALUES)

        # 4. Method A: Fit Hellinger K-Means across k = 2..8
        kmeans_labels_by_k: dict[int, np.ndarray] = {}
        kmeans_inertia_by_k: dict[int, float] = {}
        kmeans_n_iter_by_k: dict[int, int] = {}

        for k in K_VALUES:
            logger.info("Fitting Hellinger K-Means for k = %d...", k)
            km = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=args.n_init,
                max_iter=args.max_iter,
                random_state=args.random_state,
            )
            km_lbls = km.fit_predict(H).astype(int)
            kmeans_labels_by_k[k] = km_lbls
            kmeans_inertia_by_k[k] = float(km.inertia_)
            kmeans_n_iter_by_k[k] = int(km.n_iter_)

        # Optional reference k=2 check against supplied --assignments file
        ref_check: dict[str, Any] | None = None
        if "reference_k2_cluster" in df_cohort.columns:
            ref_codes, ref_uniques = pd.factorize(df_cohort["reference_k2_cluster"], sort=True)
            km2_lbls = kmeans_labels_by_k[2]
            ref_ari = float(adjusted_rand_score(ref_codes, km2_lbls))
            ref_nmi = float(normalized_mutual_info_score(ref_codes, km2_lbls))
            aligned_km2, _, _ = align_labels_to_reference(ref_codes, km2_lbls)
            aligned_agree_pct = float(100.0 * np.mean(aligned_km2 == ref_codes))
            ref_check = {
                "reference_unique_labels": [str(u) for u in ref_uniques],
                "ari_vs_reference": round(ref_ari, 6),
                "nmi_vs_reference": round(ref_nmi, 6),
                "aligned_agreement_pct": round(aligned_agree_pct, 4),
            }
            logger.info(
                "Reference k=2 assignment check: ARI=%.6f, NMI=%.6f, aligned match=%.2f%%.",
                ref_ari,
                ref_nmi,
                aligned_agree_pct,
            )

        # 5. Evaluate internal metrics and cross-method agreement for all k
        metrics_rows: list[dict[str, Any]] = []
        ari_rows: list[dict[str, Any]] = []
        nmi_rows: list[dict[str, Any]] = []
        size_rows: list[dict[str, Any]] = []
        contingency_diagnostics: dict[str, Any] = {}
        partitions_by_k: dict[int, dict[str, np.ndarray]] = {}
        alignments_by_k: dict[int, dict[int, int]] = {}

        for k in K_VALUES:
            km_lbls = kmeans_labels_by_k[k]
            wd_lbls = ward_labels_by_k[k]

            km_eval = evaluate_clustering_solution(H, km_lbls, silhouette_indices)
            wd_eval = evaluate_clustering_solution(H, wd_lbls, silhouette_indices)

            if not math.isclose(km_eval["wss_hellinger"], kmeans_inertia_by_k[k], rel_tol=1e-5, abs_tol=1e-5):
                logger.warning(
                    "k=%d K-Means inertia (%.6f) differed slightly from computed WSS (%.6f).",
                    k,
                    kmeans_inertia_by_k[k],
                    km_eval["wss_hellinger"],
                )

            for alg_name, eval_res, fitted_inertia, n_iter_val in [
                ("Hellinger_KMeans", km_eval, kmeans_inertia_by_k[k], kmeans_n_iter_by_k[k]),
                ("Ward_Hierarchical", wd_eval, None, None),
            ]:
                metrics_rows.append(
                    {
                        "k": int(k),
                        "algorithm": alg_name,
                        "wss_hellinger": round(eval_res["wss_hellinger"], 6),
                        "kmeans_fitted_inertia": round(fitted_inertia, 6) if fitted_inertia is not None else np.nan,
                        "kmeans_n_iter": n_iter_val if n_iter_val is not None else np.nan,
                        "silhouette": round(eval_res["silhouette"], 6),
                        "silhouette_sample_size": eval_res["silhouette_sample_size"],
                        "calinski_harabasz": round(eval_res["calinski_harabasz"], 6),
                        "davies_bouldin": round(eval_res["davies_bouldin"], 6),
                        "min_cluster_size": eval_res["min_cluster_size"],
                        "max_cluster_size": eval_res["max_cluster_size"],
                        "cluster_sizes_json": json.dumps(eval_res["cluster_sizes"]),
                    }
                )

            ari_val = float(adjusted_rand_score(km_lbls, wd_lbls))
            nmi_val = float(normalized_mutual_info_score(km_lbls, wd_lbls))
            wd_aligned, wd_to_km_map, contingency_df = align_labels_to_reference(km_lbls, wd_lbls)
            aligned_overlap_pct = float(100.0 * np.mean(km_lbls == wd_aligned))

            partitions_by_k[k] = {
                "kmeans": km_lbls,
                "ward_raw": wd_lbls,
                "ward_aligned": wd_aligned,
            }
            alignments_by_k[k] = wd_to_km_map

            ari_rows.append(
                {
                    "k": int(k),
                    "adjusted_rand_index": round(ari_val, 6),
                    "aligned_exact_match_pct": round(aligned_overlap_pct, 4),
                    "n_schools": int(n_schools),
                }
            )
            nmi_rows.append(
                {
                    "k": int(k),
                    "normalized_mutual_info": round(nmi_val, 6),
                    "n_schools": int(n_schools),
                }
            )

            contingency_diagnostics[f"k_{k}"] = {
                "ward_to_kmeans_label_map": {str(u): int(v) for u, v in wd_to_km_map.items()},
                "aligned_exact_match_pct": round(aligned_overlap_pct, 4),
                "contingency_matrix": contingency_df.to_dict(orient="index"),
            }

            km_to_wd_map = {v: u for u, v in wd_to_km_map.items()}
            for aligned_cid in range(k):
                km_cnt = int(np.sum(km_lbls == aligned_cid))
                wd_cnt = int(np.sum(wd_aligned == aligned_cid))
                size_rows.append(
                    {
                        "k": int(k),
                        "aligned_cluster_id": int(aligned_cid),
                        "ward_native_cluster_id": int(km_to_wd_map[aligned_cid]),
                        "kmeans_n_schools": km_cnt,
                        "kmeans_pct_schools": round(100.0 * km_cnt / n_schools, 4),
                        "ward_aligned_n_schools": wd_cnt,
                        "ward_aligned_pct_schools": round(100.0 * wd_cnt / n_schools, 4),
                        "size_diff_ward_minus_kmeans": int(wd_cnt - km_cnt),
                    }
                )

            logger.info(
                "k=%d | ARI=%.4f | NMI=%.4f | Aligned match=%.2f%% | KM Sil=%.4f | Ward Sil=%.4f",
                k,
                ari_val,
                nmi_val,
                aligned_overlap_pct,
                km_eval["silhouette"],
                wd_eval["silhouette"],
            )

        # 6. Save required CSV tables
        metrics_df = pd.DataFrame(metrics_rows)
        ari_df = pd.DataFrame(ari_rows)
        nmi_df = pd.DataFrame(nmi_rows)
        sizes_df = pd.DataFrame(size_rows)
        k2_profile_df = build_k2_profile_table(
            df_cohort=df_cohort,
            kmeans_labels=partitions_by_k[2]["kmeans"],
            ward_labels_raw=partitions_by_k[2]["ward_raw"],
            ward_labels_aligned=partitions_by_k[2]["ward_aligned"],
            ward_to_km_map=alignments_by_k[2],
        )
        multik_profiles_df = build_multik_concise_profiles(
            df_cohort=df_cohort,
            partitions_by_k=partitions_by_k,
            alignments_by_k=alignments_by_k,
        )

        metrics_df.to_csv(dirs["tables"] / "algorithm_metrics_by_k.csv", index=False)
        ari_df.to_csv(dirs["tables"] / "ward_kmeans_ari_by_k.csv", index=False)
        nmi_df.to_csv(dirs["tables"] / "ward_kmeans_nmi_by_k.csv", index=False)
        sizes_df.to_csv(dirs["tables"] / "cluster_sizes_by_k.csv", index=False)
        k2_profile_df.to_csv(dirs["tables"] / "k2_profile_comparison.csv", index=False)
        multik_profiles_df.to_csv(dirs["tables"] / "cluster_profiles_by_k.csv", index=False)

        # 7. Save Ward linkage validation diagnostic JSON
        ward_validation_diag: dict[str, Any] = {
            "linkage_method": "ward",
            "linkage_metric": "euclidean",
            "input_representation": "5-component Hellinger coordinates sqrt(p_ij)",
            "n_observations": int(n_schools),
            "linkage_matrix_shape": list(Z.shape),
            "is_monotonic_non_decreasing": is_monotonic,
            "min_merge_distance": round(float(merge_heights[0]), 6),
            "median_merge_distance": round(float(np.median(merge_heights)), 6),
            "max_merge_distance": round(float(merge_heights[-1]), 6),
            "top_10_merge_distances": [round(float(v), 6) for v in merge_heights[-10:][::-1]],
            "reference_k2_assignment_validation": ref_check,
            "contingency_tables_by_k": contingency_diagnostics,
        }
        with (dirs["diagnostics"] / "ward_linkage_validation.json").open("w", encoding="utf-8") as f:
            json.dump(ward_validation_diag, f, indent=2)

        # 8. Generate 300 DPI Matplotlib figures
        plot_ari_and_nmi(ari_df, nmi_df, dirs["figures"] / "ward_kmeans_ari.png")
        plot_cluster_size_comparison(sizes_df, dirs["figures"] / "cluster_size_comparison.png")
        plot_k2_profile_comparison(k2_profile_df, dirs["figures"] / "k2_profile_comparison.png")
        plot_truncated_ward_dendrogram(
            Z=Z,
            n_schools=n_schools,
            leaf_limit=args.dendrogram_leaf_limit,
            out_path=dirs["figures"] / "ward_dendrogram.png",
        )

        # 9. Save interpretation summary text
        summary_text = generate_interpretation_summary(
            ari_df=ari_df,
            nmi_df=nmi_df,
            k2_profile_df=k2_profile_df,
            ref_check=ref_check,
        )
        with (dirs["diagnostics"] / "interpretation_summary.txt").open("w", encoding="utf-8") as f:
            f.write(summary_text)

        # 10. Save run metadata JSON
        run_metadata: dict[str, Any] = {
            "experiment": "Experiment 06 — Ward Hierarchical Clustering Cross-Method Validation",
            "script": "scripts/experiments/final_verification/exp06_ward_cross_method.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(dirs["run_dir"]),
            "dependencies": versions,
            "cli_arguments": {
                "input": str(args.input),
                "output_root": str(args.output_root),
                "assignments": str(args.assignments) if args.assignments else None,
                "school_id_col": args.school_id_col,
                "assignment_id_col": args.assignment_id_col,
                "cluster_col": args.cluster_col,
                "min_test_takers": args.min_test_takers,
                "random_state": args.random_state,
                "n_init": args.n_init,
                "max_iter": args.max_iter,
                "memory_limit_gb": args.memory_limit_gb,
                "silhouette_sample_size": args.silhouette_sample_size,
                "dendrogram_leaf_limit": args.dendrogram_leaf_limit,
            },
            "model_parameters": {
                "k_values": K_VALUES,
                "feature_columns": PROFICIENCY_COLS,
                "sample_size_column": SAMPLE_SIZE_COL,
                "feature_transform": "Hellinger sqrt(p_ij), unstandardized, no zero replacement",
                "method_a": {
                    "algorithm": "KMeans",
                    "init": "k-means++",
                    "n_init": args.n_init,
                    "max_iter": args.max_iter,
                    "random_state": args.random_state,
                },
                "method_b": {
                    "algorithm": "scipy.cluster.hierarchy.linkage",
                    "method": "ward",
                    "metric": "euclidean",
                },
            },
            "cohort_summary": {
                "n_schools": int(n_schools),
                "n_features": int(n_features),
                "total_pooled_test_takers": int(df_cohort[SAMPLE_SIZE_COL].sum()),
                "detected_input_scale": cohort_diag["detected_input_scale"],
            },
        }
        with (dirs["run_dir"] / "run_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(run_metadata, f, indent=2)

        logger.info("Experiment 06 completed successfully. All artifacts saved under: %s", dirs["run_dir"])
        return 0

    except Exception as exc:
        logger.exception("Experiment 06 failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())