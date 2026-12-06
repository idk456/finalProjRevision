#!/usr/bin/env python3
"""
Experiment 01: AGL-Only Baseline vs. Five-Band Hellinger K-Means (k = 2)
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines
Dataset: Philippine CRLA 2025-2026 (data/CRLA_2025_2026.csv)

Objective:
    Evaluate whether clustering schools using the full five-band proficiency
    composition in Hellinger coordinates (H_j = sqrt(p_j), k = 2) produces a
    materially different partition from a single-variable baseline using only
    At Grade Level (AGL) percentage (k = 2).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for deterministic rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


PROFICIENCY_COLS: List[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

BAND_SHORT_LABELS: Dict[str, str] = {
    "school_low_emerging_percent": "Low Emerging",
    "school_high_emerging_percent": "High Emerging",
    "school_developing_percent": "Developing",
    "school_transitioning_percent": "Transitioning",
    "school_at_grade_level_percent": "At Grade Level (AGL)",
}

SAMPLE_SIZE_COL: str = "n_test_takers"
DEFAULT_OUTPUT_ROOT: Path = Path("outputs/final_verification/exp01_agl_vs_hellinger")
ROW_SUM_TOLERANCE_PCT: float = 1.0  # Flag compositions deviating > 1.0 percentage point from 100%


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 01: Compare 1D At Grade Level (AGL) K-Means (k=2) against "
            "the authoritative 5-band Hellinger K-Means (k=2) partition."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/CRLA_2025_2026.csv"),
        help="Path to the CRLA 2025-2026 dataset CSV (default: data/CRLA_2025_2026.csv).",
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
        default=None,
        help=(
            "School identifier column name in --input. If omitted, auto-detected "
            "only if exactly one plausible common identifier candidate exists."
        ),
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help=(
            "School identifier column name in --assignments. Defaults to --school-id-col "
            "or auto-detected single common candidate."
        ),
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help=(
            "Cluster label column name in --assignments. If omitted, auto-detected "
            "only if exactly one plausible cluster column candidate exists."
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for deterministic K-Means initialization (default: 42).",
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
        "--minimum-n",
        type=int,
        default=12,
        help=(
            "Minimum sample size threshold (default: 12), enforced only when the "
            "assignment file does not already determine the authoritative cohort."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_ROOT.as_posix()}).",
    )
    return parser.parse_args()


def setup_run_directories(output_root: Path) -> Dict[str, Path]:
    """Create timestamped run directory and standard subdirectories without overwriting."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{timestamp}_{suffix:02d}"
        suffix += 1

    paths = {
        "run": run_dir,
        "tables": run_dir / "tables",
        "figures": run_dir / "figures",
        "diagnostics": run_dir / "diagnostics",
        "logs": run_dir / "logs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    return paths


def configure_logging(log_dir: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    logger = logging.getLogger("exp01_agl_vs_hellinger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_dir / "experiment.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def print_and_log_environment(logger: logging.Logger) -> Dict[str, str]:
    """Record and print installed package versions without installing dependencies."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    logger.info("Environment versions: %s", json.dumps(versions))
    return versions


def resolve_identifier_columns(
    main_cols: List[str],
    assign_cols: List[str],
    school_id_col: Optional[str],
    assignment_id_col: Optional[str],
) -> Tuple[str, str]:
    """
    Resolve identifier columns strictly.
    If not supplied, identify a plausible common school ID column ONLY if
    exactly one candidate exists; otherwise raise an informative error.
    """
    if school_id_col and not assignment_id_col:
        if school_id_col in assign_cols:
            assignment_id_col = school_id_col
        else:
            raise ValueError(
                f"--school-id-col '{school_id_col}' was not found in the assignment file "
                f"(available columns: {assign_cols}). Please specify --assignment-id-col explicitly."
            )

    if assignment_id_col and not school_id_col:
        if assignment_id_col in main_cols:
            school_id_col = assignment_id_col
        else:
            raise ValueError(
                f"--assignment-id-col '{assignment_id_col}' was not found in the main dataset "
                f"(available columns: {main_cols}). Please specify --school-id-col explicitly."
            )

    if not school_id_col and not assignment_id_col:
        common_cols = [c for c in main_cols if c in assign_cols]
        id_keywords = ("school_id", "schoolid", "beis", "emis", "school_code", "id")
        plausible = [
            c for c in common_cols if any(kw in c.lower() for kw in id_keywords)
        ]
        if len(plausible) == 1:
            school_id_col = plausible[0]
            assignment_id_col = plausible[0]
        else:
            raise ValueError(
                "Unable to uniquely infer the school identifier column. "
                f"Common columns: {common_cols}; plausible ID candidates: {plausible}. "
                "Please provide --school-id-col and --assignment-id-col explicitly."
            )

    assert school_id_col is not None and assignment_id_col is not None
    if school_id_col not in main_cols:
        raise ValueError(
            f"Specified --school-id-col '{school_id_col}' not found in input dataset columns: {main_cols}"
        )
    if assignment_id_col not in assign_cols:
        raise ValueError(
            f"Specified --assignment-id-col '{assignment_id_col}' not found in assignment columns: {assign_cols}"
        )
    return school_id_col, assignment_id_col


def resolve_cluster_column(assign_cols: List[str], cluster_col: Optional[str]) -> str:
    """Resolve the Hellinger cluster column strictly without guessing among ambiguities."""
    if cluster_col is not None:
        if cluster_col not in assign_cols:
            raise ValueError(
                f"Specified --cluster-col '{cluster_col}' not found in assignment columns: {assign_cols}"
            )
        return cluster_col

    cluster_keywords = ("cluster", "hellinger", "assignment", "group", "label")
    plausible = [
        c for c in assign_cols if any(kw in c.lower() for kw in cluster_keywords)
    ]
    if len(plausible) == 1:
        return plausible[0]

    raise ValueError(
        "Unable to uniquely infer the cluster assignment column from assignment file. "
        f"Available columns: {assign_cols}; plausible candidates: {plausible}. "
        "Please supply --cluster-col explicitly."
    )


def normalize_id_series(series: pd.Series) -> pd.Series:
    """Preserve school identifiers strictly as stripped strings without float coercion."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"\.0$", "", regex=True)
    return cleaned


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Strip whitespace, trailing percent signs, and thousands commas before numeric conversion."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_and_validate_data(
    input_path: Path,
    assignments_path: Path,
    school_id_col: Optional[str],
    assignment_id_col: Optional[str],
    cluster_col: Optional[str],
    minimum_n: int,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, str, str, str, Dict[str, Any], Dict[str, Any]]:
    """
    Part A: Load datasets, validate identifiers, perform strict 1:1 join anchored on the
    authoritative Hellinger assignment cohort, and validate proficiency compositions.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Main input dataset not found: {input_path}")
    if not assignments_path.exists():
        raise FileNotFoundError(f"Assignment dataset not found: {assignments_path}")

    df_main = pd.read_csv(input_path, dtype=str, keep_default_na=True)
    df_assign = pd.read_csv(assignments_path, dtype=str, keep_default_na=True)

    logger.info("Loaded main dataset: %d rows, %d columns", len(df_main), df_main.shape[1])
    logger.info("Loaded assignment dataset: %d rows, %d columns", len(df_assign), df_assign.shape[1])

    required_main_cols = PROFICIENCY_COLS + [SAMPLE_SIZE_COL]
    missing_main_cols = [c for c in required_main_cols if c not in df_main.columns]
    if missing_main_cols:
        raise ValueError(
            f"Main dataset is missing required columns: {missing_main_cols}. "
            f"Available columns: {list(df_main.columns)}"
        )

    resolved_main_id, resolved_assign_id = resolve_identifier_columns(
        list(df_main.columns),
        list(df_assign.columns),
        school_id_col,
        assignment_id_col,
    )
    resolved_cluster_col = resolve_cluster_column(list(df_assign.columns), cluster_col)

    logger.info(
        "Resolved columns -> main_id: '%s', assignment_id: '%s', cluster_col: '%s'",
        resolved_main_id,
        resolved_assign_id,
        resolved_cluster_col,
    )

    df_main = df_main.copy()
    df_assign = df_assign.copy()
    df_main["_school_id"] = normalize_id_series(df_main[resolved_main_id])
    df_assign["_school_id"] = normalize_id_series(df_assign[resolved_assign_id])

    # Check missing/blank identifiers
    main_null_ids = int(df_main["_school_id"].isna().sum() + (df_main["_school_id"] == "").sum())
    assign_null_ids = int(df_assign["_school_id"].isna().sum() + (df_assign["_school_id"] == "").sum())
    if main_null_ids > 0 or assign_null_ids > 0:
        raise ValueError(
            f"Blank or missing school identifiers detected (main: {main_null_ids}, "
            f"assignments: {assign_null_ids}). Resolve missing IDs before running."
        )

    # Validate duplicate identifiers
    main_dups = df_main.loc[df_main["_school_id"].duplicated(keep=False), "_school_id"].unique().tolist()
    assign_dups = df_assign.loc[df_assign["_school_id"].duplicated(keep=False), "_school_id"].unique().tolist()
    if main_dups:
        raise ValueError(
            f"Duplicate school identifiers found in main dataset ({len(main_dups)} unique duplicated IDs). "
            f"Sample: {main_dups[:10]}"
        )
    if assign_dups:
        raise ValueError(
            f"Duplicate school identifiers found in assignment dataset ({len(assign_dups)} unique duplicated IDs). "
            f"Sample: {assign_dups[:10]}"
        )

    # Check missing/invalid cluster values in assignment file
    assign_cluster_raw = df_assign[resolved_cluster_col].astype("string").str.strip()
    if assign_cluster_raw.isna().any() or (assign_cluster_raw == "").any():
        raise ValueError("Missing or blank cluster assignments found in the assignment file.")

    numeric_cluster = pd.to_numeric(assign_cluster_raw, errors="coerce")
    if numeric_cluster.notna().all() and np.all(np.floor(numeric_cluster) == numeric_cluster):
        df_assign["hellinger_cluster_raw"] = numeric_cluster.astype(int)
    else:
        df_assign["hellinger_cluster_raw"] = assign_cluster_raw

    unique_hellinger_clusters = sorted(df_assign["hellinger_cluster_raw"].unique().tolist())
    if len(unique_hellinger_clusters) != 2:
        raise ValueError(
            f"Expected exactly k=2 clusters in the Hellinger assignment file, found "
            f"{len(unique_hellinger_clusters)}: {unique_hellinger_clusters}"
        )

    # Report unmatched schools in both directions
    main_ids_set = set(df_main["_school_id"].tolist())
    assign_ids_set = set(df_assign["_school_id"].tolist())
    in_assign_not_main = sorted(assign_ids_set - main_ids_set)
    in_main_not_assign = sorted(main_ids_set - assign_ids_set)

    join_validation: Dict[str, Any] = {
        "main_dataset_rows": int(len(df_main)),
        "assignment_dataset_rows": int(len(df_assign)),
        "main_id_column": resolved_main_id,
        "assignment_id_column": resolved_assign_id,
        "cluster_column": resolved_cluster_col,
        "duplicate_ids_in_main": 0,
        "duplicate_ids_in_assignments": 0,
        "matched_schools_count": int(len(assign_ids_set & main_ids_set)),
        "in_assignments_but_missing_from_main_count": int(len(in_assign_not_main)),
        "in_assignments_but_missing_from_main_ids": in_assign_not_main,
        "in_main_but_excluded_from_assignments_count": int(len(in_main_not_assign)),
        "in_main_but_excluded_from_assignments_sample_ids": in_main_not_assign[:25],
    }

    if in_assign_not_main:
        raise ValueError(
            f"{len(in_assign_not_main)} school(s) in the authoritative assignment file could not be "
            f"matched to the main dataset. Sample IDs: {in_assign_not_main[:10]}"
        )

    # Avoid duplicate column names on merge if resolved_assign_id == resolved_main_id
    assign_subset = df_assign[["_school_id", "hellinger_cluster_raw"]].copy()
    cohort = pd.merge(
        assign_subset,
        df_main,
        on="_school_id",
        how="left",
        validate="one_to_one",
    )

    # Convert numeric variables safely after stripping formatting characters ('%', ',')
    for col in PROFICIENCY_COLS + [SAMPLE_SIZE_COL]:
        cohort[col] = clean_numeric_series(cohort[col])

    # Detect whether input proficiency columns are stored on [0, 1] scale instead of [0, 100]
    raw_row_sums = cohort[PROFICIENCY_COLS].sum(axis=1, min_count=len(PROFICIENCY_COLS))
    median_raw_sum = float(raw_row_sums.median()) if raw_row_sums.notna().any() else np.nan
    max_raw_val = float(cohort[PROFICIENCY_COLS].max().max()) if raw_row_sums.notna().any() else np.nan

    if np.isfinite(median_raw_sum) and (0.95 <= median_raw_sum <= 1.05) and max_raw_val <= 1.0001:
        detected_scale = "proportion_0_to_1_converted_to_percentage_0_to_100"
        for col in PROFICIENCY_COLS:
            cohort[col] = cohort[col] * 100.0
        logger.info(
            "Detected [0, 1] proportion scale in proficiency columns (median sum=%.6f); "
            "multiplied by 100 to align with percentage scale.",
            median_raw_sum,
        )
    else:
        detected_scale = "percentage_0_to_100"

    # Validate compositions and sample sizes
    missing_numeric_mask = cohort[PROFICIENCY_COLS + [SAMPLE_SIZE_COL]].isna().any(axis=1)
    negative_pct_mask = (cohort[PROFICIENCY_COLS] < 0).any(axis=1)
    over_100_pct_mask = (cohort[PROFICIENCY_COLS] > 100.0).any(axis=1)
    non_positive_n_mask = cohort[SAMPLE_SIZE_COL] <= 0
    below_min_n_note_mask = cohort[SAMPLE_SIZE_COL] < minimum_n

    row_sums_pct = cohort[PROFICIENCY_COLS].sum(axis=1, min_count=len(PROFICIENCY_COLS))
    row_sum_deviation = (row_sums_pct - 100.0).abs()
    materially_invalid_sum_mask = row_sum_deviation > ROW_SUM_TOLERANCE_PCT
    minor_rounding_sum_mask = (row_sum_deviation > 1e-6) & (~materially_invalid_sum_mask)

    invalid_mask = (
        missing_numeric_mask
        | negative_pct_mask
        | over_100_pct_mask
        | non_positive_n_mask
        | materially_invalid_sum_mask
    )

    cohort_validation: Dict[str, Any] = {
        "detected_input_scale": detected_scale,
        "authoritative_cohort_size": int(len(cohort)),
        "valid_analytical_cohort_size": int((~invalid_mask).sum()),
        "excluded_invalid_records_count": int(invalid_mask.sum()),
        "excluded_invalid_school_ids": cohort.loc[invalid_mask, "_school_id"].tolist()[:100],
        "missing_numeric_values_count": int(missing_numeric_mask.sum()),
        "negative_percentage_count": int(negative_pct_mask.sum()),
        "over_100_percentage_count": int(over_100_pct_mask.sum()),
        "non_positive_n_test_takers_count": int(non_positive_n_mask.sum()),
        "materially_invalid_row_sum_count": int(materially_invalid_sum_mask.sum()),
        "row_sum_tolerance_pct": ROW_SUM_TOLERANCE_PCT,
        "minor_rounding_row_sum_count": int(minor_rounding_sum_mask.sum()),
        "row_sum_pct_min": float(row_sums_pct.min()) if row_sums_pct.notna().any() else None,
        "row_sum_pct_median": float(row_sums_pct.median()) if row_sums_pct.notna().any() else None,
        "row_sum_pct_max": float(row_sums_pct.max()) if row_sums_pct.notna().any() else None,
        "row_sum_pct_mean": float(row_sums_pct.mean()) if row_sums_pct.notna().any() else None,
        "minimum_n_reference_threshold": int(minimum_n),
        "minimum_n_enforced": False,
        "minimum_n_enforcement_note": (
            "Assignment file defines the authoritative Hellinger k=2 cohort; "
            "minimum_n is recorded diagnostically without altering authoritative membership."
        ),
        "schools_below_minimum_n_count": int(below_min_n_note_mask.sum()),
    }

    if invalid_mask.any():
        logger.warning(
            "Excluding %d invalid record(s) | missing_num=%d, neg=%d, over_100=%d, "
            "non_pos_n=%d, bad_row_sum=%d (row_sum min=%s, median=%s, max=%s)",
            int(invalid_mask.sum()),
            int(missing_numeric_mask.sum()),
            int(negative_pct_mask.sum()),
            int(over_100_pct_mask.sum()),
            int(non_positive_n_mask.sum()),
            int(materially_invalid_sum_mask.sum()),
            cohort_validation["row_sum_pct_min"],
            cohort_validation["row_sum_pct_median"],
            cohort_validation["row_sum_pct_max"],
        )
        cohort = cohort.loc[~invalid_mask].copy()

    if len(cohort) == 0:
        raise ValueError(
            "No valid school records remained after data validation. "
            f"Validation summary: {json.dumps(cohort_validation)}"
        )

    cohort = cohort.reset_index(drop=True)

    # Compute exact proportions (p_j = pct_j / 100) and Hellinger coordinates (H_j = sqrt(p_j))
    for col in PROFICIENCY_COLS:
        prop_col = col.replace("_percent", "_prop")
        hell_col = col.replace("_percent", "_hellinger")
        cohort[prop_col] = cohort[col] / 100.0
        cohort[hell_col] = np.sqrt(np.clip(cohort[prop_col], 0.0, None))

    logger.info(
        "Validated analytical cohort: %d schools | Total pooled test takers: %d",
        len(cohort),
        int(cohort[SAMPLE_SIZE_COL].sum()),
    )
    return (
        cohort,
        resolved_main_id,
        resolved_assign_id,
        resolved_cluster_col,
        join_validation,
        cohort_validation,
    )


def orient_clusters_by_agl(
    raw_labels: np.ndarray,
    agl_values: np.ndarray,
) -> Tuple[np.ndarray, Dict[Any, int]]:
    """
    Canonically label k=2 clusters so Cluster 0 has the lower mean AGL and Cluster 1
    has the higher mean AGL, while retaining the exact label mapping.
    """
    unique_labels = sorted(pd.unique(raw_labels).tolist())
    if len(unique_labels) != 2:
        raise ValueError(f"Expected 2 clusters, got {len(unique_labels)}: {unique_labels}")

    means = {lbl: float(np.mean(agl_values[raw_labels == lbl])) for lbl in unique_labels}
    ordered = sorted(unique_labels, key=lambda lbl: means[lbl])
    mapping = {ordered[0]: 0, ordered[1]: 1}
    aligned = np.array([mapping[lbl] for lbl in raw_labels], dtype=int)
    return aligned, mapping


def compute_partition_agreement(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    name_a: str,
    name_b: str,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Part C: Compute permutation-invariant partition comparison metrics:
    - Adjusted Rand Index (ARI)
    - Normalized Mutual Information (NMI)
    - Contingency counts, row percentages, column percentages
    - Optimal label-aligned agreement percentage via Hungarian algorithm
    """
    ari = float(adjusted_rand_score(labels_a, labels_b))
    nmi = float(normalized_mutual_info_score(labels_a, labels_b, average_method="arithmetic"))

    ct = pd.crosstab(
        pd.Series(labels_a, name=name_a),
        pd.Series(labels_b, name=name_b),
        dropna=False,
    )
    ct = ct.reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    row_pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
    col_pct = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1) * 100.0

    cost_matrix = -ct.to_numpy(dtype=float)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_count = int(ct.to_numpy()[row_ind, col_ind].sum())
    total_count = int(ct.to_numpy().sum())
    optimal_agreement_pct = float((matched_count / total_count) * 100.0) if total_count > 0 else np.nan
    optimal_mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

    summary = {
        "partition_a": name_a,
        "partition_b": name_b,
        "n_schools": total_count,
        "ari": ari,
        "nmi": nmi,
        "optimal_aligned_agreement_count": matched_count,
        "optimal_aligned_agreement_pct": optimal_agreement_pct,
        "optimal_label_mapping_a_to_b": json.dumps(optimal_mapping),
    }
    return summary, ct, row_pct, col_pct


def build_cluster_profile_table(
    df: pd.DataFrame,
    cluster_col: str,
    method_name: str,
) -> pd.DataFrame:
    """
    Part D: Compute comprehensive cluster profiles including school counts,
    pooled learner counts, sample size distribution stats, and band quantiles/means.
    """
    total_schools = len(df)
    total_learners = float(df[SAMPLE_SIZE_COL].sum())
    rows: List[Dict[str, Any]] = []

    for cluster_id in sorted(df[cluster_col].unique().tolist()):
        sub = df.loc[df[cluster_col] == cluster_id]
        n_schools = int(len(sub))
        sum_learners = float(sub[SAMPLE_SIZE_COL].sum())

        record: Dict[str, Any] = {
            "method": method_name,
            "cluster": int(cluster_id),
            "cluster_tier": "Lower-AGL Cluster (0)" if int(cluster_id) == 0 else "Higher-AGL Cluster (1)",
            "n_schools": n_schools,
            "pct_schools": (n_schools / total_schools) * 100.0,
            "total_test_takers": int(round(sum_learners)),
            "pct_pooled_learners": (sum_learners / total_learners) * 100.0,
            "sample_size_mean": float(sub[SAMPLE_SIZE_COL].mean()),
            "sample_size_median": float(sub[SAMPLE_SIZE_COL].median()),
            "sample_size_sd": float(sub[SAMPLE_SIZE_COL].std(ddof=1)) if n_schools > 1 else 0.0,
        }

        for col in PROFICIENCY_COLS:
            prefix = col.replace("_percent", "")
            record[f"{prefix}_median_pct"] = float(sub[col].median())
            record[f"{prefix}_q1_pct"] = float(sub[col].quantile(0.25))
            record[f"{prefix}_q3_pct"] = float(sub[col].quantile(0.75))
            record[f"{prefix}_mean_pct"] = float(sub[col].mean())

        rows.append(record)

    return pd.DataFrame(rows)


def build_profile_comparison_table(
    agl_profiles: pd.DataFrame,
    hellinger_profiles: pd.DataFrame,
) -> pd.DataFrame:
    """Create a side-by-side comparison table across aligned clusters (0 and 1) and bands."""
    comparison_rows: List[Dict[str, Any]] = []

    for cluster_id in [0, 1]:
        agl_row = agl_profiles.loc[agl_profiles["cluster"] == cluster_id].iloc[0]
        hel_row = hellinger_profiles.loc[hellinger_profiles["cluster"] == cluster_id].iloc[0]

        comparison_rows.append(
            {
                "aligned_cluster": cluster_id,
                "cluster_tier": agl_row["cluster_tier"],
                "metric": "School Count",
                "agl_only_value": agl_row["n_schools"],
                "hellinger_5band_value": hel_row["n_schools"],
                "difference_hellinger_minus_agl": hel_row["n_schools"] - agl_row["n_schools"],
            }
        )
        comparison_rows.append(
            {
                "aligned_cluster": cluster_id,
                "cluster_tier": agl_row["cluster_tier"],
                "metric": "Share of Schools (%)",
                "agl_only_value": agl_row["pct_schools"],
                "hellinger_5band_value": hel_row["pct_schools"],
                "difference_hellinger_minus_agl": hel_row["pct_schools"] - agl_row["pct_schools"],
            }
        )
        comparison_rows.append(
            {
                "aligned_cluster": cluster_id,
                "cluster_tier": agl_row["cluster_tier"],
                "metric": "Share of Pooled Learners (%)",
                "agl_only_value": agl_row["pct_pooled_learners"],
                "hellinger_5band_value": hel_row["pct_pooled_learners"],
                "difference_hellinger_minus_agl": hel_row["pct_pooled_learners"] - agl_row["pct_pooled_learners"],
            }
        )
        comparison_rows.append(
            {
                "aligned_cluster": cluster_id,
                "cluster_tier": agl_row["cluster_tier"],
                "metric": "Sample Size Median (n_test_takers)",
                "agl_only_value": agl_row["sample_size_median"],
                "hellinger_5band_value": hel_row["sample_size_median"],
                "difference_hellinger_minus_agl": hel_row["sample_size_median"] - agl_row["sample_size_median"],
            }
        )

        for col in PROFICIENCY_COLS:
            prefix = col.replace("_percent", "")
            band_label = BAND_SHORT_LABELS[col]
            comparison_rows.append(
                {
                    "aligned_cluster": cluster_id,
                    "cluster_tier": agl_row["cluster_tier"],
                    "metric": f"{band_label} — Median (%)",
                    "agl_only_value": agl_row[f"{prefix}_median_pct"],
                    "hellinger_5band_value": hel_row[f"{prefix}_median_pct"],
                    "difference_hellinger_minus_agl": (
                        hel_row[f"{prefix}_median_pct"] - agl_row[f"{prefix}_median_pct"]
                    ),
                }
            )
            comparison_rows.append(
                {
                    "aligned_cluster": cluster_id,
                    "cluster_tier": agl_row["cluster_tier"],
                    "metric": f"{band_label} — IQR [Q1, Q3] (%)",
                    "agl_only_value": f"[{agl_row[f'{prefix}_q1_pct']:.2f}, {agl_row[f'{prefix}_q3_pct']:.2f}]",
                    "hellinger_5band_value": f"[{hel_row[f'{prefix}_q1_pct']:.2f}, {hel_row[f'{prefix}_q3_pct']:.2f}]",
                    "difference_hellinger_minus_agl": (
                        (hel_row[f"{prefix}_q3_pct"] - hel_row[f"{prefix}_q1_pct"])
                        - (agl_row[f"{prefix}_q3_pct"] - agl_row[f"{prefix}_q1_pct"])
                    ),
                }
            )
            comparison_rows.append(
                {
                    "aligned_cluster": cluster_id,
                    "cluster_tier": agl_row["cluster_tier"],
                    "metric": f"{band_label} — Mean (%)",
                    "agl_only_value": agl_row[f"{prefix}_mean_pct"],
                    "hellinger_5band_value": hel_row[f"{prefix}_mean_pct"],
                    "difference_hellinger_minus_agl": (
                        hel_row[f"{prefix}_mean_pct"] - agl_row[f"{prefix}_mean_pct"]
                    ),
                }
            )

    return pd.DataFrame(comparison_rows)


def generate_figures(
    cohort: pd.DataFrame,
    ct_counts: pd.DataFrame,
    ct_row_pct: pd.DataFrame,
    agl_profiles: pd.DataFrame,
    hellinger_profiles: pd.DataFrame,
    agreement_summary: Dict[str, Any],
    figures_dir: Path,
    logger: logging.Logger,
) -> None:
    """Part G: Generate five 300 DPI Matplotlib figures without Seaborn."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    color_c0 = "#2b5c8f"
    color_c1 = "#d97724"
    color_agree = "#2e7d5b"
    color_discord_1 = "#c0392b"
    color_discord_2 = "#8e44ad"

    # 1. Contingency Heatmap (Counts & Row Percentages)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    counts_arr = ct_counts.to_numpy(dtype=float)
    row_pct_arr = ct_row_pct.to_numpy(dtype=float)

    im = ax.imshow(row_pct_arr, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)", rotation=270, labelpad=15)

    x_labels = [
        f"Hellinger Cluster 0\n(Lower AGL, n={int(counts_arr[:, 0].sum()):,})",
        f"Hellinger Cluster 1\n(Higher AGL, n={int(counts_arr[:, 1].sum()):,})",
    ]
    y_labels = [
        f"AGL-Only Cluster 0\n(Lower AGL, n={int(counts_arr[0, :].sum()):,})",
        f"AGL-Only Cluster 1\n(Higher AGL, n={int(counts_arr[1, :].sum()):,})",
    ]
    ax.set_xticks([0, 1], labels=x_labels)
    ax.set_yticks([0, 1], labels=y_labels)
    ax.set_xlabel("Authoritative 5-Band Hellinger K-Means (k = 2)")
    ax.set_ylabel("1D AGL-Only K-Means Baseline (k = 2)")
    ax.set_title(
        f"Partition Contingency Table (ARI = {agreement_summary['ari']:.4f}, "
        f"Aligned Agreement = {agreement_summary['optimal_aligned_agreement_pct']:.1f}%)"
    )

    for i in range(2):
        for j in range(2):
            text_color = "white" if row_pct_arr[i, j] > 55.0 else "black"
            ax.text(
                j,
                i,
                f"{int(counts_arr[i, j]):,}\n({row_pct_arr[i, j]:.1f}% row)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(figures_dir / "contingency_heatmap.png", dpi=300)
    plt.close(fig)

    # 2. AGL-Only Cluster Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    agl_col = "school_at_grade_level_percent"
    bins = np.linspace(0, 100, 41)

    for cid, color, label in [
        (0, color_c0, "AGL Cluster 0 (Lower AGL)"),
        (1, color_c1, "AGL Cluster 1 (Higher AGL)"),
    ]:
        vals = cohort.loc[cohort["agl_cluster"] == cid, agl_col]
        axes[0].hist(vals, bins=bins, alpha=0.70, color=color, edgecolor="white", label=label)
        axes[0].axvline(vals.median(), color=color, linestyle="--", linewidth=1.6)

    axes[0].set_title("AGL Percentage Distribution by AGL-Only Cluster")
    axes[0].set_xlabel("At Grade Level (%)")
    axes[0].set_ylabel("Number of Schools")
    axes[0].legend(frameon=False)

    box_data_agl = [
        cohort.loc[cohort["agl_cluster"] == 0, agl_col].to_numpy(),
        cohort.loc[cohort["agl_cluster"] == 1, agl_col].to_numpy(),
    ]
    bp = axes[1].boxplot(
        box_data_agl,
        tick_labels=["Cluster 0\n(Lower AGL)", "Cluster 1\n(Higher AGL)"],
        patch_artist=True,
        widths=0.45,
    )
    for patch, color in zip(bp["boxes"], [color_c0, color_c1]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    axes[1].set_title("AGL-Only Cluster Boxplot (Median & IQR)")
    axes[1].set_ylabel("At Grade Level (%)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "agl_cluster_distribution.png", dpi=300)
    plt.close(fig)

    # 3. Hellinger Cluster Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for cid, color, label in [
        (0, color_c0, "Hellinger Cluster 0 (Lower AGL)"),
        (1, color_c1, "Hellinger Cluster 1 (Higher AGL)"),
    ]:
        vals = cohort.loc[cohort["hellinger_cluster"] == cid, agl_col]
        axes[0].hist(vals, bins=bins, alpha=0.70, color=color, edgecolor="white", label=label)
        axes[0].axvline(vals.median(), color=color, linestyle="--", linewidth=1.6)

    axes[0].set_title("AGL Percentage Distribution by Hellinger Cluster")
    axes[0].set_xlabel("At Grade Level (%)")
    axes[0].set_ylabel("Number of Schools")
    axes[0].legend(frameon=False)

    box_data_hel = [
        cohort.loc[cohort["hellinger_cluster"] == 0, agl_col].to_numpy(),
        cohort.loc[cohort["hellinger_cluster"] == 1, agl_col].to_numpy(),
    ]
    bp2 = axes[1].boxplot(
        box_data_hel,
        tick_labels=["Cluster 0\n(Lower AGL)", "Cluster 1\n(Higher AGL)"],
        patch_artist=True,
        widths=0.45,
    )
    for patch, color in zip(bp2["boxes"], [color_c0, color_c1]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in bp2["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    axes[1].set_title("Hellinger Cluster AGL Overlap (Median & IQR)")
    axes[1].set_ylabel("At Grade Level (%)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "hellinger_cluster_distribution.png", dpi=300)
    plt.close(fig)

    # 4. Five-Band Profile Comparison (Cluster Medians across all 5 bands)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=True)
    x = np.arange(len(PROFICIENCY_COLS))
    width = 0.36
    short_names = [BAND_SHORT_LABELS[c].replace(" (AGL)", "\n(AGL)") for c in PROFICIENCY_COLS]

    for idx, cid in enumerate([0, 1]):
        ax = axes[idx]
        agl_row = agl_profiles.loc[agl_profiles["cluster"] == cid].iloc[0]
        hel_row = hellinger_profiles.loc[hellinger_profiles["cluster"] == cid].iloc[0]

        agl_medians = [agl_row[f"{c.replace('_percent', '')}_median_pct"] for c in PROFICIENCY_COLS]
        hel_medians = [hel_row[f"{c.replace('_percent', '')}_median_pct"] for c in PROFICIENCY_COLS]

        bars1 = ax.bar(x - width / 2, agl_medians, width, label="AGL-Only K-Means", color="#5c768d")
        bars2 = ax.bar(x + width / 2, hel_medians, width, label="5-Band Hellinger K-Means", color="#d97724")

        ax.set_title(
            f"Aligned Cluster {cid} ({'Lower-AGL' if cid == 0 else 'Higher-AGL'})\n"
            f"AGL n={int(agl_row['n_schools']):,} vs. Hellinger n={int(hel_row['n_schools']):,}"
        )
        ax.set_xticks(x, labels=short_names)
        ax.set_ylim(0, max(max(agl_medians), max(hel_medians)) * 1.22 + 5.0)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if idx == 0:
            ax.set_ylabel("Cluster Median Percentage (%)")
        ax.legend(frameon=False)

        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("Five-Band Proficiency Median Profiles: AGL-Only vs. Hellinger K-Means", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "profile_comparison.png", dpi=300)
    plt.close(fig)

    # 5. School Membership Comparison (Concordant vs. Discordant Groups)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    group_order = [
        "Concordant Cluster 0 (AGL=0, Hel=0)",
        "Concordant Cluster 1 (AGL=1, Hel=1)",
        "Discordant: AGL=0 -> Hel=1",
        "Discordant: AGL=1 -> Hel=0",
    ]
    group_colors = [color_c0, color_agree, color_discord_1, color_discord_2]
    group_counts = [int((cohort["membership_group"] == g).sum()) for g in group_order]
    group_pcts = [(c / len(cohort)) * 100.0 for c in group_counts]

    y_pos = np.arange(len(group_order))
    bars = axes[0].barh(y_pos, group_counts, color=group_colors, alpha=0.85)
    axes[0].set_yticks(y_pos, labels=[g.replace(" (", "\n(") for g in group_order])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Number of Schools")
    axes[0].set_title("School Membership Agreement & Reassignment")
    axes[0].set_xlim(0, max(group_counts) * 1.25)
    axes[0].grid(axis="x", linestyle=":", alpha=0.5)

    for bar, cnt, pct in zip(bars, group_counts, group_pcts):
        axes[0].text(
            cnt + max(group_counts) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct:.1f}%)",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    x_bands = np.arange(len(PROFICIENCY_COLS))
    for g_label, g_color in zip(group_order, group_colors):
        sub = cohort.loc[cohort["membership_group"] == g_label]
        if len(sub) > 0:
            meds = [float(sub[c].median()) for c in PROFICIENCY_COLS]
            axes[1].plot(
                x_bands,
                meds,
                marker="o",
                linewidth=2.0,
                color=g_color,
                label=f"{g_label} (n={len(sub):,})",
            )

    axes[1].set_xticks(x_bands, labels=short_names)
    axes[1].set_ylabel("Median Proficiency Band (%)")
    axes[1].set_title("Median Proficiency Profiles by Membership Group")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "membership_comparison.png", dpi=300)
    plt.close(fig)

    logger.info("Saved all 5 figures at 300 DPI to %s", figures_dir)


def generate_interpretation_summary(
    cohort: pd.DataFrame,
    agreement_primary: Dict[str, Any],
    agreement_sqrt_vs_agl: Dict[str, Any],
    agreement_sqrt_vs_hel: Dict[str, Any],
    agl_profiles: pd.DataFrame,
    hellinger_profiles: pd.DataFrame,
    sil_agl: float,
    sil_hellinger: float,
    sil_sqrt_agl: float,
) -> str:
    """
    Generate a factual, objective interpretation based strictly on computed results
    without arbitrary ARI cutoffs or overclaiming.
    """
    n_total = len(cohort)
    n_agree = int(agreement_primary["optimal_aligned_agreement_count"])
    pct_agree = float(agreement_primary["optimal_aligned_agreement_pct"])
    n_disagree = n_total - n_agree
    pct_disagree = 100.0 - pct_agree

    disagree_0_to_1 = cohort.loc[(cohort["agl_cluster"] == 0) & (cohort["hellinger_cluster"] == 1)]
    disagree_1_to_0 = cohort.loc[(cohort["agl_cluster"] == 1) & (cohort["hellinger_cluster"] == 0)]

    lines: List[str] = [
        "EXPERIMENT 01 — FACTUAL INTERPRETATION SUMMARY",
        "=" * 72,
        "",
        "1. Partition Agreement Between AGL-Only and Five-Band Hellinger K-Means",
        f"   - Analytical cohort size: {n_total:,} validated schools.",
        f"   - Adjusted Rand Index (ARI): {agreement_primary['ari']:.4f}",
        f"   - Normalized Mutual Information (NMI): {agreement_primary['nmi']:.4f}",
        f"   - Optimal label-aligned agreement: {n_agree:,} / {n_total:,} schools ({pct_agree:.2f}%).",
        f"   - Reassigned (discordant) schools: {n_disagree:,} / {n_total:,} schools ({pct_disagree:.2f}%).",
        "",
        "   Methodological note on interpreting ARI:",
        "   - No arbitrary ARI threshold defines validity on its own. A lower ARI indicates",
        "     that the remaining four proficiency bands substantially alter cluster boundaries,",
        "     whereas a higher ARI indicates strong alignment along the At Grade Level axis",
        "     without implying that the other four proficiency bands are uninformative.",
        "",
        "2. How the Remaining Four Proficiency Bands Change School Membership",
        f"   - Schools in AGL Cluster 0 (Lower AGL) assigned to Hellinger Cluster 1 (Higher AGL): "
        f"{len(disagree_0_to_1):,} schools ({(len(disagree_0_to_1) / n_total) * 100.0:.2f}%).",
        f"   - Schools in AGL Cluster 1 (Higher AGL) assigned to Hellinger Cluster 0 (Lower AGL): "
        f"{len(disagree_1_to_0):,} schools ({(len(disagree_1_to_0) / n_total) * 100.0:.2f}%).",
    ]

    if len(disagree_0_to_1) > 0:
        meds_01 = {BAND_SHORT_LABELS[c]: float(disagree_0_to_1[c].median()) for c in PROFICIENCY_COLS}
        lines.append(
            "   - Median profile of schools moving from AGL=0 to Hellinger=1: "
            + ", ".join(f"{k}={v:.2f}%" for k, v in meds_01.items())
            + "."
        )
    if len(disagree_1_to_0) > 0:
        meds_10 = {BAND_SHORT_LABELS[c]: float(disagree_1_to_0[c].median()) for c in PROFICIENCY_COLS}
        lines.append(
            "   - Median profile of schools moving from AGL=1 to Hellinger=0: "
            + ", ".join(f"{k}={v:.2f}%" for k, v in meds_10.items())
            + "."
        )

    lines.extend(
        [
            "",
            "3. Cluster Scale and Proficiency Profiles (Recalculated Directly From Data)",
        ]
    )
    for label_title, prof_df in [
        ("AGL-Only K-Means (k=2)", agl_profiles),
        ("Five-Band Hellinger K-Means (k=2)", hellinger_profiles),
    ]:
        lines.append(f"   {label_title}:")
        for _, r in prof_df.iterrows():
            lines.append(
                f"     * Cluster {int(r['cluster'])}: {int(r['n_schools']):,} schools "
                f"({r['pct_schools']:.2f}%), {int(r['total_test_takers']):,} learners "
                f"({r['pct_pooled_learners']:.2f}%), Median AGL = "
                f"{r['school_at_grade_level_median_pct']:.2f}%, "
                f"Median Low Emerging = {r['school_low_emerging_median_pct']:.2f}%."
            )

    lines.extend(
        [
            "",
            "4. Sensitivity Check: Square-Root AGL Proportion (sqrt(AGL / 100))",
            f"   - sqrt(AGL) vs. Raw AGL-Only: ARI = {agreement_sqrt_vs_agl['ari']:.4f}, "
            f"Aligned Agreement = {agreement_sqrt_vs_agl['optimal_aligned_agreement_pct']:.2f}%.",
            f"   - sqrt(AGL) vs. 5-Band Hellinger: ARI = {agreement_sqrt_vs_hel['ari']:.4f}, "
            f"Aligned Agreement = {agreement_sqrt_vs_hel['optimal_aligned_agreement_pct']:.2f}%.",
            "   - This isolates the effect of the square-root variance-stabilizing transform on AGL",
            "     alone from the inclusion of the other four proficiency bands.",
            "",
            "5. Feature-Space Silhouette Scores (Non-Comparable Across Spaces)",
            f"   - AGL-Only Silhouette (1D raw AGL % space): {sil_agl:.4f}",
            f"   - sqrt(AGL)-Only Silhouette (1D sqrt(AGL prop) space): {sil_sqrt_agl:.4f}",
            f"   - Hellinger Silhouette (5D sqrt(p_j) simplex space): {sil_hellinger:.4f}",
            "   - IMPORTANT: Silhouette coefficients are computed in each method's own feature",
            "     space (1D Euclidean vs. 5D Hellinger sphere). Because distance geometry and",
            "     dimensionality differ, higher or lower silhouette values across spaces cannot be",
            "     used directly to claim superiority of one clustering space over another.",
            "",
            "6. Descriptive Differentiation Assessment",
            "   - Even where two schools share similar At Grade Level percentages, their learners",
            "     can be distributed differently across Low Emerging, High Emerging, Developing,",
            "     and Transitioning bands. Incorporating all five bands captures remediation depth",
            "     (e.g., concentration in Low Emerging vs. near-proficient Transitioning) that a",
            "     single-variable AGL split collapses into one scalar.",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    paths = setup_run_directories(args.output_root)
    logger = configure_logging(paths["logs"])

    logger.info("Starting Experiment 01: AGL-Only Baseline vs. Hellinger K-Means")
    env_versions = print_and_log_environment(logger)

    try:
        (
            cohort,
            resolved_main_id,
            resolved_assign_id,
            resolved_cluster_col,
            join_validation,
            cohort_validation,
        ) = load_and_validate_data(
            input_path=args.input,
            assignments_path=args.assignments,
            school_id_col=args.school_id_col,
            assignment_id_col=args.assignment_id_col,
            cluster_col=args.cluster_col,
            minimum_n=args.minimum_n,
            logger=logger,
        )

        (paths["diagnostics"] / "join_validation.json").write_text(
            json.dumps(join_validation, indent=2), encoding="utf-8"
        )
        (paths["diagnostics"] / "cohort_validation.json").write_text(
            json.dumps(cohort_validation, indent=2), encoding="utf-8"
        )

        # Orient authoritative Hellinger clusters canonically (0 = lower mean AGL, 1 = higher mean AGL)
        agl_raw_values = cohort["school_at_grade_level_percent"].to_numpy(dtype=float)
        hellinger_aligned, hellinger_label_map = orient_clusters_by_agl(
            cohort["hellinger_cluster_raw"].to_numpy(),
            agl_raw_values,
        )
        cohort["hellinger_cluster"] = hellinger_aligned
        logger.info("Hellinger canonical label mapping (raw -> oriented): %s", hellinger_label_map)

        # Part B: 1D AGL-Only K-Means (unstandardized school_at_grade_level_percent, k=2)
        X_agl = cohort[["school_at_grade_level_percent"]].to_numpy(dtype=float)
        km_agl = KMeans(
            n_clusters=2,
            random_state=args.random_state,
            n_init=args.n_init,
            max_iter=args.max_iter,
        )
        agl_raw_labels = km_agl.fit_predict(X_agl)
        agl_aligned, _ = orient_clusters_by_agl(agl_raw_labels, agl_raw_values)
        cohort["agl_cluster_raw"] = agl_raw_labels
        cohort["agl_cluster"] = agl_aligned
        logger.info(
            "Fitted 1D AGL-Only K-Means (inertia=%.4f, n_iter=%d)",
            float(km_agl.inertia_),
            int(km_agl.n_iter_),
        )

        # Part E: Sensitivity Analysis — 1D sqrt(AGL proportion) K-Means (k=2)
        X_sqrt_agl = cohort[["school_at_grade_level_hellinger"]].to_numpy(dtype=float)
        km_sqrt_agl = KMeans(
            n_clusters=2,
            random_state=args.random_state,
            n_init=args.n_init,
            max_iter=args.max_iter,
        )
        sqrt_agl_raw_labels = km_sqrt_agl.fit_predict(X_sqrt_agl)
        sqrt_agl_aligned, _ = orient_clusters_by_agl(sqrt_agl_raw_labels, agl_raw_values)
        cohort["sqrt_agl_cluster_raw"] = sqrt_agl_raw_labels
        cohort["sqrt_agl_cluster"] = sqrt_agl_aligned

        # Membership agreement classification
        def classify_membership(row: pd.Series) -> str:
            a = int(row["agl_cluster"])
            h = int(row["hellinger_cluster"])
            if a == 0 and h == 0:
                return "Concordant Cluster 0 (AGL=0, Hel=0)"
            if a == 1 and h == 1:
                return "Concordant Cluster 1 (AGL=1, Hel=1)"
            if a == 0 and h == 1:
                return "Discordant: AGL=0 -> Hel=1"
            return "Discordant: AGL=1 -> Hel=0"

        cohort["clusters_agree_aligned"] = cohort["agl_cluster"] == cohort["hellinger_cluster"]
        cohort["membership_group"] = cohort.apply(classify_membership, axis=1)

        # Part C: Partition comparisons
        agreement_primary, ct_counts, ct_row_pct, ct_col_pct = compute_partition_agreement(
            cohort["agl_cluster"].to_numpy(),
            cohort["hellinger_cluster"].to_numpy(),
            name_a="agl_only_cluster",
            name_b="hellinger_cluster",
        )
        agreement_sqrt_vs_agl, _, _, _ = compute_partition_agreement(
            cohort["sqrt_agl_cluster"].to_numpy(),
            cohort["agl_cluster"].to_numpy(),
            name_a="sqrt_agl_cluster",
            name_b="agl_only_cluster",
        )
        agreement_sqrt_vs_hel, _, _, _ = compute_partition_agreement(
            cohort["sqrt_agl_cluster"].to_numpy(),
            cohort["hellinger_cluster"].to_numpy(),
            name_a="sqrt_agl_cluster",
            name_b="hellinger_cluster",
        )

        logger.info(
            "Primary Comparison (AGL-Only vs. Hellinger): ARI=%.4f, NMI=%.4f, Aligned Agreement=%.2f%%",
            agreement_primary["ari"],
            agreement_primary["nmi"],
            agreement_primary["optimal_aligned_agreement_pct"],
        )

        # Part D: Cluster profiles
        agl_profiles = build_cluster_profile_table(cohort, "agl_cluster", "AGL-Only K-Means")
        hellinger_profiles = build_cluster_profile_table(
            cohort, "hellinger_cluster", "5-Band Hellinger K-Means"
        )
        profile_comparison = build_profile_comparison_table(agl_profiles, hellinger_profiles)

        # Part F: Evaluation metrics in each method's own feature space
        hellinger_cols = [c.replace("_percent", "_hellinger") for c in PROFICIENCY_COLS]
        X_hellinger = cohort[hellinger_cols].to_numpy(dtype=float)

        sil_agl = float(silhouette_score(X_agl, cohort["agl_cluster"].to_numpy(), metric="euclidean"))
        sil_sqrt_agl = float(
            silhouette_score(X_sqrt_agl, cohort["sqrt_agl_cluster"].to_numpy(), metric="euclidean")
        )
        sil_hellinger = float(
            silhouette_score(X_hellinger, cohort["hellinger_cluster"].to_numpy(), metric="euclidean")
        )

        metrics_summary = pd.DataFrame(
            [
                {
                    "comparison_or_model": "AGL-Only (1D raw %) vs. Hellinger (5D sqrt prop)",
                    "ari": agreement_primary["ari"],
                    "nmi": agreement_primary["nmi"],
                    "optimal_aligned_agreement_pct": agreement_primary["optimal_aligned_agreement_pct"],
                    "agl_only_silhouette_1d_raw": sil_agl,
                    "hellinger_silhouette_5d_sqrt": sil_hellinger,
                    "sqrt_agl_silhouette_1d_sqrt": sil_sqrt_agl,
                    "interpretive_note": (
                        "Silhouette scores are evaluated in distinct feature spaces (1D Euclidean vs. "
                        "5D Hellinger coordinates) and are not directly comparable across spaces."
                    ),
                }
            ]
        )

        sqrt_agl_comparison_df = pd.DataFrame([agreement_sqrt_vs_agl, agreement_sqrt_vs_hel])
        sqrt_agl_comparison_df["sqrt_agl_silhouette_1d"] = sil_sqrt_agl

        # Part H: Save all required tables
        cohort.to_csv(paths["tables"] / "analytical_cohort.csv", index=False)

        membership_cols = [
            "_school_id",
            SAMPLE_SIZE_COL,
            *PROFICIENCY_COLS,
            "hellinger_cluster_raw",
            "hellinger_cluster",
            "agl_cluster_raw",
            "agl_cluster",
            "sqrt_agl_cluster_raw",
            "sqrt_agl_cluster",
            "clusters_agree_aligned",
            "membership_group",
        ]
        cohort[membership_cols].rename(columns={"_school_id": "school_id"}).to_csv(
            paths["tables"] / "cluster_membership_comparison.csv", index=False
        )

        ct_counts.to_csv(paths["tables"] / "contingency_counts.csv")
        ct_row_pct.to_csv(paths["tables"] / "contingency_row_percentages.csv")
        ct_col_pct.to_csv(paths["tables"] / "contingency_column_percentages.csv")
        agl_profiles.to_csv(paths["tables"] / "agl_cluster_profiles.csv", index=False)
        hellinger_profiles.to_csv(paths["tables"] / "hellinger_cluster_profiles.csv", index=False)
        profile_comparison.to_csv(paths["tables"] / "profile_comparison.csv", index=False)
        metrics_summary.to_csv(paths["tables"] / "metrics_summary.csv", index=False)
        sqrt_agl_comparison_df.to_csv(paths["tables"] / "square_root_agl_comparison.csv", index=False)

        # Part G: Generate figures
        generate_figures(
            cohort=cohort,
            ct_counts=ct_counts,
            ct_row_pct=ct_row_pct,
            agl_profiles=agl_profiles,
            hellinger_profiles=hellinger_profiles,
            agreement_summary=agreement_primary,
            figures_dir=paths["figures"],
            logger=logger,
        )

        # Interpretation summary
        interpretation_text = generate_interpretation_summary(
            cohort=cohort,
            agreement_primary=agreement_primary,
            agreement_sqrt_vs_agl=agreement_sqrt_vs_agl,
            agreement_sqrt_vs_hel=agreement_sqrt_vs_hel,
            agl_profiles=agl_profiles,
            hellinger_profiles=hellinger_profiles,
            sil_agl=sil_agl,
            sil_hellinger=sil_hellinger,
            sil_sqrt_agl=sil_sqrt_agl,
        )
        (paths["diagnostics"] / "interpretation_summary.txt").write_text(
            interpretation_text, encoding="utf-8"
        )

        # Run metadata at run directory root
        run_metadata = {
            "experiment": "Experiment 01 — AGL-Only Baseline vs. Hellinger K-Means",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_directory": str(paths["run"]),
            "inputs": {
                "main_dataset": str(args.input),
                "assignments_dataset": str(args.assignments),
                "resolved_main_id_col": resolved_main_id,
                "resolved_assignment_id_col": resolved_assign_id,
                "resolved_cluster_col": resolved_cluster_col,
            },
            "hyperparameters": {
                "k": 2,
                "random_state": args.random_state,
                "n_init": args.n_init,
                "max_iter": args.max_iter,
                "minimum_n": args.minimum_n,
            },
            "environment": env_versions,
            "summary_metrics": {
                "n_schools_validated": int(len(cohort)),
                "total_pooled_learners": int(cohort[SAMPLE_SIZE_COL].sum()),
                "ari_agl_vs_hellinger": agreement_primary["ari"],
                "nmi_agl_vs_hellinger": agreement_primary["nmi"],
                "optimal_aligned_agreement_pct": agreement_primary["optimal_aligned_agreement_pct"],
                "silhouette_agl_1d_raw": sil_agl,
                "silhouette_sqrt_agl_1d": sil_sqrt_agl,
                "silhouette_hellinger_5d": sil_hellinger,
            },
        }
        (paths["run"] / "run_metadata.json").write_text(
            json.dumps(run_metadata, indent=2), encoding="utf-8"
        )

        logger.info("Experiment 01 completed successfully. Outputs saved in: %s", paths["run"])

    except Exception as exc:
        logger.exception("Experiment 01 failed due to error: %s", exc)
        raise


if __name__ == "__main__":
    main()