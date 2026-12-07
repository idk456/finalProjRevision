#!/usr/bin/env python3
"""
Experiment 03: Hellinger K=2 Versus Continuous and One-Dimensional Descriptive Baselines

Research Question:
Does Hellinger K-Means K=2 provide a more useful two-group descriptive summary of
five-band school proficiency compositions than simpler one-dimensional groupings
or a continuous proficiency description?

Scope & Framing Guardrails:
- Evaluates comparative descriptive compression and whether a one-dimensional
  or continuous summary is sufficient.
- Does NOT treat the K=2 partition as proof of two naturally distinct or latent
  school populations.
- Does NOT use assignments from outputs/crla_clustering_results/gbm_adjusted/.
- Keeps in-sample full-cohort descriptive metrics strictly separate from
  out-of-sample repeated stratified cross-validation metrics.
- Does NOT treat repeated CV folds as independent observations for p-values or
  classical statistical significance tests.
"""

from __future__ import annotations

import argparse
from datetime import datetime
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
from scipy.spatial.distance import cdist
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer


BAND_COUNT_COLS: list[str] = [
    "school_low_emerging_total",
    "school_high_emerging_total",
    "school_developing_total",
    "school_transitioning_total",
    "school_at_grade_level_total",
]

BAND_LABELS: list[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

BAND_SHORT_NAMES: list[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

DENOMINATOR_COL: str = "n_test_takers"
PHASE03_REFERENCE_AGL_THRESHOLD: float = 0.1081081081081081
EXPECTED_MIN_REGIONS: int = 5
SIZE_BALANCE_TOLERANCE: float = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 03: Evaluate Hellinger K=2 descriptive compression "
            "against 1D threshold baselines and a continuous AGL spline summary."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/CRLA_2025_2026.csv"),
        help="Path to raw school-level CRLA 2025-2026 CSV.",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        required=True,
        help="Path to authoritative Hellinger K=2 school assignment CSV.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/descriptive_utility/03_continuous_baseline_comparison"),
        help="Root directory for timestamped experiment outputs.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in the raw dataset.",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default="school_id",
        help="School identifier column name in the authoritative assignment CSV.",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        required=True,
        help="Cluster assignment column name in the authoritative assignment CSV.",
    )
    parser.add_argument(
        "--region-col",
        type=str,
        default="region",
        help="Region column name in the raw dataset for stratified CV.",
    )
    parser.add_argument(
        "--min-school-size",
        type=int,
        default=12,
        help="Minimum n_test_takers threshold for the analytical cohort (default: 12).",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=5,
        help="Number of repeated stratified CV runs (default: 5).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def setup_run_directory(output_root: Path) -> tuple[Path, Path, Path, logging.Logger]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")

    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=False)
    figures_dir.mkdir(parents=True, exist_ok=False)

    log_path = run_dir / "run.log"
    logger = logging.getLogger("experiment_03")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return run_dir, tables_dir, figures_dir, logger


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_column_case_insensitive(df: pd.DataFrame, target: str) -> str:
    if target in df.columns:
        return target
    lower_map = {col.lower(): col for col in df.columns}
    if target.lower() in lower_map:
        return lower_map[target.lower()]
    raise KeyError(
        f"Column '{target}' not found. Available columns: {list(df.columns)}"
    )


def normalize_id_series(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    # Handle float-formatted integer IDs such as '100001.0' cleanly
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def load_and_validate_data(
    args: argparse.Namespace, logger: logging.Logger
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Guardrail against using legacy GBM-adjusted outputs
    normalized_assign_path = str(args.assignments).replace("\\", "/").lower()
    if "gbm_adjusted" in normalized_assign_path:
        raise ValueError(
            "Forbidden assignment source detected ('gbm_adjusted'). "
            "Supply the authoritative non-GBM Hellinger K=2 assignment CSV."
        )

    if not args.input.exists():
        raise FileNotFoundError(f"Raw input dataset not found: {args.input}")
    if not args.assignments.exists():
        raise FileNotFoundError(f"Assignment CSV not found: {args.assignments}")

    raw_df = pd.read_csv(args.input)
    assign_df = pd.read_csv(args.assignments)
    logger.info(
        "Loaded raw dataset (%d rows) and assignments (%d rows).",
        len(raw_df),
        len(assign_df),
    )

    school_id_col = resolve_column_case_insensitive(raw_df, args.school_id_col)
    assign_id_col = resolve_column_case_insensitive(assign_df, args.assignment_id_col)
    cluster_col = resolve_column_case_insensitive(assign_df, args.cluster_col)
    region_col = resolve_column_case_insensitive(raw_df, args.region_col)
    denom_col = resolve_column_case_insensitive(raw_df, DENOMINATOR_COL)
    band_cols = [resolve_column_case_insensitive(raw_df, c) for c in BAND_COUNT_COLS]

    raw_df = raw_df.copy()
    raw_df["_std_school_id"] = normalize_id_series(raw_df[school_id_col])
    if raw_df["_std_school_id"].duplicated().any():
        dup_count = int(raw_df["_std_school_id"].duplicated().sum())
        raise ValueError(
            f"Raw dataset contains {dup_count} duplicate school IDs in '{school_id_col}'."
        )

    # Filter analytical cohort: n_test_takers >= min_school_size
    cohort_df = raw_df.loc[raw_df[denom_col] >= args.min_school_size].copy()
    logger.info(
        "Filtered to analytical cohort (n_test_takers >= %d): %d schools (from %d raw).",
        args.min_school_size,
        len(cohort_df),
        len(raw_df),
    )

    # Validate counts and compute proportions & Hellinger coordinates
    counts = cohort_df[band_cols].to_numpy(dtype=np.float64)
    denom = cohort_df[denom_col].to_numpy(dtype=np.float64)
    if np.isnan(counts).any() or np.isnan(denom).any():
        raise ValueError("Missing values detected in proficiency counts or n_test_takers.")
    if (counts < 0).any() or (denom <= 0).any():
        raise ValueError("Negative proficiency counts or non-positive n_test_takers detected.")

    count_sum = counts.sum(axis=1)
    max_abs_diff = float(np.max(np.abs(count_sum - denom)))
    if max_abs_diff > 1e-6:
        logger.warning(
            "Max absolute difference between sum of 5 band counts and n_test_takers is %.6f.",
            max_abs_diff,
        )

    props = counts / denom[:, None]
    if np.any(props < -1e-12) or np.any(props > 1.0 + 1e-12):
        raise ValueError("Computed proficiency proportions fall outside [0, 1].")
    props = np.clip(props, 0.0, 1.0)
    hellinger = np.sqrt(props)

    for idx, short_name in enumerate(BAND_SHORT_NAMES):
        cohort_df[f"p_{short_name}"] = props[:, idx]
        cohort_df[f"h_{short_name}"] = hellinger[:, idx]

    # Scalar one-dimensional summaries
    cohort_df["agl_prop"] = props[:, 4]
    # Equal-spaced ordinal summary (explicitly documented assumption, not an official DepEd index)
    ordinal_weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    cohort_df["ordinal_score"] = props @ ordinal_weights

    # Merge authoritative Hellinger K=2 assignments
    assign_sub = assign_df[[assign_id_col, cluster_col]].copy()
    assign_sub["_std_school_id"] = normalize_id_series(assign_sub[assign_id_col])
    if assign_sub["_std_school_id"].duplicated().any():
        raise ValueError("Authoritative assignment file contains duplicate school IDs.")

    merged = cohort_df.merge(
        assign_sub[["_std_school_id", cluster_col]],
        on="_std_school_id",
        how="inner",
    )
    if len(merged) != len(cohort_df) or len(merged) != len(assign_sub):
        raise ValueError(
            f"School ID alignment mismatch: filtered cohort={len(cohort_df)}, "
            f"assignments={len(assign_sub)}, inner_merge={len(merged)}."
        )

    unique_raw_labels = sorted(merged[cluster_col].dropna().unique().tolist())
    if len(unique_raw_labels) != 2:
        raise ValueError(
            f"Expected exactly 2 clusters in authoritative assignments, found {unique_raw_labels}."
        )

    # Orient labels consistently: Group 1 = lower mean AGL, Group 2 = higher mean AGL
    mean_agl_by_label = {
        lbl: float(merged.loc[merged[cluster_col] == lbl, "agl_prop"].mean())
        for lbl in unique_raw_labels
    }
    ordered_labels = sorted(unique_raw_labels, key=lambda lbl: mean_agl_by_label[lbl])
    label_map = {ordered_labels[0]: 1, ordered_labels[1]: 2}
    merged["auth_hellinger_group"] = merged[cluster_col].map(label_map).astype(int)

    # Validate region column for safe stratified CV
    merged["_region_clean"] = merged[region_col].astype(str).str.strip()
    if merged["_region_clean"].isna().any() or (merged["_region_clean"] == "").any():
        raise ValueError(
            "Missing or empty region labels detected; cannot safely stratify by region."
        )

    region_counts = merged["_region_clean"].value_counts().to_dict()
    if len(region_counts) < EXPECTED_MIN_REGIONS:
        raise ValueError(
            f"Region stratification unsafe: found {len(region_counts)} regions "
            f"({list(region_counts.keys())}), fewer than the {EXPECTED_MIN_REGIONS} expected regions."
        )
    small_regions = {r: c for r, c in region_counts.items() if c < args.n_folds}
    if small_regions:
        raise ValueError(
            f"Region stratification unsafe: regions {small_regions} have fewer schools "
            f"than n_folds={args.n_folds}."
        )

    n_g1 = int((merged["auth_hellinger_group"] == 1).sum())
    n_g2 = int((merged["auth_hellinger_group"] == 2).sum())
    logger.info(
        "Validated cohort: N=%d schools | Auth Cluster 1 (Lower AGL)=%d (%.2f%%), "
        "Cluster 2 (Higher AGL)=%d (%.2f%%) | Regions=%s",
        len(merged),
        n_g1,
        100.0 * n_g1 / len(merged),
        n_g2,
        100.0 * n_g2 / len(merged),
        region_counts,
    )

    meta = {
        "n_schools": int(len(merged)),
        "auth_label_mapping": {str(k): int(v) for k, v in label_map.items()},
        "auth_mean_agl_by_raw_label": {str(k): v for k, v in mean_agl_by_label.items()},
        "auth_group_1_count": n_g1,
        "auth_group_2_count": n_g2,
        "auth_group_1_proportion": float(n_g1 / len(merged)),
        "region_counts": {str(k): int(v) for k, v in region_counts.items()},
        "max_band_sum_vs_denom_abs_diff": max_abs_diff,
    }
    return merged, meta


def compute_hellinger_dispersion(
    H: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """
    Compute TSS, WSS, and R^2_H = 1 - WSS / TSS in five-band Hellinger space.
    Labels are expected to be {1, 2}.
    """
    n = H.shape[0]
    grand_mean = H.mean(axis=0)
    tss = float(np.sum((H - grand_mean) ** 2))

    wss = 0.0
    for g in (1, 2):
        mask = labels == g
        if np.any(mask):
            H_g = H[mask]
            mean_g = H_g.mean(axis=0)
            wss += float(np.sum((H_g - mean_g) ** 2))

    r2_h = float(1.0 - (wss / tss)) if tss > 0.0 else float("nan")
    mse_h = float(wss / n)
    return {
        "n": int(n),
        "tss": tss,
        "wss": wss,
        "r2_h": r2_h,
        "mse_h": mse_h,
    }


def compute_wasserstein_1_dispersion(
    P: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """
    Secondary ordinal-aware evaluation using 1D Wasserstein-1 distance across
    the five ordered proficiency bands (assuming unit spacing between adjacent bands):
        W_1(p, q) = sum_{k=1}^4 |F_p(k) - F_q(k)|
    Reports:
    - Mean within-group W_1 distance to each group's mean proficiency profile.
    - Mean within-group W_1 distance to each group's W_1 barycenter (coordinate-wise
      median of cumulative distribution functions F_p(k), k=1..4).
    """
    n = P.shape[0]
    cdf_schools = np.cumsum(P, axis=1)[:, :4]  # shape (n, 4)

    total_w1_to_mean = 0.0
    total_w1_to_barycenter = 0.0
    group_w1_mean_dict: dict[int, float] = {}
    group_w1_bary_dict: dict[int, float] = {}

    for g in (1, 2):
        mask = labels == g
        n_g = int(np.sum(mask))
        if n_g == 0:
            group_w1_mean_dict[g] = float("nan")
            group_w1_bary_dict[g] = float("nan")
            continue

        cdf_g = cdf_schools[mask]
        mean_cdf_g = np.mean(cdf_g, axis=0)
        bary_cdf_g = np.median(cdf_g, axis=0)

        w1_mean_g = np.sum(np.abs(cdf_g - mean_cdf_g[None, :]), axis=1)
        w1_bary_g = np.sum(np.abs(cdf_g - bary_cdf_g[None, :]), axis=1)

        total_w1_to_mean += float(np.sum(w1_mean_g))
        total_w1_to_barycenter += float(np.sum(w1_bary_g))
        group_w1_mean_dict[g] = float(np.mean(w1_mean_g))
        group_w1_bary_dict[g] = float(np.mean(w1_bary_g))

    return {
        "mean_within_w1_to_group_mean": float(total_w1_to_mean / n),
        "mean_within_w1_to_w1_barycenter": float(total_w1_to_barycenter / n),
        "group1_w1_to_mean": group_w1_mean_dict[1],
        "group2_w1_to_mean": group_w1_mean_dict[2],
        "group1_w1_to_barycenter": group_w1_bary_dict[1],
        "group2_w1_to_barycenter": group_w1_bary_dict[2],
    }


def select_tie_preserving_threshold(
    scores_train: np.ndarray,
    H_train: np.ndarray,
    target_lower_prop: float,
    tol: float = SIZE_BALANCE_TOLERANCE,
) -> dict[str, Any]:
    """
    Fair threshold selection rule (training data only):
    1. Consider midpoint thresholds tau_k = 0.5 * (u_k + u_{k+1}) between consecutive
       sorted unique scalar scores u_1 < u_2 < ... < u_m. Assigning scores <= tau_k
       to Group 1 guarantees zero arbitrary splitting of tied scalar values.
    2. Identify feasible thresholds whose resulting lower-group proportion pi_k lies
       within |pi_k - target_lower_prop| <= tol. If no threshold satisfies tol due
       to large discrete ties, fall back to the nearest achievable proportion(s).
    3. Among feasible thresholds, select the one that minimizes training within-group
       Hellinger-space sum of squares (WSS_train).
    4. Disclose any ties at the boundary values u_k and u_{k+1}.
    """
    unique_vals, counts = np.unique(scores_train, return_counts=True)
    if len(unique_vals) < 2:
        raise ValueError("Cannot select a binary threshold from fewer than 2 unique scores.")

    n_train = len(scores_train)
    cum_counts = np.cumsum(counts)[:-1]  # Lower-group size for each midpoint split
    midpoints = 0.5 * (unique_vals[:-1] + unique_vals[1:])
    lower_props = cum_counts / float(n_train)
    prop_diffs = np.abs(lower_props - target_lower_prop)

    feasible_mask = prop_diffs <= tol
    used_fallback = False
    if not np.any(feasible_mask):
        used_fallback = True
        min_diff = float(np.min(prop_diffs))
        feasible_mask = np.isclose(prop_diffs, min_diff, atol=1e-12)

    candidate_indices = np.where(feasible_mask)[0]

    # Sort training Hellinger rows by scalar score for O(1) prefix-sum WSS evaluation
    order = np.argsort(scores_train, kind="mergesort")
    H_sorted = H_train[order]
    prefix_sum = np.vstack([np.zeros((1, H_train.shape[1])), np.cumsum(H_sorted, axis=0)])
    prefix_sq_norm = np.concatenate([[0.0], np.cumsum(np.sum(H_sorted ** 2, axis=1))])
    total_sq_norm = prefix_sq_norm[-1]
    total_sum = prefix_sum[-1]

    best_idx = -1
    best_wss = float("inf")
    for idx in candidate_indices:
        k_n = int(cum_counts[idx])
        n1 = k_n
        n2 = n_train - k_n
        if n1 == 0 or n2 == 0:
            continue
        sum1 = prefix_sum[n1]
        sum2 = total_sum - sum1
        wss1 = prefix_sq_norm[n1] - float(np.dot(sum1, sum1)) / n1
        wss2 = (total_sq_norm - prefix_sq_norm[n1]) - float(np.dot(sum2, sum2)) / n2
        wss = wss1 + wss2
        if wss < best_wss - 1e-12 or (
            np.isclose(wss, best_wss, atol=1e-12)
            and prop_diffs[idx] < prop_diffs[best_idx]
        ):
            best_wss = wss
            best_idx = int(idx)

    if best_idx < 0:
        raise RuntimeError("Failed to identify a non-degenerate binary threshold.")

    chosen_tau = float(midpoints[best_idx])
    lower_boundary_val = float(unique_vals[best_idx])
    upper_boundary_val = float(unique_vals[best_idx + 1])
    lower_boundary_tie_count = int(counts[best_idx])
    upper_boundary_tie_count = int(counts[best_idx + 1])
    achieved_n1 = int(cum_counts[best_idx])
    achieved_n2 = int(n_train - achieved_n1)

    return {
        "threshold": chosen_tau,
        "target_lower_prop": float(target_lower_prop),
        "achieved_lower_prop": float(achieved_n1 / n_train),
        "abs_prop_deviation": float(abs((achieved_n1 / n_train) - target_lower_prop)),
        "used_nearest_feasible_fallback": bool(used_fallback),
        "train_n1": achieved_n1,
        "train_n2": achieved_n2,
        "train_wss": float(best_wss),
        "lower_boundary_value": lower_boundary_val,
        "upper_boundary_value": upper_boundary_val,
        "lower_boundary_tie_count": lower_boundary_tie_count,
        "upper_boundary_tie_count": upper_boundary_tie_count,
        "unresolved_boundary_ties": int(
            (lower_boundary_tie_count > 1) or (upper_boundary_tie_count > 1)
        ),
    }


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Assign scores <= threshold to Group 1 (lower) and scores > threshold to Group 2 (higher)."""
    return np.where(scores <= threshold, 1, 2).astype(int)


def fit_hellinger_kmeans(
    H_train: np.ndarray, random_state: int, n_init: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit K-Means (k=2) on training Hellinger coordinates and orient centroids so
    Centroid 1 corresponds to the lower-AGL group and Centroid 2 to the higher-AGL group.
    """
    km = KMeans(
        n_clusters=2,
        init="k-means++",
        n_init=n_init,
        max_iter=500,
        tol=1e-7,
        random_state=random_state,
    )
    raw_labels = km.fit_predict(H_train)
    centers = km.cluster_centers_

    # Band index 4 is At Grade Level; h_4^2 = p_AGL
    agl_c0 = float(centers[0, 4] ** 2)
    agl_c1 = float(centers[1, 4] ** 2)
    if agl_c0 <= agl_c1:
        ordered_centers = centers.copy()
        ordered_labels = np.where(raw_labels == 0, 1, 2).astype(int)
    else:
        ordered_centers = centers[::-1].copy()
        ordered_labels = np.where(raw_labels == 1, 1, 2).astype(int)

    return ordered_centers, ordered_labels


def assign_nearest_hellinger_centroid(
    H: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    """Assign schools to their nearest training centroid in Euclidean Hellinger space."""
    dists = cdist(H, centroids, metric="euclidean")
    return (np.argmin(dists, axis=1) + 1).astype(int)


def fit_pc1_model(
    H_train: np.ndarray, agl_train: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit 1-component PCA on training Hellinger coordinates and orient PC1 sign so
    its Pearson correlation with training AGL is positive.
    """
    pca = PCA(n_components=1, random_state=random_state)
    pc1_scores = pca.fit_transform(H_train).ravel()
    mean_vec = pca.mean_.copy()
    comp_vec = pca.components_[0].copy()

    corr = float(np.corrcoef(pc1_scores, agl_train)[0, 1])
    sign = 1.0
    if corr < 0.0:
        sign = -1.0
        comp_vec = -comp_vec
        corr = -corr

    return mean_vec, comp_vec, corr


def project_pc1(H: np.ndarray, mean_vec: np.ndarray, comp_vec: np.ndarray) -> np.ndarray:
    return (H - mean_vec[None, :]) @ comp_vec


def fit_and_eval_continuous_agl_spline(
    agl_train: np.ndarray,
    H_train: np.ndarray,
    agl_test: np.ndarray,
    H_test: np.ndarray,
    n_knots: int = 5,
    degree: int = 3,
    alpha: float = 1e-3,
) -> tuple[dict[str, float], np.ndarray]:
    """
    Continuous regression summary (NOT a clustering method):
    Smooth cubic B-spline basis on continuous AGL proportion predicting the five
    Hellinger-transformed proficiency coordinates via Ridge regression.
    """
    model = Pipeline(
        [
            (
                "spline",
                SplineTransformer(
                    n_knots=n_knots,
                    degree=degree,
                    knots="quantile",
                    include_bias=False,
                ),
            ),
            ("ridge", Ridge(alpha=alpha, fit_intercept=True)),
        ]
    )
    model.fit(agl_train[:, None], H_train)
    H_pred_train = model.predict(agl_train[:, None])
    H_pred_test = model.predict(agl_test[:, None])

    grand_mean_test = H_test.mean(axis=0)
    tss_test = float(np.sum((H_test - grand_mean_test) ** 2))
    sse_test = float(np.sum((H_test - H_pred_test) ** 2))
    mse_test = float(sse_test / len(H_test))
    rmse_test = float(np.sqrt(mse_test))
    r2_h_test = float(1.0 - (sse_test / tss_test)) if tss_test > 0.0 else float("nan")

    grand_mean_train = H_train.mean(axis=0)
    tss_train = float(np.sum((H_train - grand_mean_train) ** 2))
    sse_train = float(np.sum((H_train - H_pred_train) ** 2))
    r2_h_train = float(1.0 - (sse_train / tss_train)) if tss_train > 0.0 else float("nan")

    # Also compute W1 error if predicted Hellinger vectors are renormalized to valid simplex
    P_pred_raw = np.clip(H_pred_test, 0.0, None) ** 2
    row_sums = P_pred_raw.sum(axis=1, keepdims=True)
    P_pred_norm = np.where(row_sums > 0, P_pred_raw / row_sums, 0.2)
    P_true_test = H_test ** 2
    cdf_true = np.cumsum(P_true_test, axis=1)[:, :4]
    cdf_pred = np.cumsum(P_pred_norm, axis=1)[:, :4]
    mean_w1_test = float(np.mean(np.sum(np.abs(cdf_true - cdf_pred), axis=1)))

    metrics = {
        "n_knots": int(n_knots),
        "degree": int(degree),
        "ridge_alpha": float(alpha),
        "train_r2_h": r2_h_train,
        "test_tss": tss_test,
        "test_sse_h": sse_test,
        "test_mse_h": mse_test,
        "test_rmse_h": rmse_test,
        "test_r2_h": r2_h_test,
        "test_mean_w1_renorm": mean_w1_test,
    }
    return metrics, H_pred_test


def run_full_cohort_descriptive_comparison(
    df: pd.DataFrame,
    tables_dir: Path,
    random_seed: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    In-sample descriptive comparison using authoritative Hellinger K=2 assignments
    on the full analytical cohort (kept strictly separate from CV results).
    """
    H_all = df[[f"h_{s}" for s in BAND_SHORT_NAMES]].to_numpy(dtype=np.float64)
    P_all = df[[f"p_{s}" for s in BAND_SHORT_NAMES]].to_numpy(dtype=np.float64)
    agl_all = df["agl_prop"].to_numpy(dtype=np.float64)
    ord_all = df["ordinal_score"].to_numpy(dtype=np.float64)
    auth_labels = df["auth_hellinger_group"].to_numpy(dtype=int)

    target_lower_prop = float(np.mean(auth_labels == 1))

    agl_thresh_info = select_tie_preserving_threshold(agl_all, H_all, target_lower_prop)
    agl_labels = apply_threshold(agl_all, agl_thresh_info["threshold"])

    ord_thresh_info = select_tie_preserving_threshold(ord_all, H_all, target_lower_prop)
    ord_labels = apply_threshold(ord_all, ord_thresh_info["threshold"])

    pc1_mean, pc1_comp, pc1_corr = fit_pc1_model(H_all, agl_all, random_seed)
    pc1_scores = project_pc1(H_all, pc1_mean, pc1_comp)
    pc1_thresh_info = select_tie_preserving_threshold(pc1_scores, H_all, target_lower_prop)
    pc1_labels = apply_threshold(pc1_scores, pc1_thresh_info["threshold"])

    # Diagnostic check for Phase 03 reference threshold (0.1081081081081081)
    phase03_le_labels = np.where(agl_all <= PHASE03_REFERENCE_AGL_THRESHOLD, 1, 2)
    phase03_lt_labels = np.where(agl_all < PHASE03_REFERENCE_AGL_THRESHOLD, 1, 2)

    methods = [
        (
            "hellinger_k2_authoritative",
            "Authoritative Hellinger K=2",
            auth_labels,
            None,
            "Authoritative partition from supplied assignment CSV",
        ),
        (
            "agl_threshold_matched",
            "AGL Threshold (Tie-Preserving Size-Matched)",
            agl_labels,
            agl_thresh_info["threshold"],
            f"Midpoint threshold={agl_thresh_info['threshold']:.8f}; "
            f"boundary_ties={agl_thresh_info['unresolved_boundary_ties']}",
        ),
        (
            "ordinal_threshold_matched",
            "Ordinal-Score Threshold (Equal-Spaced Assumption)",
            ord_labels,
            ord_thresh_info["threshold"],
            f"Midpoint threshold={ord_thresh_info['threshold']:.8f}; "
            f"boundary_ties={ord_thresh_info['unresolved_boundary_ties']}",
        ),
        (
            "pc1_threshold_matched",
            "PC1 Threshold (Hellinger Projection Baseline)",
            pc1_labels,
            pc1_thresh_info["threshold"],
            f"Midpoint threshold={pc1_thresh_info['threshold']:.8f}; "
            f"corr_with_agl={pc1_corr:.4f}",
        ),
        (
            "agl_phase03_ref_le",
            "AGL Phase 03 Reference (<= 0.10810811, Reconstructed)",
            phase03_le_labels,
            PHASE03_REFERENCE_AGL_THRESHOLD,
            "Reconstructed <= rule; exact Phase 03 threshold code not supplied",
        ),
        (
            "agl_phase03_ref_lt",
            "AGL Phase 03 Reference (< 0.10810811, Reconstructed)",
            phase03_lt_labels,
            PHASE03_REFERENCE_AGL_THRESHOLD,
            "Reconstructed < rule; exact Phase 03 threshold code not supplied",
        ),
    ]

    auth_disp = compute_hellinger_dispersion(H_all, auth_labels)
    auth_r2 = auth_disp["r2_h"]

    partition_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []

    for method_key, method_label, labels, thresh_val, notes in methods:
        disp = compute_hellinger_dispersion(H_all, labels)
        w1 = compute_wasserstein_1_dispersion(P_all, labels)
        sil = float(silhouette_score(H_all, labels, metric="euclidean"))
        n1 = int(np.sum(labels == 1))
        n2 = int(np.sum(labels == 2))
        agree = int(np.sum(labels == auth_labels))
        discord = int(np.sum(labels != auth_labels))

        partition_rows.append(
            {
                "evaluation_scope": "in_sample_full_cohort",
                "method_key": method_key,
                "method_label": method_label,
                "n_schools": len(df),
                "group_1_count": n1,
                "group_2_count": n2,
                "group_1_proportion": float(n1 / len(df)),
                "threshold_value": thresh_val if thresh_val is not None else np.nan,
                "total_hellinger_tss": disp["tss"],
                "within_hellinger_wss": disp["wss"],
                "mean_within_hellinger_mse": disp["mse_h"],
                "explained_hellinger_r2_h": disp["r2_h"],
                "delta_r2_h_vs_hellinger_k2": float(auth_r2 - disp["r2_h"]),
                "mean_silhouette_hellinger": sil,
                "mean_within_w1_to_group_mean": w1["mean_within_w1_to_group_mean"],
                "mean_within_w1_to_w1_barycenter": w1["mean_within_w1_to_w1_barycenter"],
                "agreement_count_with_auth_k2": agree,
                "discordant_count_with_auth_k2": discord,
                "agreement_pct_with_auth_k2": float(100.0 * agree / len(df)),
                "notes": notes,
            }
        )

        # Profile rows for primary grouping methods
        if method_key in {
            "hellinger_k2_authoritative",
            "agl_threshold_matched",
            "ordinal_threshold_matched",
            "pc1_threshold_matched",
        }:
            for g in (1, 2):
                mask = labels == g
                P_g = P_all[mask]
                H_g = H_all[mask]
                mean_h_g = H_g.mean(axis=0)
                within_disp_g = float(np.mean(np.sum((H_g - mean_h_g[None, :]) ** 2, axis=1)))
                row = {
                    "evaluation_scope": "in_sample_full_cohort",
                    "method_key": method_key,
                    "method_label": method_label,
                    "group_id": g,
                    "group_description": (
                        "Group 1 (Lower-Proficiency Composition)"
                        if g == 1
                        else "Group 2 (Higher-Proficiency Composition)"
                    ),
                    "n_schools": int(np.sum(mask)),
                    "proportion_of_cohort": float(np.mean(mask)),
                    "mean_within_group_hellinger_sq_dist": within_disp_g,
                    "mean_ordinal_score": float(np.mean(ord_all[mask])),
                }
                for b_idx, b_short in enumerate(BAND_SHORT_NAMES):
                    row[f"mean_prop_{b_short}"] = float(np.mean(P_g[:, b_idx]))
                    row[f"sd_prop_{b_short}"] = float(np.std(P_g[:, b_idx], ddof=1))
                    row[f"mean_hellinger_{b_short}"] = float(mean_h_g[b_idx])
                profile_rows.append(row)

    partition_df = pd.DataFrame(partition_rows)
    profile_df = pd.DataFrame(profile_rows)

    partition_df.to_csv(tables_dir / "full_cohort_partition_metrics.csv", index=False)
    profile_df.to_csv(tables_dir / "full_cohort_profile_comparison.csv", index=False)

    logger.info(
        "Full-cohort descriptive comparison complete. Auth Hellinger K=2 R^2_H = %.4f (Silhouette = %.4f).",
        auth_r2,
        partition_df.loc[0, "mean_silhouette_hellinger"],
    )

    summary_info = {
        "auth_hellinger_r2_h": auth_r2,
        "auth_silhouette": float(partition_df.loc[0, "mean_silhouette_hellinger"]),
        "agl_matched_threshold": agl_thresh_info,
        "ordinal_matched_threshold": ord_thresh_info,
        "pc1_matched_threshold": pc1_thresh_info,
        "phase03_reference_reconstructed_le": {
            "threshold": PHASE03_REFERENCE_AGL_THRESHOLD,
            "group_1_count": int(np.sum(phase03_le_labels == 1)),
            "group_2_count": int(np.sum(phase03_le_labels == 2)),
            "agreements": int(np.sum(phase03_le_labels == auth_labels)),
            "discordant": int(np.sum(phase03_le_labels != auth_labels)),
        },
        "phase03_reference_reconstructed_lt": {
            "threshold": PHASE03_REFERENCE_AGL_THRESHOLD,
            "group_1_count": int(np.sum(phase03_lt_labels == 1)),
            "group_2_count": int(np.sum(phase03_lt_labels == 2)),
            "agreements": int(np.sum(phase03_lt_labels == auth_labels)),
            "discordant": int(np.sum(phase03_lt_labels != auth_labels)),
        },
    }
    return partition_df, profile_df, summary_info


def run_repeated_stratified_cv(
    df: pd.DataFrame,
    args: argparse.Namespace,
    tables_dir: Path,
    logger: logging.Logger,
) -> dict[str, pd.DataFrame]:
    """
    Out-of-sample repeated stratified cross-validation across schools.
    All grouping centroids, PCA projections, thresholds, and spline regressions
    are fitted strictly on training folds and evaluated on held-out folds.
    """
    H_all = df[[f"h_{s}" for s in BAND_SHORT_NAMES]].to_numpy(dtype=np.float64)
    P_all = df[[f"p_{s}" for s in BAND_SHORT_NAMES]].to_numpy(dtype=np.float64)
    agl_all = df["agl_prop"].to_numpy(dtype=np.float64)
    ord_all = df["ordinal_score"].to_numpy(dtype=np.float64)
    regions = df["_region_clean"].to_numpy()

    rskf = RepeatedStratifiedKFold(
        n_splits=args.n_folds,
        n_repeats=args.n_repeats,
        random_state=args.random_seed,
    )

    fold_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    w1_rows: list[dict[str, Any]] = []
    spline_rows: list[dict[str, Any]] = []

    grouping_method_names = {
        "hellinger_k2": "Hellinger K=2 (Refitted per Fold)",
        "agl_threshold": "AGL Threshold (Size-Matched)",
        "ordinal_threshold": "Ordinal-Score Threshold (Equal-Spaced Assumption)",
        "pc1_threshold": "PC1 Threshold (Hellinger Projection)",
    }

    for split_idx, (train_idx, test_idx) in enumerate(rskf.split(H_all, regions)):
        repeat_id = (split_idx // args.n_folds) + 1
        fold_id = (split_idx % args.n_folds) + 1
        fold_seed = int(args.random_seed + repeat_id * 1000 + fold_id)

        H_train, H_test = H_all[train_idx], H_all[test_idx]
        P_test = P_all[test_idx]
        agl_train, agl_test = agl_all[train_idx], agl_all[test_idx]
        ord_train, ord_test = ord_all[train_idx], ord_all[test_idx]

        # Verify region representation in test fold
        test_regions = pd.Series(regions[test_idx]).value_counts()
        if len(test_regions) < EXPECTED_MIN_REGIONS:
            raise RuntimeError(
                f"Fold (repeat={repeat_id}, fold={fold_id}) missing expected regions: "
                f"{test_regions.to_dict()}"
            )

        # 1. Fit Hellinger K=2 on training schools only
        km_centroids, km_train_labels = fit_hellinger_kmeans(
            H_train, random_state=fold_seed, n_init=50
        )
        km_test_labels = assign_nearest_hellinger_centroid(H_test, km_centroids)
        target_train_lower_prop = float(np.mean(km_train_labels == 1))

        # 2. Fit AGL threshold on training schools only
        agl_thresh = select_tie_preserving_threshold(
            agl_train, H_train, target_lower_prop=target_train_lower_prop
        )
        agl_test_labels = apply_threshold(agl_test, agl_thresh["threshold"])

        # 3. Fit Ordinal-score threshold on training schools only
        ord_thresh = select_tie_preserving_threshold(
            ord_train, H_train, target_lower_prop=target_train_lower_prop
        )
        ord_test_labels = apply_threshold(ord_test, ord_thresh["threshold"])

        # 4. Fit PC1 projection + threshold on training schools only
        pc1_mean, pc1_comp, pc1_corr = fit_pc1_model(
            H_train, agl_train, random_state=fold_seed
        )
        pc1_train_scores = project_pc1(H_train, pc1_mean, pc1_comp)
        pc1_test_scores = project_pc1(H_test, pc1_mean, pc1_comp)
        pc1_thresh = select_tie_preserving_threshold(
            pc1_train_scores, H_train, target_lower_prop=target_train_lower_prop
        )
        pc1_test_labels = apply_threshold(pc1_test_scores, pc1_thresh["threshold"])

        # 5. Fit Continuous AGL Spline Regression Summary on training schools only
        for n_knots in (4, 5, 7):
            sp_metrics, _ = fit_and_eval_continuous_agl_spline(
                agl_train=agl_train,
                H_train=H_train,
                agl_test=agl_test,
                H_test=H_test,
                n_knots=n_knots,
                degree=3,
                alpha=1e-3,
            )
            spline_rows.append(
                {
                    "repeat_id": repeat_id,
                    "fold_id": fold_id,
                    "split_index": split_idx + 1,
                    "fold_seed": fold_seed,
                    "model_type": "continuous_agl_cubic_spline_ridge",
                    "is_primary_spline": bool(n_knots == 5),
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    **sp_metrics,
                }
            )

        # Record learned centroids & thresholds for this fold
        param_rows.append(
            {
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "split_index": split_idx + 1,
                "fold_seed": fold_seed,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "train_hellinger_k2_n1": int(np.sum(km_train_labels == 1)),
                "train_hellinger_k2_n2": int(np.sum(km_train_labels == 2)),
                "train_target_lower_prop": target_train_lower_prop,
                "agl_threshold": agl_thresh["threshold"],
                "agl_train_lower_prop": agl_thresh["achieved_lower_prop"],
                "agl_unresolved_ties": agl_thresh["unresolved_boundary_ties"],
                "ordinal_threshold": ord_thresh["threshold"],
                "ordinal_train_lower_prop": ord_thresh["achieved_lower_prop"],
                "ordinal_unresolved_ties": ord_thresh["unresolved_boundary_ties"],
                "pc1_threshold": pc1_thresh["threshold"],
                "pc1_train_lower_prop": pc1_thresh["achieved_lower_prop"],
                "pc1_corr_with_agl": pc1_corr,
                **{
                    f"centroid1_h_{BAND_SHORT_NAMES[j]}": float(km_centroids[0, j])
                    for j in range(5)
                },
                **{
                    f"centroid2_h_{BAND_SHORT_NAMES[j]}": float(km_centroids[1, j])
                    for j in range(5)
                },
                **{
                    f"pc1_loading_{BAND_SHORT_NAMES[j]}": float(pc1_comp[j])
                    for j in range(5)
                },
            }
        )

        # Evaluate each two-group partition on held-out schools
        fold_label_map = {
            "hellinger_k2": (km_test_labels, np.nan),
            "agl_threshold": (agl_test_labels, agl_thresh["threshold"]),
            "ordinal_threshold": (ord_test_labels, ord_thresh["threshold"]),
            "pc1_threshold": (pc1_test_labels, pc1_thresh["threshold"]),
        }

        for m_key, (test_labels, learned_thresh) in fold_label_map.items():
            disp = compute_hellinger_dispersion(H_test, test_labels)
            w1 = compute_wasserstein_1_dispersion(P_test, test_labels)
            n1_test = int(np.sum(test_labels == 1))
            n2_test = int(np.sum(test_labels == 2))

            fold_rows.append(
                {
                    "repeat_id": repeat_id,
                    "fold_id": fold_id,
                    "split_index": split_idx + 1,
                    "fold_seed": fold_seed,
                    "method_key": m_key,
                    "method_label": grouping_method_names[m_key],
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "test_group_1_count": n1_test,
                    "test_group_2_count": n2_test,
                    "test_group_1_proportion": float(n1_test / len(test_idx)),
                    "learned_threshold": learned_thresh,
                    "test_tss": disp["tss"],
                    "test_wss": disp["wss"],
                    "test_mse_h": disp["mse_h"],
                    "test_r2_h": disp["r2_h"],
                    "test_w1_to_group_mean": w1["mean_within_w1_to_group_mean"],
                    "test_w1_to_w1_barycenter": w1["mean_within_w1_to_w1_barycenter"],
                }
            )

            w1_rows.append(
                {
                    "repeat_id": repeat_id,
                    "fold_id": fold_id,
                    "split_index": split_idx + 1,
                    "method_key": m_key,
                    "method_label": grouping_method_names[m_key],
                    "n_test": len(test_idx),
                    "test_group_1_count": n1_test,
                    "test_group_2_count": n2_test,
                    **w1,
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    param_df = pd.DataFrame(param_rows)
    w1_df = pd.DataFrame(w1_rows)
    spline_df = pd.DataFrame(spline_rows)

    # Summary table across all repeated folds (plus continuous primary spline)
    summary_rows: list[dict[str, Any]] = []
    for m_key, m_label in grouping_method_names.items():
        sub = fold_df.loc[fold_df["method_key"] == m_key]
        # Repeat-level means to inspect stability across repeats
        rep_means = sub.groupby("repeat_id")["test_r2_h"].mean()
        summary_rows.append(
            {
                "method_key": m_key,
                "method_label": m_label,
                "model_family": "two_group_partition",
                "n_total_folds": len(sub),
                "mean_test_r2_h": float(sub["test_r2_h"].mean()),
                "sd_test_r2_h_across_folds": float(sub["test_r2_h"].std(ddof=1)),
                "min_test_r2_h": float(sub["test_r2_h"].min()),
                "max_test_r2_h": float(sub["test_r2_h"].max()),
                "sd_of_repeat_mean_r2_h": float(rep_means.std(ddof=1)),
                "mean_test_mse_h": float(sub["test_mse_h"].mean()),
                "sd_test_mse_h_across_folds": float(sub["test_mse_h"].std(ddof=1)),
                "mean_test_w1_to_group_mean": float(sub["test_w1_to_group_mean"].mean()),
                "sd_test_w1_to_group_mean": float(
                    sub["test_w1_to_group_mean"].std(ddof=1)
                ),
                "mean_test_w1_to_w1_barycenter": float(
                    sub["test_w1_to_w1_barycenter"].mean()
                ),
                "mean_test_group_1_count": float(sub["test_group_1_count"].mean()),
                "mean_test_group_2_count": float(sub["test_group_2_count"].mean()),
                "mean_test_group_1_prop": float(sub["test_group_1_proportion"].mean()),
                "sd_test_group_1_prop": float(
                    sub["test_group_1_proportion"].std(ddof=1)
                ),
            }
        )

    primary_spline = spline_df.loc[spline_df["is_primary_spline"]]
    rep_spline_means = primary_spline.groupby("repeat_id")["test_r2_h"].mean()
    summary_rows.append(
        {
            "method_key": "continuous_agl_spline_k5",
            "method_label": "Continuous AGL Cubic Spline (5 Knots, Regression Summary)",
            "model_family": "continuous_regression_summary",
            "n_total_folds": len(primary_spline),
            "mean_test_r2_h": float(primary_spline["test_r2_h"].mean()),
            "sd_test_r2_h_across_folds": float(
                primary_spline["test_r2_h"].std(ddof=1)
            ),
            "min_test_r2_h": float(primary_spline["test_r2_h"].min()),
            "max_test_r2_h": float(primary_spline["test_r2_h"].max()),
            "sd_of_repeat_mean_r2_h": float(rep_spline_means.std(ddof=1)),
            "mean_test_mse_h": float(primary_spline["test_mse_h"].mean()),
            "sd_test_mse_h_across_folds": float(
                primary_spline["test_mse_h"].std(ddof=1)
            ),
            "mean_test_w1_to_group_mean": np.nan,
            "sd_test_w1_to_group_mean": np.nan,
            "mean_test_w1_to_w1_barycenter": float(
                primary_spline["test_mean_w1_renorm"].mean()
            ),
            "mean_test_group_1_count": np.nan,
            "mean_test_group_2_count": np.nan,
            "mean_test_group_1_prop": np.nan,
            "sd_test_group_1_prop": np.nan,
        }
    )
    summary_df = pd.DataFrame(summary_rows)

    # Paired fold-level differences: Hellinger K=2 minus each alternative
    hk2_folds = fold_df.loc[fold_df["method_key"] == "hellinger_k2"].set_index(
        ["repeat_id", "fold_id"]
    )
    diff_rows: list[dict[str, Any]] = []
    for alt_key in ("agl_threshold", "ordinal_threshold", "pc1_threshold"):
        alt_folds = fold_df.loc[fold_df["method_key"] == alt_key].set_index(
            ["repeat_id", "fold_id"]
        )
        delta_r2 = hk2_folds["test_r2_h"] - alt_folds["test_r2_h"]
        delta_mse = hk2_folds["test_mse_h"] - alt_folds["test_mse_h"]
        delta_w1_mean = (
            hk2_folds["test_w1_to_group_mean"] - alt_folds["test_w1_to_group_mean"]
        )
        delta_w1_bary = (
            hk2_folds["test_w1_to_w1_barycenter"]
            - alt_folds["test_w1_to_w1_barycenter"]
        )
        diff_rows.append(
            {
                "comparison": f"hellinger_k2_minus_{alt_key}",
                "alternative_label": grouping_method_names[alt_key],
                "n_paired_folds": len(delta_r2),
                "mean_delta_r2_h": float(delta_r2.mean()),
                "sd_delta_r2_h_across_folds": float(delta_r2.std(ddof=1)),
                "min_delta_r2_h": float(delta_r2.min()),
                "max_delta_r2_h": float(delta_r2.max()),
                "folds_where_hellinger_k2_higher_r2": int((delta_r2 > 0).sum()),
                "mean_delta_mse_h": float(delta_mse.mean()),
                "mean_delta_w1_to_group_mean": float(delta_w1_mean.mean()),
                "sd_delta_w1_to_group_mean": float(delta_w1_mean.std(ddof=1)),
                "folds_where_hellinger_k2_lower_w1_mean": int((delta_w1_mean < 0).sum()),
                "mean_delta_w1_to_barycenter": float(delta_w1_bary.mean()),
                "folds_where_hellinger_k2_lower_w1_barycenter": int(
                    (delta_w1_bary < 0).sum()
                ),
                "note": "Positive delta_r2_h and negative delta_w1 favor Hellinger K=2. No p-values computed across dependent repeated folds.",
            }
        )

    sp_indexed = primary_spline.set_index(["repeat_id", "fold_id"])
    delta_r2_sp = hk2_folds["test_r2_h"] - sp_indexed["test_r2_h"]
    delta_mse_sp = hk2_folds["test_mse_h"] - sp_indexed["test_mse_h"]
    diff_rows.append(
        {
            "comparison": "hellinger_k2_minus_continuous_agl_spline_k5",
            "alternative_label": "Continuous AGL Cubic Spline (5 Knots, Regression Summary)",
            "n_paired_folds": len(delta_r2_sp),
            "mean_delta_r2_h": float(delta_r2_sp.mean()),
            "sd_delta_r2_h_across_folds": float(delta_r2_sp.std(ddof=1)),
            "min_delta_r2_h": float(delta_r2_sp.min()),
            "max_delta_r2_h": float(delta_r2_sp.max()),
            "folds_where_hellinger_k2_higher_r2": int((delta_r2_sp > 0).sum()),
            "mean_delta_mse_h": float(delta_mse_sp.mean()),
            "mean_delta_w1_to_group_mean": np.nan,
            "sd_delta_w1_to_group_mean": np.nan,
            "folds_where_hellinger_k2_lower_w1_mean": np.nan,
            "mean_delta_w1_to_barycenter": np.nan,
            "folds_where_hellinger_k2_lower_w1_barycenter": np.nan,
            "note": "Compares 2-group partition R^2_H against continuous 1D AGL spline regression summary.",
        }
    )
    diff_df = pd.DataFrame(diff_rows)

    fold_df.to_csv(tables_dir / "cv_fold_metrics.csv", index=False)
    summary_df.to_csv(tables_dir / "cv_method_summary.csv", index=False)
    diff_df.to_csv(tables_dir / "cv_method_differences.csv", index=False)
    param_df.to_csv(tables_dir / "cv_thresholds_and_centroids.csv", index=False)
    w1_df.to_csv(tables_dir / "wasserstein_ordinal_metrics.csv", index=False)
    spline_df.to_csv(tables_dir / "continuous_agl_spline_metrics.csv", index=False)

    logger.info(
        "Repeated Stratified CV (%dx%d = %d folds) complete.",
        args.n_repeats,
        args.n_folds,
        args.n_repeats * args.n_folds,
    )
    return {
        "fold_df": fold_df,
        "summary_df": summary_df,
        "diff_df": diff_df,
        "param_df": param_df,
        "w1_df": w1_df,
        "spline_df": spline_df,
    }


def generate_figures(
    df: pd.DataFrame,
    profile_df: pd.DataFrame,
    cv_results: dict[str, pd.DataFrame],
    full_cohort_info: dict[str, Any],
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 160,
        }
    )
    saved_files: list[str] = []

    # Figure 1: Out-of-Sample Hellinger R^2_H Across CV Folds
    fold_df = cv_results["fold_df"]
    spline_df = cv_results["spline_df"]
    primary_sp = spline_df.loc[spline_df["is_primary_spline"]].copy()

    order_keys = [
        "hellinger_k2",
        "pc1_threshold",
        "ordinal_threshold",
        "agl_threshold",
    ]
    labels = [
        "Hellinger K=2\n(5D Centroids)",
        "PC1 Threshold\n(1D Projection)",
        "Ordinal Threshold\n(Equal-Spaced)",
        "AGL Threshold\n(1D Cutoff)",
        "Continuous AGL\nSpline (Regression)",
    ]
    data_series = [
        fold_df.loc[fold_df["method_key"] == k, "test_r2_h"].to_numpy()
        for k in order_keys
    ] + [primary_sp["test_r2_h"].to_numpy()]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    bp = ax.boxplot(
        data_series,
        tick_labels=labels,
        patch_artist=True,
        widths=0.48,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#111111",
            "markeredgecolor": "#111111",
            "markersize": 5,
        },
    )
    palette = ["#2b5c8f", "#5b8e7d", "#d9822b", "#c0392b", "#7f8c8d"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_series, start=1):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            color="#222222",
            alpha=0.45,
            s=16,
            zorder=3,
        )

    ax.axvline(4.5, color="#666666", linestyle="--", linewidth=1.0)
    ax.text(
        4.55,
        ax.get_ylim()[0] + 0.01,
        "Continuous Regression\nSummary (Not a Partition)",
        fontsize=8.5,
        color="#444444",
    )
    ax.set_ylabel("Held-Out Proportion of Hellinger Variation Explained ($R^2_H$)")
    ax.set_title(
        "Out-of-Sample Hellinger Compression: Two-Group Partitions vs. Continuous AGL Spline"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    f1 = "fig01_cv_hellinger_r2_comparison.png"
    fig.savefig(figures_dir / f1)
    plt.close(fig)
    saved_files.append(f1)

    # Figure 2: Full-Cohort Five-Band Mean Profiles Across Two-Group Methods
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    comp_methods = [
        ("hellinger_k2_authoritative", "Authoritative Hellinger K=2", "#2b5c8f", "-o"),
        ("agl_threshold_matched", "AGL Threshold (Matched)", "#c0392b", "--s"),
        ("ordinal_threshold_matched", "Ordinal Threshold (Matched)", "#d9822b", "-.^"),
    ]
    x_bands = np.arange(len(BAND_LABELS))

    for g_idx, g_id in enumerate((1, 2)):
        ax = axes[g_idx]
        for m_key, m_lbl, col, style in comp_methods:
            sub = profile_df.loc[
                (profile_df["method_key"] == m_key) & (profile_df["group_id"] == g_id)
            ]
            means = [float(sub[f"mean_prop_{s}"].iloc[0]) for s in BAND_SHORT_NAMES]
            n_g = int(sub["n_schools"].iloc[0])
            ax.plot(
                x_bands,
                means,
                style,
                color=col,
                linewidth=2.0,
                markersize=6,
                label=f"{m_lbl} (n={n_g})",
            )
        ax.set_xticks(x_bands)
        ax.set_xticklabels(
            ["Low\nEmerging", "High\nEmerging", "Developing", "Transitioning", "At Grade\nLevel"]
        )
        ax.set_title(
            f"Group {g_id}: {'Lower-Proficiency' if g_id == 1 else 'Higher-Proficiency'} Composition"
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5, loc="upper left")

    axes[0].set_ylabel("Mean School Band Proportion")
    fig.suptitle(
        "Full-Cohort Mean Five-Band Compositions (In-Sample Descriptive Comparison)",
        fontsize=12,
    )
    fig.tight_layout()
    f2 = "fig02_full_cohort_band_profiles.png"
    fig.savefig(figures_dir / f2)
    plt.close(fig)
    saved_files.append(f2)

    # Figure 3: Continuous AGL Gradient Across All Five Hellinger Coordinates
    agl_all = df["agl_prop"].to_numpy(dtype=np.float64)
    H_all = df[[f"h_{s}" for s in BAND_SHORT_NAMES]].to_numpy(dtype=np.float64)
    auth_labels = df["auth_hellinger_group"].to_numpy(dtype=int)

    spline_vis = Pipeline(
        [
            (
                "spline",
                SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False),
            ),
            ("ridge", Ridge(alpha=1e-3, fit_intercept=True)),
        ]
    )
    spline_vis.fit(agl_all[:, None], H_all)
    agl_grid = np.linspace(float(np.min(agl_all)), float(np.max(agl_all)), 300)
    H_grid_pred = spline_vis.predict(agl_grid[:, None])

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    axes_flat = axes.ravel()
    matched_agl_tau = full_cohort_info["agl_matched_threshold"]["threshold"]

    for b_idx in range(5):
        ax = axes_flat[b_idx]
        g1_mask = auth_labels == 1
        g2_mask = auth_labels == 2
        ax.scatter(
            agl_all[g1_mask],
            H_all[g1_mask, b_idx],
            s=6,
            alpha=0.22,
            color="#2b5c8f",
            label="Auth K=2 Group 1",
        )
        ax.scatter(
            agl_all[g2_mask],
            H_all[g2_mask, b_idx],
            s=6,
            alpha=0.22,
            color="#e67e22",
            label="Auth K=2 Group 2",
        )
        ax.plot(
            agl_grid,
            H_grid_pred[:, b_idx],
            color="#111111",
            linewidth=2.0,
            label="Cubic Spline (5 knots)",
        )
        ax.axvline(
            matched_agl_tau,
            color="#c0392b",
            linestyle="--",
            linewidth=1.1,
            label=f"AGL Cutoff ({matched_agl_tau:.3f})",
        )
        ax.set_title(f"Hellinger Coord {b_idx + 1}: {BAND_LABELS[b_idx]}")
        ax.set_xlabel("School AGL Proportion")
        ax.set_ylabel(r"$\sqrt{p_{ij}}$")
        ax.grid(True, linestyle=":", alpha=0.45)
        if b_idx == 0:
            ax.legend(fontsize=7.5, loc="upper right")

    axes_flat[5].axis("off")
    axes_flat[5].text(
        0.05,
        0.55,
        "Visual Diagnostic:\n"
        "• Points colored by authoritative\n"
        "  Hellinger K=2 assignment.\n"
        "• Black curve shows smooth\n"
        "  1D AGL spline summary.\n"
        "• Vertical overlap across the\n"
        "  AGL cutoff reflects non-AGL\n"
        "  composition differences.",
        fontsize=9.5,
        va="center",
    )
    fig.suptitle(
        "Continuous AGL Gradient vs. Five-Band Hellinger Coordinates (N = %d Schools)"
        % len(df),
        fontsize=12,
    )
    fig.tight_layout()
    f3 = "fig03_continuous_agl_gradient_hellinger.png"
    fig.savefig(figures_dir / f3)
    plt.close(fig)
    saved_files.append(f3)

    # Figure 4: Secondary Ordinal-Aware Evaluation (Within-Group W1 Dispersion)
    w1_df = cv_results["w1_df"]
    w1_data = [
        w1_df.loc[w1_df["method_key"] == k, "mean_within_w1_to_group_mean"].to_numpy()
        for k in order_keys
    ]
    w1_labels = [
        "Hellinger K=2",
        "PC1 Threshold",
        "Ordinal Threshold",
        "AGL Threshold",
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bp_w1 = ax.boxplot(
        w1_data,
        tick_labels=w1_labels,
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#111111",
            "markeredgecolor": "#111111",
            "markersize": 5,
        },
    )
    for patch, color in zip(bp_w1["boxes"], palette[:4]):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    ax.set_ylabel("Mean Held-Out Within-Group $W_1$ Dispersion (Lower = Tighter)")
    ax.set_title(
        "Secondary Ordinal-Aware Evaluation: Within-Group Wasserstein-1 Dispersion"
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    f4 = "fig04_ordinal_wasserstein_dispersion.png"
    fig.savefig(figures_dir / f4)
    plt.close(fig)
    saved_files.append(f4)

    logger.info("Saved %d figures to %s.", len(saved_files), figures_dir)
    return saved_files


def main() -> None:
    args = parse_args()
    run_dir, tables_dir, figures_dir, logger = setup_run_directory(args.output_root)

    logger.info("Starting Experiment 03: Hellinger K=2 vs. Continuous & 1D Baselines.")
    logger.info("Output directory: %s", run_dir)

    df, data_meta = load_and_validate_data(args, logger)

    full_partition_df, full_profile_df, full_cohort_info = (
        run_full_cohort_descriptive_comparison(
            df=df,
            tables_dir=tables_dir,
            random_seed=args.random_seed,
            logger=logger,
        )
    )

    cv_results = run_repeated_stratified_cv(
        df=df,
        args=args,
        tables_dir=tables_dir,
        logger=logger,
    )

    figure_files = generate_figures(
        df=df,
        profile_df=full_profile_df,
        cv_results=cv_results,
        full_cohort_info=full_cohort_info,
        figures_dir=figures_dir,
        logger=logger,
    )

    # Build structured analysis_summary.json
    cv_summary_records = cv_results["summary_df"].to_dict(orient="records")
    cv_diff_records = cv_results["diff_df"].to_dict(orient="records")
    full_cohort_records = full_partition_df.to_dict(orient="records")

    analysis_summary = {
        "experiment": "03_continuous_baseline_comparison",
        "research_question": (
            "Does Hellinger K-Means K=2 provide a more useful two-group descriptive "
            "summary of five-band school proficiency compositions than simpler "
            "one-dimensional groupings or a continuous proficiency description?"
        ),
        "methodological_guardrails": {
            "interpretation_scope": "Comparative descriptive compression only; not evidence for two latent school populations.",
            "ordinal_spacing_assumption": "Equal unit spacing (1..5 and W1 step=1) is an explicit analytical assumption, not an official DepEd index.",
            "continuous_spline_role": "Continuous regression summary of 5D Hellinger coordinates as a smooth function of AGL; not a clustering method or predictive learner model.",
            "repeated_cv_inference_rule": "Repeated folds are not independent observations; no classical p-values are computed.",
        },
        "cohort_metadata": data_meta,
        "in_sample_full_cohort_comparison": {
            "summary": full_cohort_info,
            "partition_metrics": full_cohort_records,
        },
        "out_of_sample_repeated_stratified_cv": {
            "n_folds": args.n_folds,
            "n_repeats": args.n_repeats,
            "total_evaluated_folds": args.n_folds * args.n_repeats,
            "method_summary": cv_summary_records,
            "paired_differences_vs_hellinger_k2": cv_diff_records,
        },
    }

    summary_path = run_dir / "analysis_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2)

    # Build reproducibility manifest.json
    output_artifacts = [
        "tables/full_cohort_partition_metrics.csv",
        "tables/full_cohort_profile_comparison.csv",
        "tables/cv_fold_metrics.csv",
        "tables/cv_method_summary.csv",
        "tables/cv_method_differences.csv",
        "tables/cv_thresholds_and_centroids.csv",
        "tables/wasserstein_ordinal_metrics.csv",
        "tables/continuous_agl_spline_metrics.csv",
        *[f"figures/{fname}" for fname in figure_files],
        "analysis_summary.json",
        "run.log",
    ]
    manifest = {
        "run_timestamp": run_dir.name,
        "script_path": "scripts/experiments/descriptive_utility/03_continuous_baseline_comparison.py",
        "inputs": {
            "raw_dataset_path": str(args.input),
            "raw_dataset_sha256": compute_sha256(args.input),
            "assignments_path": str(args.assignments),
            "assignments_sha256": compute_sha256(args.assignments),
        },
        "cli_parameters": {
            "school_id_col": args.school_id_col,
            "assignment_id_col": args.assignment_id_col,
            "cluster_col": args.cluster_col,
            "region_col": args.region_col,
            "min_school_size": args.min_school_size,
            "n_folds": args.n_folds,
            "n_repeats": args.n_repeats,
            "random_seed": args.random_seed,
        },
        "cv_design": {
            "n_folds": args.n_folds,
            "n_repeats": args.n_repeats,
            "stratification_variable": args.region_col,
            "repeat_seed_formula": "random_seed + repeat_id * 1000 + fold_id",
            "fold_sample_sizes": {
                "train_min": int(cv_results["fold_df"]["n_train"].min()),
                "train_max": int(cv_results["fold_df"]["n_train"].max()),
                "test_min": int(cv_results["fold_df"]["n_test"].min()),
                "test_max": int(cv_results["fold_df"]["n_test"].max()),
            },
        },
        "threshold_selection_rules": {
            "tie_handling": "Midpoint thresholds between consecutive sorted unique training scalar values; tied schools are never split arbitrarily.",
            "size_balance_tolerance": SIZE_BALANCE_TOLERANCE,
            "objective": "Minimize training within-group Hellinger-space sum of squares (WSS) among feasible size-matched thresholds.",
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
        "generated_artifacts": output_artifacts,
    }

    manifest_path = run_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Saved analysis_summary.json and manifest.json.")
    logger.info("Experiment 03 finished successfully.")


if __name__ == "__main__":
    main()