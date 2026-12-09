#!/usr/bin/env python3
"""
04_agl_spline_validation.py

Rigorous out-of-sample validation experiment investigating whether the observed
descriptive advantage of a continuous At Grade Level (AGL) cubic spline model
over Hellinger K-Means (K=2) on the Philippine DepEd CRLA 2025-2026 dataset is
genuine, robust, and substantively meaningful.

Key methodological controls implemented:
1. Strictly symmetric out-of-sample evaluation (Experiment A):
   - K-Means is fitted exclusively on each training fold's Hellinger vectors.
   - Held-out schools are assigned to their nearest training-fitted centroid
     and reconstructed using that training-fitted centroid (never test-fold means).
   - All models (mean baseline, linear, polynomials, cubic splines, K-Means)
     are projected onto valid simplex compositions via identical clip-square-normalize
     rules and scored against the exact same training-fold Hellinger mean baseline.
2. Removal of part-whole compositional coupling (Experiment B):
   - Separates AGL (predictor x = p_AGL) from the four remaining non-AGL
     proficiency bands (Low Emerging, High Emerging, Developing, Transitioning)
     renormalized as conditional subcompositions q_j = p_j / (1 - p_AGL).
   - Explicitly excludes schools with p_AGL == 1.0 (where 1 - p_AGL == 0 makes
     the conditional subcomposition undefined) and logs exact counts.
3. Regional control models (Experiment C):
   - Evaluates Region-only, Region + AGL linear, and Region + AGL cubic spline
     models on the exact same repeated stratified cross-validation splits to
     separate regional compositional differences from within-region AGL variation.
4. Knot sensitivity, learner-weighted sensitivity, and diagnostic reporting:
   - Evaluates knot sensitivity across 4, 5, and 7 knots (configurable).
   - Reports descriptive cross-fold distributions without treating repeated CV
     folds as independent statistical samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer


# ---------------------------------------------------------------------------
# Constants and Domain Definitions
# ---------------------------------------------------------------------------

SCRIPT_FILENAME = "04_agl_spline_validation.py"

FULL_BAND_COLS: List[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

FULL_BAND_SHORT: List[str] = ["LE", "HE", "D", "T", "AGL"]
FULL_BAND_LABELS: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

NON_AGL_BAND_COLS: List[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
]

NON_AGL_BAND_SHORT: List[str] = ["LE", "HE", "D", "T"]
NON_AGL_BAND_LABELS: List[str] = [
    "Low Emerging (cond.)",
    "High Emerging (cond.)",
    "Developing (cond.)",
    "Transitioning (cond.)",
]

AGL_COL = "school_at_grade_level_percent"
COUNT_COL = "n_test_takers"

DEFAULT_LEGACY_ASSIGNMENTS = (
    "outputs/crla_clustering_results/hellinger_kmeans/"
    "run_20261206_180448/final/cluster_assignments.csv"
)

EPSILON = 1e-12


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def json_default(obj: Any) -> Any:
    """Safely serialize NumPy, pandas, and Path objects for JSON output."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def compute_sha256(file_path: Path) -> Optional[str]:
    """Compute SHA-256 checksum of an input file if it exists."""
    if not file_path.exists() or not file_path.is_file():
        return None
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a fold-safe OneHotEncoder compatible across scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def setup_run_environment(output_root: Path) -> Tuple[Path, str, logging.Logger]:
    """
    Create a unique timestamped run directory (run_YYYYMMDD_HHMMSS) with tables/
    and figures/ subdirectories and configure file + console logging.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    base_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{base_stamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{base_stamp}_{suffix:02d}"
        suffix += 1

    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=False)
    figures_dir.mkdir(parents=True, exist_ok=False)

    logger = logging.getLogger(f"agl_spline_validation_{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(run_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return run_dir, base_stamp, logger


# ---------------------------------------------------------------------------
# Synthetic Self-Test Generator
# ---------------------------------------------------------------------------


def generate_synthetic_crla_dataset(random_state: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic CRLA-like dataset (N=600 schools across 5 regions)
    for self-testing without external files.

    Includes:
    - Regions mirroring the CRLA study regions (CAR, Region I, Region III, Region VIII, Region IX).
    - Test-taker counts with ~25 schools below the n_test_takers >= 12 cutoff.
    - Realistic 5-band compositions stored on the 0-100 percentage scale, including
      structural zeros, AGL == 0 schools, and exact AGL == 100% schools to test
      Experiment B's undefined conditional-composition exclusion logic.
    """
    rng = np.random.default_rng(random_state)
    n_schools = 600
    regions = ["CAR", "Region I", "Region III", "Region VIII", "Region IX"]
    region_probs = [0.16, 0.22, 0.28, 0.18, 0.16]
    region_shifts = {
        "CAR": 0.15,
        "Region I": 0.10,
        "Region III": 0.20,
        "Region VIII": -0.20,
        "Region IX": -0.25,
    }

    assigned_regions = rng.choice(regions, size=n_schools, p=region_probs)

    # Learner counts: ~25 schools below 12, remaining between 12 and 350
    n_takers = np.empty(n_schools, dtype=int)
    n_small = 25
    n_takers[:n_small] = rng.integers(3, 12, size=n_small)
    n_takers[n_small:] = np.clip(
        rng.lognormal(mean=4.1, sigma=0.75, size=n_schools - n_small).astype(int),
        12,
        450,
    )
    rng.shuffle(n_takers)

    # Latent school literacy index z_i influenced modestly by region
    reg_effect = np.array([region_shifts[r] for r in assigned_regions])
    z = rng.normal(loc=0.0, scale=1.0, size=n_schools) + reg_effect

    # Ordered cutpoints generate realistic 5-band probabilities
    cutpoints = np.array([-1.35, -0.55, 0.25, 1.05])
    logits = cutpoints[None, :] - z[:, None]
    cum_probs = 1.0 / (1.0 + np.exp(-logits))

    probs = np.zeros((n_schools, 5), dtype=float)
    probs[:, 0] = cum_probs[:, 0]
    probs[:, 1] = cum_probs[:, 1] - cum_probs[:, 0]
    probs[:, 2] = cum_probs[:, 2] - cum_probs[:, 1]
    probs[:, 3] = cum_probs[:, 3] - cum_probs[:, 2]
    probs[:, 4] = 1.0 - cum_probs[:, 3]

    # Sample discrete learner counts per school to introduce natural zeros and quantization
    counts = np.zeros((n_schools, 5), dtype=int)
    for i in range(n_schools):
        alpha = np.maximum(probs[i] * 14.0, 0.05)
        p_draw = rng.dirichlet(alpha)
        counts[i] = rng.multinomial(n_takers[i], p_draw)

    # Inject 4 exact 100% AGL schools and 6 exact 0% AGL schools (with n >= 12)
    eligible_idx = np.where(n_takers >= 12)[0]
    if len(eligible_idx) >= 10:
        for idx in eligible_idx[:4]:
            counts[idx] = [0, 0, 0, 0, n_takers[idx]]
        for idx in eligible_idx[4:10]:
            counts[idx] = [
                n_takers[idx] // 2,
                n_takers[idx] - (n_takers[idx] // 2),
                0,
                0,
                0,
            ]

    pcts = (counts / n_takers[:, None]) * 100.0

    df = pd.DataFrame(
        {
            "synthetic_school_id": [f"SYN-{i + 1:04d}" for i in range(n_schools)],
            "region": assigned_regions,
            "n_test_takers": n_takers,
            "school_low_emerging_percent": np.round(pcts[:, 0], 6),
            "school_high_emerging_percent": np.round(pcts[:, 1], 6),
            "school_developing_percent": np.round(pcts[:, 2], 6),
            "school_transitioning_percent": np.round(pcts[:, 3], 6),
            "school_at_grade_level_percent": np.round(pcts[:, 4], 6),
        }
    )
    return df


# ---------------------------------------------------------------------------
# Input Loading, Validation, and Cohort Preparation
# ---------------------------------------------------------------------------


def detect_region_column(df: pd.DataFrame) -> str:
    """
    Robustly detect the regional column without hardcoding a single guess.
    Raises a clear ValueError listing available columns if none is usable.
    """
    candidate_priority = [
        "region",
        "region_name",
        "deped_region",
        "reg_name",
        "region_code",
        "administrative_region",
        "reg",
    ]
    col_map = {c.lower().strip(): c for c in df.columns}

    candidates: List[str] = []
    for key in candidate_priority:
        if key in col_map:
            candidates.append(col_map[key])

    for col in df.columns:
        low = col.lower().strip()
        if "region" in low and col not in candidates:
            candidates.append(col)

    for col in candidates:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        n_unique = series.nunique()
        # Region should be discrete categorical/string-like with between 2 and 50 levels
        if 2 <= n_unique <= 50 and not pd.api.types.is_float_dtype(df[col]):
            return col

    raise ValueError(
        "No usable regional column could be detected for stratified cross-validation. "
        "Expected a categorical/string region column (e.g., 'region', 'region_name', "
        "'deped_region') with 2 to 50 distinct regions. "
        f"Available columns in dataset: {list(df.columns)}"
    )


def detect_optional_id_column(df: pd.DataFrame) -> Optional[str]:
    """Detect a school identifier column if present; return None if unavailable."""
    priority = [
        "school_id",
        "beis_school_id",
        "school_code",
        "deped_school_id",
        "id",
    ]
    col_map = {c.lower().strip(): c for c in df.columns}
    for key in priority:
        if key in col_map:
            return col_map[key]
    for col in df.columns:
        low = col.lower().strip()
        if ("school_id" in low or "school_code" in low) and col not in FULL_BAND_COLS:
            return col
    return None


def load_and_validate_dataset(
    raw_df: pd.DataFrame,
    min_n: int,
    n_splits: int,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, Optional[str], Dict[str, Any]]:
    """
    Validate schema, data types, scaling consistency, composition closure,
    test-taker cutoff, and regional stratification viability.

    Returns:
    - df_full_cohort: Validated cohort for Experiment A (n_test_takers >= min_n).
    - df_cond_cohort: Validated cohort for Experiment B & C (p_AGL < 1.0).
    - region_col: Detected region column name.
    - id_col: Optional school identifier column name.
    - audit_info: Structured audit dictionary documenting exclusions and scale checks.
    """
    n_raw = len(raw_df)
    if n_raw == 0:
        raise ValueError("Input dataset is empty (0 rows).")

    missing_required = [c for c in FULL_BAND_COLS + [COUNT_COL] if c not in raw_df.columns]
    if missing_required:
        raise ValueError(
            f"Missing required column(s): {missing_required}. "
            f"Available columns: {list(raw_df.columns)}"
        )

    region_col = detect_region_column(raw_df)
    id_col = detect_optional_id_column(raw_df)
    logger.info("Detected region column: '%s' (%d unique values)", region_col, raw_df[region_col].nunique(dropna=True))
    if id_col is not None:
        logger.info("Detected optional school identifier column: '%s'", id_col)
    else:
        logger.info("No explicit school ID column detected; using 'original_row_index' for traceability.")

    df = raw_df.copy()
    df["original_row_index"] = np.arange(len(df), dtype=int)

    exclusion_log: List[Dict[str, Any]] = []

    # 1. Check numeric coercion on proficiency columns and n_test_takers
    numeric_cols = FULL_BAND_COLS + [COUNT_COL]
    coerced_mask = pd.Series(False, index=df.index)
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        bad = converted.isna() & df[col].notna()
        if bad.any():
            logger.warning(
                "Column '%s' has %d non-numeric entries that coerced to NaN.",
                col,
                int(bad.sum()),
            )
        df[col] = converted
        coerced_mask |= df[col].isna() | ~np.isfinite(df[col])

    n_missing_numeric = int(coerced_mask.sum())
    if n_missing_numeric > 0:
        logger.warning(
            "Excluding %d row(s) due to missing or non-numeric proficiency/count values.",
            n_missing_numeric,
        )
        exclusion_log.append(
            {
                "stage": "numeric_validation",
                "excluded_rows": n_missing_numeric,
                "reason": "Missing, non-numeric, or non-finite values in proficiency bands or n_test_takers",
            }
        )
        df = df.loc[~coerced_mask].copy()

    if len(df) == 0:
        raise ValueError("No valid rows remain after numeric validation.")

    # 2. Check missing or empty region labels
    region_str = df[region_col].astype(str).str.strip()
    bad_region = df[region_col].isna() | (region_str == "") | (region_str.str.lower() == "nan")
    n_bad_region = int(bad_region.sum())
    if n_bad_region > 0:
        logger.warning("Excluding %d row(s) with missing or blank '%s' values.", n_bad_region, region_col)
        exclusion_log.append(
            {
                "stage": "region_validation",
                "excluded_rows": n_bad_region,
                "reason": f"Missing or blank values in region column '{region_col}'",
            }
        )
        df = df.loc[~bad_region].copy()
    df[region_col] = df[region_col].astype(str).str.strip()

    # 3. Check non-negative n_test_takers
    bad_count = df[COUNT_COL] < 0
    n_bad_count = int(bad_count.sum())
    if n_bad_count > 0:
        raise ValueError(
            f"Found {n_bad_count} row(s) with negative '{COUNT_COL}'. Data integrity check failed."
        )

    # 4. Validate non-negative proficiency values (allow tiny floating rounding >= -1e-9)
    raw_bands = df[FULL_BAND_COLS].to_numpy(dtype=float)
    min_val = float(np.min(raw_bands))
    if min_val < -1e-6:
        n_neg = int(np.sum(np.any(raw_bands < -1e-6, axis=1)))
        raise ValueError(
            f"Found {n_neg} row(s) with negative proficiency values (minimum={min_val:.6f}). "
            "Proficiency proportions must be non-negative."
        )
    raw_bands = np.clip(raw_bands, 0.0, None)

    # 5. Detect scale (0-100 vs 0-1) and verify consistent scaling across rows
    row_sums = raw_bands.sum(axis=1)
    median_sum = float(np.median(row_sums))

    if 90.0 <= median_sum <= 110.0:
        detected_scale = "0-100"
        scale_factor = 100.0
    elif 0.90 <= median_sum <= 1.10:
        detected_scale = "0-1"
        scale_factor = 1.0
    else:
        raise ValueError(
            f"Unrecognized proficiency scale: median row sum across the 5 bands is {median_sum:.4f} "
            "(expected ~100.0 for percentages or ~1.0 for proportions)."
        )

    scaled_bands = raw_bands / scale_factor
    scaled_sums = scaled_bands.sum(axis=1)
    max_sum_deviation = float(np.max(np.abs(scaled_sums - 1.0)))

    # Check for mixed scales or invalid compositions
    invalid_sum_mask = (scaled_sums <= 0.0) | (np.abs(scaled_sums - 1.0) > 0.02)
    n_invalid_sum = int(np.sum(invalid_sum_mask))
    if n_invalid_sum > 0:
        bad_examples = scaled_sums[invalid_sum_mask][:5]
        raise ValueError(
            f"Detected {n_invalid_sum} row(s) with inconsistent scaling or invalid composition sum "
            f"(deviating from 1.0 by > 0.02 after dividing by {scale_factor}). "
            f"Sample scaled sums: {np.round(bad_examples, 4).tolist()}"
        )

    # Normalize compositions to exact 1.0 in float64
    p_full = scaled_bands / scaled_sums[:, None]
    for j, col in enumerate(FULL_BAND_COLS):
        df[f"p_{FULL_BAND_SHORT[j]}"] = p_full[:, j]

    logger.info(
        "Validated 5-band proficiency scale='%s' (median raw sum=%.4f, max pre-normalization deviation from 1.0=%.6f).",
        detected_scale,
        median_sum,
        max_sum_deviation,
    )

    # 6. Apply primary analysis cohort filter: n_test_takers >= min_n
    n_before_min_n = len(df)
    below_min_n_mask = df[COUNT_COL] < min_n
    n_excluded_min_n = int(below_min_n_mask.sum())
    df_full = df.loc[~below_min_n_mask].reset_index(drop=True)
    n_full_cohort = len(df_full)

    exclusion_log.append(
        {
            "stage": "min_n_test_takers_cutoff",
            "excluded_rows": n_excluded_min_n,
            "reason": f"n_test_takers < {min_n} (project marginal-efficiency cutoff)",
        }
    )

    logger.info(
        "Cohort filter (n_test_takers >= %d): %d raw rows -> %d valid rows -> %d retained (%d excluded, %.2f%% excluded).",
        min_n,
        n_raw,
        n_before_min_n,
        n_full_cohort,
        n_excluded_min_n,
        100.0 * n_excluded_min_n / max(n_before_min_n, 1),
    )

    if n_full_cohort < n_splits * 2:
        raise ValueError(
            f"Filtered cohort has only {n_full_cohort} schools, which is insufficient for {n_splits}-fold CV."
        )

    # Check regional counts for Experiment A stratification
    reg_counts_full = df_full[region_col].value_counts()
    too_small_regions_full = reg_counts_full[reg_counts_full < n_splits]
    if len(too_small_regions_full) > 0:
        raise ValueError(
            f"Cannot perform {n_splits}-fold stratified CV on Experiment A: the following region(s) have "
            f"fewer than {n_splits} schools: {too_small_regions_full.to_dict()}"
        )

    # 7. Prepare Experiment B & C cohort: exclude schools with p_AGL == 1.0 (1 - p_AGL <= EPSILON)
    non_agl_mass = 1.0 - df_full["p_AGL"].to_numpy(dtype=float)
    agl_one_mask = non_agl_mass <= EPSILON
    n_excluded_agl_one = int(np.sum(agl_one_mask))
    pct_excluded_agl_one = 100.0 * n_excluded_agl_one / max(n_full_cohort, 1)

    df_cond = df_full.loc[~agl_one_mask].reset_index(drop=True)
    n_cond_cohort = len(df_cond)

    if n_cond_cohort < n_splits * 2:
        raise ValueError(
            f"Conditional non-AGL cohort has only {n_cond_cohort} schools after excluding p_AGL == 1.0, "
            f"which is insufficient for {n_splits}-fold CV."
        )

    reg_counts_cond = df_cond[region_col].value_counts()
    too_small_regions_cond = reg_counts_cond[reg_counts_cond < n_splits]
    if len(too_small_regions_cond) > 0:
        raise ValueError(
            f"Cannot perform {n_splits}-fold stratified CV on Experiment B/C: after excluding p_AGL == 1.0, "
            f"the following region(s) have fewer than {n_splits} schools: {too_small_regions_cond.to_dict()}"
        )

    # Compute exact 4-part conditional subcomposition q_j = p_j / (1 - p_AGL)
    p_non_agl = df_cond[[f"p_{s}" for s in NON_AGL_BAND_SHORT]].to_numpy(dtype=float)
    denom = (1.0 - df_cond["p_AGL"].to_numpy(dtype=float))[:, None]
    q_raw = np.clip(p_non_agl / denom, 0.0, None)
    q_sums = q_raw.sum(axis=1)
    if np.any(q_sums <= EPSILON):
        raise ValueError("Numerical error: zero non-AGL subcomposition sum encountered in conditional cohort.")
    q_cond = q_raw / q_sums[:, None]

    for j, short in enumerate(NON_AGL_BAND_SHORT):
        df_cond[f"q_{short}"] = q_cond[:, j]

    logger.info(
        "Conditional non-AGL cohort (Experiment B/C): excluded %d school(s) (%.2f%%) with p_AGL == 1.0 "
        "(undefined conditional distribution); retained %d schools.",
        n_excluded_agl_one,
        pct_excluded_agl_one,
        n_cond_cohort,
    )

    audit_info = {
        "n_raw_rows": n_raw,
        "n_valid_pre_cutoff": n_before_min_n,
        "min_n_cutoff": min_n,
        "n_excluded_below_min_n": n_excluded_min_n,
        "n_full_cohort": n_full_cohort,
        "n_excluded_agl_equals_1": n_excluded_agl_one,
        "pct_excluded_agl_equals_1": pct_excluded_agl_one,
        "n_conditional_cohort": n_cond_cohort,
        "detected_scale": detected_scale,
        "max_pre_normalization_sum_deviation": max_sum_deviation,
        "region_column": region_col,
        "optional_id_column": id_col,
        "n_regions": int(df_full[region_col].nunique()),
        "region_counts_full": reg_counts_full.to_dict(),
        "region_counts_conditional": reg_counts_cond.to_dict(),
        "exclusions": exclusion_log,
    }

    return df_full, df_cond, region_col, id_col, audit_info


# ---------------------------------------------------------------------------
# Composition & Metric Functions
# ---------------------------------------------------------------------------


def proportions_to_hellinger(probs: np.ndarray) -> np.ndarray:
    """Convert valid simplex proportions p (p_j >= 0, sum p_j = 1) to H = sqrt(p)."""
    return np.sqrt(np.clip(probs, 0.0, None))


def project_hellinger_to_valid_composition(
    h_pred: np.ndarray,
    fallback_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Project arbitrary predicted Hellinger coordinates onto a valid simplex composition:
    1. Clip negative predicted Hellinger coordinates to zero.
    2. Square coordinates to recover unnormalized proportions.
    3. Normalize proportions to sum to 1.0.
    4. If an entire predicted vector collapses to zero (sum <= EPSILON), substitute
       the training-fold mean composition (fallback_probs).
    5. Recompute valid Hellinger coordinates H_valid = sqrt(p_valid).

    Returns:
    - p_valid: (N, D) valid proportions summing to 1.0 per row.
    - h_valid: (N, D) valid Hellinger coordinates on the positive unit orthant.
    - n_fallbacks: number of rows where zero-collapse fallback was triggered.
    """
    h_clipped = np.clip(h_pred, 0.0, None)
    p_unnorm = np.square(h_clipped)
    row_sums = p_unnorm.sum(axis=1)

    zero_collapse = ~np.isfinite(row_sums) | (row_sums <= EPSILON)
    n_fallbacks = int(np.sum(zero_collapse))

    p_valid = np.zeros_like(p_unnorm, dtype=float)
    valid_mask = ~zero_collapse
    if np.any(valid_mask):
        p_valid[valid_mask] = p_unnorm[valid_mask] / row_sums[valid_mask, None]

    if n_fallbacks > 0:
        fb = np.clip(fallback_probs, 0.0, None)
        fb = fb / fb.sum()
        p_valid[zero_collapse] = fb

    h_valid = np.sqrt(np.clip(p_valid, 0.0, None))
    return p_valid, h_valid, n_fallbacks


def compute_fold_metrics(
    p_true: np.ndarray,
    h_true: np.ndarray,
    p_pred: np.ndarray,
    h_pred: np.ndarray,
    h_train_mean: np.ndarray,
    weights: np.ndarray,
    band_short_names: List[str],
) -> Dict[str, Any]:
    """
    Compute consistent out-of-sample evaluation metrics for a single held-out fold:
    - Hellinger-space out-of-sample R^2_H using training-fold mean Hellinger vector.
    - Mean Hellinger distance d_H(p, p_hat) = sqrt(0.5 * sum_j (sqrt(p_j) - sqrt(p_hat_j))^2).
    - Mean squared Hellinger error per school: mean_i ||H_i - H_hat_i||_2^2.
    - Mean squared Hellinger error per coordinate: mean_{i,j} (H_{ij} - H_hat_{ij})^2.
    - Per-band MAE and RMSE on the original proportion scale.
    - Learner-count-weighted R^2_H and d_H (supplementary estimand).
    """
    sq_err_vec = np.sum(np.square(h_true - h_pred), axis=1)
    tot_sq_vec = np.sum(np.square(h_true - h_train_mean[None, :]), axis=1)

    sse = float(np.sum(sq_err_vec))
    sst = float(np.sum(tot_sq_vec))
    r2_h = float(1.0 - (sse / sst)) if sst > EPSILON else float("nan")

    # Standard Hellinger distance: d_H(p, q) = sqrt(0.5 * sum_j (sqrt(p_j) - sqrt(q_j))^2)
    hellinger_dists = np.sqrt(0.5 * sq_err_vec)
    mean_hellinger_dist = float(np.mean(hellinger_dists))

    mean_sq_err_school = float(np.mean(sq_err_vec))
    mean_coord_mse = float(np.mean(np.square(h_true - h_pred)))

    # Learner-count-weighted sensitivity metrics (population-weighted estimand)
    w = weights / np.sum(weights)
    w_sse = float(np.sum(w * sq_err_vec))
    w_sst = float(np.sum(w * tot_sq_vec))
    weighted_r2_h = float(1.0 - (w_sse / w_sst)) if w_sst > EPSILON else float("nan")
    weighted_hellinger_dist = float(np.sum(w * hellinger_dists))

    # Per-band errors on proportion scale
    abs_err = np.abs(p_true - p_pred)
    sq_prop_err = np.square(p_true - p_pred)
    band_mae = {f"mae_{b}": float(np.mean(abs_err[:, j])) for j, b in enumerate(band_short_names)}
    band_rmse = {
        f"rmse_{b}": float(np.sqrt(np.mean(sq_prop_err[:, j])))
        for j, b in enumerate(band_short_names)
    }
    macro_mae = float(np.mean(abs_err))

    result: Dict[str, Any] = {
        "r2_h": r2_h,
        "mean_hellinger_dist": mean_hellinger_dist,
        "hellinger_sq_err_per_school": mean_sq_err_school,
        "hellinger_coord_mse": mean_coord_mse,
        "macro_band_mae": macro_mae,
        "weighted_r2_h": weighted_r2_h,
        "weighted_hellinger_dist": weighted_hellinger_dist,
    }
    result.update(band_mae)
    result.update(band_rmse)
    return result


# ---------------------------------------------------------------------------
# Fold-Safe Model Fitting and Prediction
# ---------------------------------------------------------------------------


def fit_and_predict_model(
    model_name: str,
    x_agl_train: np.ndarray,
    reg_train: np.ndarray,
    p_train: np.ndarray,
    h_train: np.ndarray,
    x_agl_test: np.ndarray,
    reg_test: np.ndarray,
    h_train_mean: np.ndarray,
    p_train_mean: np.ndarray,
    kmeans_k: int,
    ridge_alpha: float,
    fold_seed: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Fit a single candidate model strictly on training-fold data and predict valid
    compositions and Hellinger vectors for the held-out test fold.
    """
    if model_name == "train_mean_baseline":
        h_raw = np.repeat(h_train_mean[None, :], len(x_agl_test), axis=0)

    elif model_name == "agl_linear":
        reg = LinearRegression()
        reg.fit(x_agl_train, h_train)
        h_raw = reg.predict(x_agl_test)

    elif model_name.startswith("agl_poly_deg"):
        degree = int(model_name.replace("agl_poly_deg", ""))
        pipe = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("reg", LinearRegression()),
            ]
        )
        pipe.fit(x_agl_train, h_train)
        h_raw = pipe.predict(x_agl_test)

    elif model_name.startswith("agl_spline_k"):
        n_knots = int(model_name.replace("agl_spline_k", ""))
        pipe = Pipeline(
            [
                (
                    "spline",
                    SplineTransformer(
                        n_knots=n_knots,
                        degree=3,
                        knots="quantile",
                        include_bias=False,
                    ),
                ),
                ("ridge", Ridge(alpha=ridge_alpha)),
            ]
        )
        pipe.fit(x_agl_train, h_train)
        h_raw = pipe.predict(x_agl_test)

    elif model_name.startswith("hellinger_kmeans_k"):
        km = KMeans(n_clusters=kmeans_k, n_init=20, random_state=fold_seed)
        km.fit(h_train)
        # Reconstruct using training-fitted centroids; placeholder H_test is only used
        # to assign nearest Euclidean training centroid via km.predict().
        raise RuntimeError("K-Means requires held-out Hellinger coordinates for centroid assignment.")

    elif model_name == "region_only":
        ohe = make_one_hot_encoder()
        x_tr = ohe.fit_transform(reg_train)
        x_te = ohe.transform(reg_test)
        reg = Ridge(alpha=ridge_alpha)
        reg.fit(x_tr, h_train)
        h_raw = reg.predict(x_te)

    elif model_name == "region_plus_agl_linear":
        df_tr = pd.DataFrame({"region": reg_train[:, 0], "agl": x_agl_train[:, 0]})
        df_te = pd.DataFrame({"region": reg_test[:, 0], "agl": x_agl_test[:, 0]})
        pre = ColumnTransformer(
            [
                ("region", make_one_hot_encoder(), ["region"]),
                ("agl", "passthrough", ["agl"]),
            ]
        )
        pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=ridge_alpha))])
        pipe.fit(df_tr, h_train)
        h_raw = pipe.predict(df_te)

    elif model_name.startswith("region_plus_agl_spline_k"):
        n_knots = int(model_name.replace("region_plus_agl_spline_k", ""))
        df_tr = pd.DataFrame({"region": reg_train[:, 0], "agl": x_agl_train[:, 0]})
        df_te = pd.DataFrame({"region": reg_test[:, 0], "agl": x_agl_test[:, 0]})
        pre = ColumnTransformer(
            [
                ("region", make_one_hot_encoder(), ["region"]),
                (
                    "agl_spline",
                    SplineTransformer(
                        n_knots=n_knots,
                        degree=3,
                        knots="quantile",
                        include_bias=False,
                    ),
                    ["agl"],
                ),
            ]
        )
        pipe = Pipeline([("pre", pre), ("ridge", Ridge(alpha=ridge_alpha))])
        pipe.fit(df_tr, h_train)
        h_raw = pipe.predict(df_te)

    else:
        raise ValueError(f"Unknown model specification: '{model_name}'")

    return project_hellinger_to_valid_composition(h_raw, fallback_probs=p_train_mean)


def fit_and_predict_kmeans(
    h_train: np.ndarray,
    h_test: np.ndarray,
    p_train_mean: np.ndarray,
    kmeans_k: int,
    fold_seed: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Fit K-Means exclusively on training-fold Hellinger coordinates, assign held-out
    schools to their nearest training-fitted centroid, reconstruct using that
    training-fitted centroid, and project onto a valid simplex composition.
    """
    km = KMeans(n_clusters=kmeans_k, n_init=20, random_state=fold_seed)
    km.fit(h_train)
    nearest_cluster = km.predict(h_test)
    h_raw = km.cluster_centers_[nearest_cluster]
    return project_hellinger_to_valid_composition(h_raw, fallback_probs=p_train_mean)


# ---------------------------------------------------------------------------
# Cross-Validation Execution Engine
# ---------------------------------------------------------------------------


def run_repeated_stratified_cv(
    df: pd.DataFrame,
    experiment_id: str,
    prop_cols: List[str],
    band_short_names: List[str],
    region_col: str,
    id_col: Optional[str],
    model_names: List[str],
    primary_spline_model: str,
    kmeans_model_name: str,
    n_splits: int,
    n_repeats: int,
    random_state: int,
    kmeans_k: int,
    ridge_alpha: float,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run RepeatedStratifiedKFold across all candidate models using identical train/test
    splits, recording fold-level metrics, summary statistics, per-band errors, and
    out-of-fold predictions.
    """
    logger.info(
        "Starting %s (%d schools, %d bands, %d splits x %d repeats = %d folds, %d models)...",
        experiment_id,
        len(df),
        len(prop_cols),
        n_splits,
        n_repeats,
        n_splits * n_repeats,
        len(model_names),
    )

    p_all = df[prop_cols].to_numpy(dtype=float)
    h_all = proportions_to_hellinger(p_all)
    x_agl_all = df[["p_AGL"]].to_numpy(dtype=float)
    reg_all = df[[region_col]].to_numpy(dtype=object)
    weights_all = df[COUNT_COL].to_numpy(dtype=float)

    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    fold_records: List[Dict[str, Any]] = []
    oof_chunks: List[pd.DataFrame] = []

    for split_idx, (train_idx, test_idx) in enumerate(rskf.split(p_all, reg_all[:, 0])):
        repeat_num = (split_idx // n_splits) + 1
        fold_num = (split_idx % n_splits) + 1
        fold_seed = random_state + split_idx

        p_train, p_test = p_all[train_idx], p_all[test_idx]
        h_train, h_test = h_all[train_idx], h_all[test_idx]
        x_train, x_test = x_agl_all[train_idx], x_agl_all[test_idx]
        r_train, r_test = reg_all[train_idx], reg_all[test_idx]
        w_test = weights_all[test_idx]

        # Fixed training-fold references for R^2_H denominator and zero-collapse fallback
        h_train_mean = np.mean(h_train, axis=0)
        p_train_mean = np.mean(p_train, axis=0)
        p_train_mean = p_train_mean / np.sum(p_train_mean)

        # Base OOF metadata for held-out schools in this fold
        oof_dict: Dict[str, Any] = {
            "experiment": experiment_id,
            "repeat": repeat_num,
            "fold": fold_num,
            "original_row_index": df["original_row_index"].to_numpy()[test_idx],
            "region": reg_all[test_idx, 0],
            "n_test_takers": weights_all[test_idx].astype(int),
            "p_AGL": x_agl_all[test_idx, 0],
        }
        if id_col is not None:
            oof_dict[id_col] = df[id_col].to_numpy()[test_idx]

        for j, b in enumerate(band_short_names):
            oof_dict[f"obs_{b}"] = p_test[:, j]

        for model_name in model_names:
            if model_name == kmeans_model_name:
                p_pred, h_pred, n_fallbacks = fit_and_predict_kmeans(
                    h_train=h_train,
                    h_test=h_test,
                    p_train_mean=p_train_mean,
                    kmeans_k=kmeans_k,
                    fold_seed=fold_seed,
                )
            else:
                p_pred, h_pred, n_fallbacks = fit_and_predict_model(
                    model_name=model_name,
                    x_agl_train=x_train,
                    reg_train=r_train,
                    p_train=p_train,
                    h_train=h_train,
                    x_agl_test=x_test,
                    reg_test=r_test,
                    h_train_mean=h_train_mean,
                    p_train_mean=p_train_mean,
                    kmeans_k=kmeans_k,
                    ridge_alpha=ridge_alpha,
                    fold_seed=fold_seed,
                )

            metrics = compute_fold_metrics(
                p_true=p_test,
                h_true=h_test,
                p_pred=p_pred,
                h_pred=h_pred,
                h_train_mean=h_train_mean,
                weights=w_test,
                band_short_names=band_short_names,
            )

            fold_row: Dict[str, Any] = {
                "experiment": experiment_id,
                "repeat": repeat_num,
                "fold": fold_num,
                "split_index": split_idx,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "model": model_name,
                "n_zero_fallbacks": n_fallbacks,
            }
            fold_row.update(metrics)
            fold_records.append(fold_row)

            for j, b in enumerate(band_short_names):
                oof_dict[f"pred_{model_name}_{b}"] = p_pred[:, j]

        oof_chunks.append(pd.DataFrame(oof_dict))

    fold_df = pd.DataFrame(fold_records)
    oof_df = pd.concat(oof_chunks, axis=0, ignore_index=True)

    # Aggregate across folds (descriptive distribution over repeated CV folds)
    baseline_pivot = fold_df.pivot(index="split_index", columns="model", values="r2_h")
    base_scores = baseline_pivot["train_mean_baseline"]
    km_scores = baseline_pivot[kmeans_model_name]
    has_region_only = "region_only" in baseline_pivot.columns
    reg_only_scores = baseline_pivot["region_only"] if has_region_only else None

    summary_rows: List[Dict[str, Any]] = []
    band_error_rows: List[Dict[str, Any]] = []

    for model_name in model_names:
        sub = fold_df.loc[fold_df["model"] == model_name].sort_values("split_index")
        m_r2 = sub["r2_h"].to_numpy(dtype=float)
        diff_base = m_r2 - base_scores.loc[sub["split_index"]].to_numpy(dtype=float)
        diff_km = m_r2 - km_scores.loc[sub["split_index"]].to_numpy(dtype=float)

        beats_base = int(np.sum(diff_base > 0.0))
        beats_km = int(np.sum(diff_km > 0.0))

        row: Dict[str, Any] = {
            "experiment": experiment_id,
            "model": model_name,
            "n_folds": len(sub),
            "r2_h_mean": float(np.mean(m_r2)),
            "r2_h_std": float(np.std(m_r2, ddof=1)),
            "r2_h_min": float(np.min(m_r2)),
            "r2_h_max": float(np.max(m_r2)),
            "hellinger_dist_mean": float(sub["mean_hellinger_dist"].mean()),
            "hellinger_dist_std": float(sub["mean_hellinger_dist"].std(ddof=1)),
            "hellinger_dist_min": float(sub["mean_hellinger_dist"].min()),
            "hellinger_dist_max": float(sub["mean_hellinger_dist"].max()),
            "hellinger_sq_err_school_mean": float(sub["hellinger_sq_err_per_school"].mean()),
            "hellinger_sq_err_school_std": float(sub["hellinger_sq_err_per_school"].std(ddof=1)),
            "hellinger_coord_mse_mean": float(sub["hellinger_coord_mse"].mean()),
            "hellinger_coord_mse_std": float(sub["hellinger_coord_mse"].std(ddof=1)),
            "macro_band_mae_mean": float(sub["macro_band_mae"].mean()),
            "macro_band_mae_std": float(sub["macro_band_mae"].std(ddof=1)),
            "weighted_r2_h_mean": float(sub["weighted_r2_h"].mean()),
            "weighted_r2_h_std": float(sub["weighted_r2_h"].std(ddof=1)),
            "weighted_hellinger_dist_mean": float(sub["weighted_hellinger_dist"].mean()),
            "delta_r2_vs_mean_baseline_mean": float(np.mean(diff_base)),
            "delta_r2_vs_mean_baseline_std": float(np.std(diff_base, ddof=1)),
            "delta_r2_vs_kmeans_mean": float(np.mean(diff_km)),
            "delta_r2_vs_kmeans_std": float(np.std(diff_km, ddof=1)),
            "delta_r2_vs_kmeans_min": float(np.min(diff_km)),
            "delta_r2_vs_kmeans_max": float(np.max(diff_km)),
            "folds_beating_mean_baseline": beats_base,
            "folds_beating_kmeans": beats_km,
            "total_zero_fallbacks": int(sub["n_zero_fallbacks"].sum()),
        }

        if has_region_only and reg_only_scores is not None:
            diff_reg = m_r2 - reg_only_scores.loc[sub["split_index"]].to_numpy(dtype=float)
            row["delta_r2_vs_region_only_mean"] = float(np.mean(diff_reg))
            row["delta_r2_vs_region_only_std"] = float(np.std(diff_reg, ddof=1))
            row["folds_beating_region_only"] = int(np.sum(diff_reg > 0.0))

        summary_rows.append(row)

        for b in band_short_names:
            band_error_rows.append(
                {
                    "experiment": experiment_id,
                    "model": model_name,
                    "band": b,
                    "mae_mean": float(sub[f"mae_{b}"].mean()),
                    "mae_std": float(sub[f"mae_{b}"].std(ddof=1)),
                    "mae_min": float(sub[f"mae_{b}"].min()),
                    "mae_max": float(sub[f"mae_{b}"].max()),
                    "rmse_mean": float(sub[f"rmse_{b}"].mean()),
                    "rmse_std": float(sub[f"rmse_{b}"].std(ddof=1)),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    band_errors_df = pd.DataFrame(band_error_rows)

    # Log headline results for primary spline vs K-Means
    sp_row = summary_df.loc[summary_df["model"] == primary_spline_model].iloc[0]
    km_row = summary_df.loc[summary_df["model"] == kmeans_model_name].iloc[0]
    logger.info(
        "%s headline | %s R^2_H=%.5f (SD=%.5f) vs %s R^2_H=%.5f (SD=%.5f) | "
        "Delta R^2_H=%+.5f | Spline beats K-Means in %d/%d folds.",
        experiment_id,
        primary_spline_model,
        sp_row["r2_h_mean"],
        sp_row["r2_h_std"],
        kmeans_model_name,
        km_row["r2_h_mean"],
        km_row["r2_h_std"],
        sp_row["delta_r2_vs_kmeans_mean"],
        int(sp_row["folds_beating_kmeans"]),
        int(sp_row["n_folds"]),
    )

    return fold_df, summary_df, band_errors_df, oof_df


# ---------------------------------------------------------------------------
# Diagnostics, Tables, and Optional Legacy Artifact Check
# ---------------------------------------------------------------------------


def build_agl_distribution_table(
    df_full: pd.DataFrame,
    region_col: str,
) -> pd.DataFrame:
    """Summarize AGL distribution overall and by region, including boundary zeros/ones."""
    rows: List[Dict[str, Any]] = []

    def summarize_slice(label: str, sub: pd.DataFrame) -> Dict[str, Any]:
        agl = sub["p_AGL"].to_numpy(dtype=float)
        n = len(agl)
        n_zero = int(np.sum(agl <= EPSILON))
        n_one = int(np.sum((1.0 - agl) <= EPSILON))
        return {
            "scope": label,
            "n_schools": n,
            "agl_min": float(np.min(agl)),
            "agl_q25": float(np.percentile(agl, 25)),
            "agl_median": float(np.median(agl)),
            "agl_q75": float(np.percentile(agl, 75)),
            "agl_max": float(np.max(agl)),
            "agl_mean": float(np.mean(agl)),
            "agl_std": float(np.std(agl, ddof=1)) if n > 1 else 0.0,
            "n_unique_agl_values": int(pd.Series(np.round(agl, 8)).nunique()),
            "n_agl_zero": n_zero,
            "pct_agl_zero": 100.0 * n_zero / max(n, 1),
            "n_agl_one": n_one,
            "pct_agl_one": 100.0 * n_one / max(n, 1),
            "n_excluded_from_conditional": n_one,
            "n_retained_in_conditional": n - n_one,
        }

    rows.append(summarize_slice("ALL_COHORT_SCHOOLS", df_full))
    for reg_name, grp in df_full.groupby(region_col, sort=True):
        rows.append(summarize_slice(str(reg_name), grp))

    return pd.DataFrame(rows)


def build_cohort_summary_table(audit_info: Dict[str, Any]) -> pd.DataFrame:
    """Create a structured cohort accounting table."""
    n_raw = audit_info["n_raw_rows"]
    n_valid = audit_info["n_valid_pre_cutoff"]
    n_full = audit_info["n_full_cohort"]
    n_cond = audit_info["n_conditional_cohort"]
    min_n = audit_info["min_n_cutoff"]

    stages = [
        {
            "stage_order": 1,
            "stage_name": "raw_input_rows",
            "description": "Total rows in source dataset before validation",
            "n_schools": n_raw,
            "n_excluded_at_stage": 0,
            "pct_of_raw": 100.0,
        },
        {
            "stage_order": 2,
            "stage_name": "valid_composition_rows",
            "description": "Rows with numeric counts, valid region labels, and valid 5-band composition sums",
            "n_schools": n_valid,
            "n_excluded_at_stage": n_raw - n_valid,
            "pct_of_raw": 100.0 * n_valid / max(n_raw, 1),
        },
        {
            "stage_order": 3,
            "stage_name": "experiment_a_full_cohort",
            "description": f"Primary analysis cohort (n_test_takers >= {min_n})",
            "n_schools": n_full,
            "n_excluded_at_stage": audit_info["n_excluded_below_min_n"],
            "pct_of_raw": 100.0 * n_full / max(n_raw, 1),
        },
        {
            "stage_order": 4,
            "stage_name": "experiment_bc_conditional_cohort",
            "description": "Conditional 4-band cohort (excludes p_AGL == 1.0 where 1 - p_AGL == 0)",
            "n_schools": n_cond,
            "n_excluded_at_stage": audit_info["n_excluded_agl_equals_1"],
            "pct_of_raw": 100.0 * n_cond / max(n_raw, 1),
        },
    ]
    return pd.DataFrame(stages)


def inspect_legacy_kmeans_assignments(
    legacy_path: Path,
    df_full: pd.DataFrame,
    kmeans_k: int,
    random_state: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """
    Optionally inspect the prior Hellinger K-Means assignment CSV without depending on it
    or assuming its column names or identifier format.
    """
    if not legacy_path.exists() or not legacy_path.is_file():
        logger.info(
            "Optional legacy K-Means file not found at '%s'; skipping supplementary check.",
            legacy_path,
        )
        return {"present": False, "path": str(legacy_path)}

    try:
        leg_df = pd.read_csv(legacy_path)
        candidate_cluster_cols = [
            c
            for c in leg_df.columns
            if leg_df[c].dropna().nunique() == kmeans_k
            and ("cluster" in c.lower() or "label" in c.lower() or "assign" in c.lower() or "k" in c.lower())
        ]
        if not candidate_cluster_cols:
            candidate_cluster_cols = [
                c for c in leg_df.columns if leg_df[c].dropna().nunique() == kmeans_k
            ]

        info: Dict[str, Any] = {
            "present": True,
            "path": str(legacy_path),
            "n_rows": int(len(leg_df)),
            "columns": list(leg_df.columns),
            "detected_cluster_columns": candidate_cluster_cols,
        }

        if len(leg_df) == len(df_full) and candidate_cluster_cols:
            col = candidate_cluster_cols[0]
            h_full = proportions_to_hellinger(
                df_full[[f"p_{s}" for s in FULL_BAND_SHORT]].to_numpy(dtype=float)
            )
            km = KMeans(n_clusters=kmeans_k, n_init=20, random_state=random_state).fit(h_full)
            ari = float(adjusted_rand_score(leg_df[col].to_numpy(), km.labels_))
            info["row_aligned_ari_with_fresh_full_kmeans"] = ari
            logger.info(
                "Legacy K-Means file inspected (%d rows, column '%s'); ARI vs fresh K=%d fit = %.5f.",
                len(leg_df),
                col,
                kmeans_k,
                ari,
            )
        else:
            logger.info(
                "Legacy K-Means file inspected (%d rows vs %d cohort rows); schema logged without row alignment.",
                len(leg_df),
                len(df_full),
            )
        return info
    except Exception as exc:
        logger.warning("Could not parse optional legacy K-Means file '%s': %s", legacy_path, exc)
        return {"present": True, "path": str(legacy_path), "error": str(exc)}


# ---------------------------------------------------------------------------
# Visualization Suite
# ---------------------------------------------------------------------------


def plot_model_comparison(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    model_order: List[str],
    label_map: Dict[str, str],
    kmeans_model_name: str,
    title: str,
    out_path: Path,
) -> None:
    """Create a 2-panel comparison of held-out R^2_H and Hellinger distance across models."""
    ordered = [m for m in model_order if m in summary_df["model"].values]
    sub_sum = summary_df.set_index("model").loc[ordered].reset_index()

    y_pos = np.arange(len(ordered))
    labels = [label_map.get(m, m) for m in ordered]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    rng = np.random.default_rng(42)

    # Panel 1: Out-of-sample Hellinger R^2_H
    ax = axes[0]
    r2_means = sub_sum["r2_h_mean"].to_numpy()
    r2_stds = sub_sum["r2_h_std"].to_numpy()
    colors = [
        "#2b5c8f" if "spline" in m else ("#d95f02" if "kmeans" in m else "#6c757d")
        for m in ordered
    ]

    ax.barh(y_pos, r2_means, xerr=r2_stds, color=colors, alpha=0.82, capsize=3, height=0.62)
    for idx, m in enumerate(ordered):
        pts = fold_df.loc[fold_df["model"] == m, "r2_h"].to_numpy()
        jitter = rng.uniform(-0.16, 0.16, size=len(pts))
        ax.scatter(pts, np.full_like(pts, y_pos[idx]) + jitter, color="#111111", alpha=0.35, s=14, zorder=4)

    km_r2 = float(sub_sum.loc[sub_sum["model"] == kmeans_model_name, "r2_h_mean"].iloc[0])
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.1, label="Train Mean Baseline (0.0)")
    ax.axvline(km_r2, color="#d95f02", linestyle="--", linewidth=1.2, label=f"K-Means Mean ({km_r2:.4f})")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Held-out Hellinger-space $R^2_H$ (higher is better)", fontsize=10)
    ax.set_title("Out-of-Sample Variance Explained ($R^2_H$)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Mean Hellinger Distance
    ax2 = axes[1]
    hd_means = sub_sum["hellinger_dist_mean"].to_numpy()
    hd_stds = sub_sum["hellinger_dist_std"].to_numpy()
    ax2.barh(y_pos, hd_means, xerr=hd_stds, color=colors, alpha=0.82, capsize=3, height=0.62)
    for idx, m in enumerate(ordered):
        pts = fold_df.loc[fold_df["model"] == m, "mean_hellinger_dist"].to_numpy()
        jitter = rng.uniform(-0.16, 0.16, size=len(pts))
        ax2.scatter(pts, np.full_like(pts, y_pos[idx]) + jitter, color="#111111", alpha=0.35, s=14, zorder=4)

    km_hd = float(sub_sum.loc[sub_sum["model"] == kmeans_model_name, "hellinger_dist_mean"].iloc[0])
    ax2.axvline(km_hd, color="#d95f02", linestyle="--", linewidth=1.2, label=f"K-Means Mean ({km_hd:.4f})")
    ax2.set_xlabel("Mean Held-out Hellinger Distance $d_H$ (lower is better)", fontsize=10)
    ax2.set_title("Out-of-Sample Hellinger Distance ($d_H$)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_spline_knot_sensitivity(
    knot_df: pd.DataFrame,
    full_summary_df: pd.DataFrame,
    cond_summary_df: pd.DataFrame,
    kmeans_model_name: str,
    out_path: Path,
) -> None:
    """Plot R^2_H across spline knot counts for both full and conditional compositions."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    panels = [
        (axes[0], "Experiment A: Full 5-Band Composition", "full_5_band", full_summary_df),
        (axes[1], "Experiment B: Conditional 4-Band Composition", "conditional_4_band", cond_summary_df),
    ]

    for ax, panel_title, exp_tag, sum_df in panels:
        sub = knot_df.loc[knot_df["experiment_type"] == exp_tag].sort_values("n_knots")
        knots = sub["n_knots"].to_numpy()
        means = sub["r2_h_mean"].to_numpy()
        stds = sub["r2_h_std"].to_numpy()
        mins = sub["r2_h_min"].to_numpy()
        maxs = sub["r2_h_max"].to_numpy()

        ax.errorbar(
            knots,
            means,
            yerr=stds,
            fmt="-o",
            color="#2b5c8f",
            linewidth=2.0,
            markersize=7,
            capsize=4,
            label="AGL Cubic Spline (mean Â± SD)",
        )
        ax.fill_between(knots, mins, maxs, color="#2b5c8f", alpha=0.14, label="Minâ€“Max across folds")

        lin_val = float(sum_df.loc[sum_df["model"] == "agl_linear", "r2_h_mean"].iloc[0])
        poly3_val = float(sum_df.loc[sum_df["model"] == "agl_poly_deg3", "r2_h_mean"].iloc[0])
        km_val = float(sum_df.loc[sum_df["model"] == kmeans_model_name, "r2_h_mean"].iloc[0])

        ax.axhline(poly3_val, color="#1b9e77", linestyle="-.", linewidth=1.2, label=f"AGL Poly deg 3 ({poly3_val:.4f})")
        ax.axhline(lin_val, color="#7570b3", linestyle=":", linewidth=1.3, label=f"AGL Linear ({lin_val:.4f})")
        ax.axhline(km_val, color="#d95f02", linestyle="--", linewidth=1.2, label=f"K-Means K=2 ({km_val:.4f})")

        ax.set_xticks(knots)
        ax.set_xlabel("Number of Quantile Spline Knots", fontsize=10)
        ax.set_ylabel("Held-out Hellinger-space $R^2_H$", fontsize=10)
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Spline Knot Sensitivity: Full vs. Conditional Composition", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_agl_conditional_band_relationships(
    df_cond: pd.DataFrame,
    oof_cond_df: pd.DataFrame,
    primary_spline_model: str,
    out_path: Path,
) -> None:
    """
    Plot observed conditional non-AGL proportions against p_AGL for each of the
    four non-AGL bands, overlaid with binned observed means and fitted spline predictions.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), sharex=True)
    axes_flat = axes.ravel()

    x_obs = df_cond["p_AGL"].to_numpy(dtype=float)
    # Create 15 equal-count quantile bins for binned observed means
    n_bins = min(15, max(5, int(pd.Series(x_obs).nunique() // 3)))
    bins = pd.qcut(x_obs, q=n_bins, duplicates="drop")

    # Average out-of-fold spline predictions per school across repeats
    oof_school_means = (
        oof_cond_df.groupby("original_row_index", as_index=False)
        .agg(
            p_AGL=("p_AGL", "first"),
            **{
                f"pred_{b}": (f"pred_{primary_spline_model}_{b}", "mean")
                for b in NON_AGL_BAND_SHORT
            },
        )
        .sort_values("p_AGL")
    )

    for j, (short, label) in enumerate(zip(NON_AGL_BAND_SHORT, NON_AGL_BAND_LABELS)):
        ax = axes_flat[j]
        y_obs = df_cond[f"q_{short}"].to_numpy(dtype=float)

        ax.scatter(
            x_obs,
            y_obs,
            color="#7f8c8d",
            alpha=0.14,
            s=10,
            edgecolors="none",
            label="Observed schools",
        )

        # Binned observed means +/- 1 SE
        bin_df = pd.DataFrame({"bin": bins, "x": x_obs, "y": y_obs})
        binned = bin_df.groupby("bin", observed=True).agg(
            x_mean=("x", "mean"),
            y_mean=("y", "mean"),
            y_se=("y", lambda s: float(np.std(s, ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0),
        )
        ax.errorbar(
            binned["x_mean"],
            binned["y_mean"],
            yerr=binned["y_se"],
            fmt="o",
            color="#111111",
            markersize=4.5,
            capsize=2.5,
            linewidth=1.0,
            zorder=4,
            label="Quantile-binned observed mean (Â±1 SE)",
        )

        # Out-of-fold spline curve (smoothed across sorted p_AGL)
        x_curve = oof_school_means["p_AGL"].to_numpy()
        y_curve = oof_school_means[f"pred_{short}"].to_numpy()
        ax.plot(
            x_curve,
            y_curve,
            color="#d95f02",
            linewidth=2.2,
            zorder=5,
            label=f"Out-of-fold {primary_spline_model} fit",
        )

        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f"Conditional Proportion $q_{{{short}}}$", fontsize=9.5)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        if j >= 2:
            ax.set_xlabel("School At Grade Level Proportion ($p_{AGL}$)", fontsize=9.5)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Descriptive Relationship Between $p_{AGL}$ and Conditional Non-AGL Band Proportions ($p_{AGL} < 1.0$)\n"
        "Note: Cross-sectional descriptive association only; does not represent causal effects.",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_regional_model_comparison(
    cond_summary_df: pd.DataFrame,
    df_cond: pd.DataFrame,
    region_col: str,
    primary_spline_model: str,
    primary_region_spline_model: str,
    kmeans_model_name: str,
    out_path: Path,
) -> None:
    """Plot regional control comparison on Experiment B/C and regional AGL distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: Model comparison for regional controls
    ax = axes[0]
    target_models = [
        "train_mean_baseline",
        kmeans_model_name,
        "agl_linear",
        primary_spline_model,
        "region_only",
        "region_plus_agl_linear",
        primary_region_spline_model,
    ]
    labels_dict = {
        "train_mean_baseline": "Train Mean Baseline",
        kmeans_model_name: "Hellinger K-Means (K=2)",
        "agl_linear": "AGL Linear Only",
        primary_spline_model: "AGL Spline Only (5 knots)",
        "region_only": "Region Only",
        "region_plus_agl_linear": "Region + AGL Linear",
        primary_region_spline_model: "Region + AGL Spline (5 knots)",
    }
    present = [m for m in target_models if m in cond_summary_df["model"].values]
    sub = cond_summary_df.set_index("model").loc[present].reset_index()

    y_pos = np.arange(len(present))
    colors = [
        "#2b5c8f" if "region_plus" in m else ("#1b9e77" if m == "region_only" else "#7570b3")
        for m in present
    ]
    ax.barh(
        y_pos,
        sub["r2_h_mean"],
        xerr=sub["r2_h_std"],
        color=colors,
        alpha=0.85,
        capsize=3,
        height=0.6,
    )
    for idx, row in sub.iterrows():
        ax.text(
            max(row["r2_h_mean"], 0.0) + row["r2_h_std"] + 0.004,
            idx,
            f"{row['r2_h_mean']:.4f}",
            va="center",
            fontsize=8.5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels_dict.get(m, m) for m in present], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Held-out Conditional 4-Band $R^2_H$ (mean Â± SD)", fontsize=9.5)
    ax.set_title("Incremental Explanatory Value: Region vs. AGL", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    x_max = float((sub["r2_h_mean"] + sub["r2_h_std"]).max())
    ax.set_xlim(min(-0.03, float((sub["r2_h_mean"] - sub["r2_h_std"]).min()) - 0.02), x_max + 0.045)

    # Right panel: AGL distribution by region
    ax2 = axes[1]
    regions_sorted = sorted(df_cond[region_col].unique())
    data_by_reg = [
        df_cond.loc[df_cond[region_col] == r, "p_AGL"].to_numpy(dtype=float)
        for r in regions_sorted
    ]
    try:
        bp = ax2.boxplot(
            data_by_reg,
            tick_tick_labels=regions_sorted,
            patch_artist=True,
            vert=True,
            widths=0.5,
        )
    except TypeError:
        bp = ax2.boxplot(
            data_by_reg,
            tick_labels=regions_sorted,
            patch_artist=True,
            vert=True,
            widths=0.5,
        )
    for patch in bp["boxes"]:
        patch.set_facecolor("#8da0cb")
        patch.set_alpha(0.75)
    for median_line in bp["medians"]:
        median_line.set_color("#111111")
        median_line.set_linewidth(1.6)

    ax2.set_ylabel("School At Grade Level Proportion ($p_{AGL}$)", fontsize=9.5)
    ax2.set_title("School $p_{AGL}$ Distribution by Region", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Regional Confounding Control Analysis (Experiment C)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_prediction_error_comparison(
    full_band_err_df: pd.DataFrame,
    cond_band_err_df: pd.DataFrame,
    primary_spline_model: str,
    primary_region_spline_model: str,
    kmeans_model_name: str,
    out_path: Path,
) -> None:
    """Plot per-band MAE on the original proportion scale for Experiment A and Experiment B/C."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Left panel: Experiment A (Full 5 bands)
    ax = axes[0]
    models_a = ["train_mean_baseline", kmeans_model_name, "agl_linear", primary_spline_model]
    labels_a = ["Train Mean", "K-Means (K=2)", "AGL Linear", "AGL Spline (5k)"]
    colors_a = ["#7f8c8d", "#d95f02", "#7570b3", "#2b5c8f"]
    x = np.arange(len(FULL_BAND_SHORT))
    width = 0.19

    for idx, (m, lbl, col) in enumerate(zip(models_a, labels_a, colors_a)):
        sub = full_band_err_df.loc[full_band_err_df["model"] == m].set_index("band").loc[FULL_BAND_SHORT]
        ax.bar(
            x + (idx - 1.5) * width,
            sub["mae_mean"],
            width=width,
            yerr=sub["mae_std"],
            capsize=2,
            color=col,
            alpha=0.88,
            label=lbl,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(FULL_BAND_SHORT, fontsize=9.5)
    ax.set_ylabel("Held-out Mean Absolute Error (proportion scale)", fontsize=9.5)
    ax.set_title("Experiment A: Full 5-Band Per-Band MAE", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    # Right panel: Experiment B/C (Conditional 4 bands)
    ax2 = axes[1]
    models_b = [
        "train_mean_baseline",
        kmeans_model_name,
        primary_spline_model,
        "region_only",
        primary_region_spline_model,
    ]
    labels_b = ["Train Mean", "K-Means (K=2)", "AGL Spline (5k)", "Region Only", "Region + Spline"]
    colors_b = ["#7f8c8d", "#d95f02", "#2b5c8f", "#1b9e77", "#e7298a"]
    x2 = np.arange(len(NON_AGL_BAND_SHORT))
    width2 = 0.16

    for idx, (m, lbl, col) in enumerate(zip(models_b, labels_b, colors_b)):
        sub = cond_band_err_df.loc[cond_band_err_df["model"] == m].set_index("band").loc[NON_AGL_BAND_SHORT]
        ax2.bar(
            x2 + (idx - 2.0) * width2,
            sub["mae_mean"],
            width=width2,
            yerr=sub["mae_std"],
            capsize=2,
            color=col,
            alpha=0.88,
            label=lbl,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"q_{b}" for b in NON_AGL_BAND_SHORT], fontsize=9.5)
    ax2.set_ylabel("Held-out Mean Absolute Error (conditional scale)", fontsize=9.5)
    ax2.set_title("Experiment B/C: Conditional 4-Band Per-Band MAE", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("Per-Band Out-of-Sample Prediction Error Comparison", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Scientific Interpretation Evaluator (Data-Driven, Non-Forced)
# ---------------------------------------------------------------------------


def evaluate_scientific_outcomes(
    full_summary_df: pd.DataFrame,
    cond_summary_df: pd.DataFrame,
    knot_df: pd.DataFrame,
    primary_spline_model: str,
    primary_region_spline_model: str,
    kmeans_model_name: str,
) -> Dict[str, Any]:
    """
    Compute transparent, data-driven diagnostic comparisons across all five required
    interpretive questions without forcing a predetermined conclusion.
    """
    f_idx = full_summary_df.set_index("model")
    c_idx = cond_summary_df.set_index("model")

    full_sp_r2 = float(f_idx.loc[primary_spline_model, "r2_h_mean"])
    full_km_r2 = float(f_idx.loc[kmeans_model_name, "r2_h_mean"])
    full_lin_r2 = float(f_idx.loc["agl_linear", "r2_h_mean"])
    full_p3_r2 = float(f_idx.loc["agl_poly_deg3", "r2_h_mean"])
    full_advantage_over_km = full_sp_r2 - full_km_r2

    cond_sp_r2 = float(c_idx.loc[primary_spline_model, "r2_h_mean"])
    cond_km_r2 = float(c_idx.loc[kmeans_model_name, "r2_h_mean"])
    cond_lin_r2 = float(c_idx.loc["agl_linear", "r2_h_mean"])
    cond_p3_r2 = float(c_idx.loc["agl_poly_deg3", "r2_h_mean"])
    cond_advantage_over_km = cond_sp_r2 - cond_km_r2

    reg_only_r2 = float(c_idx.loc["region_only", "r2_h_mean"])
    reg_agl_lin_r2 = float(c_idx.loc["region_plus_agl_linear", "r2_h_mean"])
    reg_agl_sp_r2 = float(c_idx.loc[primary_region_spline_model, "r2_h_mean"])

    # Percentage change in spline-over-KMeans R^2 gap after removing part-whole AGL coupling
    if abs(full_advantage_over_km) > EPSILON:
        pct_change_in_km_gap = (
            (cond_advantage_over_km - full_advantage_over_km) / abs(full_advantage_over_km)
        ) * 100.0
    else:
        pct_change_in_km_gap = float("nan")

    # Knot sensitivity range
    full_knots = knot_df.loc[knot_df["experiment_type"] == "full_5_band", "r2_h_mean"]
    cond_knots = knot_df.loc[knot_df["experiment_type"] == "conditional_4_band", "r2_h_mean"]
    full_knot_spread = float(full_knots.max() - full_knots.min()) if len(full_knots) > 0 else 0.0
    cond_knot_spread = float(cond_knots.max() - cond_knots.min()) if len(cond_knots) > 0 else 0.0

    observations: List[str] = []

    # Check Outcome 1 vs Outcome 2
    if cond_advantage_over_km <= 0.01 or cond_sp_r2 <= 0.02:
        observations.append(
            "Outcome 1 supported: Removing p_AGL from the target reduces or eliminates the spline's "
            f"advantage over K-Means (full delta R^2_H = {full_advantage_over_km:+.5f} vs. "
            f"conditional delta R^2_H = {cond_advantage_over_km:+.5f}), indicating that the apparent "
            "five-band advantage was largely driven by part-whole coupling."
        )
    else:
        observations.append(
            "Outcome 2 supported: Even after removing p_AGL from the target, the conditional AGL spline "
            f"retains positive out-of-sample explanatory power (conditional R^2_H = {cond_sp_r2:.5f}, "
            f"delta vs. K-Means = {cond_advantage_over_km:+.5f}, beating K-Means in "
            f"{int(c_idx.loc[primary_spline_model, 'folds_beating_kmeans'])}/{int(c_idx.loc[primary_spline_model, 'n_folds'])} folds)."
        )

    # Check Outcome 3 (Regional control)
    incremental_agl_beyond_region = reg_agl_sp_r2 - reg_only_r2
    observations.append(
        f"Regional control check (Outcome 3): Region alone achieves conditional R^2_H = {reg_only_r2:.5f}, "
        f"AGL spline alone achieves {cond_sp_r2:.5f}, and Region + AGL spline achieves {reg_agl_sp_r2:.5f} "
        f"(incremental gain from adding AGL spline to Region = {incremental_agl_beyond_region:+.5f})."
    )

    # Check Outcome 4 (Spline nonlinearity vs linear/poly)
    cond_gain_over_linear = cond_sp_r2 - cond_lin_r2
    cond_gain_over_poly3 = cond_sp_r2 - cond_p3_r2
    observations.append(
        f"Nonlinearity check (Outcome 4): On the conditional 4-band target, the spline differs from "
        f"AGL linear by {cond_gain_over_linear:+.5f} R^2_H and from degree-3 polynomial by "
        f"{cond_gain_over_poly3:+.5f} R^2_H."
    )

    # Check Outcome 5 (Knot and fold stability)
    observations.append(
        f"Stability check (Outcome 5): Across tested knot counts, mean R^2_H varies by {full_knot_spread:.5f} "
        f"(full 5-band) and {cond_knot_spread:.5f} (conditional 4-band); cross-fold SD is "
        f"{float(f_idx.loc[primary_spline_model, 'r2_h_std']):.5f} (full) and "
        f"{float(c_idx.loc[primary_spline_model, 'r2_h_std']):.5f} (conditional)."
    )

    return {
        "full_5band_spline_r2_h": full_sp_r2,
        "full_5band_kmeans_r2_h": full_km_r2,
        "full_5band_spline_minus_kmeans_r2_h": full_advantage_over_km,
        "conditional_4band_spline_r2_h": cond_sp_r2,
        "conditional_4band_kmeans_r2_h": cond_km_r2,
        "conditional_4band_spline_minus_kmeans_r2_h": cond_advantage_over_km,
        "pct_change_in_spline_vs_kmeans_gap_when_conditioning": pct_change_in_km_gap,
        "conditional_region_only_r2_h": reg_only_r2,
        "conditional_region_plus_agl_linear_r2_h": reg_agl_lin_r2,
        "conditional_region_plus_agl_spline_r2_h": reg_agl_sp_r2,
        "incremental_r2_h_agl_spline_beyond_region": incremental_agl_beyond_region,
        "conditional_spline_minus_linear_r2_h": cond_gain_over_linear,
        "conditional_spline_minus_poly3_r2_h": cond_gain_over_poly3,
        "full_knot_r2_h_spread": full_knot_spread,
        "conditional_knot_r2_h_spread": cond_knot_spread,
        "diagnostic_findings": observations,
        "methodological_caveats": [
            "Repeated cross-validation folds (n_splits x n_repeats) share training and test observations "
            "and are not independent samples; conventional p-values assuming fold independence are omitted.",
            "Predictive R^2_H on conditional subcompositions reflects cross-sectional descriptive association, "
            "not causal effects of learner instruction or school interventions.",
            "Strong predictive performance by a continuous AGL spline does not validate discrete unsupervised "
            "clusters or prove that schools form natural discrete typologies.",
        ],
    }


# ---------------------------------------------------------------------------
# Command-Line Interface and Main Orchestration
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the continuous AGL spline model against Hellinger K-Means on CRLA 2025-2026."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/CRLA_2025_2026.csv",
        help="Path to input CRLA CSV dataset (default: data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/descriptive_utility/04_agl_spline_validation",
        help="Root directory for timestamped experiment outputs.",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=12,
        help="Minimum n_test_takers inclusion threshold (default: 12).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of stratified CV folds per repeat (default: 5).",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=5,
        help="Number of CV repeats (default: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for CV splits and K-Means initialization (default: 42).",
    )
    parser.add_argument(
        "--kmeans-k",
        type=int,
        default=2,
        help="Number of clusters K for Hellinger K-Means baseline (default: 2).",
    )
    parser.add_argument(
        "--spline-knots",
        type=int,
        nargs="+",
        default=[4, 5, 7],
        help="Knot counts to evaluate for cubic quantile splines (default: 4 5 7).",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1e-3,
        help="L2 regularization strength alpha for Ridge models (default: 1e-3).",
    )
    parser.add_argument(
        "--legacy-assignments",
        type=str,
        default=DEFAULT_LEGACY_ASSIGNMENTS,
        help="Optional path to prior K-Means cluster_assignments.csv for non-blocking diagnostics.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a complete end-to-end validation test on synthetic CRLA-like data.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.min_n < 1:
        raise ValueError("--min-n must be >= 1.")
    if args.n_splits < 2:
        raise ValueError("--n-splits must be >= 2.")
    if args.n_repeats < 1:
        raise ValueError("--n-repeats must be >= 1.")
    if args.kmeans_k < 2:
        raise ValueError("--kmeans-k must be >= 2.")
    if args.ridge_alpha < 0.0:
        raise ValueError("--ridge-alpha must be >= 0.0.")

    spline_knots = sorted(set(int(k) for k in args.spline_knots))
    if not spline_knots or min(spline_knots) < 2:
        raise ValueError("--spline-knots must contain integers >= 2.")

    primary_knot = 5 if 5 in spline_knots else spline_knots[len(spline_knots) // 2]
    primary_spline_model = f"agl_spline_k{primary_knot}"
    primary_region_spline_model = f"region_plus_agl_spline_k{primary_knot}"
    kmeans_model_name = f"hellinger_kmeans_k{args.kmeans_k}"

    output_root = Path(args.output_root)
    run_dir, run_stamp, logger = setup_run_environment(output_root)
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"

    logger.info("Initialized run directory: %s", run_dir)
    logger.info(
        "Configuration: self_test=%s, min_n=%d, cv=%dx%d, seed=%d, kmeans_k=%d, knots=%s, ridge_alpha=%g",
        args.self_test,
        args.min_n,
        args.n_splits,
        args.n_repeats,
        args.random_state,
        args.kmeans_k,
        spline_knots,
        args.ridge_alpha,
    )

    # Load input dataset or generate synthetic self-test data
    data_path = Path(args.data)
    if args.self_test:
        logger.info("Running in --self-test mode with synthetic CRLA-like dataset (N=600).")
        raw_df = generate_synthetic_crla_dataset(random_state=args.random_state)
        input_source_label = "SYNTHETIC_SELF_TEST"
        input_sha256 = None
    else:
        if not data_path.exists() or not data_path.is_file():
            raise FileNotFoundError(
                f"Input dataset not found at '{data_path}'. "
                "Provide a valid CSV via --data or run with --self-test."
            )
        logger.info("Loading dataset from '%s'...", data_path)
        raw_df = pd.read_csv(data_path)
        input_source_label = str(data_path)
        input_sha256 = compute_sha256(data_path)

    # Validate inputs and construct Experiment A and Experiment B/C cohorts
    df_full, df_cond, region_col, id_col, audit_info = load_and_validate_dataset(
        raw_df=raw_df,
        min_n=args.min_n,
        n_splits=args.n_splits,
        logger=logger,
    )

    # Save cohort summary and AGL distribution diagnostics
    cohort_summary_df = build_cohort_summary_table(audit_info)
    cohort_summary_df.to_csv(tables_dir / "cohort_summary.csv", index=False)

    agl_dist_df = build_agl_distribution_table(df_full, region_col=region_col)
    agl_dist_df.to_csv(tables_dir / "agl_distribution.csv", index=False)

    # Optional non-blocking check of legacy K-Means assignments
    legacy_info = (
        {"present": False, "skipped_in_self_test": True}
        if args.self_test
        else inspect_legacy_kmeans_assignments(
            legacy_path=Path(args.legacy_assignments),
            df_full=df_full,
            kmeans_k=args.kmeans_k,
            random_state=args.random_state,
            logger=logger,
        )
    )

    # Define candidate model lists
    base_models = (
        [
            "train_mean_baseline",
            "agl_linear",
            "agl_poly_deg2",
            "agl_poly_deg3",
        ]
        + [f"agl_spline_k{k}" for k in spline_knots]
        + [kmeans_model_name]
    )

    conditional_and_region_models = base_models + [
        "region_only",
        "region_plus_agl_linear",
        primary_region_spline_model,
    ]

    # -----------------------------------------------------------------------
    # Experiment A: Fair Full 5-Band Composition Comparison
    # -----------------------------------------------------------------------
    full_prop_cols = [f"p_{s}" for s in FULL_BAND_SHORT]
    full_fold_df, full_summary_df, full_band_err_df, oof_full_df = run_repeated_stratified_cv(
        df=df_full,
        experiment_id="experiment_a_full_5band",
        prop_cols=full_prop_cols,
        band_short_names=FULL_BAND_SHORT,
        region_col=region_col,
        id_col=id_col,
        model_names=base_models,
        primary_spline_model=primary_spline_model,
        kmeans_model_name=kmeans_model_name,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        random_state=args.random_state,
        kmeans_k=args.kmeans_k,
        ridge_alpha=args.ridge_alpha,
        logger=logger,
    )

    # -----------------------------------------------------------------------
    # Experiment B & C: Conditional 4-Band Composition & Regional Controls
    # -----------------------------------------------------------------------
    cond_prop_cols = [f"q_{s}" for s in NON_AGL_BAND_SHORT]
    cond_fold_df, cond_summary_df, cond_band_err_df, oof_cond_df = run_repeated_stratified_cv(
        df=df_cond,
        experiment_id="experiment_bc_conditional_4band",
        prop_cols=cond_prop_cols,
        band_short_names=NON_AGL_BAND_SHORT,
        region_col=region_col,
        id_col=id_col,
        model_names=conditional_and_region_models,
        primary_spline_model=primary_spline_model,
        kmeans_model_name=kmeans_model_name,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        random_state=args.random_state,
        kmeans_k=args.kmeans_k,
        ridge_alpha=args.ridge_alpha,
        logger=logger,
    )

    # -----------------------------------------------------------------------
    # Build Consolidated Comparison Tables
    # -----------------------------------------------------------------------
    # 1. Spline knot sensitivity table
    knot_rows: List[Dict[str, Any]] = []
    for k in spline_knots:
        m_name = f"agl_spline_k{k}"
        for exp_tag, sum_df in [
            ("full_5_band", full_summary_df),
            ("conditional_4_band", cond_summary_df),
        ]:
            r = sum_df.loc[sum_df["model"] == m_name].iloc[0].to_dict()
            r["experiment_type"] = exp_tag
            r["n_knots"] = k
            knot_rows.append(r)
    knot_df = pd.DataFrame(knot_rows)

    # 2. Regional model comparison table (Experiment B vs C)
    regional_models = [
        "train_mean_baseline",
        kmeans_model_name,
        "agl_linear",
        primary_spline_model,
        "region_only",
        "region_plus_agl_linear",
        primary_region_spline_model,
    ]
    regional_comp_df = cond_summary_df.loc[
        cond_summary_df["model"].isin(regional_models)
    ].copy()
    regional_comp_df["model_order"] = regional_comp_df["model"].map(
        {m: i for i, m in enumerate(regional_models)}
    )
    regional_comp_df = regional_comp_df.sort_values("model_order").drop(columns=["model_order"])

    # 3. Supplementary learner-count-weighted sensitivity table
    weighted_rows: List[Dict[str, Any]] = []
    for exp_tag, sum_df in [
        ("full_5_band", full_summary_df),
        ("conditional_4_band", cond_summary_df),
    ]:
        for _, r in sum_df.iterrows():
            weighted_rows.append(
                {
                    "experiment_type": exp_tag,
                    "model": r["model"],
                    "unweighted_school_r2_h_mean": r["r2_h_mean"],
                    "learner_weighted_r2_h_mean": r["weighted_r2_h_mean"],
                    "learner_weighted_r2_h_std": r["weighted_r2_h_std"],
                    "unweighted_school_hellinger_dist_mean": r["hellinger_dist_mean"],
                    "learner_weighted_hellinger_dist_mean": r["weighted_hellinger_dist_mean"],
                    "estimand_note": (
                        "Unweighted treats each school as an equal unit of analysis; "
                        "learner-weighted weights each school by n_test_takers (learner-population estimand)."
                    ),
                }
            )
    weighted_df = pd.DataFrame(weighted_rows)

    # 4. Combined out-of-fold predictions
    oof_combined_df = pd.concat([oof_full_df, oof_cond_df], axis=0, ignore_index=True)

    # Persist all required CSV tables
    full_fold_df.to_csv(tables_dir / "full_composition_fold_metrics.csv", index=False)
    full_summary_df.to_csv(tables_dir / "full_composition_method_summary.csv", index=False)
    cond_fold_df.to_csv(tables_dir / "conditional_fold_metrics.csv", index=False)
    cond_summary_df.to_csv(tables_dir / "conditional_method_summary.csv", index=False)
    full_band_err_df.to_csv(tables_dir / "full_composition_band_errors.csv", index=False)
    cond_band_err_df.to_csv(tables_dir / "conditional_band_errors.csv", index=False)
    knot_df.to_csv(tables_dir / "spline_knot_sensitivity.csv", index=False)
    regional_comp_df.to_csv(tables_dir / "regional_model_comparison.csv", index=False)
    weighted_df.to_csv(tables_dir / "learner_weighted_sensitivity.csv", index=False)
    oof_combined_df.to_csv(tables_dir / "oof_predictions.csv", index=False, float_format="%.6f")

    logger.info("Saved all output tables to '%s'.", tables_dir)

    # -----------------------------------------------------------------------
    # Generate Figures
    # -----------------------------------------------------------------------
    display_labels = {
        "train_mean_baseline": "Train Mean Baseline",
        "agl_linear": "AGL Linear",
        "agl_poly_deg2": "AGL Polynomial (deg 2)",
        "agl_poly_deg3": "AGL Polynomial (deg 3)",
        kmeans_model_name: f"Hellinger K-Means (K={args.kmeans_k})",
        "region_only": "Region Only",
        "region_plus_agl_linear": "Region + AGL Linear",
    }
    for k in spline_knots:
        display_labels[f"agl_spline_k{k}"] = f"AGL Cubic Spline ({k} knots)"
        display_labels[f"region_plus_agl_spline_k{k}"] = f"Region + AGL Spline ({k} knots)"

    plot_model_comparison(
        summary_df=full_summary_df,
        fold_df=full_fold_df,
        model_order=base_models,
        label_map=display_labels,
        kmeans_model_name=kmeans_model_name,
        title="Experiment A: Fair Full 5-Band Composition Comparison (Repeated Stratified CV)",
        out_path=figures_dir / "full_composition_model_comparison.png",
    )

    plot_model_comparison(
        summary_df=cond_summary_df,
        fold_df=cond_fold_df,
        model_order=base_models,
        label_map=display_labels,
        kmeans_model_name=kmeans_model_name,
        title="Experiment B: Conditional 4-Band Composition Comparison (AGL Excluded from Target)",
        out_path=figures_dir / "conditional_composition_model_comparison.png",
    )

    plot_spline_knot_sensitivity(
        knot_df=knot_df,
        full_summary_df=full_summary_df,
        cond_summary_df=cond_summary_df,
        kmeans_model_name=kmeans_model_name,
        out_path=figures_dir / "spline_knot_sensitivity.png",
    )

    plot_agl_conditional_band_relationships(
        df_cond=df_cond,
        oof_cond_df=oof_cond_df,
        primary_spline_model=primary_spline_model,
        out_path=figures_dir / "agl_conditional_band_relationships.png",
    )

    plot_regional_model_comparison(
        cond_summary_df=cond_summary_df,
        df_cond=df_cond,
        region_col=region_col,
        primary_spline_model=primary_spline_model,
        primary_region_spline_model=primary_region_spline_model,
        kmeans_model_name=kmeans_model_name,
        out_path=figures_dir / "regional_model_comparison.png",
    )

    plot_prediction_error_comparison(
        full_band_err_df=full_band_err_df,
        cond_band_err_df=cond_band_err_df,
        primary_spline_model=primary_spline_model,
        primary_region_spline_model=primary_region_spline_model,
        kmeans_model_name=kmeans_model_name,
        out_path=figures_dir / "prediction_error_comparison.png",
    )

    logger.info("Saved all diagnostic figures to '%s'.", figures_dir)

    # -----------------------------------------------------------------------
    # Scientific Outcome Synthesis, Manifest, and Summary JSON
    # -----------------------------------------------------------------------
    scientific_eval = evaluate_scientific_outcomes(
        full_summary_df=full_summary_df,
        cond_summary_df=cond_summary_df,
        knot_df=knot_df,
        primary_spline_model=primary_spline_model,
        primary_region_spline_model=primary_region_spline_model,
        kmeans_model_name=kmeans_model_name,
    )

    for finding in scientific_eval["diagnostic_findings"]:
        logger.info("INTERPRETATION | %s", finding)

    manifest = {
        "script_filename": SCRIPT_FILENAME,
        "run_timestamp": run_stamp,
        "run_directory": str(run_dir),
        "self_test": bool(args.self_test),
        "input_file_path": input_source_label,
        "input_file_sha256": input_sha256,
        "random_seed": args.random_state,
        "cross_validation": {
            "strategy": "RepeatedStratifiedKFold",
            "stratify_by": region_col,
            "n_splits": args.n_splits,
            "n_repeats": args.n_repeats,
            "total_folds": args.n_splits * args.n_repeats,
        },
        "cohort_inclusion_criteria": {
            "min_n_test_takers": args.min_n,
            "conditional_subcomposition_filter": "p_AGL < 1.0 (1 - p_AGL > 1e-12)",
        },
        "model_parameters": {
            "kmeans_k": args.kmeans_k,
            "kmeans_n_init": 20,
            "spline_degree": 3,
            "spline_knots": spline_knots,
            "spline_knot_strategy": "quantile",
            "spline_include_bias": False,
            "ridge_alpha": args.ridge_alpha,
            "valid_composition_projection": "clip_negative_to_zero -> square -> normalize_to_1 -> train_mean_fallback",
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy.__version__,
            "scikit_learn_version": sklearn.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
    }

    analysis_summary = {
        "experiment_name": "04_agl_spline_validation",
        "run_timestamp": run_stamp,
        "self_test": bool(args.self_test),
        "cohort_audit": audit_info,
        "parameters": manifest["model_parameters"],
        "cross_validation": manifest["cross_validation"],
        "experiment_a_full_5band_summary": full_summary_df.to_dict(orient="records"),
        "experiment_bc_conditional_4band_summary": cond_summary_df.to_dict(orient="records"),
        "spline_knot_sensitivity": knot_df.to_dict(orient="records"),
        "regional_model_comparison": regional_comp_df.to_dict(orient="records"),
        "scientific_interpretation": scientific_eval,
        "optional_legacy_kmeans_diagnostic": legacy_info,
    }

    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=json_default)

    with (run_dir / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, indent=2, default=json_default)

    logger.info("Run completed successfully. Outputs written to: %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
