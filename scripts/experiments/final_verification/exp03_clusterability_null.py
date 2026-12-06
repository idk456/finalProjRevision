#!/usr/bin/env python3
"""
Experiment 03 — Parametric Null-Model Clusterability Test
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Evaluates whether observed Hellinger K-Means cluster separation metrics (k = 2..8)
exceed what arises under two non-mixture parametric null models:
  - Null Model A: Homogeneous Multinomial (sampling noise around one pooled composition)
  - Null Model B: Single-Component Dirichlet-Multinomial (continuous unimodal heterogeneity)
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

COMPOSITION_COLUMNS: list[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

PROFICIENCY_LABELS: list[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

SAMPLE_SIZE_COLUMN: str = "n_test_takers"
K_VALUES: list[int] = [2, 3, 4, 5, 6, 7, 8]
DEFAULT_OUTPUT_ROOT: str = "outputs/final_verification/exp03_clusterability_null"


@dataclass(frozen=True)
class CohortInfo:
    total_raw_rows: int
    analytical_n_schools: int
    cohort_selection_method: str
    minimum_n_threshold: int | None
    assignments_path: str | None
    count_source_mode: str
    count_columns_used: list[str] | None
    detected_composition_scale: str
    max_composition_sum_deviation: float
    total_learners: int


@dataclass
class DirichletMultinomialFit:
    converged: bool
    alpha: list[float]
    alpha_sum: float
    implied_mean_composition: list[float]
    negative_log_likelihood: float
    log_likelihood: float
    n_starts_attempted: int
    n_starts_converged: int
    best_optimizer_message: str
    best_optimizer_nit: int
    best_gradient_inf_norm: float
    aic: float
    bic: float
    warnings: list[str]


def print_environment_versions() -> dict[str, str]:
    """Print and return runtime library versions at startup."""
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
    }
    print("=== Runtime Environment Versions ===")
    for pkg, ver in versions.items():
        print(f"  {pkg}: {ver}")
    print("====================================")
    return versions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 03: Parametric Null-Model Clusterability Test for "
            "Hellinger K-Means on CRLA Compositional Literacy Data."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input CSV file (e.g., data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for timestamped run folders (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--minimum-n",
        type=int,
        default=None,
        help=(
            "Minimum sample-size threshold on n_test_takers. Required unless "
            "--assignments is provided (e.g., --minimum-n 12)."
        ),
    )
    parser.add_argument(
        "--assignments",
        type=str,
        default=None,
        help="Optional path to final Hellinger K-Means assignment CSV defining the analytical cohort.",
    )
    parser.add_argument(
        "--school-id-col",
        type=str,
        default=None,
        help="School ID column name in --input (required when --assignments is supplied).",
    )
    parser.add_argument(
        "--assignment-id-col",
        type=str,
        default=None,
        help="School ID column name in --assignments (defaults to --school-id-col if omitted).",
    )
    parser.add_argument(
        "--cluster-col",
        type=str,
        default=None,
        help="Optional cluster label column name in --assignments for validation.",
    )
    parser.add_argument(
        "--count-columns",
        nargs=5,
        metavar=("C1", "C2", "C3", "C4", "C5"),
        default=None,
        help=(
            "Optional 5 exact integer learner count column names corresponding in order "
            "to the 5 compositional proficiency levels."
        ),
    )
    parser.add_argument(
        "--n-simulations",
        type=int,
        default=199,
        help="Number of Monte Carlo replicates per null model (default: 199 for dev; >=499 or >=999 recommended for final).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Master deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=50,
        help="Number of K-Means initializations per fit (default: 50).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=500,
        help="Maximum iterations per K-Means initialization (default: 500).",
    )
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=1000,
        help="Fixed school subsample size for silhouette computation (default: 1000).",
    )

    args = parser.parse_args(argv)

    if args.assignments is None and args.minimum_n is None:
        parser.error(
            "--minimum-n is required unless --assignments is supplied to define the analytical cohort."
        )
    if args.minimum_n is not None and args.minimum_n < 1:
        parser.error("--minimum-n must be a positive integer (>= 1).")
    if args.assignments is not None and not args.school_id_col:
        parser.error("--school-id-col is required when --assignments is provided.")
    if args.n_simulations < 19:
        parser.error("--n-simulations must be at least 19.")
    if args.n_init < 1:
        parser.error("--n-init must be >= 1.")
    if args.max_iter < 10:
        parser.error("--max-iter must be >= 10.")
    if args.silhouette_sample_size < 10:
        parser.error("--silhouette-sample-size must be >= 10.")

    return args


def create_run_directories(output_root: Path) -> dict[str, Path]:
    """Create non-overwriting timestamped output directories."""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"run_{timestamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"run_{timestamp}_{suffix:02d}"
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


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    logger = logging.getLogger("exp03_clusterability_null")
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


def reconstruct_counts_largest_remainder(
    proportions: np.ndarray,
    sample_sizes: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct integer learner counts from proportions and total sample sizes
    using the largest-remainder (Hamilton) allocation so each row sums strictly
    to n_test_takers.

    Note: Returned counts are deterministic pseudo-counts derived from percentages,
    not guaranteed identical to unrounded source counts.
    """
    n_schools, n_cats = proportions.shape
    exact_expected = proportions * sample_sizes[:, None]
    floors = np.floor(exact_expected).astype(np.int64)
    remainders = exact_expected - floors
    shortfalls = sample_sizes - floors.sum(axis=1)

    counts = floors.copy()
    for i in range(n_schools):
        rem_needed = int(shortfalls[i])
        if rem_needed > 0:
            order = np.argsort(-remainders[i], kind="mergesort")
            counts[i, order[:rem_needed]] += 1
        elif rem_needed < 0:
            order = np.argsort(remainders[i], kind="mergesort")
            counts[i, order[: abs(rem_needed)]] -= 1

    if np.any(counts < 0):
        raise ValueError("Count reconstruction produced negative counts; inspect input percentages.")
    if not np.array_equal(counts.sum(axis=1), sample_sizes):
        raise AssertionError("Reconstructed counts failed row-sum conservation check.")
    return counts


def load_and_prepare_cohort(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, CohortInfo, dict[str, Any]]:
    """
    Load input CSV, establish the exact analytical cohort, convert compositional
    columns to proportions (supporting both [0, 1] and [0, 100] input scales),
    and obtain or reconstruct integer learner count vectors.
    """
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    df_raw = pd.read_csv(input_path)
    total_raw_rows = int(len(df_raw))
    logger.info("Loaded input dataset '%s' with %d rows and %d columns.", input_path, total_raw_rows, df_raw.shape[1])

    required_cols = [SAMPLE_SIZE_COLUMN, *COMPOSITION_COLUMNS]
    if args.count_columns is not None:
        required_cols.extend(list(args.count_columns))
    if args.school_id_col is not None:
        required_cols.append(args.school_id_col)

    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in input CSV: {missing_cols}")

    assignment_summary: dict[str, Any] = {"used": False}

    if args.assignments is not None:
        assign_path = Path(args.assignments)
        if not assign_path.is_file():
            raise FileNotFoundError(f"Assignments file not found: {assign_path}")
        df_assign = pd.read_csv(assign_path)
        assign_id_col = args.assignment_id_col or args.school_id_col
        if assign_id_col not in df_assign.columns:
            raise ValueError(f"Assignment ID column '{assign_id_col}' not found in {assign_path}.")
        if df_assign[assign_id_col].duplicated().any():
            raise ValueError(f"Duplicate IDs found in assignments file column '{assign_id_col}'.")
        if df_raw[args.school_id_col].duplicated().any():
            raise ValueError(f"Duplicate IDs found in input dataset column '{args.school_id_col}'.")

        cohort_ids = set(df_assign[assign_id_col].dropna().tolist())
        df_cohort = df_raw[df_raw[args.school_id_col].isin(cohort_ids)].copy()

        # Align order to assignments file
        df_cohort = (
            df_assign[[assign_id_col]]
            .merge(df_cohort, left_on=assign_id_col, right_on=args.school_id_col, how="inner")
        )
        if len(df_cohort) != len(df_assign):
            raise ValueError(
                f"Cohort alignment mismatch: assignments had {len(df_assign)} rows, "
                f"matched {len(df_cohort)} rows in input dataset."
            )

        if args.minimum_n is not None:
            min_obs_n = int(df_cohort[SAMPLE_SIZE_COLUMN].min())
            if min_obs_n < args.minimum_n:
                logger.warning(
                    "Supplied assignments cohort contains schools with n_test_takers=%d < --minimum-n=%d. "
                    "Preserving supplied assignments cohort without silent filtering.",
                    min_obs_n,
                    args.minimum_n,
                )

        cohort_method = f"aligned_to_assignments_file ({assign_path.name})"
        assignment_summary = {
            "used": True,
            "assignments_file": str(assign_path),
            "school_id_col": args.school_id_col,
            "assignment_id_col": assign_id_col,
            "matched_schools": int(len(df_cohort)),
        }
        if args.cluster_col is not None and args.cluster_col in df_assign.columns:
            vc = df_assign[args.cluster_col].value_counts().sort_index().to_dict()
            assignment_summary["reference_cluster_counts"] = {str(k): int(v) for k, v in vc.items()}
        logger.info("Established analytical cohort from assignments file: %d schools.", len(df_cohort))
    else:
        n_series = pd.to_numeric(df_raw[SAMPLE_SIZE_COLUMN], errors="coerce")
        valid_mask = n_series.notna() & (n_series >= args.minimum_n)
        df_cohort = df_raw.loc[valid_mask].copy()
        cohort_method = f"minimum_n_threshold (n_test_takers >= {args.minimum_n})"
        logger.info(
            "Filtered cohort using %s >= %d: %d of %d schools retained.",
            SAMPLE_SIZE_COLUMN,
            args.minimum_n,
            len(df_cohort),
            total_raw_rows,
        )

    if len(df_cohort) < max(K_VALUES) + 2:
        raise ValueError(f"Analytical cohort too small ({len(df_cohort)} schools) for k up to {max(K_VALUES)}.")

    # Fail explicitly on missing values in required columns
    check_cols = [SAMPLE_SIZE_COLUMN, *COMPOSITION_COLUMNS]
    if args.count_columns is not None:
        check_cols.extend(list(args.count_columns))
    null_counts = df_cohort[check_cols].isna().sum()
    if int(null_counts.sum()) > 0:
        raise ValueError(
            f"Missing values detected in analytical cohort required columns: {null_counts[null_counts > 0].to_dict()}"
        )

    n_float = pd.to_numeric(df_cohort[SAMPLE_SIZE_COLUMN], errors="raise").to_numpy(dtype=np.float64)
    if np.any(n_float <= 0) or not np.all(np.isclose(n_float, np.round(n_float), atol=1e-8)):
        raise ValueError("n_test_takers must contain strictly positive integers across the analytical cohort.")
    sample_sizes = np.round(n_float).astype(np.int64)

    raw_comp = df_cohort[COMPOSITION_COLUMNS].to_numpy(dtype=np.float64)
    if np.any(raw_comp < -1e-6):
        raise ValueError("Compositional columns contain negative values.")

    # Detect whether compositional columns are already on [0, 1] proportion scale or [0, 100] percentage scale
    row_comp_sums = raw_comp.sum(axis=1)
    median_sum = float(np.median(row_comp_sums))
    if np.max(raw_comp) <= 1.0 + 1e-6 and median_sum <= 1.5:
        detected_scale = "proportion_[0,1]"
        target_sum = 1.0
        tol_error = 0.01
        tol_warn = 1e-5
    else:
        detected_scale = "percentage_[0,100]"
        target_sum = 100.0
        tol_error = 1.0
        tol_warn = 1e-3

    if np.any(raw_comp > target_sum + 1e-6):
        raise ValueError(
            f"Compositional columns contain values exceeding {target_sum} under detected scale {detected_scale}."
        )
    raw_comp = np.clip(raw_comp, 0.0, target_sum)

    row_comp_sums = raw_comp.sum(axis=1)
    if np.any(row_comp_sums <= 0.0):
        raise ValueError("At least one school in the analytical cohort has all-zero compositional values.")

    max_comp_dev = float(np.max(np.abs(row_comp_sums - target_sum)))
    if max_comp_dev > tol_error:
        raise ValueError(
            f"Compositional values ({detected_scale}) deviate from {target_sum} by up to {max_comp_dev:.6f}."
        )
    logger.info(
        "Validated compositional columns on detected scale %s (max |row_sum - %g| = %.6e).",
        detected_scale,
        target_sum,
        max_comp_dev,
    )
    if max_comp_dev > tol_warn:
        logger.warning(
            "Minor rounding deviation in compositional sums (max |sum - %g| = %.6e); normalizing rows to sum to 1.",
            target_sum,
            max_comp_dev,
        )

    proportions = raw_comp / row_comp_sums[:, None]

    if args.count_columns is not None:
        raw_counts = df_cohort[list(args.count_columns)].to_numpy(dtype=np.float64)
        if np.any(raw_counts < 0) or not np.all(np.isclose(raw_counts, np.round(raw_counts), atol=1e-8)):
            raise ValueError("Provided --count-columns must contain nonnegative integers.")
        counts = np.round(raw_counts).astype(np.int64)
        count_row_sums = counts.sum(axis=1)
        mismatches = np.where(count_row_sums != sample_sizes)[0]
        if len(mismatches) > 0:
            raise ValueError(
                f"Provided --count-columns fail to sum to {SAMPLE_SIZE_COLUMN} on {len(mismatches)} schools "
                f"(first mismatch row index {mismatches[0]}: sum={count_row_sums[mismatches[0]]}, "
                f"n_test_takers={sample_sizes[mismatches[0]]})."
            )
        exact_proportions = counts / sample_sizes[:, None]
        max_prop_diff = float(np.max(np.abs(exact_proportions - proportions)))
        logger.info(
            "Validated exact source count columns %s against %s (max |p_exact - p_col| = %.6e).",
            list(args.count_columns),
            SAMPLE_SIZE_COLUMN,
            max_prop_diff,
        )
        proportions = exact_proportions
        count_mode = "exact_source_counts_validated"
        count_cols_used = list(args.count_columns)
    else:
        counts = reconstruct_counts_largest_remainder(proportions=proportions, sample_sizes=sample_sizes)
        count_mode = "reconstructed_pseudo_counts_largest_remainder"
        count_cols_used = None
        logger.info(
            "Exact count columns not supplied; reconstructed integer pseudo-counts via largest-remainder allocation."
        )

    cohort_info = CohortInfo(
        total_raw_rows=total_raw_rows,
        analytical_n_schools=int(len(df_cohort)),
        cohort_selection_method=cohort_method,
        minimum_n_threshold=int(args.minimum_n) if args.minimum_n is not None else None,
        assignments_path=str(args.assignments) if args.assignments is not None else None,
        count_source_mode=count_mode,
        count_columns_used=count_cols_used,
        detected_composition_scale=detected_scale,
        max_composition_sum_deviation=max_comp_dev,
        total_learners=int(sample_sizes.sum()),
    )
    return proportions, counts, sample_sizes, cohort_info, assignment_summary


def hellinger_transform(proportions: np.ndarray) -> np.ndarray:
    """Apply square-root Hellinger coordinate transformation h_ij = sqrt(p_ij)."""
    if np.any(proportions < -1e-12):
        raise ValueError("Cannot apply Hellinger transform to negative proportions.")
    return np.sqrt(np.clip(proportions, 0.0, 1.0))


def fit_null_model_a(
    proportions: np.ndarray,
    sample_sizes: np.ndarray,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Null Model A — Homogeneous Multinomial:
    p_j = sum_i (n_i * p_ij) / sum_i n_i
    """
    total_n = float(sample_sizes.sum())
    weighted_counts = (sample_sizes[:, None] * proportions).sum(axis=0)
    pooled_p = weighted_counts / total_n
    pooled_p = pooled_p / pooled_p.sum()

    if not np.isclose(pooled_p.sum(), 1.0, atol=1e-12) or np.any(pooled_p <= 0.0):
        raise ValueError(f"Invalid pooled probability vector in Null Model A: {pooled_p}")

    logger.info(
        "Fitted Null Model A pooled composition: %s",
        {lbl: round(float(val), 6) for lbl, val in zip(PROFICIENCY_LABELS, pooled_p)},
    )
    return {
        "model_name": "Null Model A: Homogeneous Multinomial",
        "pooled_probabilities": [float(x) for x in pooled_p],
        "probability_sum": float(pooled_p.sum()),
        "total_learners": int(sample_sizes.sum()),
        "n_schools": int(len(sample_sizes)),
    }


def dm_neg_log_likelihood_and_grad(
    log_alpha: np.ndarray,
    counts: np.ndarray,
    sample_sizes: np.ndarray,
    const_term: float,
) -> tuple[float, np.ndarray]:
    """
    Exact marginal negative log-likelihood and gradient w.r.t. log(alpha) for a
    5-component Dirichlet-Multinomial model:
      L(alpha) = sum_i [ lnGamma(alpha_0) + lnGamma(n_i + 1) - lnGamma(n_i + alpha_0)
                         + sum_j (lnGamma(x_ij + alpha_j) - lnGamma(alpha_j) - lnGamma(x_ij + 1)) ]
    """
    if np.any(log_alpha < -25.0) or np.any(log_alpha > 25.0):
        return 1e30, np.zeros_like(log_alpha)

    alpha = np.exp(log_alpha)
    alpha_0 = float(np.sum(alpha))
    n_schools = counts.shape[0]

    ll_alpha0 = n_schools * special.gammaln(alpha_0) - np.sum(special.gammaln(sample_sizes + alpha_0))
    ll_alphaj = np.sum(special.gammaln(counts + alpha[None, :]) - special.gammaln(alpha[None, :]))
    log_lik = float(const_term + ll_alpha0 + ll_alphaj)

    if not np.isfinite(log_lik):
        return 1e30, np.zeros_like(log_alpha)

    d_alpha0 = n_schools * special.digamma(alpha_0) - np.sum(special.digamma(sample_sizes + alpha_0))
    d_alphaj = np.sum(
        special.digamma(counts + alpha[None, :]) - special.digamma(alpha[None, :]),
        axis=0,
    )
    grad_alpha = d_alpha0 + d_alphaj
    grad_log_alpha = grad_alpha * alpha

    return -log_lik, -grad_log_alpha


def fit_null_model_b_dirichlet_multinomial(
    counts: np.ndarray,
    sample_sizes: np.ndarray,
    random_state: int,
    logger: logging.Logger,
) -> DirichletMultinomialFit:
    """
    Null Model B — Single-component Dirichlet-Multinomial MLE via
    scipy.optimize.minimize with log-parameterization, analytic digamma gradient,
    and multiple initializations.
    """
    n_schools, n_cats = counts.shape
    const_term = float(
        np.sum(special.gammaln(sample_sizes + 1.0)) - np.sum(special.gammaln(counts + 1.0))
    )

    p_hat = counts / sample_sizes[:, None]
    mean_p = np.clip(p_hat.mean(axis=0), 1e-4, 1.0 - 1e-4)
    mean_p = mean_p / mean_p.sum()
    var_p = p_hat.var(axis=0, ddof=1)
    mean_n = float(sample_sizes.mean())
    denom = np.maximum(var_p - mean_p * (1.0 - mean_p) / mean_n, 1e-6)
    numer = mean_p * (1.0 - mean_p) * (1.0 - 1.0 / mean_n)
    mom_a0 = float(np.clip(np.median(numer / denom) - 1.0, 0.5, 200.0))
    mom_alpha = np.maximum(mean_p * mom_a0, 1e-3)

    rng = np.random.default_rng(random_state)
    initial_guesses: list[np.ndarray] = [
        np.log(mom_alpha),
        np.log(mean_p * 1.0),
        np.log(mean_p * 5.0),
        np.log(mean_p * 20.0),
        np.log(np.ones(n_cats) * 1.0),
    ]
    for _ in range(7):
        jitter = rng.normal(loc=0.0, scale=0.65, size=n_cats)
        initial_guesses.append(np.log(mom_alpha) + jitter)

    bounds = [(-18.0, 18.0)] * n_cats
    best_res: optimize.OptimizeResult | None = None
    best_nll = np.inf
    n_converged = 0

    for x0 in initial_guesses:
        res = optimize.minimize(
            fun=dm_neg_log_likelihood_and_grad,
            x0=x0,
            args=(counts, sample_sizes, const_term),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 2000},
        )
        if res.success and np.isfinite(res.fun):
            n_converged += 1
            if res.fun < best_nll:
                best_nll = float(res.fun)
                best_res = res

    if best_res is None or not best_res.success or not np.isfinite(best_nll):
        raise RuntimeError(
            "Dirichlet-Multinomial MLE failed to converge across all initializations. "
            "Stopping without substituting arbitrary alpha parameters."
        )

    alpha = np.exp(best_res.x)
    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0.0):
        raise RuntimeError(f"Dirichlet-Multinomial MLE produced invalid alpha parameters: {alpha}")

    alpha_sum = float(np.sum(alpha))
    implied_mean = alpha / alpha_sum
    _, final_grad = dm_neg_log_likelihood_and_grad(best_res.x, counts, sample_sizes, const_term)
    grad_inf_norm = float(np.max(np.abs(final_grad)))

    warnings_list: list[str] = []
    if np.any(alpha < 1e-3):
        warnings_list.append(
            "At least one alpha_j < 0.001 (near-boundary sparsity; high probability mass near simplex edges)."
        )
    if alpha_sum > 1e4:
        warnings_list.append(
            "Very large total concentration (alpha_0 > 10,000), indicating near-multinomial homogeneity."
        )
    if alpha_sum < 0.5:
        warnings_list.append(
            "Very small total concentration (alpha_0 < 0.5), indicating extreme U-shaped/corner dispersion."
        )
    if grad_inf_norm > 1e-4:
        warnings_list.append(
            f"Residual gradient infinity norm is {grad_inf_norm:.3e}; verify flat likelihood surface."
        )

    k_params = n_cats
    aic = float(2 * k_params + 2 * best_nll)
    bic = float(k_params * np.log(n_schools) + 2 * best_nll)

    fit = DirichletMultinomialFit(
        converged=bool(best_res.success),
        alpha=[float(a) for a in alpha],
        alpha_sum=alpha_sum,
        implied_mean_composition=[float(m) for m in implied_mean],
        negative_log_likelihood=float(best_nll),
        log_likelihood=float(-best_nll),
        n_starts_attempted=len(initial_guesses),
        n_starts_converged=n_converged,
        best_optimizer_message=str(best_res.message),
        best_optimizer_nit=int(best_res.nit),
        best_gradient_inf_norm=grad_inf_norm,
        aic=aic,
        bic=bic,
        warnings=warnings_list,
    )

    logger.info(
        "Fitted Null Model B (Dirichlet-Multinomial MLE): alpha=%s | alpha_0=%.4f | NLL=%.4f | converged=%s (%d/%d starts)",
        [round(a, 5) for a in fit.alpha],
        fit.alpha_sum,
        fit.negative_log_likelihood,
        fit.converged,
        fit.n_starts_converged,
        fit.n_starts_attempted,
    )
    for w in warnings_list:
        logger.warning("Dirichlet-Multinomial diagnostic warning: %s", w)

    return fit


def select_fixed_silhouette_indices(
    n_schools: int,
    sample_size: int,
    random_state: int,
) -> np.ndarray:
    """Select deterministic school indices reused identically across observed and all null replicates."""
    if n_schools <= sample_size:
        return np.arange(n_schools, dtype=np.int64)
    rng = np.random.default_rng(random_state)
    indices = rng.choice(n_schools, size=sample_size, replace=False)
    return np.sort(indices).astype(np.int64)


def evaluate_kmeans_suite(
    hellinger_coords: np.ndarray,
    silhouette_indices: np.ndarray,
    n_init: int,
    max_iter: int,
    random_state: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Fit Hellinger K-Means across k = 2..8 on the full analytical cohort and
    compute Inertia/WSS, Silhouette (on fixed subsample), Calinski-Harabasz (full),
    Davies-Bouldin (full), and cluster sizes.
    """
    metrics_rows: list[dict[str, Any]] = []
    cluster_size_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    sub_coords = hellinger_coords[silhouette_indices]

    for k in K_VALUES:
        seed_k = int(random_state + k * 1009)
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            max_iter=max_iter,
            random_state=seed_k,
        )
        labels = km.fit_predict(hellinger_coords)
        inertia = float(km.inertia_)

        unique_full, counts_full = np.unique(labels, return_counts=True)
        size_map = {int(c): int(cnt) for c, cnt in zip(unique_full, counts_full)}
        for cid in range(k):
            cluster_size_rows.append(
                {
                    "k": k,
                    "cluster_id": cid,
                    "n_schools": size_map.get(cid, 0),
                    "proportion_of_cohort": size_map.get(cid, 0) / float(len(labels)),
                }
            )

        if len(unique_full) < 2:
            failures.append(f"k={k}: fewer than 2 non-empty clusters on full dataset.")
            metrics_rows.append(
                {
                    "k": k,
                    "inertia_wss": inertia,
                    "silhouette": np.nan,
                    "calinski_harabasz": np.nan,
                    "davies_bouldin": np.nan,
                    "min_cluster_size": int(counts_full.min()),
                    "max_cluster_size": int(counts_full.max()),
                    "n_nonempty_clusters": int(len(unique_full)),
                    "fit_valid": False,
                }
            )
            continue

        ch = float(calinski_harabasz_score(hellinger_coords, labels))
        db = float(davies_bouldin_score(hellinger_coords, labels))

        sub_labels = labels[silhouette_indices]
        unique_sub = np.unique(sub_labels)
        if len(unique_sub) < 2 or len(unique_sub) >= len(sub_labels):
            sil = np.nan
            fit_valid = False
            failures.append(
                f"k={k}: invalid cluster representation in silhouette subsample (unique={len(unique_sub)})."
            )
        else:
            sil = float(silhouette_score(sub_coords, sub_labels, metric="euclidean"))
            fit_valid = True

        metrics_rows.append(
            {
                "k": k,
                "inertia_wss": inertia,
                "silhouette": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
                "min_cluster_size": int(counts_full.min()),
                "max_cluster_size": int(counts_full.max()),
                "n_nonempty_clusters": int(len(unique_full)),
                "fit_valid": fit_valid,
            }
        )

    return metrics_rows, cluster_size_rows, failures


def simulate_homogeneous_multinomial_counts(
    rng: np.random.Generator,
    sample_sizes: np.ndarray,
    pooled_p: np.ndarray,
) -> np.ndarray:
    """
    Generate one replicate of school-level count vectors under Null Model A:
    X_i ~ Multinomial(n_i, p).
    """
    n_schools = len(sample_sizes)
    n_cats = len(pooled_p)
    sim_counts = np.empty((n_schools, n_cats), dtype=np.int64)
    for i in range(n_schools):
        sim_counts[i] = rng.multinomial(int(sample_sizes[i]), pooled_p)
    return sim_counts


def simulate_dirichlet_multinomial_counts(
    rng: np.random.Generator,
    sample_sizes: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """
    Generate one replicate of school-level count vectors under Null Model B:
    p_i ~ Dirichlet(alpha), then X_i ~ Multinomial(n_i, p_i).
    Returns simulated counts and boolean validation flag for Dirichlet draws.
    """
    n_schools = len(sample_sizes)
    n_cats = len(alpha)
    gamma_draws = rng.gamma(shape=alpha[None, :], scale=1.0, size=(n_schools, n_cats))
    row_sums = gamma_draws.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or np.any(~np.isfinite(gamma_draws)):
        return np.zeros((n_schools, n_cats), dtype=np.int64), False

    p_draws = gamma_draws / row_sums
    dirichlet_valid = bool(
        np.all(np.isfinite(p_draws))
        and np.all(p_draws > 0.0)
        and np.allclose(p_draws.sum(axis=1), 1.0, atol=1e-12)
    )

    sim_counts = np.empty((n_schools, n_cats), dtype=np.int64)
    for i in range(n_schools):
        sim_counts[i] = rng.multinomial(int(sample_sizes[i]), p_draws[i])

    return sim_counts, dirichlet_valid


def validate_simulated_replicate(
    sim_counts: np.ndarray,
    sim_props: np.ndarray,
    original_sample_sizes: np.ndarray,
) -> dict[str, bool]:
    """Run integrity checks on a single simulated dataset."""
    return {
        "shape_matches_cohort": bool(sim_counts.shape == (len(original_sample_sizes), len(COMPOSITION_COLUMNS))),
        "counts_nonnegative_integers": bool(
            np.issubdtype(sim_counts.dtype, np.integer) and np.all(sim_counts >= 0)
        ),
        "counts_sum_to_original_n": bool(np.array_equal(sim_counts.sum(axis=1), original_sample_sizes)),
        "proportions_sum_to_one": bool(np.allclose(sim_props.sum(axis=1), 1.0, atol=1e-12)),
        "proportions_finite_in_unit_interval": bool(
            np.all(np.isfinite(sim_props)) and np.all(sim_props >= 0.0) and np.all(sim_props <= 1.0)
        ),
    }


def run_null_simulation_loop(
    null_label: str,
    n_simulations: int,
    sample_sizes: np.ndarray,
    silhouette_indices: np.ndarray,
    n_init: int,
    max_iter: int,
    master_seed: int,
    sampler_fn: Any,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """
    Execute B parametric bootstrap replicates one at a time without storing
    full simulated datasets in memory.
    """
    ss = np.random.SeedSequence(master_seed)
    child_seeds = ss.spawn(n_simulations)

    replicate_records: list[dict[str, Any]] = []
    cluster_size_records: list[dict[str, Any]] = []
    validation_summary = {
        "null_model": null_label,
        "requested_replicates": int(n_simulations),
        "completed_replicates": 0,
        "failed_replicates": 0,
        "all_counts_nonnegative_integers": True,
        "all_counts_sum_to_original_n": True,
        "all_proportions_sum_to_one": True,
        "all_shapes_matched_cohort": True,
        "all_dirichlet_draws_valid": True,
        "failure_details": [],
    }

    log_interval = max(1, n_simulations // 5)
    t0 = time.perf_counter()

    for b_idx in range(n_simulations):
        rep_id = b_idx + 1
        rep_seed = int(child_seeds[b_idx].generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(rep_seed)

        if null_label == "homogeneous_multinomial":
            sim_counts = sampler_fn(rng, sample_sizes)
            dirichlet_ok = True
        else:
            sim_counts, dirichlet_ok = sampler_fn(rng, sample_sizes)

        if not dirichlet_ok:
            validation_summary["all_dirichlet_draws_valid"] = False
            validation_summary["failed_replicates"] += 1
            validation_summary["failure_details"].append(
                {"replicate": rep_id, "reason": "Invalid Dirichlet probability draw"}
            )
            continue

        sim_props = sim_counts / sample_sizes[:, None]
        checks = validate_simulated_replicate(sim_counts, sim_props, sample_sizes)

        validation_summary["all_shapes_matched_cohort"] &= checks["shape_matches_cohort"]
        validation_summary["all_counts_nonnegative_integers"] &= checks["counts_nonnegative_integers"]
        validation_summary["all_counts_sum_to_original_n"] &= checks["counts_sum_to_original_n"]
        validation_summary["all_proportions_sum_to_one"] &= checks["proportions_sum_to_one"]

        if not all(checks.values()):
            validation_summary["failed_replicates"] += 1
            validation_summary["failure_details"].append(
                {"replicate": rep_id, "reason": f"Integrity check failed: {checks}"}
            )
            continue

        sim_hellinger = hellinger_transform(sim_props)
        metrics_rows, size_rows, fit_failures = evaluate_kmeans_suite(
            hellinger_coords=sim_hellinger,
            silhouette_indices=silhouette_indices,
            n_init=n_init,
            max_iter=max_iter,
            random_state=rep_seed,
        )

        if fit_failures:
            validation_summary["failed_replicates"] += 1
            validation_summary["failure_details"].append(
                {"replicate": rep_id, "reason": "; ".join(fit_failures)}
            )

        for row in metrics_rows:
            row["null_model"] = null_label
            row["replicate"] = rep_id
            row["replicate_seed"] = rep_seed
            replicate_records.append(row)

        for srow in size_rows:
            srow["source"] = null_label
            srow["replicate"] = rep_id
            cluster_size_records.append(srow)

        validation_summary["completed_replicates"] += 1

        if rep_id % log_interval == 0 or rep_id == n_simulations:
            elapsed = time.perf_counter() - t0
            logger.info(
                "[%s] Completed %d / %d replicates (%.1fs elapsed)",
                null_label,
                rep_id,
                n_simulations,
                elapsed,
            )

    df_rep = pd.DataFrame(replicate_records)
    return df_rep, cluster_size_records, validation_summary


def holm_bonferroni_adjust(p_values: np.ndarray) -> np.ndarray:
    """
    Step-down Holm-Bonferroni multiple-testing p-value adjustment
    across a family of m tests.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def compute_statistical_comparisons(
    df_obs: pd.DataFrame,
    null_dfs: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute Monte Carlo empirical tail p-values, Holm-Bonferroni adjusted p-values
    (family = k in {2..8} separately per null_model and metric), and full null
    distribution summaries (including descriptive WSS summaries).
    """
    metric_specs = [
        {"metric": "silhouette", "direction": "higher_is_better", "inferential": True},
        {"metric": "calinski_harabasz", "direction": "higher_is_better", "inferential": True},
        {"metric": "davies_bouldin", "direction": "lower_is_better", "inferential": True},
        {"metric": "inertia_wss", "direction": "descriptive_only_lower_with_k", "inferential": False},
    ]

    summary_rows: list[dict[str, Any]] = []
    pval_rows: list[dict[str, Any]] = []

    for null_name, df_null in null_dfs.items():
        for spec in metric_specs:
            metric = spec["metric"]
            direction = spec["direction"]
            inferential = spec["inferential"]

            temp_rows: list[dict[str, Any]] = []
            for k in K_VALUES:
                obs_val = float(df_obs.loc[df_obs["k"] == k, metric].iloc[0])
                null_vals = (
                    df_null.loc[(df_null["k"] == k) & (df_null["fit_valid"]), metric]
                    .dropna()
                    .to_numpy(dtype=np.float64)
                )
                b_eff = len(null_vals)
                if b_eff == 0:
                    raise RuntimeError(f"No valid null replicates found for {null_name}, k={k}, metric={metric}.")

                null_median = float(np.median(null_vals))
                null_mean = float(np.mean(null_vals))
                null_sd = float(np.std(null_vals, ddof=1)) if b_eff > 1 else 0.0
                null_q025 = float(np.percentile(null_vals, 2.5))
                null_q975 = float(np.percentile(null_vals, 97.5))
                obs_percentile = float(100.0 * np.mean(null_vals <= obs_val))

                if direction == "higher_is_better":
                    n_extreme = int(np.sum(null_vals >= obs_val))
                    emp_p = float((1 + n_extreme) / (b_eff + 1))
                elif direction == "lower_is_better":
                    n_extreme = int(np.sum(null_vals <= obs_val))
                    emp_p = float((1 + n_extreme) / (b_eff + 1))
                else:
                    n_extreme = -1
                    emp_p = np.nan

                row_dict = {
                    "null_model": null_name,
                    "metric": metric,
                    "direction": direction,
                    "inferential": inferential,
                    "k": k,
                    "n_valid_replicates": b_eff,
                    "observed": obs_val,
                    "null_median": null_median,
                    "null_mean": null_mean,
                    "null_sd": null_sd,
                    "null_p02_5": null_q025,
                    "null_p97_5": null_q975,
                    "observed_percentile": obs_percentile,
                    "n_as_or_more_extreme": n_extreme if inferential else np.nan,
                    "empirical_p_value": emp_p,
                    "holm_family": f"{null_name}__{metric}__k2_to_8" if inferential else "not_applicable_descriptive_only",
                    "holm_family_size": len(K_VALUES) if inferential else 0,
                    "holm_adjusted_p_value": np.nan,
                }
                temp_rows.append(row_dict)

            if inferential:
                raw_ps = np.array([r["empirical_p_value"] for r in temp_rows], dtype=np.float64)
                adj_ps = holm_bonferroni_adjust(raw_ps)
                for r, adj_p in zip(temp_rows, adj_ps):
                    r["holm_adjusted_p_value"] = float(adj_p)
                    pval_rows.append(dict(r))

            summary_rows.extend(temp_rows)

    df_summary = pd.DataFrame(summary_rows)
    df_pvals = pd.DataFrame(pval_rows)
    df_adjusted = df_pvals[
        [
            "null_model",
            "metric",
            "direction",
            "k",
            "n_valid_replicates",
            "observed",
            "null_median",
            "null_p02_5",
            "null_p97_5",
            "observed_percentile",
            "empirical_p_value",
            "holm_family",
            "holm_family_size",
            "holm_adjusted_p_value",
        ]
    ].copy()

    return df_summary, df_pvals, df_adjusted


def generate_figures(
    figures_dir: Path,
    df_summary: pd.DataFrame,
    proportions: np.ndarray,
    sample_sizes: np.ndarray,
    null_a_params: dict[str, Any],
    dm_fit: DirichletMultinomialFit,
    logger: logging.Logger,
) -> None:
    """Create all six required 300 DPI matplotlib figures without seaborn."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    metric_plot_configs = [
        (
            "silhouette",
            "silhouette_null_comparison.png",
            "Silhouette Score (Fixed Subsample, Euclidean on Hellinger)",
            "Observed vs. Parametric Null Distributions: Silhouette Score (k = 2 to 8)",
        ),
        (
            "calinski_harabasz",
            "ch_null_comparison.png",
            "Calinski-Harabasz Index (Full Cohort)",
            "Observed vs. Parametric Null Distributions: Calinski-Harabasz Index (k = 2 to 8)",
        ),
        (
            "davies_bouldin",
            "db_null_comparison.png",
            "Davies-Bouldin Index (Full Cohort, Lower = Better)",
            "Observed vs. Parametric Null Distributions: Davies-Bouldin Index (k = 2 to 8)",
        ),
        (
            "inertia_wss",
            "wss_null_comparison.png",
            "Within-Cluster Sum of Squares (Inertia, Descriptive Only)",
            "Observed vs. Parametric Null Distributions: Inertia / WSS (Descriptive Only, k = 2 to 8)",
        ),
    ]

    null_panels = [
        ("homogeneous_multinomial", "Null Model A: Homogeneous Multinomial", "#2b5c8f"),
        ("dirichlet_multinomial", "Null Model B: Single-Component Dirichlet-Multinomial", "#2e7d32"),
    ]

    for metric, filename, ylabel, suptitle in metric_plot_configs:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
        for ax, (null_key, panel_title, band_color) in zip(axes, null_panels):
            sub = df_summary[(df_summary["null_model"] == null_key) & (df_summary["metric"] == metric)].sort_values("k")
            ks = sub["k"].to_numpy()
            obs = sub["observed"].to_numpy()
            med = sub["null_median"].to_numpy()
            low = sub["null_p02_5"].to_numpy()
            high = sub["null_p97_5"].to_numpy()

            ax.fill_between(ks, low, high, color=band_color, alpha=0.22, label="Null 95% interval (2.5th–97.5th pct)")
            ax.plot(ks, med, linestyle="--", marker="s", markersize=5, color=band_color, linewidth=1.6, label="Null median")
            ax.plot(ks, obs, linestyle="-", marker="o", markersize=6, color="#b71c1c", linewidth=2.0, label="Observed data")

            ax.set_title(panel_title, pad=10)
            ax.set_xlabel("Number of Clusters (k)")
            ax.set_xticks(K_VALUES)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.legend(loc="best", frameon=True, framealpha=0.9)

        axes[0].set_ylabel(ylabel)
        fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = figures_dir / filename
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        logger.info("Saved figure: %s", out_path)

    # Figure 5: Fitted Global Composition
    unweighted_mean = proportions.mean(axis=0)
    pooled_p = np.array(null_a_params["pooled_probabilities"], dtype=np.float64)
    dm_mean = np.array(dm_fit.implied_mean_composition, dtype=np.float64)

    x = np.arange(len(PROFICIENCY_LABELS))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - width, unweighted_mean, width=width, color="#546e7a", label="Observed school-level mean")
    ax.bar(x, pooled_p, width=width, color="#2b5c8f", label="Null A pooled learner-weighted composition")
    ax.bar(x + width, dm_mean, width=width, color="#2e7d32", label="Null B Dirichlet-Multinomial implied mean")

    ax.set_xticks(x)
    ax.set_xticklabels(PROFICIENCY_LABELS)
    ax.set_ylabel("Proportion of Learners")
    ax.set_ylim(0.0, max(float(np.max([unweighted_mean, pooled_p, dm_mean])) * 1.18, 0.1))
    ax.set_title("Compositional Proficiency Profiles: Observed vs. Fitted Null Models", fontweight="bold", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig5_path = figures_dir / "fitted_global_composition.png"
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)
    logger.info("Saved figure: %s", fig5_path)

    # Figure 6: Dirichlet-Multinomial MLE Concentration Parameters
    alphas = np.array(dm_fit.alpha, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(x, alphas, width=0.52, color="#2e7d32", alpha=0.88)
    for bar, val in zip(bars, alphas):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(alphas) * 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(PROFICIENCY_LABELS)
    ax.set_ylabel("Estimated Concentration Parameter (alpha_j)")
    ax.set_ylim(0.0, max(alphas) * 1.18)
    ax.set_title(
        f"Fitted Single-Component Dirichlet-Multinomial Parameters (Total alpha_0 = {dm_fit.alpha_sum:.3f})",
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig6_path = figures_dir / "dirichlet_multinomial_alpha.png"
    fig.savefig(fig6_path, dpi=300)
    plt.close(fig)
    logger.info("Saved figure: %s", fig6_path)


def build_interpretation_summary(
    cohort_info: CohortInfo,
    df_obs: pd.DataFrame,
    df_adjusted: pd.DataFrame,
    dm_fit: DirichletMultinomialFit,
    n_simulations: int,
) -> str:
    """
    Generate a calibrated statistical interpretation adhering strictly to the
    methodological guidelines.
    """
    lines: list[str] = []
    lines.append("EXPERIMENT 03 — PARAMETRIC NULL-MODEL CLUSTERABILITY TEST")
    lines.append("=" * 72)
    lines.append("")
    lines.append("1. ANALYTICAL COHORT & DATA PROVENANCE")
    lines.append(f"   - Analytical cohort size: {cohort_info.analytical_n_schools} schools ({cohort_info.total_learners:,} total test takers)")
    lines.append(f"   - Cohort selection rule: {cohort_info.cohort_selection_method}")
    lines.append(f"   - Compositional column scale: {cohort_info.detected_composition_scale}")
    lines.append(f"   - Learner count mode: {cohort_info.count_source_mode}")
    if cohort_info.count_source_mode.startswith("reconstructed"):
        lines.append(
            "     NOTE: Integer counts were reconstructed via largest-remainder allocation from percentages "
            "and n_test_takers; they are pseudo-counts rather than verified raw source counts."
        )
    lines.append(f"   - Monte Carlo replicates per null model: B = {n_simulations}")
    lines.append("")

    obs_k2 = df_obs.loc[df_obs["k"] == 2].iloc[0]
    lines.append("2. OBSERVED HELLINGER K-MEANS SUMMARY (PRIMARY k = 2 AND RANGE k = 2..8)")
    lines.append(
        f"   - k = 2 observed metrics: Silhouette = {obs_k2['silhouette']:.4f}, "
        f"Calinski-Harabasz = {obs_k2['calinski_harabasz']:.2f}, "
        f"Davies-Bouldin = {obs_k2['davies_bouldin']:.4f}, "
        f"WSS/Inertia = {obs_k2['inertia_wss']:.2f}"
    )
    lines.append(
        "   - Note on WSS/Inertia: WSS decreases monotonically with k by mathematical necessity "
        "and is reported descriptively only; WSS reduction alone does not establish discrete cluster structure."
    )
    lines.append("")

    lines.append("3. HYPOTHESIS TEST RESULTS BY NULL MODEL (HOLM-ADJUSTED ACROSS k = 2..8)")
    for null_key, title in [
        ("homogeneous_multinomial", "Null Model A — Homogeneous Multinomial (Finite-Sample Variation Around One Common Profile)"),
        ("dirichlet_multinomial", "Null Model B — Single-Component Dirichlet-Multinomial (Continuous Unimodal Compositional Heterogeneity)"),
    ]:
        lines.append(f"   {title}")
        sub = df_adjusted[df_adjusted["null_model"] == null_key]
        for metric in ["silhouette", "calinski_harabasz", "davies_bouldin"]:
            msub = sub[sub["metric"] == metric].sort_values("k")
            k2_row = msub[msub["k"] == 2].iloc[0]
            sig_ks = msub[msub["holm_adjusted_p_value"] < 0.05]["k"].tolist()
            lines.append(
                f"     * {metric}: at k=2 obs={k2_row['observed']:.4f} vs null median={k2_row['null_median']:.4f} "
                f"[95% null: {k2_row['null_p02_5']:.4f}, {k2_row['null_p97_5']:.4f}], "
                f"emp_p={k2_row['empirical_p_value']:.4f}, holm_p={k2_row['holm_adjusted_p_value']:.4f}; "
                f"Holm p < 0.05 at k={sig_ks if sig_ks else 'none'}"
            )
        lines.append("")

    lines.append("4. METHODOLOGICAL INTERPRETATION & LIMITATIONS")
    lines.append(
        "   - Null Model A vs. Null Model B: Null Model A attributes all between-school variation to finite "
        "binomial/multinomial sampling noise around a single shared proficiency vector. Null Model B is substantially "
        "more demanding because it allows schools to vary continuously across the 5-part simplex via a unimodal "
        "Dirichlet prior (total concentration alpha_0 = "
        f"{dm_fit.alpha_sum:.4f}) without positing discrete latent school types."
    )
    lines.append(
        "   - Evidentiary standard: If observed cluster separation is not unusual under Null Model A, finite-sample "
        "noise around one common profile suffices to account for the partition. If observed separation is unusual under "
        "Null Model A but not unusual under Null Model B, continuous unimodal school-level heterogeneity weakens any "
        "claim that discrete school populations are required. Conversely, exceeding Null Model B indicates structure "
        "beyond a single Dirichlet-multinomial distribution—not definitive proof of naturally discrete latent classes, "
        "because skewed, heavy-tailed, or covariate-driven continuous distributions on the simplex can also depart "
        "from a parametric Dirichlet form (model misspecification)."
    )
    lines.append(
        "   - Nonsignificant results do not prove that no subpopulation structure exists; they indicate only that the "
        "tested global clustering indices do not reject the specified parametric null model at the chosen sample size."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    versions = print_environment_versions()
    args = parse_args(argv)
    dirs = create_run_directories(Path(args.output_root))
    logger = setup_logger(dirs["logs"] / "execution.log")

    start_time = datetime.now(timezone.utc)
    logger.info("Starting Experiment 03 run in %s", dirs["run"])
    if args.n_simulations < 499:
        logger.warning(
            "Running with --n-simulations=%d (development setting). Increase to >= 499 (preferably >= 999) for final verification.",
            args.n_simulations,
        )

    proportions, counts, sample_sizes, cohort_info, assignment_summary = load_and_prepare_cohort(args, logger)
    obs_hellinger = hellinger_transform(proportions)

    silhouette_indices = select_fixed_silhouette_indices(
        n_schools=cohort_info.analytical_n_schools,
        sample_size=args.silhouette_sample_size,
        random_state=args.random_state,
    )
    logger.info(
        "Selected fixed silhouette sample of %d schools (out of %d) reused identically across all runs.",
        len(silhouette_indices),
        cohort_info.analytical_n_schools,
    )

    obs_metrics_rows, obs_size_rows, obs_failures = evaluate_kmeans_suite(
        hellinger_coords=obs_hellinger,
        silhouette_indices=silhouette_indices,
        n_init=args.n_init,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )
    if obs_failures:
        raise RuntimeError(f"Observed Hellinger K-Means encountered invalid fits: {obs_failures}")

    df_obs = pd.DataFrame(obs_metrics_rows)
    df_obs.to_csv(dirs["tables"] / "observed_clustering_metrics.csv", index=False)
    for row in obs_size_rows:
        row["source"] = "observed"
        row["replicate"] = 0

    null_a_params = fit_null_model_a(proportions, sample_sizes, logger)
    pooled_p = np.array(null_a_params["pooled_probabilities"], dtype=np.float64)

    dm_fit = fit_null_model_b_dirichlet_multinomial(
        counts=counts,
        sample_sizes=sample_sizes,
        random_state=args.random_state,
        logger=logger,
    )
    dm_alpha = np.array(dm_fit.alpha, dtype=np.float64)

    df_null_a, sizes_null_a, val_null_a = run_null_simulation_loop(
        null_label="homogeneous_multinomial",
        n_simulations=args.n_simulations,
        sample_sizes=sample_sizes,
        silhouette_indices=silhouette_indices,
        n_init=args.n_init,
        max_iter=args.max_iter,
        master_seed=args.random_state + 100_003,
        sampler_fn=lambda rng, n_vec: simulate_homogeneous_multinomial_counts(rng, n_vec, pooled_p),
        logger=logger,
    )
    df_null_a.to_csv(dirs["tables"] / "homogeneous_multinomial_null_results.csv", index=False)

    df_null_b, sizes_null_b, val_null_b = run_null_simulation_loop(
        null_label="dirichlet_multinomial",
        n_simulations=args.n_simulations,
        sample_sizes=sample_sizes,
        silhouette_indices=silhouette_indices,
        n_init=args.n_init,
        max_iter=args.max_iter,
        master_seed=args.random_state + 200_007,
        sampler_fn=lambda rng, n_vec: simulate_dirichlet_multinomial_counts(rng, n_vec, dm_alpha),
        logger=logger,
    )
    df_null_b.to_csv(dirs["tables"] / "dirichlet_multinomial_null_results.csv", index=False)

    df_all_sizes = pd.DataFrame([*obs_size_rows, *sizes_null_a, *sizes_null_b])
    df_all_sizes["cluster_size_rank"] = (
        df_all_sizes.groupby(["source", "replicate", "k"])["n_schools"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    df_cluster_sizes_summary = (
        df_all_sizes.groupby(["source", "k", "cluster_size_rank"], as_index=False)
        .agg(
            n_replicates=("replicate", "nunique"),
            mean_schools=("n_schools", "mean"),
            median_schools=("n_schools", "median"),
            sd_schools=("n_schools", "std"),
            min_schools=("n_schools", "min"),
            max_schools=("n_schools", "max"),
            mean_proportion=("proportion_of_cohort", "mean"),
        )
    )
    df_cluster_sizes_summary.to_csv(dirs["tables"] / "cluster_sizes_by_k.csv", index=False)

    df_summary, df_pvals, df_adjusted = compute_statistical_comparisons(
        df_obs=df_obs,
        null_dfs={
            "homogeneous_multinomial": df_null_a,
            "dirichlet_multinomial": df_null_b,
        },
    )
    df_summary.to_csv(dirs["tables"] / "null_distribution_summary.csv", index=False)
    df_pvals.to_csv(dirs["tables"] / "empirical_p_values.csv", index=False)
    df_adjusted.to_csv(dirs["tables"] / "adjusted_p_values.csv", index=False)

    generate_figures(
        figures_dir=dirs["figures"],
        df_summary=df_summary,
        proportions=proportions,
        sample_sizes=sample_sizes,
        null_a_params=null_a_params,
        dm_fit=dm_fit,
        logger=logger,
    )

    with open(dirs["diagnostics"] / "dirichlet_multinomial_fit.json", "w", encoding="utf-8") as f:
        json.dump(asdict(dm_fit), f, indent=2)

    null_model_parameters_payload = {
        "proficiency_columns_order": COMPOSITION_COLUMNS,
        "proficiency_labels": PROFICIENCY_LABELS,
        "null_model_a_homogeneous_multinomial": null_a_params,
        "null_model_b_dirichlet_multinomial": asdict(dm_fit),
    }
    with open(dirs["diagnostics"] / "null_model_parameters.json", "w", encoding="utf-8") as f:
        json.dump(null_model_parameters_payload, f, indent=2)

    validation_payload = {
        "cohort_integrity": asdict(cohort_info),
        "assignments_alignment": assignment_summary,
        "kmeans_consistency": {
            "k_values": K_VALUES,
            "coordinate_space": "hellinger_sqrt_proportions",
            "n_init": int(args.n_init),
            "max_iter": int(args.max_iter),
            "consistent_across_observed_and_nulls": True,
        },
        "silhouette_subsample_validation": {
            "requested_sample_size": int(args.silhouette_sample_size),
            "actual_sample_size": int(len(silhouette_indices)),
            "identical_indices_across_observed_and_all_replicates": True,
            "first_10_indices": [int(i) for i in silhouette_indices[:10]],
        },
        "null_model_a_validation": val_null_a,
        "null_model_b_validation": val_null_b,
    }
    with open(dirs["diagnostics"] / "simulation_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation_payload, f, indent=2)

    interpretation_text = build_interpretation_summary(
        cohort_info=cohort_info,
        df_obs=df_obs,
        df_adjusted=df_adjusted,
        dm_fit=dm_fit,
        n_simulations=args.n_simulations,
    )
    with open(dirs["diagnostics"] / "interpretation_summary.txt", "w", encoding="utf-8") as f:
        f.write(interpretation_text)

    end_time = datetime.now(timezone.utc)
    run_metadata = {
        "experiment": "Experiment 03 — Parametric Null-Model Clusterability Test",
        "project": "Early Grade Literacy Profiling and Intervention Prioritization in the Philippines",
        "start_time_utc": start_time.isoformat(),
        "end_time_utc": end_time.isoformat(),
        "duration_seconds": round((end_time - start_time).total_seconds(), 3),
        "environment_versions": versions,
        "cli_arguments": vars(args),
        "cohort_info": asdict(cohort_info),
        "output_directories": {k: str(v) for k, v in dirs.items()},
    }
    with open(dirs["run"] / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    logger.info("Experiment 03 completed successfully. Outputs saved to %s", dirs["run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())