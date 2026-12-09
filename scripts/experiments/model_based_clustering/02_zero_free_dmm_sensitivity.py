#!/usr/bin/env python3
"""
Experiment 09 — Zero-Free DMM Sensitivity Analysis and Assignment Stability.

Evaluates whether the latent proficiency distributions identified by a finite
Dirichlet-Multinomial Mixture (DMM) model on the Philippine DepEd CRLA 2025–2026
dataset persist when schools with zero counts in any of the five proficiency
categories are excluded.

Methodological Scope:
- Descriptive sensitivity analysis (non-causal).
- Models unmodified integer counts directly via Dirichlet-Multinomial mixtures.
- Does not overwrite or modify the original dataset or original DMM run outputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# Constants & Verified Reference Figures
# ---------------------------------------------------------------------------

COUNT_COLS: List[str] = [
    "school_low_emerging_total",
    "school_high_emerging_total",
    "school_developing_total",
    "school_transitioning_total",
    "school_at_grade_level_total",
]

CATEGORY_LABELS: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

DENOM_COL: str = "n_test_takers"
ID_COL: str = "school_id"
REGION_COL: str = "region"

EXPECTED_TOTAL_SCHOOLS: int = 6121
EXPECTED_ELIGIBLE_SCHOOLS: int = 5841
EXPECTED_ZERO_BEARING_SCHOOLS: int = 2094
EXPECTED_ZERO_FREE_SCHOOLS: int = 3747
EXPECTED_TOTAL_ZERO_CELLS: int = 2789
EXPECTED_CATEGORY_ZEROS: Dict[str, int] = {
    "school_low_emerging_total": 122,
    "school_high_emerging_total": 1274,
    "school_developing_total": 479,
    "school_transitioning_total": 92,
    "school_at_grade_level_total": 822,
}
EXPECTED_ORIG_G3_SIZES: Dict[str, int] = {
    "C1": 832,
    "C2": 3866,
    "C3": 1143,
}

ALPHA_MIN: float = 1e-6
ALPHA_MAX: float = 1e6
PI_MIN: float = 1e-12


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class DMMFitResult:
    """Container for a single DMM EM initialization fit."""

    g: int
    init_id: int
    converged: bool
    n_iter: int
    log_likelihood: float
    bic: float
    aic: float
    icl: float
    total_entropy: float
    mean_entropy: float
    mean_max_posterior: float
    pi: np.ndarray  # shape (G,)
    alpha: np.ndarray  # shape (G, K)
    responsibilities: np.ndarray  # shape (N, G)
    labels: np.ndarray  # shape (N,), 0-indexed integers
    elapsed_sec: float
    warning_messages: List[str]


# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------


def setup_logger(log_path: Optional[Path] = None) -> logging.Logger:
    """Configure deterministic console and optional file logging."""
    logger = logging.getLogger("experiment_09_zero_free_dmm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Step 1: Data Validation & Zero-Free Cohort Construction
# ---------------------------------------------------------------------------


def validate_and_build_zero_free_cohort(
    data_csv: Path,
    zero_free_csv: Path,
    min_denom: int,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load raw CRLA dataset, validate integrity, reproduce verified zero diagnostics,
    and construct the strictly positive zero-free cohort (x_ij > 0 for all j).
    """
    if not data_csv.exists():
        raise FileNotFoundError(f"Input dataset not found: {data_csv}")

    df = pd.read_csv(data_csv)
    required_cols = [ID_COL, REGION_COL, DENOM_COL] + COUNT_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {data_csv}: {missing_cols}")

    null_counts = df[required_cols].isna().sum()
    if int(null_counts.sum()) > 0:
        raise ValueError(
            f"Missing values detected in required columns:\n{null_counts[null_counts > 0]}"
        )

    if df[ID_COL].duplicated().any():
        n_dup = int(df[ID_COL].duplicated().sum())
        raise ValueError(f"Duplicate {ID_COL} entries detected: {n_dup} duplicates.")

    for col in [DENOM_COL] + COUNT_COLS:
        vals = df[col].to_numpy()
        if not np.issubdtype(vals.dtype, np.number):
            raise TypeError(f"Column {col} must be numeric, got {vals.dtype}.")
        if np.any(vals < 0):
            raise ValueError(f"Negative values found in column {col}.")
        if not np.all(np.isclose(vals, np.round(vals), atol=1e-9)):
            raise ValueError(f"Non-integer values found in column {col}.")
        df[col] = np.round(vals).astype(np.int64)

    row_sums = df[COUNT_COLS].sum(axis=1)
    mismatch_mask = row_sums != df[DENOM_COL]
    if mismatch_mask.any():
        n_mismatch = int(mismatch_mask.sum())
        raise ValueError(
            f"Row sum of proficiency counts does not equal {DENOM_COL} for {n_mismatch} schools."
        )

    n_total = len(df)
    if n_total != EXPECTED_TOTAL_SCHOOLS:
        logger.warning(
            "Dataset row count (%d) differs from expected (%d).",
            n_total,
            EXPECTED_TOTAL_SCHOOLS,
        )

    eligible_df = df.loc[df[DENOM_COL] >= min_denom].copy().reset_index(drop=True)
    n_eligible = len(eligible_df)
    if min_denom == 12 and n_eligible != EXPECTED_ELIGIBLE_SCHOOLS:
        raise AssertionError(
            f"Expected {EXPECTED_ELIGIBLE_SCHOOLS} eligible schools (n >= 12), got {n_eligible}."
        )

    counts_mat = eligible_df[COUNT_COLS].to_numpy(dtype=np.int64)
    zero_mask = counts_mat == 0
    has_any_zero = zero_mask.any(axis=1)
    is_zero_free = ~has_any_zero

    n_zero_bearing = int(has_any_zero.sum())
    n_zero_free = int(is_zero_free.sum())
    total_cells = int(counts_mat.size)
    total_zero_cells = int(zero_mask.sum())

    if min_denom == 12:
        if n_zero_bearing != EXPECTED_ZERO_BEARING_SCHOOLS:
            raise AssertionError(
                f"Expected {EXPECTED_ZERO_BEARING_SCHOOLS} zero-bearing schools, got {n_zero_bearing}."
            )
        if n_zero_free != EXPECTED_ZERO_FREE_SCHOOLS:
            raise AssertionError(
                f"Expected {EXPECTED_ZERO_FREE_SCHOOLS} zero-free schools, got {n_zero_free}."
            )
        if total_zero_cells != EXPECTED_TOTAL_ZERO_CELLS:
            raise AssertionError(
                f"Expected {EXPECTED_TOTAL_ZERO_CELLS} zero cells, got {total_zero_cells}."
            )

    diag_rows: List[Dict[str, Any]] = [
        {
            "metric_type": "cohort_summary",
            "category_column": "ALL",
            "category_label": "Entire dataset",
            "school_count": n_total,
            "percentage_of_eligible": round(100.0 * n_total / n_eligible, 4),
            "zero_cell_count": int((df[COUNT_COLS].to_numpy() == 0).sum()),
            "total_cell_count": int(df[COUNT_COLS].size),
            "zero_cell_percentage": round(
                100.0 * float((df[COUNT_COLS].to_numpy() == 0).sum()) / df[COUNT_COLS].size,
                4,
            ),
            "verified_reference": EXPECTED_TOTAL_SCHOOLS,
            "matches_verified": n_total == EXPECTED_TOTAL_SCHOOLS,
        },
        {
            "metric_type": "cohort_summary",
            "category_column": "ALL",
            "category_label": f"Eligible schools (n >= {min_denom})",
            "school_count": n_eligible,
            "percentage_of_eligible": 100.0,
            "zero_cell_count": total_zero_cells,
            "total_cell_count": total_cells,
            "zero_cell_percentage": round(100.0 * total_zero_cells / total_cells, 4),
            "verified_reference": EXPECTED_ELIGIBLE_SCHOOLS,
            "matches_verified": n_eligible == EXPECTED_ELIGIBLE_SCHOOLS,
        },
        {
            "metric_type": "cohort_summary",
            "category_column": "ALL",
            "category_label": "Eligible schools with >= 1 zero count",
            "school_count": n_zero_bearing,
            "percentage_of_eligible": round(100.0 * n_zero_bearing / n_eligible, 4),
            "zero_cell_count": total_zero_cells,
            "total_cell_count": n_zero_bearing * len(COUNT_COLS),
            "zero_cell_percentage": round(
                100.0 * total_zero_cells / (n_zero_bearing * len(COUNT_COLS)), 4
            ),
            "verified_reference": EXPECTED_ZERO_BEARING_SCHOOLS,
            "matches_verified": n_zero_bearing == EXPECTED_ZERO_BEARING_SCHOOLS,
        },
        {
            "metric_type": "cohort_summary",
            "category_column": "ALL",
            "category_label": "Eligible zero-free schools (all 5 counts > 0)",
            "school_count": n_zero_free,
            "percentage_of_eligible": round(100.0 * n_zero_free / n_eligible, 4),
            "zero_cell_count": 0,
            "total_cell_count": n_zero_free * len(COUNT_COLS),
            "zero_cell_percentage": 0.0,
            "verified_reference": EXPECTED_ZERO_FREE_SCHOOLS,
            "matches_verified": n_zero_free == EXPECTED_ZERO_FREE_SCHOOLS,
        },
    ]

    for col, label in zip(COUNT_COLS, CATEGORY_LABELS):
        cat_zeros = int((eligible_df[col] == 0).sum())
        expected_cat = EXPECTED_CATEGORY_ZEROS[col]
        if min_denom == 12 and cat_zeros != expected_cat:
            raise AssertionError(
                f"Category {col} zero count ({cat_zeros}) != verified ({expected_cat})."
            )
        diag_rows.append(
            {
                "metric_type": "category_zero_diagnostics",
                "category_column": col,
                "category_label": label,
                "school_count": cat_zeros,
                "percentage_of_eligible": round(100.0 * cat_zeros / n_eligible, 4),
                "zero_cell_count": cat_zeros,
                "total_cell_count": n_eligible,
                "zero_cell_percentage": round(100.0 * cat_zeros / n_eligible, 4),
                "verified_reference": expected_cat,
                "matches_verified": cat_zeros == expected_cat,
            }
        )

    diagnostics_df = pd.DataFrame(diag_rows)

    zero_free_df = eligible_df.loc[is_zero_free].copy().reset_index(drop=True)
    zf_counts = zero_free_df[COUNT_COLS].to_numpy(dtype=np.int64)
    if not np.all(zf_counts > 0):
        raise AssertionError("Zero-free cohort contains non-positive counts.")
    if not np.all(zf_counts.sum(axis=1) == zero_free_df[DENOM_COL].to_numpy()):
        raise AssertionError("Zero-free cohort row sums do not equal n_test_takers.")
    if zero_free_df[ID_COL].duplicated().any():
        raise AssertionError("Zero-free cohort contains duplicate school_id values.")
    if zero_free_df[required_cols].isna().any().any():
        raise AssertionError("Zero-free cohort contains missing values.")

    zero_free_csv.parent.mkdir(parents=True, exist_ok=True)
    zero_free_df.to_csv(zero_free_csv, index=False)
    logger.info(
        "Validated dataset (%d total -> %d eligible -> %d zero-free, %.2f%%). Saved: %s",
        n_total,
        n_eligible,
        n_zero_free,
        100.0 * n_zero_free / n_eligible,
        zero_free_csv,
    )

    validation_summary = {
        "total_schools": n_total,
        "eligible_schools": n_eligible,
        "zero_bearing_schools": n_zero_bearing,
        "zero_free_schools": n_zero_free,
        "zero_free_pct_of_eligible": round(100.0 * n_zero_free / n_eligible, 4),
        "total_zero_cells_eligible": total_zero_cells,
        "total_cells_eligible": total_cells,
        "zero_cell_pct_eligible": round(100.0 * total_zero_cells / total_cells, 4),
        "category_zero_counts": {
            col: int((eligible_df[col] == 0).sum()) for col in COUNT_COLS
        },
        "all_verified_checks_passed": True,
    }
    return eligible_df, zero_free_df, diagnostics_df, validation_summary


# ---------------------------------------------------------------------------
# Step 10: Population Selection Comparison (Zero-Free vs Zero-Bearing)
# ---------------------------------------------------------------------------


def analyze_population_selection(
    eligible_df: pd.DataFrame,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compare zero-free (all 5 counts > 0) vs zero-bearing (>= 1 zero count)
    schools among all eligible schools on sample size, denominator distribution,
    proficiency shares, and regional composition.
    """
    df = eligible_df.copy()
    has_zero = (df[COUNT_COLS].to_numpy() == 0).any(axis=1)
    zf = df.loc[~has_zero].copy()
    zb = df.loc[has_zero].copy()

    rows: List[Dict[str, Any]] = []

    rows.append(
        {
            "section": "sample_size",
            "metric": "number_of_schools",
            "zero_free_value": float(len(zf)),
            "zero_bearing_value": float(len(zb)),
            "difference_zf_minus_zb": float(len(zf) - len(zb)),
            "notes": f"Zero-free={100*len(zf)/len(df):.2f}%, Zero-bearing={100*len(zb)/len(df):.2f}%",
        }
    )

    zf_n = zf[DENOM_COL].to_numpy(dtype=float)
    zb_n = zb[DENOM_COL].to_numpy(dtype=float)
    mwu_stat, mwu_p = mannwhitneyu(zf_n, zb_n, alternative="two-sided")

    denom_stats = [
        ("n_test_takers_mean", np.mean(zf_n), np.mean(zb_n)),
        ("n_test_takers_sd", np.std(zf_n, ddof=1), np.std(zb_n, ddof=1)),
        ("n_test_takers_median", np.median(zf_n), np.median(zb_n)),
        ("n_test_takers_q25", np.percentile(zf_n, 25), np.percentile(zb_n, 25)),
        ("n_test_takers_q75", np.percentile(zf_n, 75), np.percentile(zb_n, 75)),
        ("n_test_takers_min", np.min(zf_n), np.min(zb_n)),
        ("n_test_takers_max", np.max(zf_n), np.max(zb_n)),
    ]
    for name, v_zf, v_zb in denom_stats:
        rows.append(
            {
                "section": "denominator_distribution",
                "metric": name,
                "zero_free_value": round(float(v_zf), 4),
                "zero_bearing_value": round(float(v_zb), 4),
                "difference_zf_minus_zb": round(float(v_zf - v_zb), 4),
                "notes": f"Mann-Whitney U={mwu_stat:.1f}, p={mwu_p:.3e}",
            }
        )

    zf_shares = zf[COUNT_COLS].to_numpy(dtype=float) / zf_n[:, None]
    zb_shares = zb[COUNT_COLS].to_numpy(dtype=float) / zb_n[:, None]

    zf_pooled = zf[COUNT_COLS].sum(axis=0).to_numpy(dtype=float) / zf_n.sum()
    zb_pooled = zb[COUNT_COLS].sum(axis=0).to_numpy(dtype=float) / zb_n.sum()

    for j, (col, label) in enumerate(zip(COUNT_COLS, CATEGORY_LABELS)):
        rows.append(
            {
                "section": "proficiency_overall_pooled_share",
                "metric": f"{label} ({col})",
                "zero_free_value": round(float(zf_pooled[j]), 6),
                "zero_bearing_value": round(float(zb_pooled[j]), 6),
                "difference_zf_minus_zb": round(float(zf_pooled[j] - zb_pooled[j]), 6),
                "notes": "Pooled sum(x_ij) / sum(n_i)",
            }
        )
        m_zf, m_zb = float(np.mean(zf_shares[:, j])), float(np.mean(zb_shares[:, j]))
        rows.append(
            {
                "section": "proficiency_school_mean_share",
                "metric": f"{label} ({col})",
                "zero_free_value": round(m_zf, 6),
                "zero_bearing_value": round(m_zb, 6),
                "difference_zf_minus_zb": round(m_zf - m_zb, 6),
                "notes": "Unweighted school-level mean(x_ij / n_i)",
            }
        )
        med_zf, med_zb = float(np.median(zf_shares[:, j])), float(np.median(zb_shares[:, j]))
        rows.append(
            {
                "section": "proficiency_school_median_share",
                "metric": f"{label} ({col})",
                "zero_free_value": round(med_zf, 6),
                "zero_bearing_value": round(med_zb, 6),
                "difference_zf_minus_zb": round(med_zf - med_zb, 6),
                "notes": "Unweighted school-level median(x_ij / n_i)",
            }
        )

    reg_ct = pd.crosstab(df[REGION_COL], np.where(has_zero, "zero_bearing", "zero_free"))
    for col_name in ["zero_free", "zero_bearing"]:
        if col_name not in reg_ct.columns:
            reg_ct[col_name] = 0
    reg_ct = reg_ct[["zero_free", "zero_bearing"]]
    chi2_stat, chi2_p, chi2_dof, _ = chi2_contingency(reg_ct.to_numpy())

    zf_reg_share = reg_ct["zero_free"] / reg_ct["zero_free"].sum()
    zb_reg_share = reg_ct["zero_bearing"] / reg_ct["zero_bearing"].sum()

    for reg in reg_ct.index:
        zf_cnt = int(reg_ct.loc[reg, "zero_free"])
        zb_cnt = int(reg_ct.loc[reg, "zero_bearing"])
        zf_prop = float(zf_reg_share.loc[reg])
        zb_prop = float(zb_reg_share.loc[reg])
        rows.append(
            {
                "section": "regional_composition_share",
                "metric": str(reg),
                "zero_free_value": round(zf_prop, 6),
                "zero_bearing_value": round(zb_prop, 6),
                "difference_zf_minus_zb": round(zf_prop - zb_prop, 6),
                "notes": (
                    f"Counts: ZF={zf_cnt}, ZB={zb_cnt} | "
                    f"Chi2={chi2_stat:.2f} (dof={chi2_dof}, p={chi2_p:.3e})"
                ),
            }
        )

    comp_df = pd.DataFrame(rows)
    summary = {
        "n_zero_free": int(len(zf)),
        "n_zero_bearing": int(len(zb)),
        "zf_median_n_test_takers": float(np.median(zf_n)),
        "zb_median_n_test_takers": float(np.median(zb_n)),
        "zf_mean_n_test_takers": float(np.mean(zf_n)),
        "zb_mean_n_test_takers": float(np.mean(zb_n)),
        "mann_whitney_u_n_test_takers": float(mwu_stat),
        "mann_whitney_p_n_test_takers": float(mwu_p),
        "region_chi2": float(chi2_stat),
        "region_chi2_dof": int(chi2_dof),
        "region_chi2_p": float(chi2_p),
        "zf_pooled_shares": {
            label: round(float(zf_pooled[j]), 6) for j, label in enumerate(CATEGORY_LABELS)
        },
        "zb_pooled_shares": {
            label: round(float(zb_pooled[j]), 6) for j, label in enumerate(CATEGORY_LABELS)
        },
    }
    logger.info(
        "Population selection comparison complete: median n_test_takers ZF=%.1f vs ZB=%.1f (MWU p=%.3e), region chi2=%.2f (p=%.3e).",
        summary["zf_median_n_test_takers"],
        summary["zb_median_n_test_takers"],
        mwu_p,
        chi2_stat,
        chi2_p,
    )
    return comp_df, summary


# ---------------------------------------------------------------------------
# Step 2: Numerically Stable Dirichlet-Multinomial Mixture (DMM) Model
# (Worker functions import scipy/sklearn locally to avoid Windows spawn/ufunc
#  pickling issues on Python 3.14.)
# ---------------------------------------------------------------------------


def compute_multinomial_log_const(counts: np.ndarray, n_trials: np.ndarray) -> np.ndarray:
    """
    Precompute log(n_i! / prod_j x_ij!) = gammaln(n_i + 1) - sum_j gammaln(x_ij + 1)
    for each observation i.
    """
    return gammaln(n_trials + 1.0) - np.sum(gammaln(counts + 1.0), axis=1)


def dm_component_log_likelihood(
    counts: np.ndarray,
    n_trials: np.ndarray,
    alpha: np.ndarray,
    log_multinom_const: np.ndarray,
) -> np.ndarray:
    """
    Compute log P(x_i | n_i, alpha_g) for all observations i = 1..N and
    components g = 1..G.
    """
    import scipy.special as sps

    alpha_0 = np.sum(alpha, axis=1)  # (G,)
    term_n = sps.gammaln(alpha_0)[None, :] - sps.gammaln(n_trials[:, None] + alpha_0[None, :])
    term_x = np.sum(
        sps.gammaln(counts[:, None, :] + alpha[None, :, :]) - sps.gammaln(alpha)[None, :, :],
        axis=2,
    )
    return log_multinom_const[:, None] + term_n + term_x


def _method_of_moments_dirichlet(
    counts: np.ndarray,
    n_trials: np.ndarray,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Estimate initial Dirichlet concentration vector alpha (shape (K,)) from
    weighted empirical proportions using Ronning / Minka moment matching.
    """
    N, K = counts.shape
    props = counts / np.maximum(n_trials[:, None], 1.0)

    if weights is None:
        w = np.full(N, 1.0 / N, dtype=float)
    else:
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            w = np.full(N, 1.0 / N, dtype=float)
        else:
            w = weights / w_sum

    mean_p = np.sum(w[:, None] * props, axis=0)
    mean_p = np.clip(mean_p, 1e-4, 1.0 - 1e-4)
    mean_p /= np.sum(mean_p)

    var_p = np.sum(w[:, None] * (props - mean_p[None, :]) ** 2, axis=0)
    mean_inv_n = float(np.sum(w / np.maximum(n_trials, 1.0)))

    denom_var = np.maximum(var_p - mean_p * (1.0 - mean_p) * mean_inv_n, 1e-6)
    numer_var = np.maximum(mean_p * (1.0 - mean_p) * (1.0 - mean_inv_n), 1e-6)
    s_est = float(np.median(numer_var / denom_var))
    s_est = float(np.clip(s_est, 1.0, 200.0))

    if rng is not None:
        s_est *= float(rng.lognormal(mean=0.0, sigma=0.35))
        jitter = rng.lognormal(mean=0.0, sigma=0.15, size=K)
        mean_p = mean_p * jitter
        mean_p /= np.sum(mean_p)

    return np.clip(s_est * mean_p, ALPHA_MIN, ALPHA_MAX)


def _initialize_parameters(
    counts: np.ndarray,
    n_trials: np.ndarray,
    g: int,
    init_id: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate diverse, deterministic initial (pi, alpha) parameters for G components.
    """
    from sklearn.cluster import KMeans

    N, K = counts.shape
    if g == 1:
        pi = np.array([1.0], dtype=float)
        alpha = _method_of_moments_dirichlet(counts, n_trials, rng=rng)[None, :]
        return pi, alpha

    props = counts / np.maximum(n_trials[:, None], 1.0)
    alpha = np.zeros((g, K), dtype=float)

    if init_id % 3 == 0:
        km_seed = int(rng.integers(0, 2**31 - 1))
        km = KMeans(n_clusters=g, n_init=1, max_iter=50, random_state=km_seed)
        cluster_ids = km.fit_predict(props)
        pi = np.zeros(g, dtype=float)
        for comp in range(g):
            mask = cluster_ids == comp
            if int(mask.sum()) >= 2:
                pi[comp] = float(mask.mean())
                alpha[comp] = _method_of_moments_dirichlet(
                    counts[mask], n_trials[mask], rng=rng
                )
            else:
                pi[comp] = 1.0 / g
                alpha[comp] = _method_of_moments_dirichlet(counts, n_trials, rng=rng)
        pi = np.clip(pi, 1e-3, 1.0)
        pi /= np.sum(pi)
    elif init_id % 3 == 1:
        resp = rng.dirichlet(np.ones(g) * 0.8, size=N)
        pi = np.mean(resp, axis=0)
        pi = np.clip(pi, 1e-3, 1.0)
        pi /= np.sum(pi)
        for comp in range(g):
            alpha[comp] = _method_of_moments_dirichlet(
                counts, n_trials, weights=resp[:, comp], rng=rng
            )
    else:
        seed_indices = rng.choice(N, size=g, replace=False)
        pi = rng.dirichlet(np.ones(g) * 2.0)
        pi = np.clip(pi, 1e-3, 1.0)
        pi /= np.sum(pi)
        for comp, idx in enumerate(seed_indices):
            base_p = np.clip(props[idx], 1e-3, 1.0 - 1e-3)
            base_p /= np.sum(base_p)
            scale = float(rng.uniform(3.0, 60.0))
            alpha[comp] = np.clip(scale * base_p, ALPHA_MIN, ALPHA_MAX)

    return pi, alpha


def _update_alpha_minka_mm(
    counts: np.ndarray,
    n_trials: np.ndarray,
    gamma_g: np.ndarray,
    alpha_g: np.ndarray,
    n_inner_steps: int = 25,
    inner_tol: float = 1e-8,
) -> np.ndarray:
    """
    Minka's Minorize-Maximize (MM) fixed-point update for Dirichlet-Multinomial
    concentration parameters alpha_g weighted by component responsibilities gamma_g.
    """
    import scipy.special as sps

    w_sum = float(np.sum(gamma_g))
    if w_sum <= 1e-12:
        return alpha_g.copy()

    a = np.clip(alpha_g.copy(), ALPHA_MIN, ALPHA_MAX)
    for _ in range(n_inner_steps):
        a0 = float(np.sum(a))
        num = np.sum(
            gamma_g[:, None] * (sps.digamma(counts + a[None, :]) - sps.digamma(a)[None, :]),
            axis=0,
        )
        den = float(np.sum(gamma_g * (sps.digamma(n_trials + a0) - sps.digamma(a0))))

        if den <= 1e-15 or not np.all(np.isfinite(num)) or not np.isfinite(den):
            break

        a_new = a * np.maximum(num, 1e-15) / den
        a_new = np.clip(a_new, ALPHA_MIN, ALPHA_MAX)

        rel_diff = float(np.max(np.abs(a_new - a) / np.maximum(1.0, a)))
        a = a_new
        if rel_diff < inner_tol:
            break

    return a


def _update_alpha_lbfgs_fallback(
    counts: np.ndarray,
    n_trials: np.ndarray,
    gamma_g: np.ndarray,
    alpha_g: np.ndarray,
) -> np.ndarray:
    """Fallback L-BFGS-B optimizer in log-alpha space if MM step stalls."""
    import scipy.optimize as sp_opt
    import scipy.special as sps

    def neg_q_and_grad(log_a: np.ndarray) -> Tuple[float, np.ndarray]:
        a = np.exp(np.clip(log_a, math.log(ALPHA_MIN), math.log(ALPHA_MAX)))
        a0 = float(np.sum(a))
        ll_i = (
            sps.gammaln(a0)
            - sps.gammaln(n_trials + a0)
            + np.sum(sps.gammaln(counts + a[None, :]) - sps.gammaln(a)[None, :], axis=1)
        )
        obj = -float(np.sum(gamma_g * ll_i))

        grad_a0 = float(np.sum(gamma_g * (sps.digamma(a0) - sps.digamma(n_trials + a0))))
        grad_aj = np.sum(
            gamma_g[:, None] * (sps.digamma(counts + a[None, :]) - sps.digamma(a)[None, :]),
            axis=0,
        )
        grad_a = grad_a0 + grad_aj
        grad_log_a = -grad_a * a
        return obj, grad_log_a

    res = sp_opt.minimize(
        neg_q_and_grad,
        x0=np.log(np.clip(alpha_g, ALPHA_MIN, ALPHA_MAX)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(math.log(ALPHA_MIN), math.log(ALPHA_MAX))] * len(alpha_g),
        options={"maxiter": 50, "ftol": 1e-10},
    )
    return np.clip(np.exp(res.x), ALPHA_MIN, ALPHA_MAX)


def fit_dmm_single_init(
    counts: np.ndarray,
    n_trials: np.ndarray,
    log_multinom_const: np.ndarray,
    g: int,
    init_id: int,
    max_iter: int,
    tol: float,
    init_seed: int,
) -> Dict[str, Any]:
    """
    Fit a single DMM initialization via Expectation-Maximization.
    Returns a plain dictionary of built-in Python/NumPy types for safe Windows IPC.
    """
    import scipy.special as sps

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(init_seed))
    N, K = counts.shape
    warning_messages: List[str] = []

    pi, alpha = _initialize_parameters(counts, n_trials, g, init_id, rng)

    prev_ll = -np.inf
    converged = False
    n_iter = 0
    resp = np.full((N, g), 1.0 / g, dtype=float)

    for iteration in range(1, max_iter + 1):
        n_iter = iteration

        # E-step
        comp_ll = dm_component_log_likelihood(counts, n_trials, alpha, log_multinom_const)
        log_weighted = comp_ll + np.log(np.maximum(pi, PI_MIN))[None, :]
        log_norm = sps.logsumexp(log_weighted, axis=1, keepdims=True)
        log_resp = log_weighted - log_norm
        resp = np.exp(log_resp)
        resp /= np.sum(resp, axis=1, keepdims=True)

        ll = float(np.sum(log_norm))
        if not np.isfinite(ll):
            warning_messages.append(
                f"Init {init_id} (G={g}): non-finite log-likelihood at iter {iteration}."
            )
            break

        if iteration > 1 and (ll - prev_ll) < -1e-6:
            warning_messages.append(
                f"Init {init_id} (G={g}): log-likelihood decreased by {ll - prev_ll:.3e} at iter {iteration}."
            )

        if iteration > 1 and abs(ll - prev_ll) <= tol:
            converged = True
            prev_ll = ll
            break

        prev_ll = ll

        # M-step
        nk = np.sum(resp, axis=0)
        if np.any(nk < 1e-6):
            warning_messages.append(
                f"Init {init_id} (G={g}): near-empty component detected at iter {iteration} (min N_g={nk.min():.2e})."
            )
        pi = np.maximum(nk / N, PI_MIN)
        pi /= np.sum(pi)

        for comp in range(g):
            a_old = alpha[comp]
            a_new = _update_alpha_minka_mm(counts, n_trials, resp[:, comp], a_old)
            if not np.all(np.isfinite(a_new)):
                a_new = _update_alpha_lbfgs_fallback(
                    counts, n_trials, resp[:, comp], a_old
                )
            alpha[comp] = a_new

    # Final E-step at converged parameters
    comp_ll = dm_component_log_likelihood(counts, n_trials, alpha, log_multinom_const)
    log_weighted = comp_ll + np.log(np.maximum(pi, PI_MIN))[None, :]
    log_norm = sps.logsumexp(log_weighted, axis=1, keepdims=True)
    log_resp = log_weighted - log_norm
    resp = np.exp(log_resp)
    resp /= np.sum(resp, axis=1, keepdims=True)
    final_ll = float(np.sum(log_norm))

    # Canonical component ordering: sort by descending mixing proportion pi_g
    order = np.argsort(-pi)
    pi = pi[order]
    alpha = alpha[order]
    resp = resp[:, order]

    labels = np.argmax(resp, axis=1)
    max_post = np.max(resp, axis=1)
    safe_resp = np.clip(resp, 1e-300, 1.0)
    entropies = -np.sum(resp * np.log(safe_resp), axis=1)
    total_entropy = float(np.sum(entropies))
    mean_entropy = float(np.mean(entropies))
    mean_max_posterior = float(np.mean(max_post))

    n_params = (g - 1) + g * K
    bic = -2.0 * final_ll + n_params * math.log(N)
    aic = -2.0 * final_ll + 2.0 * n_params
    icl = bic + 2.0 * total_entropy

    if not converged:
        warning_messages.append(
            f"Init {init_id} (G={g}): did not converge within max_iter={max_iter} (last delta={abs(final_ll - prev_ll):.3e})."
        )

    elapsed = time.perf_counter() - t0
    return {
        "g": int(g),
        "init_id": int(init_id),
        "converged": bool(converged),
        "n_iter": int(n_iter),
        "log_likelihood": float(final_ll),
        "bic": float(bic),
        "aic": float(aic),
        "icl": float(icl),
        "total_entropy": float(total_entropy),
        "mean_entropy": float(mean_entropy),
        "mean_max_posterior": float(mean_max_posterior),
        "pi": pi,
        "alpha": alpha,
        "responsibilities": resp,
        "labels": labels,
        "elapsed_sec": float(elapsed),
        "warning_messages": warning_messages,
    }


def fit_dmm_grid(
    counts: np.ndarray,
    n_trials: np.ndarray,
    g_values: Sequence[int],
    n_init: int,
    max_iter: int,
    tol: float,
    seed: int,
    n_jobs: int,
    logger: logging.Logger,
) -> Tuple[Dict[int, DMMFitResult], pd.DataFrame, pd.DataFrame]:
    """
    Fit DMM across all candidate G values with n_init deterministic initializations.
    Returns best fit per G, model_selection DataFrame, and initialization_stability DataFrame.
    """
    N, K = counts.shape
    log_multinom_const = compute_multinomial_log_const(counts, n_trials)
    root_ss = np.random.SeedSequence(seed)
    g_seeds = root_ss.spawn(len(g_values))

    best_fits: Dict[int, DMMFitResult] = {}
    selection_rows: List[Dict[str, Any]] = []
    stability_rows: List[Dict[str, Any]] = []

    for g, g_ss in zip(g_values, g_seeds):
        init_seeds = [
            int(s.generate_state(1, dtype=np.uint64)[0]) for s in g_ss.spawn(n_init)
        ]
        raw_fits: List[Dict[str, Any]] = Parallel(n_jobs=n_jobs)(
            delayed(fit_dmm_single_init)(
                counts=counts,
                n_trials=n_trials,
                log_multinom_const=log_multinom_const,
                g=g,
                init_id=i,
                max_iter=max_iter,
                tol=tol,
                init_seed=init_seeds[i],
            )
            for i in range(n_init)
        )
        fits = [DMMFitResult(**rf) for rf in raw_fits]

        for f in fits:
            for msg in f.warning_messages:
                logger.warning(msg)

        finite_fits = [f for f in fits if np.isfinite(f.log_likelihood)]
        if not finite_fits:
            raise RuntimeError(f"All {n_init} initializations failed for G={g}.")
        best_fit = max(finite_fits, key=lambda f: f.log_likelihood)
        best_fits[g] = best_fit

        if g == 1:
            mean_pw_ari = 1.0
            sd_pw_ari = 0.0
            min_pw_ari = 1.0
            max_pw_ari = 1.0
        else:
            pw_aris: List[float] = []
            for idx_a in range(len(finite_fits)):
                for idx_b in range(idx_a + 1, len(finite_fits)):
                    pw_aris.append(
                        float(
                            adjusted_rand_score(
                                finite_fits[idx_a].labels, finite_fits[idx_b].labels
                            )
                        )
                    )
            mean_pw_ari = float(np.mean(pw_aris)) if pw_aris else 1.0
            sd_pw_ari = float(np.std(pw_aris, ddof=1)) if len(pw_aris) > 1 else 0.0
            min_pw_ari = float(np.min(pw_aris)) if pw_aris else 1.0
            max_pw_ari = float(np.max(pw_aris)) if pw_aris else 1.0

        n_converged = sum(1 for f in fits if f.converged)
        n_params = (g - 1) + g * K
        hard_counts = np.bincount(best_fit.labels, minlength=g)

        selection_rows.append(
            {
                "G": g,
                "n_schools": N,
                "n_params": n_params,
                "log_likelihood": round(best_fit.log_likelihood, 6),
                "bic": round(best_fit.bic, 6),
                "aic": round(best_fit.aic, 6),
                "icl": round(best_fit.icl, 6),
                "total_entropy": round(best_fit.total_entropy, 6),
                "mean_entropy": round(best_fit.mean_entropy, 6),
                "mean_max_posterior": round(best_fit.mean_max_posterior, 6),
                "mean_pairwise_ari": round(mean_pw_ari, 6),
                "sd_pairwise_ari": round(sd_pw_ari, 6),
                "min_pairwise_ari": round(min_pw_ari, 6),
                "max_pairwise_ari": round(max_pw_ari, 6),
                "n_init": n_init,
                "n_converged": n_converged,
                "convergence_rate": round(n_converged / n_init, 4),
                "best_init_id": best_fit.init_id,
                "best_init_converged": best_fit.converged,
                "best_init_n_iter": best_fit.n_iter,
                "min_component_pi": round(float(np.min(best_fit.pi)), 6),
                "max_component_pi": round(float(np.max(best_fit.pi)), 6),
                "min_hard_assigned_schools": int(np.min(hard_counts)),
                "max_hard_assigned_schools": int(np.max(hard_counts)),
            }
        )

        for f in fits:
            ari_to_best = (
                1.0
                if g == 1
                else float(adjusted_rand_score(best_fit.labels, f.labels))
            )
            stability_rows.append(
                {
                    "G": g,
                    "init_id": f.init_id,
                    "is_best_init": f.init_id == best_fit.init_id,
                    "converged": f.converged,
                    "n_iter": f.n_iter,
                    "log_likelihood": round(f.log_likelihood, 6),
                    "delta_ll_from_best": round(f.log_likelihood - best_fit.log_likelihood, 6),
                    "bic": round(f.bic, 6),
                    "icl": round(f.icl, 6),
                    "mean_max_posterior": round(f.mean_max_posterior, 6),
                    "mean_entropy": round(f.mean_entropy, 6),
                    "ari_to_best_init": round(ari_to_best, 6),
                    "mean_pairwise_ari_G": round(mean_pw_ari, 6),
                    "min_component_pi": round(float(np.min(f.pi)), 6),
                    "elapsed_sec": round(f.elapsed_sec, 4),
                    "warnings": "; ".join(f.warning_messages) if f.warning_messages else "",
                }
            )

        logger.info(
            "G=%d | LL=%.2f | BIC=%.2f | ICL=%.2f | MeanMaxPost=%.4f | PairwiseARI=%.4f | Conv=%d/%d",
            g,
            best_fit.log_likelihood,
            best_fit.bic,
            best_fit.icl,
            best_fit.mean_max_posterior,
            mean_pw_ari,
            n_converged,
            n_init,
        )

    selection_df = pd.DataFrame(selection_rows)
    stability_df = pd.DataFrame(stability_rows)
    return best_fits, selection_df, stability_df


# ---------------------------------------------------------------------------
# 5-Fold Cross-Validation
# ---------------------------------------------------------------------------


def run_cross_validation(
    counts: np.ndarray,
    n_trials: np.ndarray,
    g_values: Sequence[int],
    cv_folds: int,
    cv_n_init: int,
    max_iter: int,
    tol: float,
    seed: int,
    n_jobs: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Evaluate held-out log-likelihood across K-fold cross-validation.
    """
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    root_ss = np.random.SeedSequence(seed + 10000)
    fold_seeds = root_ss.spawn(cv_folds * len(g_values))

    cv_rows: List[Dict[str, Any]] = []
    seed_cursor = 0

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(counts), start=1):
        c_train, n_train = counts[train_idx], n_trials[train_idx]
        c_val, n_val = counts[val_idx], n_trials[val_idx]
        lm_train = compute_multinomial_log_const(c_train, n_train)
        lm_val = compute_multinomial_log_const(c_val, n_val)

        for g in g_values:
            sub_seeds = [
                int(s.generate_state(1, dtype=np.uint64)[0])
                for s in fold_seeds[seed_cursor].spawn(cv_n_init)
            ]
            seed_cursor += 1

            raw_fits: List[Dict[str, Any]] = Parallel(n_jobs=n_jobs)(
                delayed(fit_dmm_single_init)(
                    counts=c_train,
                    n_trials=n_train,
                    log_multinom_const=lm_train,
                    g=g,
                    init_id=i,
                    max_iter=max_iter,
                    tol=tol,
                    init_seed=sub_seeds[i],
                )
                for i in range(cv_n_init)
            )
            fits = [DMMFitResult(**rf) for rf in raw_fits]
            finite_fits = [f for f in fits if np.isfinite(f.log_likelihood)]
            if not finite_fits:
                raise RuntimeError(f"CV fold {fold_idx} failed all inits for G={g}.")
            best_train = max(finite_fits, key=lambda f: f.log_likelihood)

            comp_ll_val = dm_component_log_likelihood(
                c_val, n_val, best_train.alpha, lm_val
            )
            log_weighted_val = comp_ll_val + np.log(np.maximum(best_train.pi, PI_MIN))[None, :]
            heldout_ll = float(np.sum(logsumexp(log_weighted_val, axis=1)))
            heldout_mean_ll = heldout_ll / len(val_idx)
            heldout_ll_per_taker = heldout_ll / float(np.sum(n_val))

            cv_rows.append(
                {
                    "fold": fold_idx,
                    "G": g,
                    "n_train": len(train_idx),
                    "n_val": len(val_idx),
                    "train_log_likelihood": round(best_train.log_likelihood, 6),
                    "heldout_log_likelihood": round(heldout_ll, 6),
                    "heldout_mean_ll_per_school": round(heldout_mean_ll, 6),
                    "heldout_ll_per_test_taker": round(heldout_ll_per_taker, 6),
                    "n_converged": sum(1 for f in fits if f.converged),
                    "cv_n_init": cv_n_init,
                }
            )

        logger.info("Completed CV fold %d/%d.", fold_idx, cv_folds)

    return pd.DataFrame(cv_rows)


# ---------------------------------------------------------------------------
# Export Assignments & Component Profiles
# ---------------------------------------------------------------------------


def build_school_assignments_df(
    zero_free_df: pd.DataFrame,
    fit: DMMFitResult,
) -> pd.DataFrame:
    """
    Create school-level assignment DataFrame matching the required schema.
    """
    resp = fit.responsibilities
    safe_resp = np.clip(resp, 1e-300, 1.0)
    entropies = -np.sum(resp * np.log(safe_resp), axis=1)
    comp_1idx = fit.labels + 1
    comp_labels = [f"C{c}" for c in comp_1idx]

    out = pd.DataFrame(
        {
            ID_COL: zero_free_df[ID_COL].to_numpy(),
            REGION_COL: zero_free_df[REGION_COL].to_numpy(),
            DENOM_COL: zero_free_df[DENOM_COL].to_numpy(),
            "assigned_component": comp_1idx,
            "assigned_component_label": comp_labels,
            "max_posterior_prob": np.round(np.max(resp, axis=1), 8),
            "assignment_entropy": np.round(entropies, 8),
        }
    )
    for g_idx in range(fit.g):
        out[f"posterior_component_{g_idx + 1}"] = np.round(resp[:, g_idx], 8)

    for col in COUNT_COLS:
        out[col] = zero_free_df[col].to_numpy()

    return out


def build_component_profiles_df(
    zero_free_df: pd.DataFrame,
    best_fits: Dict[int, DMMFitResult],
) -> pd.DataFrame:
    """
    Compute Dirichlet-Multinomial expected proficiency distributions, concentration
    parameters, empirical posterior-weighted shares, and hard-assigned school stats.
    """
    counts = zero_free_df[COUNT_COLS].to_numpy(dtype=float)
    n_trials = zero_free_df[DENOM_COL].to_numpy(dtype=float)
    emp_props = counts / n_trials[:, None]

    rows: List[Dict[str, Any]] = []
    for g, fit in sorted(best_fits.items()):
        for comp_idx in range(g):
            alpha_g = fit.alpha[comp_idx]
            alpha_0 = float(np.sum(alpha_g))
            expected_p = alpha_g / alpha_0

            w = fit.responsibilities[:, comp_idx]
            w_sum = float(np.sum(w))
            post_weighted_p = (
                np.sum(w[:, None] * emp_props, axis=0) / w_sum
                if w_sum > 1e-12
                else expected_p
            )

            hard_mask = fit.labels == comp_idx
            n_hard = int(hard_mask.sum())
            if n_hard > 0:
                hard_mean_p = np.mean(emp_props[hard_mask], axis=0)
                mean_n_takers = float(np.mean(n_trials[hard_mask]))
                med_n_takers = float(np.median(n_trials[hard_mask]))
                mean_max_post = float(np.mean(np.max(fit.responsibilities[hard_mask], axis=1)))
            else:
                hard_mean_p = np.full(len(COUNT_COLS), np.nan)
                mean_n_takers = np.nan
                med_n_takers = np.nan
                mean_max_post = np.nan

            row: Dict[str, Any] = {
                "G": g,
                "component": comp_idx + 1,
                "component_label": f"C{comp_idx + 1}",
                "mixing_weight_pi": round(float(fit.pi[comp_idx]), 6),
                "hard_assigned_schools": n_hard,
                "hard_assigned_prop": round(n_hard / len(zero_free_df), 6),
                "alpha_0_total_concentration": round(alpha_0, 6),
                "mean_n_test_takers": round(mean_n_takers, 2) if np.isfinite(mean_n_takers) else np.nan,
                "median_n_test_takers": round(med_n_takers, 2) if np.isfinite(med_n_takers) else np.nan,
                "mean_max_posterior_hard": round(mean_max_post, 6) if np.isfinite(mean_max_post) else np.nan,
            }
            for j, col in enumerate(COUNT_COLS):
                short_key = col.replace("school_", "").replace("_total", "")
                row[f"expected_prop_{short_key}"] = round(float(expected_p[j]), 6)
                row[f"alpha_{short_key}"] = round(float(alpha_g[j]), 6)
                row[f"posterior_weighted_prop_{short_key}"] = round(float(post_weighted_p[j]), 6)
                row[f"hard_mean_prop_{short_key}"] = (
                    round(float(hard_mean_p[j]), 6) if np.isfinite(hard_mean_p[j]) else np.nan
                )
            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 8 & 9: Model Selection, ARI Persistence & Hungarian Profile Alignment
# ---------------------------------------------------------------------------


def _normalize_component_labels(series: pd.Series) -> pd.Series:
    """
    Normalize component identifiers (e.g., 1/2/3 or 0/1/2 or 'C1'/'C2'/'C3')
    into canonical 'C1', 'C2', ... strings.
    """
    s = series.astype(str).str.strip()
    if s.str.startswith("C").all():
        return s
    numeric = pd.to_numeric(series, errors="raise").astype(int)
    offset = 1 if int(numeric.min()) == 0 else 0
    return (numeric + offset).map(lambda x: f"C{x}")


def select_best_zero_free_model(
    selection_df: pd.DataFrame,
    cv_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Evaluate BIC, ICL, cross-validation held-out log-likelihood, initialization
    stability, and posterior certainty to determine the selected zero-free G*.
    """
    cv_summary = (
        cv_df.groupby("G", as_index=False)
        .agg(
            mean_heldout_ll=("heldout_log_likelihood", "mean"),
            sd_heldout_ll=("heldout_log_likelihood", "std"),
            se_heldout_ll=("heldout_log_likelihood", lambda x: np.std(x, ddof=1) / math.sqrt(len(x))),
            mean_heldout_ll_per_school=("heldout_mean_ll_per_school", "mean"),
        )
        .sort_values("G")
    )

    merged = selection_df.merge(cv_summary, on="G", how="left")
    best_bic_g = int(merged.loc[merged["bic"].idxmin(), "G"])
    best_icl_g = int(merged.loc[merged["icl"].idxmin(), "G"])
    best_cv_g = int(merged.loc[merged["mean_heldout_ll"].idxmax(), "G"])

    selected_g = best_icl_g
    sel_row = merged.loc[merged["G"] == selected_g].iloc[0]

    rationale = (
        f"Best BIC at G={best_bic_g}, best ICL at G={best_icl_g}, best 5-fold CV at G={best_cv_g}. "
        f"ICL selects G={selected_g} (mean max posterior={sel_row['mean_max_posterior']:.4f}, "
        f"mean pairwise init ARI={sel_row['mean_pairwise_ari']:.4f})."
    )
    return {
        "best_bic_G": best_bic_g,
        "best_icl_G": best_icl_g,
        "best_cv_G": best_cv_g,
        "selected_G": selected_g,
        "rationale": rationale,
        "merged_selection_cv": merged,
    }


def run_ari_and_profile_comparisons(
    original_run_dir: Path,
    eligible_df: pd.DataFrame,
    zero_free_df: pd.DataFrame,
    zf_assignments_by_g: Dict[int, pd.DataFrame],
    best_fits: Dict[int, DMMFitResult],
    selection_info: Dict[str, Any],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Execute Comparisons A, B, and C:
    - Comparison A: Original G=3 (restricted to 3,747 zero-free schools) vs Zero-Free G=3 refit.
    - Comparison B: Selected Zero-Free G* vs Original G=3 (and Original G* if available).
    - Comparison C: Hungarian algorithm component profile alignment on G=3.
    """
    orig_g3_path = original_run_dir / "school_assignments_G3.csv"
    if not orig_g3_path.exists():
        raise FileNotFoundError(
            f"Original G=3 assignment file not found at: {orig_g3_path}"
        )

    orig_g3_raw = pd.read_csv(orig_g3_path)
    for req_col in [ID_COL, "assigned_component"]:
        if req_col not in orig_g3_raw.columns:
            raise ValueError(f"Column '{req_col}' missing from {orig_g3_path}.")

    orig_g3_raw["orig_label"] = _normalize_component_labels(orig_g3_raw["assigned_component"])

    orig_eligible = orig_g3_raw.merge(eligible_df[[ID_COL]], on=ID_COL, how="inner")
    orig_eligible_counts = orig_eligible["orig_label"].value_counts().to_dict()
    if len(orig_eligible) == EXPECTED_ELIGIBLE_SCHOOLS:
        for comp_name, exp_cnt in EXPECTED_ORIG_G3_SIZES.items():
            obs_cnt = int(orig_eligible_counts.get(comp_name, -1))
            if obs_cnt != exp_cnt:
                logger.warning(
                    "Original G=3 component %s count (%d) differs from expected (%d).",
                    comp_name,
                    obs_cnt,
                    exp_cnt,
                )

    orig_g3_zf = orig_g3_raw.merge(
        zero_free_df[[ID_COL, DENOM_COL] + COUNT_COLS],
        on=ID_COL,
        how="inner",
        suffixes=("_orig", ""),
    )
    if len(orig_g3_zf) != len(zero_free_df) or orig_g3_zf[ID_COL].duplicated().any():
        raise AssertionError(
            f"School ID join mismatch between original G=3 ({len(orig_g3_zf)}) and zero-free cohort ({len(zero_free_df)})."
        )

    # Comparison A
    zf_g3 = zf_assignments_by_g[3][[ID_COL, "assigned_component_label"]].rename(
        columns={"assigned_component_label": "zf_label"}
    )
    matched_g3 = orig_g3_zf.merge(zf_g3, on=ID_COL, how="inner")
    if len(matched_g3) != len(zero_free_df):
        raise AssertionError("Matched sample size for G=3 comparison != zero-free cohort size.")

    ari_g3 = float(adjusted_rand_score(matched_g3["orig_label"], matched_g3["zf_label"]))
    nmi_g3 = float(
        normalized_mutual_info_score(
            matched_g3["orig_label"], matched_g3["zf_label"], average_method="arithmetic"
        )
    )

    orig_g3_zf_counts = matched_g3["orig_label"].value_counts().sort_index().to_dict()
    zf_g3_counts = matched_g3["zf_label"].value_counts().sort_index().to_dict()

    ct_counts = pd.crosstab(
        matched_g3["orig_label"],
        matched_g3["zf_label"],
        rownames=["original_G3_component"],
        colnames=["zero_free_G3_component"],
        margins=True,
        margins_name="Total",
    )
    ct_row_pct = pd.crosstab(
        matched_g3["orig_label"],
        matched_g3["zf_label"],
        normalize="index",
    ).round(6)
    ct_row_pct.columns = [f"{c}_row_share" for c in ct_row_pct.columns]
    contingency_out = ct_counts.join(ct_row_pct, how="left")

    ari_rows: List[Dict[str, Any]] = [
        {
            "comparison_id": "Comparison_A_Primary_G3_vs_G3",
            "partition_1": "Original Full-Cohort DMM (G=3), restricted to zero-free schools",
            "partition_2": "Zero-Free Refit DMM (G=3)",
            "G_partition_1": 3,
            "G_partition_2": 3,
            "matched_schools": len(matched_g3),
            "ari": round(ari_g3, 6),
            "nmi": round(nmi_g3, 6),
            "partition_1_sizes": json.dumps(orig_g3_zf_counts),
            "partition_2_sizes": json.dumps(zf_g3_counts),
            "interpretation_note": (
                "Primary pre-specified G=3 assignment stability comparison on identical 3,747 zero-free schools. "
                "ARI is permutation-invariant and measures partition agreement only, not educational validity."
            ),
        }
    ]

    # Comparison B
    selected_g = int(selection_info["selected_G"])
    zf_gsel = zf_assignments_by_g[selected_g][[ID_COL, "assigned_component_label"]].rename(
        columns={"assigned_component_label": "zf_sel_label"}
    )
    matched_gsel = orig_g3_zf.merge(zf_gsel, on=ID_COL, how="inner")
    zf_gsel_counts = matched_gsel["zf_sel_label"].value_counts().sort_index().to_dict()

    if selected_g == 1:
        ari_sel_vs_g3 = 0.0
        nmi_sel_vs_g3 = 0.0
        note_sel = (
            "Zero-free model selected G=1 (single component). Partition is degenerate for classification "
            "purposes; ARI=0.0 and NMI=0.0 reflect trivial single-group assignment rather than cluster agreement."
        )
    elif selected_g == 3:
        ari_sel_vs_g3 = ari_g3
        nmi_sel_vs_g3 = nmi_g3
        note_sel = "Selected zero-free model is G=3 (identical to Comparison A)."
    else:
        ari_sel_vs_g3 = float(
            adjusted_rand_score(matched_gsel["orig_label"], matched_gsel["zf_sel_label"])
        )
        nmi_sel_vs_g3 = float(
            normalized_mutual_info_score(
                matched_gsel["orig_label"],
                matched_gsel["zf_sel_label"],
                average_method="arithmetic",
            )
        )
        note_sel = (
            f"Selected zero-free model has G={selected_g} components whereas the original reference "
            f"partition has G=3 components; differing component counts limit direct 1-to-1 cluster correspondence."
        )

    ari_rows.append(
        {
            "comparison_id": f"Comparison_B_Selected_G{selected_g}_vs_Original_G3",
            "partition_1": "Original Full-Cohort DMM (G=3), restricted to zero-free schools",
            "partition_2": f"Selected Zero-Free DMM (G={selected_g})",
            "G_partition_1": 3,
            "G_partition_2": selected_g,
            "matched_schools": len(matched_gsel),
            "ari": round(ari_sel_vs_g3, 6),
            "nmi": round(nmi_sel_vs_g3, 6),
            "partition_1_sizes": json.dumps(orig_g3_zf_counts),
            "partition_2_sizes": json.dumps(zf_gsel_counts),
            "interpretation_note": note_sel,
        }
    )

    orig_same_g_path = original_run_dir / f"school_assignments_G{selected_g}.csv"
    if selected_g != 3 and orig_same_g_path.exists():
        orig_same_raw = pd.read_csv(orig_same_g_path)
        orig_same_raw["orig_same_label"] = _normalize_component_labels(
            orig_same_raw["assigned_component"]
        )
        matched_same_g = orig_same_raw.merge(zf_gsel, on=ID_COL, how="inner")
        if len(matched_same_g) == len(zero_free_df):
            if selected_g == 1:
                ari_same = 1.0
                nmi_same = 1.0
                same_note = "Both partitions are G=1 (degenerate single-cluster partitions; trivial agreement)."
            else:
                ari_same = float(
                    adjusted_rand_score(
                        matched_same_g["orig_same_label"], matched_same_g["zf_sel_label"]
                    )
                )
                nmi_same = float(
                    normalized_mutual_info_score(
                        matched_same_g["orig_same_label"],
                        matched_same_g["zf_sel_label"],
                        average_method="arithmetic",
                    )
                )
                same_note = f"Same-G comparison (G={selected_g}) restricted to the 3,747 zero-free schools."
            ari_rows.append(
                {
                    "comparison_id": f"Comparison_B2_Same_G{selected_g}_vs_Original_G{selected_g}",
                    "partition_1": f"Original Full-Cohort DMM (G={selected_g}), restricted to zero-free schools",
                    "partition_2": f"Selected Zero-Free DMM (G={selected_g})",
                    "G_partition_1": selected_g,
                    "G_partition_2": selected_g,
                    "matched_schools": len(matched_same_g),
                    "ari": round(ari_same, 6),
                    "nmi": round(nmi_same, 6),
                    "partition_1_sizes": json.dumps(
                        matched_same_g["orig_same_label"].value_counts().sort_index().to_dict()
                    ),
                    "partition_2_sizes": json.dumps(zf_gsel_counts),
                    "interpretation_note": same_note,
                }
            )

    ari_df = pd.DataFrame(ari_rows)

    # Comparison C: Hungarian Alignment on G=3
    orig_labels_sorted = sorted(orig_g3_zf["orig_label"].unique())
    orig_profiles = np.zeros((len(orig_labels_sorted), len(COUNT_COLS)), dtype=float)
    orig_sizes: List[int] = []
    for idx, lbl in enumerate(orig_labels_sorted):
        sub = orig_g3_zf.loc[orig_g3_zf["orig_label"] == lbl]
        orig_sizes.append(len(sub))
        orig_profiles[idx] = sub[COUNT_COLS].sum(axis=0).to_numpy(dtype=float) / float(
            sub[DENOM_COL].sum()
        )

    zf_fit_g3 = best_fits[3]
    zf_profiles = zf_fit_g3.alpha / np.sum(zf_fit_g3.alpha, axis=1, keepdims=True)
    zf_labels_sorted = [f"C{i+1}" for i in range(3)]
    zf_hard_sizes = [int((zf_fit_g3.labels == i).sum()) for i in range(3)]

    jsd_mat = np.zeros((len(orig_labels_sorted), 3), dtype=float)
    for i in range(len(orig_labels_sorted)):
        for j in range(3):
            jsd_mat[i, j] = float(jensenshannon(orig_profiles[i], zf_profiles[j]))

    row_ind, col_ind = linear_sum_assignment(jsd_mat)
    profile_comp_rows: List[Dict[str, Any]] = []
    aligned_pairs_summary: List[Dict[str, Any]] = []

    for r_idx, c_idx in zip(row_ind, col_ind):
        p_orig = orig_profiles[r_idx]
        p_zf = zf_profiles[c_idx]
        js_dist = float(jsd_mat[r_idx, c_idx])
        l1_dist = float(np.sum(np.abs(p_orig - p_zf)))
        max_abs_diff = float(np.max(np.abs(p_orig - p_zf)))

        if js_dist < 0.05 and max_abs_diff < 0.05:
            alignment_verdict = "Similar distribution (persists)"
        elif js_dist < 0.12 and max_abs_diff < 0.12:
            alignment_verdict = "Moderately shifted distribution"
        else:
            alignment_verdict = "Substantially different distribution"

        row_dict: Dict[str, Any] = {
            "alignment_method": "Hungarian_JSD_G3",
            "original_component": orig_labels_sorted[r_idx],
            "original_zf_subset_schools": orig_sizes[r_idx],
            "original_zf_subset_prop": round(orig_sizes[r_idx] / len(zero_free_df), 6),
            "zero_free_component": zf_labels_sorted[c_idx],
            "zero_free_hard_schools": zf_hard_sizes[c_idx],
            "zero_free_mixing_pi": round(float(zf_fit_g3.pi[c_idx]), 6),
            "zero_free_alpha_0": round(float(np.sum(zf_fit_g3.alpha[c_idx])), 4),
            "jensen_shannon_distance": round(js_dist, 6),
            "l1_total_variation_distance": round(l1_dist, 6),
            "max_category_abs_diff": round(max_abs_diff, 6),
            "profile_shift_assessment": alignment_verdict,
        }
        for k, col in enumerate(COUNT_COLS):
            short_key = col.replace("school_", "").replace("_total", "")
            row_dict[f"orig_prop_{short_key}"] = round(float(p_orig[k]), 6)
            row_dict[f"zf_expected_prop_{short_key}"] = round(float(p_zf[k]), 6)
            row_dict[f"diff_zf_minus_orig_{short_key}"] = round(float(p_zf[k] - p_orig[k]), 6)

        profile_comp_rows.append(row_dict)
        aligned_pairs_summary.append(
            {
                "original_component": orig_labels_sorted[r_idx],
                "zero_free_component": zf_labels_sorted[c_idx],
                "jensen_shannon_distance": round(js_dist, 6),
                "l1_distance": round(l1_dist, 6),
                "max_category_abs_diff": round(max_abs_diff, 6),
                "assessment": alignment_verdict,
                "orig_profile": [round(float(x), 4) for x in p_orig],
                "zf_profile": [round(float(x), 4) for x in p_zf],
            }
        )

    profile_comp_df = pd.DataFrame(profile_comp_rows)
    mean_aligned_jsd = float(np.mean([x["jensen_shannon_distance"] for x in aligned_pairs_summary]))

    comparison_summary = {
        "comparison_A_G3_ari": round(ari_g3, 6),
        "comparison_A_G3_nmi": round(nmi_g3, 6),
        "comparison_B_selected_G": selected_g,
        "comparison_B_selected_vs_G3_ari": round(ari_sel_vs_g3, 6),
        "comparison_B_selected_vs_G3_nmi": round(nmi_sel_vs_g3, 6),
        "orig_g3_counts_on_zf_subset": orig_g3_zf_counts,
        "zf_g3_counts": zf_g3_counts,
        "mean_hungarian_jsd_G3": round(mean_aligned_jsd, 6),
        "aligned_pairs_G3": aligned_pairs_summary,
    }
    logger.info(
        "Comparison A (G=3 on %d zero-free schools): ARI=%.4f, NMI=%.4f | Mean Hungarian JSD=%.4f",
        len(matched_g3),
        ari_g3,
        nmi_g3,
        mean_aligned_jsd,
    )
    return ari_df, contingency_out, profile_comp_df, comparison_summary


# ---------------------------------------------------------------------------
# Step 12: Outcome Framework Evaluation (Outcomes A–D)
# ---------------------------------------------------------------------------


def evaluate_outcome_framework(
    selection_info: Dict[str, Any],
    comparison_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate empirical findings against the four pre-specified Outcomes A–D
    without forcing a positive conclusion.
    """
    merged = selection_info["merged_selection_cv"]
    best_bic_g = int(selection_info["best_bic_G"])
    best_icl_g = int(selection_info["best_icl_G"])
    selected_g = int(selection_info["selected_G"])
    ari_g3 = float(comparison_summary["comparison_A_G3_ari"])

    g3_row = merged.loc[merged["G"] == 3].iloc[0]
    g3_stable = (
        float(g3_row["mean_pairwise_ari"]) >= 0.70
        and float(g3_row["mean_max_posterior"]) >= 0.75
    )

    if selected_g == 1 and best_bic_g > 1:
        bic_row = merged.loc[merged["G"] == best_bic_g].iloc[0]
        if (
            float(bic_row["mean_max_posterior"]) < 0.80
            or float(bic_row["mean_pairwise_ari"]) < 0.70
            or best_icl_g == 1
        ):
            outcome_code = "Outcome D"
            outcome_title = "More components improve fit, but classification remains uncertain"
            outcome_explanation = (
                f"BIC favors G={best_bic_g}, whereas ICL favors G={best_icl_g} due to substantial "
                f"assignment entropy (at G={best_bic_g}, mean max posterior={bic_row['mean_max_posterior']:.4f}, "
                f"mean pairwise init ARI={bic_row['mean_pairwise_ari']:.4f}). Additional components improve "
                "statistical likelihood fit without providing well-separated, high-certainty discrete school typologies."
            )
        else:
            outcome_code = "Outcome C"
            outcome_title = "Insufficient evidence for distinct zero-free components"
            outcome_explanation = (
                f"ICL selects G={selected_g}, indicating insufficient discrete separation once zero-bearing "
                "schools are excluded."
            )
    elif selected_g == 1 and best_bic_g == 1:
        outcome_code = "Outcome C"
        outcome_title = "Insufficient evidence for distinct zero-free components"
        outcome_explanation = (
            "Both BIC and ICL prefer G=1 on the zero-free cohort. The multi-component structure "
            "observed in the full eligible cohort depends substantially on the presence of zero-bearing schools."
        )
    else:
        sel_row = merged.loc[merged["G"] == selected_g].iloc[0]
        is_stable_and_certain = (
            float(sel_row["mean_pairwise_ari"]) >= 0.75
            and float(sel_row["mean_max_posterior"]) >= 0.75
        )
        if not is_stable_and_certain:
            outcome_code = "Outcome D"
            outcome_title = "More components improve fit, but classification remains uncertain"
            outcome_explanation = (
                f"Although G={selected_g} is selected, initialization stability "
                f"(mean pairwise ARI={sel_row['mean_pairwise_ari']:.4f}) or posterior certainty "
                f"(mean max posterior={sel_row['mean_max_posterior']:.4f}) remains moderate/uncertain."
            )
        elif ari_g3 >= 0.65 and g3_stable:
            outcome_code = "Outcome A"
            outcome_title = "Structure persists independently of zero-bearing schools"
            outcome_explanation = (
                f"The zero-free DMM recovers stable, distinguishable components (selected G={selected_g}, "
                f"mean max posterior={sel_row['mean_max_posterior']:.4f}, pairwise ARI={sel_row['mean_pairwise_ari']:.4f}) "
                f"and shows substantial agreement with the original G=3 partition on the matched zero-free schools "
                f"(ARI={ari_g3:.4f}, NMI={comparison_summary['comparison_A_G3_nmi']:.4f})."
            )
        else:
            outcome_code = "Outcome B"
            outcome_title = "Stable but different zero-free structure"
            outcome_explanation = (
                f"The zero-free DMM identifies stable, distinguishable components (selected G={selected_g}, "
                f"mean max posterior={sel_row['mean_max_posterior']:.4f}, pairwise ARI={sel_row['mean_pairwise_ari']:.4f}), "
                f"but partition agreement with the original full-cohort G=3 model is low to moderate (ARI={ari_g3:.4f}). "
                "The zero-free subset exhibits a distinct distributional geometry from the full cohort."
            )

    return {
        "outcome_code": outcome_code,
        "outcome_title": outcome_title,
        "outcome_explanation": outcome_explanation,
    }


# ---------------------------------------------------------------------------
# Visualization Suite (7 Required Plots)
# ---------------------------------------------------------------------------


def generate_plots(
    plots_dir: Path,
    selection_info: Dict[str, Any],
    best_fits: Dict[int, DMMFitResult],
    matched_g3_df: pd.DataFrame,
    comparison_summary: Dict[str, Any],
    eligible_df: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    """Generate all seven diagnostic and comparative PNG plots at 300 DPI."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    merged = selection_info["merged_selection_cv"]
    g_vals = merged["G"].to_numpy()

    # 1. bic_comparison.png
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(g_vals, merged["bic"], marker="o", linewidth=2, color="#1f77b4", label="BIC (lower is better)")
    best_bic_idx = int(merged["bic"].idxmin())
    ax.scatter(
        [merged.loc[best_bic_idx, "G"]],
        [merged.loc[best_bic_idx, "bic"]],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Best BIC (G={int(merged.loc[best_bic_idx, 'G'])})",
    )
    ax.set_xticks(g_vals)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Bayesian Information Criterion (BIC)")
    ax.set_title("Zero-Free Cohort DMM: BIC Across Candidate G")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "bic_comparison.png", dpi=300)
    plt.close(fig)

    # 2. icl_comparison.png
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(g_vals, merged["bic"], marker="o", linestyle="--", linewidth=1.8, color="#1f77b4", label="BIC")
    ax.plot(g_vals, merged["icl"], marker="s", linewidth=2.2, color="#ff7f0e", label="ICL (BIC + 2·Entropy)")
    best_icl_idx = int(merged["icl"].idxmin())
    ax.scatter(
        [merged.loc[best_icl_idx, "G"]],
        [merged.loc[best_icl_idx, "icl"]],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Best ICL (G={int(merged.loc[best_icl_idx, 'G'])})",
    )
    ax.set_xticks(g_vals)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Information Criterion Value (lower is better)")
    ax.set_title("Zero-Free Cohort DMM: ICL vs. BIC (Entropy Penalty Impact)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "icl_comparison.png", dpi=300)
    plt.close(fig)

    # 3. heldout_log_likelihood.png
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(
        g_vals,
        merged["mean_heldout_ll"],
        yerr=merged["se_heldout_ll"],
        marker="o",
        linewidth=2,
        capsize=4,
        color="#2ca02c",
        label="5-Fold Mean Held-Out LL (±1 SE)",
    )
    best_cv_idx = int(merged["mean_heldout_ll"].idxmax())
    ax.scatter(
        [merged.loc[best_cv_idx, "G"]],
        [merged.loc[best_cv_idx, "mean_heldout_ll"]],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Best Held-Out LL (G={int(merged.loc[best_cv_idx, 'G'])})",
    )
    ax.set_xticks(g_vals)
    ax.set_xlabel("Number of Mixture Components (G)")
    ax.set_ylabel("Mean Held-Out Log-Likelihood (higher is better)")
    ax.set_title("Zero-Free Cohort DMM: 5-Fold Cross-Validation Log-Likelihood")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "heldout_log_likelihood.png", dpi=300)
    plt.close(fig)

    # 4. component_profiles.png
    selected_g = int(selection_info["selected_G"])
    gs_to_plot = [3] if selected_g == 3 else [3, selected_g]
    fig, axes = plt.subplots(
        1, len(gs_to_plot), figsize=(7.5 * len(gs_to_plot), 4.8), squeeze=False
    )
    x_pos = np.arange(len(CATEGORY_LABELS))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]

    for panel_idx, g_plot in enumerate(gs_to_plot):
        ax = axes[0, panel_idx]
        fit = best_fits[g_plot]
        exp_props = fit.alpha / np.sum(fit.alpha, axis=1, keepdims=True)
        width = 0.78 / g_plot
        for c_idx in range(g_plot):
            offset = (c_idx - (g_plot - 1) / 2.0) * width
            a0 = float(np.sum(fit.alpha[c_idx]))
            ax.bar(
                x_pos + offset,
                exp_props[c_idx],
                width=width * 0.92,
                color=palette[c_idx % len(palette)],
                label=f"C{c_idx+1} (π={fit.pi[c_idx]:.2f}, α₀={a0:.1f})",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(CATEGORY_LABELS, rotation=18, ha="right")
        ax.set_ylim(0, max(0.55, float(np.max(exp_props)) * 1.18))
        ax.set_ylabel("Expected Proficiency Share (α_gj / α_g0)")
        ax.set_title(f"Zero-Free DMM Component Profiles (G={g_plot})")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(plots_dir / "component_profiles.png", dpi=300)
    plt.close(fig)

    # 5. profile_comparison.png
    aligned = comparison_summary["aligned_pairs_G3"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=True)
    bar_w = 0.36
    for idx, pair in enumerate(aligned):
        ax = axes[idx]
        ax.bar(
            x_pos - bar_w / 2,
            pair["orig_profile"],
            width=bar_w,
            color="#4c78a8",
            label=f"Orig {pair['original_component']} (ZF subset)",
        )
        ax.bar(
            x_pos + bar_w / 2,
            pair["zf_profile"],
            width=bar_w,
            color="#f58518",
            label=f"ZF Refit {pair['zero_free_component']}",
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(CATEGORY_LABELS, rotation=22, ha="right", fontsize=8.5)
        ax.set_title(
            f"Pair {idx+1}: Orig {pair['original_component']} vs ZF {pair['zero_free_component']}\n"
            f"JSD={pair['jensen_shannon_distance']:.4f}, L1={pair['l1_distance']:.4f}",
            fontsize=9.5,
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Proficiency Category Share")
    fig.suptitle(
        "Hungarian-Aligned G=3 Component Distributions (Zero-Free Subset, N=3,747)",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / "profile_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6. original_vs_zero_free_ari.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ct_raw = pd.crosstab(matched_g3_df["orig_label"], matched_g3_df["zf_label"])
    ct_norm = ct_raw.div(ct_raw.sum(axis=1), axis=0).to_numpy()
    im = ax1.imshow(ct_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(np.arange(ct_raw.shape[1]))
    ax1.set_yticks(np.arange(ct_raw.shape[0]))
    ax1.set_xticklabels(list(ct_raw.columns))
    ax1.set_yticklabels(list(ct_raw.index))
    ax1.set_xlabel("Zero-Free Refit G=3 Component")
    ax1.set_ylabel("Original Full-Cohort G=3 Component")
    ax1.set_title(
        f"G=3 Contingency on Matched Zero-Free Schools (N=3,747)\n"
        f"ARI = {comparison_summary['comparison_A_G3_ari']:.4f} | "
        f"NMI = {comparison_summary['comparison_A_G3_nmi']:.4f}"
    )
    for r in range(ct_raw.shape[0]):
        for c in range(ct_raw.shape[1]):
            cnt = int(ct_raw.iloc[r, c])
            pct = 100.0 * ct_norm[r, c]
            txt_color = "white" if ct_norm[r, c] > 0.55 else "black"
            ax1.text(
                c,
                r,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Row Proportion")

    ax2.plot(
        g_vals,
        merged["mean_pairwise_ari"],
        marker="o",
        linewidth=2,
        color="#1f77b4",
        label="Mean Pairwise Init ARI (30 inits)",
    )
    ax2.plot(
        g_vals,
        merged["mean_max_posterior"],
        marker="s",
        linewidth=2,
        color="#2ca02c",
        label="Mean Max Posterior Probability",
    )
    ax2.set_xticks(g_vals)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Number of Mixture Components (G)")
    ax2.set_ylabel("Score [0, 1]")
    ax2.set_title("Zero-Free DMM Stability & Posterior Certainty Across G")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(plots_dir / "original_vs_zero_free_ari.png", dpi=300)
    plt.close(fig)

    # 7. population_selection_comparison.png
    has_zero = (eligible_df[COUNT_COLS].to_numpy() == 0).any(axis=1)
    zf_sub = eligible_df.loc[~has_zero]
    zb_sub = eligible_df.loc[has_zero]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    bp = ax1.boxplot(
        [zf_sub[DENOM_COL].to_numpy(), zb_sub[DENOM_COL].to_numpy()],
        tick_labels=[
            f"Zero-Free\n(n={len(zf_sub):,})",
            f"Zero-Bearing\n(n={len(zb_sub):,})",
        ],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#d62728", "linewidth": 2},
    )
    for patch, color in zip(bp["boxes"], ["#4c78a8", "#e45756"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax1.set_ylabel("n_test_takers (outliers hidden; medians in red)")
    ax1.set_title("School Test-Taker Denominator by Cohort Selection")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    zf_pooled = zf_sub[COUNT_COLS].sum(axis=0).to_numpy(dtype=float) / float(
        zf_sub[DENOM_COL].sum()
    )
    zb_pooled = zb_sub[COUNT_COLS].sum(axis=0).to_numpy(dtype=float) / float(
        zb_sub[DENOM_COL].sum()
    )
    ax2.bar(
        x_pos - bar_w / 2,
        zf_pooled,
        width=bar_w,
        color="#4c78a8",
        label="Zero-Free Cohort (N=3,747)",
    )
    ax2.bar(
        x_pos + bar_w / 2,
        zb_pooled,
        width=bar_w,
        color="#e45756",
        label="Zero-Bearing Cohort (N=2,094)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(CATEGORY_LABELS, rotation=20, ha="right")
    ax2.set_ylabel("Overall Pooled Proficiency Share")
    ax2.set_title("Aggregate Proficiency Distribution: Zero-Free vs. Zero-Bearing")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(plots_dir / "population_selection_comparison.png", dpi=300)
    plt.close(fig)

    logger.info("Saved all 7 diagnostic plots to %s", plots_dir)


# ---------------------------------------------------------------------------
# Markdown Report Generation (12 Required Sections)
# ---------------------------------------------------------------------------


def generate_markdown_report(
    report_path: Path,
    run_dir: Path,
    args: argparse.Namespace,
    validation_summary: Dict[str, Any],
    diagnostics_df: pd.DataFrame,
    pop_summary: Dict[str, Any],
    selection_info: Dict[str, Any],
    stability_df: pd.DataFrame,
    comparison_summary: Dict[str, Any],
    outcome_info: Dict[str, Any],
) -> None:
    """Write comprehensive scientific report covering all 12 required sections."""
    merged = selection_info["merged_selection_cv"]
    sel_g = int(selection_info["selected_G"])
    best_bic_g = int(selection_info["best_bic_G"])
    best_icl_g = int(selection_info["best_icl_G"])
    best_cv_g = int(selection_info["best_cv_G"])

    ms_cols = [
        "G",
        "n_params",
        "log_likelihood",
        "bic",
        "icl",
        "mean_heldout_ll",
        "mean_max_posterior",
        "mean_entropy",
        "mean_pairwise_ari",
        "convergence_rate",
    ]
    ms_table = merged[ms_cols].to_markdown(index=False)

    zd_table = diagnostics_df[
        [
            "category_label",
            "school_count",
            "percentage_of_eligible",
            "zero_cell_count",
            "zero_cell_percentage",
            "matches_verified",
        ]
    ].to_markdown(index=False)

    aligned_rows = []
    for pair in comparison_summary["aligned_pairs_G3"]:
        aligned_rows.append(
            {
                "Original_G3": pair["original_component"],
                "ZeroFree_G3": pair["zero_free_component"],
                "JSD": pair["jensen_shannon_distance"],
                "L1_Dist": pair["l1_distance"],
                "Max_Diff": pair["max_category_abs_diff"],
                "Assessment": pair["assessment"],
                "Orig_Profile (LE/HE/Dev/Tr/AGL)": "/".join(
                    f"{v:.3f}" for v in pair["orig_profile"]
                ),
                "ZF_Profile (LE/HE/Dev/Tr/AGL)": "/".join(
                    f"{v:.3f}" for v in pair["zf_profile"]
                ),
            }
        )
    aligned_table = pd.DataFrame(aligned_rows).to_markdown(index=False)

    report_text = f"""# Experiment 09 — Zero-Free DMM Sensitivity Analysis and Assignment Stability

**Run Directory:** `{run_dir}`  
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Outcome Classification:** **{outcome_info['outcome_code']} — {outcome_info['outcome_title']}**

---

## 1. Research Question

This descriptive methodological sensitivity analysis investigates whether the latent proficiency distributions identified by a finite Dirichlet-Multinomial Mixture (DMM) model on the Philippine Department of Education's Comprehensive Rapid Literacy Assessment (CRLA) 2025–2026 dataset persist when schools containing zero counts in any of the five proficiency categories are excluded.

Three distinct sub-questions are evaluated without conflation:
1. **Existence:** Can a DMM model identify stable, distinguishable component distributions among the $N = {validation_summary['zero_free_schools']:,}$ zero-free schools?
2. **Persistence:** Do the resulting school assignments agree with those produced by the original full-cohort DMM model when evaluated on the exact same $N = {validation_summary['zero_free_schools']:,}$ zero-free schools?
3. **Interpretability:** Are the resulting component distributions sufficiently distinct and well-separated to justify describing them as discrete school proficiency profiles?

---

## 2. Cohort Construction

Starting from `{args.data_csv}` ($N = {validation_summary['total_schools']:,}$ schools), we applied the pre-established minimum denominator threshold $n_{{\\text{{test\\_takers}}}} \\ge {args.min_denom}$, yielding $N = {validation_summary['eligible_schools']:,}$ eligible schools. Schools were then partitioned into:
* **Zero-bearing cohort ($N = {validation_summary['zero_bearing_schools']:,}$, {100.0 - validation_summary['zero_free_pct_of_eligible']:.2f}% of eligible):** Schools with $x_{{ij}} = 0$ in at least one proficiency band.
* **Zero-free cohort ($N = {validation_summary['zero_free_schools']:,}$, {validation_summary['zero_free_pct_of_eligible']:.2f}% of eligible):** Schools satisfying $x_{{ij}} > 0$ for all $j \\in \\{{1, 2, 3, 4, 5\\}}$.

The resulting zero-free dataset was validated and saved to `{args.zero_free_csv}` without altering `{args.data_csv}`.

---

## 3. Data Validation Results

All pre-modeling integrity checks passed:
* Unique `school_id` across all records and zero missing values in required columns.
* Nonnegative integer counts in all five proficiency bands summing exactly to `n_test_takers` for every school.
* Exact reproduction of verified cohort sizes and category-level zero diagnostics across the $N = {validation_summary['eligible_schools']:,}$ eligible schools ({validation_summary['total_zero_cells_eligible']:,} zero cells out of {validation_summary['total_cells_eligible']:,} total cells, or {validation_summary['zero_cell_pct_eligible']:.2f}%):

{zd_table}

---

## 4. DMM Methodology & Implementation Disclosures

Each school's unmodified integer count vector $\\mathbf{{x}}_i = (x_{{i1}}, \\dots, x_{{i5}})$ with total $n_i = \\sum_{{j=1}}^5 x_{{ij}}$ is modeled directly using a $G$-component finite mixture of Dirichlet-Multinomial distributions:

$$P(\\mathbf{{x}}_i \\mid n_i, \\Theta) = \\sum_{{g=1}}^G \\pi_g \\frac{{n_i!}}{{\\prod_{{j=1}}^5 x_{{ij}}!}} \\frac{{\\Gamma(\\alpha_{{g0}})}}{{\\Gamma(\\alpha_{{g0}} + n_i)}} \\prod_{{j=1}}^5 \\frac{{\\Gamma(\\alpha_{{gj}} + x_{{ij}})}}{{\\Gamma(\\alpha_{{gj}})}}, \\quad \\alpha_{{g0}} = \\sum_{{j=1}}^5 \\alpha_{{gj}}$$

* **Direct Count Modeling:** No CLR transformation, Hellinger transformation, pseudocount replacement, or Bayesian zero replacement was applied. Zero-bearing schools are excluded strictly as a methodological sensitivity test.
* **Numerical Implementation:** Log-likelihoods use `scipy.special.gammaln` with precomputed multinomial constants and `scipy.special.logsumexp` in the E-step. The M-step maximizes the expected complete-data log-likelihood via Minka's Minorize-Maximize (MM) digamma fixed-point iterations (with L-BFGS-B fallback in log-concentration space).
* **Hyperparameters:** $G \\in \\{{{', '.join(map(str, args.g_values))}\\}}$, {args.n_init} deterministic initializations per $G$, {args.cv_folds}-fold cross-validation with {args.cv_n_init} initializations per fold, maximum {args.max_iter} EM iterations, tolerance `{args.tol}`, seed `{args.seed}`.
* **Implementation Equivalence Disclosure:** Because the source code of `01_dirichlet_multinomial_mixture.py` was not inspected, exact software-level equivalence cannot be claimed for internal optimizer mechanics (Minka MM updates vs. alternative numerical optimizers), initialization heuristics, or CV fold stratification. All statistical equations and hyperparameters match the documented specification.

---

## 5. Model-Selection Findings

Model selection across $G \\in \\{{{', '.join(map(str, args.g_values))}\\}}$ on the $N = {validation_summary['zero_free_schools']:,}$ zero-free schools yielded:
* **Best BIC (lower is better):** $G = {best_bic_g}$
* **Best ICL (lower is better):** $G = {best_icl_g}$
* **Best 5-Fold Cross-Validation Held-Out Log-Likelihood:** $G = {best_cv_g}$
* **Selected Zero-Free Model ($G^*$):** $G^* = {sel_g}$ ({selection_info['rationale']})

{ms_table}

---

## 6. Initialization and Convergence Diagnostics

Across {args.n_init} full-data initializations per $G$:
* Convergence rates and pairwise Adjusted Rand Index (ARI) across repeated initializations are recorded in `initialization_stability.csv`.
* For $G = 3$ (the pre-specified reference partition), mean pairwise initialization ARI is **{merged.loc[merged['G'] == 3, 'mean_pairwise_ari'].iloc[0]:.4f}** with convergence rate **{merged.loc[merged['G'] == 3, 'convergence_rate'].iloc[0]*100:.1f}%**.
* For $G^* = {sel_g}$, mean pairwise initialization ARI is **{merged.loc[merged['G'] == sel_g, 'mean_pairwise_ari'].iloc[0]:.4f}** with convergence rate **{merged.loc[merged['G'] == sel_g, 'convergence_rate'].iloc[0]*100:.1f}%**.

---

## 7. Posterior Certainty

* At $G = 3$, the mean maximum posterior assignment probability is **{merged.loc[merged['G'] == 3, 'mean_max_posterior'].iloc[0]:.4f}** and mean per-school assignment entropy is **{merged.loc[merged['G'] == 3, 'mean_entropy'].iloc[0]:.4f}** nats (where $\\ln(3) \\approx 1.0986$ nats represents uniform uncertainty).
* At $G^* = {sel_g}$, the mean maximum posterior assignment probability is **{merged.loc[merged['G'] == sel_g, 'mean_max_posterior'].iloc[0]:.4f}** and mean assignment entropy is **{merged.loc[merged['G'] == sel_g, 'mean_entropy'].iloc[0]:.4f}** nats.

---

## 8. Component Profiles

Component expected proficiency proportions ($\\mu_{{gj}} = \\alpha_{{gj}} / \\alpha_{{g0}}$), total concentration parameters ($\\alpha_{{g0}}$), mixing weights ($\\pi_g$), and hard-assigned school counts are exported in `component_profiles.csv` and visualized in `plots/component_profiles.png`. Component labels (`C1`, `C2`, ...) are ordered by descending mixing proportion $\\pi_g$ and are not assigned normative educational labels unless empirically warranted by distinct profile separation.

---

## 9. ARI, NMI, and Component Profile Comparisons

### Comparison A — Primary Pre-Specified Reference ($G = 3$ on $N = {validation_summary['zero_free_schools']:,}$ Matched Zero-Free Schools)
* **Adjusted Rand Index (ARI):** **{comparison_summary['comparison_A_G3_ari']:.4f}**
* **Normalized Mutual Information (NMI):** **{comparison_summary['comparison_A_G3_nmi']:.4f}**
* **Original $G=3$ sizes (restricted to zero-free cohort):** `{comparison_summary['orig_g3_counts_on_zf_subset']}`
* **Zero-Free Refit $G=3$ sizes:** `{comparison_summary['zf_g3_counts']}`

*(Note: ARI is permutation-invariant and measures partition agreement on the matched zero-free schools; it does not establish educational validity or causal structure.)*

### Comparison B — Selected Zero-Free Model ($G^* = {sel_g}$) vs. Original Reference ($G = 3$)
* **ARI ($G^* = {sel_g}$ vs. Original $G = 3$):** **{comparison_summary['comparison_B_selected_vs_G3_ari']:.4f}**
* **NMI ($G^* = {sel_g}$ vs. Original $G = 3$):** **{comparison_summary['comparison_B_selected_vs_G3_nmi']:.4f}**

### Comparison C — Hungarian Alignment of $G = 3$ Component Distributions
Optimal 1-to-1 component matching via the Hungarian algorithm on Jensen-Shannon distance (mean aligned JSD = **{comparison_summary['mean_hungarian_jsd_G3']:.4f}**):

{aligned_table}

---

## 10. Population Selection Effects

Excluding $N = {pop_summary['n_zero_bearing']:,}$ zero-bearing schools (35.85% of eligible schools) induces substantial sample selection:
* **School Size (`n_test_takers`):** Zero-free schools have substantially larger test-taker denominators (median = **{pop_summary['zf_median_n_test_takers']:.1f}**, mean = **{pop_summary['zf_mean_n_test_takers']:.1f}**) than zero-bearing schools (median = **{pop_summary['zb_median_n_test_takers']:.1f}**, mean = **{pop_summary['zb_mean_n_test_takers']:.1f}**; Mann-Whitney $U = {pop_summary['mann_whitney_u_n_test_takers']:.1f}$, $p = {pop_summary['mann_whitney_p_n_test_takers']:.3e}$). Smaller schools have higher binomial sampling probability of hitting zero counts in low-prevalence proficiency bands.
* **Regional Composition:** Zero-free vs. zero-bearing representation differs significantly across regions ($\\chi^2 = {pop_summary['region_chi2']:.2f}$, $\\text{{dof}} = {pop_summary['region_chi2_dof']}$, $p = {pop_summary['region_chi2_p']:.3e}$).
* **Proficiency Composition:** Aggregate pooled shares differ between zero-free (`{pop_summary['zf_pooled_shares']}`) and zero-bearing (`{pop_summary['zb_pooled_shares']}`) schools (see `population_selection_comparison.csv`).

**Generalizability Restriction:** Findings from this zero-free DMM analysis apply strictly to the $N = {validation_summary['zero_free_schools']:,}$ zero-free subset and **must not** be generalized automatically to all $N = {validation_summary['eligible_schools']:,}$ eligible CRLA schools.

---

## 11. Limitations

1. **Selection Bias on School Size:** Conditioning on $x_{{ij}} > 0$ for all five categories systematically filters out smaller schools where rare categories (such as *Transitioning* or *Low Emerging*) naturally observe zero counts due to small $n_i$.
2. **Descriptive Scope:** This experiment assesses statistical partition sensitivity and cannot identify causal drivers of literacy outcomes.
3. **Unverified Original Code Internals:** Minor numerical differences from `01_dirichlet_multinomial_mixture.py` may arise from optimizer step rules or random initialization details, though all models use identical likelihood equations and hyperparameters.

---

## 12. Overall Interpretation

**Classification:** **{outcome_info['outcome_code']} — {outcome_info['outcome_title']}**

{outcome_info['outcome_explanation']}
"""
    report_path.write_text(report_text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestration & CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 09: Zero-Free DMM Sensitivity Analysis and Assignment Stability"
    )
    parser.add_argument(
        "--data-csv",
        type=Path,
        default=Path("data/CRLA_2025_2026.csv"),
        help="Path to original CRLA 2025–2026 CSV dataset.",
    )
    parser.add_argument(
        "--zero-free-csv",
        type=Path,
        default=Path("data/CRLA_2025_2026_zero_free_n12.csv"),
        help="Output path for validated zero-free cohort CSV.",
    )
    parser.add_argument(
        "--original-run-dir",
        type=Path,
        default=Path(
            "outputs/crla_clustering_results/dirichlet_multinomial_mixture/run_20261207_203459"
        ),
        help="Path to original full-cohort DMM run directory.",
    )
    parser.add_argument(
        "--output-base-dir",
        type=Path,
        default=Path("outputs/crla_clustering_results/dirichlet_multinomial_mixture_zero_free"),
        help="Base output directory for zero-free sensitivity runs.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="zero_free_sensitivity",
        help="Run tag prefix for timestamped output directory.",
    )
    parser.add_argument("--min-denom", type=int, default=12)
    parser.add_argument("--g-values", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--n-init", type=int, default=30)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=350)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_base_dir / f"{args.run_tag}_{timestamp}"
    if run_dir.exists():
        raise FileExistsError(f"Output directory already exists (refusing to overwrite): {run_dir}")
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=False)

    logger = setup_logger(run_dir / "experiment_09.log")
    logger.info("Starting Experiment 09 — Zero-Free DMM Sensitivity Analysis")
    logger.info("Run output directory: %s", run_dir)

    # Step 1: Validate & build zero-free cohort
    eligible_df, zero_free_df, diagnostics_df, validation_summary = (
        validate_and_build_zero_free_cohort(
            data_csv=args.data_csv,
            zero_free_csv=args.zero_free_csv,
            min_denom=args.min_denom,
            logger=logger,
        )
    )
    diagnostics_df.to_csv(run_dir / "zero_free_cohort_diagnostics.csv", index=False)

    # Step 10: Population selection comparison
    pop_comp_df, pop_summary = analyze_population_selection(eligible_df, logger)
    pop_comp_df.to_csv(run_dir / "population_selection_comparison.csv", index=False)

    # Step 2: Fit DMM grid on zero-free cohort
    counts = zero_free_df[COUNT_COLS].to_numpy(dtype=np.float64)
    n_trials = zero_free_df[DENOM_COL].to_numpy(dtype=np.float64)

    logger.info(
        "Fitting DMM models for G=%s (n_init=%d, max_iter=%d, tol=%g, seed=%d, n_jobs=%d)...",
        args.g_values,
        args.n_init,
        args.max_iter,
        args.tol,
        args.seed,
        args.n_jobs,
    )
    best_fits, selection_df, stability_df = fit_dmm_grid(
        counts=counts,
        n_trials=n_trials,
        g_values=args.g_values,
        n_init=args.n_init,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
        n_jobs=args.n_jobs,
        logger=logger,
    )
    selection_df.to_csv(run_dir / "model_selection.csv", index=False)
    stability_df.to_csv(run_dir / "initialization_stability.csv", index=False)

    # Cross-validation
    logger.info(
        "Running %d-fold cross-validation (cv_n_init=%d)...",
        args.cv_folds,
        args.cv_n_init,
    )
    cv_df = run_cross_validation(
        counts=counts,
        n_trials=n_trials,
        g_values=args.g_values,
        cv_folds=args.cv_folds,
        cv_n_init=args.cv_n_init,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
        n_jobs=args.n_jobs,
        logger=logger,
    )
    cv_df.to_csv(run_dir / "cross_validation.csv", index=False)

    # Export school assignments and component profiles for each G
    zf_assignments_by_g: Dict[int, pd.DataFrame] = {}
    for g, fit in sorted(best_fits.items()):
        assign_df = build_school_assignments_df(zero_free_df, fit)
        zf_assignments_by_g[g] = assign_df
        assign_df.to_csv(run_dir / f"school_assignments_G{g}.csv", index=False)

    profiles_df = build_component_profiles_df(zero_free_df, best_fits)
    profiles_df.to_csv(run_dir / "component_profiles.csv", index=False)

    # Step 8 & 9: Model selection synthesis, ARI comparisons, and profile alignment
    selection_info = select_best_zero_free_model(selection_df, cv_df)
    ari_df, contingency_df, profile_comp_df, comparison_summary = (
        run_ari_and_profile_comparisons(
            original_run_dir=args.original_run_dir,
            eligible_df=eligible_df,
            zero_free_df=zero_free_df,
            zf_assignments_by_g=zf_assignments_by_g,
            best_fits=best_fits,
            selection_info=selection_info,
            logger=logger,
        )
    )
    ari_df.to_csv(run_dir / "original_vs_zero_free_ari.csv", index=False)
    contingency_df.to_csv(run_dir / "original_vs_zero_free_contingency_G3.csv")
    profile_comp_df.to_csv(run_dir / "component_profile_comparison.csv", index=False)

    # Step 12: Outcome framework evaluation
    outcome_info = evaluate_outcome_framework(selection_info, comparison_summary)
    logger.info(
        "Outcome Assessment: %s — %s",
        outcome_info["outcome_code"],
        outcome_info["outcome_title"],
    )

    # Prepare matched G=3 frame for plotting
    orig_g3_raw = pd.read_csv(args.original_run_dir / "school_assignments_G3.csv")
    orig_g3_raw["orig_label"] = _normalize_component_labels(orig_g3_raw["assigned_component"])
    matched_g3_df = orig_g3_raw[[ID_COL, "orig_label"]].merge(
        zf_assignments_by_g[3][[ID_COL, "assigned_component_label"]].rename(
            columns={"assigned_component_label": "zf_label"}
        ),
        on=ID_COL,
        how="inner",
    )

    # Generate all 7 required plots
    generate_plots(
        plots_dir=plots_dir,
        selection_info=selection_info,
        best_fits=best_fits,
        matched_g3_df=matched_g3_df,
        comparison_summary=comparison_summary,
        eligible_df=eligible_df,
        logger=logger,
    )

    # Save run_summary.json and report.md
    run_summary = {
        "experiment": "Experiment 09 — Zero-Free DMM Sensitivity Analysis and Assignment Stability",
        "timestamp": timestamp,
        "run_directory": str(run_dir),
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "parameters": {
            "data_csv": str(args.data_csv),
            "zero_free_csv": str(args.zero_free_csv),
            "original_run_dir": str(args.original_run_dir),
            "min_denom": args.min_denom,
            "g_values": args.g_values,
            "n_init": args.n_init,
            "cv_folds": args.cv_folds,
            "cv_n_init": args.cv_n_init,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "seed": args.seed,
            "n_jobs": args.n_jobs,
        },
        "methodological_disclosures": {
            "original_source_inspected": False,
            "direct_count_modeling": True,
            "zero_replacement_applied": False,
            "m_step_optimizer": "Minka Minorize-Maximize digamma fixed-point updates with L-BFGS-B fallback",
            "information_criterion_convention": "Lower is better (BIC = -2*LL + p*log(N); ICL = BIC + 2*TotalEntropy)",
        },
        "validation_summary": validation_summary,
        "population_selection_summary": pop_summary,
        "model_selection_summary": {
            "best_bic_G": selection_info["best_bic_G"],
            "best_icl_G": selection_info["best_icl_G"],
            "best_cv_G": selection_info["best_cv_G"],
            "selected_G": selection_info["selected_G"],
            "rationale": selection_info["rationale"],
        },
        "ari_and_profile_comparison_summary": comparison_summary,
        "outcome_assessment": outcome_info,
    }
    with open(run_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    generate_markdown_report(
        report_path=run_dir / "report.md",
        run_dir=run_dir,
        args=args,
        validation_summary=validation_summary,
        diagnostics_df=diagnostics_df,
        pop_summary=pop_summary,
        selection_info=selection_info,
        stability_df=stability_df,
        comparison_summary=comparison_summary,
        outcome_info=outcome_info,
    )

    logger.info("Experiment 09 completed successfully. Report saved to: %s", run_dir / "report.md")


if __name__ == "__main__":
    main()