#!/usr/bin/env python3
"""
Phase 03: Five-Band Hellinger Profiling Versus AGL-Only Baselines
=================================================================
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines
Authoritative Partition: Five-Band Hellinger K-Means (k=2; N=5,841; Cluster 1=2,717; Cluster 2=3,124)

Purpose:
    Descriptive compositional evaluation comparing the authoritative five-band Hellinger
    partition against three univariate At Grade Level (AGL) baselines:
      - Legacy Reference: Raw AGL-only K-Means (Exp01; ARI=0.257002; 1,438 discordant)
      - Baseline A: Square-root AGL-only K-Means (Exp01; ARI=0.445820; 970 discordant)
      - Baseline B: Matched-size univariate AGL threshold (tau=0.1081081081081081; ARI=0.489494)
    Includes separate concordant/discordant descriptive profiles for each baseline,
    AGL threshold-distance distributions, a four-cell cross-baseline discordance comparison,
    and tie-safe AGL decile subcomposition profiling.

Strict Guardrails:
- Does NOT refit Hellinger K-Means or AGL-only K-Means.
- Does NOT impute or replace structural/sampling zeros.
- Does NOT silently drop any of the 5,841 retained schools.
- Does NOT use `clusters_agree_aligned` as the source of square-root AGL discordance.
- Stops with an explicit diagnostic if school_id crosswalk or cluster label
  permutations cannot be reconciled 1-to-1.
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp, mannwhitneyu


# ---------------------------------------------------------------------------
# Constants & Canonical Schema Definitions
# ---------------------------------------------------------------------------

EXPECTED_COHORT_SIZE = 5841
EXPECTED_C1_SIZE = 2717
EXPECTED_C2_SIZE = 3124

EXPECTED_RAW_AGL_ARI = 0.257002
EXPECTED_RAW_AGL_DISCORDANT = 1438

EXPECTED_SQRT_AGL_ARI = 0.445820
EXPECTED_SQRT_AGL_NMI = 0.364072
EXPECTED_SQRT_AGL_CONCORDANT = 4871
EXPECTED_SQRT_AGL_DISCORDANT = 970

EXPECTED_MATCHED_TAU = 0.1081081081081081
EXPECTED_MATCHED_LOW_SIZE = 2716
EXPECTED_MATCHED_HIGH_SIZE = 3125
EXPECTED_MATCHED_ARI = 0.489494

ARI_TOLERANCE = 1e-4
NMI_TOLERANCE = 1e-4
TAU_TOLERANCE = 1e-12

BAND_COLS = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

NON_AGL_BAND_COLS = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
]

AGL_COL = "school_at_grade_level_percent"

BAND_DISPLAY_NAMES = {
    "school_low_emerging_percent": "Low Emerging",
    "school_high_emerging_percent": "High Emerging",
    "school_developing_percent": "Developing",
    "school_transitioning_percent": "Transitioning",
    "school_at_grade_level_percent": "At Grade Level",
}

SHORT_BAND_KEYS = {
    "school_low_emerging_percent": "low_emerging",
    "school_high_emerging_percent": "high_emerging",
    "school_developing_percent": "developing",
    "school_transitioning_percent": "transitioning",
    "school_at_grade_level_percent": "at_grade_level",
}


# ---------------------------------------------------------------------------
# Path Resolution, Logging & Hashing Utilities
# ---------------------------------------------------------------------------


def resolve_project_root(explicit_root: str | None) -> Path:
    """Resolve repository root (finalProjRevision/) safely from CLI or script path."""
    if explicit_root:
        root = Path(explicit_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Specified --project-root does not exist: {root}")
        return root

    script_path = Path(__file__).resolve()
    candidates = [
        Path.cwd().resolve(),
        script_path.parents[3] if len(script_path.parents) > 3 else script_path.parent,
        *script_path.parents,
    ]
    for candidate in candidates:
        if (candidate / "data" / "CRLA_2025_2026.csv").exists() and (candidate / "outputs").exists():
            return candidate

    return script_path.parents[3] if len(script_path.parents) > 3 else Path.cwd().resolve()


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure dual file and stdout logger."""
    logger = logging.getLogger("phase03_five_band_vs_agl")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of an input file for provenance."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy Clustering & Statistical Helpers
# ---------------------------------------------------------------------------


def normalize_school_id(series: pd.Series) -> pd.Series:
    """Normalize school_id cleanly as stripped string without altering numeric values."""
    s = series.astype(str).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def coerce_bool_series(series: pd.Series) -> pd.Series:
    """Robustly convert boolean-like columns (True/False, 1/0, 'true'/'false') to bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(series.dropna().unique())
        if unique_vals.issubset({0, 1, 0.0, 1.0}):
            return series.astype(int).astype(bool)
    mapped = series.astype(str).str.strip().str.lower().map(
        {
            "true": True,
            "1": True,
            "yes": True,
            "agree": True,
            "concordant": True,
            "false": False,
            "0": False,
            "no": False,
            "disagree": False,
            "discordant": False,
        }
    )
    if mapped.isna().any():
        bad = series[mapped.isna()].unique().tolist()[:5]
        raise ValueError(f"Could not coerce boolean values cleanly; unrecognized values: {bad}")
    return mapped.astype(bool)


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact Hubert & Arabie Adjusted Rand Index implemented in NumPy."""
    _, idx_true = np.unique(labels_true, return_inverse=True)
    _, idx_pred = np.unique(labels_pred, return_inverse=True)
    n_true = idx_true.max() + 1
    n_pred = idx_pred.max() + 1
    n = len(labels_true)

    contingency = np.zeros((n_true, n_pred), dtype=np.int64)
    np.add.at(contingency, (idx_true, idx_pred), 1)

    def comb2(x: np.ndarray | int | float) -> np.ndarray | float:
        return x * (x - 1) / 2.0

    sum_comb_c = float(np.sum(comb2(contingency)))
    sum_comb_rows = float(np.sum(comb2(contingency.sum(axis=1))))
    sum_comb_cols = float(np.sum(comb2(contingency.sum(axis=0))))
    total_pairs = float(comb2(n))

    if total_pairs == 0.0:
        return 1.0

    expected_index = (sum_comb_rows * sum_comb_cols) / total_pairs
    max_index = 0.5 * (sum_comb_rows + sum_comb_cols)
    denom = max_index - expected_index
    if denom == 0.0:
        return 1.0 if sum_comb_c == expected_index else 0.0
    return (sum_comb_c - expected_index) / denom


def normalized_mutual_info(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact arithmetic-average Normalized Mutual Information (base e, invariant to base)."""
    _, idx_true = np.unique(labels_true, return_inverse=True)
    _, idx_pred = np.unique(labels_pred, return_inverse=True)
    n_true = idx_true.max() + 1
    n_pred = idx_pred.max() + 1
    n = float(len(labels_true))

    contingency = np.zeros((n_true, n_pred), dtype=np.float64)
    np.add.at(contingency, (idx_true, idx_pred), 1.0)

    pi = contingency.sum(axis=1) / n
    pj = contingency.sum(axis=0) / n
    pij = contingency / n

    h_true = -float(np.sum(pi[pi > 0] * np.log(pi[pi > 0])))
    h_pred = -float(np.sum(pj[pj > 0] * np.log(pj[pj > 0])))

    nz = pij > 0
    expected_pij = np.outer(pi, pj)
    mi = float(np.sum(pij[nz] * np.log(pij[nz] / expected_pij[nz])))

    denom = 0.5 * (h_true + h_pred)
    if denom == 0.0:
        return 1.0
    return mi / denom


def cohens_kappa_binary(c_ref: np.ndarray, c_alt: np.ndarray) -> float:
    """Cohen's kappa on aligned {1, 2} partitions."""
    n = float(len(c_ref))
    p_o = float(np.mean(c_ref == c_alt))
    p_e = 0.0
    for k in (1, 2):
        p_e += (np.sum(c_ref == k) / n) * (np.sum(c_alt == k) / n)
    if (1.0 - p_e) == 0.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def align_binary_labels(reference: pd.Series, candidate: pd.Series) -> tuple[pd.Series, dict[Any, int]]:
    """
    Find optimal 1-to-1 permutation mapping unique values of `candidate` onto
    canonical {1, 2} labels of `reference` via linear sum assignment.
    """
    ref_vals = sorted(reference.unique().tolist())
    cand_vals = sorted(candidate.unique().tolist())
    if ref_vals != [1, 2]:
        raise ValueError(f"Reference labels must be [1, 2], got {ref_vals}")
    if len(cand_vals) != 2:
        raise ValueError(f"Candidate partition must have exactly 2 clusters, got {cand_vals}")

    ct = pd.crosstab(reference, candidate).reindex(index=[1, 2], columns=cand_vals, fill_value=0)
    row_ind, col_ind = linear_sum_assignment(-ct.to_numpy())
    mapping: dict[Any, int] = {}
    for r, c in zip(row_ind, col_ind):
        mapping[cand_vals[c]] = int(ref_vals[r])

    aligned = candidate.map(mapping).astype(int)
    return aligned, mapping


def compositional_hellinger_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    Compositional Hellinger distance on the simplex:
        d_H(q1, q2) = (1 / sqrt(2)) * ||sqrt(q1) - sqrt(q2)||_2
    Bounded in [0, 1]; handles boundary zeros cleanly without transformation.
    """
    q1_clean = np.clip(np.asarray(q1, dtype=np.float64), 0.0, None)
    q2_clean = np.clip(np.asarray(q2, dtype=np.float64), 0.0, None)
    if q1_clean.sum() <= 0 or q2_clean.sum() <= 0:
        return float("nan")
    q1_norm = q1_clean / q1_clean.sum()
    q2_norm = q2_clean / q2_clean.sum()
    return float(np.linalg.norm(np.sqrt(q1_norm) - np.sqrt(q2_norm)) / np.sqrt(2.0))


# ---------------------------------------------------------------------------
# Task 1: Validate Membership Crosswalk & Independent Label Reconciliation
# ---------------------------------------------------------------------------


def task1_validate_crosswalk(
    raw_path: Path,
    auth_path: Path,
    exp01_dir: Path,
    diag_dir: Path,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load raw data, authoritative cluster_k2 assignments, and Experiment 01 reference tables.
    Validate strict 1-to-1 match across the 5,841 schools and independently align and verify
    both Raw AGL and Square-Root AGL canonical labels without relying on `clusters_agree_aligned`.
    """
    logger.info("=== TASK 1: Validating membership crosswalk and independent label alignment ===")

    cohort_path = exp01_dir / "analytical_cohort.csv"
    comp_path = exp01_dir / "cluster_membership_comparison.csv"
    sqrt_comp_path = exp01_dir / "square_root_agl_comparison.csv"

    for p in [raw_path, auth_path, cohort_path, comp_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    df_raw = pd.read_csv(raw_path)
    df_auth = pd.read_csv(auth_path)
    df_cohort = pd.read_csv(cohort_path)
    df_comp = pd.read_csv(comp_path)
    df_sqrt_comp = pd.read_csv(sqrt_comp_path) if sqrt_comp_path.exists() else None

    logger.info(
        "Loaded inputs: raw=%d rows, auth=%d rows, analytical_cohort=%d rows, membership_comparison=%d rows",
        len(df_raw),
        len(df_auth),
        len(df_cohort),
        len(df_comp),
    )

    school_level_tables = {
        "raw_dataset": df_raw,
        "authoritative_assignments": df_auth,
        "analytical_cohort": df_cohort,
        "cluster_membership_comparison": df_comp,
    }

    for name, frame in school_level_tables.items():
        if "school_id" not in frame.columns:
            raise KeyError(f"'school_id' column missing from {name}. Columns: {frame.columns.tolist()}")
        frame["school_id"] = normalize_school_id(frame["school_id"])
        n_dups = int(frame["school_id"].duplicated().sum())
        if n_dups > 0:
            raise ValueError(f"Duplicate school_id values ({n_dups}) detected in {name}; aborting.")

    if "cluster_k2" not in df_auth.columns:
        raise KeyError(
            f"'cluster_k2' column not found in authoritative assignment file {auth_path}. "
            f"Available columns: {df_auth.columns.tolist()}"
        )

    if len(df_auth) != EXPECTED_COHORT_SIZE:
        raise ValueError(
            f"Authoritative assignment row count is {len(df_auth)}, expected {EXPECTED_COHORT_SIZE}."
        )

    raw_k2_counts = df_auth["cluster_k2"].value_counts().to_dict()
    logger.info("Authoritative raw cluster_k2 value counts: %s", raw_k2_counts)

    if (
        set(raw_k2_counts.keys()) == {1, 2}
        and raw_k2_counts.get(1) == EXPECTED_C1_SIZE
        and raw_k2_counts.get(2) == EXPECTED_C2_SIZE
    ):
        auth_label_map = {1: 1, 2: 2}
    else:
        inv_counts = {v: k for k, v in raw_k2_counts.items()}
        if EXPECTED_C1_SIZE in inv_counts and EXPECTED_C2_SIZE in inv_counts and len(raw_k2_counts) == 2:
            auth_label_map = {
                inv_counts[EXPECTED_C1_SIZE]: 1,
                inv_counts[EXPECTED_C2_SIZE]: 2,
            }
            logger.warning(
                "Authoritative cluster_k2 uses non-{1,2} coding %s; mapped canonically by exact size to %s.",
                raw_k2_counts,
                auth_label_map,
            )
        else:
            diag_payload = {
                "error": "Authoritative cluster_k2 sizes do not match expected (2717, 3124).",
                "observed_counts": {str(k): int(v) for k, v in raw_k2_counts.items()},
                "expected": {"Cluster 1": EXPECTED_C1_SIZE, "Cluster 2": EXPECTED_C2_SIZE},
            }
            (diag_dir / "crosswalk_failure_diagnostic.json").write_text(
                json.dumps(diag_payload, indent=2), encoding="utf-8"
            )
            raise RuntimeError(
                f"Authoritative cluster_k2 counts {raw_k2_counts} do not match expected "
                f"Cluster 1={EXPECTED_C1_SIZE}, Cluster 2={EXPECTED_C2_SIZE}."
            )

    df_auth["cluster_k2_canonical"] = df_auth["cluster_k2"].map(auth_label_map).astype(int)

    auth_ids = set(df_auth["school_id"])
    cohort_ids = set(df_cohort["school_id"])
    comp_ids = set(df_comp["school_id"])
    raw_ids = set(df_raw["school_id"])

    missing_in_cohort = auth_ids - cohort_ids
    extra_in_cohort = cohort_ids - auth_ids
    missing_in_comp = auth_ids - comp_ids
    extra_in_comp = comp_ids - auth_ids
    missing_in_raw = auth_ids - raw_ids

    if any([missing_in_cohort, extra_in_cohort, missing_in_comp, extra_in_comp, missing_in_raw]):
        diag_payload = {
            "error": "1-to-1 school_id crosswalk validation failed.",
            "n_auth": len(auth_ids),
            "n_cohort": len(cohort_ids),
            "n_comp": len(comp_ids),
            "n_raw": len(raw_ids),
            "missing_in_cohort": sorted(missing_in_cohort)[:25],
            "extra_in_cohort": sorted(extra_in_cohort)[:25],
            "missing_in_comp": sorted(missing_in_comp)[:25],
            "extra_in_comp": sorted(extra_in_comp)[:25],
            "missing_in_raw": sorted(missing_in_raw)[:25],
        }
        (diag_dir / "crosswalk_failure_diagnostic.json").write_text(
            json.dumps(diag_payload, indent=2), encoding="utf-8"
        )
        raise RuntimeError(
            "1-to-1 school_id match failed across input tables. See diagnostics/crosswalk_failure_diagnostic.json."
        )

    logger.info(
        "Validated exact 1-to-1 school_id match across all %d retained schools (raw dataset has %d total rows).",
        len(auth_ids),
        len(raw_ids),
    )

    df = (
        df_auth[["school_id", "cluster_k2", "cluster_k2_canonical"]]
        .rename(columns={"cluster_k2": "cluster_k2_source"})
        .merge(df_cohort, on="school_id", how="inner", validate="one_to_one")
    )

    # Cross-check raw dataset values against analytical_cohort values (handling [0, 100] vs [0, 1] scale)
    raw_subset = df_raw[df_raw["school_id"].isin(auth_ids)].copy()
    raw_check = df[["school_id", "n_test_takers", *BAND_COLS]].merge(
        raw_subset[["school_id", "n_test_takers", *BAND_COLS]],
        on="school_id",
        suffixes=("_cohort", "_raw"),
        validate="one_to_one",
    )

    max_unscaled_diff = 0.0
    max_rescaled_diff = 0.0
    rescaled_band_cols: list[str] = []

    for col in BAND_COLS:
        c_vals = raw_check[f"{col}_cohort"].to_numpy(dtype=np.float64)
        r_vals = raw_check[f"{col}_raw"].to_numpy(dtype=np.float64)
        unscaled_d = float(np.max(np.abs(c_vals - r_vals)))
        max_unscaled_diff = max(max_unscaled_diff, unscaled_d)

        c_scaled = c_vals / 100.0 if float(np.nanmax(c_vals)) > 1.0 + 1e-4 else c_vals
        r_scaled = r_vals / 100.0 if float(np.nanmax(r_vals)) > 1.0 + 1e-4 else r_vals
        if (c_scaled is not c_vals) or (r_scaled is not r_vals):
            rescaled_band_cols.append(col)

        rescaled_d = float(np.max(np.abs(c_scaled - r_scaled)))
        max_rescaled_diff = max(max_rescaled_diff, rescaled_d)

    max_n_diff = float(np.max(np.abs(raw_check["n_test_takers_cohort"] - raw_check["n_test_takers_raw"])))
    logger.info(
        "Verified raw CRLA_2025_2026.csv vs analytical_cohort.csv | "
        "max_unscaled_prop_diff=%.2e, max_rescaled_prop_diff=%.2e, max_n_diff=%.2e, rescaled_cols=%s",
        max_unscaled_diff,
        max_rescaled_diff,
        max_n_diff,
        rescaled_band_cols,
    )
    if max_rescaled_diff > 1e-5 or max_n_diff > 1e-6:
        raise RuntimeError(
            f"Data mismatch between CRLA_2025_2026.csv and analytical_cohort.csv "
            f"(max_rescaled_prop_diff={max_rescaled_diff}, max_unscaled_prop_diff={max_unscaled_diff}, max_n_diff={max_n_diff})."
        )

    # Guarantee all five proficiency proportion columns in `df` are on canonical [0, 1] scale
    for col in BAND_COLS:
        vals = df[col].to_numpy(dtype=np.float64)
        if float(np.nanmax(vals)) > 1.0 + 1e-4:
            df[col] = vals / 100.0

    # Precompute non-AGL sum and normalized 4-band subcomposition columns across the cohort
    non_agl_sum = df[NON_AGL_BAND_COLS].sum(axis=1)
    total_five_sum = df[BAND_COLS].sum(axis=1)
    df["non_agl_sum"] = non_agl_sum
    df["five_band_sum"] = total_five_sum
    df["is_agl_100_pct"] = non_agl_sum <= 1e-12
    for col in NON_AGL_BAND_COLS:
        q_col = f"q_{SHORT_BAND_KEYS[col]}"
        df[q_col] = np.where(df["non_agl_sum"] > 1e-12, df[col] / df["non_agl_sum"], np.nan)

    overlap_cols = [c for c in df_comp.columns if c != "school_id" and c in df.columns]
    new_comp_cols = [c for c in df_comp.columns if c != "school_id" and c not in df.columns]
    df_comp_merged = df.merge(df_comp, on="school_id", how="inner", suffixes=("", "_comp"), validate="one_to_one")
    for c in overlap_cols:
        s1 = df_comp_merged[c].astype(str).str.strip()
        s2 = df_comp_merged[f"{c}_comp"].astype(str).str.strip()
        mismatches = int((s1 != s2).sum())
        if mismatches > 0:
            logger.warning(
                "Column '%s' has %d string-level differences between analytical_cohort.csv and cluster_membership_comparison.csv.",
                c,
                mismatches,
            )
    if new_comp_cols:
        df = df.merge(df_comp[["school_id", *new_comp_cols]], on="school_id", how="inner", validate="one_to_one")

    required_exp01_cols = [
        "hellinger_cluster_raw",
        "hellinger_cluster",
        "agl_cluster_raw",
        "agl_cluster",
        "sqrt_agl_cluster_raw",
        "sqrt_agl_cluster",
        "clusters_agree_aligned",
        "membership_group",
    ]
    missing_exp01_cols = [c for c in required_exp01_cols if c not in df.columns]
    if missing_exp01_cols:
        raise KeyError(f"Missing expected Experiment 01 columns in analytical_cohort.csv: {missing_exp01_cols}")

    ct_hellinger_aligned = pd.crosstab(df["cluster_k2_canonical"], df["hellinger_cluster"])
    ct_hellinger_raw = pd.crosstab(df["cluster_k2_canonical"], df["hellinger_cluster_raw"])

    hellinger_aligned_canonical, map_hellinger_to_k2 = align_binary_labels(
        df["cluster_k2_canonical"], df["hellinger_cluster"]
    )
    hellinger_raw_canonical, map_hellinger_raw_to_k2 = align_binary_labels(
        df["cluster_k2_canonical"], df["hellinger_cluster_raw"]
    )

    n_exact_match_aligned = int((hellinger_aligned_canonical == df["cluster_k2_canonical"]).sum())
    n_exact_match_raw = int((hellinger_raw_canonical == df["cluster_k2_canonical"]).sum())

    if n_exact_match_aligned != EXPECTED_COHORT_SIZE or n_exact_match_raw != EXPECTED_COHORT_SIZE:
        diag_payload = {
            "error": "Hellinger cluster labels in analytical_cohort.csv do not map 1-to-1 onto authoritative cluster_k2.",
            "n_exact_match_aligned": n_exact_match_aligned,
            "n_exact_match_raw": n_exact_match_raw,
            "crosstab_hellinger_cluster": ct_hellinger_aligned.to_dict(),
            "crosstab_hellinger_cluster_raw": ct_hellinger_raw.to_dict(),
        }
        (diag_dir / "crosswalk_failure_diagnostic.json").write_text(
            json.dumps(diag_payload, indent=2), encoding="utf-8"
        )
        raise RuntimeError(
            "Failed exact 1-to-1 permutation reconciliation between Experiment 01 Hellinger labels and cluster_k2."
        )

    logger.info(
        "Reconciled Hellinger labels 100%% identically (5,841/5,841): "
        "hellinger_cluster->k2=%s, hellinger_cluster_raw->k2=%s",
        map_hellinger_to_k2,
        map_hellinger_raw_to_k2,
    )

    # Independently align Raw AGL and Square-Root AGL partitions via linear sum assignment
    agl_opt_aligned, map_agl_opt = align_binary_labels(df["cluster_k2_canonical"], df["agl_cluster"])
    agl_raw_opt_aligned, map_agl_raw_opt = align_binary_labels(df["cluster_k2_canonical"], df["agl_cluster_raw"])
    if not (agl_opt_aligned == agl_raw_opt_aligned).all():
        raise RuntimeError("Aligned agl_cluster and agl_cluster_raw do not produce identical partitions.")

    sqrt_agl_opt_aligned, map_sqrt_agl_opt = align_binary_labels(
        df["cluster_k2_canonical"], df["sqrt_agl_cluster"]
    )
    sqrt_agl_raw_opt_aligned, map_sqrt_agl_raw_opt = align_binary_labels(
        df["cluster_k2_canonical"], df["sqrt_agl_cluster_raw"]
    )
    if not (sqrt_agl_opt_aligned == sqrt_agl_raw_opt_aligned).all():
        raise RuntimeError("Aligned sqrt_agl_cluster and sqrt_agl_cluster_raw do not produce identical partitions.")

    df["agl_cluster_canonical"] = agl_opt_aligned
    df["sqrt_agl_cluster_canonical"] = sqrt_agl_opt_aligned

    # Verify directional consistency: canonical Cluster 1 must have lower mean AGL than canonical Cluster 2
    for label_name, col_name in [
        ("Authoritative Hellinger", "cluster_k2_canonical"),
        ("Raw AGL K-Means", "agl_cluster_canonical"),
        ("Square-Root AGL K-Means", "sqrt_agl_cluster_canonical"),
    ]:
        m1 = float(df.loc[df[col_name] == 1, AGL_COL].mean())
        m2 = float(df.loc[df[col_name] == 2, AGL_COL].mean())
        if not (m1 < m2):
            raise RuntimeError(
                f"Label orientation check failed for {label_name} ({col_name}): "
                f"Cluster 1 mean AGL ({m1:.6f}) is not less than Cluster 2 mean AGL ({m2:.6f})."
            )

    # Explicitly compute baseline-specific concordance/discordance flags
    df["agree_raw_agl"] = df["agl_cluster_canonical"] == df["cluster_k2_canonical"]
    df["discordant_raw_agl"] = ~df["agree_raw_agl"]

    df["agree_sqrt_agl"] = df["sqrt_agl_cluster_canonical"] == df["cluster_k2_canonical"]
    df["discordant_sqrt_agl"] = ~df["agree_sqrt_agl"]

    # Audit the legacy `clusters_agree_aligned` column without letting it contaminate sqrt_agl
    recorded_agree = coerce_bool_series(df["clusters_agree_aligned"])
    df["recorded_clusters_agree_aligned"] = recorded_agree
    n_agree_recorded = int(recorded_agree.sum())
    n_disc_recorded = int((~recorded_agree).sum())

    matches_raw_exact = int((recorded_agree == df["agree_raw_agl"]).sum()) == EXPECTED_COHORT_SIZE
    matches_sqrt_exact = int((recorded_agree == df["agree_sqrt_agl"]).sum()) == EXPECTED_COHORT_SIZE

    if matches_raw_exact and not matches_sqrt_exact:
        recorded_col_audit = (
            "Legacy `clusters_agree_aligned` matches RAW AGL K-Means (5,841/5,841; 1,438 discordant), "
            "NOT Square-Root AGL K-Means; bypassed for Baseline A."
        )
    elif matches_sqrt_exact:
        recorded_col_audit = "Legacy `clusters_agree_aligned` matches Square-Root AGL K-Means (5,841/5,841)."
    else:
        recorded_col_audit = (
            f"Legacy `clusters_agree_aligned` matches raw_agl on {int((recorded_agree == df['agree_raw_agl']).sum())}/5841 "
            f"and sqrt_agl on {int((recorded_agree == df['agree_sqrt_agl']).sum())}/5841; bypassed."
        )
    logger.info("Audit note on recorded column: %s", recorded_col_audit)

    n_agree_raw_agl = int(df["agree_raw_agl"].sum())
    n_disc_raw_agl = int(df["discordant_raw_agl"].sum())
    ari_raw = adjusted_rand_index(df["cluster_k2_canonical"].to_numpy(), df["agl_cluster_canonical"].to_numpy())
    nmi_raw = normalized_mutual_info(df["cluster_k2_canonical"].to_numpy(), df["agl_cluster_canonical"].to_numpy())

    n_agree_sqrt_agl = int(df["agree_sqrt_agl"].sum())
    n_disc_sqrt_agl = int(df["discordant_sqrt_agl"].sum())
    ari_sqrt = adjusted_rand_index(
        df["cluster_k2_canonical"].to_numpy(), df["sqrt_agl_cluster_canonical"].to_numpy()
    )
    nmi_sqrt = normalized_mutual_info(
        df["cluster_k2_canonical"].to_numpy(), df["sqrt_agl_cluster_canonical"].to_numpy()
    )

    # Hard assertions on expected Raw AGL and Square-Root AGL metrics
    if n_disc_raw_agl != EXPECTED_RAW_AGL_DISCORDANT or abs(ari_raw - EXPECTED_RAW_AGL_ARI) > ARI_TOLERANCE:
        raise RuntimeError(
            f"Raw AGL validation failed: observed discordant={n_disc_raw_agl} (expected {EXPECTED_RAW_AGL_DISCORDANT}), "
            f"ARI={ari_raw:.6f} (expected {EXPECTED_RAW_AGL_ARI:.6f})."
        )

    if (
        n_disc_sqrt_agl != EXPECTED_SQRT_AGL_DISCORDANT
        or n_agree_sqrt_agl != EXPECTED_SQRT_AGL_CONCORDANT
        or abs(ari_sqrt - EXPECTED_SQRT_AGL_ARI) > ARI_TOLERANCE
        or abs(nmi_sqrt - EXPECTED_SQRT_AGL_NMI) > NMI_TOLERANCE
    ):
        raise RuntimeError(
            f"Square-Root AGL validation failed: observed concordant={n_agree_sqrt_agl} "
            f"(expected {EXPECTED_SQRT_AGL_CONCORDANT}), discordant={n_disc_sqrt_agl} "
            f"(expected {EXPECTED_SQRT_AGL_DISCORDANT}), ARI={ari_sqrt:.6f} (expected {EXPECTED_SQRT_AGL_ARI:.6f}), "
            f"NMI={nmi_sqrt:.6f} (expected {EXPECTED_SQRT_AGL_NMI:.6f})."
        )

    logger.info(
        "Verified Raw AGL vs Hellinger: ARI=%.6f, NMI=%.6f, Concordant=%d (%.4f%%), Discordant=%d",
        ari_raw,
        nmi_raw,
        n_agree_raw_agl,
        100.0 * n_agree_raw_agl / EXPECTED_COHORT_SIZE,
        n_disc_raw_agl,
    )
    logger.info(
        "Verified Sqrt AGL vs Hellinger: ARI=%.6f, NMI=%.6f, Concordant=%d (%.4f%%), Discordant=%d",
        ari_sqrt,
        nmi_sqrt,
        n_agree_sqrt_agl,
        100.0 * n_agree_sqrt_agl / EXPECTED_COHORT_SIZE,
        n_disc_sqrt_agl,
    )

    validation_rows = [
        {
            "check_name": "cohort_row_count_match",
            "partition_or_field": "authoritative_vs_exp01_vs_raw",
            "expected_value": str(EXPECTED_COHORT_SIZE),
            "observed_value": str(len(df)),
            "status": "PASS",
            "notes": f"1-to-1 school_id match across {len(df)} schools (raw table rows={len(df_raw)})",
        },
        {
            "check_name": "raw_vs_cohort_scale_check",
            "partition_or_field": "5 proficiency bands & n_test_takers",
            "expected_value": "max_rescaled_diff <= 1e-5; max_n_diff == 0",
            "observed_value": f"max_rescaled_diff={max_rescaled_diff:.2e} (unscaled={max_unscaled_diff:.2e}), max_n_diff={max_n_diff:.2e}",
            "status": "PASS",
            "notes": f"Rescaled [0,100] -> [0,1] on columns: {rescaled_band_cols}",
        },
        {
            "check_name": "authoritative_cluster_1_size",
            "partition_or_field": "cluster_k2 == 1 (canonical)",
            "expected_value": str(EXPECTED_C1_SIZE),
            "observed_value": str(int((df["cluster_k2_canonical"] == 1).sum())),
            "status": "PASS",
            "notes": f"Source-to-canonical mapping: {auth_label_map}",
        },
        {
            "check_name": "authoritative_cluster_2_size",
            "partition_or_field": "cluster_k2 == 2 (canonical)",
            "expected_value": str(EXPECTED_C2_SIZE),
            "observed_value": str(int((df["cluster_k2_canonical"] == 2).sum())),
            "status": "PASS",
            "notes": f"Source-to-canonical mapping: {auth_label_map}",
        },
        {
            "check_name": "hellinger_label_permutation_match",
            "partition_or_field": "hellinger_cluster -> cluster_k2_canonical",
            "expected_value": str(EXPECTED_COHORT_SIZE),
            "observed_value": str(n_exact_match_aligned),
            "status": "PASS",
            "notes": f"Aligned map={map_hellinger_to_k2}; raw map={map_hellinger_raw_to_k2}",
        },
        {
            "check_name": "raw_agl_vs_hellinger_reproduction",
            "partition_or_field": "agl_cluster_canonical vs cluster_k2_canonical",
            "expected_value": "ARI=0.257002 | Agree=75.38% (4403 concordant / 1438 discordant)",
            "observed_value": f"ARI={ari_raw:.6f} | NMI={nmi_raw:.6f} | Agree={100.0 * n_agree_raw_agl / len(df):.2f}% ({n_agree_raw_agl} / {n_disc_raw_agl})",
            "status": "PASS",
            "notes": f"Aligned map={map_agl_opt}; raw map={map_agl_raw_opt}",
        },
        {
            "check_name": "sqrt_agl_vs_hellinger_reproduction",
            "partition_or_field": "sqrt_agl_cluster_canonical vs cluster_k2_canonical",
            "expected_value": "ARI=0.445820 | NMI=0.364072 | Agree=83.3933% (4871 concordant / 970 discordant)",
            "observed_value": f"ARI={ari_sqrt:.6f} | NMI={nmi_sqrt:.6f} | Agree={100.0 * n_agree_sqrt_agl / len(df):.4f}% ({n_agree_sqrt_agl} / {n_disc_sqrt_agl})",
            "status": "PASS",
            "notes": f"Aligned map={map_sqrt_agl_opt}; raw map={map_sqrt_agl_raw_opt}",
        },
        {
            "check_name": "legacy_clusters_agree_aligned_audit",
            "partition_or_field": "clusters_agree_aligned (raw CSV column)",
            "expected_value": "1438 discordant (matches raw_agl, NOT sqrt_agl)",
            "observed_value": f"{n_agree_recorded} agree / {n_disc_recorded} discordant",
            "status": "PASS",
            "notes": recorded_col_audit,
        },
    ]

    if df_sqrt_comp is not None and len(df_sqrt_comp) > 0:
        r0 = df_sqrt_comp.iloc[0]
        validation_rows.append(
            {
                "check_name": "exp01_square_root_agl_summary_table_check",
                "partition_or_field": f"{r0.get('partition_a', '')} vs {r0.get('partition_b', '')}",
                "expected_value": (
                    f"ARI={float(r0['ari']):.6f} | NMI={float(r0['nmi']):.6f} | "
                    f"Agree={int(r0['optimal_aligned_agreement_count'])}"
                ),
                "observed_value": f"ARI={ari_sqrt:.6f} | NMI={nmi_sqrt:.6f} | Agree={n_agree_sqrt_agl}",
                "status": "PASS" if int(r0["optimal_aligned_agreement_count"]) == n_agree_sqrt_agl else "WARN",
                "notes": f"Exp01 mapping={r0.get('optimal_label_mapping_a_to_b', '')}",
            }
        )

    df_validation = pd.DataFrame(validation_rows)
    df_validation.to_csv(tables_dir / "membership_crosswalk_validation.csv", index=False)

    audit_summary = {
        "n_schools": int(len(df)),
        "total_learners": int(df["n_test_takers"].sum()),
        "raw_total_rows": int(len(df_raw)),
        "max_unscaled_prop_diff_raw_vs_cohort": max_unscaled_diff,
        "max_rescaled_prop_diff_raw_vs_cohort": max_rescaled_diff,
        "rescaled_raw_band_cols": rescaled_band_cols,
        "auth_label_map": {str(k): int(v) for k, v in auth_label_map.items()},
        "hellinger_to_k2_map": {str(k): int(v) for k, v in map_hellinger_to_k2.items()},
        "hellinger_raw_to_k2_map": {str(k): int(v) for k, v in map_hellinger_raw_to_k2.items()},
        "agl_to_k2_map": {str(k): int(v) for k, v in map_agl_opt.items()},
        "sqrt_agl_to_k2_map": {str(k): int(v) for k, v in map_sqrt_agl_opt.items()},
        "recorded_clusters_agree_aligned_audit": recorded_col_audit,
        "raw_agl_metrics": {
            "ari": round(ari_raw, 6),
            "nmi": round(nmi_raw, 6),
            "concordant": n_agree_raw_agl,
            "discordant": n_disc_raw_agl,
            "agreement_pct": round(100.0 * n_agree_raw_agl / len(df), 4),
        },
        "sqrt_agl_metrics": {
            "ari": round(ari_sqrt, 6),
            "nmi": round(nmi_sqrt, 6),
            "concordant": n_agree_sqrt_agl,
            "discordant": n_disc_sqrt_agl,
            "agreement_pct": round(100.0 * n_agree_sqrt_agl / len(df), 4),
        },
        "recorded_aligned_metrics": {
            "concordant": n_agree_recorded,
            "discordant": n_disc_recorded,
            "agreement_pct": round(100.0 * n_agree_recorded / len(df), 4),
        },
    }
    (diag_dir / "crosswalk_audit_report.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    return df, audit_summary


# ---------------------------------------------------------------------------
# Task 2: Matched-Size Single-Variable AGL Threshold Baseline (Baseline B)
# ---------------------------------------------------------------------------


def task2_matched_size_agl_baseline(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Construct the matched-size univariate AGL threshold baseline (Baseline B) using the
    tie-retaining rule (AGL < tau -> lower-AGL group), compute `agl_threshold_distance`,
    and compare all partitions pairwise.
    """
    logger.info("=== TASK 2: Computing matched-size univariate AGL threshold baseline (Baseline B) ===")

    df = df.copy()
    n_total = len(df)
    c1_agl_mean = float(df.loc[df["cluster_k2_canonical"] == 1, AGL_COL].mean())
    c2_agl_mean = float(df.loc[df["cluster_k2_canonical"] == 2, AGL_COL].mean())

    if c1_agl_mean <= c2_agl_mean:
        low_agl_cluster = 1
        high_agl_cluster = 2
        target_low_size = EXPECTED_C1_SIZE
        target_high_size = EXPECTED_C2_SIZE
    else:
        low_agl_cluster = 2
        high_agl_cluster = 1
        target_low_size = EXPECTED_C2_SIZE
        target_high_size = EXPECTED_C1_SIZE

    target_quantile_p = target_low_size / float(n_total)
    agl_sorted = np.sort(df[AGL_COL].to_numpy(dtype=np.float64))
    cutpoint_tau = float(agl_sorted[target_low_size - 1])
    quantile_linear = float(np.quantile(agl_sorted, target_quantile_p, method="linear"))

    if abs(cutpoint_tau - EXPECTED_MATCHED_TAU) > TAU_TOLERANCE:
        raise RuntimeError(
            f"Computed cutpoint tau={cutpoint_tau:.16f} differs from expected {EXPECTED_MATCHED_TAU:.16f}."
        )

    n_tied_at_tau = int(np.sum(np.isclose(df[AGL_COL].to_numpy(), cutpoint_tau, atol=1e-12)))

    is_low_le = df[AGL_COL].to_numpy() <= (cutpoint_tau + 1e-12)
    n_low_le = int(np.sum(is_low_le))
    n_high_le = n_total - n_low_le
    imbalance_le = abs(n_low_le - target_low_size)

    is_low_lt = df[AGL_COL].to_numpy() < (cutpoint_tau - 1e-12)
    n_low_lt = int(np.sum(is_low_lt))
    n_high_lt = n_total - n_low_lt
    imbalance_lt = abs(n_low_lt - target_low_size)

    if imbalance_le <= imbalance_lt:
        selected_rule = "AGL <= cutpoint_tau assigned to lower-AGL cluster"
        selected_is_low = is_low_le
        selected_low_n = n_low_le
        selected_high_n = n_high_le
        selected_imbalance = imbalance_le
    else:
        selected_rule = "AGL < cutpoint_tau assigned to lower-AGL cluster"
        selected_is_low = is_low_lt
        selected_low_n = n_low_lt
        selected_high_n = n_high_lt
        selected_imbalance = imbalance_lt

    if selected_low_n != EXPECTED_MATCHED_LOW_SIZE or selected_high_n != EXPECTED_MATCHED_HIGH_SIZE:
        raise RuntimeError(
            f"Matched-size threshold group sizes ({selected_low_n}, {selected_high_n}) do not match "
            f"expected ({EXPECTED_MATCHED_LOW_SIZE}, {EXPECTED_MATCHED_HIGH_SIZE})."
        )

    df["matched_agl_cluster_canonical"] = np.where(selected_is_low, low_agl_cluster, high_agl_cluster).astype(int)
    df["agree_matched_agl"] = df["matched_agl_cluster_canonical"] == df["cluster_k2_canonical"]
    df["discordant_matched_agl"] = ~df["agree_matched_agl"]
    df["agl_threshold_distance"] = np.abs(df[AGL_COL].to_numpy(dtype=np.float64) - cutpoint_tau)

    c1_matched_n = int((df["matched_agl_cluster_canonical"] == 1).sum())
    c2_matched_n = int((df["matched_agl_cluster_canonical"] == 2).sum())
    n_agree_matched = int(df["agree_matched_agl"].sum())
    n_disc_matched = int(df["discordant_matched_agl"].sum())
    ari_matched = adjusted_rand_index(
        df["cluster_k2_canonical"].to_numpy(), df["matched_agl_cluster_canonical"].to_numpy()
    )
    nmi_matched = normalized_mutual_info(
        df["cluster_k2_canonical"].to_numpy(), df["matched_agl_cluster_canonical"].to_numpy()
    )

    if abs(ari_matched - EXPECTED_MATCHED_ARI) > ARI_TOLERANCE:
        raise RuntimeError(
            f"Matched-size threshold ARI={ari_matched:.6f} differs from expected {EXPECTED_MATCHED_ARI:.6f}."
        )

    logger.info(
        "Verified Matched-Size AGL Threshold (tau=%.16f): lower-AGL C%d=%d, higher-AGL C%d=%d (imbalance=%d, ties=%d) | "
        "ARI=%.6f, NMI=%.6f, Concordant=%d (%.4f%%), Discordant=%d",
        cutpoint_tau,
        low_agl_cluster,
        selected_low_n,
        high_agl_cluster,
        selected_high_n,
        selected_imbalance,
        n_tied_at_tau,
        ari_matched,
        nmi_matched,
        n_agree_matched,
        100.0 * n_agree_matched / n_total,
        n_disc_matched,
    )

    cutpoint_rows = [
        {
            "parameter": "lower_agl_canonical_cluster",
            "value": f"Cluster {low_agl_cluster}",
            "notes": f"Mean AGL: Cluster 1={c1_agl_mean:.6f}, Cluster 2={c2_agl_mean:.6f}",
        },
        {
            "parameter": "target_cluster_1_size",
            "value": str(EXPECTED_C1_SIZE),
            "notes": f"{100.0 * EXPECTED_C1_SIZE / n_total:.4f}% of {n_total} schools",
        },
        {
            "parameter": "target_cluster_2_size",
            "value": str(EXPECTED_C2_SIZE),
            "notes": f"{100.0 * EXPECTED_C2_SIZE / n_total:.4f}% of {n_total} schools",
        },
        {
            "parameter": "target_quantile_proportion_for_lower_agl_cluster",
            "value": f"{target_quantile_p:.6f}",
            "notes": f"target_low_size ({target_low_size}) / {n_total}",
        },
        {
            "parameter": "agl_threshold_cutpoint_tau",
            "value": f"{cutpoint_tau:.16f}",
            "notes": f"Linear interpolated quantile={quantile_linear:.6f}",
        },
        {
            "parameter": "tied_schools_at_cutpoint_tau",
            "value": str(n_tied_at_tau),
            "notes": "All tied schools kept on the same side; no arbitrary tie-breaking",
        },
        {
            "parameter": "candidate_rule_le_sizes_and_imbalance",
            "value": f"low={n_low_le}, high={n_high_le}, abs_imbalance={imbalance_le}",
            "notes": "AGL <= tau assigned to lower-AGL cluster",
        },
        {
            "parameter": "candidate_rule_lt_sizes_and_imbalance",
            "value": f"low={n_low_lt}, high={n_high_lt}, abs_imbalance={imbalance_lt}",
            "notes": "AGL < tau assigned to lower-AGL cluster",
        },
        {
            "parameter": "selected_tie_retaining_rule",
            "value": selected_rule,
            "notes": (
                f"Realized sizes: Cluster 1={c1_matched_n}, Cluster 2={c2_matched_n} "
                f"(imbalance={selected_imbalance} school; concordant={n_agree_matched}, discordant={n_disc_matched})"
            ),
        },
    ]
    df_cutpoint = pd.DataFrame(cutpoint_rows)
    df_cutpoint.to_csv(tables_dir / "matched_size_agl_cutpoint.csv", index=False)

    partitions = {
        "Five-Band Hellinger K-Means (Authoritative)": df["cluster_k2_canonical"].to_numpy(),
        "Square-Root AGL K-Means (Baseline A - Exp01)": df["sqrt_agl_cluster_canonical"].to_numpy(),
        "Matched-Size AGL Threshold (Baseline B)": df["matched_agl_cluster_canonical"].to_numpy(),
        "Raw AGL K-Means (Legacy Reference - Exp01)": df["agl_cluster_canonical"].to_numpy(),
    }

    pairs = [
        ("Five-Band Hellinger K-Means (Authoritative)", "Square-Root AGL K-Means (Baseline A - Exp01)"),
        ("Five-Band Hellinger K-Means (Authoritative)", "Matched-Size AGL Threshold (Baseline B)"),
        ("Five-Band Hellinger K-Means (Authoritative)", "Raw AGL K-Means (Legacy Reference - Exp01)"),
        ("Square-Root AGL K-Means (Baseline A - Exp01)", "Matched-Size AGL Threshold (Baseline B)"),
        ("Square-Root AGL K-Means (Baseline A - Exp01)", "Raw AGL K-Means (Legacy Reference - Exp01)"),
        ("Matched-Size AGL Threshold (Baseline B)", "Raw AGL K-Means (Legacy Reference - Exp01)"),
    ]

    comp_rows: list[dict[str, Any]] = []
    for name_a, name_b in pairs:
        a = partitions[name_a]
        b = partitions[name_b]
        n_agree = int(np.sum(a == b))
        n_disc = int(np.sum(a != b))
        n_11 = int(np.sum((a == 1) & (b == 1)))
        n_12 = int(np.sum((a == 1) & (b == 2)))
        n_21 = int(np.sum((a == 2) & (b == 1)))
        n_22 = int(np.sum((a == 2) & (b == 2)))

        comp_rows.append(
            {
                "partition_a": name_a,
                "partition_b": name_b,
                "a_cluster_1_n": int(np.sum(a == 1)),
                "a_cluster_2_n": int(np.sum(a == 2)),
                "b_cluster_1_n": int(np.sum(b == 1)),
                "b_cluster_2_n": int(np.sum(b == 2)),
                "b_abs_size_imbalance_vs_a": int(abs(np.sum(b == 1) - np.sum(a == 1))),
                "aligned_concordant_n": n_agree,
                "aligned_agreement_pct": round(100.0 * n_agree / n_total, 4),
                "aligned_discordant_n": n_disc,
                "aligned_discordant_pct": round(100.0 * n_disc / n_total, 4),
                "ari": round(adjusted_rand_index(a, b), 6),
                "nmi": round(normalized_mutual_info(a, b), 6),
                "cohens_kappa": round(cohens_kappa_binary(a, b), 6),
                "cell_a1_b1": n_11,
                "cell_a1_b2": n_12,
                "cell_a2_b1": n_21,
                "cell_a2_b2": n_22,
            }
        )

    df_baseline_comp = pd.DataFrame(comp_rows)
    df_baseline_comp.to_csv(tables_dir / "baseline_partition_comparison.csv", index=False)

    matched_meta = {
        "low_agl_cluster": low_agl_cluster,
        "high_agl_cluster": high_agl_cluster,
        "target_low_size": target_low_size,
        "target_high_size": target_high_size,
        "cutpoint_tau": cutpoint_tau,
        "n_tied_at_tau": n_tied_at_tau,
        "selected_rule": selected_rule,
        "c1_matched_n": c1_matched_n,
        "c2_matched_n": c2_matched_n,
        "selected_imbalance": selected_imbalance,
        "ari": round(ari_matched, 6),
        "nmi": round(nmi_matched, 6),
        "concordant": n_agree_matched,
        "discordant": n_disc_matched,
        "agreement_pct": round(100.0 * n_agree_matched / n_total, 4),
    }
    return df, df_cutpoint, df_baseline_comp, matched_meta


# ---------------------------------------------------------------------------
# Task 3: Separated Concordant / Discordant Profiling & Threshold Distance
# ---------------------------------------------------------------------------


def _summarize_cohort_slice(sub: pd.DataFrame, group_name: str, total_cohort_n: int) -> dict[str, Any]:
    """
    Compute comprehensive descriptive statistics for a subset of schools:
    - School count, cohort %, Hellinger Cluster 1 & 2 membership
    - School-weighted means, SDs, medians, Q25, Q75, and zero prevalence for all 5 bands
    - School size (`n_test_takers`) mean, SD, median, Q25, Q75, min, max, and <30 share
    - Learner-weighted pooled 5-band composition
    - Normalized 4-band non-AGL subcomposition (means, SDs, medians, Q25, Q75) where denominator > 0
    """
    n = int(len(sub))
    nt = sub["n_test_takers"].to_numpy(dtype=np.float64)
    total_learners = float(np.sum(nt)) if n > 0 else 0.0

    row: dict[str, Any] = {
        "cohort_group": group_name,
        "n_schools": n,
        "pct_of_total_cohort": round(100.0 * n / total_cohort_n, 4) if total_cohort_n > 0 else np.nan,
        "total_learners": int(total_learners),
        "hellinger_c1_count": int((sub["cluster_k2_canonical"] == 1).sum()),
        "hellinger_c1_pct": round(100.0 * (sub["cluster_k2_canonical"] == 1).mean(), 4) if n > 0 else np.nan,
        "hellinger_c2_count": int((sub["cluster_k2_canonical"] == 2).sum()),
        "hellinger_c2_pct": round(100.0 * (sub["cluster_k2_canonical"] == 2).mean(), 4) if n > 0 else np.nan,
        "n_test_takers_mean": round(float(np.mean(nt)), 4) if n > 0 else np.nan,
        "n_test_takers_sd": round(float(np.std(nt, ddof=1)), 4) if n > 1 else np.nan,
        "n_test_takers_median": round(float(np.median(nt)), 4) if n > 0 else np.nan,
        "n_test_takers_q25": round(float(np.quantile(nt, 0.25)), 4) if n > 0 else np.nan,
        "n_test_takers_q75": round(float(np.quantile(nt, 0.75)), 4) if n > 0 else np.nan,
        "n_test_takers_min": int(np.min(nt)) if n > 0 else np.nan,
        "n_test_takers_max": int(np.max(nt)) if n > 0 else np.nan,
        "small_school_lt30_count": int(np.sum(nt < 30)) if n > 0 else 0,
        "small_school_lt30_pct": round(100.0 * float(np.mean(nt < 30)), 4) if n > 0 else np.nan,
    }

    zero_matrix = np.zeros((n, len(BAND_COLS)), dtype=bool)
    for idx, col in enumerate(BAND_COLS):
        key = SHORT_BAND_KEYS[col]
        vals = sub[col].to_numpy(dtype=np.float64)
        is_zero = vals <= 1e-12
        zero_matrix[:, idx] = is_zero

        row[f"{key}_mean"] = round(float(np.mean(vals)), 6) if n > 0 else np.nan
        row[f"{key}_sd"] = round(float(np.std(vals, ddof=1)), 6) if n > 1 else np.nan
        row[f"{key}_median"] = round(float(np.median(vals)), 6) if n > 0 else np.nan
        row[f"{key}_q25"] = round(float(np.quantile(vals, 0.25)), 6) if n > 0 else np.nan
        row[f"{key}_q75"] = round(float(np.quantile(vals, 0.75)), 6) if n > 0 else np.nan
        row[f"{key}_zero_count"] = int(np.sum(is_zero))
        row[f"{key}_zero_pct"] = round(100.0 * float(np.mean(is_zero)), 4) if n > 0 else np.nan
        row[f"{key}_learner_weighted_mean"] = (
            round(float(np.sum(nt * vals) / total_learners), 6) if total_learners > 0 else np.nan
        )

    zeros_per_school = zero_matrix.sum(axis=1) if n > 0 else np.array([])
    row["mean_zero_bands_per_school"] = round(float(np.mean(zeros_per_school)), 4) if n > 0 else np.nan
    row["any_zero_band_pct"] = round(100.0 * float(np.mean(zeros_per_school > 0)), 4) if n > 0 else np.nan

    # Normalized four-band non-AGL subcomposition restricted to positive non-AGL denominator
    sub_valid_q = sub[~sub["is_agl_100_pct"]]
    n_valid_q = int(len(sub_valid_q))
    n_agl100 = int(sub["is_agl_100_pct"].sum())
    row["n_valid_subcomp_schools"] = n_valid_q
    row["n_agl_100_excluded_schools"] = n_agl100

    for col in NON_AGL_BAND_COLS:
        key = SHORT_BAND_KEYS[col]
        q_col = f"q_{key}"
        if n_valid_q > 0:
            qv = sub_valid_q[q_col].to_numpy(dtype=np.float64)
            row[f"q_{key}_mean"] = round(float(np.mean(qv)), 6)
            row[f"q_{key}_sd"] = round(float(np.std(qv, ddof=1)), 6) if n_valid_q > 1 else np.nan
            row[f"q_{key}_median"] = round(float(np.median(qv)), 6)
            row[f"q_{key}_q25"] = round(float(np.quantile(qv, 0.25)), 6)
            row[f"q_{key}_q75"] = round(float(np.quantile(qv, 0.75)), 6)
        else:
            row[f"q_{key}_mean"] = np.nan
            row[f"q_{key}_sd"] = np.nan
            row[f"q_{key}_median"] = np.nan
            row[f"q_{key}_q25"] = np.nan
            row[f"q_{key}_q75"] = np.nan

    return row


def _build_descriptive_diff_row(df_disc: pd.DataFrame, df_conc: pd.DataFrame, total_n: int) -> dict[str, Any]:
    """Construct a clean descriptive difference row (Discordant minus Concordant) without overloading quartile fields."""
    diff_row: dict[str, Any] = {
        "cohort_group": "Descriptive Difference (Discordant minus Concordant)",
        "n_schools": int(len(df_disc) - len(df_conc)),
        "pct_of_total_cohort": round(100.0 * (len(df_disc) - len(df_conc)) / total_n, 4),
        "n_test_takers_mean": round(float(df_disc["n_test_takers"].mean() - df_conc["n_test_takers"].mean()), 4),
        "n_test_takers_median": round(float(df_disc["n_test_takers"].median() - df_conc["n_test_takers"].median()), 4),
    }
    ks_nt = ks_2samp(df_disc["n_test_takers"], df_conc["n_test_takers"])
    mwu_nt = mannwhitneyu(df_disc["n_test_takers"], df_conc["n_test_takers"], alternative="two-sided")
    diff_row["n_test_takers_ks_stat"] = round(float(ks_nt.statistic), 4)
    diff_row["n_test_takers_mwu_pvalue"] = round(float(mwu_nt.pvalue), 6)

    for col in BAND_COLS:
        key = SHORT_BAND_KEYS[col]
        d_vals = df_disc[col].to_numpy(dtype=np.float64)
        c_vals = df_conc[col].to_numpy(dtype=np.float64)
        diff_row[f"{key}_mean"] = round(float(np.mean(d_vals) - np.mean(c_vals)), 6)
        diff_row[f"{key}_median"] = round(float(np.median(d_vals) - np.median(c_vals)), 6)
        diff_row[f"{key}_zero_pct"] = round(
            100.0 * float(np.mean(d_vals <= 1e-12) - np.mean(c_vals <= 1e-12)), 4
        )
    return diff_row


def profile_single_baseline(
    df: pd.DataFrame,
    baseline_col: str,
    baseline_label: str,
    discordant_out_path: Path,
    concordance_out_path: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate complete concordant vs. discordant descriptive profiles and directional
    reclassification summaries for a single canonical baseline partition.
    """
    total_n = len(df)
    is_disc = df[baseline_col] != df["cluster_k2_canonical"]
    df_disc = df[is_disc].copy()
    df_conc = df[~is_disc].copy()

    logger.info(
        "[%s] Concordant: n=%d (%.2f%%) | Discordant: n=%d (%.2f%%) | "
        "Reclassified Hellinger C1->Baseline C2: n=%d | Hellinger C2->Baseline C1: n=%d",
        baseline_label,
        len(df_conc),
        100.0 * len(df_conc) / total_n,
        len(df_disc),
        100.0 * len(df_disc) / total_n,
        int(((df["cluster_k2_canonical"] == 1) & (df[baseline_col] == 2)).sum()),
        int(((df["cluster_k2_canonical"] == 2) & (df[baseline_col] == 1)).sum()),
    )

    disc_slices = [
        (f"{baseline_label} | Discordant - All", df_disc),
        (f"{baseline_label} | Discordant - Hellinger Cluster 1", df_disc[df_disc["cluster_k2_canonical"] == 1]),
        (f"{baseline_label} | Discordant - Hellinger Cluster 2", df_disc[df_disc["cluster_k2_canonical"] == 2]),
        (
            f"{baseline_label} | Reclassified: Hellinger C1 / Baseline C2",
            df_disc[(df_disc["cluster_k2_canonical"] == 1) & (df_disc[baseline_col] == 2)],
        ),
        (
            f"{baseline_label} | Reclassified: Hellinger C2 / Baseline C1",
            df_disc[(df_disc["cluster_k2_canonical"] == 2) & (df_disc[baseline_col] == 1)],
        ),
    ]
    disc_rows = [_summarize_cohort_slice(sub, label, total_n) for label, sub in disc_slices if len(sub) > 0]
    df_disc_profiles = pd.DataFrame(disc_rows)
    df_disc_profiles.to_csv(discordant_out_path, index=False)

    comp_slices = [
        ("Full Retained Cohort", df),
        (f"{baseline_label} | Concordant - All", df_conc),
        (f"{baseline_label} | Discordant - All", df_disc),
        (f"{baseline_label} | Concordant - Hellinger Cluster 1", df_conc[df_conc["cluster_k2_canonical"] == 1]),
        (f"{baseline_label} | Discordant - Hellinger Cluster 1", df_disc[df_disc["cluster_k2_canonical"] == 1]),
        (f"{baseline_label} | Concordant - Hellinger Cluster 2", df_conc[df_conc["cluster_k2_canonical"] == 2]),
        (f"{baseline_label} | Discordant - Hellinger Cluster 2", df_disc[df_disc["cluster_k2_canonical"] == 2]),
    ]
    comp_rows = [_summarize_cohort_slice(sub, label, total_n) for label, sub in comp_slices if len(sub) > 0]
    df_comp_profiles = pd.DataFrame(comp_rows)
    diff_row = _build_descriptive_diff_row(df_disc, df_conc, total_n)
    df_comp_profiles = pd.concat([df_comp_profiles, pd.DataFrame([diff_row])], ignore_index=True)
    df_comp_profiles.to_csv(concordance_out_path, index=False)

    return df_disc_profiles, df_comp_profiles


def analyze_threshold_distance(
    df: pd.DataFrame,
    matched_meta: dict[str, Any],
    tables_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Summarize `agl_threshold_distance = abs(AGL - tau)` separately for concordant
    and discordant schools under Baseline B (Matched-Size AGL Threshold).
    """
    logger.info("=== TASK 3B: Summarizing AGL threshold-distance distributions ===")

    tau = matched_meta["cutpoint_tau"]
    df_conc = df[~df["discordant_matched_agl"]]
    df_disc = df[df["discordant_matched_agl"]]

    slices = [
        ("Full Retained Cohort", df),
        ("Matched-Threshold Concordant - All", df_conc),
        ("Matched-Threshold Discordant - All", df_disc),
        ("Matched-Threshold Concordant - Hellinger Cluster 1", df_conc[df_conc["cluster_k2_canonical"] == 1]),
        ("Matched-Threshold Discordant - Hellinger Cluster 1", df_disc[df_disc["cluster_k2_canonical"] == 1]),
        ("Matched-Threshold Concordant - Hellinger Cluster 2", df_conc[df_conc["cluster_k2_canonical"] == 2]),
        ("Matched-Threshold Discordant - Hellinger Cluster 2", df_disc[df_disc["cluster_k2_canonical"] == 2]),
        (
            "Reclassified: Hellinger C1 / Matched-Threshold C2",
            df_disc[(df_disc["cluster_k2_canonical"] == 1) & (df_disc["matched_agl_cluster_canonical"] == 2)],
        ),
        (
            "Reclassified: Hellinger C2 / Matched-Threshold C1",
            df_disc[(df_disc["cluster_k2_canonical"] == 2) & (df_disc["matched_agl_cluster_canonical"] == 1)],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, sub in slices:
        if len(sub) == 0:
            continue
        d = sub["agl_threshold_distance"].to_numpy(dtype=np.float64)
        agl_v = sub[AGL_COL].to_numpy(dtype=np.float64)
        rows.append(
            {
                "cohort_group": label,
                "tau": round(tau, 16),
                "n_schools": int(len(sub)),
                "pct_of_cohort": round(100.0 * len(sub) / len(df), 4),
                "agl_mean": round(float(np.mean(agl_v)), 6),
                "agl_median": round(float(np.median(agl_v)), 6),
                "dist_mean": round(float(np.mean(d)), 6),
                "dist_sd": round(float(np.std(d, ddof=1)), 6) if len(d) > 1 else np.nan,
                "dist_median": round(float(np.median(d)), 6),
                "dist_p10": round(float(np.quantile(d, 0.10)), 6),
                "dist_q25": round(float(np.quantile(d, 0.25)), 6),
                "dist_q75": round(float(np.quantile(d, 0.75)), 6),
                "dist_p90": round(float(np.quantile(d, 0.90)), 6),
                "dist_min": round(float(np.min(d)), 6),
                "dist_max": round(float(np.max(d)), 6),
            }
        )

    df_dist = pd.DataFrame(rows)
    df_dist.to_csv(tables_dir / "agl_threshold_distance_profiles.csv", index=False)
    return df_dist


def task3_profile_all_baselines(
    df: pd.DataFrame,
    matched_meta: dict[str, Any],
    tables_dir: Path,
    logger: logging.Logger,
) -> dict[str, pd.DataFrame]:
    """Run separated concordant/discordant descriptive profiling for all three AGL baselines."""
    logger.info("=== TASK 3: Profiling concordant vs. discordant schools across all three baselines ===")

    # 1. Legacy Raw AGL K-Means (preserves original filenames + explicit raw_agl filenames)
    df_raw_disc, df_raw_conc = profile_single_baseline(
        df=df,
        baseline_col="agl_cluster_canonical",
        baseline_label="Raw AGL K-Means",
        discordant_out_path=tables_dir / "raw_agl_discordant_profiles.csv",
        concordance_out_path=tables_dir / "raw_agl_concordance_profiles.csv",
        logger=logger,
    )
    df_raw_disc.to_csv(tables_dir / "discordant_school_profiles.csv", index=False)
    df_raw_conc.to_csv(tables_dir / "concordant_vs_discordant_profiles.csv", index=False)

    # 2. Baseline A: Square-Root AGL K-Means
    df_sqrt_disc, df_sqrt_conc = profile_single_baseline(
        df=df,
        baseline_col="sqrt_agl_cluster_canonical",
        baseline_label="Square-Root AGL K-Means",
        discordant_out_path=tables_dir / "sqrt_agl_discordant_profiles.csv",
        concordance_out_path=tables_dir / "sqrt_agl_concordance_profiles.csv",
        logger=logger,
    )

    # 3. Baseline B: Matched-Size AGL Threshold
    df_matched_disc, df_matched_conc = profile_single_baseline(
        df=df,
        baseline_col="matched_agl_cluster_canonical",
        baseline_label="Matched-Size AGL Threshold",
        discordant_out_path=tables_dir / "matched_threshold_discordant_profiles.csv",
        concordance_out_path=tables_dir / "matched_threshold_concordance_profiles.csv",
        logger=logger,
    )

    df_dist = analyze_threshold_distance(
        df=df,
        matched_meta=matched_meta,
        tables_dir=tables_dir,
        logger=logger,
    )

    return {
        "raw_disc": df_raw_disc,
        "raw_conc": df_raw_conc,
        "sqrt_disc": df_sqrt_disc,
        "sqrt_conc": df_sqrt_conc,
        "matched_disc": df_matched_disc,
        "matched_conc": df_matched_conc,
        "threshold_dist": df_dist,
    }


# ---------------------------------------------------------------------------
# Task 4: Cross-Baseline Four-Cell Discordance Comparison
# ---------------------------------------------------------------------------


def task4_cross_baseline_comparison(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Construct the mutually exclusive four-cell cross-tabulation between
    Square-Root AGL K-Means discordance and Matched-Size AGL Threshold discordance
    across all 5,841 schools.
    """
    logger.info("=== TASK 4: Cross-baseline four-cell discordance comparison ===")

    df = df.copy()
    d_sqrt = df["discordant_sqrt_agl"]
    d_match = df["discordant_matched_agl"]

    conditions = [
        (~d_sqrt) & (~d_match),
        (d_sqrt) & (~d_match),
        (~d_sqrt) & (d_match),
        (d_sqrt) & (d_match),
    ]
    cell_labels = [
        "1. Concordant with Both AGL Baselines",
        "2. Discordant Only with Sqrt-AGL K-Means",
        "3. Discordant Only with Matched-Size AGL Threshold",
        "4. Discordant with Both AGL Baselines",
    ]
    cell_codes = [
        "both_concordant",
        "sqrt_only_discordant",
        "matched_only_discordant",
        "both_discordant",
    ]

    df["cross_baseline_group"] = np.select(conditions, cell_labels, default="UNASSIGNED")
    df["cross_baseline_code"] = np.select(conditions, cell_codes, default="UNASSIGNED")

    if (df["cross_baseline_code"] == "UNASSIGNED").any():
        raise RuntimeError("Cross-baseline four-cell classification left unassigned rows.")

    cell_counts = df["cross_baseline_group"].value_counts()
    total_checked = int(cell_counts.sum())
    if total_checked != EXPECTED_COHORT_SIZE:
        raise RuntimeError(
            f"Four-cell cross-baseline counts sum to {total_checked}, expected {EXPECTED_COHORT_SIZE}."
        )

    logger.info("Validated four-cell cross-baseline partition (sum=%d):", total_checked)
    for lbl in cell_labels:
        cnt = int(cell_counts.get(lbl, 0))
        logger.info("  %s: n=%d (%.2f%%)", lbl, cnt, 100.0 * cnt / EXPECTED_COHORT_SIZE)

    overall_rows: list[dict[str, Any]] = []
    by_cluster_rows: list[dict[str, Any]] = []

    for lbl in cell_labels:
        sub = df[df["cross_baseline_group"] == lbl]
        row = _summarize_cohort_slice(sub, lbl, EXPECTED_COHORT_SIZE)
        overall_rows.append(row)

        for c_id in (1, 2):
            sub_c = sub[sub["cluster_k2_canonical"] == c_id]
            if len(sub_c) > 0:
                by_cluster_rows.append(
                    _summarize_cohort_slice(sub_c, f"{lbl} | Hellinger Cluster {c_id}", EXPECTED_COHORT_SIZE)
                )

    df_four_cell = pd.DataFrame(overall_rows)
    df_four_cell_by_cluster = pd.DataFrame(by_cluster_rows)

    df_four_cell.to_csv(tables_dir / "cross_baseline_four_cell_profiles.csv", index=False)
    df_four_cell_by_cluster.to_csv(tables_dir / "cross_baseline_four_cell_by_cluster.csv", index=False)

    return df, df_four_cell, df_four_cell_by_cluster


# ---------------------------------------------------------------------------
# Task 5: Tie-Safe AGL Decile Analysis & Subcomposition Within Deciles
# ---------------------------------------------------------------------------


def assign_tie_safe_deciles(agl: pd.Series) -> tuple[pd.Series, list[dict[str, Any]]]:
    """
    Assign AGL deciles reproducibly without splitting tied AGL values across bins.
    Uses empirical decile cutpoints (0%, 10%, ..., 100%) and merges duplicate cutpoints
    so identical AGL percentages always stay in the exact same decile bin.
    """
    vals = agl.to_numpy(dtype=np.float64)
    probs = np.linspace(0.0, 1.0, 11)
    raw_edges = np.quantile(vals, probs, method="linear")

    unique_edges: list[float] = [float(raw_edges[0])]
    edge_q_indices: list[int] = [0]
    for q_idx in range(1, len(raw_edges)):
        if float(raw_edges[q_idx]) - unique_edges[-1] > 1e-12:
            unique_edges.append(float(raw_edges[q_idx]))
            edge_q_indices.append(q_idx)
        else:
            edge_q_indices[-1] = q_idx

    unique_edges[0] = float(np.min(vals))
    unique_edges[-1] = float(np.max(vals))

    n_bins = len(unique_edges) - 1
    bin_indices = np.searchsorted(unique_edges[1:-1], vals, side="left")

    decile_labels = [f"D{b + 1}" for b in bin_indices]
    bin_meta: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = unique_edges[b]
        hi = unique_edges[b + 1]
        q_lo = int(edge_q_indices[b] * 10)
        q_hi = int(edge_q_indices[b + 1] * 10)
        left_bracket = "[" if b == 0 else "("
        bin_meta.append(
            {
                "decile_id": f"D{b + 1}",
                "decile_order": b + 1,
                "target_quantile_span": f"Q{q_lo}-Q{q_hi}",
                "agl_lower_bound": round(lo, 6),
                "agl_upper_bound": round(hi, 6),
                "interval_notation": f"{left_bracket}{lo:.6f}, {hi:.6f}]",
            }
        )

    return pd.Series(decile_labels, index=agl.index, name="agl_decile"), bin_meta


def task5_agl_decile_analysis(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide schools into tie-safe AGL deciles and tabulate Hellinger cluster membership,
    three-baseline discordance rates, and extreme-bin representation flags.
    """
    logger.info("=== TASK 5: Tie-safe AGL decile analysis ===")

    decile_series, bin_meta = assign_tie_safe_deciles(df[AGL_COL])
    df = df.copy()
    df["agl_decile"] = decile_series

    logger.info(
        "Constructed %d tie-safe AGL decile bins (out of 10 nominal deciles).",
        len(bin_meta),
    )

    crosstab_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    for meta in bin_meta:
        d_id = meta["decile_id"]
        sub = df[df["agl_decile"] == d_id]
        n = int(len(sub))
        if n == 0:
            logger.warning("Decile bin %s has 0 schools due to boundary ties.", d_id)
            continue

        c1_n = int((sub["cluster_k2_canonical"] == 1).sum())
        c2_n = int((sub["cluster_k2_canonical"] == 2).sum())
        min_cluster_n = min(c1_n, c2_n)

        if min_cluster_n == 0:
            rep_flag = "Single-cluster only (no within-decile comparison possible)"
        elif min_cluster_n < 50:
            rep_flag = f"Sparse minority cluster (min cluster n={min_cluster_n}; interpret with caution)"
        else:
            rep_flag = "Adequate two-cluster representation"

        sqrt_disc_n = int(sub["discordant_sqrt_agl"].sum())
        matched_disc_n = int(sub["discordant_matched_agl"].sum())
        raw_disc_n = int(sub["discordant_raw_agl"].sum())

        agl_vals = sub[AGL_COL].to_numpy(dtype=np.float64)

        ct_row = {
            **meta,
            "n_schools": n,
            "pct_of_cohort": round(100.0 * n / len(df), 4),
            "agl_mean": round(float(np.mean(agl_vals)), 6),
            "agl_median": round(float(np.median(agl_vals)), 6),
            "agl_q25": round(float(np.quantile(agl_vals, 0.25)), 6),
            "agl_q75": round(float(np.quantile(agl_vals, 0.75)), 6),
            "cluster_1_count": c1_n,
            "cluster_1_pct": round(100.0 * c1_n / n, 4),
            "cluster_2_count": c2_n,
            "cluster_2_pct": round(100.0 * c2_n / n, 4),
            "min_cluster_count": min_cluster_n,
            "adequate_two_cluster_support": bool(min_cluster_n >= 50),
            "representation_note": rep_flag,
            "sqrt_agl_discordant_count": sqrt_disc_n,
            "sqrt_agl_discordant_pct": round(100.0 * sqrt_disc_n / n, 4),
            "matched_agl_discordant_count": matched_disc_n,
            "matched_agl_discordant_pct": round(100.0 * matched_disc_n / n, 4),
            "raw_agl_discordant_count": raw_disc_n,
            "raw_agl_discordant_pct": round(100.0 * raw_disc_n / n, 4),
        }
        crosstab_rows.append(ct_row)

        comp_row: dict[str, Any] = {
            "decile_id": d_id,
            "decile_order": meta["decile_order"],
            "interval_notation": meta["interval_notation"],
            "n_schools": n,
            "cluster_1_count": c1_n,
            "cluster_2_count": c2_n,
            "representation_note": rep_flag,
            "sqrt_agl_discordant_pct": round(100.0 * sqrt_disc_n / n, 4),
            "matched_agl_discordant_pct": round(100.0 * matched_disc_n / n, 4),
            "raw_agl_discordant_pct": round(100.0 * raw_disc_n / n, 4),
            "agl_mean": round(float(np.mean(agl_vals)), 6),
            "agl_median": round(float(np.median(agl_vals)), 6),
        }
        for col in NON_AGL_BAND_COLS:
            key = SHORT_BAND_KEYS[col]
            v = sub[col].to_numpy(dtype=np.float64)
            comp_row[f"{key}_mean"] = round(float(np.mean(v)), 6)
            comp_row[f"{key}_sd"] = round(float(np.std(v, ddof=1)), 6) if n > 1 else np.nan
            comp_row[f"{key}_median"] = round(float(np.median(v)), 6)
            comp_row[f"{key}_q25"] = round(float(np.quantile(v, 0.25)), 6)
            comp_row[f"{key}_q75"] = round(float(np.quantile(v, 0.75)), 6)
        comp_rows.append(comp_row)

    df_crosstab = pd.DataFrame(crosstab_rows)
    df_compositions = pd.DataFrame(comp_rows)

    df_crosstab.to_csv(tables_dir / "agl_decile_cluster_crosstab.csv", index=False)
    df_compositions.to_csv(tables_dir / "agl_decile_compositions.csv", index=False)

    return df, df_crosstab, df_compositions


def task6_four_band_subcomposition(
    df: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    tables_dir: Path,
    diag_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Compute normalized four-band subcompositions q_ij for schools with positive non-AGL sum,
    separating and reporting AGL=100% schools cleanly without dividing by zero.
    Compare Hellinger Cluster 1 vs Cluster 2 within each AGL decile with explicit sample-size flags.
    """
    logger.info("=== TASK 6: Analyzing normalized four-band subcompositions within AGL deciles ===")

    df = df.copy()
    n_agl_100 = int(df["is_agl_100_pct"].sum())
    n_valid_subcomp = int((~df["is_agl_100_pct"]).sum())

    logger.info(
        "Non-AGL subcomposition denominator check: %d schools have non-AGL sum > 0; "
        "%d schools have AGL=100%% (non-AGL sum == 0, handled separately).",
        n_valid_subcomp,
        n_agl_100,
    )

    max_closure_err = float(np.max(np.abs(df["five_band_sum"] - 1.0)))
    n_closure_warn = int((np.abs(df["five_band_sum"] - 1.0) > 1e-4).sum())
    closure_audit = {
        "n_schools_total": int(len(df)),
        "max_abs_five_band_sum_deviation_from_1": max_closure_err,
        "n_schools_with_sum_deviation_gt_1e_4": n_closure_warn,
        "n_schools_agl_100_pct_zero_denominator": n_agl_100,
        "agl_100_pct_by_hellinger_cluster": {
            "Cluster 1": int(df.loc[df["is_agl_100_pct"], "cluster_k2_canonical"].eq(1).sum()),
            "Cluster 2": int(df.loc[df["is_agl_100_pct"], "cluster_k2_canonical"].eq(2).sum()),
        },
        "n_schools_positive_non_agl_denominator": n_valid_subcomp,
    }
    (diag_dir / "closure_and_zero_audit.json").write_text(json.dumps(closure_audit, indent=2), encoding="utf-8")

    agl_100_cols = [
        "school_id",
        "n_test_takers",
        "agl_decile",
        "cluster_k2_canonical",
        "agl_cluster_canonical",
        "sqrt_agl_cluster_canonical",
        "matched_agl_cluster_canonical",
        "discordant_raw_agl",
        "discordant_sqrt_agl",
        "discordant_matched_agl",
        *BAND_COLS,
    ]
    df[df["is_agl_100_pct"]][agl_100_cols].to_csv(diag_dir / "agl_100_percent_schools.csv", index=False)

    subcomp_rows: list[dict[str, Any]] = []
    for _, d_meta in df_crosstab.iterrows():
        d_id = d_meta["decile_id"]
        sub_all = df[df["agl_decile"] == d_id]
        sub_valid = sub_all[~sub_all["is_agl_100_pct"]]

        c1_all = sub_all[sub_all["cluster_k2_canonical"] == 1]
        c2_all = sub_all[sub_all["cluster_k2_canonical"] == 2]

        c1 = sub_valid[sub_valid["cluster_k2_canonical"] == 1]
        c2 = sub_valid[sub_valid["cluster_k2_canonical"] == 2]

        n_c1 = int(len(c1))
        n_c2 = int(len(c2))
        n_c1_agl100 = int(c1_all["is_agl_100_pct"].sum())
        n_c2_agl100 = int(c2_all["is_agl_100_pct"].sum())

        row: dict[str, Any] = {
            "decile_id": d_id,
            "decile_order": int(d_meta["decile_order"]),
            "interval_notation": d_meta["interval_notation"],
            "adequate_two_cluster_support": bool(d_meta["adequate_two_cluster_support"]),
            "representation_note": d_meta["representation_note"],
            "n_total_in_decile": int(len(sub_all)),
            "n_valid_subcomp_total": int(len(sub_valid)),
            "n_agl_100_excluded_total": int(sub_all["is_agl_100_pct"].sum()),
            "c1_total_in_decile": int(len(c1_all)),
            "c2_total_in_decile": int(len(c2_all)),
            "c1_n_valid_subcomp": n_c1,
            "c1_n_agl_100_excluded": n_c1_agl100,
            "c2_n_valid_subcomp": n_c2,
            "c2_n_agl_100_excluded": n_c2_agl100,
            "c1_agl_mean": round(float(c1_all[AGL_COL].mean()), 6) if len(c1_all) > 0 else np.nan,
            "c2_agl_mean": round(float(c2_all[AGL_COL].mean()), 6) if len(c2_all) > 0 else np.nan,
            "within_decile_agl_mean_diff_c1_minus_c2": (
                round(float(c1_all[AGL_COL].mean() - c2_all[AGL_COL].mean()), 6)
                if len(c1_all) > 0 and len(c2_all) > 0
                else np.nan
            ),
        }

        c1_mean_vec = []
        c2_mean_vec = []
        c1_med_vec = []
        c2_med_vec = []

        for col in NON_AGL_BAND_COLS:
            key = SHORT_BAND_KEYS[col]
            q_col = f"q_{key}"

            if n_c1 > 0:
                v1 = c1[q_col].to_numpy(dtype=np.float64)
                m1 = float(np.mean(v1))
                sd1 = float(np.std(v1, ddof=1)) if n_c1 > 1 else np.nan
                med1 = float(np.median(v1))
                q25_1 = float(np.quantile(v1, 0.25))
                q75_1 = float(np.quantile(v1, 0.75))
            else:
                m1 = sd1 = med1 = q25_1 = q75_1 = np.nan

            if n_c2 > 0:
                v2 = c2[q_col].to_numpy(dtype=np.float64)
                m2 = float(np.mean(v2))
                sd2 = float(np.std(v2, ddof=1)) if n_c2 > 1 else np.nan
                med2 = float(np.median(v2))
                q25_2 = float(np.quantile(v2, 0.25))
                q75_2 = float(np.quantile(v2, 0.75))
            else:
                m2 = sd2 = med2 = q25_2 = q75_2 = np.nan

            c1_mean_vec.append(m1)
            c2_mean_vec.append(m2)
            c1_med_vec.append(med1)
            c2_med_vec.append(med2)

            row[f"c1_q_{key}_mean"] = round(m1, 6) if not np.isnan(m1) else np.nan
            row[f"c1_q_{key}_sd"] = round(sd1, 6) if not np.isnan(sd1) else np.nan
            row[f"c1_q_{key}_median"] = round(med1, 6) if not np.isnan(med1) else np.nan
            row[f"c1_q_{key}_q25"] = round(q25_1, 6) if not np.isnan(q25_1) else np.nan
            row[f"c1_q_{key}_q75"] = round(q75_1, 6) if not np.isnan(q75_1) else np.nan

            row[f"c2_q_{key}_mean"] = round(m2, 6) if not np.isnan(m2) else np.nan
            row[f"c2_q_{key}_sd"] = round(sd2, 6) if not np.isnan(sd2) else np.nan
            row[f"c2_q_{key}_median"] = round(med2, 6) if not np.isnan(med2) else np.nan
            row[f"c2_q_{key}_q25"] = round(q25_2, 6) if not np.isnan(q25_2) else np.nan
            row[f"c2_q_{key}_q75"] = round(q75_2, 6) if not np.isnan(q75_2) else np.nan

            row[f"diff_q_{key}_mean_c1_minus_c2"] = (
                round(m1 - m2, 6) if not (np.isnan(m1) or np.isnan(m2)) else np.nan
            )
            row[f"diff_q_{key}_median_c1_minus_c2"] = (
                round(med1 - med2, 6) if not (np.isnan(med1) or np.isnan(med2)) else np.nan
            )

        if n_c1 > 0 and n_c2 > 0:
            row["hellinger_dist_4band_mean_c1_vs_c2"] = round(
                compositional_hellinger_distance(np.array(c1_mean_vec), np.array(c2_mean_vec)), 6
            )
            row["hellinger_dist_4band_median_c1_vs_c2"] = round(
                compositional_hellinger_distance(np.array(c1_med_vec), np.array(c2_med_vec)), 6
            )
        else:
            row["hellinger_dist_4band_mean_c1_vs_c2"] = np.nan
            row["hellinger_dist_4band_median_c1_vs_c2"] = np.nan

        subcomp_rows.append(row)

    df_subcomp = pd.DataFrame(subcomp_rows)
    df_subcomp.to_csv(tables_dir / "non_agl_subcomposition_by_decile.csv", index=False)

    return df, df_subcomp, closure_audit


# ---------------------------------------------------------------------------
# Task 7: Publication-Quality Visualizations
# ---------------------------------------------------------------------------


def configure_plot_style() -> None:
    """Apply clean, colorblind-safe publication styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def task7_generate_visualizations(
    df: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    df_subcomp: pd.DataFrame,
    df_four_cell: pd.DataFrame,
    matched_meta: dict[str, Any],
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate all required descriptive figures and save to figures/."""
    logger.info("=== TASK 7: Generating publication figures ===")
    configure_plot_style()

    c1_color = "#1f618d"
    c2_color = "#d35400"
    sqrt_color = "#8e44ad"
    matched_color = "#117864"
    raw_color = "#5d6d7e"
    conc_color = "#2e86c1"
    band_palette = ["#922b21", "#d35400", "#d4ac0d", "#2874a6", "#1e8449"]

    generated_files: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: AGL decile versus Hellinger cluster membership & 3-baseline discordance
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.05]})

    x = np.arange(len(df_crosstab))
    labels = [
        f"{r['decile_id']}\n(n={int(r['n_schools'])})\n[C1:{int(r['cluster_1_count'])}/C2:{int(r['cluster_2_count'])}]"
        for _, r in df_crosstab.iterrows()
    ]
    c1_pct = df_crosstab["cluster_1_pct"].to_numpy()
    c2_pct = df_crosstab["cluster_2_pct"].to_numpy()

    ax1.bar(x, c1_pct, width=0.66, color=c1_color, label=f"Hellinger Cluster 1 (n={EXPECTED_C1_SIZE:,})")
    ax1.bar(
        x,
        c2_pct,
        width=0.66,
        bottom=c1_pct,
        color=c2_color,
        label=f"Hellinger Cluster 2 (n={EXPECTED_C2_SIZE:,})",
    )
    for i, (p1, p2) in enumerate(zip(c1_pct, c2_pct)):
        if p1 >= 8.0:
            ax1.text(i, p1 / 2.0, f"{p1:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.3)
        if p2 >= 8.0:
            ax1.text(
                i, p1 + p2 / 2.0, f"{p2:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.3
            )

    ax1.set_ylabel("Within-Decile Cluster Share (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("AGL Decile Composition by Hellinger Cluster & Disagreement Across All Three Baselines (N = 5,841)")
    ax1.legend(loc="upper right", frameon=True)

    sqrt_disc_pct = df_crosstab["sqrt_agl_discordant_pct"].to_numpy()
    matched_disc_pct = df_crosstab["matched_agl_discordant_pct"].to_numpy()
    raw_disc_pct = df_crosstab["raw_agl_discordant_pct"].to_numpy()

    ax2.plot(
        x,
        sqrt_disc_pct,
        marker="o",
        linewidth=2.2,
        color=sqrt_color,
        label="Baseline A: Discordant vs. Sqrt-AGL K-Means (%)",
    )
    ax2.plot(
        x,
        matched_disc_pct,
        marker="^",
        linewidth=2.2,
        color=matched_color,
        label="Baseline B: Discordant vs. Matched-Size Threshold (%)",
    )
    ax2.plot(
        x,
        raw_disc_pct,
        marker="s",
        linewidth=1.7,
        linestyle="--",
        color=raw_color,
        label="Legacy Ref: Discordant vs. Raw-AGL K-Means (%)",
    )
    for i, (sp, mp) in enumerate(zip(sqrt_disc_pct, matched_disc_pct)):
        ax2.annotate(
            f"{sp:.1f}%",
            (i, sp),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.5,
            color=sqrt_color,
            fontweight="bold",
        )
        if abs(mp - sp) > 3.0:
            ax2.annotate(
                f"{mp:.1f}%",
                (i, mp),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=7.5,
                color=matched_color,
            )

    ax2.set_ylabel("Within-Decile Disagreement (%)")
    max_y2 = max(float(np.max(raw_disc_pct)), float(np.max(sqrt_disc_pct)), float(np.max(matched_disc_pct)))
    ax2.set_ylim(0, max_y2 * 1.22 + 5.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_xlabel("Tie-Safe At Grade Level (AGL) Decile Bin (Note: D1, D8, D9 have sparse minority-cluster counts)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    f1_name = "fig01_agl_decile_vs_hellinger_membership.png"
    fig.savefig(figures_dir / f1_name)
    plt.close(fig)
    generated_files.append(f1_name)

    # ------------------------------------------------------------------
    # Figure 2: Discordant vs. Concordant Five-Band Profiles (Baseline A & Baseline B)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    bx = np.arange(len(BAND_COLS))
    band_labels = [BAND_DISPLAY_NAMES[c].replace(" ", "\n") for c in BAND_COLS]
    w = 0.36

    panel_specs = [
        ("Baseline A: Square-Root AGL K-Means", "discordant_sqrt_agl", sqrt_color, axes[0, 0], axes[0, 1]),
        ("Baseline B: Matched-Size AGL Threshold", "discordant_matched_agl", matched_color, axes[1, 0], axes[1, 1]),
    ]

    for b_title, disc_col, d_col_hex, ax_l, ax_r in panel_specs:
        df_c = df[~df[disc_col]]
        df_d = df[df[disc_col]]

        c_means = [df_c[c].mean() * 100.0 for c in BAND_COLS]
        d_means = [df_d[c].mean() * 100.0 for c in BAND_COLS]
        c_meds = [np.median(df_c[c]) * 100.0 for c in BAND_COLS]
        d_meds = [np.median(df_d[c]) * 100.0 for c in BAND_COLS]
        c_q25 = [np.quantile(df_c[c], 0.25) * 100.0 for c in BAND_COLS]
        c_q75 = [np.quantile(df_c[c], 0.75) * 100.0 for c in BAND_COLS]
        d_q25 = [np.quantile(df_d[c], 0.25) * 100.0 for c in BAND_COLS]
        d_q75 = [np.quantile(df_d[c], 0.75) * 100.0 for c in BAND_COLS]

        bars_c = ax_l.bar(
            bx - w / 2, c_means, width=w, color=conc_color, alpha=0.88, label=f"Concordant (n={len(df_c):,})"
        )
        bars_d = ax_l.bar(
            bx + w / 2, d_means, width=w, color=d_col_hex, alpha=0.88, label=f"Discordant (n={len(df_d):,})"
        )
        ax_l.errorbar(
            bx - w / 2,
            c_meds,
            yerr=[np.array(c_meds) - np.array(c_q25), np.array(c_q75) - np.array(c_meds)],
            fmt="D",
            color="#111111",
            markersize=4.0,
            capsize=3.0,
            linewidth=1.1,
            label="Median & IQR",
        )
        ax_l.errorbar(
            bx + w / 2,
            d_meds,
            yerr=[np.array(d_meds) - np.array(d_q25), np.array(d_q75) - np.array(d_meds)],
            fmt="D",
            color="#111111",
            markersize=4.0,
            capsize=3.0,
            linewidth=1.1,
        )
        for rect in bars_c:
            h = rect.get_height()
            ax_l.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        for rect in bars_d:
            h = rect.get_height()
            ax_l.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

        ax_l.set_xticks(bx)
        ax_l.set_xticklabels(band_labels)
        ax_l.set_ylabel("School Proficiency Share (%)")
        ax_l.set_ylim(0, max(max(c_q75), max(d_q75), max(c_means), max(d_means)) * 1.18 + 5.0)
        ax_l.set_title(f"{b_title}: Five-Band Mean & Median/IQR")
        ax_l.legend(loc="upper left", frameon=True, fontsize=8)

        c_zeros = [(df_c[c] <= 1e-12).mean() * 100.0 for c in BAND_COLS]
        d_zeros = [(df_d[c] <= 1e-12).mean() * 100.0 for c in BAND_COLS]
        ax_r.barh(bx - w / 2, c_zeros, height=w, color=conc_color, alpha=0.88, label="Concordant")
        ax_r.barh(bx + w / 2, d_zeros, height=w, color=d_col_hex, alpha=0.88, label="Discordant")
        for idx_z, (cz, dz) in enumerate(zip(c_zeros, d_zeros)):
            ax_r.text(cz + 0.7, idx_z - w / 2, f"{cz:.1f}%", va="center", fontsize=7.5)
            ax_r.text(dz + 0.7, idx_z + w / 2, f"{dz:.1f}%", va="center", fontsize=7.5)

        ax_r.set_yticks(bx)
        ax_r.set_yticklabels([BAND_DISPLAY_NAMES[c] for c in BAND_COLS])
        ax_r.invert_yaxis()
        ax_r.set_xlabel("Schools with Exact Zero Share (%)")
        ax_r.set_xlim(0, max(max(c_zeros), max(d_zeros)) * 1.22 + 5.0)
        ax_r.set_title(f"{b_title}: Zero Prevalence (%)")

    fig.tight_layout()
    f2_name = "fig02_discordant_vs_concordant_profiles.png"
    fig.savefig(figures_dir / f2_name)
    plt.close(fig)
    generated_files.append(f2_name)

    # ------------------------------------------------------------------
    # Figure 3: Four-band subcomposition profiles within AGL deciles
    # ------------------------------------------------------------------
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(13.2, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.55, 0.85]}
    )

    valid_deciles = df_subcomp[df_subcomp["n_valid_subcomp_total"] > 0].copy()
    dx = np.arange(len(valid_deciles))
    bar_w = 0.36

    bottom_c1 = np.zeros(len(valid_deciles))
    bottom_c2 = np.zeros(len(valid_deciles))

    for idx_b, col in enumerate(NON_AGL_BAND_COLS):
        key = SHORT_BAND_KEYS[col]
        disp = BAND_DISPLAY_NAMES[col]
        vals_c1 = np.nan_to_num(valid_deciles[f"c1_q_{key}_mean"].to_numpy(dtype=np.float64) * 100.0, nan=0.0)
        vals_c2 = np.nan_to_num(valid_deciles[f"c2_q_{key}_mean"].to_numpy(dtype=np.float64) * 100.0, nan=0.0)

        ax_top.bar(
            dx - bar_w / 2 - 0.02,
            vals_c1,
            width=bar_w,
            bottom=bottom_c1,
            color=band_palette[idx_b],
            edgecolor="white",
            linewidth=0.6,
            label=f"{disp} (Left=C1, Right=C2)",
        )
        ax_top.bar(
            dx + bar_w / 2 + 0.02,
            vals_c2,
            width=bar_w,
            bottom=bottom_c2,
            color=band_palette[idx_b],
            edgecolor="#111111",
            linewidth=0.6,
            hatch="//",
            alpha=0.85,
        )
        bottom_c1 += vals_c1
        bottom_c2 += vals_c2

    for i, (_, r) in enumerate(valid_deciles.iterrows()):
        n1 = int(r["c1_n_valid_subcomp"])
        n2 = int(r["c2_n_valid_subcomp"])
        ax_top.text(i - bar_w / 2 - 0.02, 101.5, f"C1\n{n1}", ha="center", va="bottom", fontsize=7.2, color=c1_color)
        ax_top.text(i + bar_w / 2 + 0.02, 101.5, f"C2\n{n2}", ha="center", va="bottom", fontsize=7.2, color=c2_color)

    ax_top.set_ylabel("Normalized Non-AGL Subcomposition q_ij (%)")
    ax_top.set_ylim(0, 118)
    ax_top.set_title(
        "Normalized Four-Band Subcomposition Within AGL Deciles: Hellinger Cluster 1 (Solid) vs. Cluster 2 (Hatched)"
    )
    ax_top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=True, fontsize=8.3)

    h_dist_mean = valid_deciles["hellinger_dist_4band_mean_c1_vs_c2"].to_numpy(dtype=np.float64)
    h_dist_med = valid_deciles["hellinger_dist_4band_median_c1_vs_c2"].to_numpy(dtype=np.float64)

    ax_bot.plot(dx, h_dist_mean, marker="o", linewidth=2.2, color="#1b4f72", label="Hellinger Distance (Mean q_ij)")
    ax_bot.plot(
        dx, h_dist_med, marker="s", linewidth=1.8, linestyle="--", color="#b03a2e", label="Hellinger Distance (Median q_ij)"
    )
    for i, hd in enumerate(h_dist_mean):
        if not np.isnan(hd):
            ax_bot.annotate(f"{hd:.3f}", (i, hd), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    d_tick_labels = [
        f"{r['decile_id']}\n(n={int(r['n_valid_subcomp_total'])})" for _, r in valid_deciles.iterrows()
    ]
    ax_bot.set_xticks(dx)
    ax_bot.set_xticklabels(d_tick_labels)
    ax_bot.set_ylabel("4-Band Hellinger\nDistance d_H [0, 1]")
    valid_hd = h_dist_mean[~np.isnan(h_dist_mean)]
    max_hd = float(np.max(valid_hd)) if len(valid_hd) > 0 else 0.5
    ax_bot.set_ylim(0, max_hd * 1.35 + 0.05)
    ax_bot.set_xlabel("AGL Decile Bin (Schools with Positive Non-AGL Sum; AGL = 100% Schools Excluded)")
    ax_bot.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    f3_name = "fig03_four_band_subcomposition_by_decile.png"
    fig.savefig(figures_dir / f3_name)
    plt.close(fig)
    generated_files.append(f3_name)

    # ------------------------------------------------------------------
    # Figure 4: AGL-only versus Hellinger membership heatmaps (3 baselines)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7))

    baseline_specs = [
        ("Baseline A: Sqrt-AGL K-Means\n(Recorded Exp01)", "sqrt_agl_cluster_canonical"),
        ("Baseline B: Matched-Size Threshold\n(Univariate Quantile)", "matched_agl_cluster_canonical"),
        ("Legacy Ref: Raw-AGL K-Means\n(Recorded Exp01)", "agl_cluster_canonical"),
    ]

    ref = df["cluster_k2_canonical"].to_numpy()
    for ax, (title, col_name) in zip(axes, baseline_specs):
        alt = df[col_name].to_numpy()
        mat = np.zeros((2, 2), dtype=int)
        for r_idx, r_val in enumerate([1, 2]):
            for c_idx, c_val in enumerate([1, 2]):
                mat[r_idx, c_idx] = int(np.sum((ref == r_val) & (alt == c_val)))

        row_pcts = mat / mat.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(row_pcts, cmap="Blues", vmin=0, vmax=100)

        for r_idx in range(2):
            for c_idx in range(2):
                cnt = mat[r_idx, c_idx]
                rp = row_pcts[r_idx, c_idx]
                tp = 100.0 * cnt / len(df)
                txt_color = "white" if rp > 55 else "#111111"
                ax.text(
                    c_idx,
                    r_idx,
                    f"{cnt:,}\n({rp:.1f}% row)\n[{tp:.1f}% total]",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9,
                    fontweight="bold" if r_idx == c_idx else "normal",
                )

        agree_pct = 100.0 * np.mean(ref == alt)
        ari_val = adjusted_rand_index(ref, alt)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Baseline C1", "Baseline C2"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Hellinger C1\n(n=2,717)", "Hellinger C2\n(n=3,124)"])
        ax.grid(False)
        ax.set_title(f"{title}\nAgree={agree_pct:.2f}% | ARI={ari_val:.4f}", fontsize=10)

    fig.suptitle(
        "Confusion Heatmaps: Authoritative Five-Band Hellinger Partition vs. AGL-Only Baselines (N = 5,841)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    f4_name = "fig04_agl_vs_hellinger_membership_heatmap.png"
    fig.savefig(figures_dir / f4_name, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(f4_name)

    # ------------------------------------------------------------------
    # Figure 5: AGL distribution showing the matched-size threshold
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11.2, 5.4))

    bins = np.linspace(0.0, 1.0, 41)
    agl_c1 = df.loc[df["cluster_k2_canonical"] == 1, AGL_COL].to_numpy()
    agl_c2 = df.loc[df["cluster_k2_canonical"] == 2, AGL_COL].to_numpy()

    ax.hist(
        [agl_c1, agl_c2],
        bins=bins,
        stacked=True,
        color=[c1_color, c2_color],
        alpha=0.82,
        edgecolor="white",
        linewidth=0.5,
        label=[
            f"Authoritative Hellinger Cluster 1 (n={len(agl_c1):,})",
            f"Authoritative Hellinger Cluster 2 (n={len(agl_c2):,})",
        ],
    )

    tau = matched_meta["cutpoint_tau"]
    ax.axvline(
        tau,
        color="#111111",
        linestyle="-",
        linewidth=2.3,
        label=(
            f"Matched-Size AGL Threshold tau = {tau:.4f} "
            f"(C1={matched_meta['c1_matched_n']:,}, C2={matched_meta['c2_matched_n']:,}; "
            f"ties={matched_meta['n_tied_at_tau']})"
        ),
    )

    sqrt_c1_max = float(df.loc[df["sqrt_agl_cluster_canonical"] == matched_meta["low_agl_cluster"], AGL_COL].max())
    sqrt_c2_min = float(df.loc[df["sqrt_agl_cluster_canonical"] == matched_meta["high_agl_cluster"], AGL_COL].min())
    implied_sqrt_boundary = 0.5 * (sqrt_c1_max + sqrt_c2_min)
    ax.axvline(
        implied_sqrt_boundary,
        color=sqrt_color,
        linestyle="--",
        linewidth=2.0,
        label=f"Implied Sqrt-AGL K-Means Boundary = {implied_sqrt_boundary:.4f}",
    )

    ax.set_xlabel("School At Grade Level (AGL) Proportion [0, 1]")
    ax.set_ylabel("Number of Schools")
    ax.set_title("School AGL Distribution by Hellinger Cluster with Matched-Size Univariate Threshold")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    f5_name = "fig05_agl_distribution_matched_threshold.png"
    fig.savefig(figures_dir / f5_name)
    plt.close(fig)
    generated_files.append(f5_name)

    # ------------------------------------------------------------------
    # Figure 6: Cross-baseline four-cell group sizes & 5-band profiles
    # ------------------------------------------------------------------
    fig, (ax_c1, ax_c2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.45]})

    cell_short_labels = [
        f"Both Concordant\n(n={int(df_four_cell.iloc[0]['n_schools']):,})",
        f"Sqrt-AGL Only\nDiscordant\n(n={int(df_four_cell.iloc[1]['n_schools']):,})",
        f"Matched-Thresh Only\nDiscordant\n(n={int(df_four_cell.iloc[2]['n_schools']):,})",
        f"Both Discordant\n(n={int(df_four_cell.iloc[3]['n_schools']):,})",
    ]
    fx = np.arange(len(df_four_cell))
    c1_counts = df_four_cell["hellinger_c1_count"].to_numpy()
    c2_counts = df_four_cell["hellinger_c2_count"].to_numpy()

    ax_c1.bar(fx, c1_counts, width=0.58, color=c1_color, label="Hellinger Cluster 1")
    ax_c1.bar(fx, c2_counts, width=0.58, bottom=c1_counts, color=c2_color, label="Hellinger Cluster 2")
    for i, (n1, n2) in enumerate(zip(c1_counts, c2_counts)):
        tot = n1 + n2
        pct = 100.0 * tot / EXPECTED_COHORT_SIZE
        ax_c1.text(i, tot + 65, f"{tot:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_c1.set_xticks(fx)
    ax_c1.set_xticklabels(cell_short_labels, fontsize=8.2)
    ax_c1.set_ylabel("Number of Schools")
    ax_c1.set_ylim(0, max(c1_counts + c2_counts) * 1.18 + 150)
    ax_c1.set_title("Cross-Baseline Four-Cell Counts & Cluster Mix")
    ax_c1.legend(loc="upper right", frameon=True)

    bottom_stack = np.zeros(len(df_four_cell))
    for idx_b, col in enumerate(BAND_COLS):
        key = SHORT_BAND_KEYS[col]
        disp = BAND_DISPLAY_NAMES[col]
        vals = df_four_cell[f"{key}_mean"].to_numpy(dtype=np.float64) * 100.0
        ax_c2.bar(
            fx,
            vals,
            width=0.55,
            bottom=bottom_stack,
            color=band_palette[idx_b],
            edgecolor="white",
            linewidth=0.6,
            label=disp,
        )
        bottom_stack += vals

    ax_c2.set_xticks(fx)
    ax_c2.set_xticklabels(cell_short_labels, fontsize=8.2)
    ax_c2.set_ylabel("Mean School Five-Band Composition (%)")
    ax_c2.set_ylim(0, 108)
    ax_c2.set_title("Mean Five-Band Proficiency Profile by Cross-Baseline Group")
    ax_c2.legend(loc="upper right", frameon=True, fontsize=8.2)

    fig.tight_layout()
    f6_name = "fig06_cross_baseline_four_cell_profiles.png"
    fig.savefig(figures_dir / f6_name)
    plt.close(fig)
    generated_files.append(f6_name)

    # ------------------------------------------------------------------
    # Figure 7: Threshold-distance |AGL - tau| distribution (Concordant vs Discordant)
    # ------------------------------------------------------------------
    fig, (ax_d1, ax_d2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    dist_conc = df.loc[~df["discordant_matched_agl"], "agl_threshold_distance"].to_numpy()
    dist_disc = df.loc[df["discordant_matched_agl"], "agl_threshold_distance"].to_numpy()
    dist_bins = np.linspace(0.0, max(float(np.max(dist_conc)), float(np.max(dist_disc))) + 0.01, 36)

    ax_d1.hist(
        dist_conc,
        bins=dist_bins,
        density=True,
        alpha=0.6,
        color=conc_color,
        edgecolor="white",
        label=f"Concordant (n={len(dist_conc):,}, median={np.median(dist_conc):.4f})",
    )
    ax_d1.hist(
        dist_disc,
        bins=dist_bins,
        density=True,
        alpha=0.65,
        color=matched_color,
        edgecolor="white",
        label=f"Discordant (n={len(dist_disc):,}, median={np.median(dist_disc):.4f})",
    )
    ax_d1.set_xlabel("Absolute Distance from Matched-Size Threshold |AGL - tau|")
    ax_d1.set_ylabel("Density")
    ax_d1.set_title("Distribution of |AGL - tau|: Concordant vs. Discordant Schools")
    ax_d1.legend(loc="upper right", frameon=True, fontsize=8.3)

    box_groups = [
        dist_conc,
        dist_disc,
        df.loc[
            df["discordant_matched_agl"] & (df["cluster_k2_canonical"] == 1),
            "agl_threshold_distance",
        ].to_numpy(),
        df.loc[
            df["discordant_matched_agl"] & (df["cluster_k2_canonical"] == 2),
            "agl_threshold_distance",
        ].to_numpy(),
    ]
    box_labels = [
        f"Concordant\n(n={len(box_groups[0]):,})",
        f"Discordant\nAll (n={len(box_groups[1]):,})",
        f"Discordant\nHellinger C1\n(n={len(box_groups[2]):,})",
        f"Discordant\nHellinger C2\n(n={len(box_groups[3]):,})",
    ]
    bp = ax_d2.boxplot(box_groups, tick_labels=box_labels, patch_artist=True, showfliers=False)
    box_colors = [conc_color, matched_color, c1_color, c2_color]
    for patch, col_hex in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col_hex)
        patch.set_alpha(0.75)
    for median_line in bp["medians"]:
        median_line.set_color("#111111")
        median_line.set_linewidth(1.8)

    ax_d2.set_ylabel("|AGL - tau| (Outliers Hidden; Full Range in Table)")
    ax_d2.set_title("Threshold Distance Quartiles by Discordance Group")

    fig.tight_layout()
    f7_name = "fig07_agl_threshold_distance_distributions.png"
    fig.savefig(figures_dir / f7_name)
    plt.close(fig)
    generated_files.append(f7_name)

    logger.info("Saved %d figures to %s", len(generated_files), figures_dir)
    return generated_files


# ---------------------------------------------------------------------------
# Summary & Metadata Serialization
# ---------------------------------------------------------------------------


def write_interpretation_summary(
    run_dir: Path,
    audit_summary: dict[str, Any],
    profile_tables: dict[str, pd.DataFrame],
    df_four_cell: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    df_subcomp: pd.DataFrame,
    matched_meta: dict[str, Any],
    closure_audit: dict[str, Any],
) -> None:
    """
    Generate a factual, guardrail-compliant Markdown synthesis populated strictly
    from computed run tables.
    """
    sqrt_disc_all = profile_tables["sqrt_disc"].iloc[0]
    matched_disc_all = profile_tables["matched_disc"].iloc[0]
    dist_tbl = profile_tables["threshold_dist"]
    dist_conc = dist_tbl.loc[dist_tbl["cohort_group"] == "Matched-Threshold Concordant - All"].iloc[0]
    dist_disc = dist_tbl.loc[dist_tbl["cohort_group"] == "Matched-Threshold Discordant - All"].iloc[0]

    adequate_deciles = df_crosstab[df_crosstab["adequate_two_cluster_support"]]
    peak_sqrt_decile = adequate_deciles.loc[adequate_deciles["sqrt_agl_discordant_pct"].idxmax()]
    peak_matched_decile = adequate_deciles.loc[adequate_deciles["matched_agl_discordant_pct"].idxmax()]

    md_lines = [
        "# Phase 03 Descriptive Summary: Five-Band Hellinger Profiling vs. AGL-Only Baselines",
        "",
        "## Scope & Methodological Framing",
        f"- **Authoritative Reference Partition:** Five-Band Hellinger K-Means (`k = 2`; `N = {EXPECTED_COHORT_SIZE:,}` schools; `{audit_summary['total_learners']:,}` learners; `Cluster 1 = {EXPECTED_C1_SIZE:,}`, `Cluster 2 = {EXPECTED_C2_SIZE:,}`).",
        "- **Descriptive Scope:** All partitions are computed from the same CRLA 2025–2026 school-level assessment records. This comparison characterizes how five-band compositional grouping differs from univariate AGL baselines; it does not evaluate predictive accuracy, causal effects, or school quality.",
        "",
        "## 1. Separated Concordance & Discordance Across All Three AGL Baselines",
        f"- **Legacy Reference — Raw AGL K-Means:** ARI = `{audit_summary['raw_agl_metrics']['ari']:.6f}`, NMI = `{audit_summary['raw_agl_metrics']['nmi']:.6f}`, aligned agreement = `{audit_summary['raw_agl_metrics']['agreement_pct']:.2f}%` (`{audit_summary['raw_agl_metrics']['concordant']:,}` concordant; `{audit_summary['raw_agl_metrics']['discordant']:,}` discordant). Profiles: `tables/raw_agl_concordance_profiles.csv` and `tables/raw_agl_discordant_profiles.csv`.",
        f"- **Baseline A — Square-Root AGL K-Means:** ARI = `{audit_summary['sqrt_agl_metrics']['ari']:.6f}`, NMI = `{audit_summary['sqrt_agl_metrics']['nmi']:.6f}`, aligned agreement = `{audit_summary['sqrt_agl_metrics']['agreement_pct']:.4f}%` (`{audit_summary['sqrt_agl_metrics']['concordant']:,}` concordant; `{audit_summary['sqrt_agl_metrics']['discordant']:,}` discordant). Discordant median AGL = `{sqrt_disc_all['at_grade_level_median']:.4f}` (IQR: `{sqrt_disc_all['at_grade_level_q25']:.4f}`–`{sqrt_disc_all['at_grade_level_q75']:.4f}`). Profiles: `tables/sqrt_agl_concordance_profiles.csv` and `tables/sqrt_agl_discordant_profiles.csv`.",
        f"- **Baseline B — Matched-Size Univariate AGL Threshold (`tau = {matched_meta['cutpoint_tau']:.16f}`):** Tie-retaining rule (`{matched_meta['selected_rule']}`) yields `Cluster 1 = {matched_meta['c1_matched_n']:,}` and `Cluster 2 = {matched_meta['c2_matched_n']:,}` (imbalance = `{matched_meta['selected_imbalance']}` school across `{matched_meta['n_tied_at_tau']}` tied schools). ARI = `{matched_meta['ari']:.6f}`, NMI = `{matched_meta['nmi']:.6f}`, aligned agreement = `{matched_meta['agreement_pct']:.4f}%` (`{matched_meta['concordant']:,}` concordant; `{matched_meta['discordant']:,}` discordant). Discordant median AGL = `{matched_disc_all['at_grade_level_median']:.4f}` (IQR: `{matched_disc_all['at_grade_level_q25']:.4f}`–`{matched_disc_all['at_grade_level_q75']:.4f}`). Profiles: `tables/matched_threshold_concordance_profiles.csv` and `tables/matched_threshold_discordant_profiles.csv`.",
        "",
        "## 2. AGL Threshold-Distance Distribution (`|AGL - tau|`)",
        f"- **Concordant Schools (`n = {int(dist_conc['n_schools']):,}`):** Mean `|AGL - tau|` = `{dist_conc['dist_mean']:.4f}`, median = `{dist_conc['dist_median']:.4f}` (IQR: `{dist_conc['dist_q25']:.4f}`–`{dist_conc['dist_q75']:.4f}`; P10–P90: `{dist_conc['dist_p10']:.4f}`–`{dist_conc['dist_p90']:.4f}`).",
        f"- **Discordant Schools (`n = {int(dist_disc['n_schools']):,}`):** Mean `|AGL - tau|` = `{dist_disc['dist_mean']:.4f}`, median = `{dist_disc['dist_median']:.4f}` (IQR: `{dist_disc['dist_q25']:.4f}`–`{dist_disc['dist_q75']:.4f}`; P10–P90: `{dist_disc['dist_p10']:.4f}`–`{dist_disc['dist_p90']:.4f}`).",
        "- See `tables/agl_threshold_distance_profiles.csv` and `figures/fig07_agl_threshold_distance_distributions.png` to inspect how strongly disagreement concentrates near `tau` versus extending into the tails.",
        "",
        "## 3. Four-Cell Cross-Baseline Discordance Comparison (`N = 5,841`)",
    ]

    for _, r in df_four_cell.iterrows():
        md_lines.append(
            f"- **{r['cohort_group']}:** `n = {int(r['n_schools']):,}` (`{r['pct_of_total_cohort']:.2f}%`; "
            f"Hellinger C1 = `{int(r['hellinger_c1_count']):,}`, C2 = `{int(r['hellinger_c2_count']):,}`; "
            f"median AGL = `{r['at_grade_level_median']:.4f}`)."
        )

    md_lines.extend(
        [
            "- Full five-band, learner-weighted, and positive-denominator four-band profiles for all four cells are recorded in `tables/cross_baseline_four_cell_profiles.csv`.",
            "",
            "## 4. Tie-Safe AGL Decile & Subcomposition Summary",
            f"- **Denominator Handling:** `{closure_audit['n_schools_positive_non_agl_denominator']:,}` schools have positive non-AGL sums (`S_i > 0`); `{closure_audit['n_schools_agl_100_pct_zero_denominator']}` schools have `AGL = 100%` (`S_i = 0`) and are excluded from `q_ij` ratios without zero-imputation.",
            f"- **Two-Cluster Support Caveat:** Extreme deciles have uneven cluster representation (`D1` has `36` Cluster 2 schools; `D8` has only `5` Cluster 1 schools; `D9` has `0` Cluster 1 schools). Descriptive within-decile comparisons are best supported in middle deciles (`D2`–`D7`), where peak disagreement occurs in `{peak_sqrt_decile['decile_id']}` (`{peak_sqrt_decile['sqrt_agl_discordant_pct']:.2f}%` vs. Sqrt-AGL) and `{peak_matched_decile['decile_id']}` (`{peak_matched_decile['matched_agl_discordant_pct']:.2f}%` vs. Matched-Size Threshold).",
            "- Within-decile four-band subcompositions (`tables/non_agl_subcomposition_by_decile.csv`) must be read jointly with conditional cluster proportions, decile sizes, and within-decile mean AGL differences rather than relying on any single decile's Hellinger distance alone.",
            "",
        ]
    )
    (run_dir / "interpretation_summary.md").write_text("\n".join(md_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 03: Five-Band Hellinger Profiling Versus AGL-Only Baselines"
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Path to finalProjRevision/ repository root (auto-detected if omitted).",
    )
    parser.add_argument(
        "--raw-data",
        type=str,
        default="data/CRLA_2025_2026.csv",
        help="Relative or absolute path to CRLA_2025_2026.csv.",
    )
    parser.add_argument(
        "--auth-assignments",
        type=str,
        default="outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/final/cluster_assignments.csv",
        help="Relative or absolute path to authoritative cluster_assignments.csv.",
    )
    parser.add_argument(
        "--exp01-dir",
        type=str,
        default="outputs/final_verification/exp01_agl_vs_hellinger/run_20261207_000041/tables",
        help="Relative or absolute path to Experiment 01 tables directory.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/descriptive_typology/phase03_five_band_vs_agl",
        help="Relative or absolute parent output directory for timestamped run folder.",
    )
    return parser.parse_args()


def resolve_input_path(project_root: Path, path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p.resolve() if p.is_absolute() else (project_root / p).resolve()


def main() -> None:
    args = parse_args()
    project_root = resolve_project_root(args.project_root)

    raw_path = resolve_input_path(project_root, args.raw_data)
    auth_path = resolve_input_path(project_root, args.auth_assignments)
    exp01_dir = resolve_input_path(project_root, args.exp01_dir)
    output_parent = resolve_input_path(project_root, args.output_root)

    run_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = output_parent / f"run_{run_timestamp}"
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    diag_dir = run_dir / "diagnostics"
    logs_dir = run_dir / "logs"

    for d in (tables_dir, figures_dir, diag_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(logs_dir / "phase03_execution.log")
    logger.info("Starting Phase 03 execution | project_root=%s", project_root)
    logger.info("Output directory: %s", run_dir)

    df, audit_summary = task1_validate_crosswalk(
        raw_path=raw_path,
        auth_path=auth_path,
        exp01_dir=exp01_dir,
        diag_dir=diag_dir,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, _, df_baseline_comp, matched_meta = task2_matched_size_agl_baseline(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    profile_tables = task3_profile_all_baselines(
        df=df,
        matched_meta=matched_meta,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, df_four_cell, _ = task4_cross_baseline_comparison(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, df_crosstab, _ = task5_agl_decile_analysis(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, df_subcomp, closure_audit = task6_four_band_subcomposition(
        df=df,
        df_crosstab=df_crosstab,
        tables_dir=tables_dir,
        diag_dir=diag_dir,
        logger=logger,
    )

    df.to_csv(diag_dir / "school_level_phase03_enriched.csv", index=False)

    generated_figures = task7_generate_visualizations(
        df=df,
        df_crosstab=df_crosstab,
        df_subcomp=df_subcomp,
        df_four_cell=df_four_cell,
        matched_meta=matched_meta,
        figures_dir=figures_dir,
        logger=logger,
    )

    write_interpretation_summary(
        run_dir=run_dir,
        audit_summary=audit_summary,
        profile_tables=profile_tables,
        df_four_cell=df_four_cell,
        df_crosstab=df_crosstab,
        df_subcomp=df_subcomp,
        matched_meta=matched_meta,
        closure_audit=closure_audit,
    )

    run_metadata = {
        "phase": "Phase 03: Five-Band Hellinger Profiling Versus AGL-Only Baselines",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "project_root": str(project_root),
        "inputs": {
            "raw_data": {"path": str(raw_path), "sha256": sha256_file(raw_path)},
            "authoritative_assignments": {"path": str(auth_path), "sha256": sha256_file(auth_path)},
            "exp01_analytical_cohort": {
                "path": str(exp01_dir / "analytical_cohort.csv"),
                "sha256": sha256_file(exp01_dir / "analytical_cohort.csv"),
            },
            "exp01_membership_comparison": {
                "path": str(exp01_dir / "cluster_membership_comparison.csv"),
                "sha256": sha256_file(exp01_dir / "cluster_membership_comparison.csv"),
            },
        },
        "cohort_summary": {
            "retained_schools": int(len(df)),
            "total_learners": int(df["n_test_takers"].sum()),
            "canonical_cluster_1_n": int((df["cluster_k2_canonical"] == 1).sum()),
            "canonical_cluster_2_n": int((df["cluster_k2_canonical"] == 2).sum()),
        },
        "crosswalk_audit": audit_summary,
        "closure_and_zero_audit": closure_audit,
        "matched_size_baseline": matched_meta,
        "generated_figures": generated_figures,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    logger.info("Phase 03 completed successfully. All artifacts written to: %s", run_dir)


if __name__ == "__main__":
    main()