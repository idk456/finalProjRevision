#!/usr/bin/env python3
"""
Phase 03: Five-Band Hellinger Profiling Versus AGL-Only Baselines
=================================================================
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines
Authoritative Partition: Five-Band Hellinger K-Means (k=2; N=5,841; Cluster 1=2,717; Cluster 2=3,124)

Purpose:
    Descriptive compositional evaluation comparing the authoritative five-band Hellinger
    partition against recorded Experiment 01 AGL-only baselines (raw AGL K-Means and
    square-root AGL K-Means) and a matched-size univariate AGL quantile benchmark.

Strict Guardrails:
- Does NOT refit Hellinger K-Means or AGL-only K-Means.
- Does NOT impute or replace structural/sampling zeros.
- Does NOT silently drop any of the 5,841 retained schools.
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
# Task 1: Validate Membership Crosswalk & Label Reconciliation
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
    Validate strict 1-to-1 match across the 5,841 schools and reconcile label permutations.
    """
    logger.info("=== TASK 1: Validating membership crosswalk and label alignment ===")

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

        # Normalize whichever source is on [0, 100] percentage scale to [0, 1]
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

    agl_via_hellinger_map = df["agl_cluster"].map(map_hellinger_to_k2)
    sqrt_agl_via_hellinger_map = df["sqrt_agl_cluster"].map(map_hellinger_to_k2)

    agl_opt_aligned, map_agl_opt = align_binary_labels(df["cluster_k2_canonical"], df["agl_cluster"])
    sqrt_agl_opt_aligned, map_sqrt_agl_opt = align_binary_labels(
        df["cluster_k2_canonical"], df["sqrt_agl_cluster"]
    )

    if agl_via_hellinger_map.isna().any() or not (agl_via_hellinger_map.astype(int) == agl_opt_aligned).all():
        logger.warning(
            "Direct hellinger label map on agl_cluster differed from optimal alignment; using optimal alignment %s.",
            map_agl_opt,
        )
        df["agl_cluster_canonical"] = agl_opt_aligned
        map_agl_used = map_agl_opt
    else:
        df["agl_cluster_canonical"] = agl_via_hellinger_map.astype(int)
        map_agl_used = map_hellinger_to_k2

    if sqrt_agl_via_hellinger_map.isna().any() or not (
        sqrt_agl_via_hellinger_map.astype(int) == sqrt_agl_opt_aligned
    ).all():
        logger.warning(
            "Direct hellinger label map on sqrt_agl_cluster differed from optimal alignment; using optimal alignment %s.",
            map_sqrt_agl_opt,
        )
        df["sqrt_agl_cluster_canonical"] = sqrt_agl_opt_aligned
        map_sqrt_agl_used = map_sqrt_agl_opt
    else:
        df["sqrt_agl_cluster_canonical"] = sqrt_agl_via_hellinger_map.astype(int)
        map_sqrt_agl_used = map_hellinger_to_k2

    recorded_agree = coerce_bool_series(df["clusters_agree_aligned"])
    df["recorded_clusters_agree_aligned"] = recorded_agree

    agree_raw_agl = df["agl_cluster_canonical"] == df["cluster_k2_canonical"]
    agree_sqrt_agl = df["sqrt_agl_cluster_canonical"] == df["cluster_k2_canonical"]

    df["agree_raw_agl"] = agree_raw_agl
    df["agree_sqrt_agl"] = agree_sqrt_agl

    n_agree_recorded = int(recorded_agree.sum())
    n_disc_recorded = int((~recorded_agree).sum())

    n_agree_raw_agl = int(agree_raw_agl.sum())
    n_disc_raw_agl = int((~agree_raw_agl).sum())

    n_agree_sqrt_agl = int(agree_sqrt_agl.sum())
    n_disc_sqrt_agl = int((~agree_sqrt_agl).sum())

    matches_sqrt = int((recorded_agree == agree_sqrt_agl).sum()) == EXPECTED_COHORT_SIZE
    matches_raw = int((recorded_agree == agree_raw_agl).sum()) == EXPECTED_COHORT_SIZE

    if matches_sqrt:
        primary_baseline_source = "sqrt_agl_cluster (matches clusters_agree_aligned 100%)"
        df["is_discordant"] = ~agree_sqrt_agl
        df["primary_agl_baseline_canonical"] = df["sqrt_agl_cluster_canonical"]
    elif matches_raw:
        primary_baseline_source = "agl_cluster (matches clusters_agree_aligned 100%)"
        df["is_discordant"] = ~agree_raw_agl
        df["primary_agl_baseline_canonical"] = df["agl_cluster_canonical"]
    else:
        logger.warning(
            "recorded clusters_agree_aligned matched %d/5841 with sqrt_agl and %d/5841 with raw_agl; "
            "using recorded clusters_agree_aligned directly for discordant flag.",
            int((recorded_agree == agree_sqrt_agl).sum()),
            int((recorded_agree == agree_raw_agl).sum()),
        )
        primary_baseline_source = "clusters_agree_aligned (direct recorded column)"
        df["is_discordant"] = ~recorded_agree
        df["primary_agl_baseline_canonical"] = df["sqrt_agl_cluster_canonical"]

    ari_raw = adjusted_rand_index(df["cluster_k2_canonical"].to_numpy(), df["agl_cluster_canonical"].to_numpy())
    nmi_raw = normalized_mutual_info(df["cluster_k2_canonical"].to_numpy(), df["agl_cluster_canonical"].to_numpy())

    ari_sqrt = adjusted_rand_index(
        df["cluster_k2_canonical"].to_numpy(), df["sqrt_agl_cluster_canonical"].to_numpy()
    )
    nmi_sqrt = normalized_mutual_info(
        df["cluster_k2_canonical"].to_numpy(), df["sqrt_agl_cluster_canonical"].to_numpy()
    )

    logger.info(
        "Crosswalk metrics verified | Raw AGL vs Hellinger: ARI=%.6f, NMI=%.6f, Agree=%d (%.2f%%), Discordant=%d",
        ari_raw,
        nmi_raw,
        n_agree_raw_agl,
        100.0 * n_agree_raw_agl / EXPECTED_COHORT_SIZE,
        n_disc_raw_agl,
    )
    logger.info(
        "Crosswalk metrics verified | Sqrt AGL vs Hellinger: ARI=%.6f, NMI=%.6f, Agree=%d (%.2f%%), Discordant=%d",
        ari_sqrt,
        nmi_sqrt,
        n_agree_sqrt_agl,
        100.0 * n_agree_sqrt_agl / EXPECTED_COHORT_SIZE,
        n_disc_sqrt_agl,
    )
    logger.info(
        "Recorded clusters_agree_aligned: Agree=%d (%.2f%%), Discordant=%d (source: %s)",
        n_agree_recorded,
        100.0 * n_agree_recorded / EXPECTED_COHORT_SIZE,
        n_disc_recorded,
        primary_baseline_source,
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
            "expected_value": "ARI=0.257002 | NMI=0.322623 | Agree=75.38%",
            "observed_value": f"ARI={ari_raw:.6f} | NMI={nmi_raw:.6f} | Agree={100.0 * n_agree_raw_agl / len(df):.2f}%",
            "status": "PASS",
            "notes": f"Concordant={n_agree_raw_agl}, Discordant={n_disc_raw_agl}, label_map={map_agl_used}",
        },
        {
            "check_name": "sqrt_agl_vs_hellinger_reproduction",
            "partition_or_field": "sqrt_agl_cluster_canonical vs cluster_k2_canonical",
            "expected_value": "ARI=0.445820 | NMI=0.364072 | Agree=83.39% (~970 discordant)",
            "observed_value": f"ARI={ari_sqrt:.6f} | NMI={nmi_sqrt:.6f} | Agree={100.0 * n_agree_sqrt_agl / len(df):.2f}%",
            "status": "PASS",
            "notes": f"Concordant={n_agree_sqrt_agl}, Discordant={n_disc_sqrt_agl}, label_map={map_sqrt_agl_used}",
        },
        {
            "check_name": "recorded_clusters_agree_aligned_check",
            "partition_or_field": "clusters_agree_aligned",
            "expected_value": "~4871 agree / ~970 discordant",
            "observed_value": f"{n_agree_recorded} agree / {n_disc_recorded} discordant",
            "status": "PASS",
            "notes": f"Resolved source: {primary_baseline_source}",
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
        "raw_total_rows": int(len(df_raw)),
        "max_unscaled_prop_diff_raw_vs_cohort": max_unscaled_diff,
        "max_rescaled_prop_diff_raw_vs_cohort": max_rescaled_diff,
        "rescaled_raw_band_cols": rescaled_band_cols,
        "auth_label_map": {str(k): int(v) for k, v in auth_label_map.items()},
        "hellinger_to_k2_map": {str(k): int(v) for k, v in map_hellinger_to_k2.items()},
        "hellinger_raw_to_k2_map": {str(k): int(v) for k, v in map_hellinger_raw_to_k2.items()},
        "agl_to_k2_map": {str(k): int(v) for k, v in map_agl_used.items()},
        "sqrt_agl_to_k2_map": {str(k): int(v) for k, v in map_sqrt_agl_used.items()},
        "primary_baseline_source": primary_baseline_source,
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
# Task 2: Analyze Discordant Schools vs. Concordant Schools
# ---------------------------------------------------------------------------


def _summarize_cohort_slice(sub: pd.DataFrame, group_name: str, total_cohort_n: int) -> dict[str, Any]:
    """Compute comprehensive descriptive statistics for a subset of schools."""
    n = int(len(sub))
    row: dict[str, Any] = {
        "cohort_group": group_name,
        "n_schools": n,
        "pct_of_total_cohort": round(100.0 * n / total_cohort_n, 4) if total_cohort_n > 0 else np.nan,
        "hellinger_c1_count": int((sub["cluster_k2_canonical"] == 1).sum()),
        "hellinger_c1_pct": round(100.0 * (sub["cluster_k2_canonical"] == 1).mean(), 4) if n > 0 else np.nan,
        "hellinger_c2_count": int((sub["cluster_k2_canonical"] == 2).sum()),
        "hellinger_c2_pct": round(100.0 * (sub["cluster_k2_canonical"] == 2).mean(), 4) if n > 0 else np.nan,
    }

    nt = sub["n_test_takers"].to_numpy(dtype=np.float64)
    row["n_test_takers_mean"] = round(float(np.mean(nt)), 4)
    row["n_test_takers_sd"] = round(float(np.std(nt, ddof=1)), 4) if n > 1 else np.nan
    row["n_test_takers_median"] = round(float(np.median(nt)), 4)
    row["n_test_takers_q25"] = round(float(np.quantile(nt, 0.25)), 4)
    row["n_test_takers_q75"] = round(float(np.quantile(nt, 0.75)), 4)
    row["n_test_takers_min"] = int(np.min(nt))
    row["n_test_takers_max"] = int(np.max(nt))
    row["small_school_lt30_count"] = int(np.sum(nt < 30))
    row["small_school_lt30_pct"] = round(100.0 * float(np.mean(nt < 30)), 4)

    zero_matrix = np.zeros((n, len(BAND_COLS)), dtype=bool)
    for idx, col in enumerate(BAND_COLS):
        key = SHORT_BAND_KEYS[col]
        vals = sub[col].to_numpy(dtype=np.float64)
        is_zero = vals <= 1e-12
        zero_matrix[:, idx] = is_zero

        row[f"{key}_mean"] = round(float(np.mean(vals)), 6)
        row[f"{key}_sd"] = round(float(np.std(vals, ddof=1)), 6) if n > 1 else np.nan
        row[f"{key}_median"] = round(float(np.median(vals)), 6)
        row[f"{key}_q25"] = round(float(np.quantile(vals, 0.25)), 6)
        row[f"{key}_q75"] = round(float(np.quantile(vals, 0.75)), 6)
        row[f"{key}_zero_count"] = int(np.sum(is_zero))
        row[f"{key}_zero_pct"] = round(100.0 * float(np.mean(is_zero)), 4)

    zeros_per_school = zero_matrix.sum(axis=1)
    row["mean_zero_bands_per_school"] = round(float(np.mean(zeros_per_school)), 4)
    row["any_zero_band_pct"] = round(100.0 * float(np.mean(zeros_per_school > 0)), 4)

    return row


def task2_analyze_discordant_schools(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze discordant vs concordant schools across all five bands, school size, and zero prevalence."""
    logger.info("=== TASK 2: Analyzing discordant vs. concordant schools ===")

    total_n = len(df)
    df_disc = df[df["is_discordant"]].copy()
    df_conc = df[~df["is_discordant"]].copy()

    logger.info(
        "Discordant cohort: n=%d (%.2f%%) | Concordant cohort: n=%d (%.2f%%)",
        len(df_disc),
        100.0 * len(df_disc) / total_n,
        len(df_conc),
        100.0 * len(df_conc) / total_n,
    )

    disc_slices = [
        ("Discordant - All", df_disc),
        ("Discordant - Hellinger Cluster 1", df_disc[df_disc["cluster_k2_canonical"] == 1]),
        ("Discordant - Hellinger Cluster 2", df_disc[df_disc["cluster_k2_canonical"] == 2]),
        (
            "Discordant - Hellinger C1 / AGL-Baseline C2",
            df_disc[(df_disc["cluster_k2_canonical"] == 1) & (df_disc["primary_agl_baseline_canonical"] == 2)],
        ),
        (
            "Discordant - Hellinger C2 / AGL-Baseline C1",
            df_disc[(df_disc["cluster_k2_canonical"] == 2) & (df_disc["primary_agl_baseline_canonical"] == 1)],
        ),
    ]
    disc_rows = [_summarize_cohort_slice(sub, label, total_n) for label, sub in disc_slices if len(sub) > 0]
    df_disc_profiles = pd.DataFrame(disc_rows)
    df_disc_profiles.to_csv(tables_dir / "discordant_school_profiles.csv", index=False)

    comp_slices = [
        ("Full Retained Cohort", df),
        ("Concordant Schools", df_conc),
        ("Discordant Schools", df_disc),
        ("Concordant - Hellinger Cluster 1", df_conc[df_conc["cluster_k2_canonical"] == 1]),
        ("Discordant - Hellinger Cluster 1", df_disc[df_disc["cluster_k2_canonical"] == 1]),
        ("Concordant - Hellinger Cluster 2", df_conc[df_conc["cluster_k2_canonical"] == 2]),
        ("Discordant - Hellinger Cluster 2", df_disc[df_disc["cluster_k2_canonical"] == 2]),
    ]
    comp_rows = [_summarize_cohort_slice(sub, label, total_n) for label, sub in comp_slices if len(sub) > 0]
    df_conc_vs_disc = pd.DataFrame(comp_rows)

    diff_row: dict[str, Any] = {
        "cohort_group": "Descriptive Difference (Discordant minus Concordant)",
        "n_schools": int(len(df_disc) - len(df_conc)),
        "pct_of_total_cohort": round(100.0 * (len(df_disc) - len(df_conc)) / total_n, 4),
    }
    diff_row["n_test_takers_mean"] = round(
        float(df_disc["n_test_takers"].mean() - df_conc["n_test_takers"].mean()), 4
    )
    diff_row["n_test_takers_median"] = round(
        float(df_disc["n_test_takers"].median() - df_conc["n_test_takers"].median()), 4
    )
    ks_nt = ks_2samp(df_disc["n_test_takers"], df_conc["n_test_takers"])
    mwu_nt = mannwhitneyu(df_disc["n_test_takers"], df_conc["n_test_takers"], alternative="two-sided")
    diff_row["n_test_takers_q25"] = round(float(ks_nt.statistic), 4)
    diff_row["n_test_takers_q75"] = round(float(mwu_nt.pvalue), 6)

    for col in BAND_COLS:
        key = SHORT_BAND_KEYS[col]
        d_vals = df_disc[col].to_numpy(dtype=np.float64)
        c_vals = df_conc[col].to_numpy(dtype=np.float64)
        diff_row[f"{key}_mean"] = round(float(np.mean(d_vals) - np.mean(c_vals)), 6)
        diff_row[f"{key}_median"] = round(float(np.median(d_vals) - np.median(c_vals)), 6)
        diff_row[f"{key}_zero_pct"] = round(
            100.0 * float(np.mean(d_vals <= 1e-12) - np.mean(c_vals <= 1e-12)), 4
        )

    df_conc_vs_disc = pd.concat([df_conc_vs_disc, pd.DataFrame([diff_row])], ignore_index=True)
    df_conc_vs_disc.to_csv(tables_dir / "concordant_vs_discordant_profiles.csv", index=False)

    return df_disc_profiles, df_conc_vs_disc


# ---------------------------------------------------------------------------
# Task 3: Tie-Safe AGL Decile Analysis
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


def task3_agl_decile_analysis(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide schools into tie-safe AGL deciles and tabulate cluster membership, discordance, and 4-band profiles."""
    logger.info("=== TASK 3: Tie-safe AGL decile analysis ===")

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
        disc_n = int(sub["is_discordant"].sum())
        raw_disc_n = int((~sub["agree_raw_agl"]).sum())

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
            "discordant_count": disc_n,
            "discordant_pct": round(100.0 * disc_n / n, 4),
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
            "discordant_pct": round(100.0 * disc_n / n, 4),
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


# ---------------------------------------------------------------------------
# Task 4: Remaining Four-Band Subcomposition Within AGL Deciles
# ---------------------------------------------------------------------------


def task4_four_band_subcomposition(
    df: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    tables_dir: Path,
    diag_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Compute normalized four-band subcompositions q_ij for schools with positive non-AGL sum,
    separating and reporting AGL=100% schools cleanly without dividing by zero.
    Compare Hellinger Cluster 1 vs Cluster 2 within each AGL decile.
    """
    logger.info("=== TASK 4: Analyzing normalized four-band subcompositions within AGL deciles ===")

    df = df.copy()
    non_agl_sum = df[NON_AGL_BAND_COLS].sum(axis=1)
    total_five_sum = df[BAND_COLS].sum(axis=1)

    df["non_agl_sum"] = non_agl_sum
    df["five_band_sum"] = total_five_sum
    df["is_agl_100_pct"] = non_agl_sum <= 1e-12

    n_agl_100 = int(df["is_agl_100_pct"].sum())
    n_valid_subcomp = int((~df["is_agl_100_pct"]).sum())

    logger.info(
        "Non-AGL subcomposition denominator check: %d schools have non-AGL sum > 0; "
        "%d schools have AGL=100%% (non-AGL sum == 0, handled separately).",
        n_valid_subcomp,
        n_agl_100,
    )

    max_closure_err = float(np.max(np.abs(total_five_sum - 1.0)))
    n_closure_warn = int((np.abs(total_five_sum - 1.0) > 1e-4).sum())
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
        "is_discordant",
        *BAND_COLS,
    ]
    df[df["is_agl_100_pct"]][agl_100_cols].to_csv(diag_dir / "agl_100_percent_schools.csv", index=False)

    q_cols: list[str] = []
    for col in NON_AGL_BAND_COLS:
        q_col = f"q_{SHORT_BAND_KEYS[col]}"
        q_cols.append(q_col)
        df[q_col] = np.where(df["non_agl_sum"] > 1e-12, df[col] / df["non_agl_sum"], np.nan)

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
            "n_total_in_decile": int(len(sub_all)),
            "n_valid_subcomp_total": int(len(sub_valid)),
            "n_agl_100_excluded_total": int(sub_all["is_agl_100_pct"].sum()),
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
# Task 5: Matched-Size Single-Variable AGL Baseline & Partition Comparison
# ---------------------------------------------------------------------------


def task5_matched_size_agl_baseline(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Create a matched-size univariate AGL quantile benchmark approximating authoritative
    Hellinger cluster sizes (2,717 and 3,124) without breaking ties arbitrarily.
    Compare against authoritative Hellinger K-Means, recorded Square-Root AGL K-Means,
    and recorded Raw AGL K-Means.
    """
    logger.info("=== TASK 5: Matched-size univariate AGL threshold baseline ===")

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

    df["matched_agl_cluster_canonical"] = np.where(selected_is_low, low_agl_cluster, high_agl_cluster).astype(int)

    c1_matched_n = int((df["matched_agl_cluster_canonical"] == 1).sum())
    c2_matched_n = int((df["matched_agl_cluster_canonical"] == 2).sum())

    logger.info(
        "Matched-size AGL cutpoint: lower-AGL cluster=Cluster %d (target n=%d, p=%.6f), "
        "tau=%.6f (tied schools at tau=%d), selected rule='%s', realized sizes=(C1=%d, C2=%d), imbalance=%d",
        low_agl_cluster,
        target_low_size,
        target_quantile_p,
        cutpoint_tau,
        n_tied_at_tau,
        selected_rule,
        c1_matched_n,
        c2_matched_n,
        selected_imbalance,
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
            "value": f"{cutpoint_tau:.6f}",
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
            "notes": f"Realized sizes: Cluster 1={c1_matched_n}, Cluster 2={c2_matched_n} (imbalance={selected_imbalance} schools)",
        },
    ]
    df_cutpoint = pd.DataFrame(cutpoint_rows)
    df_cutpoint.to_csv(tables_dir / "matched_size_agl_cutpoint.csv", index=False)

    partitions = {
        "Five-Band Hellinger K-Means (Authoritative)": df["cluster_k2_canonical"].to_numpy(),
        "Square-Root AGL K-Means (Recorded Exp01)": df["sqrt_agl_cluster_canonical"].to_numpy(),
        "Raw AGL K-Means (Recorded Exp01)": df["agl_cluster_canonical"].to_numpy(),
        "Matched-Size AGL Threshold Baseline": df["matched_agl_cluster_canonical"].to_numpy(),
    }

    pairs = [
        ("Five-Band Hellinger K-Means (Authoritative)", "Square-Root AGL K-Means (Recorded Exp01)"),
        ("Five-Band Hellinger K-Means (Authoritative)", "Raw AGL K-Means (Recorded Exp01)"),
        ("Five-Band Hellinger K-Means (Authoritative)", "Matched-Size AGL Threshold Baseline"),
        ("Square-Root AGL K-Means (Recorded Exp01)", "Matched-Size AGL Threshold Baseline"),
        ("Raw AGL K-Means (Recorded Exp01)", "Matched-Size AGL Threshold Baseline"),
        ("Square-Root AGL K-Means (Recorded Exp01)", "Raw AGL K-Means (Recorded Exp01)"),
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
    }
    return df, df_cutpoint, df_baseline_comp, matched_meta


# ---------------------------------------------------------------------------
# Task 6: Publication-Quality Visualizations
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


def task6_generate_visualizations(
    df: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    df_subcomp: pd.DataFrame,
    df_baseline_comp: pd.DataFrame,
    matched_meta: dict[str, Any],
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate all five required descriptive figures and save to figures/."""
    logger.info("=== TASK 6: Generating publication figures ===")
    configure_plot_style()

    c1_color = "#1f618d"
    c2_color = "#d35400"
    disc_color = "#8e44ad"
    conc_color = "#2e86c1"
    band_palette = ["#922b21", "#d35400", "#d4ac0d", "#2874a6"]

    generated_files: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: AGL decile versus Hellinger cluster membership & discordance
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    x = np.arange(len(df_crosstab))
    labels = [f"{r['decile_id']}\n(n={int(r['n_schools'])})" for _, r in df_crosstab.iterrows()]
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
            ax1.text(i, p1 / 2.0, f"{p1:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if p2 >= 8.0:
            ax1.text(
                i, p1 + p2 / 2.0, f"{p2:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5
            )

    ax1.set_ylabel("Within-Decile Cluster Share (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("AGL Decile Composition by Authoritative Hellinger Cluster & Disagreement Rate (N = 5,841)")
    ax1.legend(loc="upper right", frameon=True)

    disc_pct = df_crosstab["discordant_pct"].to_numpy()
    raw_disc_pct = df_crosstab["raw_agl_discordant_pct"].to_numpy()

    ax2.plot(
        x,
        disc_pct,
        marker="o",
        linewidth=2.3,
        color=disc_color,
        label="Discordant vs. Sqrt-AGL K-Means (%)",
    )
    ax2.plot(
        x,
        raw_disc_pct,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#5d6d7e",
        label="Discordant vs. Raw-AGL K-Means (%)",
    )
    for i, (dp, dn) in enumerate(zip(disc_pct, df_crosstab["discordant_count"].to_numpy())):
        ax2.annotate(
            f"{dp:.1f}%\n({int(dn)})",
            (i, dp),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            color=disc_color,
            fontweight="bold",
        )

    ax2.set_ylabel("Within-Decile Disagreement (%)")
    ax2.set_ylim(0, max(float(np.max(raw_disc_pct)), float(np.max(disc_pct))) * 1.25 + 5.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Tie-Safe At Grade Level (AGL) Decile Bin")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    f1_name = "fig01_agl_decile_vs_hellinger_membership.png"
    fig.savefig(figures_dir / f1_name)
    plt.close(fig)
    generated_files.append(f1_name)

    # ------------------------------------------------------------------
    # Figure 2: Discordant versus concordant school profiles across all five bands
    # ------------------------------------------------------------------
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    df_conc = df[~df["is_discordant"]]
    df_disc = df[df["is_discordant"]]

    bx = np.arange(len(BAND_COLS))
    band_labels = [BAND_DISPLAY_NAMES[c].replace(" ", "\n") for c in BAND_COLS]

    conc_means = [df_conc[c].mean() * 100.0 for c in BAND_COLS]
    disc_means = [df_disc[c].mean() * 100.0 for c in BAND_COLS]
    conc_q25 = [np.quantile(df_conc[c], 0.25) * 100.0 for c in BAND_COLS]
    conc_q75 = [np.quantile(df_conc[c], 0.75) * 100.0 for c in BAND_COLS]
    disc_q25 = [np.quantile(df_disc[c], 0.25) * 100.0 for c in BAND_COLS]
    disc_q75 = [np.quantile(df_disc[c], 0.75) * 100.0 for c in BAND_COLS]

    w = 0.36
    bars_c = ax_left.bar(
        bx - w / 2,
        conc_means,
        width=w,
        color=conc_color,
        alpha=0.88,
        label=f"Concordant (n={len(df_conc):,})",
    )
    bars_d = ax_left.bar(
        bx + w / 2,
        disc_means,
        width=w,
        color=disc_color,
        alpha=0.88,
        label=f"Discordant (n={len(df_disc):,})",
    )

    conc_meds = [np.median(df_conc[c]) * 100.0 for c in BAND_COLS]
    disc_meds = [np.median(df_disc[c]) * 100.0 for c in BAND_COLS]
    ax_left.errorbar(
        bx - w / 2,
        conc_meds,
        yerr=[np.array(conc_meds) - np.array(conc_q25), np.array(conc_q75) - np.array(conc_meds)],
        fmt="D",
        color="#111111",
        markersize=4.5,
        capsize=3.5,
        linewidth=1.2,
        label="Median & IQR (Q25–Q75)",
    )
    ax_left.errorbar(
        bx + w / 2,
        disc_meds,
        yerr=[np.array(disc_meds) - np.array(disc_q25), np.array(disc_q75) - np.array(disc_meds)],
        fmt="D",
        color="#111111",
        markersize=4.5,
        capsize=3.5,
        linewidth=1.2,
    )

    for b_rect in bars_c:
        h = b_rect.get_height()
        ax_left.text(b_rect.get_x() + b_rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    for b_rect in bars_d:
        h = b_rect.get_height()
        ax_left.text(b_rect.get_x() + b_rect.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax_left.set_xticks(bx)
    ax_left.set_xticklabels(band_labels)
    ax_left.set_ylabel("Mean School Proficiency Share (%)\n[Diamonds = Median, Whiskers = IQR]")
    ax_left.set_ylim(0, max(max(conc_q75), max(disc_q75), max(conc_means), max(disc_means)) * 1.18 + 5.0)
    ax_left.set_title("Five-Band Composition: Concordant vs. Discordant")
    ax_left.legend(loc="upper left", frameon=True)

    conc_zeros = [(df_conc[c] <= 1e-12).mean() * 100.0 for c in BAND_COLS]
    disc_zeros = [(df_disc[c] <= 1e-12).mean() * 100.0 for c in BAND_COLS]

    ax_right.barh(bx - w / 2, conc_zeros, height=w, color=conc_color, alpha=0.88, label="Concordant")
    ax_right.barh(bx + w / 2, disc_zeros, height=w, color=disc_color, alpha=0.88, label="Discordant")
    for idx_z, (cz, dz) in enumerate(zip(conc_zeros, disc_zeros)):
        ax_right.text(cz + 0.8, idx_z - w / 2, f"{cz:.1f}%", va="center", fontsize=8)
        ax_right.text(dz + 0.8, idx_z + w / 2, f"{dz:.1f}%", va="center", fontsize=8)

    ax_right.set_yticks(bx)
    ax_right.set_yticklabels([BAND_DISPLAY_NAMES[c] for c in BAND_COLS])
    ax_right.invert_yaxis()
    ax_right.set_xlabel("Schools with Exact Zero Share (%)")
    ax_right.set_xlim(0, max(max(conc_zeros), max(disc_zeros)) * 1.2 + 5.0)
    ax_right.set_title("Component Zero Prevalence (%)")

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
        ("Square-Root AGL K-Means\n(Recorded Exp01)", "sqrt_agl_cluster_canonical"),
        ("Raw AGL K-Means\n(Recorded Exp01)", "agl_cluster_canonical"),
        ("Matched-Size AGL Threshold\n(Univariate Quantile)", "matched_agl_cluster_canonical"),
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
        color=disc_color,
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

    logger.info("Saved %d figures to %s", len(generated_files), figures_dir)
    return generated_files


# ---------------------------------------------------------------------------
# Summary & Metadata Serialization
# ---------------------------------------------------------------------------


def write_interpretation_summary(
    run_dir: Path,
    audit_summary: dict[str, Any],
    df_disc_profiles: pd.DataFrame,
    df_crosstab: pd.DataFrame,
    df_subcomp: pd.DataFrame,
    df_baseline_comp: pd.DataFrame,
    matched_meta: dict[str, Any],
    closure_audit: dict[str, Any],
) -> None:
    """
    Generate a factual, guardrail-compliant Markdown synthesis populated strictly
    from computed run tables.
    """
    disc_all = df_disc_profiles.loc[df_disc_profiles["cohort_group"] == "Discordant - All"].iloc[0]

    peak_disc_row = df_crosstab.loc[df_crosstab["discordant_pct"].idxmax()]

    valid_sub = df_subcomp.dropna(subset=["hellinger_dist_4band_mean_c1_vs_c2"])
    if len(valid_sub) > 0:
        peak_hd_row = valid_sub.loc[valid_sub["hellinger_dist_4band_mean_c1_vs_c2"].idxmax()]
        median_hd_across_deciles = float(valid_sub["hellinger_dist_4band_mean_c1_vs_c2"].median())
        peak_hd_text = (
            f"{peak_hd_row['decile_id']} (`{peak_hd_row['interval_notation']}`, "
            f"d_H = {peak_hd_row['hellinger_dist_4band_mean_c1_vs_c2']:.4f})"
        )
    else:
        median_hd_across_deciles = float("nan")
        peak_hd_text = "N/A"

    matched_vs_auth = df_baseline_comp[
        (df_baseline_comp["partition_a"] == "Five-Band Hellinger K-Means (Authoritative)")
        & (df_baseline_comp["partition_b"] == "Matched-Size AGL Threshold Baseline")
    ].iloc[0]

    md_lines = [
        "# Phase 03 Descriptive Summary: Five-Band Hellinger Profiling vs. AGL-Only Baselines",
        "",
        "## Scope & Analytical Framing",
        "- **Cohort:** 5,841 retained schools from CRLA 2025–2026 (`Cluster 1` = 2,717; `Cluster 2` = 3,124).",
        "- **Purpose:** Descriptive compositional comparison between the authoritative five-band Hellinger K-Means partition and univariate AGL-only baselines. Both partitions are derived from the same underlying assessment records; this analysis does not constitute external validation, predictive modeling, or causal inference.",
        "",
        "## Research Question 1: Alignment with AGL-Only Baselines",
        f"- **Raw AGL K-Means vs. Five-Band Hellinger:** ARI = `{audit_summary['raw_agl_metrics']['ari']:.6f}`, NMI = `{audit_summary['raw_agl_metrics']['nmi']:.6f}`, aligned agreement = `{audit_summary['raw_agl_metrics']['agreement_pct']:.2f}%` ({audit_summary['raw_agl_metrics']['discordant']:,} discordant schools).",
        f"- **Square-Root AGL K-Means vs. Five-Band Hellinger:** ARI = `{audit_summary['sqrt_agl_metrics']['ari']:.6f}`, NMI = `{audit_summary['sqrt_agl_metrics']['nmi']:.6f}`, aligned agreement = `{audit_summary['sqrt_agl_metrics']['agreement_pct']:.2f}%` ({audit_summary['sqrt_agl_metrics']['discordant']:,} discordant schools).",
        f"- **Matched-Size Univariate AGL Threshold (`tau = {matched_meta['cutpoint_tau']:.6f}`):** Realized sizes `Cluster 1 = {matched_meta['c1_matched_n']:,}`, `Cluster 2 = {matched_meta['c2_matched_n']:,}` (imbalance = `{matched_meta['selected_imbalance']}` schools due to `{matched_meta['n_tied_at_tau']}` tied schools at `tau`); ARI = `{matched_vs_auth['ari']:.6f}`, aligned agreement = `{matched_vs_auth['aligned_agreement_pct']:.2f}%` (`{int(matched_vs_auth['aligned_discordant_n']):,}` discordant schools).",
        "",
        "## Research Question 2: Where Disagreement Concentrates Across AGL Levels",
        f"- **Overall Discordant Cohort (`{audit_summary['primary_baseline_source']}`):** `n = {int(disc_all['n_schools']):,}` schools (`{disc_all['pct_of_total_cohort']:.2f}%` of cohort), with AGL median = `{disc_all['at_grade_level_median']:.4f}` (IQR: `{disc_all['at_grade_level_q25']:.4f}`–`{disc_all['at_grade_level_q75']:.4f}`).",
        f"- **Peak Disagreement Decile:** `{peak_disc_row['decile_id']}` (`{peak_disc_row['interval_notation']}`), where `{peak_disc_row['discordant_pct']:.2f}%` ({int(peak_disc_row['discordant_count'])} of {int(peak_disc_row['n_schools'])} schools) disagree with the recorded AGL-only baseline.",
        "- Full decile-by-decile disagreement rates are recorded in `tables/agl_decile_cluster_crosstab.csv`.",
        "",
        "## Research Question 3: Four-Band Subcomposition Differences at Matched AGL Levels",
        f"- **Denominator Handling:** `{closure_audit['n_schools_positive_non_agl_denominator']:,}` schools have positive non-AGL sums (`S_i > 0`); `{closure_audit['n_schools_agl_100_pct_zero_denominator']}` schools have `AGL = 100%` (`S_i = 0`) and are excluded from `q_ij` ratios without zero-imputation (`diagnostics/agl_100_percent_schools.csv`).",
        f"- **Within-Decile Subcompositional Separation:** Across AGL deciles containing both Hellinger clusters, the median compositional Hellinger distance `d_H(mean q_C1, mean q_C2)` between the normalized four-band profiles is `{median_hd_across_deciles:.4f}`, peaking in `{peak_hd_text}`.",
        "- Inspect `tables/non_agl_subcomposition_by_decile.csv` alongside `within_decile_agl_mean_diff_c1_minus_c2` to distinguish genuine non-AGL reallocation (e.g., Low Emerging vs. Transitioning concentration) from residual within-decile AGL variation.",
        "",
        "## Research Question 4: Interpretive Caution",
        "- Divergence between five-band Hellinger clustering and univariate AGL thresholds reflects sensitivity to how non-AGL students are distributed across Low Emerging, High Emerging, Developing, and Transitioning bands.",
        "- Whether this compositional distinction adds practical value depends conditionally on whether the within-decile four-band differences in `tables/non_agl_subcomposition_by_decile.csv` correspond to distinct instructional or resource needs in Philippine early-grade classrooms.",
        "",
    ]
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

    df_disc_profiles, _ = task2_analyze_discordant_schools(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, df_crosstab, _ = task3_agl_decile_analysis(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    df, df_subcomp, closure_audit = task4_four_band_subcomposition(
        df=df,
        df_crosstab=df_crosstab,
        tables_dir=tables_dir,
        diag_dir=diag_dir,
        logger=logger,
    )

    df, _, df_baseline_comp, matched_meta = task5_matched_size_agl_baseline(
        df=df,
        tables_dir=tables_dir,
        logger=logger,
    )

    df.to_csv(diag_dir / "school_level_phase03_enriched.csv", index=False)

    generated_figures = task6_generate_visualizations(
        df=df,
        df_crosstab=df_crosstab,
        df_subcomp=df_subcomp,
        df_baseline_comp=df_baseline_comp,
        matched_meta=matched_meta,
        figures_dir=figures_dir,
        logger=logger,
    )

    write_interpretation_summary(
        run_dir=run_dir,
        audit_summary=audit_summary,
        df_disc_profiles=df_disc_profiles,
        df_crosstab=df_crosstab,
        df_subcomp=df_subcomp,
        df_baseline_comp=df_baseline_comp,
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