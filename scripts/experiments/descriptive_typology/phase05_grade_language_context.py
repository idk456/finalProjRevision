#!/usr/bin/env python3
"""
Phase 05: Grade-Language Assessment and Regional Context for the Descriptive Typology.

Project:
    Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Purpose:
    Provides supplementary descriptive context for the existing authoritative
    Hellinger K-Means (k=2) school-level literacy typology without performing
    new clustering, school ranking, or causal/longitudinal inference.

Tasks implemented:
    1. Validate exact component-wise aggregation identity:
       (G1 Mother Tongue + G2 Filipino + G3 English) == school-wide band totals
       and sum of those three block totals == n_test_takers.
    2. Audit and reconcile existing grade-language block profiles and diagnostics
       across minimum block sample-size thresholds (min_block_n in {1, 5, 10}),
       explicitly excluding zero-denominator schools from block compositions.
    3. Compare primary aggregation blocks (g1_mt, g2_fil, g3_eng) and
       supplementary blocks (g2_mt, g3_mt, g3_fil) across Cluster 1 and Cluster 2.
    4. Audit and reconcile regional outputs across the five selected regions
       (CAR, Region I, Region III, Region VIII, Region IX), separating
       P(Region | Cluster) from P(Cluster | Region) and school-weighted vs.
       learner-weighted summaries.
    5. Generate publication-grade descriptive visualizations with explicit
       denominators, sample sizes, consistent band ordering, and percentage units.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import platform
import re
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import jensenshannon

# ---------------------------------------------------------------------------
# Constants and Domain Schema Definitions
# ---------------------------------------------------------------------------

BAND_KEYS: list[str] = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

BAND_LABELS: dict[str, str] = {
    "low_emerging": "Low Emerging",
    "high_emerging": "High Emerging",
    "developing": "Developing",
    "transitioning": "Transitioning",
    "at_grade_level": "At Grade Level",
}

BAND_COLORS: dict[str, str] = {
    "low_emerging": "#B2182B",
    "high_emerging": "#EF8A62",
    "developing": "#F7F7A1",
    "transitioning": "#67A9CF",
    "at_grade_level": "#2166AC",
}

CLUSTER_COLORS: dict[str, str] = {
    "Cluster 1": "#D95F02",
    "Cluster 2": "#1B9E77",
}

PRIMARY_BLOCKS: list[str] = ["g1_mt", "g2_fil", "g3_eng"]
SUPPLEMENTARY_BLOCKS: list[str] = ["g2_mt", "g3_mt", "g3_fil"]
ALL_BLOCKS: list[str] = PRIMARY_BLOCKS + SUPPLEMENTARY_BLOCKS

BLOCK_METADATA: dict[str, dict[str, str]] = {
    "g1_mt": {
        "label": "Grade 1 Mother Tongue",
        "short_label": "G1 Mother Tongue",
        "category": "Primary Aggregation",
        "grade": "Grade 1",
        "language": "Mother Tongue",
    },
    "g2_fil": {
        "label": "Grade 2 Filipino",
        "short_label": "G2 Filipino",
        "category": "Primary Aggregation",
        "grade": "Grade 2",
        "language": "Filipino",
    },
    "g3_eng": {
        "label": "Grade 3 English",
        "short_label": "G3 English",
        "category": "Primary Aggregation",
        "grade": "Grade 3",
        "language": "English",
    },
    "g2_mt": {
        "label": "Grade 2 Mother Tongue",
        "short_label": "G2 Mother Tongue",
        "category": "Supplementary",
        "grade": "Grade 2",
        "language": "Mother Tongue",
    },
    "g3_mt": {
        "label": "Grade 3 Mother Tongue",
        "short_label": "G3 Mother Tongue",
        "category": "Supplementary",
        "grade": "Grade 3",
        "language": "Mother Tongue",
    },
    "g3_fil": {
        "label": "Grade 3 Filipino",
        "short_label": "G3 Filipino",
        "category": "Supplementary",
        "grade": "Grade 3",
        "language": "Filipino",
    },
}

MIN_BLOCK_THRESHOLDS: list[int] = [1, 5, 10]
SELECTED_REGIONS: list[str] = ["CAR", "Region I", "Region III", "Region VIII", "Region IX"]

DEFAULT_RAW_DATA_REL = Path("data/CRLA_2025_2026.csv")
DEFAULT_RUN_DIR_REL = Path(
    "outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/final"
)
DEFAULT_OUTPUT_BASE_REL = Path("outputs/descriptive_typology/phase05_grade_language_context")

TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Path Resolution, Logging, and Environment Utilities
# ---------------------------------------------------------------------------


def resolve_project_root(explicit_root: str | None = None) -> Path:
    """Locate the finalProjRevision repository root from any working directory."""
    if explicit_root:
        candidate = Path(explicit_root).expanduser().resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"Explicit --project-root does not exist: {candidate}")
        return candidate

    search_anchors = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for anchor in search_anchors:
        for candidate in [anchor, *anchor.parents]:
            if (candidate / DEFAULT_RAW_DATA_REL).exists():
                return candidate
            if candidate.name == "finalProjRevision" and (candidate / "outputs").exists():
                return candidate

    raise FileNotFoundError(
        "Could not automatically locate repository root containing "
        f"'{DEFAULT_RAW_DATA_REL}'. Pass --project-root explicitly."
    )


def create_unique_run_dir(base_dir: Path) -> Path:
    """Create a unique timestamped run directory without overwriting prior runs."""
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"run_{stamp}"
    counter = 1
    while run_dir.exists():
        run_dir = base_dir / f"run_{stamp}_{counter:02d}"
        counter += 1

    for sub in ["tables", "figures", "diagnostics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=False)
    return run_dir


def configure_logging(log_path: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    logger = logging.getLogger("phase05_grade_language_context")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def normalize_school_id(series: pd.Series) -> pd.Series:
    """Normalize school_id values cleanly across numeric and string CSV representations."""
    s = series.astype(str).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def hellinger_distance(p_pct: np.ndarray, q_pct: np.ndarray) -> float:
    """Compute Hellinger distance between two composition vectors expressed in percentages."""
    p = np.clip(np.asarray(p_pct, dtype=float) / 100.0, 0.0, None)
    q = np.clip(np.asarray(q_pct, dtype=float) / 100.0, 0.0, None)
    if p.sum() > 0:
        p = p / p.sum()
    if q.sum() > 0:
        q = q / q.sum()
    return float(np.linalg.norm(np.sqrt(p) - np.sqrt(q)) / math.sqrt(2.0))


def total_variation_distance_pct(p_pct: np.ndarray, q_pct: np.ndarray) -> float:
    """Compute Total Variation Distance in percentage points between two composition vectors."""
    p = np.asarray(p_pct, dtype=float)
    q = np.asarray(q_pct, dtype=float)
    return float(0.5 * np.sum(np.abs(p - q)))


def js_divergence_distance(p_pct: np.ndarray, q_pct: np.ndarray) -> float:
    """Compute Jensen-Shannon distance (base-2) between two composition vectors."""
    p = np.clip(np.asarray(p_pct, dtype=float) / 100.0, 0.0, None)
    q = np.clip(np.asarray(q_pct, dtype=float) / 100.0, 0.0, None)
    if p.sum() > 0:
        p = p / p.sum()
    if q.sum() > 0:
        q = q / q.sum()
    return float(jensenshannon(p, q, base=2.0))


# ---------------------------------------------------------------------------
# Data Loading & Authoritative Cohort Alignment
# ---------------------------------------------------------------------------


def detect_column(df: pd.DataFrame, candidates: list[str], description: str) -> str:
    """Find a matching column case-insensitively from candidate names."""
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"Required {description} column not found. Tried {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def standardize_cluster_labels(
    df: pd.DataFrame,
    raw_col: str,
    agl_col: str | None,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Standardize cluster_k2 into canonical 'Cluster 1' and 'Cluster 2' labels
    and verify that Cluster 1 has the lower mean At Grade Level (AGL) share.
    """
    out = df.copy()
    out["raw_cluster_k2"] = out[raw_col]
    raw_str = out[raw_col].astype(str).str.strip()

    mapping_records: dict[str, str] = {}
    unique_vals = sorted(raw_str.unique().tolist())

    if set(unique_vals) == {"1", "2"}:
        mapping_records = {"1": "Cluster 1", "2": "Cluster 2"}
    elif set(unique_vals) == {"Cluster 1", "Cluster 2"}:
        mapping_records = {"Cluster 1": "Cluster 1", "Cluster 2": "Cluster 2"}
    elif len(unique_vals) == 2:
        # Handle 0/1 or custom labels by checking mean AGL share if available
        if agl_col and agl_col in out.columns:
            means = out.groupby(raw_str)[agl_col].mean().sort_values()
            ordered = means.index.tolist()
            mapping_records = {ordered[0]: "Cluster 1", ordered[1]: "Cluster 2"}
        else:
            mapping_records = {unique_vals[0]: "Cluster 1", unique_vals[1]: "Cluster 2"}
    else:
        raise ValueError(
            f"Expected exactly 2 clusters in '{raw_col}', found {len(unique_vals)}: {unique_vals}"
        )

    out["cluster_label"] = raw_str.map(mapping_records)

    if agl_col and agl_col in out.columns:
        agl_means = out.groupby("cluster_label")[agl_col].mean()
        c1_agl = float(agl_means.get("Cluster 1", np.nan))
        c2_agl = float(agl_means.get("Cluster 2", np.nan))
        logger.info(
            "Cluster AGL share verification: Cluster 1 mean AGL = %.4f%%, "
            "Cluster 2 mean AGL = %.4f%% (lower AGL in Cluster 1: %s)",
            c1_agl,
            c2_agl,
            c1_agl < c2_agl,
        )
        if not (c1_agl < c2_agl):
            logger.warning(
                "Cluster 1 mean AGL share (%.4f%%) is NOT lower than Cluster 2 (%.4f%%). "
                "Verify label orientation in cluster_assignments.csv.",
                c1_agl,
                c2_agl,
            )

    return out


def load_and_merge_cohort(
    raw_path: Path,
    assignments_path: Path,
    diagnostics_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CRLA dataset and join inner-wise to authoritative k=2 cluster assignments."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    if not assignments_path.exists():
        raise FileNotFoundError(f"Authoritative cluster assignments not found: {assignments_path}")

    raw_df = pd.read_csv(raw_path, low_memory=False)
    assign_df = pd.read_csv(assignments_path, low_memory=False)

    raw_id_col = detect_column(raw_df, ["school_id", "SCHOOL_ID", "School_ID"], "school_id in raw data")
    assign_id_col = detect_column(
        assign_df, ["school_id", "SCHOOL_ID", "School_ID"], "school_id in cluster assignments"
    )
    cluster_col = detect_column(assign_df, ["cluster_k2"], "cluster_k2")

    raw_df["school_id_norm"] = normalize_school_id(raw_df[raw_id_col])
    assign_df["school_id_norm"] = normalize_school_id(assign_df[assign_id_col])

    raw_dups = int(raw_df["school_id_norm"].duplicated().sum())
    assign_dups = int(assign_df["school_id_norm"].duplicated().sum())
    if raw_dups > 0 or assign_dups > 0:
        logger.warning(
            "Duplicate school_id rows detected (raw=%d, assignments=%d). "
            "Deduplicating by first occurrence after logging.",
            raw_dups,
            assign_dups,
        )
        raw_df = raw_df.drop_duplicates(subset=["school_id_norm"], keep="first").copy()
        assign_df = assign_df.drop_duplicates(subset=["school_id_norm"], keep="first").copy()

    raw_ids = set(raw_df["school_id_norm"])
    assign_ids = set(assign_df["school_id_norm"])
    matched_ids = raw_ids & assign_ids
    only_in_raw = sorted(raw_ids - assign_ids)
    only_in_assign = sorted(assign_ids - raw_ids)

    # Avoid duplicate non-key columns during merge
    assign_keep_cols = ["school_id_norm", cluster_col]
    for optional_col in ["region", "Region", "REGION"]:
        if optional_col in assign_df.columns and optional_col not in raw_df.columns:
            assign_keep_cols.append(optional_col)

    merged = pd.merge(
        assign_df[assign_keep_cols],
        raw_df,
        on="school_id_norm",
        how="inner",
        validate="one_to_one",
    )

    agl_pct_col = "school_at_grade_level_percent" if "school_at_grade_level_percent" in merged.columns else None
    merged = standardize_cluster_labels(merged, cluster_col, agl_pct_col, logger)

    # Region column standardization
    region_col = detect_column(merged, ["region", "Region", "REGION", "region_name"], "region")
    merged["region_clean"] = merged[region_col].astype(str).str.strip()

    # Audit table
    audit_rows = [
        {"metric": "raw_dataset_unique_schools", "value": len(raw_ids)},
        {"metric": "authoritative_assignment_unique_schools", "value": len(assign_ids)},
        {"metric": "matched_cohort_schools", "value": len(matched_ids)},
        {"metric": "unmatched_in_raw_only", "value": len(only_in_raw)},
        {"metric": "unmatched_in_assignments_only", "value": len(only_in_assign)},
        {"metric": "raw_duplicate_school_ids", "value": raw_dups},
        {"metric": "assignment_duplicate_school_ids", "value": assign_dups},
        {
            "metric": "cluster_1_schools",
            "value": int((merged["cluster_label"] == "Cluster 1").sum()),
        },
        {
            "metric": "cluster_2_schools",
            "value": int((merged["cluster_label"] == "Cluster 2").sum()),
        },
    ]
    if "n_test_takers" in merged.columns:
        c1_learners = int(
            pd.to_numeric(
                merged.loc[merged["cluster_label"] == "Cluster 1", "n_test_takers"],
                errors="coerce",
            ).sum()
        )
        c2_learners = int(
            pd.to_numeric(
                merged.loc[merged["cluster_label"] == "Cluster 2", "n_test_takers"],
                errors="coerce",
            ).sum()
        )
        audit_rows.extend(
            [
                {"metric": "cluster_1_learners_n_test_takers", "value": c1_learners},
                {"metric": "cluster_2_learners_n_test_takers", "value": c2_learners},
                {"metric": "total_cohort_learners_n_test_takers", "value": c1_learners + c2_learners},
            ]
        )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(diagnostics_dir / "cohort_merge_audit.csv", index=False)

    logger.info(
        "Cohort merge complete: matched=%d schools (Cluster 1=%d, Cluster 2=%d)",
        len(merged),
        int((merged["cluster_label"] == "Cluster 1").sum()),
        int((merged["cluster_label"] == "Cluster 2").sum()),
    )

    merge_summary = {row["metric"]: row["value"] for row in audit_rows}
    return merged, merge_summary


# ---------------------------------------------------------------------------
# Task 1: Validate Assessment-Block Aggregation Identity
# ---------------------------------------------------------------------------


def validate_assessment_block_aggregation(
    df: pd.DataFrame,
    tables_dir: Path,
    diagnostics_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Task 1:
    Verify for every school in the authoritative cohort that:
      - G1 Mother Tongue + G2 Filipino + G3 English band counts equal school_*_total
      - g1_mt_total + g2_fil_total + g3_eng_total equals n_test_takers
      - Each block's five band counts equal <prefix>_total
    """
    logger.info("Running Task 1: Validating primary assessment-block aggregation identity...")

    n_schools = len(df)
    summary_records: list[dict[str, Any]] = []
    mismatch_detail_frames: list[pd.DataFrame] = []

    # 1. Check internal block sum consistency for all 6 blocks
    for prefix in ALL_BLOCKS:
        band_cols = [f"{prefix}_{b}" for b in BAND_KEYS]
        total_col = f"{prefix}_total"
        missing_cols = [c for c in [*band_cols, total_col] if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing expected columns for block '{prefix}': {missing_cols}")

        band_vals = df[band_cols].apply(pd.to_numeric, errors="coerce")
        total_vals = pd.to_numeric(df[total_col], errors="coerce")

        incomplete_mask = band_vals.isna().any(axis=1) | total_vals.isna()
        negative_mask = (band_vals.fillna(0) < 0).any(axis=1) | (total_vals.fillna(0) < 0)
        reconstructed_block_total = band_vals.sum(axis=1, min_count=len(BAND_KEYS))
        diff = reconstructed_block_total - total_vals
        mismatch_mask = (~incomplete_mask) & (diff.abs() > TOLERANCE)
        exact_mask = (~incomplete_mask) & (~mismatch_mask) & (~negative_mask)

        summary_records.append(
            {
                "check_scope": "block_internal_sum",
                "component": f"{prefix}_band_sum_vs_{prefix}_total",
                "block_category": BLOCK_METADATA[prefix]["category"],
                "total_cohort_schools": n_schools,
                "exact_match_schools": int(exact_mask.sum()),
                "mismatch_schools": int(mismatch_mask.sum()),
                "incomplete_or_na_schools": int(incomplete_mask.sum()),
                "negative_value_schools": int(negative_mask.sum()),
                "exact_match_pct": round(100.0 * exact_mask.sum() / max(n_schools, 1), 6),
                "max_abs_difference": float(diff.abs().max()) if not diff.dropna().empty else np.nan,
            }
        )

        flagged = incomplete_mask | mismatch_mask | negative_mask
        if flagged.any():
            sub = df.loc[flagged, ["school_id_norm", "cluster_label", "region_clean", total_col, *band_cols]].copy()
            sub["check_component"] = f"{prefix}_internal"
            sub["reconstructed_value"] = reconstructed_block_total.loc[flagged]
            sub["reported_value"] = total_vals.loc[flagged]
            sub["difference"] = diff.loc[flagged]
            mismatch_detail_frames.append(sub)

    # 2. Check component-wise aggregation across the 3 primary blocks -> school_*_total
    all_components_exact = pd.Series(True, index=df.index)
    all_components_complete = pd.Series(True, index=df.index)

    for band in BAND_KEYS:
        primary_band_cols = [f"{p}_{band}" for p in PRIMARY_BLOCKS]
        school_band_col = f"school_{band}_total"
        if school_band_col not in df.columns:
            raise KeyError(f"Missing expected school-wide column: {school_band_col}")

        comp_df = df[primary_band_cols].apply(pd.to_numeric, errors="coerce")
        reported = pd.to_numeric(df[school_band_col], errors="coerce")

        incomplete_mask = comp_df.isna().any(axis=1) | reported.isna()
        reconstructed = comp_df.sum(axis=1, min_count=len(PRIMARY_BLOCKS))
        diff = reconstructed - reported
        mismatch_mask = (~incomplete_mask) & (diff.abs() > TOLERANCE)
        exact_mask = (~incomplete_mask) & (~mismatch_mask)

        all_components_exact &= exact_mask
        all_components_complete &= ~incomplete_mask

        summary_records.append(
            {
                "check_scope": "primary_aggregation_band",
                "component": f"sum({','.join(primary_band_cols)})_vs_{school_band_col}",
                "block_category": "Primary Aggregation",
                "total_cohort_schools": n_schools,
                "exact_match_schools": int(exact_mask.sum()),
                "mismatch_schools": int(mismatch_mask.sum()),
                "incomplete_or_na_schools": int(incomplete_mask.sum()),
                "negative_value_schools": int((comp_df.fillna(0) < 0).any(axis=1).sum()),
                "exact_match_pct": round(100.0 * exact_mask.sum() / max(n_schools, 1), 6),
                "max_abs_difference": float(diff.abs().max()) if not diff.dropna().empty else np.nan,
            }
        )

        flagged = incomplete_mask | mismatch_mask
        if flagged.any():
            sub = df.loc[
                flagged,
                ["school_id_norm", "cluster_label", "region_clean", school_band_col, *primary_band_cols],
            ].copy()
            sub["check_component"] = f"primary_band_{band}"
            sub["reconstructed_value"] = reconstructed.loc[flagged]
            sub["reported_value"] = reported.loc[flagged]
            sub["difference"] = diff.loc[flagged]
            mismatch_detail_frames.append(sub)

    # 3. Check sum of the 3 primary block denominators vs n_test_takers
    primary_total_cols = [f"{p}_total" for p in PRIMARY_BLOCKS]
    if "n_test_takers" not in df.columns:
        raise KeyError("Missing expected column: n_test_takers")

    denom_df = df[primary_total_cols].apply(pd.to_numeric, errors="coerce")
    reported_n = pd.to_numeric(df["n_test_takers"], errors="coerce")
    denom_incomplete = denom_df.isna().any(axis=1) | reported_n.isna()
    reconstructed_n = denom_df.sum(axis=1, min_count=len(PRIMARY_BLOCKS))
    denom_diff = reconstructed_n - reported_n
    denom_mismatch = (~denom_incomplete) & (denom_diff.abs() > TOLERANCE)
    denom_exact = (~denom_incomplete) & (~denom_mismatch)

    all_components_exact &= denom_exact
    all_components_complete &= ~denom_incomplete

    summary_records.append(
        {
            "check_scope": "primary_aggregation_denominator",
            "component": "sum(g1_mt_total,g2_fil_total,g3_eng_total)_vs_n_test_takers",
            "block_category": "Primary Aggregation",
            "total_cohort_schools": n_schools,
            "exact_match_schools": int(denom_exact.sum()),
            "mismatch_schools": int(denom_mismatch.sum()),
            "incomplete_or_na_schools": int(denom_incomplete.sum()),
            "negative_value_schools": int((denom_df.fillna(0) < 0).any(axis=1).sum()),
            "exact_match_pct": round(100.0 * denom_exact.sum() / max(n_schools, 1), 6),
            "max_abs_difference": float(denom_diff.abs().max()) if not denom_diff.dropna().empty else np.nan,
        }
    )

    if (denom_incomplete | denom_mismatch).any():
        flagged = denom_incomplete | denom_mismatch
        sub = df.loc[
            flagged,
            ["school_id_norm", "cluster_label", "region_clean", "n_test_takers", *primary_total_cols],
        ].copy()
        sub["check_component"] = "primary_denominator_n_test_takers"
        sub["reconstructed_value"] = reconstructed_n.loc[flagged]
        sub["reported_value"] = reported_n.loc[flagged]
        sub["difference"] = denom_diff.loc[flagged]
        mismatch_detail_frames.append(sub)

    # 4. Overall joint school-level exact identity across all 5 bands + n_test_takers
    summary_records.append(
        {
            "check_scope": "overall_joint_identity",
            "component": "all_five_school_bands_and_n_test_takers_exact",
            "block_category": "Primary Aggregation",
            "total_cohort_schools": n_schools,
            "exact_match_schools": int(all_components_exact.sum()),
            "mismatch_schools": int((all_components_complete & (~all_components_exact)).sum()),
            "incomplete_or_na_schools": int((~all_components_complete).sum()),
            "negative_value_schools": 0,
            "exact_match_pct": round(100.0 * all_components_exact.sum() / max(n_schools, 1), 6),
            "max_abs_difference": np.nan,
        }
    )

    validation_df = pd.DataFrame(summary_records)
    validation_df.to_csv(tables_dir / "aggregation_identity_validation.csv", index=False)

    if mismatch_detail_frames:
        mismatch_df = pd.concat(mismatch_detail_frames, ignore_index=True)
    else:
        mismatch_df = pd.DataFrame(
            columns=[
                "school_id_norm",
                "cluster_label",
                "region_clean",
                "check_component",
                "reconstructed_value",
                "reported_value",
                "difference",
            ]
        )
    mismatch_df.to_csv(diagnostics_dir / "aggregation_mismatches_or_incomplete.csv", index=False)

    logger.info(
        "Task 1 complete: Joint exact aggregation matches = %d / %d schools (%.2f%%)",
        int(all_components_exact.sum()),
        n_schools,
        100.0 * all_components_exact.sum() / max(n_schools, 1),
    )
    return validation_df


# ---------------------------------------------------------------------------
# Task 2: Compute Block Denominators, Profiles, and Reconcile Existing Outputs
# ---------------------------------------------------------------------------


def compute_block_denominators_and_profiles(
    df: pd.DataFrame,
    tables_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute school-level valid denominators, exclusions, and block proficiency
    compositions across min_block_n in {1, 5, 10}.
    Zero-denominator schools are strictly excluded from composition calculations.
    """
    logger.info("Running Task 2a: Computing block denominators and compositions across thresholds...")

    denom_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []

    clusters = ["Cluster 1", "Cluster 2"]

    for prefix in ALL_BLOCKS:
        meta = BLOCK_METADATA[prefix]
        total_col = f"{prefix}_total"
        band_cols = [f"{prefix}_{b}" for b in BAND_KEYS]

        block_total = pd.to_numeric(df[total_col], errors="coerce")
        band_counts = df[band_cols].apply(pd.to_numeric, errors="coerce")

        for cluster in clusters:
            c_mask = df["cluster_label"] == cluster
            n_cluster_schools = int(c_mask.sum())
            c_total = block_total.loc[c_mask]
            c_bands = band_counts.loc[c_mask]

            na_mask = c_total.isna()
            zero_mask = (~na_mask) & (c_total <= 0)
            pos_mask = (~na_mask) & (c_total > 0)

            n_na = int(na_mask.sum())
            n_zero = int(zero_mask.sum())
            n_pos = int(pos_mask.sum())
            n_5 = int(((~na_mask) & (c_total >= 5)).sum())
            n_10 = int(((~na_mask) & (c_total >= 10)).sum())

            valid_learners_pos = float(c_total.loc[pos_mask].sum())
            valid_learners_5 = float(c_total.loc[(~na_mask) & (c_total >= 5)].sum())
            valid_learners_10 = float(c_total.loc[(~na_mask) & (c_total >= 10)].sum())

            denom_rows.append(
                {
                    "block_prefix": prefix,
                    "block_label": meta["label"],
                    "block_category": meta["category"],
                    "cluster_label": cluster,
                    "total_cluster_schools": n_cluster_schools,
                    "valid_schools_min_n_1": n_pos,
                    "valid_schools_pct_min_n_1": round(100.0 * n_pos / max(n_cluster_schools, 1), 4),
                    "zero_denominator_schools": n_zero,
                    "missing_denominator_schools": n_na,
                    "excluded_schools_min_n_1": n_zero + n_na,
                    "valid_schools_min_n_5": n_5,
                    "excluded_schools_min_n_5": n_cluster_schools - n_5,
                    "valid_schools_min_n_10": n_10,
                    "excluded_schools_min_n_10": n_cluster_schools - n_10,
                    "valid_learners_min_n_1": int(round(valid_learners_pos)),
                    "valid_learners_min_n_5": int(round(valid_learners_5)),
                    "valid_learners_min_n_10": int(round(valid_learners_10)),
                    "median_block_size_valid_n1": (
                        float(c_total.loc[pos_mask].median()) if n_pos > 0 else np.nan
                    ),
                    "iqr_block_size_valid_n1": (
                        float(
                            c_total.loc[pos_mask].quantile(0.75)
                            - c_total.loc[pos_mask].quantile(0.25)
                        )
                        if n_pos > 0
                        else np.nan
                    ),
                }
            )

            for min_n in MIN_BLOCK_THRESHOLDS:
                role = "Primary" if min_n == 1 else f"Sensitivity (min_block_n={min_n})"
                valid_mask = (~na_mask) & (c_total >= min_n)
                n_valid = int(valid_mask.sum())
                n_excluded = n_cluster_schools - n_valid

                valid_denoms = c_total.loc[valid_mask]
                valid_band_counts = c_bands.loc[valid_mask]
                total_valid_learners = float(valid_denoms.sum()) if n_valid > 0 else 0.0

                row: dict[str, Any] = {
                    "block_prefix": prefix,
                    "block_label": meta["label"],
                    "block_category": meta["category"],
                    "cluster_label": cluster,
                    "analysis_role": role,
                    "min_block_n": min_n,
                    "total_cluster_schools": n_cluster_schools,
                    "valid_schools": n_valid,
                    "excluded_schools": n_excluded,
                    "zero_denominator_schools": n_zero,
                    "missing_denominator_schools": n_na,
                    "valid_learners": int(round(total_valid_learners)),
                }

                if n_valid > 0:
                    # School-level percentages: (band_count / block_total) * 100
                    school_pcts = valid_band_counts.div(valid_denoms, axis=0) * 100.0
                    for band in BAND_KEYS:
                        col = f"{prefix}_{band}"
                        s_vals = school_pcts[col]
                        row[f"mean_{band}_pct"] = float(s_vals.mean())
                        row[f"sd_{band}_pct"] = float(s_vals.std(ddof=1)) if n_valid > 1 else 0.0
                        row[f"median_{band}_pct"] = float(s_vals.median())
                        row[f"iqr_{band}_pct"] = float(s_vals.quantile(0.75) - s_vals.quantile(0.25))
                        row[f"learner_weighted_{band}_pct"] = (
                            float(100.0 * valid_band_counts[col].sum() / total_valid_learners)
                            if total_valid_learners > 0
                            else np.nan
                        )
                else:
                    for band in BAND_KEYS:
                        row[f"mean_{band}_pct"] = np.nan
                        row[f"sd_{band}_pct"] = np.nan
                        row[f"median_{band}_pct"] = np.nan
                        row[f"iqr_{band}_pct"] = np.nan
                        row[f"learner_weighted_{band}_pct"] = np.nan

                profile_rows.append(row)

    # Also compute school-wide aggregate profile rows for reference comparison
    for cluster in clusters:
        c_mask = df["cluster_label"] == cluster
        n_cluster_schools = int(c_mask.sum())
        c_denoms = pd.to_numeric(df.loc[c_mask, "n_test_takers"], errors="coerce")
        valid_mask = c_denoms.notna() & (c_denoms > 0)
        n_valid = int(valid_mask.sum())
        total_learners = float(c_denoms.loc[valid_mask].sum())

        sw_row: dict[str, Any] = {
            "block_prefix": "school_wide_primary_agg",
            "block_label": "School-Wide (G1 MT + G2 Fil + G3 Eng)",
            "block_category": "School-Wide Aggregate",
            "cluster_label": cluster,
            "analysis_role": "Authoritative Clustering Input",
            "min_block_n": 1,
            "total_cluster_schools": n_cluster_schools,
            "valid_schools": n_valid,
            "excluded_schools": n_cluster_schools - n_valid,
            "zero_denominator_schools": int((c_denoms.notna() & (c_denoms <= 0)).sum()),
            "missing_denominator_schools": int(c_denoms.isna().sum()),
            "valid_learners": int(round(total_learners)),
        }
        for band in BAND_KEYS:
            cnt_col = f"school_{band}_total"
            c_counts = pd.to_numeric(df.loc[c_mask & valid_mask, cnt_col], errors="coerce")
            s_vals = (c_counts / c_denoms.loc[valid_mask]) * 100.0
            sw_row[f"mean_{band}_pct"] = float(s_vals.mean())
            sw_row[f"sd_{band}_pct"] = float(s_vals.std(ddof=1)) if n_valid > 1 else 0.0
            sw_row[f"median_{band}_pct"] = float(s_vals.median())
            sw_row[f"iqr_{band}_pct"] = float(s_vals.quantile(0.75) - s_vals.quantile(0.25))
            sw_row[f"learner_weighted_{band}_pct"] = (
                float(100.0 * c_counts.sum() / total_learners) if total_learners > 0 else np.nan
            )
        profile_rows.append(sw_row)

    denom_df = pd.DataFrame(denom_rows)
    profiles_df = pd.DataFrame(profile_rows)

    denom_df.to_csv(tables_dir / "assessment_block_denominators.csv", index=False)
    profiles_df.to_csv(tables_dir / "assessment_block_profiles.csv", index=False)

    logger.info("Task 2a complete: Saved assessment_block_denominators.csv and assessment_block_profiles.csv")
    return denom_df, profiles_df


def _canonicalize_block_name(raw_val: Any) -> str | None:
    """Map arbitrary block name strings in existing outputs to canonical block prefixes."""
    s = str(raw_val).strip().lower()
    direct_map = {
        "g1_mt": "g1_mt",
        "grade 1 mother tongue": "g1_mt",
        "g1 mother tongue": "g1_mt",
        "grade_1_mother_tongue": "g1_mt",
        "g2_fil": "g2_fil",
        "grade 2 filipino": "g2_fil",
        "g2 filipino": "g2_fil",
        "grade_2_filipino": "g2_fil",
        "g3_eng": "g3_eng",
        "grade 3 english": "g3_eng",
        "g3 english": "g3_eng",
        "grade_3_english": "g3_eng",
        "g2_mt": "g2_mt",
        "grade 2 mother tongue": "g2_mt",
        "g2 mother tongue": "g2_mt",
        "grade_2_mother_tongue": "g2_mt",
        "g3_mt": "g3_mt",
        "grade 3 mother tongue": "g3_mt",
        "g3 mother tongue": "g3_mt",
        "grade_3_mother_tongue": "g3_mt",
        "g3_fil": "g3_fil",
        "grade 3 filipino": "g3_fil",
        "g3 filipino": "g3_fil",
        "grade_3_filipino": "g3_fil",
    }
    return direct_map.get(s)


def _canonicalize_cluster_name(raw_val: Any) -> str | None:
    """Map cluster identifiers to canonical 'Cluster 1' / 'Cluster 2'."""
    s = str(raw_val).strip().lower()
    if s in {"1", "cluster 1", "cluster_1", "c1"}:
        return "Cluster 1"
    if s in {"2", "cluster 2", "cluster_2", "c2"}:
        return "Cluster 2"
    return None


def reconcile_existing_block_outputs(
    profiles_df: pd.DataFrame,
    existing_profiles_path: Path,
    existing_diagnostics_path: Path,
    tables_dir: Path,
    diagnostics_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Task 2b:
    Audit and reconcile existing grade_language_block_profiles_k2.csv and
    grade_language_block_diagnostics_k2.csv against direct calculations.
    """
    logger.info("Running Task 2b: Reconciling existing grade-language block profiles and diagnostics...")

    reconcil_rows: list[dict[str, Any]] = []

    if not existing_profiles_path.exists():
        logger.warning("Existing block profiles file not found: %s", existing_profiles_path)
        reconcil_rows.append(
            {
                "status": "FILE_NOT_FOUND",
                "file_path": str(existing_profiles_path),
                "details": "Existing grade_language_block_profiles_k2.csv was not present at path.",
            }
        )
        reconcil_df = pd.DataFrame(reconcil_rows)
        reconcil_df.to_csv(tables_dir / "assessment_block_profile_reconciliation.csv", index=False)
    else:
        ex_prof = pd.read_csv(existing_profiles_path, low_memory=False)
        logger.info(
            "Loaded existing block profiles (%d rows, columns=%s)",
            len(ex_prof),
            list(ex_prof.columns),
        )

        # Identify block, cluster, and threshold columns flexibly
        block_col = next(
            (c for c in ex_prof.columns if c.lower() in {"block", "block_prefix", "assessment_block", "prefix", "grade_language_block"}),
            None,
        )
        cluster_col = next(
            (c for c in ex_prof.columns if c.lower() in {"cluster", "cluster_k2", "cluster_label"}),
            None,
        )
        thresh_col = next(
            (c for c in ex_prof.columns if c.lower() in {"min_block_n", "min_n", "threshold", "min_denominator"}),
            None,
        )

        if block_col is None or cluster_col is None:
            reconcil_rows.append(
                {
                    "status": "SCHEMA_INSPECTION_ONLY",
                    "file_path": str(existing_profiles_path),
                    "details": f"Could not auto-map block/cluster keys. Columns found: {list(ex_prof.columns)}",
                }
            )
        else:
            for idx, r in ex_prof.iterrows():
                b_canon = _canonicalize_block_name(r[block_col])
                c_canon = _canonicalize_cluster_name(r[cluster_col])
                min_n = 1
                if thresh_col is not None and pd.notna(r[thresh_col]):
                    match_int = re.search(r"\d+", str(r[thresh_col]))
                    if match_int:
                        min_n = int(match_int.group(0))

                if b_canon is None or c_canon is None:
                    reconcil_rows.append(
                        {
                            "row_index": idx,
                            "block_prefix": str(r[block_col]),
                            "cluster_label": str(r[cluster_col]),
                            "min_block_n": min_n,
                            "status": "UNMAPPED_KEY",
                            "max_abs_band_diff_pct": np.nan,
                            "denominator_school_diff": np.nan,
                            "notes": "Row did not map to canonical 6 blocks and 2 clusters.",
                        }
                    )
                    continue

                ref_match = profiles_df[
                    (profiles_df["block_prefix"] == b_canon)
                    & (profiles_df["cluster_label"] == c_canon)
                    & (profiles_df["min_block_n"] == min_n)
                ]
                if ref_match.empty:
                    reconcil_rows.append(
                        {
                            "row_index": idx,
                            "block_prefix": b_canon,
                            "cluster_label": c_canon,
                            "min_block_n": min_n,
                            "status": "UNSUPPORTED_THRESHOLD",
                            "max_abs_band_diff_pct": np.nan,
                            "denominator_school_diff": np.nan,
                            "notes": f"min_block_n={min_n} outside standard {{1, 5, 10}}.",
                        }
                    )
                    continue

                ref = ref_match.iloc[0]

                # Check valid school denominator count if present in existing CSV
                n_col = next(
                    (
                        c
                        for c in ex_prof.columns
                        if c.lower() in {"n_schools", "valid_schools", "n_valid_schools", "count", "schools"}
                    ),
                    None,
                )
                denom_diff = np.nan
                if n_col is not None and pd.notna(r[n_col]):
                    denom_diff = float(r[n_col]) - float(ref["valid_schools"])

                # Compare 5 proficiency bands (handling both 0-1 and 0-100 scales)
                band_diffs: list[float] = []
                detected_scale = "unknown"
                for band in BAND_KEYS:
                    cand_cols = [
                        c
                        for c in ex_prof.columns
                        if band in c.lower()
                        and ("mean" in c.lower() or "pct" in c.lower() or "share" in c.lower() or "prop" in c.lower() or c.lower() == band)
                    ]
                    # Prefer mean over median if both exist
                    mean_cands = [c for c in cand_cols if "median" not in c.lower() and "sd" not in c.lower() and "iqr" not in c.lower()]
                    chosen_col = mean_cands[0] if mean_cands else (cand_cols[0] if cand_cols else None)
                    if chosen_col is not None and pd.notna(r[chosen_col]):
                        ex_val = float(r[chosen_col])
                        recomp_val = float(ref[f"mean_{band}_pct"])
                        # Detect if existing table stored proportions in [0, 1] rather than [0, 100]
                        if ex_val <= 1.0001 and recomp_val > 1.5:
                            ex_val_pct = ex_val * 100.0
                            detected_scale = "proportion_0_to_1_scaled_to_pct"
                        else:
                            ex_val_pct = ex_val
                            detected_scale = "percentage_0_to_100"
                        band_diffs.append(abs(recomp_val - ex_val_pct))

                max_band_diff = max(band_diffs) if band_diffs else np.nan
                if np.isnan(max_band_diff) and np.isnan(denom_diff):
                    status = "NO_COMPARABLE_NUMERIC_COLS"
                elif (np.isnan(max_band_diff) or max_band_diff <= 1e-3) and (np.isnan(denom_diff) or abs(denom_diff) == 0):
                    status = "EXACT_OR_ROUNDING_MATCH"
                else:
                    status = "DISCREPANCY_DETECTED"

                reconcil_rows.append(
                    {
                        "row_index": idx,
                        "block_prefix": b_canon,
                        "cluster_label": c_canon,
                        "min_block_n": min_n,
                        "status": status,
                        "recomputed_valid_schools": int(ref["valid_schools"]),
                        "existing_valid_schools": float(r[n_col]) if n_col is not None and pd.notna(r[n_col]) else np.nan,
                        "denominator_school_diff": denom_diff,
                        "max_abs_band_diff_pct": round(max_band_diff, 6) if not np.isnan(max_band_diff) else np.nan,
                        "detected_scale": detected_scale,
                        "notes": "Zero-denominator schools excluded from valid composition denominator.",
                    }
                )

        reconcil_df = pd.DataFrame(reconcil_rows)
        reconcil_df.to_csv(tables_dir / "assessment_block_profile_reconciliation.csv", index=False)

    # Audit existing diagnostics file
    diag_audit_rows: list[dict[str, Any]] = []
    if not existing_diagnostics_path.exists():
        logger.warning("Existing block diagnostics file not found: %s", existing_diagnostics_path)
        diag_audit_rows.append(
            {
                "status": "FILE_NOT_FOUND",
                "file_path": str(existing_diagnostics_path),
                "details": "Existing grade_language_block_diagnostics_k2.csv was not present at path.",
            }
        )
    else:
        ex_diag = pd.read_csv(existing_diagnostics_path, low_memory=False)
        logger.info(
            "Loaded existing block diagnostics (%d rows, columns=%s)",
            len(ex_diag),
            list(ex_diag.columns),
        )
        diag_audit_rows.append(
            {
                "status": "LOADED_AND_AUDITED",
                "file_path": str(existing_diagnostics_path),
                "row_count": len(ex_diag),
                "columns": ";".join(ex_diag.columns.tolist()),
                "details": "Preserved full snapshot of existing diagnostics alongside direct cohort denominator audit.",
            }
        )
        ex_diag.to_csv(diagnostics_dir / "existing_grade_language_block_diagnostics_snapshot.csv", index=False)

    pd.DataFrame(diag_audit_rows).to_csv(diagnostics_dir / "existing_diagnostics_audit.csv", index=False)
    return reconcil_df


# ---------------------------------------------------------------------------
# Task 3: Primary vs. Supplementary Assessment Block Comparison
# ---------------------------------------------------------------------------


def compare_primary_and_supplementary_blocks(
    df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    tables_dir: Path,
    diagnostics_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Task 3:
    Compare Cluster 1 vs Cluster 2 across all 6 assessment blocks, contrasting
    Primary Aggregation blocks (g1_mt, g2_fil, g3_eng) with Supplementary
    blocks (g2_mt, g3_mt, g3_fil), and quantify each primary block's learner
    share in the school-wide aggregation.
    """
    logger.info("Running Task 3: Comparing primary and supplementary assessment blocks...")

    comp_rows: list[dict[str, Any]] = []

    for min_n in MIN_BLOCK_THRESHOLDS:
        for prefix in ALL_BLOCKS:
            meta = BLOCK_METADATA[prefix]
            sub = profiles_df[
                (profiles_df["block_prefix"] == prefix) & (profiles_df["min_block_n"] == min_n)
            ]
            c1 = sub[sub["cluster_label"] == "Cluster 1"].iloc[0]
            c2 = sub[sub["cluster_label"] == "Cluster 2"].iloc[0]

            c1_mean_vec = np.array([c1[f"mean_{b}_pct"] for b in BAND_KEYS], dtype=float)
            c2_mean_vec = np.array([c2[f"mean_{b}_pct"] for b in BAND_KEYS], dtype=float)
            c1_med_vec = np.array([c1[f"median_{b}_pct"] for b in BAND_KEYS], dtype=float)
            c2_med_vec = np.array([c2[f"median_{b}_pct"] for b in BAND_KEYS], dtype=float)

            h_dist = hellinger_distance(c1_mean_vec, c2_mean_vec)
            tv_dist = total_variation_distance_pct(c1_mean_vec, c2_mean_vec)
            js_dist = js_divergence_distance(c1_mean_vec, c2_mean_vec)

            c2_minus_c1_agl_mean = float(c2["mean_at_grade_level_pct"] - c1["mean_at_grade_level_pct"])
            c2_minus_c1_le_mean = float(c2["mean_low_emerging_pct"] - c1["mean_low_emerging_pct"])
            directional_pattern = (
                "Consistent (Cluster 2 higher AGL & lower Low Emerging)"
                if (c2_minus_c1_agl_mean > 0 and c2_minus_c1_le_mean < 0)
                else "Divergent directional pattern"
            )

            row: dict[str, Any] = {
                "min_block_n": min_n,
                "block_prefix": prefix,
                "block_label": meta["label"],
                "block_category": meta["category"],
                "grade": meta["grade"],
                "language": meta["language"],
                "c1_valid_schools": int(c1["valid_schools"]),
                "c2_valid_schools": int(c2["valid_schools"]),
                "c1_valid_learners": int(c1["valid_learners"]),
                "c2_valid_learners": int(c2["valid_learners"]),
                "hellinger_distance_mean_profiles": round(h_dist, 6),
                "total_variation_distance_pct": round(tv_dist, 4),
                "js_distance_mean_profiles": round(js_dist, 6),
                "directional_pattern": directional_pattern,
            }

            for i, band in enumerate(BAND_KEYS):
                row[f"c1_mean_{band}_pct"] = round(float(c1_mean_vec[i]), 4)
                row[f"c2_mean_{band}_pct"] = round(float(c2_mean_vec[i]), 4)
                row[f"diff_c2_minus_c1_mean_{band}_pp"] = round(float(c2_mean_vec[i] - c1_mean_vec[i]), 4)
                row[f"c1_median_{band}_pct"] = round(float(c1_med_vec[i]), 4)
                row[f"c2_median_{band}_pct"] = round(float(c2_med_vec[i]), 4)
                row[f"diff_c2_minus_c1_median_{band}_pp"] = round(float(c2_med_vec[i] - c1_med_vec[i]), 4)

            comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables_dir / "primary_vs_supplementary_block_comparison.csv", index=False)

    # Quantify primary block learner weights inside n_test_takers (RQ2 diagnostic)
    weight_rows: list[dict[str, Any]] = []
    n_tt = pd.to_numeric(df["n_test_takers"], errors="coerce")
    for scope_label, mask in [
        ("All Cohort Schools", pd.Series(True, index=df.index)),
        ("Cluster 1", df["cluster_label"] == "Cluster 1"),
        ("Cluster 2", df["cluster_label"] == "Cluster 2"),
    ]:
        sub_df = df.loc[mask]
        sub_n = n_tt.loc[mask]
        total_n = float(sub_n.sum())
        for prefix in PRIMARY_BLOCKS:
            b_tot = pd.to_numeric(sub_df[f"{prefix}_total"], errors="coerce")
            school_shares = (b_tot / sub_n.replace(0, np.nan)) * 100.0
            weight_rows.append(
                {
                    "group": scope_label,
                    "primary_block_prefix": prefix,
                    "primary_block_label": BLOCK_METADATA[prefix]["label"],
                    "schools_in_group": int(mask.sum()),
                    "schools_with_positive_block": int((b_tot > 0).sum()),
                    "block_learners": int(round(float(b_tot.sum()))),
                    "group_total_n_test_takers": int(round(total_n)),
                    "learner_weighted_share_of_n_test_takers_pct": round(
                        100.0 * float(b_tot.sum()) / max(total_n, 1.0), 4
                    ),
                    "mean_school_share_of_n_test_takers_pct": round(float(school_shares.mean()), 4),
                    "median_school_share_of_n_test_takers_pct": round(float(school_shares.median()), 4),
                }
            )

    weights_df = pd.DataFrame(weight_rows)
    weights_df.to_csv(diagnostics_dir / "primary_block_contribution_weights.csv", index=False)

    logger.info("Task 3 complete: Saved primary_vs_supplementary_block_comparison.csv and weights diagnostic")
    return comp_df, weights_df


# ---------------------------------------------------------------------------
# Task 4: Regional Descriptive Context and Reconciliation
# ---------------------------------------------------------------------------


def analyze_regional_context(
    df: pd.DataFrame,
    existing_counts_path: Path,
    existing_row_pct_path: Path,
    tables_dir: Path,
    diagnostics_dir: Path,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Task 4:
    Calculate and reconcile:
      1. Regional distribution within each cluster: P(Region | Cluster)
      2. Cluster composition within each region: P(Cluster | Region)
      3. Separate school-weighted and learner-weighted summaries
    """
    logger.info("Running Task 4: Computing regional descriptive context and reconciling existing tables...")

    # Check for any regions outside the 5 expected regions
    observed_regions = sorted(df["region_clean"].dropna().unique().tolist())
    unexpected_regions = [r for r in observed_regions if r not in SELECTED_REGIONS]
    if unexpected_regions:
        logger.warning(
            "Observed region labels outside expected %s: %s",
            SELECTED_REGIONS,
            unexpected_regions,
        )

    region_order = SELECTED_REGIONS + [r for r in observed_regions if r not in SELECTED_REGIONS]
    n_tt = pd.to_numeric(df["n_test_takers"], errors="coerce").fillna(0.0)
    df_reg = df.copy()
    df_reg["_learners"] = n_tt

    # 1. Cross-tab of school counts and learner counts
    count_rows: list[dict[str, Any]] = []
    total_c1_schools = int((df_reg["cluster_label"] == "Cluster 1").sum())
    total_c2_schools = int((df_reg["cluster_label"] == "Cluster 2").sum())
    total_all_schools = len(df_reg)

    total_c1_learners = float(df_reg.loc[df_reg["cluster_label"] == "Cluster 1", "_learners"].sum())
    total_c2_learners = float(df_reg.loc[df_reg["cluster_label"] == "Cluster 2", "_learners"].sum())
    total_all_learners = float(df_reg["_learners"].sum())

    for reg in region_order:
        r_mask = df_reg["region_clean"] == reg
        c1_mask = r_mask & (df_reg["cluster_label"] == "Cluster 1")
        c2_mask = r_mask & (df_reg["cluster_label"] == "Cluster 2")

        s_c1 = int(c1_mask.sum())
        s_c2 = int(c2_mask.sum())
        s_tot = int(r_mask.sum())

        l_c1 = float(df_reg.loc[c1_mask, "_learners"].sum())
        l_c2 = float(df_reg.loc[c2_mask, "_learners"].sum())
        l_tot = float(df_reg.loc[r_mask, "_learners"].sum())

        count_rows.append(
            {
                "region": reg,
                "cluster_1_schools": s_c1,
                "cluster_2_schools": s_c2,
                "total_region_schools": s_tot,
                "region_share_of_all_schools_pct": round(100.0 * s_tot / max(total_all_schools, 1), 4),
                "cluster_1_learners": int(round(l_c1)),
                "cluster_2_learners": int(round(l_c2)),
                "total_region_learners": int(round(l_tot)),
                "region_share_of_all_learners_pct": round(100.0 * l_tot / max(total_all_learners, 1.0), 4),
            }
        )

    # Append Total row
    count_rows.append(
        {
            "region": "Total (All Selected Regions)",
            "cluster_1_schools": total_c1_schools,
            "cluster_2_schools": total_c2_schools,
            "total_region_schools": total_all_schools,
            "region_share_of_all_schools_pct": 100.0,
            "cluster_1_learners": int(round(total_c1_learners)),
            "cluster_2_learners": int(round(total_c2_learners)),
            "total_region_learners": int(round(total_all_learners)),
            "region_share_of_all_learners_pct": 100.0,
        }
    )
    counts_df = pd.DataFrame(count_rows)
    counts_df.to_csv(tables_dir / "regional_cluster_counts.csv", index=False)

    # 2. Regional distribution within each cluster: P(Region | Cluster)
    within_cluster_rows: list[dict[str, Any]] = []
    for reg in region_order:
        r_row = counts_df[counts_df["region"] == reg].iloc[0]
        within_cluster_rows.append(
            {
                "region": reg,
                "denominator_definition": "P(Region | Cluster): column percentages sum to 100% within each cluster",
                "cluster_1_schools": int(r_row["cluster_1_schools"]),
                "cluster_1_total_schools": total_c1_schools,
                "cluster_1_school_share_pct": round(
                    100.0 * r_row["cluster_1_schools"] / max(total_c1_schools, 1), 4
                ),
                "cluster_2_schools": int(r_row["cluster_2_schools"]),
                "cluster_2_total_schools": total_c2_schools,
                "cluster_2_school_share_pct": round(
                    100.0 * r_row["cluster_2_schools"] / max(total_c2_schools, 1), 4
                ),
                "school_share_diff_c2_minus_c1_pp": round(
                    100.0 * r_row["cluster_2_schools"] / max(total_c2_schools, 1)
                    - 100.0 * r_row["cluster_1_schools"] / max(total_c1_schools, 1),
                    4,
                ),
                "cluster_1_learners": int(r_row["cluster_1_learners"]),
                "cluster_1_learner_share_pct": round(
                    100.0 * r_row["cluster_1_learners"] / max(total_c1_learners, 1.0), 4
                ),
                "cluster_2_learners": int(r_row["cluster_2_learners"]),
                "cluster_2_learner_share_pct": round(
                    100.0 * r_row["cluster_2_learners"] / max(total_c2_learners, 1.0), 4
                ),
            }
        )
    within_cluster_df = pd.DataFrame(within_cluster_rows)
    within_cluster_df.to_csv(tables_dir / "regional_distribution_within_cluster.csv", index=False)

    # 3. Cluster shares within each region: P(Cluster | Region)
    within_region_rows: list[dict[str, Any]] = []
    for reg in region_order:
        r_row = counts_df[counts_df["region"] == reg].iloc[0]
        s_tot = max(int(r_row["total_region_schools"]), 1)
        l_tot = max(float(r_row["total_region_learners"]), 1.0)
        within_region_rows.append(
            {
                "region": reg,
                "denominator_definition": "P(Cluster | Region): row percentages sum to 100% within each region",
                "total_region_schools": int(r_row["total_region_schools"]),
                "cluster_1_schools": int(r_row["cluster_1_schools"]),
                "cluster_1_within_region_school_pct": round(100.0 * r_row["cluster_1_schools"] / s_tot, 4),
                "cluster_2_schools": int(r_row["cluster_2_schools"]),
                "cluster_2_within_region_school_pct": round(100.0 * r_row["cluster_2_schools"] / s_tot, 4),
                "total_region_learners": int(r_row["total_region_learners"]),
                "cluster_1_learners": int(r_row["cluster_1_learners"]),
                "cluster_1_within_region_learner_pct": round(100.0 * r_row["cluster_1_learners"] / l_tot, 4),
                "cluster_2_learners": int(r_row["cluster_2_learners"]),
                "cluster_2_within_region_learner_pct": round(100.0 * r_row["cluster_2_learners"] / l_tot, 4),
            }
        )
    within_region_df = pd.DataFrame(within_region_rows)
    within_region_df.to_csv(tables_dir / "cluster_shares_within_region.csv", index=False)

    # 4. Reconcile existing regional files
    reg_audit_rows: list[dict[str, Any]] = []
    for label, path, ref_df in [
        ("cluster_by_region_counts_k2", existing_counts_path, counts_df),
        ("cluster_by_region_row_pct_k2", existing_row_pct_path, within_region_df),
    ]:
        if not path.exists():
            logger.warning("Existing regional output not found: %s", path)
            reg_audit_rows.append(
                {
                    "artifact": label,
                    "status": "FILE_NOT_FOUND",
                    "file_path": str(path),
                    "details": "File not found at expected path.",
                }
            )
            continue

        ex_df = pd.read_csv(path, low_memory=False)
        logger.info("Loaded %s (%d rows, columns=%s)", label, len(ex_df), list(ex_df.columns))
        ex_df.to_csv(diagnostics_dir / f"existing_{label}_snapshot.csv", index=False)

        reg_col = next(
            (c for c in ex_df.columns if c.lower() in {"region", "region_name", "unnamed: 0"}),
            ex_df.columns[0],
        )
        c1_col = next(
            (c for c in ex_df.columns if str(c).strip().lower() in {"1", "cluster 1", "cluster_1", "c1"}),
            None,
        )
        c2_col = next(
            (c for c in ex_df.columns if str(c).strip().lower() in {"2", "cluster 2", "cluster_2", "c2"}),
            None,
        )

        if c1_col is None or c2_col is None:
            reg_audit_rows.append(
                {
                    "artifact": label,
                    "status": "SCHEMA_SNAPSHOT_SAVED",
                    "file_path": str(path),
                    "details": f"Saved raw snapshot; columns={list(ex_df.columns)}",
                }
            )
            continue

        for _, erow in ex_df.iterrows():
            r_name = str(erow[reg_col]).strip()
            match = ref_df[ref_df["region"].astype(str).str.strip() == r_name]
            if match.empty:
                reg_audit_rows.append(
                    {
                        "artifact": label,
                        "region": r_name,
                        "status": "UNMATCHED_REGION_ROW",
                        "c1_diff": np.nan,
                        "c2_diff": np.nan,
                        "details": "Row label (e.g., Total/All) did not match a single region.",
                    }
                )
                continue

            m = match.iloc[0]
            if label == "cluster_by_region_counts_k2":
                ref_c1 = float(m["cluster_1_schools"])
                ref_c2 = float(m["cluster_2_schools"])
                ex_c1 = float(erow[c1_col])
                ex_c2 = float(erow[c2_col])
            else:
                ref_c1 = float(m["cluster_1_within_region_school_pct"])
                ref_c2 = float(m["cluster_2_within_region_school_pct"])
                ex_c1 = float(erow[c1_col])
                ex_c2 = float(erow[c2_col])
                if ex_c1 <= 1.0001 and ex_c2 <= 1.0001 and (ref_c1 + ref_c2) > 50.0:
                    ex_c1 *= 100.0
                    ex_c2 *= 100.0

            d1 = ex_c1 - ref_c1
            d2 = ex_c2 - ref_c2
            tol = 0.0 if label == "cluster_by_region_counts_k2" else 1e-2
            status = "MATCH" if (abs(d1) <= tol and abs(d2) <= tol) else "DISCREPANCY"
            reg_audit_rows.append(
                {
                    "artifact": label,
                    "region": r_name,
                    "status": status,
                    "recomputed_c1": ref_c1,
                    "existing_c1": ex_c1,
                    "c1_diff": round(d1, 6),
                    "recomputed_c2": ref_c2,
                    "existing_c2": ex_c2,
                    "c2_diff": round(d2, 6),
                    "details": "Reconciled against authoritative cluster_assignments.csv",
                }
            )

    pd.DataFrame(reg_audit_rows).to_csv(diagnostics_dir / "regional_reconciliation_audit.csv", index=False)
    logger.info("Task 4 complete: Saved regional tables and reconciliation audit")
    return counts_df, within_cluster_df, within_region_df


# ---------------------------------------------------------------------------
# Task 5: Publication-Grade Visualizations
# ---------------------------------------------------------------------------


def set_publication_plot_style() -> None:
    """Apply clean, high-readability Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CCCCCC",
        }
    )


def generate_visualizations(
    profiles_df: pd.DataFrame,
    denom_df: pd.DataFrame,
    within_cluster_df: pd.DataFrame,
    within_region_df: pd.DataFrame,
    figures_dir: Path,
    logger: logging.Logger,
) -> list[str]:
    """Generate the six required Phase 05 visualizations with explicit denominators."""
    logger.info("Running Task 5: Generating visualizations...")
    set_publication_plot_style()
    saved_files: list[str] = []

    p1 = profiles_df[profiles_df["min_block_n"] == 1].copy()

    # -----------------------------------------------------------------------
    # Figure 1: Cluster-specific five-band composition by assessment block
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), sharey=True)
    block_order = ["school_wide_primary_agg", *PRIMARY_BLOCKS, *SUPPLEMENTARY_BLOCKS]
    y_labels = [
        "School-Wide\n(Primary Agg.)",
        "G1 Mother Tongue\n[Primary]",
        "G2 Filipino\n[Primary]",
        "G3 English\n[Primary]",
        "G2 Mother Tongue\n[Supplementary]",
        "G3 Mother Tongue\n[Supplementary]",
        "G3 Filipino\n[Supplementary]",
    ]
    y_pos = np.arange(len(block_order))

    for ax, cluster in zip(axes, ["Cluster 1", "Cluster 2"]):
        c_sub = p1[p1["cluster_label"] == cluster].set_index("block_prefix").loc[block_order]
        left = np.zeros(len(block_order))
        for band in BAND_KEYS:
            vals = c_sub[f"mean_{band}_pct"].to_numpy(dtype=float)
            bars = ax.barh(
                y_pos,
                vals,
                left=left,
                height=0.62,
                color=BAND_COLORS[band],
                edgecolor="#333333",
                linewidth=0.5,
                label=BAND_LABELS[band],
            )
            for idx_b, (bar, v) in enumerate(zip(bars, vals)):
                if v >= 7.5:
                    txt_color = "#FFFFFF" if band in {"low_emerging", "at_grade_level"} else "#111111"
                    ax.text(
                        left[idx_b] + v / 2.0,
                        bar.get_y() + bar.get_height() / 2.0,
                        f"{v:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight="bold",
                        color=txt_color,
                    )
            left += vals

        # Annotate valid school denominator n and learners N at right end of each bar
        for idx_b, (_, r) in enumerate(c_sub.iterrows()):
            ax.text(
                101.2,
                y_pos[idx_b],
                f"n={int(r['valid_schools']):,}\n(N={int(r['valid_learners']):,})",
                ha="left",
                va="center",
                fontsize=8,
                color="#222222",
            )

        ax.axhline(0.5, color="#666666", linestyle=":", linewidth=1.0)
        ax.axhline(3.5, color="#444444", linestyle="--", linewidth=1.1)
        ax.set_xlim(0, 124)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_xlabel("Mean School-Level Proficiency Share (%)")
        total_c_schools = int(c_sub.loc["school_wide_primary_agg", "total_cluster_schools"])
        total_c_learners = int(c_sub.loc["school_wide_primary_agg", "valid_learners"])
        ax.set_title(f"{cluster} (Cohort: {total_c_schools:,} schools; {total_c_learners:,} learners)")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels)
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=5,
        title="Proficiency Bands (Low Emerging → At Grade Level)",
    )
    fig.suptitle(
        "Figure 1. Mean Five-Band Literacy Composition by Assessment Block and Cluster (min_block_n = 1)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Valid schools (n) exclude zero-denominator schools per block. N denotes total learners in valid block denominators.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    f1 = "fig01_cluster_composition_by_block.png"
    fig.savefig(figures_dir / f1, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f1)

    # -----------------------------------------------------------------------
    # Figure 2: Cluster profile comparison across primary aggregation blocks
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    x_bands = np.arange(len(BAND_KEYS))
    bar_w = 0.36

    for ax, prefix in zip(axes, PRIMARY_BLOCKS):
        meta = BLOCK_METADATA[prefix]
        sub = p1[p1["block_prefix"] == prefix].set_index("cluster_label")
        c1 = sub.loc["Cluster 1"]
        c2 = sub.loc["Cluster 2"]

        y1 = [float(c1[f"mean_{b}_pct"]) for b in BAND_KEYS]
        y2 = [float(c2[f"mean_{b}_pct"]) for b in BAND_KEYS]
        m1 = [float(c1[f"median_{b}_pct"]) for b in BAND_KEYS]
        m2 = [float(c2[f"median_{b}_pct"]) for b in BAND_KEYS]

        b1 = ax.bar(
            x_bands - bar_w / 2,
            y1,
            width=bar_w,
            color=CLUSTER_COLORS["Cluster 1"],
            alpha=0.88,
            label=f"Cluster 1 Mean (n={int(c1['valid_schools']):,}, N={int(c1['valid_learners']):,})",
        )
        b2 = ax.bar(
            x_bands + bar_w / 2,
            y2,
            width=bar_w,
            color=CLUSTER_COLORS["Cluster 2"],
            alpha=0.88,
            label=f"Cluster 2 Mean (n={int(c2['valid_schools']):,}, N={int(c2['valid_learners']):,})",
        )

        # Overlay median markers
        ax.scatter(
            x_bands - bar_w / 2,
            m1,
            color="#111111",
            marker="D",
            s=26,
            zorder=5,
            label="School-Level Median",
        )
        ax.scatter(
            x_bands + bar_w / 2,
            m2,
            color="#111111",
            marker="D",
            s=26,
            zorder=5,
        )

        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        for rect in b2:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x_bands)
        ax.set_xticklabels([BAND_LABELS[b].replace(" ", "\n") for b in BAND_KEYS], fontsize=8.5)
        ax.set_ylim(0, max(max(y1), max(y2)) * 1.22 + 5)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_title(
            f"{meta['label']}\n"
            f"C1: n={int(c1['valid_schools']):,} (N={int(c1['valid_learners']):,}) | "
            f"C2: n={int(c2['valid_schools']):,} (N={int(c2['valid_learners']):,})",
            fontsize=10,
        )

    axes[0].set_ylabel("School-Level Proficiency Composition (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    # Deduplicate legend labels cleanly
    fig.legend(
        [handles[0], handles[1], handles[2]],
        ["Cluster 1 (Mean)", "Cluster 2 (Mean)", "School-Level Median (Diamond)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
    )
    fig.suptitle(
        "Figure 2. Cluster Profile Comparison Across Primary Aggregation Blocks (G1 MT, G2 Filipino, G3 English)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Primary blocks directly sum to school-wide clustering counts. Excludes zero-denominator schools (min_block_n = 1).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    f2 = "fig02_primary_blocks_cluster_comparison.png"
    fig.savefig(figures_dir / f2, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f2)

    # -----------------------------------------------------------------------
    # Figure 3: Cluster profile comparison across supplementary blocks
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    for ax, prefix in zip(axes, SUPPLEMENTARY_BLOCKS):
        meta = BLOCK_METADATA[prefix]
        sub = p1[p1["block_prefix"] == prefix].set_index("cluster_label")
        c1 = sub.loc["Cluster 1"]
        c2 = sub.loc["Cluster 2"]

        y1 = [float(c1[f"mean_{b}_pct"]) for b in BAND_KEYS]
        y2 = [float(c2[f"mean_{b}_pct"]) for b in BAND_KEYS]
        m1 = [float(c1[f"median_{b}_pct"]) for b in BAND_KEYS]
        m2 = [float(c2[f"median_{b}_pct"]) for b in BAND_KEYS]

        b1 = ax.bar(
            x_bands - bar_w / 2,
            y1,
            width=bar_w,
            color=CLUSTER_COLORS["Cluster 1"],
            alpha=0.88,
        )
        b2 = ax.bar(
            x_bands + bar_w / 2,
            y2,
            width=bar_w,
            color=CLUSTER_COLORS["Cluster 2"],
            alpha=0.88,
        )
        ax.scatter(x_bands - bar_w / 2, m1, color="#111111", marker="D", s=26, zorder=5)
        ax.scatter(x_bands + bar_w / 2, m2, color="#111111", marker="D", s=26, zorder=5)

        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
        for rect in b2:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x_bands)
        ax.set_xticklabels([BAND_LABELS[b].replace(" ", "\n") for b in BAND_KEYS], fontsize=8.5)
        ax.set_ylim(0, max(max(y1), max(y2)) * 1.22 + 5)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_title(
            f"{meta['label']} [Supplementary]\n"
            f"C1: n={int(c1['valid_schools']):,} (N={int(c1['valid_learners']):,}) | "
            f"C2: n={int(c2['valid_schools']):,} (N={int(c2['valid_learners']):,})",
            fontsize=10,
        )

    axes[0].set_ylabel("School-Level Proficiency Composition (%)")
    fig.legend(
        [handles[0], handles[1], handles[2]],
        ["Cluster 1 (Mean)", "Cluster 2 (Mean)", "School-Level Median (Diamond)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
    )
    fig.suptitle(
        "Figure 3. Cluster Profile Comparison Across Supplementary Blocks (G2 MT, G3 MT, G3 Filipino)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Supplementary blocks are not part of the school-wide aggregation identity. Excludes zero-denominator schools (min_block_n = 1).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    f3 = "fig03_supplementary_blocks_cluster_comparison.png"
    fig.savefig(figures_dir / f3, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f3)

    # -----------------------------------------------------------------------
    # Figure 4: Assessment-block valid-denominator counts across thresholds
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    x_blk = np.arange(len(ALL_BLOCKS))
    blk_short = [
        f"{BLOCK_METADATA[b]['short_label']}\n({'Primary' if b in PRIMARY_BLOCKS else 'Suppl.'})"
        for b in ALL_BLOCKS
    ]
    w3 = 0.25

    for ax, cluster in zip(axes, ["Cluster 1", "Cluster 2"]):
        d_sub = denom_df[denom_df["cluster_label"] == cluster].set_index("block_prefix").loc[ALL_BLOCKS]
        tot_c = int(d_sub["total_cluster_schools"].iloc[0])

        v1 = d_sub["valid_schools_min_n_1"].to_numpy(dtype=float)
        v5 = d_sub["valid_schools_min_n_5"].to_numpy(dtype=float)
        v10 = d_sub["valid_schools_min_n_10"].to_numpy(dtype=float)

        r1 = ax.bar(x_blk - w3, v1, width=w3, color="#2B5C8F", label="Valid Schools (min_block_n ≥ 1)")
        r5 = ax.bar(x_blk, v5, width=w3, color="#5C9AD2", label="Valid Schools (min_block_n ≥ 5)")
        r10 = ax.bar(x_blk + w3, v10, width=w3, color="#9CC5EB", label="Valid Schools (min_block_n ≥ 10)")

        ax.axhline(tot_c, color="#B2182B", linestyle="--", linewidth=1.1, label=f"Total Cluster Schools (N={tot_c:,})")

        for rect in r1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 25, f"{int(h):,}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        for rect in r10:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 25, f"{int(h):,}", ha="center", va="bottom", fontsize=7.5, rotation=90)

        ax.set_xticks(x_blk)
        ax.set_xticklabels(blk_short, fontsize=8.5)
        ax.set_ylim(0, tot_c * 1.24)
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_title(f"{cluster} Valid Denominator Counts (Total Cluster Schools = {tot_c:,})")

    axes[0].set_ylabel("Number of Schools with Valid Block Denominator")
    h4, l4 = axes[0].get_legend_handles_labels()
    fig.legend(h4, l4, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4)
    fig.suptitle(
        "Figure 4. Valid School Denominator Counts by Assessment Block and Minimum Sample Threshold",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Schools with zero or missing block denominators are excluded from block-level proficiency compositions.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    f4 = "fig04_assessment_block_valid_denominators.png"
    fig.savefig(figures_dir / f4, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f4)

    # -----------------------------------------------------------------------
    # Figure 5: School-weighted regional distribution within each cluster P(Region | Cluster)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    regions = within_cluster_df["region"].tolist()
    x_reg = np.arange(len(regions))
    w_reg = 0.36

    c1_tot = int(within_cluster_df["cluster_1_total_schools"].iloc[0])
    c2_tot = int(within_cluster_df["cluster_2_total_schools"].iloc[0])

    s1_pct = within_cluster_df["cluster_1_school_share_pct"].to_numpy(dtype=float)
    s2_pct = within_cluster_df["cluster_2_school_share_pct"].to_numpy(dtype=float)
    s1_cnt = within_cluster_df["cluster_1_schools"].to_numpy(dtype=int)
    s2_cnt = within_cluster_df["cluster_2_schools"].to_numpy(dtype=int)

    bars1 = ax.bar(
        x_reg - w_reg / 2,
        s1_pct,
        width=w_reg,
        color=CLUSTER_COLORS["Cluster 1"],
        label=f"Cluster 1 (n={c1_tot:,} schools; sums to 100%)",
    )
    bars2 = ax.bar(
        x_reg + w_reg / 2,
        s2_pct,
        width=w_reg,
        color=CLUSTER_COLORS["Cluster 2"],
        label=f"Cluster 2 (n={c2_tot:,} schools; sums to 100%)",
    )

    for rect, cnt in zip(bars1, s1_cnt):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.7,
            f"{h:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for rect, cnt in zip(bars2, s2_cnt):
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            h + 0.7,
            f"{h:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x_reg)
    ax.set_xticklabels(regions, fontsize=10)
    ax.set_ylim(0, max(max(s1_pct), max(s2_pct)) * 1.24 + 4)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylabel("Share of Cluster Schools in Region (%)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    ax.set_title(
        "Figure 5. School-Weighted Regional Distribution Within Each Cluster — P(Region | Cluster)\n"
        f"(Five Selected Regions; Authoritative Cohort N = {c1_tot + c2_tot:,} Schools)"
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Denominator is total schools within each cluster. Findings apply strictly to the five selected regions.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    f5 = "fig05_regional_distribution_within_cluster.png"
    fig.savefig(figures_dir / f5, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f5)

    # -----------------------------------------------------------------------
    # Figure 6: Within-region cluster shares P(Cluster | Region)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y_reg = np.arange(len(within_region_df))
    reg_labels_with_n = [
        f"{r['region']}\n(n={int(r['total_region_schools']):,} schools)"
        for _, r in within_region_df.iterrows()
    ]

    r_c1_pct = within_region_df["cluster_1_within_region_school_pct"].to_numpy(dtype=float)
    r_c2_pct = within_region_df["cluster_2_within_region_school_pct"].to_numpy(dtype=float)
    r_c1_cnt = within_region_df["cluster_1_schools"].to_numpy(dtype=int)
    r_c2_cnt = within_region_df["cluster_2_schools"].to_numpy(dtype=int)

    hb1 = ax.barh(
        y_reg,
        r_c1_pct,
        height=0.58,
        color=CLUSTER_COLORS["Cluster 1"],
        edgecolor="#333333",
        linewidth=0.5,
        label="Cluster 1 Share",
    )
    hb2 = ax.barh(
        y_reg,
        r_c2_pct,
        left=r_c1_pct,
        height=0.58,
        color=CLUSTER_COLORS["Cluster 2"],
        edgecolor="#333333",
        linewidth=0.5,
        label="Cluster 2 Share",
    )

    for rect, pct, cnt in zip(hb1, r_c1_pct, r_c1_cnt):
        if pct >= 8.0:
            ax.text(
                pct / 2.0,
                rect.get_y() + rect.get_height() / 2.0,
                f"{pct:.1f}% ({cnt:,})",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontweight="bold",
                fontsize=8.5,
            )
    for rect, left_v, pct, cnt in zip(hb2, r_c1_pct, r_c2_pct, r_c2_cnt):
        if pct >= 8.0:
            ax.text(
                left_v + pct / 2.0,
                rect.get_y() + rect.get_height() / 2.0,
                f"{pct:.1f}% ({cnt:,})",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontweight="bold",
                fontsize=8.5,
            )

    # Cohort-wide baseline reference line
    overall_c1_pct = 100.0 * c1_tot / max(c1_tot + c2_tot, 1)
    ax.axvline(
        overall_c1_pct,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label=f"Cohort Overall Cluster 1 Share ({overall_c1_pct:.1f}%)",
    )

    ax.set_yticks(y_reg)
    ax.set_yticklabels(reg_labels_with_n, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Within-Region Share of Schools (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    ax.set_title(
        "Figure 6. Within-Region Cluster Shares — P(Cluster | Region)\n"
        "(Denominator = Total Schools Within Each Selected Region)",
        y=1.16,
    )
    fig.text(
        0.5,
        -0.01,
        "Note: Descriptive geographic composition only; does not rank regions or imply causal regional effects.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    f6 = "fig06_within_region_cluster_shares.png"
    fig.savefig(figures_dir / f6, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(f6)

    logger.info("Task 5 complete: Generated %d figures in %s", len(saved_files), figures_dir)
    return saved_files


# ---------------------------------------------------------------------------
# Dynamic Summary & Metadata Writers
# ---------------------------------------------------------------------------


def write_interpretation_summary(
    run_dir: Path,
    merge_summary: dict[str, Any],
    validation_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    within_cluster_df: pd.DataFrame,
    within_region_df: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    """Write a grounded, non-causal Markdown summary generated directly from run outputs."""
    joint_row = validation_df[validation_df["check_scope"] == "overall_joint_identity"].iloc[0]
    c1_primary = comp_df[comp_df["min_block_n"] == 1].copy()

    lines: list[str] = [
        "# Phase 05: Grade-Language Assessment and Regional Context Summary",
        "",
        "## 1. Cohort & Aggregation Identity Audit (Task 1)",
        f"- **Matched authoritative cohort:** {merge_summary.get('matched_cohort_schools', 'N/A')} schools "
        f"(Cluster 1: {merge_summary.get('cluster_1_schools', 'N/A')} schools, "
        f"{merge_summary.get('cluster_1_learners_n_test_takers', 'N/A')} learners; "
        f"Cluster 2: {merge_summary.get('cluster_2_schools', 'N/A')} schools, "
        f"{merge_summary.get('cluster_2_learners_n_test_takers', 'N/A')} learners).",
        f"- **Exact primary aggregation identity matches** (`G1 MT + G2 Fil + G3 Eng == school_*_total` "
        f"and sum of primary block totals `== n_test_takers`): "
        f"**{int(joint_row['exact_match_schools'])} / {int(joint_row['total_cohort_schools'])}** schools "
        f"({joint_row['exact_match_pct']:.4f}%), with **{int(joint_row['mismatch_schools'])}** mismatches and "
        f"**{int(joint_row['incomplete_or_na_schools'])}** incomplete/NA records.",
        "",
        "## 2. Assessment-Block Profiles & Primary vs. Supplementary Context (Tasks 2 & 3)",
        "| Block | Category | C1 Valid Schools (n) | C2 Valid Schools (n) | C1 Mean AGL (%) | C2 Mean AGL (%) | Diff C2-C1 AGL (pp) | Hellinger Dist. | Directional Pattern |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for _, r in c1_primary.iterrows():
        lines.append(
            f"| {r['block_label']} | {r['block_category']} | "
            f"{int(r['c1_valid_schools']):,} | {int(r['c2_valid_schools']):,} | "
            f"{r['c1_mean_at_grade_level_pct']:.2f}% | {r['c2_mean_at_grade_level_pct']:.2f}% | "
            f"{r['diff_c2_minus_c1_mean_at_grade_level_pp']:+.2f} | "
            f"{r['hellinger_distance_mean_profiles']:.4f} | {r['directional_pattern']} |"
        )

    lines.extend(
        [
            "",
            "### Primary Block Denominator Weights in `n_test_takers`",
        ]
    )
    all_w = weights_df[weights_df["group"] == "All Cohort Schools"]
    for _, wr in all_w.iterrows():
        lines.append(
            f"- **{wr['primary_block_label']}**: {int(wr['block_learners']):,} learners "
            f"({wr['learner_weighted_share_of_n_test_takers_pct']:.2f}% of cohort `n_test_takers`; "
            f"mean school share = {wr['mean_school_share_of_n_test_takers_pct']:.2f}%)."
        )

    lines.extend(
        [
            "",
            "## 3. Regional Descriptive Context Across the Five Selected Regions (Task 4)",
            "| Region | Total Schools | C1 Schools | C2 Schools | P(Region \| C1) | P(Region \| C2) | P(C1 \| Region) | P(C2 \| Region) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    merged_reg = pd.merge(
        within_cluster_df[["region", "cluster_1_schools", "cluster_2_schools", "cluster_1_school_share_pct", "cluster_2_school_share_pct"]],
        within_region_df[["region", "total_region_schools", "cluster_1_within_region_school_pct", "cluster_2_within_region_school_pct"]],
        on="region",
    )
    for _, rr in merged_reg.iterrows():
        lines.append(
            f"| {rr['region']} | {int(rr['total_region_schools']):,} | "
            f"{int(rr['cluster_1_schools']):,} | {int(rr['cluster_2_schools']):,} | "
            f"{rr['cluster_1_school_share_pct']:.2f}% | {rr['cluster_2_school_share_pct']:.2f}% | "
            f"{rr['cluster_1_within_region_school_pct']:.2f}% | {rr['cluster_2_within_region_school_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Methodological Scope and Interpretation Limitations",
            "1. **No independent confirmation from primary blocks:** Grade 1 Mother Tongue, Grade 2 Filipino, and Grade 3 English are mathematical components of the school-wide proficiency vectors used to generate the k=2 Hellinger clusters; consistency with school-wide profiles reflects part-whole construction rather than independent confirmation.",
            "2. **No external validation from supplementary blocks:** Grade 2 Mother Tongue, Grade 3 Mother Tongue, and Grade 3 Filipino are recorded in the same school-level dataset and serve only as supplementary descriptive context, not external validation.",
            "3. **Cross-sectional multi-grade aggregation (no longitudinal growth inference):** Different grade-language blocks represent distinct learner cohorts and language domains assessed cross-sectionally; differences across Grade 1, Grade 2, and Grade 3 blocks do not measure individual learner reading progression.",
            "4. **Non-causal regional and typological framing:** Regional distributions describe where Cluster 1 and Cluster 2 schools are located across the five selected regions (CAR, Region I, Region III, Region VIII, Region IX) without ranking regions, identifying 'best' or 'worst' regions, or implying causal regional effects.",
            "5. **Geographic scope boundary:** Results apply strictly to the 5,841-school analytical cohort in the five selected regions and must not be generalized to all Philippine public schools.",
        ]
    )

    summary_path = run_dir / "interpretation_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote dynamic interpretation summary to %s", summary_path)


def write_run_metadata(
    run_dir: Path,
    project_root: Path,
    input_paths: dict[str, Path],
    merge_summary: dict[str, Any],
    generated_figures: list[str],
    logger: logging.Logger,
) -> None:
    """Record environment versions, paths, denominators, and execution metadata."""
    metadata = {
        "script": "scripts/experiments/descriptive_typology/phase05_grade_language_context.py",
        "phase": "Phase 05 — Grade-Language Assessment and Regional Context for the Descriptive Typology",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "output_run_dir": str(run_dir),
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "inputs": {k: str(v) for k, v in input_paths.items()},
        "cohort_summary": merge_summary,
        "parameters": {
            "primary_blocks": PRIMARY_BLOCKS,
            "supplementary_blocks": SUPPLEMENTARY_BLOCKS,
            "min_block_thresholds": MIN_BLOCK_THRESHOLDS,
            "selected_regions": SELECTED_REGIONS,
            "band_order": BAND_KEYS,
        },
        "outputs": {
            "tables": sorted(p.name for p in (run_dir / "tables").glob("*.csv")),
            "figures": sorted(generated_figures),
            "diagnostics": sorted(p.name for p in (run_dir / "diagnostics").glob("*.csv")),
            "summary": "interpretation_summary.md",
        },
    }
    meta_path = run_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Wrote run metadata to %s", meta_path)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 05: Grade-Language Assessment and Regional Context for the Descriptive Typology"
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Path to finalProjRevision repository root (auto-detected if omitted).",
    )
    parser.add_argument(
        "--raw-data",
        type=str,
        default=str(DEFAULT_RAW_DATA_REL),
        help="Path to raw CRLA CSV relative to project root (default: data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--authoritative-dir",
        type=str,
        default=str(DEFAULT_RUN_DIR_REL),
        help="Directory containing authoritative Hellinger k=2 outputs relative to project root.",
    )
    parser.add_argument(
        "--output-base",
        type=str,
        default=str(DEFAULT_OUTPUT_BASE_REL),
        help="Base output directory relative to project root.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = resolve_project_root(args.project_root)

    raw_path = (project_root / args.raw_data).resolve()
    auth_dir = (project_root / args.authoritative_dir).resolve()
    output_base = (project_root / args.output_base).resolve()

    assignments_path = auth_dir / "cluster_assignments.csv"
    existing_profiles_path = auth_dir / "grade_language_block_profiles_k2.csv"
    existing_diagnostics_path = auth_dir / "grade_language_block_diagnostics_k2.csv"
    existing_reg_counts_path = auth_dir / "cluster_by_region_counts_k2.csv"
    existing_reg_row_pct_path = auth_dir / "cluster_by_region_row_pct_k2.csv"

    run_dir = create_unique_run_dir(output_base)
    logger = configure_logging(run_dir / "logs" / "phase05_grade_language_context.log")

    logger.info("Starting Phase 05 Grade-Language and Regional Context Analysis")
    logger.info("Project root: %s", project_root)
    logger.info("Output directory: %s", run_dir)

    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    diagnostics_dir = run_dir / "diagnostics"

    # Load and join authoritative cohort
    merged_df, merge_summary = load_and_merge_cohort(
        raw_path=raw_path,
        assignments_path=assignments_path,
        diagnostics_dir=diagnostics_dir,
        logger=logger,
    )

    # Task 1: Validate assessment-block aggregation identity
    validation_df = validate_assessment_block_aggregation(
        df=merged_df,
        tables_dir=tables_dir,
        diagnostics_dir=diagnostics_dir,
        logger=logger,
    )

    # Task 2: Compute block denominators/profiles and reconcile existing outputs
    denom_df, profiles_df = compute_block_denominators_and_profiles(
        df=merged_df,
        tables_dir=tables_dir,
        logger=logger,
    )
    reconcile_existing_block_outputs(
        profiles_df=profiles_df,
        existing_profiles_path=existing_profiles_path,
        existing_diagnostics_path=existing_diagnostics_path,
        tables_dir=tables_dir,
        diagnostics_dir=diagnostics_dir,
        logger=logger,
    )

    # Task 3: Primary vs. supplementary block comparisons
    comp_df, weights_df = compare_primary_and_supplementary_blocks(
        df=merged_df,
        profiles_df=profiles_df,
        tables_dir=tables_dir,
        diagnostics_dir=diagnostics_dir,
        logger=logger,
    )

    # Task 4: Regional descriptive context and reconciliation
    _, within_cluster_df, within_region_df = analyze_regional_context(
        df=merged_df,
        existing_counts_path=existing_reg_counts_path,
        existing_row_pct_path=existing_reg_row_pct_path,
        tables_dir=tables_dir,
        diagnostics_dir=diagnostics_dir,
        logger=logger,
    )

    # Task 5: Visualizations
    generated_figures = generate_visualizations(
        profiles_df=profiles_df,
        denom_df=denom_df,
        within_cluster_df=within_cluster_df,
        within_region_df=within_region_df,
        figures_dir=figures_dir,
        logger=logger,
    )

    # Write dynamic summary & run metadata
    write_interpretation_summary(
        run_dir=run_dir,
        merge_summary=merge_summary,
        validation_df=validation_df,
        comp_df=comp_df,
        weights_df=weights_df,
        within_cluster_df=within_cluster_df,
        within_region_df=within_region_df,
        logger=logger,
    )

    write_run_metadata(
        run_dir=run_dir,
        project_root=project_root,
        input_paths={
            "raw_data": raw_path,
            "cluster_assignments": assignments_path,
            "existing_block_profiles": existing_profiles_path,
            "existing_block_diagnostics": existing_diagnostics_path,
            "existing_regional_counts": existing_reg_counts_path,
            "existing_regional_row_pct": existing_reg_row_pct_path,
        },
        merge_summary=merge_summary,
        generated_figures=generated_figures,
        logger=logger,
    )

    logger.info("Phase 05 completed successfully. All artifacts written to: %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())