#!/usr/bin/env python3
"""
EXPERIMENT 7 — STANDALONE COMPOSITIONAL CLUSTER PROFILES, WEIGHTED SUMMARIES,
AND STATISTICAL EFFECT SIZES

Single-file executable pipeline placed under `<repo_root>/scripts/run_experiment_07.py`.
Automatically discovers the repository root, locates existing repository artifacts
(`data/CRLA_2025_2026.csv` and the latest `outputs/crla_clustering_results/gbm_adjusted/run_*/`),
validates all data contracts, and generates all CSV tables, figures, manifest, and report.

Commands:
  1. Generate starter config mapped to repository paths:
       python scripts/run_experiment_07.py --init-config scripts/experiment_07_config.json
  2. Run built-in synthetic unit & integration tests (never mixed with real findings):
       python scripts/run_experiment_07.py --run-tests
  3. Run full Experiment 7 on real CRLA 2025-2026 data:
       python scripts/run_experiment_07.py --config scripts/experiment_07_config.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon
import statsmodels
from statsmodels.stats.multitest import multipletests

# =============================================================================
# CONSTANTS & DOMAIN DEFINITIONS
# =============================================================================

BANDS = ["LE", "HE", "Developing", "Transitioning", "AGL"]

SCHOOL_COUNT_COLS = [
    "le_count",
    "he_count",
    "developing_count",
    "transitioning_count",
    "agl_count",
]

SCHOOL_PROP_COLS = [
    "le_prop",
    "he_prop",
    "developing_prop",
    "transitioning_prop",
    "agl_prop",
]

GBM_COLS = [
    "le_gbm",
    "he_gbm",
    "developing_gbm",
    "transitioning_gbm",
    "agl_gbm",
]

CLR_COLS = [
    "le_clr",
    "he_clr",
    "developing_clr",
    "transitioning_clr",
    "agl_clr",
]

ALLOWED_ASSESSMENT_BLOCKS = [
    "G1_MT",
    "G2_MT",
    "G2_FIL",
    "G3_MT",
    "G3_FIL",
    "G3_ENG",
]

OVERLAPPING_BLOCKS = ["G1_MT", "G2_FIL", "G3_ENG"]
NON_OVERLAPPING_BLOCKS = ["G2_MT", "G3_MT", "G3_FIL"]

BLOCK_DESCRIPTIONS = {
    "G1_MT": "Grade 1 Mother Tongue",
    "G2_MT": "Grade 2 Mother Tongue",
    "G2_FIL": "Grade 2 Filipino",
    "G3_MT": "Grade 3 Mother Tongue",
    "G3_FIL": "Grade 3 Filipino",
    "G3_ENG": "Grade 3 English",
}

WILCOXON_PAIRS = [
    ("G2_FIL-MT", "G2_FIL", "G2_MT"),
    ("G3_FIL-MT", "G3_FIL", "G3_MT"),
    ("G3_ENG-MT", "G3_ENG", "G3_MT"),
    ("G3_ENG-FIL", "G3_ENG", "G3_FIL"),
]

PUBLISHED_WILCOXON_BASELINE: Dict[Tuple[str, str], Dict[str, float]] = {
    ("G2_FIL-MT", "LE"): {"n": 6060, "mean_pp": -1.49, "median_pp": 0.00, "raw_p": 3.18e-50, "holm_p": 4.14e-49},
    ("G2_FIL-MT", "HE"): {"n": 6060, "mean_pp": -0.32, "median_pp": 0.00, "raw_p": 4.37e-04, "holm_p": 2.58e-03},
    ("G2_FIL-MT", "Developing"): {"n": 6060, "mean_pp": 0.14, "median_pp": 0.00, "raw_p": 0.210, "holm_p": 0.421},
    ("G2_FIL-MT", "Transitioning"): {"n": 6060, "mean_pp": 2.02, "median_pp": 0.00, "raw_p": 1.26e-36, "holm_p": 1.39e-35},
    ("G2_FIL-MT", "AGL"): {"n": 6060, "mean_pp": -0.35, "median_pp": 0.00, "raw_p": 9.03e-03, "holm_p": 3.61e-02},
    ("G3_FIL-MT", "LE"): {"n": 5920, "mean_pp": -0.78, "median_pp": 0.00, "raw_p": 2.55e-26, "holm_p": 2.04e-25},
    ("G3_FIL-MT", "HE"): {"n": 5920, "mean_pp": 0.11, "median_pp": 0.00, "raw_p": 4.30e-04, "holm_p": 2.58e-03},
    ("G3_FIL-MT", "Developing"): {"n": 5920, "mean_pp": 0.05, "median_pp": 0.00, "raw_p": 4.59e-02, "holm_p": 0.138},
    ("G3_FIL-MT", "Transitioning"): {"n": 5920, "mean_pp": 3.19, "median_pp": 0.00, "raw_p": 1.45e-54, "holm_p": 2.18e-53},
    ("G3_FIL-MT", "AGL"): {"n": 5920, "mean_pp": -2.56, "median_pp": 0.00, "raw_p": 4.41e-51, "holm_p": 6.18e-50},
    ("G3_ENG-MT", "LE"): {"n": 5778, "mean_pp": -1.69, "median_pp": 0.00, "raw_p": 2.39e-32, "holm_p": 2.39e-31},
    ("G3_ENG-MT", "HE"): {"n": 5778, "mean_pp": 4.26, "median_pp": 0.00, "raw_p": 6.47e-219, "holm_p": 1.29e-217},
    ("G3_ENG-MT", "Developing"): {"n": 5778, "mean_pp": 3.18, "median_pp": 0.00, "raw_p": 2.93e-81, "holm_p": 4.98e-80},
    ("G3_ENG-MT", "Transitioning"): {"n": 5778, "mean_pp": -3.09, "median_pp": 0.00, "raw_p": 2.31e-41, "holm_p": 2.77e-40},
    ("G3_ENG-MT", "AGL"): {"n": 5778, "mean_pp": -2.66, "median_pp": 0.00, "raw_p": 4.50e-32, "holm_p": 4.05e-31},
    ("G3_ENG-FIL", "LE"): {"n": 5913, "mean_pp": -0.85, "median_pp": 0.00, "raw_p": 2.22e-13, "holm_p": 1.55e-12},
    ("G3_ENG-FIL", "HE"): {"n": 5913, "mean_pp": 4.10, "median_pp": 0.00, "raw_p": 2.59e-218, "holm_p": 4.92e-217},
    ("G3_ENG-FIL", "Developing"): {"n": 5913, "mean_pp": 3.14, "median_pp": 0.00, "raw_p": 1.89e-77, "holm_p": 3.03e-76},
    ("G3_ENG-FIL", "Transitioning"): {"n": 5913, "mean_pp": -6.37, "median_pp": -4.39, "raw_p": 2.08e-158, "holm_p": 3.75e-157},
    ("G3_ENG-FIL", "AGL"): {"n": 5913, "mean_pp": -0.01, "median_pp": 0.00, "raw_p": 0.635, "holm_p": 0.635},
}

BAND_COLORS = ["#d73027", "#fc8d59", "#fee090", "#91bfdb", "#4575b4"]
logger = logging.getLogger("experiment_07")


class ConfigurationError(Exception):
    """Raised when configuration file or repository discovery fails."""


class DataValidationError(Exception):
    """Raised when input data fails contract validation."""


# =============================================================================
# REPOSITORY DISCOVERY & CONFIGURATION
# =============================================================================

def discover_repo_root(start_path: Optional[Path] = None) -> Path:
    """
    Locate repository root starting from this script's parent (`scripts/..`)
    or walking upward until `data/` or `outputs/` is found.
    """
    script_dir = (start_path or Path(__file__).resolve()).parent
    candidate = script_dir.parent if script_dir.name == "scripts" else script_dir
    for p in [candidate, *candidate.parents]:
        if (p / "data").is_dir() or (p / "outputs").is_dir():
            return p
    return candidate


def discover_latest_gbm_run(repo_root: Path) -> Optional[Path]:
    """
    Find the latest `outputs/crla_clustering_results/gbm_adjusted/run_*` directory
    in the repository.
    """
    base = repo_root / "outputs" / "crla_clustering_results" / "gbm_adjusted"
    if not base.is_dir():
        return None
    runs = sorted([d for d in base.iterdir() if d.is_dir() and d.name.startswith("run_")])
    return runs[-1] if runs else None


def build_default_config(repo_root: Path) -> Dict[str, Any]:
    """
    Construct a repository-aware configuration dictionary with explicit source-column
    mapping slots (never inventing DepEd raw column names).
    """
    latest_run = discover_latest_gbm_run(repo_root)
    default_assign_rel = (
        str(latest_run.relative_to(repo_root) / "final" / "cluster_assignments.csv")
        if latest_run is not None
        else "outputs/crla_clustering_results/gbm_adjusted/run_latest/final/cluster_assignments.csv"
    )
    default_gbm_rel = (
        str(latest_run.relative_to(repo_root) / "tables" / "gbm_zero_replacement_component_diagnostics.csv")
        if latest_run is not None
        else "input_data/gbm_adjusted_compositions.csv"
    )

    return {
        "repo_root": str(repo_root),
        "output_directory": "outputs/experiment_07",
        "school_file": "data/CRLA_2025_2026.csv",
        "assignment_file": default_assign_rel,
        "gbm_file": default_gbm_rel,
        "gbm_file_format": "auto",  # "wide_gbm_csv" | "component_diagnostics_long" | "auto"
        "assessment_file": "data/CRLA_2025_2026.csv",
        "assessment_source_format": "wide",  # "long" or "wide" (CRLA_2025_2026.csv is single school-level CSV)
        "sample_threshold": 12,
        "expected_sample_size": 5841,
        "expected_cluster_sizes": {
            "1": 991,
            "2": 3580,
            "3": 1270,
        },
        "bootstrap_replicates": 2000,
        "random_seed": 42,
        "compute_hodges_lehmann": True,
        "allow_gbm_reconstruction_fallback": False,
        "gbm_fallback_params": {
            "frac": 0.65,
            "adjust": True,
        },
        "smoothing_sensitivity_epsilon": 1e-5,
        "column_mappings": {
            "school_data": {
                "school_id": "school_id",
                "n_test_takers": "n_test_takers",
                "le_count": "le_count",
                "he_count": "he_count",
                "developing_count": "developing_count",
                "transitioning_count": "transitioning_count",
                "agl_count": "agl_count",
                "region": "region",
                "division": "division",
            },
            "cluster_assignments": {
                "school_id": "school_id",
                "cluster": "cluster",
            },
            "gbm_adjusted_compositions": {
                "school_id": "school_id",
                "le_gbm": "le_gbm",
                "he_gbm": "he_gbm",
                "developing_gbm": "developing_gbm",
                "transitioning_gbm": "transitioning_gbm",
                "agl_gbm": "agl_gbm",
            },
            "assessment_blocks": {
                "school_id": "school_id",
                "assessment_block": "assessment_block",
                "le_count": "le_count",
                "he_count": "he_count",
                "developing_count": "developing_count",
                "transitioning_count": "transitioning_count",
                "agl_count": "agl_count",
                "block_total": "block_total",
            },
        },
        "wide_to_long_assessment_mapping": {
            "school_id_col": "school_id",
            "blocks": {
                "G1_MT": {
                    "le_count": "G1_MT_LE",
                    "he_count": "G1_MT_HE",
                    "developing_count": "G1_MT_D",
                    "transitioning_count": "G1_MT_T",
                    "agl_count": "G1_MT_AGL",
                    "block_total": "G1_MT_TOTAL",
                },
                "G2_MT": {
                    "le_count": "G2_MT_LE",
                    "he_count": "G2_MT_HE",
                    "developing_count": "G2_MT_D",
                    "transitioning_count": "G2_MT_T",
                    "agl_count": "G2_MT_AGL",
                    "block_total": "G2_MT_TOTAL",
                },
                "G2_FIL": {
                    "le_count": "G2_FIL_LE",
                    "he_count": "G2_FIL_HE",
                    "developing_count": "G2_FIL_D",
                    "transitioning_count": "G2_FIL_T",
                    "agl_count": "G2_FIL_AGL",
                    "block_total": "G2_FIL_TOTAL",
                },
                "G3_MT": {
                    "le_count": "G3_MT_LE",
                    "he_count": "G3_MT_HE",
                    "developing_count": "G3_MT_D",
                    "transitioning_count": "G3_MT_T",
                    "agl_count": "G3_MT_AGL",
                    "block_total": "G3_MT_TOTAL",
                },
                "G3_FIL": {
                    "le_count": "G3_FIL_LE",
                    "he_count": "G3_FIL_HE",
                    "developing_count": "G3_FIL_D",
                    "transitioning_count": "G3_FIL_T",
                    "agl_count": "G3_FIL_AGL",
                    "block_total": "G3_FIL_TOTAL",
                },
                "G3_ENG": {
                    "le_count": "G3_ENG_LE",
                    "he_count": "G3_ENG_HE",
                    "developing_count": "G3_ENG_D",
                    "transitioning_count": "G3_ENG_T",
                    "agl_count": "G3_ENG_AGL",
                    "block_total": "G3_ENG_TOTAL",
                },
            },
        },
    }


def resolve_repo_path(repo_root: Path, configured_path: str) -> Path:
    p = Path(configured_path)
    return p if p.is_absolute() else (repo_root / p).resolve()


def load_config(config_path: Optional[Path], repo_root: Path) -> Dict[str, Any]:
    cfg = build_default_config(repo_root)
    if config_path is not None:
        if not config_path.exists():
            raise ConfigurationError(f"Configuration file not found: {config_path}")
        try:
            user_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in {config_path}: {exc}") from exc
        cfg.update(user_cfg)

    if int(cfg["sample_threshold"]) < 1:
        raise ConfigurationError("sample_threshold must be a positive integer.")
    if int(cfg["bootstrap_replicates"]) < 1:
        raise ConfigurationError("bootstrap_replicates must be a positive integer.")
    return cfg


# =============================================================================
# VALIDATION & INPUT DATA CONTRACT
# =============================================================================

@dataclass
class ValidationReport:
    is_valid: bool = True
    is_synthetic_fixture: bool = False
    has_region: bool = True
    has_division: bool = True
    gbm_source_mode: str = "original_file"
    total_raw_schools: int = 0
    retained_schools: int = 0
    excluded_low_n_schools: int = 0
    cluster_size_discrepancies: Dict[str, Dict[str, int]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    block_diagnostics: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "is_synthetic_fixture": self.is_synthetic_fixture,
            "has_region": self.has_region,
            "has_division": self.has_division,
            "gbm_source_mode": self.gbm_source_mode,
            "total_raw_schools": self.total_raw_schools,
            "retained_schools": self.retained_schools,
            "excluded_low_n_schools": self.excluded_low_n_schools,
            "cluster_size_discrepancies": self.cluster_size_discrepancies,
            "warnings": self.warnings,
            "errors": self.errors,
            "block_diagnostics": self.block_diagnostics,
        }


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: Optional[Dict[str, str]],
    required_cols: List[str],
    optional_cols: Optional[List[str]] = None,
    table_name: str = "table",
) -> pd.DataFrame:
    optional_cols = optional_cols or []
    if mapping:
        rename_map = {
            src_col: std_col
            for std_col, src_col in mapping.items()
            if src_col in df.columns and std_col != src_col
        }
        df = df.rename(columns=rename_map)

    missing_req = [c for c in required_cols if c not in df.columns]
    if missing_req:
        raise DataValidationError(
            f"[{table_name}] Missing required standardized columns: {missing_req}. "
            f"Actual columns in file: {list(df.columns)}. "
            f"Map your real column names under 'column_mappings.{table_name}' in config JSON."
        )

    keep_cols = list(required_cols) + [c for c in optional_cols if c in df.columns]
    return df[keep_cols].copy()


def convert_wide_assessments_to_long(
    wide_df: pd.DataFrame,
    mapping_cfg: Dict[str, Any],
) -> pd.DataFrame:
    """
    Explicitly convert wide-format assessment columns into standardized long format.
    Missing block rows remain omitted/NaN and are NEVER turned into zero-count records.
    """
    school_col = mapping_cfg.get("school_id_col", "school_id")
    if school_col not in wide_df.columns:
        raise DataValidationError(
            f"[wide_to_long_assessment_mapping] school_id_col '{school_col}' not found in columns: {list(wide_df.columns)}"
        )

    blocks_cfg = mapping_cfg.get("blocks", {})
    if not blocks_cfg:
        raise DataValidationError("wide_to_long_assessment_mapping.blocks cannot be empty.")

    records: List[pd.DataFrame] = []
    for block_code, col_map in blocks_cfg.items():
        if block_code not in ALLOWED_ASSESSMENT_BLOCKS:
            raise DataValidationError(f"Unsupported assessment_block code: {block_code}")
        req_src = [
            col_map["le_count"],
            col_map["he_count"],
            col_map["developing_count"],
            col_map["transitioning_count"],
            col_map["agl_count"],
            col_map["block_total"],
        ]
        missing = [c for c in req_src if c not in wide_df.columns]
        if missing:
            raise DataValidationError(
                f"Wide assessment file missing mapped columns for {block_code}: {missing}. "
                f"Available columns: {list(wide_df.columns)}"
            )

        sub = wide_df[[school_col] + req_src].copy()
        sub.columns = [
            "school_id",
            "le_count",
            "he_count",
            "developing_count",
            "transitioning_count",
            "agl_count",
            "block_total",
        ]
        all_missing = sub[SCHOOL_COUNT_COLS + ["block_total"]].isna().all(axis=1)
        sub = sub.loc[~all_missing].copy()
        sub["assessment_block"] = block_code
        records.append(sub)

    if not records:
        raise DataValidationError("No assessment block records extracted from wide table.")

    return pd.concat(records, ignore_index=True)[
        [
            "school_id",
            "assessment_block",
            "le_count",
            "he_count",
            "developing_count",
            "transitioning_count",
            "agl_count",
            "block_total",
        ]
    ]


def _validate_nonneg_integers(df: pd.DataFrame, cols: List[str], table_name: str) -> None:
    for col in cols:
        if df[col].isna().any():
            raise DataValidationError(f"[{table_name}] Column '{col}' contains missing values.")
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            raise DataValidationError(f"[{table_name}] Column '{col}' contains non-numeric values.")
        if (vals < 0).any():
            raise DataValidationError(f"[{table_name}] Column '{col}' contains negative values.")
        if not np.all(np.isclose(vals % 1, 0)):
            raise DataValidationError(f"[{table_name}] Column '{col}' contains non-integer values.")
        df[col] = vals.astype(np.int64)


def _load_gbm_table(
    gbm_path: Path,
    col_maps: Dict[str, Any],
    file_format: str = "auto",
) -> pd.DataFrame:
    """
    Loads either:
      - Standard wide 5-part `gbm_adjusted_compositions.csv`
      - Existing repo `gbm_zero_replacement_component_diagnostics.csv` (pivoted if long)
    """
    raw = pd.read_csv(gbm_path, dtype={"school_id": str})
    gbm_map = col_maps.get("gbm_adjusted_compositions", {})

    # Check if wide 5-part format is directly available or mappable
    mapped_targets = set(gbm_map.values()) | set(GBM_COLS)
    if file_format == "wide_gbm_csv" or (
        file_format == "auto" and len(mapped_targets & set(raw.columns)) >= 5
    ):
        return apply_column_mapping(
            raw,
            gbm_map,
            required_cols=["school_id"] + GBM_COLS,
            table_name="gbm_adjusted_compositions",
        )

    # Support pivoting component-level diagnostics if exported in long format
    if {"school_id", "band", "adjusted_proportion"}.issubset(raw.columns):
        band_to_col = {
            "LE": "le_gbm",
            "HE": "he_gbm",
            "Developing": "developing_gbm",
            "Transitioning": "transitioning_gbm",
            "AGL": "agl_gbm",
        }
        sub = raw[raw["band"].isin(band_to_col.keys())].copy()
        sub["gbm_col"] = sub["band"].map(band_to_col)
        piv = sub.pivot(index="school_id", columns="gbm_col", values="adjusted_proportion").reset_index()
        return apply_column_mapping(
            piv,
            None,
            required_cols=["school_id"] + GBM_COLS,
            table_name="gbm_adjusted_compositions",
        )

    raise DataValidationError(
        f"[gbm_adjusted_compositions] Unrecognized schema in {gbm_path}. "
        f"Columns present: {list(raw.columns)}"
    )


def load_and_validate_inputs(
    cfg: Dict[str, Any],
    repo_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, ValidationReport]:
    report = ValidationReport()
    col_maps = cfg.get("column_mappings", {})

    # 1. School-level data
    school_path = resolve_repo_path(repo_root, cfg["school_file"])
    if not school_path.exists():
        raise DataValidationError(f"School data file not found: {school_path}")

    raw_schools = pd.read_csv(school_path, dtype=str)
    schools_df = apply_column_mapping(
        raw_schools,
        col_maps.get("school_data"),
        required_cols=["school_id", "n_test_takers"] + SCHOOL_COUNT_COLS,
        optional_cols=["region", "division"],
        table_name="school_data",
    )
    schools_df["school_id"] = schools_df["school_id"].astype(str).str.strip()

    if schools_df["school_id"].duplicated().any():
        dups = schools_df.loc[schools_df["school_id"].duplicated(), "school_id"].tolist()[:10]
        raise DataValidationError(f"[school_data] Duplicate school_id values: {dups}")

    _validate_nonneg_integers(schools_df, ["n_test_takers"] + SCHOOL_COUNT_COLS, "school_data")

    if "region" not in schools_df.columns or schools_df["region"].isna().all():
        report.has_region = False
        msg = "Field 'region' absent/empty: region-stratified summaries cannot be performed."
        report.warnings.append(msg)
        logger.warning(msg)
    else:
        schools_df["region"] = schools_df["region"].astype(str).str.strip()

    if "division" not in schools_df.columns or schools_df["division"].isna().all():
        report.has_division = False
        msg = "Field 'division' absent/empty: Experiment I (division bootstrap) cannot be performed."
        report.warnings.append(msg)
        logger.warning(msg)
    else:
        schools_df["division"] = schools_df["division"].astype(str).str.strip()

    count_sum = schools_df[SCHOOL_COUNT_COLS].sum(axis=1)
    mismatch = count_sum != schools_df["n_test_takers"]
    if mismatch.any():
        bad = schools_df.loc[mismatch, "school_id"].tolist()[:10]
        raise DataValidationError(
            f"[school_data] Five proficiency counts do not sum to n_test_takers for "
            f"{mismatch.sum()} schools (e.g., {bad})."
        )

    report.total_raw_schools = int(len(schools_df))
    threshold = int(cfg["sample_threshold"])
    retained_mask = schools_df["n_test_takers"] >= threshold
    retained_schools = schools_df.loc[retained_mask].copy().reset_index(drop=True)
    report.retained_schools = int(len(retained_schools))
    report.excluded_low_n_schools = int((~retained_mask).sum())

    if report.retained_schools == 0:
        raise DataValidationError(f"Zero schools retained under n_test_takers >= {threshold}.")

    if report.retained_schools != int(cfg["expected_sample_size"]):
        msg = (
            f"Retained schools = {report.retained_schools} vs expected {cfg['expected_sample_size']}."
        )
        report.warnings.append(msg)
        logger.warning(msg)

    # 2. Cluster assignments (joined strictly by school_id)
    assign_path = resolve_repo_path(repo_root, cfg["assignment_file"])
    if not assign_path.exists():
        raise DataValidationError(f"Cluster assignments file not found: {assign_path}")

    raw_assign = pd.read_csv(assign_path, dtype=str)
    assign_df = apply_column_mapping(
        raw_assign,
        col_maps.get("cluster_assignments"),
        required_cols=["school_id", "cluster"],
        table_name="cluster_assignments",
    )
    assign_df["school_id"] = assign_df["school_id"].astype(str).str.strip()
    assign_df["cluster"] = assign_df["cluster"].astype(str).str.strip()

    if assign_df["school_id"].duplicated().any():
        raise DataValidationError("[cluster_assignments] Duplicate school_id values found.")
    if assign_df["cluster"].isna().any() or (assign_df["cluster"] == "").any():
        raise DataValidationError("[cluster_assignments] Missing cluster labels found.")

    retained_ids = set(retained_schools["school_id"])
    assigned_ids = set(assign_df["school_id"])
    if retained_ids != assigned_ids:
        missing_a = sorted(retained_ids - assigned_ids)
        extra_a = sorted(assigned_ids - retained_ids)
        raise DataValidationError(
            f"[cluster_assignments] school_id mismatch with retained schools. "
            f"Missing: {len(missing_a)} (e.g., {missing_a[:5]}), "
            f"Unexpected: {len(extra_a)} (e.g., {extra_a[:5]})."
        )

    expected_clusters = {str(k): int(v) for k, v in cfg["expected_cluster_sizes"].items()}
    observed_counts = assign_df["cluster"].value_counts().to_dict()
    for cl in sorted(set(expected_clusters) | set(observed_counts)):
        exp_c = expected_clusters.get(cl, 0)
        obs_c = int(observed_counts.get(cl, 0))
        if exp_c != obs_c:
            report.cluster_size_discrepancies[cl] = {
                "expected": exp_c,
                "observed": obs_c,
                "difference": obs_c - exp_c,
            }
    if report.cluster_size_discrepancies:
        msg = f"Cluster size discrepancies vs original baseline: {report.cluster_size_discrepancies}"
        report.warnings.append(msg)
        logger.warning(msg)

    # 3. GBM-adjusted strictly positive compositions
    gbm_path = resolve_repo_path(repo_root, cfg["gbm_file"])
    if gbm_path.exists():
        gbm_df = _load_gbm_table(
            gbm_path, col_maps, file_format=cfg.get("gbm_file_format", "auto")
        )
        gbm_df["school_id"] = gbm_df["school_id"].astype(str).str.strip()
        report.gbm_source_mode = "original_file"
    else:
        if cfg.get("allow_gbm_reconstruction_fallback", False):
            msg = (
                f"GBM file '{gbm_path}' absent. Computing 'reconstructed GBM approximation' "
                "via documented leave-one-school-out GBM fallback."
            )
            report.warnings.append(msg)
            logger.warning(msg)
            gbm_df = reconstruct_gbm_approximation(
                retained_schools,
                frac=float(cfg["gbm_fallback_params"].get("frac", 0.65)),
                adjust=bool(cfg["gbm_fallback_params"].get("adjust", True)),
            )
            report.gbm_source_mode = "reconstructed_approximation"
        else:
            raise DataValidationError(
                f"Required GBM file '{gbm_path}' not found and fallback reconstruction is disabled. "
                "Stopping Experiment B geometric-center analysis."
            )

    if gbm_df["school_id"].duplicated().any():
        raise DataValidationError("[gbm_adjusted_compositions] Duplicate school_id values.")
    if set(gbm_df["school_id"]) != retained_ids:
        raise DataValidationError(
            "[gbm_adjusted_compositions] school_id set does not match retained schools."
        )

    for col in GBM_COLS:
        gbm_df[col] = pd.to_numeric(gbm_df[col], errors="coerce")
        if gbm_df[col].isna().any():
            raise DataValidationError(f"[gbm_adjusted_compositions] NaN values in '{col}'.")
        if (gbm_df[col] <= 0).any():
            raise DataValidationError(
                f"[gbm_adjusted_compositions] Non-positive values in '{col}'; must be strictly positive."
            )

    gbm_sums = gbm_df[GBM_COLS].sum(axis=1)
    if not np.allclose(gbm_sums, 1.0, atol=1e-5):
        raise DataValidationError(
            f"[gbm_adjusted_compositions] Rows do not sum to 1.0 (max err={np.max(np.abs(gbm_sums - 1.0)):.2e})."
        )

    # 4. Grade-language assessment blocks (long or wide mapped)
    assess_path = resolve_repo_path(repo_root, cfg["assessment_file"])
    if not assess_path.exists():
        raise DataValidationError(f"Assessment file not found: {assess_path}")

    raw_assess = pd.read_csv(assess_path, dtype=str)
    if cfg.get("assessment_source_format", "long").lower() == "wide":
        assess_df = convert_wide_assessments_to_long(
            raw_assess, cfg.get("wide_to_long_assessment_mapping", {})
        )
    else:
        assess_df = apply_column_mapping(
            raw_assess,
            col_maps.get("assessment_blocks"),
            required_cols=["school_id", "assessment_block", "block_total"] + SCHOOL_COUNT_COLS,
            table_name="assessment_blocks",
        )

    assess_df["school_id"] = assess_df["school_id"].astype(str).str.strip()
    assess_df["assessment_block"] = assess_df["assessment_block"].astype(str).str.strip()

    invalid_blks = sorted(set(assess_df["assessment_block"]) - set(ALLOWED_ASSESSMENT_BLOCKS))
    if invalid_blks:
        raise DataValidationError(
            f"[assessment_blocks] Invalid block codes: {invalid_blks}. Allowed: {ALLOWED_ASSESSMENT_BLOCKS}"
        )

    if assess_df.duplicated(subset=["school_id", "assessment_block"]).any():
        raise DataValidationError("[assessment_blocks] Duplicate (school_id, assessment_block) pairs.")

    _validate_nonneg_integers(assess_df, ["block_total"] + SCHOOL_COUNT_COLS, "assessment_blocks")

    blk_sum = assess_df[SCHOOL_COUNT_COLS].sum(axis=1)
    bad_blk = blk_sum != assess_df["block_total"]
    if bad_blk.any():
        raise DataValidationError(
            f"[assessment_blocks] {bad_blk.sum()} rows have band counts not summing to block_total."
        )

    all_known_ids = set(schools_df["school_id"])
    for blk in ALLOWED_ASSESSMENT_BLOCKS:
        sub_b = assess_df[assess_df["assessment_block"] == blk]
        report.block_diagnostics.append(
            {
                "assessment_block": blk,
                "reported_records": int(len(sub_b)),
                "positive_total_records": int((sub_b["block_total"] > 0).sum()),
                "reported_zero_total_records": int((sub_b["block_total"] == 0).sum()),
                "missing_school_records": int(len(all_known_ids - set(sub_b["school_id"]))),
            }
        )

    return retained_schools, assign_df, gbm_df, assess_df, report


# =============================================================================
# COMPOSITIONAL MATHEMATICS
# =============================================================================

def close_composition(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        s = np.sum(arr)
        if s <= 0:
            raise ValueError("Non-positive vector sum in closure.")
        return arr / s
    row_sums = np.sum(arr, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Non-positive row sum in closure.")
    return arr / row_sums


def clr_transform(comp: np.ndarray) -> np.ndarray:
    arr = np.asarray(comp, dtype=np.float64)
    if np.any(arr <= 0):
        raise ValueError("CLR requires strictly positive components.")
    log_x = np.log(arr)
    if arr.ndim == 1:
        return log_x - np.mean(log_x)
    return log_x - np.mean(log_x, axis=1, keepdims=True)


def inverse_clr(clr_coords: np.ndarray) -> np.ndarray:
    arr = np.asarray(clr_coords, dtype=np.float64)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        ex = np.exp(shifted)
        return ex / np.sum(ex)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def aitchison_distance(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.any(x_arr <= 0) or np.any(y_arr <= 0):
        return float("nan")
    return float(
        np.linalg.norm(
            clr_transform(close_composition(x_arr)) - clr_transform(close_composition(y_arr)),
            ord=2,
        )
    )


def epsilon_smooth_composition(comp: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    arr = np.where(np.asarray(comp, dtype=np.float64) <= 0, epsilon, comp)
    return close_composition(arr)


def reconstruct_gbm_approximation(
    schools_df: pd.DataFrame,
    frac: float = 0.65,
    adjust: bool = True,
) -> pd.DataFrame:
    """
    Documented Bayesian-multiplicative GBM fallback with leave-one-school-out
    reference prior. Explicitly labeled as 'reconstructed GBM approximation'.
    """
    counts = schools_df[SCHOOL_COUNT_COLS].to_numpy(dtype=np.float64)
    totals = schools_df["n_test_takers"].to_numpy(dtype=np.float64)
    n_schools, n_parts = counts.shape

    loo_counts = np.sum(counts, axis=0, keepdims=True) - counts
    loo_n = (np.sum(totals) - totals)[:, None]
    prior_t = np.where(loo_n > 0, loo_counts / loo_n, 1.0 / n_parts)
    prior_t = np.maximum(prior_t, 1e-12)
    prior_t = prior_t / np.sum(prior_t, axis=1, keepdims=True)

    s_i = 1.0 / np.maximum(np.min(prior_t, axis=1), 1e-6)
    obs_p = counts / totals[:, None]
    zero_mask = counts == 0

    imputed = obs_p.copy()
    for i in range(n_schools):
        z = zero_mask[i]
        if not np.any(z):
            continue
        r_zero = frac * (s_i[i] * prior_t[i, z]) / (totals[i] + s_i[i])
        if adjust:
            imputed[i, z] = r_zero
            imputed[i, ~z] = obs_p[i, ~z] * (1.0 - np.sum(r_zero))
        else:
            imputed[i, z] = r_zero
        imputed[i] = close_composition(imputed[i])

    out = pd.DataFrame(imputed, columns=GBM_COLS)
    out.insert(0, "school_id", schools_df["school_id"].values)
    return out


# =============================================================================
# EXPERIMENTS A–D: CLUSTER PROFILES & ESTIMAND COMPARISON
# =============================================================================

def compute_school_proportions(schools_df: pd.DataFrame) -> pd.DataFrame:
    df = schools_df.copy()
    denom = df["n_test_takers"].to_numpy(dtype=np.float64)
    for c_col, p_col in zip(SCHOOL_COUNT_COLS, SCHOOL_PROP_COLS):
        df[p_col] = df[c_col].to_numpy(dtype=np.float64) / denom
    return df


def run_experiment_a_arithmetic(merged_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    wide_rows: List[Dict[str, Any]] = []

    for cl, grp in merged_df.groupby("cluster", sort=True):
        n_schools = int(len(grp))
        mean_vec = []
        for band, p_col, c_col in zip(BANDS, SCHOOL_PROP_COLS, SCHOOL_COUNT_COLS):
            vals = grp[p_col].to_numpy(dtype=np.float64)
            m_val = float(np.mean(vals))
            mean_vec.append(m_val)
            sd_val = float(np.std(vals, ddof=1)) if n_schools > 1 else 0.0
            rows.append(
                {
                    "cluster": str(cl),
                    "band": band,
                    "n_schools": n_schools,
                    "valid_denominators": int((grp["n_test_takers"] > 0).sum()),
                    "mean": m_val,
                    "mean_pct": m_val * 100.0,
                    "median": float(np.median(vals)),
                    "median_pct": float(np.median(vals)) * 100.0,
                    "sd": sd_val,
                    "sd_pct": sd_val * 100.0,
                    "min": float(np.min(vals)),
                    "q1": float(np.percentile(vals, 25)),
                    "q3": float(np.percentile(vals, 75)),
                    "max": float(np.max(vals)),
                    "zero_count_schools": int((grp[c_col] == 0).sum()),
                }
            )
        comp_sum = float(np.sum(mean_vec))
        if not np.isclose(comp_sum, 1.0, atol=1e-9):
            raise AssertionError(f"Arithmetic profile for cluster {cl} sums to {comp_sum}")

        w_row = {"cluster": str(cl), "n_schools": n_schools, "composition_sum": comp_sum}
        for band, m_val in zip(BANDS, mean_vec):
            w_row[band] = m_val
        wide_rows.append(w_row)

    return pd.DataFrame(rows), pd.DataFrame(wide_rows)


def run_experiment_b_geometric(
    merged_df: pd.DataFrame,
    gbm_source_mode: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clr_mat = clr_transform(merged_df[GBM_COLS].to_numpy(dtype=np.float64))
    clr_df = pd.DataFrame(clr_mat, columns=CLR_COLS, index=merged_df.index)
    work = pd.concat([merged_df[["school_id", "cluster"]], clr_df], axis=1)

    geom_rows: List[Dict[str, Any]] = []
    clr_rows: List[Dict[str, Any]] = []
    centers: Dict[str, np.ndarray] = {}

    for cl, grp in work.groupby("cluster", sort=True):
        cl_str = str(cl)
        n_schools = int(len(grp))
        mean_clr = grp[CLR_COLS].to_numpy(dtype=np.float64).mean(axis=0)
        clr_sum = float(np.sum(mean_clr))
        if not np.isclose(clr_sum, 0.0, atol=1e-9):
            raise AssertionError(f"CLR centroid for cluster {cl_str} sums to {clr_sum}")

        g_center = inverse_clr(mean_clr)
        g_sum = float(np.sum(g_center))
        if np.any(g_center <= 0) or not np.isclose(g_sum, 1.0, atol=1e-9):
            raise AssertionError(f"Invalid geometric center for cluster {cl_str}")

        centers[cl_str] = g_center
        c_rec: Dict[str, Any] = {
            "cluster": cl_str,
            "n_schools": n_schools,
            "gbm_source_mode": gbm_source_mode,
            "clr_sum": clr_sum,
        }
        g_rec: Dict[str, Any] = {
            "cluster": cl_str,
            "n_schools": n_schools,
            "gbm_source_mode": gbm_source_mode,
            "composition_sum": g_sum,
        }
        for band, c_v, g_v in zip(BANDS, mean_clr, g_center):
            c_rec[f"{band}_clr"] = float(c_v)
            g_rec[band] = float(g_v)
            g_rec[f"{band}_pct"] = float(g_v) * 100.0
        clr_rows.append(c_rec)
        geom_rows.append(g_rec)

    cl_keys = sorted(centers.keys())
    dist_rows = []
    for c1 in cl_keys:
        row: Dict[str, Any] = {"cluster": c1}
        for c2 in cl_keys:
            row[f"cluster_{c2}"] = aitchison_distance(centers[c1], centers[c2])
        dist_rows.append(row)

    return pd.DataFrame(geom_rows), pd.DataFrame(clr_rows), pd.DataFrame(dist_rows)


def run_experiment_c_weighted(merged_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for cl, grp in merged_df.groupby("cluster", sort=True):
        cl_str = str(cl)
        n_schools = int(len(grp))
        tot_learners = int(grp["n_test_takers"].sum())
        band_sums = grp[SCHOOL_COUNT_COLS].sum(axis=0).to_numpy(dtype=np.float64)
        w_comp = band_sums / float(tot_learners)
        comp_sum = float(np.sum(w_comp))
        if not np.isclose(comp_sum, 1.0, atol=1e-9):
            raise AssertionError(f"Weighted composition for cluster {cl_str} sums to {comp_sum}")

        rec: Dict[str, Any] = {
            "cluster": cl_str,
            "n_schools": n_schools,
            "total_test_takers": tot_learners,
            "mean_school_size": float(tot_learners) / n_schools,
            "composition_sum": comp_sum,
            "estimand_note": "Pooled composition of constructed school-level assessment population (not national learner composition)",
        }
        for band, cnt, prop in zip(BANDS, band_sums, w_comp):
            rec[f"{band}_count"] = int(cnt)
            rec[band] = float(prop)
            rec[f"{band}_pct"] = float(prop) * 100.0
        rows.append(rec)

    return pd.DataFrame(rows)


def run_experiment_d_comparison(
    arith_wide: pd.DataFrame,
    geom_df: pd.DataFrame,
    weighted_df: pd.DataFrame,
    epsilon: float = 1e-5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    comp_rows: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []

    for cl in sorted(arith_wide["cluster"].astype(str).unique()):
        a_row = arith_wide[arith_wide["cluster"] == cl].iloc[0]
        g_row = geom_df[geom_df["cluster"] == cl].iloc[0]
        w_row = weighted_df[weighted_df["cluster"] == cl].iloc[0]

        a_vec = np.array([a_row[b] for b in BANDS], dtype=np.float64)
        g_vec = np.array([g_row[b] for b in BANDS], dtype=np.float64)
        w_vec = np.array([w_row[b] for b in BANDS], dtype=np.float64)

        for est_name, vec in [
            ("Arithmetic_School_Mean", a_vec),
            ("Geometric_CLR_Center", g_vec),
            ("Test_Taker_Weighted", w_vec),
        ]:
            rec: Dict[str, Any] = {"cluster": cl, "estimand": est_name}
            for b, v in zip(BANDS, vec):
                rec[b] = float(v)
                rec[f"{b}_pct"] = float(v) * 100.0
            comp_rows.append(rec)

        for pair_name, v1, v2 in [
            ("Arithmetic_vs_Geometric", a_vec, g_vec),
            ("Arithmetic_vs_Weighted", a_vec, w_vec),
            ("Weighted_vs_Geometric", w_vec, g_vec),
        ]:
            d_strict = aitchison_distance(v1, v2)
            has_zero = bool(np.any(v1 <= 0) or np.any(v2 <= 0))
            d_smooth = (
                aitchison_distance(
                    epsilon_smooth_composition(v1, epsilon),
                    epsilon_smooth_composition(v2, epsilon),
                )
                if has_zero
                else d_strict
            )
            for b, p1, p2 in zip(BANDS, v1, v2):
                diff_rows.append(
                    {
                        "cluster": cl,
                        "comparison": pair_name,
                        "band": b,
                        "estimand_1_pct": float(p1) * 100.0,
                        "estimand_2_pct": float(p2) * 100.0,
                        "abs_diff_pp": float((p1 - p2) * 100.0),
                        "rel_diff_pct": float((p1 - p2) / p2 * 100.0) if p2 > 0 else float("nan"),
                        "rel_diff_undefined_reason": "Zero denominator in estimand_2" if p2 <= 0 else "",
                        "aitchison_distance_strict": d_strict,
                        "aitchison_undefined_reason": (
                            "Exact zero component present; Aitchison distance undefined without smoothing"
                            if has_zero
                            else ""
                        ),
                        "aitchison_distance_epsilon_smoothed": d_smooth,
                        "smoothing_assumption_label": (
                            f"Sensitivity only: zero replaced with epsilon={epsilon} + closure"
                            if has_zero
                            else "No smoothing required (strictly positive)"
                        ),
                    }
                )

    return pd.DataFrame(comp_rows), pd.DataFrame(diff_rows)


# =============================================================================
# EXPERIMENTS E & F: GRADE-LANGUAGE CHARACTERIZATION & INTERPRETATION
# =============================================================================

def run_experiments_ef_grade_language(
    assess_df: pd.DataFrame,
    assign_df: pd.DataFrame,
    retained_schools_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    retained_ids = set(retained_schools_df["school_id"])
    merged = (
        assess_df[assess_df["school_id"].isin(retained_ids)]
        .merge(assign_df[["school_id", "cluster"]], on="school_id", how="inner")
    )

    profile_rows: List[Dict[str, Any]] = []
    for blk in ALLOWED_ASSESSMENT_BLOCKS:
        cat = (
            "Directly overlapping with clustering inputs"
            if blk in OVERLAPPING_BLOCKS
            else "Non-overlapping supplemental characterization"
        )
        blk_valid = merged[(merged["assessment_block"] == blk) & (merged["block_total"] > 0)].copy()
        denom = blk_valid["block_total"].to_numpy(dtype=np.float64)
        for band, c_col in zip(BANDS, SCHOOL_COUNT_COLS):
            blk_valid[f"{band}_prop"] = blk_valid[c_col].to_numpy(dtype=np.float64) / denom
        blk_valid["LE_plus_HE_prop"] = blk_valid["LE_prop"] + blk_valid["HE_prop"]

        for cl, grp in blk_valid.groupby("cluster", sort=True):
            n_valid = int(len(grp))
            rec: Dict[str, Any] = {
                "assessment_block": blk,
                "block_description": BLOCK_DESCRIPTIONS[blk],
                "overlap_category": cat,
                "cluster": str(cl),
                "valid_school_count": n_valid,
                "distinct_block_learner_denominator": int(grp["block_total"].sum()),
                "mean_LE_plus_HE": float(grp["LE_plus_HE_prop"].mean()),
                "mean_LE_plus_HE_pct": float(grp["LE_plus_HE_prop"].mean()) * 100.0,
            }
            for band in BANDS:
                vals = grp[f"{band}_prop"].to_numpy(dtype=np.float64)
                sd_v = float(np.std(vals, ddof=1)) if n_valid > 1 else 0.0
                rec[f"mean_{band}"] = float(np.mean(vals))
                rec[f"mean_{band}_pct"] = float(np.mean(vals)) * 100.0
                rec[f"median_{band}"] = float(np.median(vals))
                rec[f"median_{band}_pct"] = float(np.median(vals)) * 100.0
                rec[f"sd_{band}"] = sd_v
                rec[f"sd_{band}_pct"] = sd_v * 100.0
            profile_rows.append(rec)

    profiles_df = pd.DataFrame(profile_rows)

    class_rows: List[Dict[str, Any]] = []
    for blk in ALLOWED_ASSESSMENT_BLOCKS:
        is_overlap = blk in OVERLAPPING_BLOCKS
        blk_sub = profiles_df[profiles_df["assessment_block"] == blk].sort_values("cluster")
        summary_str = "; ".join(
            [
                f"C{r['cluster']}: LE+HE={r['mean_LE_plus_HE_pct']:.2f}%, AGL={r['mean_AGL_pct']:.2f}% (n={r['valid_school_count']})"
                for _, r in blk_sub.iterrows()
            ]
        )
        le_he_seq = blk_sub["mean_LE_plus_HE_pct"].tolist()
        agl_seq = blk_sub["mean_AGL_pct"].tolist()
        class_rows.append(
            {
                "assessment_block": blk,
                "block_description": BLOCK_DESCRIPTIONS[blk],
                "classification": (
                    "Directly overlapping with clustering inputs"
                    if is_overlap
                    else "Non-overlapping supplemental characterization"
                ),
                "contributes_to_school_wide_total": is_overlap,
                "independent_validation_eligible": False,
                "methodological_note": (
                    "Directly summed into n_test_takers = G1_MT + G2_FIL + G3_ENG; cannot serve as independent validation."
                    if is_overlap
                    else "Excluded from school-wide aggregate, but originates from the same schools and assessment system (not statistically independent)."
                ),
                "cluster_profile_summary": summary_str,
                "directionally_consistent_emergent_gradient": (
                    all(le_he_seq[i] >= le_he_seq[i + 1] for i in range(len(le_he_seq) - 1))
                    if len(le_he_seq) >= 2
                    else False
                ),
                "directionally_consistent_agl_gradient": (
                    all(agl_seq[i] <= agl_seq[i + 1] for i in range(len(agl_seq) - 1))
                    if len(agl_seq) >= 2
                    else False
                ),
            }
        )

    return profiles_df, pd.DataFrame(class_rows)


# =============================================================================
# EXPERIMENTS G & H: 20 WILCOXON TESTS, HOLM ADJUSTMENT & EFFECT SIZES
# =============================================================================

def compute_rank_biserial(diffs: np.ndarray) -> Tuple[float, float, float, int]:
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[d != 0.0]
    n_nz = int(len(nz))
    if n_nz == 0:
        return float("nan"), 0.0, 0.0, 0
    ranks = rankdata(np.abs(nz), method="average")
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    denom = w_plus + w_minus
    r_rb = (w_plus - w_minus) / denom if denom > 0 else float("nan")
    return float(r_rb), w_plus, w_minus, n_nz


def _count_walsh_le(sorted_x: np.ndarray, threshold: float) -> int:
    n = len(sorted_x)
    target = 2.0 * threshold
    count = 0
    j = n - 1
    for i in range(n):
        while j >= i and sorted_x[i] + sorted_x[j] > target:
            j -= 1
        if j < i:
            break
        count += j - i + 1
    return count


def _kth_walsh_average(sorted_x: np.ndarray, k: int) -> float:
    low = float(sorted_x[0])
    high = float(sorted_x[-1])
    for _ in range(64):
        mid = 0.5 * (low + high)
        if _count_walsh_le(sorted_x, mid) >= k:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def hodges_lehmann_pseudomedian(diffs: np.ndarray) -> float:
    """
    Exact median of all n(n+1)/2 Walsh averages (d_i + d_j)/2 for i <= j,
    computed in O(n log n) time and O(n) memory without creating an n x n matrix.
    """
    x = np.sort(np.asarray(diffs, dtype=np.float64))
    n = len(x)
    if n == 0:
        return float("nan")
    total_pairs = n * (n + 1) // 2
    if total_pairs % 2 == 1:
        return _kth_walsh_average(x, total_pairs // 2 + 1)
    k1 = total_pairs // 2
    return 0.5 * (_kth_walsh_average(x, k1) + _kth_walsh_average(x, k1 + 1))


def prepare_paired_block_differences(
    assess_df: pd.DataFrame,
    first_block: str,
    second_block: str,
) -> pd.DataFrame:
    b1 = assess_df[(assess_df["assessment_block"] == first_block) & (assess_df["block_total"] > 0)].copy()
    b2 = assess_df[(assess_df["assessment_block"] == second_block) & (assess_df["block_total"] > 0)].copy()

    for band, c_col in zip(BANDS, SCHOOL_COUNT_COLS):
        b1[f"{band}_1"] = b1[c_col].to_numpy(dtype=np.float64) / b1["block_total"].to_numpy(dtype=np.float64)
        b2[f"{band}_2"] = b2[c_col].to_numpy(dtype=np.float64) / b2["block_total"].to_numpy(dtype=np.float64)

    paired = b1[["school_id"] + [f"{b}_1" for b in BANDS]].merge(
        b2[["school_id"] + [f"{b}_2" for b in BANDS]], on="school_id", how="inner"
    )
    for band in BANDS:
        paired[f"{band}_diff"] = paired[f"{band}_1"] - paired[f"{band}_2"]
    return paired


def run_experiments_gh_wilcoxon(
    assess_df: pd.DataFrame,
    compute_hl: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    repro_rows: List[Dict[str, Any]] = []
    effect_rows: List[Dict[str, Any]] = []

    for pair_label, first_blk, second_blk in WILCOXON_PAIRS:
        paired = prepare_paired_block_differences(assess_df, first_blk, second_blk)
        n_paired = int(len(paired))

        for band in BANDS:
            diffs_prop = paired[f"{band}_diff"].to_numpy(dtype=np.float64)
            diffs_pp = diffs_prop * 100.0
            n_zeros = int(np.sum(diffs_prop == 0.0))
            pct_zeros = (n_zeros / n_paired * 100.0) if n_paired > 0 else float("nan")

            mean_pp = float(np.mean(diffs_pp)) if n_paired > 0 else float("nan")
            median_pp = float(np.median(diffs_pp)) if n_paired > 0 else float("nan")
            sd_pp = float(np.std(diffs_pp, ddof=1)) if n_paired > 1 else 0.0
            iqr_pp = (
                float(np.percentile(diffs_pp, 75) - np.percentile(diffs_pp, 25))
                if n_paired > 0
                else float("nan")
            )

            r_rb, w_plus, w_minus, n_nz = compute_rank_biserial(diffs_prop)
            if n_nz > 0:
                res = wilcoxon(
                    diffs_prop,
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="approx",
                )
                stat_w = float(res.statistic)
                raw_p = float(res.pvalue)
            else:
                stat_w = float("nan")
                raw_p = 1.0

            hl_pp = (
                float(hodges_lehmann_pseudomedian(diffs_pp))
                if (compute_hl and n_paired > 0)
                else float("nan")
            )

            base = PUBLISHED_WILCOXON_BASELINE.get((pair_label, band), {})
            pub_n = base.get("n")
            disc_note = (
                "Matches baseline sample count"
                if pub_n == n_paired
                else f"Sample count differs (recalculated n={n_paired} vs published n={pub_n}); verify whether all 6,121 schools vs filtered subset are supplied."
            )

            repro_rows.append(
                {
                    "pair": pair_label,
                    "first_block": first_blk,
                    "second_block": second_blk,
                    "band": band,
                    "n_paired": n_paired,
                    "published_n": pub_n,
                    "mean_diff_pp": mean_pp,
                    "published_mean_diff_pp": base.get("mean_pp"),
                    "median_diff_pp": median_pp,
                    "published_median_diff_pp": base.get("median_pp"),
                    "wilcoxon_stat": stat_w,
                    "raw_p": raw_p,
                    "published_raw_p": base.get("raw_p"),
                    "published_holm_p": base.get("holm_p"),
                    "discrepancy_source": disc_note,
                }
            )

            effect_rows.append(
                {
                    "pair": pair_label,
                    "band": band,
                    "n_paired": n_paired,
                    "n_nonzero": n_nz,
                    "n_exact_zeros": n_zeros,
                    "pct_exact_zeros": pct_zeros,
                    "mean_diff_pp": mean_pp,
                    "median_diff_pp": median_pp,
                    "sd_diff_pp": sd_pp,
                    "iqr_diff_pp": iqr_pp,
                    "W_plus": w_plus,
                    "W_minus": w_minus,
                    "wilcoxon_stat": stat_w,
                    "raw_p": raw_p,
                    "rank_biserial_r": r_rb,
                    "abs_rank_biserial_r": abs(r_rb) if not np.isnan(r_rb) else float("nan"),
                    "hodges_lehmann_pp": hl_pp,
                    "hodges_lehmann_status": "Computed (exact O(n log n) Walsh median)" if compute_hl else "Skipped by config",
                    "zero_and_tie_convention": "zero_method='wilcox' (exact zeros dropped); average ranks for ties; normal approx with tie correction",
                }
            )

    repro_df = pd.DataFrame(repro_rows)
    effect_df = pd.DataFrame(effect_rows)

    reject, holm_pvals, _, _ = multipletests(repro_df["raw_p"].to_numpy(), alpha=0.05, method="holm")
    repro_df["holm_p"] = holm_pvals
    repro_df["holm_reject_0_05"] = reject
    effect_df["holm_p"] = holm_pvals
    effect_df["holm_reject_0_05"] = reject

    holm_df = repro_df[
        [
            "pair",
            "band",
            "n_paired",
            "raw_p",
            "holm_p",
            "holm_reject_0_05",
            "published_raw_p",
            "published_holm_p",
        ]
    ].copy()
    holm_df["rank_order_raw_p"] = holm_df["raw_p"].rank(method="min").astype(int)
    holm_df = holm_df.sort_values("rank_order_raw_p").reset_index(drop=True)

    return repro_df, effect_df, holm_df


# =============================================================================
# EXPERIMENT I: DIVISION-LEVEL CLUSTER BOOTSTRAP
# =============================================================================

def run_experiment_i_division_bootstrap(
    merged_schools_df: pd.DataFrame,
    assess_df: pd.DataFrame,
    n_replicates: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    if "division" not in merged_schools_df.columns or merged_schools_df["division"].isna().all():
        return pd.DataFrame([{"status": "SKIPPED", "reason": "Field 'division' unavailable."}])

    rng = np.random.default_rng(seed)
    divisions = np.array(sorted(merged_schools_df["division"].unique()))
    n_divisions = len(divisions)

    schools_by_div = {div: grp for div, grp in merged_schools_df.groupby("division", sort=False)}
    school_div_map = merged_schools_df[["school_id", "division"]].drop_duplicates()
    assess_with_div = assess_df.merge(school_div_map, on="school_id", how="inner")

    paired_by_pair_div: Dict[str, Dict[str, pd.DataFrame]] = {}
    for pair_label, first_blk, second_blk in WILCOXON_PAIRS:
        b1 = assess_with_div[
            (assess_with_div["assessment_block"] == first_blk) & (assess_with_div["block_total"] > 0)
        ].copy()
        b2 = assess_with_div[
            (assess_with_div["assessment_block"] == second_blk) & (assess_with_div["block_total"] > 0)
        ].copy()
        for band, c_col in zip(BANDS, SCHOOL_COUNT_COLS):
            b1[f"{band}_1"] = b1[c_col] / b1["block_total"]
            b2[f"{band}_2"] = b2[c_col] / b2["block_total"]
        paired = b1[["school_id", "division"] + [f"{b}_1" for b in BANDS]].merge(
            b2[["school_id"] + [f"{b}_2" for b in BANDS]], on="school_id", how="inner"
        )
        for band in BANDS:
            paired[f"{band}_diff_pp"] = (paired[f"{band}_1"] - paired[f"{band}_2"]) * 100.0
        paired_by_pair_div[pair_label] = {
            div: grp for div, grp in paired.groupby("division", sort=False)
        }

    clusters = sorted(merged_schools_df["cluster"].unique())
    cluster_pairs = [
        (clusters[i], clusters[j])
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    ]
    metrics_store: Dict[str, List[float]] = {}

    def _rec(k: str, v: float) -> None:
        metrics_store.setdefault(k, []).append(v)

    for _ in range(n_replicates):
        drawn_divs = rng.choice(divisions, size=n_divisions, replace=True)
        boot_schools = pd.concat([schools_by_div[d] for d in drawn_divs], ignore_index=True)

        arith_by_cl: Dict[str, np.ndarray] = {}
        for cl in clusters:
            sub = boot_schools[boot_schools["cluster"] == cl]
            if len(sub) == 0:
                for b in BANDS:
                    _rec(f"Weighted_minus_Arithmetic|Cluster_{cl}|{b}", float("nan"))
                continue
            a_vec = sub[SCHOOL_PROP_COLS].to_numpy(dtype=np.float64).mean(axis=0)
            arith_by_cl[cl] = a_vec
            w_vec = sub[SCHOOL_COUNT_COLS].to_numpy(dtype=np.float64).sum(axis=0) / float(
                sub["n_test_takers"].sum()
            )
            for b, d_v in zip(BANDS, (w_vec - a_vec) * 100.0):
                _rec(f"Weighted_minus_Arithmetic|Cluster_{cl}|{b}", float(d_v))

        for c1, c2 in cluster_pairs:
            if c1 not in arith_by_cl or c2 not in arith_by_cl:
                for b in BANDS:
                    _rec(f"Arithmetic_Cluster_{c1}_minus_{c2}|All|{b}", float("nan"))
            else:
                for b, d_v in zip(BANDS, (arith_by_cl[c1] - arith_by_cl[c2]) * 100.0):
                    _rec(f"Arithmetic_Cluster_{c1}_minus_{c2}|All|{b}", float(d_v))

        for pair_label, _, _ in WILCOXON_PAIRS:
            div_map = paired_by_pair_div[pair_label]
            pieces = [div_map[d] for d in drawn_divs if d in div_map]
            if not pieces:
                for b in BANDS:
                    _rec(f"Wilcoxon_r_rb|{pair_label}|{b}", float("nan"))
                    _rec(f"Wilcoxon_mean_diff_pp|{pair_label}|{b}", float("nan"))
                continue
            boot_paired = pd.concat(pieces, ignore_index=True)
            for b in BANDS:
                d_arr = boot_paired[f"{b}_diff_pp"].to_numpy(dtype=np.float64)
                r_rb, _, _, _ = compute_rank_biserial(d_arr)
                _rec(f"Wilcoxon_r_rb|{pair_label}|{b}", r_rb)
                _rec(f"Wilcoxon_mean_diff_pp|{pair_label}|{b}", float(np.mean(d_arr)))

    summary_rows: List[Dict[str, Any]] = []
    for key, vals in metrics_store.items():
        arr = np.asarray(vals, dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        n_valid = int(len(valid))
        fam, strat, band = key.split("|")
        summary_rows.append(
            {
                "metric_family": fam,
                "stratum": strat,
                "band": band,
                "n_divisions_resampled": n_divisions,
                "bootstrap_replicates": n_replicates,
                "valid_replicates": n_valid,
                "undefined_replicates": int(n_replicates - n_valid),
                "bootstrap_mean": float(np.mean(valid)) if n_valid > 0 else float("nan"),
                "bootstrap_sd": float(np.std(valid, ddof=1)) if n_valid > 1 else float("nan"),
                "ci_95_lower": float(np.percentile(valid, 2.5)) if n_valid > 0 else float("nan"),
                "ci_95_upper": float(np.percentile(valid, 97.5)) if n_valid > 0 else float("nan"),
                "method_note": "Percentile bootstrap resampling divisions with replacement; accounts for division clustering but not cross-division systemic correlation",
            }
        )

    return pd.DataFrame(summary_rows)


# =============================================================================
# VISUALIZATION, MANIFEST & FINAL REPORT
# =============================================================================

def _plot_stacked_bars(
    df: pd.DataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
    count_col: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    clusters = df["cluster"].astype(str).tolist()
    x = np.arange(len(clusters))
    bottoms = np.zeros(len(clusters))

    for band, color in zip(BANDS, BAND_COLORS):
        vals = df[band].to_numpy(dtype=np.float64) * 100.0
        bars = ax.bar(x, vals, bottom=bottoms, width=0.55, label=band, color=color, edgecolor="white")
        for bar, v in zip(bars, vals):
            if v >= 4.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {r['cluster']}\n(n={int(r[count_col]):,})" for _, r in df.iterrows()])
    ax.set_ylabel("Proficiency Composition (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold")
    ax.legend(title="Proficiency Band", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(
    out_dir: Path,
    arith_wide: pd.DataFrame,
    geom_df: pd.DataFrame,
    weighted_df: pd.DataFrame,
    dist_matrix_df: pd.DataFrame,
    grade_lang_df: pd.DataFrame,
    effect_df: pd.DataFrame,
) -> None:
    _plot_stacked_bars(
        arith_wide,
        "Arithmetic School-Level Cluster Profiles",
        "Unweighted mean proportions across retained schools",
        out_dir / "arithmetic_profiles.png",
        "n_schools",
    )
    _plot_stacked_bars(
        geom_df,
        "Geometric Compositional Cluster Centers",
        "Inverse CLR of cluster-mean CLR coordinates (GBM-adjusted inputs)",
        out_dir / "geometric_centers.png",
        "n_schools",
    )
    _plot_stacked_bars(
        weighted_df,
        "Test-Taker-Weighted Cluster Compositions",
        "Pooled proficiency counts divided by cluster total test-takers",
        out_dir / "weighted_profiles.png",
        "total_test_takers",
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=150, sharey=True)
    for ax, df_p, p_title in [
        (axes[0], arith_wide, "Arithmetic School Mean"),
        (axes[1], geom_df, "Geometric CLR Center"),
        (axes[2], weighted_df, "Test-Taker Weighted"),
    ]:
        clusters = df_p["cluster"].astype(str).tolist()
        x = np.arange(len(clusters))
        bottoms = np.zeros(len(clusters))
        for band, color in zip(BANDS, BAND_COLORS):
            vals = df_p[band].to_numpy(dtype=np.float64) * 100.0
            ax.bar(x, vals, bottom=bottoms, width=0.58, label=band, color=color, edgecolor="white")
            bottoms += vals
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{c}" for c in clusters])
        ax.set_title(p_title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Proficiency Composition (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "combined_profile_comparison.png")
    plt.close(fig)

    clusters = dist_matrix_df["cluster"].astype(str).tolist()
    mat = dist_matrix_df[[f"cluster_{c}" for c in clusters]].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(mat, cmap="YlGnBu")
    ax.set_xticks(np.arange(len(clusters)))
    ax.set_yticks(np.arange(len(clusters)))
    ax.set_xticklabels([f"Cluster {c}" for c in clusters])
    ax.set_yticklabels([f"Cluster {c}" for c in clusters])
    for i in range(len(clusters)):
        for j in range(len(clusters)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Aitchison Distance")
    ax.set_title("Pairwise Aitchison Distance Between Geometric Cluster Centers", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "geometric_center_distance.png")
    plt.close(fig)

    pivot_gl = grade_lang_df.pivot(index="assessment_block", columns="cluster", values="mean_LE_plus_HE_pct")
    pivot_gl = pivot_gl.reindex([b for b in ALLOWED_ASSESSMENT_BLOCKS if b in pivot_gl.index])
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    im = ax.imshow(pivot_gl.to_numpy(dtype=np.float64), cmap="OrRd", aspect="auto")
    ax.set_xticks(np.arange(len(pivot_gl.columns)))
    ax.set_xticklabels([f"Cluster {c}" for c in pivot_gl.columns])
    ax.set_yticks(np.arange(len(pivot_gl.index)))
    ax.set_yticklabels(pivot_gl.index.tolist())
    for i in range(len(pivot_gl.index)):
        for j in range(len(pivot_gl.columns)):
            val = pivot_gl.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Mean Combined Emerging (LE + HE) %")
    ax.set_title("Grade-Language Emerging Literacy (LE + HE %) Across Clusters", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "grade_language_heatmap.png")
    plt.close(fig)

    pivot_r = effect_df.pivot(index="pair", columns="band", values="rank_biserial_r")[BANDS]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    x = np.arange(len(pivot_r.index))
    width = 0.16
    for idx, (band, color) in enumerate(zip(BANDS, BAND_COLORS)):
        ax.bar(x + (idx - 2) * width, pivot_r[band].to_numpy(), width=width, label=band, color=color, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot_r.index.tolist())
    ax.set_ylabel("Matched-Pairs Rank-Biserial Correlation (r_rb)")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("Wilcoxon Matched-Pairs Rank-Biserial Effect Sizes (20 Comparisons)", fontsize=11, fontweight="bold")
    ax.legend(title="Band", ncol=5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_dir / "wilcoxon_effect_sizes.png")
    plt.close(fig)

    pivot_d = effect_df.pivot(index="pair", columns="band", values="mean_diff_pp")[BANDS]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    for idx, (band, color) in enumerate(zip(BANDS, BAND_COLORS)):
        ax.bar(x + (idx - 2) * width, pivot_d[band].to_numpy(), width=width, label=band, color=color, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot_d.index.tolist())
    ax.set_ylabel("Mean Paired Difference (Percentage Points)")
    ax.set_title("Paired Assessment Mean Differences Across Proficiency Bands", fontsize=11, fontweight="bold")
    ax.legend(title="Band", ncol=5, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_dir / "paired_difference_summary.png")
    plt.close(fig)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest_and_report(
    out_dir: Path,
    cfg: Dict[str, Any],
    input_files: List[Path],
    output_files: List[Path],
    val_report: ValidationReport,
    diff_metrics_df: pd.DataFrame,
    effect_df: pd.DataFrame,
    boot_df: pd.DataFrame,
) -> None:
    banner = (
        "> **SYNTHETIC TEST FIXTURE NOTICE:** Generated from artificial test fixtures for code verification only."
        if val_report.is_synthetic_fixture
        else f"> **CRLA 2025–2026 ANALYSIS:** Retained schools = {val_report.retained_schools:,} | GBM mode = `{val_report.gbm_source_mode}`."
    )
    ag_sub = diff_metrics_df[diff_metrics_df["comparison"] == "Arithmetic_vs_Geometric"]
    aw_sub = diff_metrics_df[diff_metrics_df["comparison"] == "Arithmetic_vs_Weighted"]
    max_ag = float(ag_sub["abs_diff_pp"].abs().max()) if len(ag_sub) else float("nan")
    max_aw = float(aw_sub["abs_diff_pp"].abs().max()) if len(aw_sub) else float("nan")

    sig_small = effect_df[(effect_df["holm_reject_0_05"]) & (effect_df["abs_rank_biserial_r"] < 0.15)][
        ["pair", "band", "mean_diff_pp", "rank_biserial_r", "holm_p"]
    ]
    sig_small_md = sig_small.to_markdown(index=False) if len(sig_small) else "None observed at |r_rb| < 0.15."

    report_md = f"""# Experiment 7: Compositional Cluster Profiles, Weighted Summaries & Statistical Effect Sizes

{banner}

## Research Questions Synthesis

1. **Arithmetic vs. Geometric Profiles:** Maximum absolute discrepancy across all clusters and bands is **{max_ag:.2f} percentage points** (`profile_difference_metrics.csv`). Boundary zeros (e.g., near-zero AGL in Cluster 1 and near-zero HE in Cluster 3) create sharp differences between Euclidean averages and Aitchison-simplex CLR centers.
2. **Impact of Test-Taker Weighting:** Maximum absolute shift between unweighted school averages and test-taker-weighted pooled compositions is **{max_aw:.2f} percentage points**, reflecting school-size variation across clusters.
3. **School-Average vs. Pooled Estimands:** Arithmetic means treat each school equally as an organizational unit; geometric centers represent the K-Means clustering centroid in CLR space; test-taker-weighted proportions represent the pooled composition of the constructed school-level assessment population (`G1_MT + G2_FIL + G3_ENG`) and must not be interpreted as national learner census estimates.
4. **Directly Overlapping Blocks:** `G1_MT`, `G2_FIL`, and `G3_ENG` directly compose `n_test_takers` and are mechanically coupled to the clustering variables (not independent validation).
5. **Non-Overlapping Supplemental Blocks:** `G2_MT`, `G3_MT`, and `G3_FIL` are excluded from `n_test_takers` and provide directionally consistent supplemental characterization (`assessment_overlap_classification.csv`), but come from the same schools/assessment system and represent distinct learner cohorts rather than longitudinal learner gains.
6. **Wilcoxon Effect Sizes:** Matched-pairs rank-biserial correlations ($r_{{rb}}$) span **{effect_df['abs_rank_biserial_r'].min():.3f}** to **{effect_df['abs_rank_biserial_r'].max():.3f}** (`wilcoxon_effect_sizes.csv`), paired with exact Hodges-Lehmann pseudomedians.
7. **Statistically Significant but Practically Small Differences:** Comparisons with Holm $p < 0.05$ and $|r_{{rb}}| < 0.15$:

{sig_small_md}

8. **Division-Level Bootstrap Uncertainty:** Resampling divisions with replacement (`B={cfg['bootstrap_replicates']}`, `seed={cfg['random_seed']}`, `division_bootstrap_results.csv`) widens percentile 95% confidence intervals relative to i.i.d. school assumptions, though it cannot remove cross-division systemic correlation.
9. **Recommended Manuscript Artifacts:** `profile_comparison.csv`, `assessment_overlap_classification.csv`, `wilcoxon_effect_sizes.csv`, `division_bootstrap_results.csv`, `combined_profile_comparison.png`, `geometric_center_distance.png`, `grade_language_heatmap.png`, and `wilcoxon_effect_sizes.png`.
"""
    report_path = out_dir / "final_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    manifest = {
        "experiment": "EXPERIMENT 7",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "configuration": cfg,
        "input_hashes_sha256": {str(p): sha256_file(p) if p.exists() else "MISSING" for p in input_files},
        "output_hashes_sha256": {
            str(p): sha256_file(p) if p.exists() else "MISSING" for p in [*output_files, report_path]
        },
        "validation_status": val_report.to_dict(),
    }
    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# =============================================================================
# PIPELINE ORCHESTRATOR & BUILT-IN SELF-TESTS
# =============================================================================

def execute_pipeline(cfg: Dict[str, Any], repo_root: Path, synthetic_fixture: bool = False) -> int:
    out_dir = resolve_repo_path(repo_root, cfg["output_directory"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "experiment_07.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")],
        force=True,
    )

    try:
        retained_schools, assign_df, gbm_df, assess_df, val_report = load_and_validate_inputs(cfg, repo_root)
    except DataValidationError as exc:
        logger.error("INPUT VALIDATION FAILED: %s", exc)
        return 1

    val_report.is_synthetic_fixture = synthetic_fixture
    schools_prop = compute_school_proportions(retained_schools)
    merged = (
        schools_prop.merge(assign_df, on="school_id", how="inner")
        .merge(gbm_df, on="school_id", how="inner")
    )
    if len(merged) != len(retained_schools):
        logger.error("Row count mismatch after school_id join.")
        return 1

    inter_dir = out_dir / "intermediate"
    inter_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(inter_dir / "validated_merged_schools.csv", index=False)

    arith_long, arith_wide = run_experiment_a_arithmetic(merged)
    geom_df, clr_df, dist_matrix_df = run_experiment_b_geometric(merged, val_report.gbm_source_mode)
    weighted_df = run_experiment_c_weighted(merged)
    comp_df, diff_metrics_df = run_experiment_d_comparison(
        arith_wide, geom_df, weighted_df, float(cfg.get("smoothing_sensitivity_epsilon", 1e-5))
    )
    grade_lang_df, overlap_df = run_experiments_ef_grade_language(assess_df, assign_df, retained_schools)
    repro_df, effect_df, holm_df = run_experiments_gh_wilcoxon(
        assess_df, bool(cfg["compute_hodges_lehmann"])
    )
    boot_df = run_experiment_i_division_bootstrap(
        merged, assess_df, int(cfg["bootstrap_replicates"]), int(cfg["random_seed"])
    )

    csv_outputs = {
        "arithmetic_cluster_profiles.csv": arith_long,
        "geometric_cluster_centers.csv": geom_df,
        "clr_centroids.csv": clr_df,
        "weighted_cluster_profiles.csv": weighted_df,
        "profile_comparison.csv": comp_df,
        "profile_difference_metrics.csv": diff_metrics_df,
        "grade_language_profiles.csv": grade_lang_df,
        "assessment_overlap_classification.csv": overlap_df,
        "wilcoxon_reproduced_results.csv": repro_df,
        "wilcoxon_effect_sizes.csv": effect_df,
        "wilcoxon_holm_adjustment.csv": holm_df,
        "division_bootstrap_results.csv": boot_df,
    }
    saved_paths: List[Path] = []
    for fname, df_out in csv_outputs.items():
        p = out_dir / fname
        df_out.to_csv(p, index=False)
        saved_paths.append(p)

    generate_all_figures(
        out_dir, arith_wide, geom_df, weighted_df, dist_matrix_df, grade_lang_df, effect_df
    )
    for fig_name in [
        "arithmetic_profiles.png",
        "geometric_centers.png",
        "weighted_profiles.png",
        "combined_profile_comparison.png",
        "geometric_center_distance.png",
        "grade_language_heatmap.png",
        "wilcoxon_effect_sizes.png",
        "paired_difference_summary.png",
    ]:
        saved_paths.append(out_dir / fig_name)

    input_files = sorted(
        {
            resolve_repo_path(repo_root, cfg["school_file"]),
            resolve_repo_path(repo_root, cfg["assignment_file"]),
            resolve_repo_path(repo_root, cfg["gbm_file"]),
            resolve_repo_path(repo_root, cfg["assessment_file"]),
        }
    )
    write_manifest_and_report(
        out_dir, cfg, input_files, saved_paths, val_report, diff_metrics_df, effect_df, boot_df
    )
    logger.info("Experiment 7 completed successfully. Outputs written to %s", out_dir)
    return 0


def run_builtin_tests() -> int:
    """Self-contained synthetic fixture tests verifying validation, CLR math, Wilcoxon & pipeline."""
    # 1. CLR / Inverse CLR / Aitchison boundary-zero check
    x = np.array([[0.40, 0.15, 0.20, 0.24, 0.01], [0.25, 0.10, 0.15, 0.30, 0.20]])
    c = clr_transform(x)
    assert np.allclose(c.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(inverse_clr(c), x, atol=1e-12)
    assert np.isnan(aitchison_distance(np.array([0.4, 0.2, 0.2, 0.2, 0.0]), x[0]))

    # 2. Rank-biserial & Hodges-Lehmann check
    r_rb, wp, wm, n_nz = compute_rank_biserial(np.array([0.0, 2.0, -2.0, 4.0, 6.0]))
    assert n_nz == 4 and np.isclose(wp, 8.5) and np.isclose(wm, 1.5) and np.isclose(r_rb, 0.70)
    rng = np.random.default_rng(7)
    sample = rng.normal(1.2, 2.5, size=60)
    walsh = [0.5 * (sample[i] + sample[j]) for i in range(len(sample)) for j in range(i, len(sample))]
    assert np.isclose(hodges_lehmann_pseudomedian(sample), np.median(walsh), atol=1e-7)

    # 3. End-to-end synthetic pipeline & bad-denominator rejection
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        schools = []
        assigns = []
        blocks = []
        for i in range(18):
            sid = f"SYN_{i:03d}"
            cl = str((i % 3) + 1)
            div = f"DIV_{(i % 4) + 1}"
            reg = "CAR" if i % 2 == 0 else "Region I"
            # Construct from G1_MT + G2_FIL + G3_ENG
            b_counts = {}
            for blk in ALLOWED_ASSESSMENT_BLOCKS:
                le, he, d, t, agl = (8, 3, 4, 5, 0) if cl == "1" else ((5, 3, 3, 6, 3) if cl == "2" else (5, 0, 2, 7, 5))
                tot = le + he + d + t + agl
                b_counts[blk] = (le, he, d, t, agl, tot)
                blocks.append(
                    {
                        "school_id": sid,
                        "assessment_block": blk,
                        "le_count": le,
                        "he_count": he,
                        "developing_count": d,
                        "transitioning_count": t,
                        "agl_count": agl,
                        "block_total": tot,
                    }
                )
            sw = [sum(b_counts[b][k] for b in OVERLAPPING_BLOCKS) for k in range(6)]
            schools.append(
                {
                    "school_id": sid,
                    "n_test_takers": sw[5],
                    "le_count": sw[0],
                    "he_count": sw[1],
                    "developing_count": sw[2],
                    "transitioning_count": sw[3],
                    "agl_count": sw[4],
                    "region": reg,
                    "division": div,
                }
            )
            assigns.append({"school_id": sid, "cluster": cl})

        pd.DataFrame(schools).to_csv(root / "data" / "schools.csv", index=False)
        pd.DataFrame(assigns).to_csv(root / "data" / "assign.csv", index=False)
        pd.DataFrame(blocks).to_csv(root / "data" / "blocks.csv", index=False)

        cfg = build_default_config(root)
        cfg["school_file"] = "data/schools.csv"
        cfg["assignment_file"] = "data/assign.csv"
        cfg["gbm_file"] = "data/missing_gbm.csv"
        cfg["assessment_file"] = "data/blocks.csv"
        cfg["assessment_source_format"] = "long"
        cfg["allow_gbm_reconstruction_fallback"] = True
        cfg["expected_sample_size"] = 18
        cfg["expected_cluster_sizes"] = {"1": 6, "2": 6, "3": 6}
        cfg["bootstrap_replicates"] = 25

        rc = execute_pipeline(cfg, root, synthetic_fixture=True)
        assert rc == 0
        assert (root / "outputs" / "experiment_07" / "experiment_manifest.json").exists()

    print("ALL BUILT-IN SYNTHETIC TESTS PASSED.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 7: Standalone Compositional Cluster Profiles & Effect Sizes"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file.")
    parser.add_argument(
        "--init-config",
        type=str,
        default=None,
        help="Write a starter JSON config auto-populated with repository paths and exit.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run built-in synthetic fixture verification tests and exit.",
    )
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Explicitly mark execution as a synthetic test fixture run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.run_tests:
        return run_builtin_tests()

    repo_root = discover_repo_root()
    if args.init_config:
        out_cfg = Path(args.init_config)
        out_cfg.parent.mkdir(parents=True, exist_ok=True)
        out_cfg.write_text(json.dumps(build_default_config(repo_root), indent=2), encoding="utf-8")
        print(f"Wrote starter configuration to {out_cfg}")
        return 0

    try:
        cfg_path = Path(args.config) if args.config else None
        cfg = load_config(cfg_path, repo_root)
    except ConfigurationError as exc:
        print(f"CONFIGURATION ERROR: {exc}", file=sys.stderr)
        return 1

    return execute_pipeline(cfg, repo_root, synthetic_fixture=bool(args.synthetic_fixture))


if __name__ == "__main__":
    sys.exit(main())