#!/usr/bin/env python3
"""
Phase 04: AGL-Zero Sensitivity and Ward Cluster Overlap Diagnostic
Project: Early Grade Literacy Profiling and Intervention Prioritization in the Philippines

Purpose:
    Targeted boundary-subset and profile-sensitivity diagnostic evaluating:
1. Validation of the authoritative 5,841-school Hellinger K-Means (k=2) cohort.
2. Exact reproduction of the Experiment 06 Ward hierarchical clustering (k=2)
       partition on five-band Hellinger coordinates (H_ij = sqrt(p_ij)), with strict
       tolerance verification against reference results (sizes: 5,052 and 789; ARI: 0.1131).
3. Cross-tabulation of exact AGL-zero status (school_at_grade_level_total == 0)
       against K-Means k=2 membership.
4. Multi-way overlap, strict nesting assertions, and partition agreement between the
       smaller Ward cluster, Hellinger K-Means k=2 clusters, and AGL-zero schools.
5. Descriptive profile sensitivity of K-Means Cluster 1 with and without AGL-zero
       schools (without reclustering), benchmarked against K-Means Cluster 2.
6. Publication-grade diagnostic figures, structured CSV tables, JSON diagnostics,
       and an interpretation summary bound by strict non-overclaiming rules.

Usage:
    python scripts/experiments/descriptive_typology/phase04_agl_zero_ward_sensitivity.py
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


# ---------------------------------------------------------------------------
# Constants & Domain Definitions
# ---------------------------------------------------------------------------

EXPECTED_TOTAL_SCHOOLS = 5841
EXPECTED_KMEANS_COUNTS = {1: 2717, 2: 3124}
REFERENCE_WARD_SIZES_DESC = [5052, 789]
REFERENCE_WARD_KMEANS_ARI = 0.1131

EXPECTED_WARD_SMALL_SIZE = 789
EXPECTED_WARD_SMALL_IN_C1 = 789
EXPECTED_WARD_SMALL_IN_C2 = 0
EXPECTED_TOTAL_AGL_ZERO = 822
EXPECTED_WARD_SMALL_AGL_ZERO = 719
EXPECTED_WARD_SMALL_AGL_POS = 70
EXPECTED_C1_AGL_POS = 1911
EXPECTED_JACCARD_WS_ALL_AGL0 = 0.806054
EXPECTED_JACCARD_WS_C1_AGL0 = 0.820776
JACCARD_TOL = 1e-5

BAND_SPECS: list[tuple[str, str, str]] = [
    ("low_emerging", "Low Emerging", "school_low_emerging_total"),
    ("high_emerging", "High Emerging", "school_high_emerging_total"),
    ("developing", "Developing", "school_developing_total"),
    ("transitioning", "Transitioning", "school_transitioning_total"),
    ("at_grade_level", "At Grade Level", "school_at_grade_level_total"),
]

BAND_KEYS = [b[0] for b in BAND_SPECS]
BAND_LABELS = [b[1] for b in BAND_SPECS]
BAND_COUNT_COLS = [b[2] for b in BAND_SPECS]

DEFAULT_RAW_DATA_REL = Path("data/CRLA_2025_2026.csv")
DEFAULT_ASSIGNMENTS_REL = Path(
    "outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/final/cluster_assignments.csv"
)
DEFAULT_EXP06_SCRIPT_REL = Path(
    "scripts/experiments/final_verification/exp06_ward_cross_method.py"
)
DEFAULT_OUTPUT_BASE_REL = Path(
    "outputs/descriptive_typology/phase04_agl_zero_ward_sensitivity"
)

# Colorblind-safe Okabe-Ito derived palette
PALETTE = {
    "c1": "#D55E00",          # Vermilion: K-Means Cluster 1
    "c1_pos": "#E69F00",      # Amber/Orange: K-Means Cluster 1 (AGL > 0)
    "c2": "#0072B2",          # Blue: K-Means Cluster 2
    "ward_small": "#CC79A7",  # Reddish purple: Smaller Ward Cluster
    "ward_large": "#56B4E9",  # Sky blue: Larger Ward Cluster
    "agl_zero": "#882255",    # Wine: AGL == 0
    "agl_pos": "#44AA99",     # Teal: AGL > 0
    "neutral": "#666666",
}


# ---------------------------------------------------------------------------
# Repository Discovery & Logging Setup
# ---------------------------------------------------------------------------

def discover_repo_root(explicit_root: str | None = None) -> Path:
    """Locate the finalProjRevision repository root from any working directory."""
    if explicit_root is not None:
        candidate = Path(explicit_root).expanduser().resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"Provided --repo-root does not exist: {candidate}")
        return candidate

    search_anchors = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    visited: set[Path] = set()

    for anchor in search_anchors:
        for candidate in [anchor, *anchor.parents]:
            if candidate in visited:
                continue
            visited.add(candidate)
            has_data = (candidate / DEFAULT_RAW_DATA_REL).is_file()
            has_exp06 = (candidate / DEFAULT_EXP06_SCRIPT_REL).is_file()
            has_assign = (candidate / DEFAULT_ASSIGNMENTS_REL).is_file()
            if has_data or (has_exp06 and has_assign):
                return candidate

    raise FileNotFoundError(
        "Could not automatically locate repository root ('finalProjRevision/'). "
        "Checked ancestors of script path and current working directory for "
        f"'{DEFAULT_RAW_DATA_REL}' and '{DEFAULT_EXP06_SCRIPT_REL}'. "
        "Pass --repo-root /path/to/finalProjRevision explicitly."
    )


def create_run_directories(output_base: Path) -> dict[str, Path]:
    """Create non-overwriting timestamped run directory structure."""
    output_base.mkdir(parents=True, exist_ok=True)
    base_stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_base / base_stamp
    suffix = 1
    while run_dir.exists():
        run_dir = output_base / f"{base_stamp}_{suffix:02d}"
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


def configure_logging(log_file: Path) -> logging.Logger:
    """Configure dual console and file logging."""
    logger = logging.getLogger("phase04_agl_zero_ward_sensitivity")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# System Memory Estimation
# ---------------------------------------------------------------------------

def get_available_memory_bytes() -> int | None:
    """Query available physical RAM in bytes using standard library facilities."""
    system = platform.system()
    try:
        if system == "Linux":
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return kb * 1024
        elif system == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                return pages * page_size
    except Exception:
        return None
    return None


def estimate_ward_memory(n_samples: int, n_features: int) -> dict[str, float]:
    """
    Estimate memory footprint for SciPy condensed-distance Ward hierarchical clustering
    without allocating any dense N x N matrix.
    """
    n_pairs = n_samples * (n_samples - 1) // 2
    hellinger_bytes = n_samples * n_features * 8
    condensed_dist_bytes = n_pairs * 8
    linkage_tree_bytes = (n_samples - 1) * 4 * 8
    # SciPy fastcluster/Ward internal workspace (~2.5x condensed vector overhead)
    estimated_peak_bytes = hellinger_bytes + int(condensed_dist_bytes * 2.5) + linkage_tree_bytes

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "n_condensed_pairs": n_pairs,
        "hellinger_matrix_mb": round(hellinger_bytes / (1024 ** 2), 3),
        "condensed_dist_mb": round(condensed_dist_bytes / (1024 ** 2), 3),
        "linkage_tree_mb": round(linkage_tree_bytes / (1024 ** 2), 3),
        "estimated_peak_mb": round(estimated_peak_bytes / (1024 ** 2), 3),
        "estimated_peak_gb": round(estimated_peak_bytes / (1024 ** 3), 5),
    }


# ---------------------------------------------------------------------------
# Inspection of Existing Experiment 06 Script
# ---------------------------------------------------------------------------

def inspect_exp06_script(exp06_path: Path, logger: logging.Logger) -> dict[str, Any]:
    """
    Read and inspect scripts/experiments/final_verification/exp06_ward_cross_method.py
    to verify its exact Ward linkage, cluster-cutting, and row-ordering conventions.
    """
    if not exp06_path.is_file():
        raise FileNotFoundError(
            f"Required Experiment 06 reference script not found: {exp06_path}"
        )

    source_bytes = exp06_path.read_bytes()
    sha256 = hashlib.sha256(source_bytes).hexdigest()
    source_text = source_bytes.decode("utf-8", errors="replace")
    tree = ast.parse(source_text, filename=str(exp06_path))

    calls_found: list[dict[str, Any]] = []
    sort_calls: list[str] = []
    merge_calls: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            if func_name in {"linkage", "cut_tree", "fcluster", "pdist", "AgglomerativeClustering"}:
                kw_summary = {}
                for kw in node.keywords:
                    if kw.arg is not None:
                        try:
                            kw_summary[kw.arg] = ast.literal_eval(kw.value)
                        except Exception:
                            kw_summary[kw.arg] = ast.unparse(kw.value)
                calls_found.append(
                    {
                        "function": func_name,
                        "lineno": getattr(node, "lineno", None),
                        "keywords": kw_summary,
                    }
                )
            elif func_name == "sort_values":
                sort_calls.append(ast.unparse(node))
            elif func_name == "merge":
                merge_calls.append(ast.unparse(node))

    uses_cut_tree = any(c["function"] == "cut_tree" for c in calls_found)
    uses_fcluster = any(c["function"] == "fcluster" for c in calls_found)
    linkage_calls = [c for c in calls_found if c["function"] == "linkage"]

    ward_method = "ward"
    ward_metric = "euclidean"
    for lc in linkage_calls:
        if "method" in lc["keywords"] and isinstance(lc["keywords"]["method"], str):
            ward_method = lc["keywords"]["method"]
        if "metric" in lc["keywords"] and isinstance(lc["keywords"]["metric"], str):
            ward_metric = lc["keywords"]["metric"]

    if uses_cut_tree:
        cut_procedure = "cut_tree"
    elif uses_fcluster:
        cut_procedure = "fcluster"
    else:
        cut_procedure = "cut_tree"

    sorts_by_school_id = any("school_id" in sc for sc in sort_calls)

    inspection = {
        "script_path": str(exp06_path),
        "sha256": sha256,
        "line_count": len(source_text.splitlines()),
        "detected_clustering_calls": calls_found,
        "detected_sort_calls": sort_calls,
        "detected_merge_calls": merge_calls,
        "resolved_ward_method": ward_method,
        "resolved_ward_metric": ward_metric,
        "resolved_cut_procedure": cut_procedure,
        "sorts_by_school_id": sorts_by_school_id,
    }

    logger.info("Inspected Experiment 06 script: %s", exp06_path)
    logger.info("  SHA-256: %s", sha256)
    logger.info(
        "  Resolved Ward conventions: linkage(method=%r, metric=%r), cut=%r, sort_by_school_id=%s",
        ward_method,
        ward_metric,
        cut_procedure,
        sorts_by_school_id,
    )
    return inspection


# ---------------------------------------------------------------------------
# Task 1: Validate the Authoritative Cohort
# ---------------------------------------------------------------------------

def validate_and_load_cohort(
    raw_path: Path,
    assign_path: Path,
    sort_by_school_id: bool,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Load raw CRLA dataset and authoritative k=2 assignments, join one-to-one
    on school_id, and validate every structural constraint.
    """
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw data file not found: {raw_path}")
    if not assign_path.is_file():
        raise FileNotFoundError(f"Assignment file not found: {assign_path}")

    df_raw = pd.read_csv(raw_path)
    df_assign = pd.read_csv(assign_path)

    checks: list[dict[str, Any]] = []

    def record_check(name: str, passed: bool, expected: Any, observed: Any, detail: str) -> None:
        checks.append(
            {
                "check_name": name,
                "passed": bool(passed),
                "expected": str(expected),
                "observed": str(observed),
                "detail": detail,
            }
        )
        level = logging.INFO if passed else logging.ERROR
        logger.log(
            level,
            "[Validation] %s -> %s (expected=%s, observed=%s)",
            name,
            "PASS" if passed else "FAIL",
            expected,
            observed,
        )

    required_raw_cols = ["school_id", "n_test_takers", *BAND_COUNT_COLS]
    missing_raw = [c for c in required_raw_cols if c not in df_raw.columns]
    record_check(
        "raw_required_columns_present",
        len(missing_raw) == 0,
        "All required columns present",
        f"Missing: {missing_raw}" if missing_raw else "OK",
        "Check presence of school_id, n_test_takers, and five proficiency band count columns.",
    )
    if missing_raw:
        raise ValueError(f"Missing required columns in raw data: {missing_raw}")

    required_assign_cols = ["school_id", "cluster_k2"]
    missing_assign = [c for c in required_assign_cols if c not in df_assign.columns]
    record_check(
        "assignment_required_columns_present",
        len(missing_assign) == 0,
        "school_id, cluster_k2",
        f"Missing: {missing_assign}" if missing_assign else "OK",
        "Check presence of school_id and cluster_k2 in assignment file.",
    )
    if missing_assign:
        raise ValueError(f"Missing required columns in assignment file: {missing_assign}")

    # Align school_id dtype cleanly while checking uniqueness
    df_raw = df_raw.copy()
    df_assign = df_assign[["school_id", "cluster_k2"]].copy()

    raw_unique = df_raw["school_id"].nunique(dropna=False) == len(df_raw)
    assign_unique = df_assign["school_id"].nunique(dropna=False) == len(df_assign)
    record_check(
        "raw_school_id_unique",
        raw_unique,
        len(df_raw),
        df_raw["school_id"].nunique(dropna=False),
        "Verify school_id is unique in raw data.",
    )
    record_check(
        "assignment_school_id_unique",
        assign_unique,
        len(df_assign),
        df_assign["school_id"].nunique(dropna=False),
        "Verify school_id is unique in assignment table.",
    )
    if not (raw_unique and assign_unique):
        raise ValueError("Duplicate school_id values detected; cannot perform 1-to-1 join.")

    if df_raw["school_id"].dtype != df_assign["school_id"].dtype:
        df_raw["school_id"] = df_raw["school_id"].astype(str).str.strip()
        df_assign["school_id"] = df_assign["school_id"].astype(str).str.strip()

    # Preserve authoritative assignment table order by default unless exp06 sorts by school_id
    df = pd.merge(
        df_assign,
        df_raw,
        on="school_id",
        how="inner",
        validate="one_to_one",
    )
    if sort_by_school_id:
        df = df.sort_values("school_id", kind="mergesort").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    record_check(
        "one_to_one_join_total_schools",
        len(df) == EXPECTED_TOTAL_SCHOOLS and len(df) == len(df_assign),
        EXPECTED_TOTAL_SCHOOLS,
        len(df),
        "Verify 1-to-1 inner join yields exactly 5,841 schools with zero unmatched assignment rows.",
    )

    # Validate cluster labels strictly equal {1, 2}
    null_clusters = int(df["cluster_k2"].isna().sum())
    record_check(
        "cluster_k2_no_nulls",
        null_clusters == 0,
        0,
        null_clusters,
        "Verify cluster_k2 contains no missing values.",
    )
    df["cluster_k2"] = df["cluster_k2"].astype(int)
    observed_labels = sorted(df["cluster_k2"].unique().tolist())
    record_check(
        "cluster_k2_exact_labels",
        observed_labels == [1, 2],
        [1, 2],
        observed_labels,
        "Verify cluster_k2 labels are strictly 1 and 2.",
    )

    cluster_counts = df["cluster_k2"].value_counts().to_dict()
    c1_count = int(cluster_counts.get(1, 0))
    c2_count = int(cluster_counts.get(2, 0))
    record_check(
        "cluster_1_school_count",
        c1_count == EXPECTED_KMEANS_COUNTS[1],
        EXPECTED_KMEANS_COUNTS[1],
        c1_count,
        "Verify K-Means Cluster 1 contains exactly 2,717 schools.",
    )
    record_check(
        "cluster_2_school_count",
        c2_count == EXPECTED_KMEANS_COUNTS[2],
        EXPECTED_KMEANS_COUNTS[2],
        c2_count,
        "Verify K-Means Cluster 2 contains exactly 3,124 schools.",
    )

    # Validate five band count columns and sum to n_test_takers
    band_df = df[BAND_COUNT_COLS]
    null_band_cells = int(band_df.isna().sum().sum())
    neg_band_cells = int((band_df < 0).sum().sum())
    zero_or_neg_takers = int((df["n_test_takers"] <= 0).sum())
    band_sum = band_df.sum(axis=1)
    max_abs_diff = float(np.max(np.abs(band_sum - df["n_test_takers"])))
    sum_matches = bool(np.allclose(band_sum, df["n_test_takers"], atol=1e-6))

    record_check(
        "band_counts_no_nulls_or_negatives",
        null_band_cells == 0 and neg_band_cells == 0 and zero_or_neg_takers == 0,
        "nulls=0, negatives=0, non_positive_takers=0",
        f"nulls={null_band_cells}, negatives={neg_band_cells}, non_positive_takers={zero_or_neg_takers}",
        "Verify proficiency band counts and n_test_takers are non-null and valid.",
    )
    record_check(
        "five_bands_sum_to_n_test_takers",
        sum_matches,
        "max_abs_diff <= 1e-6",
        f"max_abs_diff={max_abs_diff:.6e}",
        "Verify five proficiency band counts sum to n_test_takers for every school.",
    )

    if not all(c["passed"] for c in checks):
        failed_names = [c["check_name"] for c in checks if not c["passed"]]
        raise RuntimeError(f"Authoritative cohort validation failed on checks: {failed_names}")

    # Compute exact compositions, Hellinger coordinates, and exact-count AGL-zero flag
    counts_mat = df[BAND_COUNT_COLS].to_numpy(dtype=np.float64)
    takers_vec = df["n_test_takers"].to_numpy(dtype=np.float64)
    props_mat = counts_mat / takers_vec[:, None]
    hellinger_mat = np.sqrt(np.clip(props_mat, 0.0, 1.0))

    for idx, (key, _label, count_col) in enumerate(BAND_SPECS):
        df[f"prop_{key}"] = props_mat[:, idx]
        df[f"pct_{key}"] = props_mat[:, idx] * 100.0
        df[f"hellinger_{key}"] = hellinger_mat[:, idx]
        df[f"zero_{key}"] = df[count_col] == 0

    # Task 1 explicit definition: exact count school_at_grade_level_total == 0
    df["agl_zero"] = df["school_at_grade_level_total"] == 0
    df["agl_status"] = np.where(df["agl_zero"], "AGL == 0", "AGL > 0")
    df["kmeans_label"] = df["cluster_k2"].map(
        {1: "K-Means Cluster 1", 2: "K-Means Cluster 2"}
    )

    val_df = pd.DataFrame(checks)
    val_summary = {
        "total_schools": int(len(df)),
        "total_learners": int(df["n_test_takers"].sum()),
        "cluster_1_schools": c1_count,
        "cluster_2_schools": c2_count,
        "agl_zero_total_schools": int(df["agl_zero"].sum()),
        "agl_positive_total_schools": int((~df["agl_zero"]).sum()),
        "all_checks_passed": True,
        "checks": checks,
    }
    return df, val_df, val_summary


# ---------------------------------------------------------------------------
# Task 2: Reproduce Ward k=2 Assignment & Verify Tolerance
# ---------------------------------------------------------------------------

def run_ward_clustering(
    hellinger_mat: np.ndarray,
    method: str = "ward",
    metric: str = "euclidean",
    cut_procedure: str = "cut_tree",
) -> tuple[np.ndarray, np.ndarray]:
    """Run SciPy Ward hierarchical clustering and cut at k=2."""
    Z = linkage(hellinger_mat, method=method, metric=metric)
    if cut_procedure == "fcluster":
        labels = fcluster(Z, t=2, criterion="maxclust").astype(int)
    else:
        labels = cut_tree(Z, n_clusters=2).ravel().astype(int)
    return Z, labels


def reproduce_and_verify_ward(
    df: pd.DataFrame,
    df_raw: pd.DataFrame,
    df_assign: pd.DataFrame,
    exp06_info: dict[str, Any],
    max_memory_gb: float,
    ari_tol: float,
    size_tol: int,
    dirs: dict[str, Path],
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Reproduce Ward k=2 clustering using Experiment 06 conventions.
    Enforce memory guard and strict numerical tolerance verification.
    If sizes or ARI diverge beyond tolerance, write failure diagnostic and abort.
    """
    n_samples = len(df)
    hellinger_cols = [f"hellinger_{k}" for k in BAND_KEYS]
    H = df[hellinger_cols].to_numpy(dtype=np.float64)

    mem_est = estimate_ward_memory(n_samples=n_samples, n_features=H.shape[1])
    avail_bytes = get_available_memory_bytes()
    avail_gb = round(avail_bytes / (1024 ** 3), 3) if avail_bytes is not None else None
    mem_est["available_system_ram_gb"] = avail_gb
    mem_est["configured_max_memory_gb"] = max_memory_gb

    logger.info(
        "Ward memory estimate: condensed_dist=%.2f MB, peak_est=%.2f MB (%.4f GB), limit=%.2f GB, avail_ram=%s GB",
        mem_est["condensed_dist_mb"],
        mem_est["estimated_peak_mb"],
        mem_est["estimated_peak_gb"],
        max_memory_gb,
        avail_gb if avail_gb is not None else "unknown",
    )

    if mem_est["estimated_peak_gb"] > max_memory_gb:
        raise MemoryError(
            f"Aborted Ward clustering: estimated peak memory ({mem_est['estimated_peak_gb']:.3f} GB) "
            f"exceeds --max-memory-gb ({max_memory_gb:.3f} GB)."
        )
    if avail_bytes is not None and mem_est["estimated_peak_gb"] > 0.80 * avail_gb:
        raise MemoryError(
            f"Aborted Ward clustering: estimated peak memory ({mem_est['estimated_peak_gb']:.3f} GB) "
            f"exceeds 80% of available system RAM ({avail_gb:.3f} GB)."
        )

    t0 = time.perf_counter()
    _, ward_raw_labels = run_ward_clustering(
        H,
        method=exp06_info["resolved_ward_method"],
        metric=exp06_info["resolved_ward_metric"],
        cut_procedure=exp06_info["resolved_cut_procedure"],
    )
    elapsed_sec = round(time.perf_counter() - t0, 4)

    ward_counts_series = pd.Series(ward_raw_labels).value_counts()
    if len(ward_counts_series) != 2:
        raise RuntimeError(f"Expected 2 Ward clusters, got {len(ward_counts_series)}.")

    small_raw_label = int(ward_counts_series.idxmin())
    large_raw_label = int(ward_counts_series.idxmax())
    small_size = int(ward_counts_series.loc[small_raw_label])
    large_size = int(ward_counts_series.loc[large_raw_label])

    observed_sizes_desc = [large_size, small_size]
    observed_ari = float(adjusted_rand_score(df["cluster_k2"], ward_raw_labels))
    observed_nmi = float(normalized_mutual_info_score(df["cluster_k2"], ward_raw_labels))

    size_diff_large = abs(large_size - REFERENCE_WARD_SIZES_DESC[0])
    size_diff_small = abs(small_size - REFERENCE_WARD_SIZES_DESC[1])
    ari_diff = abs(observed_ari - REFERENCE_WARD_KMEANS_ARI)

    sizes_match = (size_diff_large <= size_tol) and (size_diff_small <= size_tol)
    ari_match = ari_diff <= ari_tol

    logger.info(
        "Reproduced Ward k=2 in %.4fs: sizes=(%d, %d) [ref=(%d, %d)], ARI=%.6f [ref=%.4f], NMI=%.6f",
        elapsed_sec,
        large_size,
        small_size,
        REFERENCE_WARD_SIZES_DESC[0],
        REFERENCE_WARD_SIZES_DESC[1],
        observed_ari,
        REFERENCE_WARD_KMEANS_ARI,
        observed_nmi,
    )

    repro_rows = [
        {
            "metric": "ward_larger_cluster_size",
            "reference_value": REFERENCE_WARD_SIZES_DESC[0],
            "reproduced_value": large_size,
            "abs_difference": size_diff_large,
            "tolerance": size_tol,
            "within_tolerance": size_diff_large <= size_tol,
        },
        {
            "metric": "ward_smaller_cluster_size",
            "reference_value": REFERENCE_WARD_SIZES_DESC[1],
            "reproduced_value": small_size,
            "abs_difference": size_diff_small,
            "tolerance": size_tol,
            "within_tolerance": size_diff_small <= size_tol,
        },
        {
            "metric": "ward_vs_kmeans_ari",
            "reference_value": REFERENCE_WARD_KMEANS_ARI,
            "reproduced_value": round(observed_ari, 6),
            "abs_difference": round(ari_diff, 6),
            "tolerance": ari_tol,
            "within_tolerance": ari_match,
        },
        {
            "metric": "ward_vs_kmeans_nmi",
            "reference_value": np.nan,
            "reproduced_value": round(observed_nmi, 6),
            "abs_difference": np.nan,
            "tolerance": np.nan,
            "within_tolerance": True,
        },
    ]
    repro_df = pd.DataFrame(repro_rows)
    repro_df.to_csv(dirs["tables"] / "ward_assignment_reproduction.csv", index=False)

    if not (sizes_match and ari_match):
        # Diagnostic check across alternative row orderings / cut procedures (for diagnosis only)
        variant_diagnostics: list[dict[str, Any]] = []
        raw_aligned = pd.merge(
            df_raw[["school_id", *BAND_COUNT_COLS, "n_test_takers"]],
            df_assign[["school_id", "cluster_k2"]],
            on="school_id",
            how="inner",
        )
        sorted_aligned = raw_aligned.sort_values("school_id", kind="mergesort").reset_index(drop=True)

        for order_name, sub_df in [
            ("assignment_csv_order", df),
            ("raw_csv_order", raw_aligned),
            ("school_id_sorted_order", sorted_aligned),
        ]:
            c_mat = sub_df[BAND_COUNT_COLS].to_numpy(dtype=np.float64)
            t_vec = sub_df["n_test_takers"].to_numpy(dtype=np.float64)
            h_var = np.sqrt(np.clip(c_mat / t_vec[:, None], 0.0, 1.0))
            Z_var = linkage(h_var, method="ward", metric="euclidean")
            for cut_name, lbl_var in [
                ("cut_tree", cut_tree(Z_var, n_clusters=2).ravel()),
                ("fcluster", fcluster(Z_var, t=2, criterion="maxclust")),
            ]:
                vc = pd.Series(lbl_var).value_counts().sort_values(ascending=False).tolist()
                ari_var = float(adjusted_rand_score(sub_df["cluster_k2"], lbl_var))
                variant_diagnostics.append(
                    {
                        "row_order": order_name,
                        "cut_procedure": cut_name,
                        "sizes_desc": vc,
                        "ari": round(ari_var, 6),
                        "matches_reference": (
                            vc == REFERENCE_WARD_SIZES_DESC
                            and abs(ari_var - REFERENCE_WARD_KMEANS_ARI) <= ari_tol
                        ),
                    }
                )

        diag_payload = {
            "status": "ABORTED_WARD_MISMATCH",
            "reason": (
                "Reproduced Ward k=2 cluster sizes or ARI did not agree with Experiment 06 "
                "reference results within specified numerical tolerance."
            ),
            "reference": {
                "ward_sizes_desc": REFERENCE_WARD_SIZES_DESC,
                "ward_vs_kmeans_ari": REFERENCE_WARD_KMEANS_ARI,
            },
            "reproduced": {
                "ward_sizes_desc": observed_sizes_desc,
                "ward_vs_kmeans_ari": round(observed_ari, 6),
                "ward_vs_kmeans_nmi": round(observed_nmi, 6),
                "small_raw_label": small_raw_label,
                "large_raw_label": large_raw_label,
            },
            "tolerances": {"size_tol": size_tol, "ari_tol": ari_tol},
            "exp06_inspection": exp06_info,
            "alignment_and_cut_variant_diagnostics": variant_diagnostics,
        }
        diag_json_path = dirs["diagnostics"] / "ward_reproduction_failure_diagnostic.json"
        diag_md_path = dirs["diagnostics"] / "ward_reproduction_failure_diagnostic.md"
        diag_json_path.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")

        md_lines = [
            "# Ward k=2 Reproduction Failure Diagnostic",
            "",
            "Execution halted per strict verification rules because reproduced Ward k=2 outputs "
            "did not match Experiment 06 reference benchmarks within tolerance.",
            "",
            f"- **Reference Ward sizes (desc):** {REFERENCE_WARD_SIZES_DESC}",
            f"- **Reproduced Ward sizes (desc):** {observed_sizes_desc}",
            f"- **Reference ARI:** {REFERENCE_WARD_KMEANS_ARI:.4f}",
            f"- **Reproduced ARI:** {observed_ari:.6f} (tolerance: +/- {ari_tol})",
            "",
            "## Candidate Alignment / Cut Variants Tested During Failure Diagnosis",
            "",
            "| Row Order | Cut Procedure | Sizes (Desc) | ARI | Matches Reference |",
            "|---|---|---|---|---|",
        ]
        for v in variant_diagnostics:
            md_lines.append(
                f"| {v['row_order']} | {v['cut_procedure']} | {v['sizes_desc']} | "
                f"{v['ari']:.6f} | {v['matches_reference']} |"
            )
        diag_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        logger.error(
            "CRITICAL: Ward reproduction mismatch. Diagnostic written to %s. Stopping execution.",
            diag_json_path,
        )
        raise RuntimeError(
            f"Ward reproduction mismatch: expected sizes {REFERENCE_WARD_SIZES_DESC} & ARI "
            f"{REFERENCE_WARD_KMEANS_ARI}, observed sizes {observed_sizes_desc} & ARI {observed_ari:.6f}. "
            f"See {diag_json_path}."
        )

    # Attach non-authoritative Ward diagnostic labels (identified by observed size)
    df = df.copy()
    df["ward_raw_label"] = ward_raw_labels
    df["ward_is_small_cluster"] = df["ward_raw_label"] == small_raw_label
    df["ward_cluster_role"] = np.where(
        df["ward_is_small_cluster"],
        f"Ward Smaller Cluster (n={small_size:,})",
        f"Ward Larger Cluster (n={large_size:,})",
    )
    df["ward_cluster_short"] = np.where(
        df["ward_is_small_cluster"],
        "Ward Smaller Cluster",
        "Ward Larger Cluster",
    )

    ward_summary = {
        "reproduction_verified": True,
        "execution_seconds": elapsed_sec,
        "memory_estimate": mem_est,
        "small_raw_label": small_raw_label,
        "large_raw_label": large_raw_label,
        "small_cluster_size": small_size,
        "large_cluster_size": large_size,
        "ward_vs_kmeans_ari": round(observed_ari, 6),
        "ward_vs_kmeans_nmi": round(observed_nmi, 6),
        "smaller_ward_mean_agl_pct": round(
            float(df.loc[df["ward_is_small_cluster"], "pct_at_grade_level"].mean()), 4
        ),
        "smaller_ward_median_agl_pct": round(
            float(df.loc[df["ward_is_small_cluster"], "pct_at_grade_level"].median()), 4
        ),
    }
    return df, repro_df, ward_summary


# ---------------------------------------------------------------------------
# Task 3 & Task 4: Cross-Tabulations, Ward Overlap & Nesting Validation
# ---------------------------------------------------------------------------

def compute_cramers_v_2x2(table_2x2: np.ndarray) -> float:
    """Compute descriptive Cramér's V for a 2x2 contingency table."""
    n = float(table_2x2.sum())
    if n <= 0:
        return float("nan")
    a, b = float(table_2x2[0, 0]), float(table_2x2[0, 1])
    c, d = float(table_2x2[1, 0]), float(table_2x2[1, 1])
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom <= 0:
        return 0.0
    chi2 = n * ((a * d - b * c) ** 2) / denom
    return float(math.sqrt(chi2 / n))


def build_agl_crosstab_table(
    df: pd.DataFrame,
    group_col: str,
    group_order: list[str],
    group_label_header: str,
    note_text: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build complete AGL-zero vs AGL-positive contingency table with counts,
    within-cluster percentages, and within-AGL-status percentages.
    """
    ct = pd.crosstab(df["agl_status"], df[group_col]).reindex(
        index=["AGL == 0", "AGL > 0"], columns=group_order, fill_value=0
    )
    cramers_v = compute_cramers_v_2x2(ct.to_numpy(dtype=np.float64))

    rows: list[dict[str, Any]] = []
    grand_total = int(ct.to_numpy().sum())

    for agl_cat in ["AGL == 0", "AGL > 0"]:
        row_total = int(ct.loc[agl_cat].sum())
        for grp in group_order:
            cnt = int(ct.loc[agl_cat, grp])
            col_total = int(ct[grp].sum())
            rows.append(
                {
                    "agl_status": agl_cat,
                    group_label_header: grp,
                    "school_count": cnt,
                    "pct_within_cluster": round(100.0 * cnt / col_total, 4) if col_total else np.nan,
                    "pct_within_agl_status": round(100.0 * cnt / row_total, 4) if row_total else np.nan,
                    "pct_of_total_cohort": round(100.0 * cnt / grand_total, 4) if grand_total else np.nan,
                    "cluster_total_schools": col_total,
                    "agl_status_total_schools": row_total,
                    "descriptive_cramers_v": round(cramers_v, 6),
                    "methodological_note": note_text,
                }
            )

    summary = {
        "counts_matrix": ct.to_dict(),
        "descriptive_cramers_v": round(cramers_v, 6),
    }
    return pd.DataFrame(rows), summary


def analyze_ward_overlap(
    df: pd.DataFrame,
    ward_summary: dict[str, Any],
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Task 4: Compute Ward vs K-Means contingency table, 3-way intersection with AGL-zero,
    and Jaccard similarities across relevant subsets.
    """
    ward_order = ["Ward Smaller Cluster", "Ward Larger Cluster"]
    km_order = ["K-Means Cluster 1", "K-Means Cluster 2"]

    ct_wk = pd.crosstab(df["ward_cluster_short"], df["kmeans_label"]).reindex(
        index=ward_order, columns=km_order, fill_value=0
    )
    grand_total = int(ct_wk.to_numpy().sum())

    wk_rows: list[dict[str, Any]] = []
    for w_grp in ward_order:
        w_tot = int(ct_wk.loc[w_grp].sum())
        for k_grp in km_order:
            cnt = int(ct_wk.loc[w_grp, k_grp])
            k_tot = int(ct_wk[k_grp].sum())
            wk_rows.append(
                {
                    "ward_cluster": w_grp,
                    "kmeans_cluster": k_grp,
                    "school_count": cnt,
                    "pct_within_ward_cluster": round(100.0 * cnt / w_tot, 4),
                    "pct_within_kmeans_cluster": round(100.0 * cnt / k_tot, 4),
                    "pct_of_total_cohort": round(100.0 * cnt / grand_total, 4),
                    "ward_cluster_total": w_tot,
                    "kmeans_cluster_total": k_tot,
                    "ari": ward_summary["ward_vs_kmeans_ari"],
                    "nmi": ward_summary["ward_vs_kmeans_nmi"],
                }
            )
    wk_df = pd.DataFrame(wk_rows)

    # Set masks for exact intersection & Jaccard calculations
    m_ward_small = df["ward_is_small_cluster"].to_numpy()
    m_ward_large = ~m_ward_small
    m_km_c1 = (df["cluster_k2"] == 1).to_numpy()
    m_km_c2 = (df["cluster_k2"] == 2).to_numpy()
    m_agl_zero = df["agl_zero"].to_numpy()
    m_agl_pos = ~m_agl_zero

    def jaccard(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())
        return float(inter / union) if union > 0 else 0.0

    n_ward_small = int(m_ward_small.sum())
    n_agl_zero = int(m_agl_zero.sum())
    n_km_c1 = int(m_km_c1.sum())
    n_km_c2 = int(m_km_c2.sum())
    n_km_c1_agl_zero = int(np.logical_and(m_km_c1, m_agl_zero).sum())
    n_km_c2_agl_zero = int(np.logical_and(m_km_c2, m_agl_zero).sum())

    n_ward_small_agl_zero = int(np.logical_and(m_ward_small, m_agl_zero).sum())
    n_ward_small_agl_pos = int(np.logical_and(m_ward_small, m_agl_pos).sum())
    n_ward_small_c1 = int(np.logical_and(m_ward_small, m_km_c1).sum())
    n_ward_small_c2 = int(np.logical_and(m_ward_small, m_km_c2).sum())
    n_ward_small_c1_agl_zero = int(np.logical_and(m_ward_small, np.logical_and(m_km_c1, m_agl_zero)).sum())
    n_ward_small_c2_agl_zero = int(np.logical_and(m_ward_small, np.logical_and(m_km_c2, m_agl_zero)).sum())
    n_ward_small_c1_agl_pos = int(np.logical_and(m_ward_small, np.logical_and(m_km_c1, m_agl_pos)).sum())
    n_ward_small_c2_agl_pos = int(np.logical_and(m_ward_small, np.logical_and(m_km_c2, m_agl_pos)).sum())

    j_ws_all_agl0 = jaccard(m_ward_small, m_agl_zero)
    j_ws_c1_agl0 = jaccard(m_ward_small, np.logical_and(m_km_c1, m_agl_zero))
    j_ws_c1 = jaccard(m_ward_small, m_km_c1)
    j_ws_c2 = jaccard(m_ward_small, m_km_c2)

    overlap_rows = [
        {
            "metric_key": "ward_small_total",
            "description": "Total schools in smaller Ward cluster",
            "count": n_ward_small,
            "denominator": grand_total,
            "percentage": round(100.0 * n_ward_small / grand_total, 4),
            "jaccard_similarity": np.nan,
        },
        {
            "metric_key": "ward_small_agl_zero",
            "description": "Smaller Ward cluster schools with exact AGL == 0",
            "count": n_ward_small_agl_zero,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_agl_zero / n_ward_small, 4),
            "jaccard_similarity": round(j_ws_all_agl0, 6),
        },
        {
            "metric_key": "ward_small_agl_positive",
            "description": "Smaller Ward cluster schools with AGL > 0 (non-zero AGL)",
            "count": n_ward_small_agl_pos,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_agl_pos / n_ward_small, 4),
            "jaccard_similarity": np.nan,
        },
        {
            "metric_key": "agl_zero_captured_by_ward_small",
            "description": "Share of all AGL == 0 schools captured by smaller Ward cluster",
            "count": n_ward_small_agl_zero,
            "denominator": n_agl_zero,
            "percentage": round(100.0 * n_ward_small_agl_zero / n_agl_zero, 4),
            "jaccard_similarity": round(j_ws_all_agl0, 6),
        },
        {
            "metric_key": "ward_small_in_kmeans_c1",
            "description": "Smaller Ward cluster schools in K-Means Cluster 1",
            "count": n_ward_small_c1,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_c1 / n_ward_small, 4),
            "jaccard_similarity": round(j_ws_c1, 6),
        },
        {
            "metric_key": "ward_small_in_kmeans_c2",
            "description": "Smaller Ward cluster schools in K-Means Cluster 2",
            "count": n_ward_small_c2,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_c2 / n_ward_small, 4),
            "jaccard_similarity": round(j_ws_c2, 6),
        },
        {
            "metric_key": "ward_small_and_kmeans_c1_agl_zero",
            "description": "Three-way intersection: Smaller Ward cluster AND K-Means Cluster 1 AND AGL == 0",
            "count": n_ward_small_c1_agl_zero,
            "denominator": n_km_c1_agl_zero,
            "percentage": round(100.0 * n_ward_small_c1_agl_zero / n_km_c1_agl_zero, 4),
            "jaccard_similarity": round(j_ws_c1_agl0, 6),
        },
        {
            "metric_key": "ward_small_and_kmeans_c2_agl_zero",
            "description": "Three-way intersection: Smaller Ward cluster AND K-Means Cluster 2 AND AGL == 0",
            "count": n_ward_small_c2_agl_zero,
            "denominator": n_km_c2_agl_zero if n_km_c2_agl_zero > 0 else 1,
            "percentage": round(100.0 * n_ward_small_c2_agl_zero / n_km_c2_agl_zero, 4)
            if n_km_c2_agl_zero > 0
            else 0.0,
            "jaccard_similarity": np.nan,
        },
        {
            "metric_key": "ward_small_and_kmeans_c1_agl_pos",
            "description": "Three-way intersection: Smaller Ward cluster AND K-Means Cluster 1 AND AGL > 0",
            "count": n_ward_small_c1_agl_pos,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_c1_agl_pos / n_ward_small, 4),
            "jaccard_similarity": np.nan,
        },
        {
            "metric_key": "ward_small_and_kmeans_c2_agl_pos",
            "description": "Three-way intersection: Smaller Ward cluster AND K-Means Cluster 2 AND AGL > 0",
            "count": n_ward_small_c2_agl_pos,
            "denominator": n_ward_small,
            "percentage": round(100.0 * n_ward_small_c2_agl_pos / n_ward_small, 4),
            "jaccard_similarity": np.nan,
        },
    ]
    overlap_df = pd.DataFrame(overlap_rows)

    three_way_cells = {}
    for w_label, w_mask in [("Ward Smaller Cluster", m_ward_small), ("Ward Larger Cluster", m_ward_large)]:
        for k_label, k_mask in [("K-Means Cluster 1", m_km_c1), ("K-Means Cluster 2", m_km_c2)]:
            for a_label, a_mask in [("AGL == 0", m_agl_zero), ("AGL > 0", m_agl_pos)]:
                key = f"{w_label} | {k_label} | {a_label}"
                three_way_cells[key] = int(np.logical_and(w_mask, np.logical_and(k_mask, a_mask)).sum())

    overlap_summary = {
        "ward_small_total": n_ward_small,
        "ward_small_agl_zero": n_ward_small_agl_zero,
        "ward_small_agl_zero_pct": round(100.0 * n_ward_small_agl_zero / n_ward_small, 4),
        "ward_small_agl_positive": n_ward_small_agl_pos,
        "ward_small_agl_positive_pct": round(100.0 * n_ward_small_agl_pos / n_ward_small, 4),
        "ward_small_in_kmeans_c1": n_ward_small_c1,
        "ward_small_in_kmeans_c1_pct": round(100.0 * n_ward_small_c1 / n_ward_small, 4),
        "ward_small_in_kmeans_c2": n_ward_small_c2,
        "ward_small_in_kmeans_c2_pct": round(100.0 * n_ward_small_c2 / n_ward_small, 4),
        "ward_small_c1_agl_zero": n_ward_small_c1_agl_zero,
        "ward_small_c2_agl_zero": n_ward_small_c2_agl_zero,
        "jaccard_ward_small_vs_all_agl_zero": round(j_ws_all_agl0, 6),
        "jaccard_ward_small_vs_c1_agl_zero": round(j_ws_c1_agl0, 6),
        "jaccard_ward_small_vs_kmeans_c1": round(j_ws_c1, 6),
        "jaccard_ward_small_vs_kmeans_c2": round(j_ws_c2, 6),
        "three_way_cell_counts": three_way_cells,
    }

    logger.info(
        "Ward smaller cluster (n=%d): AGL==0 is %d (%.2f%%), AGL>0 is %d (%.2f%%); "
        "in K-Means C1=%d (%.2f%%), C2=%d (%.2f%%); C1 & AGL==0 intersection=%d; "
        "Jaccard(WardSmall, All AGL==0)=%.6f, Jaccard(WardSmall, C1 AGL==0)=%.6f",
        n_ward_small,
        n_ward_small_agl_zero,
        overlap_summary["ward_small_agl_zero_pct"],
        n_ward_small_agl_pos,
        overlap_summary["ward_small_agl_positive_pct"],
        n_ward_small_c1,
        overlap_summary["ward_small_in_kmeans_c1_pct"],
        n_ward_small_c2,
        overlap_summary["ward_small_in_kmeans_c2_pct"],
        n_ward_small_c1_agl_zero,
        j_ws_all_agl0,
        j_ws_c1_agl0,
    )
    return wk_df, overlap_df, overlap_summary


def validate_ward_nesting_invariants(
    df: pd.DataFrame,
    overlap_summary: dict[str, Any],
    logger: logging.Logger,
    jaccard_tol: float = JACCARD_TOL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Enforce automated assertions verifying that the smaller Ward cluster (n=789)
    is strictly nested in Hellinger K-Means Cluster 1 and matches verified AGL-zero
    and Jaccard benchmarks.
    """
    m_ward_small = df["ward_is_small_cluster"].to_numpy()
    ward_small_clusters = df.loc[m_ward_small, "cluster_k2"]

    n_ward_small = int(m_ward_small.sum())
    n_ward_small_c1 = int((ward_small_clusters == 1).sum())
    n_ward_small_c2 = int((ward_small_clusters == 2).sum())
    all_c1 = bool((ward_small_clusters == 1).all())
    none_c2 = bool((ward_small_clusters == 2).sum() == 0)

    n_total_agl_zero = int(df["agl_zero"].sum())
    n_ws_agl_zero = int(overlap_summary["ward_small_agl_zero"])
    n_ws_agl_pos = int(overlap_summary["ward_small_agl_positive"])
    n_three_way = int(overlap_summary["ward_small_c1_agl_zero"])
    n_c1_agl_pos = int(((df["cluster_k2"] == 1) & (~df["agl_zero"])).sum())

    j_all = float(overlap_summary["jaccard_ward_small_vs_all_agl_zero"])
    j_c1 = float(overlap_summary["jaccard_ward_small_vs_c1_agl_zero"])

    assertion_specs: list[tuple[str, bool, str, str, str]] = [
        (
            "ward_small_exact_size_789",
            n_ward_small == EXPECTED_WARD_SMALL_SIZE,
            str(EXPECTED_WARD_SMALL_SIZE),
            str(n_ward_small),
            "Smaller Ward cluster must contain exactly 789 schools.",
        ),
        (
            "ward_small_all_members_in_kmeans_c1",
            all_c1 and (n_ward_small_c1 == EXPECTED_WARD_SMALL_IN_C1),
            f"{EXPECTED_WARD_SMALL_IN_C1}/789 (cluster_k2 == 1)",
            f"{n_ward_small_c1}/{n_ward_small}",
            "Every smaller-Ward member must belong to Hellinger K-Means Cluster 1.",
        ),
        (
            "ward_small_zero_members_in_kmeans_c2",
            none_c2 and (n_ward_small_c2 == EXPECTED_WARD_SMALL_IN_C2),
            f"{EXPECTED_WARD_SMALL_IN_C2}/789 (cluster_k2 == 2)",
            f"{n_ward_small_c2}/{n_ward_small}",
            "No smaller-Ward member may belong to Hellinger K-Means Cluster 2.",
        ),
        (
            "cohort_total_agl_zero_exact_822",
            n_total_agl_zero == EXPECTED_TOTAL_AGL_ZERO,
            str(EXPECTED_TOTAL_AGL_ZERO),
            str(n_total_agl_zero),
            "Full 5,841-school cohort must contain exactly 822 AGL-zero schools.",
        ),
        (
            "ward_small_agl_zero_overlap_exact_719",
            (n_ws_agl_zero == EXPECTED_WARD_SMALL_AGL_ZERO)
            and (n_three_way == EXPECTED_WARD_SMALL_AGL_ZERO),
            str(EXPECTED_WARD_SMALL_AGL_ZERO),
            f"pairwise={n_ws_agl_zero}, three_way={n_three_way}",
            "Smaller Ward cluster overlap with AGL-zero schools must equal 719.",
        ),
        (
            "ward_small_positive_agl_exact_70",
            n_ws_agl_pos == EXPECTED_WARD_SMALL_AGL_POS,
            str(EXPECTED_WARD_SMALL_AGL_POS),
            str(n_ws_agl_pos),
            "Smaller Ward cluster positive-AGL count must equal 70.",
        ),
        (
            "jaccard_ward_small_vs_all_agl_zero",
            math.isclose(j_all, EXPECTED_JACCARD_WS_ALL_AGL0, abs_tol=jaccard_tol),
            f"{EXPECTED_JACCARD_WS_ALL_AGL0:.6f} (+/- {jaccard_tol})",
            f"{j_all:.6f}",
            "Jaccard(Smaller Ward, All AGL-zero) must match 0.806054 within tolerance.",
        ),
        (
            "jaccard_ward_small_vs_c1_agl_zero",
            math.isclose(j_c1, EXPECTED_JACCARD_WS_C1_AGL0, abs_tol=jaccard_tol),
            f"{EXPECTED_JACCARD_WS_C1_AGL0:.6f} (+/- {jaccard_tol})",
            f"{j_c1:.6f}",
            "Jaccard(Smaller Ward, Cluster 1 AGL-zero) must match 0.820776 within tolerance.",
        ),
        (
            "kmeans_c1_remaining_positive_agl_exact_1911",
            n_c1_agl_pos == EXPECTED_C1_AGL_POS,
            str(EXPECTED_C1_AGL_POS),
            str(n_c1_agl_pos),
            "Removing AGL-zero schools from Cluster 1 must leave 1,911 positive-AGL schools.",
        ),
    ]

    records: list[dict[str, Any]] = []
    for name, passed, expected, observed, detail in assertion_specs:
        records.append(
            {
                "assertion_name": name,
                "passed": bool(passed),
                "expected": expected,
                "observed": observed,
                "detail": detail,
            }
        )
        level = logging.INFO if passed else logging.ERROR
        logger.log(
            level,
            "[Nesting Validation] %s -> %s (expected=%s, observed=%s)",
            name,
            "PASS" if passed else "FAIL",
            expected,
            observed,
        )

    failed = [r for r in records if not r["passed"]]
    if failed:
        failed_summary = "; ".join(
            f"{r['assertion_name']} (expected={r['expected']}, observed={r['observed']})"
            for r in failed
        )
        raise AssertionError(f"Ward nesting validation failed: {failed_summary}")

    report = {
        "all_assertions_passed": True,
        "total_checks": len(records),
        "passed_count": len(records),
        "nested_relationship_verified": True,
        "summary_statement": (
            "The smaller Ward cluster (n=789) is 100% nested inside Hellinger K-Means Cluster 1 "
            "(789/789 in Cluster 1; 0/789 in Cluster 2), comprising 719 AGL-zero schools and "
            "70 positive-AGL schools (Jaccard vs. all AGL-zero = 0.806054; Jaccard vs. Cluster 1 "
            "AGL-zero = 0.820776)."
        ),
        "checks": records,
    }
    return pd.DataFrame(records), report


# ---------------------------------------------------------------------------
# Task 5: Descriptive Profile Sensitivity of K-Means Cluster 1
# ---------------------------------------------------------------------------

def compute_group_band_profile(df_sub: pd.DataFrame, group_id: str, group_label: str) -> list[dict[str, Any]]:
    """
    Compute school count, learner count, unweighted school-level distribution stats
    (mean, median, SD, Q25, Q75, IQR), learner-weighted pooled composition, and
    component-specific zero frequencies across all five proficiency bands.
    """
    n_schools = int(len(df_sub))
    total_learners = int(df_sub["n_test_takers"].sum())
    mean_school_size = float(df_sub["n_test_takers"].mean())
    median_school_size = float(df_sub["n_test_takers"].median())

    rows: list[dict[str, Any]] = []
    for key, label, count_col in BAND_SPECS:
        vals_pct = df_sub[f"pct_{key}"].to_numpy(dtype=np.float64)
        band_learners = int(df_sub[count_col].sum())
        pooled_pct = 100.0 * band_learners / total_learners if total_learners > 0 else np.nan
        zero_cnt = int((df_sub[count_col] == 0).sum())
        zero_pct = 100.0 * zero_cnt / n_schools if n_schools > 0 else np.nan

        mean_val = float(np.mean(vals_pct))
        median_val = float(np.median(vals_pct))
        sd_val = float(np.std(vals_pct, ddof=1)) if n_schools > 1 else 0.0
        q25_val = float(np.percentile(vals_pct, 25))
        q75_val = float(np.percentile(vals_pct, 75))
        iqr_val = q75_val - q25_val

        rows.append(
            {
                "group_id": group_id,
                "group_label": group_label,
                "school_count": n_schools,
                "learner_count": total_learners,
                "mean_learners_per_school": round(mean_school_size, 2),
                "median_learners_per_school": round(median_school_size, 2),
                "band_key": key,
                "band_label": label,
                "mean_pct": round(mean_val, 4),
                "median_pct": round(median_val, 4),
                "sd_pct": round(sd_val, 4),
                "q25_pct": round(q25_val, 4),
                "q75_pct": round(q75_val, 4),
                "iqr_pct": round(iqr_val, 4),
                "pooled_learner_weighted_pct": round(pooled_pct, 4),
                "band_learner_count": band_learners,
                "zero_school_count": zero_cnt,
                "zero_school_pct": round(zero_pct, 4),
            }
        )
    return rows


def compute_cluster1_sensitivity(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Task 5: Compare Original K-Means Cluster 1, K-Means Cluster 1 excluding AGL-zero
    schools (AGL > 0 only), and Original K-Means Cluster 2 (reference).
    """
    groups = [
        ("kmeans_c1_original", "Original K-Means Cluster 1", df[df["cluster_k2"] == 1]),
        (
            "kmeans_c1_agl_positive",
            "K-Means Cluster 1 (AGL > 0 only)",
            df[(df["cluster_k2"] == 1) & (~df["agl_zero"])],
        ),
        ("kmeans_c2_reference", "Original K-Means Cluster 2 (Reference)", df[df["cluster_k2"] == 2]),
    ]

    profile_rows: list[dict[str, Any]] = []
    for gid, glabel, gsub in groups:
        profile_rows.extend(compute_group_band_profile(gsub, gid, glabel))
    profile_df = pd.DataFrame(profile_rows)

    # Build direct sensitivity shift table comparing C1 Original vs C1 (AGL > 0) vs C2
    p_c1 = profile_df[profile_df["group_id"] == "kmeans_c1_original"].set_index("band_key")
    p_c1_pos = profile_df[profile_df["group_id"] == "kmeans_c1_agl_positive"].set_index("band_key")
    p_c2 = profile_df[profile_df["group_id"] == "kmeans_c2_reference"].set_index("band_key")

    sens_rows: list[dict[str, Any]] = []
    for key, label, _ in BAND_SPECS:
        c1_mean = float(p_c1.loc[key, "mean_pct"])
        c1p_mean = float(p_c1_pos.loc[key, "mean_pct"])
        c2_mean = float(p_c2.loc[key, "mean_pct"])

        c1_med = float(p_c1.loc[key, "median_pct"])
        c1p_med = float(p_c1_pos.loc[key, "median_pct"])
        c2_med = float(p_c2.loc[key, "median_pct"])

        c1_pool = float(p_c1.loc[key, "pooled_learner_weighted_pct"])
        c1p_pool = float(p_c1_pos.loc[key, "pooled_learner_weighted_pct"])
        c2_pool = float(p_c2.loc[key, "pooled_learner_weighted_pct"])

        gap_c2_minus_c1_mean = c2_mean - c1_mean
        delta_c1_mean = c1p_mean - c1_mean
        pct_of_c1_c2_gap = (
            100.0 * delta_c1_mean / gap_c2_minus_c1_mean
            if abs(gap_c2_minus_c1_mean) > 1e-9
            else np.nan
        )

        sens_rows.append(
            {
                "band_key": key,
                "band_label": label,
                "c1_orig_schools": int(p_c1.loc[key, "school_count"]),
                "c1_agl_pos_schools": int(p_c1_pos.loc[key, "school_count"]),
                "c2_ref_schools": int(p_c2.loc[key, "school_count"]),
                "c1_orig_mean_pct": round(c1_mean, 4),
                "c1_agl_pos_mean_pct": round(c1p_mean, 4),
                "c2_ref_mean_pct": round(c2_mean, 4),
                "delta_mean_pct_c1_pos_minus_orig": round(delta_c1_mean, 4),
                "c2_minus_c1_orig_mean_gap_pct": round(gap_c2_minus_c1_mean, 4),
                "shift_as_pct_of_c1_c2_mean_gap": round(pct_of_c1_c2_gap, 2),
                "c1_orig_median_pct": round(c1_med, 4),
                "c1_agl_pos_median_pct": round(c1p_med, 4),
                "c2_ref_median_pct": round(c2_med, 4),
                "delta_median_pct_c1_pos_minus_orig": round(c1p_med - c1_med, 4),
                "c1_orig_pooled_pct": round(c1_pool, 4),
                "c1_agl_pos_pooled_pct": round(c1p_pool, 4),
                "c2_ref_pooled_pct": round(c2_pool, 4),
                "delta_pooled_pct_c1_pos_minus_orig": round(c1p_pool - c1_pool, 4),
                "c1_orig_zero_pct": float(p_c1.loc[key, "zero_school_pct"]),
                "c1_agl_pos_zero_pct": float(p_c1_pos.loc[key, "zero_school_pct"]),
                "c2_ref_zero_pct": float(p_c2.loc[key, "zero_school_pct"]),
            }
        )
    sens_df = pd.DataFrame(sens_rows)

    c1_orig_n = int(p_c1.iloc[0]["school_count"])
    c1_pos_n = int(p_c1_pos.iloc[0]["school_count"])
    c1_orig_learners = int(p_c1.iloc[0]["learner_count"])
    c1_pos_learners = int(p_c1_pos.iloc[0]["learner_count"])

    logger.info(
        "Cluster 1 sensitivity: schools %d -> %d (-%d, -%.2f%%); learners %d -> %d (-%d, -%.2f%%)",
        c1_orig_n,
        c1_pos_n,
        c1_orig_n - c1_pos_n,
        100.0 * (c1_orig_n - c1_pos_n) / c1_orig_n,
        c1_orig_learners,
        c1_pos_learners,
        c1_orig_learners - c1_pos_learners,
        100.0 * (c1_orig_learners - c1_pos_learners) / c1_orig_learners,
    )

    sens_summary = {
        "c1_original_schools": c1_orig_n,
        "c1_agl_positive_schools": c1_pos_n,
        "removed_agl_zero_schools": c1_orig_n - c1_pos_n,
        "removed_agl_zero_school_pct": round(100.0 * (c1_orig_n - c1_pos_n) / c1_orig_n, 4),
        "c1_original_learners": c1_orig_learners,
        "c1_agl_positive_learners": c1_pos_learners,
        "removed_agl_zero_learners": c1_orig_learners - c1_pos_learners,
        "removed_agl_zero_learner_pct": round(
            100.0 * (c1_orig_learners - c1_pos_learners) / c1_orig_learners, 4
        ),
    }
    return profile_df, sens_df, sens_summary


# ---------------------------------------------------------------------------
# Task 6: Visualizations (5 Publication-Quality Diagnostic Figures)
# ---------------------------------------------------------------------------

def configure_plot_style() -> None:
    """Set consistent, clean Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_fig01_ward_kmeans_heatmap(
    df: pd.DataFrame,
    ward_summary: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 1: Ward versus K-Means k=2 contingency heatmap with row/col percentages."""
    ward_order = ["Ward Smaller Cluster", "Ward Larger Cluster"]
    km_order = ["K-Means Cluster 1", "K-Means Cluster 2"]
    ct = pd.crosstab(df["ward_cluster_short"], df["kmeans_label"]).reindex(
        index=ward_order, columns=km_order, fill_value=0
    )
    mat = ct.to_numpy(dtype=np.float64)
    total = mat.sum()
    row_sums = mat.sum(axis=1, keepdims=True)
    col_sums = mat.sum(axis=0, keepdims=True)

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=mat.max() * 1.12)

    y_labels = [
        f"Ward Smaller Cluster\n(n = {int(row_sums[0, 0]):,})",
        f"Ward Larger Cluster\n(n = {int(row_sums[1, 0]):,})",
    ]
    x_labels = [
        f"K-Means Cluster 1\n(n = {int(col_sums[0, 0]):,})",
        f"K-Means Cluster 2\n(n = {int(col_sums[0, 1]):,})",
    ]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(x_labels, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(y_labels, fontweight="bold")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    for i in range(2):
        for j in range(2):
            val = int(mat[i, j])
            pct_all = 100.0 * val / total
            pct_row = 100.0 * val / row_sums[i, 0]
            pct_col = 100.0 * val / col_sums[0, j]
            text_color = "white" if mat[i, j] > 0.55 * mat.max() else "#111111"
            cell_text = (
                f"{val:,} schools\n"
                f"({pct_all:.2f}% of total)\n"
                f"Row: {pct_row:.1f}% | Col: {pct_col:.1f}%"
            )
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Schools", fontsize=9.5)

    ax.set_title(
        f"Ward k=2 vs. Authoritative Hellinger K-Means k=2 Contingency (N = {int(total):,})\n"
        f"ARI = {ward_summary['ward_vs_kmeans_ari']:.4f} | NMI = {ward_summary['ward_vs_kmeans_nmi']:.4f}",
        pad=14,
    )
    ax.set_xlabel("Authoritative Hellinger K-Means Partition", labelpad=10)
    ax.set_ylabel("Reproduced Ward Hierarchical Partition", labelpad=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_ward_small_vs_kmeans_composition(
    df: pd.DataFrame,
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 2: Ward smaller-cluster composition compared with K-Means Cluster 1 and Cluster 2."""
    subgroups = [
        ("Ward Smaller Cluster", df[df["ward_is_small_cluster"]], PALETTE["ward_small"]),
        ("K-Means Cluster 1", df[df["cluster_k2"] == 1], PALETTE["c1"]),
        ("K-Means Cluster 2", df[df["cluster_k2"] == 2], PALETTE["c2"]),
    ]

    x = np.arange(len(BAND_LABELS))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)

    # Panel A: Unweighted Mean (%)
    ax0 = axes[0]
    for idx, (label, sub, color) in enumerate(subgroups):
        means = [sub[f"pct_{k}"].mean() for k in BAND_KEYS]
        bars = ax0.bar(
            x + (idx - 1) * width,
            means,
            width=width,
            color=color,
            edgecolor="white",
            label=f"{label} (n={len(sub):,})",
            alpha=0.92,
        )
        for bar, m in zip(bars, means):
            ax0.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + 0.8,
                f"{m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=0,
            )
    ax0.set_title("A. Unweighted School-Level Mean Composition (%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
    ax0.set_ylabel("Proficiency Band Share (%)")
    ax0.set_ylim(0, 68)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")

    # Panel B: Median with Q25-Q75 IQR
    ax1 = axes[1]
    for idx, (label, sub, color) in enumerate(subgroups):
        meds = np.array([sub[f"pct_{k}"].median() for k in BAND_KEYS])
        q25s = np.array([np.percentile(sub[f"pct_{k}"], 25) for k in BAND_KEYS])
        q75s = np.array([np.percentile(sub[f"pct_{k}"], 75) for k in BAND_KEYS])
        yerr_low = np.maximum(0.0, meds - q25s)
        yerr_high = np.maximum(0.0, q75s - meds)
        bars = ax1.bar(
            x + (idx - 1) * width,
            meds,
            width=width,
            color=color,
            edgecolor="white",
            label=f"{label} (n={len(sub):,})",
            alpha=0.92,
        )
        ax1.errorbar(
            x + (idx - 1) * width,
            meds,
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.1,
            capsize=3,
        )
        for bar, med, hi in zip(bars, meds, q75s):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                hi + 1.0,
                f"{med:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax1.set_title("B. School-Level Median & IQR (Q25–Q75)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
    ax1.set_ylim(0, 68)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Proficiency Band Profile: Smaller Ward Cluster vs. Authoritative K-Means Clusters",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig03_agl_zero_prevalence(
    df: pd.DataFrame,
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 3: AGL-zero prevalence by K-Means cluster, Ward cluster, and cross-cells."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: Marginal prevalence across K-Means and Ward groups
    ax0 = axes[0]
    marginal_groups = [
        ("K-Means\nCluster 1", df[df["cluster_k2"] == 1]),
        ("K-Means\nCluster 2", df[df["cluster_k2"] == 2]),
        ("Ward Smaller\nCluster", df[df["ward_is_small_cluster"]]),
        ("Ward Larger\nCluster", df[~df["ward_is_small_cluster"]]),
    ]
    labels_a = [f"{lbl}\n(n={len(sub):,})" for lbl, sub in marginal_groups]
    zero_pcts_a = [100.0 * sub["agl_zero"].mean() for _, sub in marginal_groups]
    pos_pcts_a = [100.0 - z for z in zero_pcts_a]
    zero_cnts_a = [int(sub["agl_zero"].sum()) for _, sub in marginal_groups]
    pos_cnts_a = [int((~sub["agl_zero"]).sum()) for _, sub in marginal_groups]

    xa = np.arange(len(marginal_groups))
    ax0.bar(xa, zero_pcts_a, width=0.56, color=PALETTE["agl_zero"], label="AGL == 0 (Exact Zero Count)")
    ax0.bar(
        xa,
        pos_pcts_a,
        width=0.56,
        bottom=zero_pcts_a,
        color=PALETTE["agl_pos"],
        alpha=0.85,
        label="AGL > 0 (Positive Count)",
    )

    for i, (zp, pp, zc, pc) in enumerate(zip(zero_pcts_a, pos_pcts_a, zero_cnts_a, pos_cnts_a)):
        if zp >= 8.0:
            ax0.text(
                i,
                zp / 2.0,
                f"{zp:.1f}%\n({zc:,})",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=8.8,
            )
        else:
            ax0.text(
                i,
                zp + 2.2,
                f"AGL=0: {zp:.2f}% ({zc:,})",
                ha="center",
                va="bottom",
                color=PALETTE["agl_zero"],
                fontweight="bold",
                fontsize=8.2,
            )
        if pp >= 14.0:
            ax0.text(
                i,
                zp + pp / 2.0,
                f"{pp:.1f}%\n({pc:,})",
                ha="center",
                va="center",
                color="#111111",
                fontweight="bold",
                fontsize=8.8,
            )

    ax0.set_title("A. AGL-Zero Prevalence Within Each Partition Group")
    ax0.set_xticks(xa)
    ax0.set_xticklabels(labels_a)
    ax0.set_ylabel("Share of Schools in Group (%)")
    ax0.set_ylim(0, 108)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # Panel B: Exact school counts across the 4 Ward x K-Means cross-cells split by AGL status
    ax1 = axes[1]
    cell_specs = [
        ("Ward Small\n× K-Means C1", df[df["ward_is_small_cluster"] & (df["cluster_k2"] == 1)]),
        ("Ward Small\n× K-Means C2", df[df["ward_is_small_cluster"] & (df["cluster_k2"] == 2)]),
        ("Ward Large\n× K-Means C1", df[(~df["ward_is_small_cluster"]) & (df["cluster_k2"] == 1)]),
        ("Ward Large\n× K-Means C2", df[(~df["ward_is_small_cluster"]) & (df["cluster_k2"] == 2)]),
    ]
    xb = np.arange(len(cell_specs))
    z_cnts_b = [int(sub["agl_zero"].sum()) for _, sub in cell_specs]
    p_cnts_b = [int((~sub["agl_zero"]).sum()) for _, sub in cell_specs]

    ax1.bar(xb, z_cnts_b, width=0.56, color=PALETTE["agl_zero"], label="AGL == 0")
    ax1.bar(xb, p_cnts_b, width=0.56, bottom=z_cnts_b, color=PALETTE["agl_pos"], alpha=0.85, label="AGL > 0")

    max_y = max(z + p for z, p in zip(z_cnts_b, p_cnts_b))
    for i, (zc, pc) in enumerate(zip(z_cnts_b, p_cnts_b)):
        tot_cell = zc + pc
        ax1.text(
            i,
            tot_cell + max_y * 0.018,
            f"Total: {tot_cell:,}\n(AGL=0: {zc:,})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#222222",
        )

    ax1.set_title("B. Exact School Counts by Ward × K-Means Cell & AGL Status")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for lbl, _ in cell_specs])
    ax1.set_ylabel("Number of Schools")
    ax1.set_ylim(0, max_y * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Concentration of Exact Zero At-Grade-Level Schools Across K-Means and Ward Partitions",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig04_cluster1_sensitivity_profiles(
    profile_df: pd.DataFrame,
    out_path: Path,
    dpi: int,
) -> None:
    """Figure 4: Five-band comparison of Original Cluster 1, Cluster 1 (AGL > 0), and Cluster 2."""
    group_specs = [
        ("kmeans_c1_original", "Original K-Means Cluster 1", PALETTE["c1"]),
        ("kmeans_c1_agl_positive", "K-Means Cluster 1 (AGL > 0 only)", PALETTE["c1_pos"]),
        ("kmeans_c2_reference", "Original K-Means Cluster 2 (Ref)", PALETTE["c2"]),
    ]

    x = np.arange(len(BAND_LABELS))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), sharey=True)

    # Panel A: Unweighted School-Level Mean (%)
    ax0 = axes[0]
    for idx, (gid, glabel, color) in enumerate(group_specs):
        sub = profile_df[profile_df["group_id"] == gid].set_index("band_key").loc[BAND_KEYS]
        n_sch = int(sub.iloc[0]["school_count"])
        means = sub["mean_pct"].to_numpy()
        bars = ax0.bar(
            x + (idx - 1) * width,
            means,
            width=width,
            color=color,
            edgecolor="white",
            label=f"{glabel} (n={n_sch:,})",
            alpha=0.92,
        )
        for bar, m in zip(bars, means):
            ax0.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + 0.7,
                f"{m:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax0.set_title("A. Unweighted School-Level Mean Composition (%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
    ax0.set_ylabel("Proficiency Band Share (%)")
    ax0.set_ylim(0, 56)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # Panel B: Learner-Weighted Pooled Composition (%)
    ax1 = axes[1]
    for idx, (gid, glabel, color) in enumerate(group_specs):
        sub = profile_df[profile_df["group_id"] == gid].set_index("band_key").loc[BAND_KEYS]
        n_lrn = int(sub.iloc[0]["learner_count"])
        pooled = sub["pooled_learner_weighted_pct"].to_numpy()
        bars = ax1.bar(
            x + (idx - 1) * width,
            pooled,
            width=width,
            color=color,
            edgecolor="white",
            label=f"{glabel} ({n_lrn:,} learners)",
            alpha=0.92,
        )
        for bar, p in zip(bars, pooled):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                p + 0.7,
                f"{p:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax1.set_title("B. Learner-Weighted Pooled Composition (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(BAND_LABELS, rotation=15, ha="right")
    ax1.set_ylim(0, 56)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    fig.suptitle(
        "Sensitivity of K-Means Cluster 1 Descriptive Profile to Excluding AGL-Zero Schools (No Reclustering)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _solve_circle_distance_for_overlap(r1: float, r2: float, target_area: float) -> float:
    """Compute center-to-center distance d giving exact two-circle intersection area."""
    max_area = math.pi * (min(r1, r2) ** 2)
    if target_area <= 0.0:
        return r1 + r2 + 0.12 * max(r1, r2)
    if target_area >= max_area:
        return abs(r1 - r2)

    lo = abs(r1 - r2) + 1e-9
    hi = r1 + r2 - 1e-9

    def overlap_area(d: float) -> float:
        c1 = max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1)))
        c2 = max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2)))
        term = max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
        return r1 * r1 * math.acos(c1) + r2 * r2 * math.acos(c2) - 0.5 * math.sqrt(term)

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if overlap_area(mid) > target_area:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def plot_fig05_ward_agl_zero_intersection(
    df: pd.DataFrame,
    overlap_summary: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """
    Figure 5: Proportional Euler/Venn diagram of Smaller Ward Cluster vs. AGL-Zero subset
    paired with exact disjoint K-Means cluster breakdown.
    """
    m_ws = df["ward_is_small_cluster"].to_numpy()
    m_az = df["agl_zero"].to_numpy()
    m_c1 = (df["cluster_k2"] == 1).to_numpy()

    n_ws = int(m_ws.sum())
    n_az = int(m_az.sum())
    n_both = int(np.logical_and(m_ws, m_az).sum())
    n_ws_only = n_ws - n_both
    n_az_only = n_az - n_both
    n_neither = int(np.logical_and(~m_ws, ~m_az).sum())
    jacc = overlap_summary["jaccard_ward_small_vs_all_agl_zero"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # Panel A: Proportional Euler/Venn diagram
    ax0 = axes[0]
    r_ws = math.sqrt(n_ws / math.pi)
    r_az = math.sqrt(n_az / math.pi)
    d = _solve_circle_distance_for_overlap(r_ws, r_az, float(n_both))

    x_ws = -0.5 * d
    x_az = 0.5 * d

    circ_ws = mpatches.Circle(
        (x_ws, 0.0),
        r_ws,
        facecolor=PALETTE["ward_small"],
        edgecolor="#5B1B42",
        linewidth=2.0,
        alpha=0.38,
    )
    circ_az = mpatches.Circle(
        (x_az, 0.0),
        r_az,
        facecolor=PALETTE["agl_zero"],
        edgecolor="#3B0922",
        linewidth=2.0,
        alpha=0.38,
    )
    ax0.add_patch(circ_ws)
    ax0.add_patch(circ_az)

    # Exact region annotations
    left_label_x = x_ws - 0.48 * r_ws
    right_label_x = x_az + 0.48 * r_az
    ax0.text(
        left_label_x,
        0.0,
        f"Ward Small Only\n(AGL > 0)\n{n_ws_only:,}\n({100.0 * n_ws_only / n_ws:.1f}% of Ward Small)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#2B0B1E",
    )
    ax0.text(
        0.0,
        0.0,
        f"Overlap\n{n_both:,}\n({100.0 * n_both / n_ws:.1f}% Ward Small\n{100.0 * n_both / n_az:.1f}% AGL=0)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.88),
    )
    ax0.text(
        right_label_x,
        0.0,
        f"AGL == 0 Only\n(Ward Large)\n{n_az_only:,}\n({100.0 * n_az_only / n_az:.1f}% of AGL=0)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#2B0618",
    )

    max_r = max(r_ws, r_az)
    ax0.text(
        x_ws,
        r_ws + 0.14 * max_r,
        f"Smaller Ward Cluster\n(n = {n_ws:,})",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#5B1B42",
    )
    ax0.text(
        x_az,
        r_az + 0.14 * max_r,
        f"All AGL == 0 Schools\n(n = {n_az:,})",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#3B0922",
    )
    ax0.text(
        0.0,
        -max_r - 0.20 * max_r,
        f"Union = {n_ws_only + n_both + n_az_only:,} | Neither (Ward Large & AGL > 0) = {n_neither:,} | "
        f"Jaccard = {jacc:.4f}",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#333333",
    )

    ax0.set_xlim(x_ws - r_ws - 0.35 * max_r, x_az + r_az + 0.35 * max_r)
    ax0.set_ylim(-max_r - 0.42 * max_r, max_r + 0.48 * max_r)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title("A. Area-Proportional Intersection (Exact Counts)", pad=8)

    # Panel B: Disjoint Subsets Decomposed by K-Means Cluster 1 vs Cluster 2
    ax1 = axes[1]
    disjoint_specs = [
        ("Ward Small Only\n(AGL > 0)", m_ws & (~m_az)),
        ("Overlap\n(Ward Small ∩ AGL=0)", m_ws & m_az),
        ("AGL == 0 Only\n(Ward Large ∩ AGL=0)", (~m_ws) & m_az),
        ("Neither\n(Ward Large ∩ AGL>0)", (~m_ws) & (~m_az)),
    ]
    xb = np.arange(len(disjoint_specs))
    c1_vals = [int(np.logical_and(mask, m_c1).sum()) for _, mask in disjoint_specs]
    c2_vals = [int(np.logical_and(mask, ~m_c1).sum()) for _, mask in disjoint_specs]

    ax1.bar(xb, c1_vals, width=0.56, color=PALETTE["c1"], label="K-Means Cluster 1")
    ax1.bar(xb, c2_vals, width=0.56, bottom=c1_vals, color=PALETTE["c2"], label="K-Means Cluster 2")

    max_b = max(a + b for a, b in zip(c1_vals, c2_vals))
    for i, (v1, v2) in enumerate(zip(c1_vals, c2_vals)):
        tot = v1 + v2
        ax1.text(
            i,
            tot + max_b * 0.018,
            f"Total: {tot:,}\n(C1: {v1:,} | C2: {v2:,})",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )

    ax1.set_title("B. Exact Disjoint Partition by K-Means Cluster Membership")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([lbl for lbl, _ in disjoint_specs])
    ax1.set_ylabel("Number of Schools")
    ax1.set_ylim(0, max_b * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    fig.suptitle(
        "Smaller Ward Cluster and Exact AGL-Zero Subset: Overlap & K-Means Decomposition",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Interpretation Summary & Run Metadata Writers
# ---------------------------------------------------------------------------

def write_interpretation_summary(
    out_path: Path,
    val_summary: dict[str, Any],
    ward_summary: dict[str, Any],
    agl_km_summary: dict[str, Any],
    overlap_summary: dict[str, Any],
    nesting_validation: dict[str, Any],
    sens_summary: dict[str, Any],
    sens_df: pd.DataFrame,
) -> None:
    """Write structured, non-overclaiming Markdown interpretation summary from run metrics."""
    c1_z = agl_km_summary["counts_matrix"]["K-Means Cluster 1"]["AGL == 0"]
    c1_p = agl_km_summary["counts_matrix"]["K-Means Cluster 1"]["AGL > 0"]
    c2_z = agl_km_summary["counts_matrix"]["K-Means Cluster 2"]["AGL == 0"]
    c2_p = agl_km_summary["counts_matrix"]["K-Means Cluster 2"]["AGL > 0"]

    c1_z_pct = 100.0 * c1_z / (c1_z + c1_p)
    c2_z_pct = 100.0 * c2_z / (c2_z + c2_p)
    agl0_in_c1_pct = 100.0 * c1_z / (c1_z + c2_z)

    lines = [
        "# Phase 04 Diagnostic Summary: AGL-Zero Sensitivity and Ward Cluster Overlap",
        "",
        "## Scope and Diagnostic Framing",
        "- This analysis is a **boundary-subset and profile-sensitivity diagnostic** of the authoritative "
        "two-cluster Hellinger K-Means partition (`N = 5,841` schools; `645,545` learners; "
        "Cluster 1 = `2,717`, Cluster 2 = `3,124`).",
        "- Cluster labels (`Cluster 1` and `Cluster 2`) are descriptive presentation labels, "
        "not public quality rankings.",
        "- No new k-selection was conducted and the authoritative K-Means partition was not refit.",
        "",
        "## 1. Cohort Validation and Ward k=2 Reproduction",
        f"- **Authoritative cohort verified:** `{val_summary['total_schools']:,}` schools "
        f"(`{val_summary['total_learners']:,}` total learners), exact 1-to-1 join on `school_id`, "
        "with all five proficiency count columns summing to `n_test_takers`.",
        f"- **Ward k=2 reproduction verified:** cluster sizes = `{ward_summary['large_cluster_size']:,}` "
        f"and `{ward_summary['small_cluster_size']:,}`; Ward vs. K-Means ARI = "
        f"`{ward_summary['ward_vs_kmeans_ari']:.6f}` (NMI = `{ward_summary['ward_vs_kmeans_nmi']:.6f}`).",
        f"- **Smaller Ward cluster AGL summary:** mean AGL = `{ward_summary['smaller_ward_mean_agl_pct']:.4f}%`, "
        f"median AGL = `{ward_summary['smaller_ward_median_agl_pct']:.4f}%`.",
        f"- **Automated nesting assertions passed:** `{nesting_validation['all_assertions_passed']}` "
        f"(`{nesting_validation['passed_count']}/{nesting_validation['total_checks']}` checks verified).",
        "",
        "## 2. Research Question Findings",
        "",
        "### RQ1: Do schools with zero At Grade Level counts concentrate in Cluster 1?",
        f"- **Yes.** Across the `{c1_z + c2_z:,}` schools with exact `school_at_grade_level_total == 0`, "
        f"`{c1_z:,}` (`{agl0_in_c1_pct:.2f}%`) fall in K-Means Cluster 1 and `{c2_z:,}` "
        f"(`{100.0 - agl0_in_c1_pct:.2f}%`) fall in K-Means Cluster 2.",
        f"- Within Cluster 1, `{c1_z:,}` of `{c1_z + c1_p:,}` schools (`{c1_z_pct:.2f}%`) have zero AGL "
        f"learners, compared with `{c2_z:,}` of `{c2_z + c2_p:,}` schools (`{c2_z_pct:.2f}%`) in Cluster 2 "
        f"(descriptive Cramér's V = `{agl_km_summary['descriptive_cramers_v']:.4f}`; descriptive only "
        "because both variables derive from the same proficiency compositions).",
        "",
        "### RQ2: How much overlap exists between the smaller Ward cluster, K-Means clusters, and AGL-zero schools?",
        f"- **Complete nesting inside Cluster 1:** All `{overlap_summary['ward_small_in_kmeans_c1']:,}` "
        f"of the `{overlap_summary['ward_small_total']:,}` smaller-Ward schools "
        f"(`{overlap_summary['ward_small_in_kmeans_c1_pct']:.2f}%`) belong to Hellinger K-Means Cluster 1, "
        f"and `{overlap_summary['ward_small_in_kmeans_c2']:,}` (`{overlap_summary['ward_small_in_kmeans_c2_pct']:.2f}%`) "
        "belong to Cluster 2.",
        f"- **Composition by AGL-zero status:** Within the `{overlap_summary['ward_small_total']:,}` "
        "smaller-Ward schools:",
        f"  - Schools with exact `AGL == 0`: `{overlap_summary['ward_small_agl_zero']:,}` "
        f"(`{overlap_summary['ward_small_agl_zero_pct']:.2f}%` of the smaller Ward cluster; "
        f"capturing `{overlap_summary['ward_small_agl_zero']:,}` of the `{c1_z + c2_z:,}` cohort-wide AGL-zero schools).",
        f"  - Schools with positive AGL counts (`AGL > 0`): `{overlap_summary['ward_small_agl_positive']:,}` "
        f"(`{overlap_summary['ward_small_agl_positive_pct']:.2f}%` of the smaller Ward cluster).",
        "- **Set similarity and three-way intersection:**",
        f"  - Jaccard similarity between smaller Ward cluster and all AGL-zero schools: "
        f"`{overlap_summary['jaccard_ward_small_vs_all_agl_zero']:.6f}`.",
        f"  - Three-way intersection (`Smaller Ward Cluster ∩ K-Means Cluster 1 ∩ AGL == 0`): "
        f"`{overlap_summary['ward_small_c1_agl_zero']:,}` schools "
        f"(Jaccard vs. Cluster 1 AGL-zero = `{overlap_summary['jaccard_ward_small_vs_c1_agl_zero']:.6f}`).",
        "",
        "### RQ3: Does removing AGL-zero schools materially change K-Means Cluster 1's descriptive profile?",
        f"- Excluding the `{sens_summary['removed_agl_zero_schools']:,}` AGL-zero schools "
        f"(`{sens_summary['removed_agl_zero_school_pct']:.2f}%` of Cluster 1 schools; "
        f"`{sens_summary['removed_agl_zero_learner_pct']:.2f}%` of Cluster 1 learners) leaves "
        f"`{sens_summary['c1_agl_positive_schools']:,}` positive-AGL schools in Cluster 1. "
        "Across all five proficiency bands, the descriptive profile of those "
        f"`{sens_summary['c1_agl_positive_schools']:,}` positive-AGL schools remains distinct from Cluster 2:",
        "",
        "| Proficiency Band | C1 Orig Mean (%) | C1 (AGL>0) Mean (%) | C2 Ref Mean (%) | Shift (C1 AGL>0 - C1 Orig) | Shift as % of C1–C2 Gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for _, r in sens_df.iterrows():
        lines.append(
            f"| {r['band_label']} | {r['c1_orig_mean_pct']:.2f}% | {r['c1_agl_pos_mean_pct']:.2f}% | "
            f"{r['c2_ref_mean_pct']:.2f}% | {r['delta_mean_pct_c1_pos_minus_orig']:+.2f} pp | "
            f"{r['shift_as_pct_of_c1_c2_mean_gap']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### RQ4: Boundary subset vs. nested structural grouping",
            "- The smaller Ward cluster is entirely nested within Hellinger K-Means Cluster 1. "
            "It captures a concentrated low-AGL subset, including 719 schools with zero AGL learners "
            "and 70 schools with positive AGL counts. It is not an alternative partition cutting across "
            "both Hellinger clusters.",
            f"- The modest global agreement (`ARI = {ward_summary['ward_vs_kmeans_ari']:.6f}`, "
            f"`NMI = {ward_summary['ward_vs_kmeans_nmi']:.6f}`) reflects granularity and size asymmetry "
            f"(`789` vs. `2,717` schools), not cross-cutting cluster assignments.",
            "",
            "## Explicit Interpretation Restrictions",
            "1. **Do not describe the smaller Ward cluster as a separate school-quality type** or superior typology.",
            "2. **Do not claim that Ward clustering validates Hellinger K-Means** (nor that low ARI invalidates it).",
            "3. **Do not claim that every smaller-Ward school has AGL zero** "
            f"(`{overlap_summary['ward_small_agl_positive']:,}` smaller-Ward schools have positive AGL counts).",
            "4. **Do not state that the smaller Ward cluster crosses both Hellinger clusters** "
            f"(`{overlap_summary['ward_small_in_kmeans_c1']:,}/{overlap_summary['ward_small_total']:,}` "
            "are nested inside Cluster 1).",
            "5. **Do not claim that removing AGL-zero schools independently validates the entire partition** "
            "(this is a descriptive boundary-subset and profile-sensitivity diagnostic).",
            "6. **Treat school IDs strictly as administrative identifiers, never as public rankings.**",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 04: AGL-Zero Sensitivity and Ward Cluster Overlap Diagnostic"
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Path to repository root (finalProjRevision/). Auto-discovered if omitted.",
    )
    parser.add_argument(
        "--raw-data",
        type=str,
        default=str(DEFAULT_RAW_DATA_REL),
        help="Relative or absolute path to CRLA_2025_2026.csv.",
    )
    parser.add_argument(
        "--assignments",
        type=str,
        default=str(DEFAULT_ASSIGNMENTS_REL),
        help="Relative or absolute path to authoritative k=2 cluster_assignments.csv.",
    )
    parser.add_argument(
        "--exp06-script",
        type=str,
        default=str(DEFAULT_EXP06_SCRIPT_REL),
        help="Relative or absolute path to exp06_ward_cross_method.py.",
    )
    parser.add_argument(
        "--output-base",
        type=str,
        default=str(DEFAULT_OUTPUT_BASE_REL),
        help="Relative or absolute base directory for timestamped run outputs.",
    )
    parser.add_argument(
        "--max-memory-gb",
        type=float,
        default=4.0,
        help="Safe memory ceiling (GB) before running Ward hierarchical clustering.",
    )
    parser.add_argument(
        "--ari-tol",
        type=float,
        default=1e-3,
        help="Absolute tolerance for Ward vs K-Means ARI verification against 0.1131.",
    )
    parser.add_argument(
        "--size-tol",
        type=int,
        default=0,
        help="Absolute count tolerance for Ward cluster size verification against (5052, 789).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution (DPI) for diagnostic figures.",
    )
    return parser.parse_args()


def resolve_path(repo_root: Path, path_str: str) -> Path:
    p = Path(path_str).expanduser()
    return p.resolve() if p.is_absolute() else (repo_root / p).resolve()


def main() -> int:
    args = parse_args()
    repo_root = discover_repo_root(args.repo_root)

    raw_path = resolve_path(repo_root, args.raw_data)
    assign_path = resolve_path(repo_root, args.assignments)
    exp06_path = resolve_path(repo_root, args.exp06_script)
    output_base = resolve_path(repo_root, args.output_base)

    dirs = create_run_directories(output_base)
    logger = configure_logging(dirs["logs"] / "phase04_agl_zero_ward_sensitivity.log")

    logger.info("=== Phase 04: AGL-Zero Sensitivity and Ward Cluster Overlap ===")
    logger.info("Repository root : %s", repo_root)
    logger.info("Run output dir  : %s", dirs["run"])
    logger.info("Python version  : %s", platform.python_version())

    metadata: dict[str, Any] = {
        "phase": "PHASE_04_AGL_ZERO_WARD_SENSITIVITY",
        "timestamp_started": datetime.now().isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "repo_root": str(repo_root),
        "run_dir": str(dirs["run"]),
        "inputs": {
            "raw_data": str(raw_path),
            "authoritative_assignments": str(assign_path),
            "exp06_reference_script": str(exp06_path),
        },
        "parameters": {
            "max_memory_gb": args.max_memory_gb,
            "ari_tol": args.ari_tol,
            "size_tol": args.size_tol,
            "dpi": args.dpi,
        },
        "status": "RUNNING",
    }
    metadata_path = dirs["run"] / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    try:
        # Inspect Experiment 06 reference implementation first
        exp06_info = inspect_exp06_script(exp06_path, logger)
        (dirs["diagnostics"] / "exp06_inspection.json").write_text(
            json.dumps(exp06_info, indent=2), encoding="utf-8"
        )
        metadata["exp06_inspection"] = exp06_info

        # Task 1: Validate authoritative cohort
        df, val_df, val_summary = validate_and_load_cohort(
            raw_path=raw_path,
            assign_path=assign_path,
            sort_by_school_id=exp06_info["sorts_by_school_id"],
            logger=logger,
        )
        val_df.to_csv(dirs["tables"] / "cohort_validation.csv", index=False)
        (dirs["diagnostics"] / "cohort_validation_report.json").write_text(
            json.dumps(val_summary, indent=2), encoding="utf-8"
        )
        metadata["cohort_validation"] = {
            k: v for k, v in val_summary.items() if k != "checks"
        }

        # Task 2: Reproduce Ward k=2 assignment and verify exact agreement
        df_raw_full = pd.read_csv(raw_path)
        df_assign_full = pd.read_csv(assign_path)
        df, _repro_df, ward_summary = reproduce_and_verify_ward(
            df=df,
            df_raw=df_raw_full,
            df_assign=df_assign_full,
            exp06_info=exp06_info,
            max_memory_gb=args.max_memory_gb,
            ari_tol=args.ari_tol,
            size_tol=args.size_tol,
            dirs=dirs,
            logger=logger,
        )
        metadata["ward_reproduction"] = ward_summary

        # Save per-school Ward labels in a clearly marked diagnostic file (not a ranking)
        diag_school_df = df[
            [
                "school_id",
                "n_test_takers",
                "cluster_k2",
                "kmeans_label",
                "ward_raw_label",
                "ward_cluster_short",
                "school_at_grade_level_total",
                "agl_zero",
            ]
        ].copy()
        diag_school_df["diagnostic_notice"] = (
            "DIAGNOSTIC_ONLY_SCHOOL_ID_IS_IDENTIFIER_NOT_PUBLIC_RANKING"
        )
        diag_school_df.to_csv(
            dirs["diagnostics"] / "diagnostic_school_ward_assignments.csv", index=False
        )

        # Task 3: Cross-tabulate AGL-zero status vs K-Means membership (and Ward membership)
        agl_km_df, agl_km_summary = build_agl_crosstab_table(
            df=df,
            group_col="kmeans_label",
            group_order=["K-Means Cluster 1", "K-Means Cluster 2"],
            group_label_header="kmeans_cluster",
            note_text=(
                "Descriptive only: Cramers V is not an independent validation because both "
                "cluster assignments and AGL-zero status derive from the same school compositions."
            ),
        )
        agl_km_df.to_csv(dirs["tables"] / "agl_zero_by_kmeans_cluster.csv", index=False)

        agl_ward_df, agl_ward_summary = build_agl_crosstab_table(
            df=df,
            group_col="ward_cluster_short",
            group_order=["Ward Smaller Cluster", "Ward Larger Cluster"],
            group_label_header="ward_cluster",
            note_text=(
                "Descriptive only: Cramers V is not an independent validation because both "
                "Ward cluster assignments and AGL-zero status derive from the same school compositions."
            ),
        )
        agl_ward_df.to_csv(dirs["tables"] / "agl_zero_by_ward_cluster.csv", index=False)

        metadata["agl_zero_by_kmeans"] = agl_km_summary
        metadata["agl_zero_by_ward"] = agl_ward_summary

        # Task 4: Ward overlap analysis and strict nesting assertions
        wk_df, overlap_df, overlap_summary = analyze_ward_overlap(
            df=df, ward_summary=ward_summary, logger=logger
        )
        nesting_val_df, nesting_val_report = validate_ward_nesting_invariants(
            df=df, overlap_summary=overlap_summary, logger=logger
        )
        wk_df.to_csv(dirs["tables"] / "ward_kmeans_crosstab.csv", index=False)
        overlap_df.to_csv(dirs["tables"] / "ward_small_cluster_overlap.csv", index=False)
        nesting_val_df.to_csv(dirs["tables"] / "ward_nesting_validation.csv", index=False)
        (dirs["diagnostics"] / "ward_nesting_validation.json").write_text(
            json.dumps(nesting_val_report, indent=2), encoding="utf-8"
        )
        metadata["ward_overlap"] = overlap_summary
        metadata["ward_nesting_validation"] = {
            k: v for k, v in nesting_val_report.items() if k != "checks"
        }

        # Task 5: Descriptive profile sensitivity of Cluster 1 with and without AGL-zero schools
        profile_df, sens_df, sens_summary = compute_cluster1_sensitivity(df=df, logger=logger)
        profile_df.to_csv(
            dirs["tables"] / "cluster1_profile_with_without_agl_zero.csv", index=False
        )
        sens_df.to_csv(dirs["tables"] / "cluster1_agl_zero_sensitivity.csv", index=False)
        metadata["cluster1_sensitivity"] = sens_summary

        # Task 6: Generate all 5 figures
        configure_plot_style()
        logger.info("Generating 5 diagnostic figures in %s ...", dirs["figures"])
        plot_fig01_ward_kmeans_heatmap(
            df=df,
            ward_summary=ward_summary,
            out_path=dirs["figures"] / "fig01_ward_vs_kmeans_contingency_heatmap.png",
            dpi=args.dpi,
        )
        plot_fig02_ward_small_vs_kmeans_composition(
            df=df,
            out_path=dirs["figures"] / "fig02_ward_small_cluster_vs_kmeans_composition.png",
            dpi=args.dpi,
        )
        plot_fig03_agl_zero_prevalence(
            df=df,
            out_path=dirs["figures"] / "fig03_agl_zero_prevalence_by_kmeans_and_ward.png",
            dpi=args.dpi,
        )
        plot_fig04_cluster1_sensitivity_profiles(
            profile_df=profile_df,
            out_path=dirs["figures"] / "fig04_cluster1_with_without_agl_zero_profiles.png",
            dpi=args.dpi,
        )
        plot_fig05_ward_agl_zero_intersection(
            df=df,
            overlap_summary=overlap_summary,
            out_path=dirs["figures"] / "fig05_ward_small_agl_zero_intersection.png",
            dpi=args.dpi,
        )

        # Write interpretation summary & finalize metadata
        write_interpretation_summary(
            out_path=dirs["run"] / "interpretation_summary.md",
            val_summary=val_summary,
            ward_summary=ward_summary,
            agl_km_summary=agl_km_summary,
            overlap_summary=overlap_summary,
            nesting_validation=nesting_val_report,
            sens_summary=sens_summary,
            sens_df=sens_df,
        )

        metadata["status"] = "COMPLETED"
        metadata["timestamp_completed"] = datetime.now().isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("Phase 04 completed successfully. Outputs written to: %s", dirs["run"])
        return 0

    except Exception as exc:
        logger.exception("Phase 04 terminated with error: %s", exc)
        metadata["status"] = "FAILED"
        metadata["error"] = str(exc)
        metadata["timestamp_failed"] = datetime.now().isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())