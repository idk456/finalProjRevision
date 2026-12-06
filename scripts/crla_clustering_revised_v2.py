"""CRLA 2025-2026 school-level clustering pipeline using zero-preserving Hellinger K-Means.

Research title:
    A Cluster-Based Analysis of School-Level Literacy Proficiency Patterns Across Selected
    Philippine Regions Using DepEd CRLA 2025-2026 Data

Methodology:
    - Unit of analysis: the school (unweighted school-level compositions; n_test_takers >= 12).
    - Feature representation: Hellinger square-root transformed school-level proficiency
      proportions h_{ij} = sqrt(p_{ij}), where p_{ij} = x_{ij} / sum_{m=1}^5 x_{im}.
    - Zero handling: exact zero preservation (no Bayesian-multiplicative GBM replacement,
      no pseudocounts, no epsilon offsets, no CLR or logarithmic transformations).
    - Clustering algorithm: Euclidean K-Means in Hellinger-transformed space (proportional to
      Hellinger distance d_H(p_i, p_l) = (1 / sqrt(2)) * ||h_i - h_l||_2).

Execution examples (PowerShell):
    python .\\scripts\\crla_clustering_revised_v2.py --quick-mode
    python .\\scripts\\crla_clustering_revised_v2.py
    python .\\scripts\\crla_clustering_revised_v2.py --selected-k 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)


# =============================================================================
# 0. CONFIGURATION CONSTANTS
# =============================================================================

DATA_FILE_RELATIVE = Path("data") / "CRLA_2025_2026.csv"
DATA_PATH_ENV_VAR = "CRLA_DATA_PATH"

MIN_SCHOOL_SIZE = 12
ALTERNATIVE_MIN_SCHOOL_SIZE = 20

K_CANDIDATES: list[int] = list(range(2, 9))
PRIMARY_INSPECTION_K = 3  # Default focus k for multi-k summary figures/diagnostics when --selected-k is None

RANDOM_STATE = 42
KMEANS_KWARGS: dict[str, object] = {
    "init": "k-means++",
    "n_init": 50,
    "max_iter": 500,
    "algorithm": "lloyd",
    "random_state": RANDOM_STATE,
}

INIT_STABILITY_REPEATS = 30
RESAMPLING_REPEATS = 30
RESAMPLING_FRACTION = 0.80

EXPECTED_TOTAL_SCHOOLS = 6121
EXPECTED_PRIMARY_SCHOOLS = 5841
EXPECTED_EXCLUDED_SCHOOLS = 280
EXPECTED_ZERO_CONTAINING_SCHOOLS = 2094
EXPECTED_ZERO_FREE_SCHOOLS = 3747
EXPECTED_ZERO_COMPONENTS = 2789
EXPECTED_SENSITIVITY_20_SCHOOLS = 5407

EXPECTED_REGIONS = ("CAR", "Region I", "Region III", "Region VIII", "Region IX")
DESCRIPTOR_COLUMNS = ("region", "division", "language")

SIZE_CATEGORIES = ["<12", "12-19", "20-49", "50-99", "100+"]
SIZE_BINS = [-np.inf, 11, 19, 49, 99, np.inf]

BLOCK_MIN_DENOMINATORS = (1, 5, 10)
BLOCK_DENOMINATOR_REPORT_CUTS = (5, 10, 12)


# =============================================================================
# 1. COLUMN DEFINITIONS AND INTERPRETATION NOTES
# =============================================================================

BANDS = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

BAND_SHORT_LABELS = {
    "low_emerging": "LE",
    "high_emerging": "HE",
    "developing": "D",
    "transitioning": "T",
    "at_grade_level": "AGL",
}

BAND_LABELS = {
    "low_emerging": "Low Emerging",
    "high_emerging": "High Emerging",
    "developing": "Developing",
    "transitioning": "Transitioning",
    "at_grade_level": "At Grade Level",
}

AT_GRADE_IDX = BANDS.index("at_grade_level")

COUNT_COLUMNS = [
    "school_low_emerging_total",
    "school_high_emerging_total",
    "school_developing_total",
    "school_transitioning_total",
    "school_at_grade_level_total",
]
SCHOOL_TOTAL_COLUMNS = COUNT_COLUMNS
SCHOOL_PERCENT_COLUMNS = [f"school_{band}_percent" for band in BANDS]

ASSESSMENT_BLOCKS = {
    "Grade 1 Mother Tongue": ("g1_mt", "g1_mt_total"),
    "Grade 2 Mother Tongue": ("g2_mt", "g2_mt_total"),
    "Grade 2 Filipino": ("g2_fil", "g2_fil_total"),
    "Grade 3 Mother Tongue": ("g3_mt", "g3_mt_total"),
    "Grade 3 Filipino": ("g3_fil", "g3_fil_total"),
    "Grade 3 English": ("g3_eng", "g3_eng_total"),
}

INTERPRETATION_NOTE = (
    "Interpretation & Methodological Cautions\n"
    "-----------------------------------------\n"
    "* Cluster labels (Cluster 1..k) are ordered by ascending mean At Grade Level share FOR\n"
    "  PRESENTATION CONSISTENCY ONLY. They are neutral exploratory labels, NOT quality rankings.\n"
    "* Hellinger transformation preserves observed zeros without replacement, but does not prove\n"
    "  that observed zeros are structural rather than sampling zeros.\n"
    "* Hellinger transformation does not remove sampling variance from small school denominators.\n"
    "* Unweighted school-level means and medians are primary (the school is the research unit);\n"
    "  pooled student-weighted percentages are supplementary.\n"
    "* Cluster separation in Hellinger space is not equivalent to instructional quality or\n"
    "  official DepEd school classification.\n"
    "* K-Means partitions any continuous or discrete cloud into k groups even when discrete\n"
    "  natural clusters do not exist; high silhouette or ARI indicates geometric separation or\n"
    "  partition stability, not substantive validity.\n"
)


# =============================================================================
# 2. SETTINGS AND LOGGING
# =============================================================================

@dataclass(frozen=True)
class Settings:
    """Immutable run configuration passed explicitly across pipeline stages."""

    project_root: Path | None = None
    data_path: Path | None = None
    output_root: Path | None = None
    baseline_assignments_path: Path | None = None
    min_school_size: int = MIN_SCHOOL_SIZE
    alternative_min_school_size: int = ALTERNATIVE_MIN_SCHOOL_SIZE
    k_values: tuple[int, ...] = tuple(K_CANDIDATES)
    selected_k: int | None = None
    random_state: int = RANDOM_STATE
    n_init: int = int(KMEANS_KWARGS["n_init"])
    max_iter: int = int(KMEANS_KWARGS["max_iter"])
    algorithm: str = str(KMEANS_KWARGS["algorithm"])
    init_stability_repeats: int = INIT_STABILITY_REPEATS
    resampling_repeats: int = RESAMPLING_REPEATS
    resampling_fraction: float = RESAMPLING_FRACTION
    run_zero_free_analysis: bool = True
    run_threshold_sensitivity: bool = True
    quick_mode: bool = False
    strict_dataset_checks: bool = True
    block_min_denominators: tuple[int, ...] = BLOCK_MIN_DENOMINATORS
    block_report_cuts: tuple[int, ...] = BLOCK_DENOMINATOR_REPORT_CUTS
    expected_regions: tuple[str, ...] = EXPECTED_REGIONS
    descriptor_columns: tuple[str, ...] = DESCRIPTOR_COLUMNS


def build_settings() -> Settings:
    return Settings()


def validate_settings(cfg: Settings) -> None:
    if cfg.min_school_size < 1:
        raise ValueError("min_school_size must be >= 1.")
    if cfg.alternative_min_school_size <= cfg.min_school_size:
        raise ValueError("alternative_min_school_size must be strictly greater than min_school_size.")
    if not cfg.k_values or min(cfg.k_values) < 2:
        raise ValueError("k_values must contain integers >= 2.")
    if len(set(cfg.k_values)) != len(cfg.k_values):
        raise ValueError("k_values must not contain duplicates.")
    if cfg.selected_k is not None and cfg.selected_k not in cfg.k_values:
        raise ValueError(f"selected_k={cfg.selected_k} must be included in k_values={list(cfg.k_values)}.")
    if cfg.n_init < 1 or cfg.max_iter < 1:
        raise ValueError("n_init and max_iter must be >= 1.")
    if cfg.init_stability_repeats < 1 or cfg.resampling_repeats < 1:
        raise ValueError("Stability repeat counts must be >= 1.")
    if not (0.0 < cfg.resampling_fraction < 1.0):
        raise ValueError("resampling_fraction must be strictly between 0 and 1.")
    if 1 not in cfg.block_min_denominators:
        raise ValueError("block_min_denominators must include 1.")


def configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("crla_hellinger_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


# =============================================================================
# 3. PATH RESOLUTION, RUN DIRECTORIES, AND FILE HELPERS
# =============================================================================

def _search_roots(project_root: Path | None = None) -> list[Path]:
    starts: list[Path] = []
    if project_root is not None:
        starts.append(project_root.expanduser().resolve())
    starts.append(Path.cwd().resolve())
    try:
        starts.append(Path(__file__).resolve().parent)
    except NameError:
        pass
    roots: list[Path] = []
    for start in starts:
        for directory in [start, *start.parents]:
            if directory not in roots:
                roots.append(directory)
    return roots


def resolve_data_path(
    explicit: Path | None = None,
    project_root: Path | None = None,
    environ: dict[str, str] | None = None,
    search_roots: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Resolve (project_root, data_path) using env var, explicit path, or parent search."""
    env = os.environ if environ is None else environ
    from_env = env.get(DATA_PATH_ENV_VAR)
    given = from_env or (str(explicit) if explicit is not None else None)
    if given:
        path = Path(given).expanduser().resolve()
        if not path.is_file():
            source = f"environment variable {DATA_PATH_ENV_VAR}" if from_env else "--data-path"
            raise FileNotFoundError(f"Dataset not found at {path} (from {source}).")
        if project_root is not None:
            root = project_root.expanduser().resolve()
        else:
            root = path.parent.parent if path.parent.name.lower() == "data" else path.parent
        return root, path

    searched: list[str] = []
    for directory in (search_roots if search_roots is not None else _search_roots(project_root)):
        candidate = directory / DATA_FILE_RELATIVE
        searched.append(str(candidate))
        if candidate.is_file():
            root = project_root.expanduser().resolve() if project_root is not None else directory
            return root, candidate

    raise FileNotFoundError(
        f"Could not locate {DATA_FILE_RELATIVE}. Set {DATA_PATH_ENV_VAR} or pass --data-path.\n"
        "Searched:\n  " + "\n  ".join(searched)
    )


def create_run_directory(output_root: Path, now: datetime | None = None) -> dict[str, Path]:
    """Create a fresh timestamped Hellinger run directory without overwriting existing runs."""
    parent = output_root / "crla_clustering_results" / "hellinger_kmeans"
    stamp = (now or datetime.now()).strftime("run_%Y%m%d_%H%M%S")
    for suffix in [""] + [f"_{i:02d}" for i in range(1, 100)]:
        run_dir = parent / (stamp + suffix)
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        subdirs = {
            "root": run_dir,
            "final": run_dir / "final",
            "tables": run_dir / "tables",
            "figures": run_dir / "figures",
            "diagnostics": run_dir / "diagnostics",
            "validation": run_dir / "validation",
            "documentation": run_dir / "documentation",
        }
        for key, path in subdirs.items():
            if key != "root":
                path.mkdir()
        return subdirs
    raise RuntimeError(f"Unable to create a unique run directory under {parent}.")


def save_table(
    table: pd.DataFrame,
    path: Path,
    index: bool = False,
    index_label: str | None = None,
    mirror_paths: list[Path] | None = None,
) -> None:
    """Write CSV deterministically, refusing unnamed indexes, with optional mirror copies."""
    if index and index_label is None and table.index.name is None:
        raise ValueError(f"Refusing to write an unnamed index to {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index, index_label=index_label if index else None)
    if mirror_paths:
        for mirror in mirror_paths:
            mirror.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, mirror)


def save_plot(path: Path, fig: plt.Figure | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target = fig if fig is not None else plt.gcf()
    target.tight_layout()
    target.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(target)


def file_identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": digest.hexdigest(),
    }


# =============================================================================
# 4. DATA VALIDATION AND ZERO-PRESERVING HELLINGER TRANSFORMATION
# =============================================================================

def require_columns(data: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns:\n  " + "\n  ".join(missing)
        )


def validate_schoolwide_count_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Validate that the five school-wide count columns are finite, non-negative integers
    summing strictly to positive n_test_takers for every school.
    """
    require_columns(data, [*COUNT_COLUMNS, "n_test_takers", "school_id"])
    counts = data[COUNT_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if counts.isna().any().any():
        bad = counts.isna().sum()
        raise ValueError(f"Missing or non-numeric school-wide band counts:\n{bad[bad > 0]}")

    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("School-wide band counts contain non-finite values.")
    if (values < 0).any():
        raise ValueError("School-wide band counts contain negative values.")
    if not np.allclose(values, np.round(values), atol=1e-8, rtol=0):
        raise ValueError("School-wide band counts must be exact integers.")

    row_totals = values.sum(axis=1)
    if (row_totals <= 0).any():
        raise ValueError("At least one school has a non-positive total across the five bands.")

    expected_n = pd.to_numeric(data["n_test_takers"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(expected_n).all() or (expected_n <= 0).any():
        raise ValueError("n_test_takers must be finite and strictly positive.")

    mismatches = ~np.isclose(row_totals, expected_n, atol=0.0, rtol=0.0)
    if mismatches.any():
        bad_ids = data.loc[mismatches, "school_id"].astype(str).head(10).tolist()
        raise ValueError(
            f"School-wide counts do not sum to n_test_takers for {int(mismatches.sum())} school(s). "
            f"Examples: {', '.join(bad_ids)}"
        )

    return pd.DataFrame(
        np.round(values).astype(np.int64),
        columns=COUNT_COLUMNS,
        index=data.index,
    )


def counts_to_proportions_and_hellinger(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute observed proportions P and Hellinger-transformed matrix H = sqrt(P).

    Strictly preserves all observed zero components without replacement, pseudocounts,
    epsilon offsets, or logarithmic transforms.
    """
    x = np.asarray(counts, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(BANDS):
        raise ValueError(f"Expected a 2D count array with {len(BANDS)} columns, got shape {x.shape}.")
    if not np.isfinite(x).all():
        raise ValueError("Count matrix contains non-finite entries.")
    if (x < 0).any():
        raise ValueError("Count matrix contains negative entries.")

    row_totals = x.sum(axis=1, keepdims=True)
    if (row_totals <= 0).any():
        raise ValueError("Every school must have a strictly positive total count.")

    P = x / row_totals
    H = np.sqrt(P)
    # Guarantee exact IEEE-754 +0.0 on zero components
    zero_mask = x == 0
    H[zero_mask] = 0.0

    # Explicit mandatory numerical & zero-preservation assertions
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise AssertionError("Proportions P do not sum to 1.0 within tolerance.")
    if not np.isfinite(H).all():
        raise AssertionError("Hellinger matrix H contains non-finite values.")
    if not (H >= 0.0).all():
        raise AssertionError("Hellinger matrix H contains negative values.")
    if not np.array_equal(H[zero_mask], np.zeros_like(H[zero_mask])):
        raise AssertionError("Observed zero counts were not preserved as exact zeros in H.")
    if not np.array_equal(H == 0.0, zero_mask):
        raise AssertionError("Mismatch between zero locations in counts and zero locations in H.")

    return P, H


def validate_strict_dataset_expectations(
    df_full: pd.DataFrame,
    df_primary: pd.DataFrame,
    counts_primary: np.ndarray,
    df_sensitivity_20: pd.DataFrame,
) -> pd.DataFrame:
    """Verify exact known benchmarks of the Philippine CRLA 2025-2026 dataset."""
    n_total = len(df_full)
    n_primary = len(df_primary)
    n_excluded = n_total - n_primary
    zero_mask = counts_primary == 0
    n_zero_schools = int(zero_mask.any(axis=1).sum())
    n_zero_free = int((~zero_mask.any(axis=1)).sum())
    n_zero_components = int(zero_mask.sum())
    n_sens_20 = len(df_sensitivity_20)

    assertions = [
        ("total_dataset_schools", n_total, EXPECTED_TOTAL_SCHOOLS),
        ("primary_eligible_schools_n_ge_12", n_primary, EXPECTED_PRIMARY_SCHOOLS),
        ("excluded_schools_n_lt_12", n_excluded, EXPECTED_EXCLUDED_SCHOOLS),
        ("primary_zero_containing_schools", n_zero_schools, EXPECTED_ZERO_CONTAINING_SCHOOLS),
        ("primary_zero_free_schools", n_zero_free, EXPECTED_ZERO_FREE_SCHOOLS),
        ("primary_total_zero_components", n_zero_components, EXPECTED_ZERO_COMPONENTS),
        ("sensitivity_eligible_schools_n_ge_20", n_sens_20, EXPECTED_SENSITIVITY_20_SCHOOLS),
    ]

    records = []
    failures = []
    for name, observed, expected in assertions:
        passed = observed == expected
        records.append({
            "validation_rule": name,
            "observed": observed,
            "expected": expected,
            "passed": passed,
        })
        if not passed:
            failures.append(f"{name}: observed={observed}, expected={expected}")

    if failures:
        raise ValueError(
            "Dataset failed strict CRLA 2025-2026 validation invariants:\n  "
            + "\n  ".join(failures)
        )
    return pd.DataFrame(records)


def data_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive data-quality diagnostics on the full dataset."""
    checks: list[dict[str, object]] = []

    def add_check(name: str, value: object, notes: str = "") -> None:
        checks.append({"check": name, "result": value, "notes": notes})

    add_check("rows", len(df))
    add_check("columns", len(df.columns))
    add_check("missing_cells", int(df.isna().sum().sum()))
    add_check("duplicate_school_ids", int(df["school_id"].duplicated().sum()))
    add_check("schools_below_12_test_takers", int((df["n_test_takers"] < 12).sum()))
    add_check("schools_below_20_test_takers", int((df["n_test_takers"] < 20).sum()))
    add_check("distinct_regions", int(df["region"].nunique()))
    add_check(
        "schoolwide_band_count_sum_mismatches",
        int((df[COUNT_COLUMNS].sum(axis=1) != df["n_test_takers"]).sum()),
        "Five school-wide band counts compared against n_test_takers.",
    )

    if all(col in df.columns for col in SCHOOL_PERCENT_COLUMNS):
        supplied = df[SCHOOL_PERCENT_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        sums = np.nansum(supplied, axis=1)
        scale = 1.0 if abs(float(np.nanmedian(sums)) - 1.0) < abs(float(np.nanmedian(sums)) - 100.0) else 100.0
        closed = supplied / sums[:, None]
        count_derived = df[COUNT_COLUMNS].to_numpy(dtype=float) / df["n_test_takers"].to_numpy(dtype=float)[:, None]
        add_check(
            "max_abs_diff_supplied_pct_vs_count_proportions",
            float(np.nanmax(np.abs(closed - count_derived))),
            f"Supplied percentages (raw median sum={scale:g}) vs exact count-derived proportions.",
        )

    for block_name, (prefix, total_col) in ASSESSMENT_BLOCKS.items():
        if total_col in df.columns and all(f"{prefix}_{b}" in df.columns for b in BANDS):
            band_cols = [f"{prefix}_{b}" for b in BANDS]
            block_sum = df[band_cols].sum(axis=1)
            add_check(f"{block_name}_band_count_sum_mismatches", int((block_sum != df[total_col]).sum()))
            add_check(f"{block_name}_zero_totals", int(df[total_col].eq(0).sum()))

    return pd.DataFrame(checks)


def validate_regions(df: pd.DataFrame, expected: tuple[str, ...]) -> pd.DataFrame:
    observed = df["region"].fillna("Missing").astype(str).value_counts()
    rows = []
    for region in expected:
        schools = int(observed.get(region, 0))
        rows.append({
            "region": region,
            "schools": schools,
            "status": "expected_present" if schools > 0 else "expected_MISSING",
        })
    for region, schools in observed.items():
        if region not in expected:
            rows.append({
                "region": region,
                "schools": int(schools),
                "status": "UNEXPECTED_category",
            })
    return pd.DataFrame(rows)


def retention_table(df: pd.DataFrame, column: str, min_school_size: int) -> pd.DataFrame:
    d = df.copy()
    d[column] = d[column].fillna("Missing").astype(str)
    eligible = d["n_test_takers"] >= min_school_size
    table = pd.DataFrame({
        "total_schools_before_filtering": d.groupby(column).size(),
        "eligible_schools": eligible.groupby(d[column]).sum().astype(int),
    })
    table["excluded_schools"] = table["total_schools_before_filtering"] - table["eligible_schools"]
    table.loc["Total"] = table.sum()
    table["pct_eligible"] = table["eligible_schools"] / table["total_schools_before_filtering"] * 100.0
    table["pct_excluded"] = table["excluded_schools"] / table["total_schools_before_filtering"] * 100.0
    return table.rename_axis(column).reset_index()


# =============================================================================
# 5. ANALYSIS DATA CONTAINER
# =============================================================================

@dataclass
class HellingerAnalysisData:
    """Validated school-level dataset and Hellinger-transformed feature matrix."""

    schools: pd.DataFrame       # Filtered eligible schools
    counts_df: pd.DataFrame     # Validated integer count matrix
    counts: np.ndarray          # Float64 copy of counts_df (N x 5)
    P: np.ndarray               # Observed row-wise proportions (N x 5)
    H: np.ndarray               # Square-root Hellinger features sqrt(P) (N x 5)
    min_school_size: int
    subset_label: str

    @property
    def school_ids(self) -> np.ndarray:
        return self.schools["school_id"].astype(str).to_numpy()

    @property
    def n_test_takers(self) -> pd.Series:
        return self.schools["n_test_takers"]


def prepare_hellinger_data(
    df_full: pd.DataFrame,
    min_school_size: int,
    subset_label: str = "primary",
    zero_free_only: bool = False,
) -> HellingerAnalysisData:
    """Filter eligible schools and compute zero-preserving Hellinger features."""
    eligible = df_full.loc[df_full["n_test_takers"] >= min_school_size].copy()
    if eligible.empty:
        raise ValueError(f"No schools remain with n_test_takers >= {min_school_size}.")
    counts_df = validate_schoolwide_count_matrix(eligible)
    if zero_free_only:
        mask = (counts_df.to_numpy() > 0).all(axis=1)
        eligible = eligible.loc[mask].copy()
        counts_df = counts_df.loc[mask].copy()
        if eligible.empty:
            raise ValueError("No zero-free schools remain after filtering.")

    counts = counts_df.to_numpy(dtype=np.float64)
    P, H = counts_to_proportions_and_hellinger(counts)
    return HellingerAnalysisData(
        schools=eligible,
        counts_df=counts_df,
        counts=counts,
        P=P,
        H=H,
        min_school_size=min_school_size,
        subset_label=subset_label,
    )


# =============================================================================
# 6. K-MEANS FITTING, LABEL ORDERING, AND METRICS
# =============================================================================

@dataclass(frozen=True)
class KMeansFitResult:
    k: int
    labels_raw: np.ndarray
    labels_presented: np.ndarray
    label_mapping: pd.DataFrame
    centroids_hellinger: np.ndarray  # Ordered to match labels_presented (1..k -> index 0..k-1)
    inertia_hellinger: float
    n_iter: int
    converged: bool


def build_kmeans(cfg: Settings, n_clusters: int, random_state: int | None = None, n_init: int | None = None) -> KMeans:
    return KMeans(
        n_clusters=n_clusters,
        init=str(KMEANS_KWARGS["init"]),
        n_init=cfg.n_init if n_init is None else n_init,
        max_iter=cfg.max_iter,
        algorithm=cfg.algorithm,
        random_state=cfg.random_state if random_state is None else random_state,
    )


def relabel_clusters_deterministically(
    labels_raw: np.ndarray,
    at_grade_proportion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Order cluster IDs 1..k by ascending mean At Grade Level share for consistent reporting.

    Note: This ordering is strictly a presentation convention so cluster numbers remain
    comparable across tables and figures; it is NOT an evaluative ranking of school quality.
    """
    unique_ids = np.unique(labels_raw)
    means = {int(c): float(at_grade_proportion[labels_raw == c].mean()) for c in unique_ids}
    ordered_raw = sorted(unique_ids.tolist(), key=lambda c: (means[int(c)], int(c)))
    mapping = {int(old): new_idx for new_idx, old in enumerate(ordered_raw, start=1)}
    presented = np.array([mapping[int(c)] for c in labels_raw], dtype=np.int64)
    mapping_df = pd.DataFrame({
        "raw_kmeans_label": ordered_raw,
        "presented_cluster": [mapping[int(c)] for c in ordered_raw],
        "mean_at_grade_level_pct": [means[int(c)] * 100.0 for c in ordered_raw],
        "school_count": [int((labels_raw == c).sum()) for c in ordered_raw],
        "note": "ordered by ascending mean At Grade Level share for presentation only; not a quality ranking",
    })
    return presented, np.array(ordered_raw, dtype=np.int64), mapping_df


def fit_hellinger_kmeans(
    H: np.ndarray,
    P: np.ndarray,
    k: int,
    cfg: Settings,
    random_state: int | None = None,
    n_init: int | None = None,
) -> KMeansFitResult:
    """Fit Euclidean K-Means on Hellinger-transformed proportions H."""
    if k < 2 or k >= H.shape[0]:
        raise ValueError(f"k={k} is invalid for sample size n={H.shape[0]}.")
    model = build_kmeans(cfg, n_clusters=k, random_state=random_state, n_init=n_init)
    labels_raw = model.fit_predict(H).astype(np.int64)
    presented, ordered_raw, mapping_df = relabel_clusters_deterministically(
        labels_raw, P[:, AT_GRADE_IDX]
    )
    centroids_ordered = model.cluster_centers_[ordered_raw].copy()
    n_iter = int(model.n_iter_)
    converged = bool(n_iter < cfg.max_iter)

    if int(presented.size) != H.shape[0]:
        raise AssertionError("Cluster assignment count does not match fitted school count.")

    return KMeansFitResult(
        k=k,
        labels_raw=labels_raw,
        labels_presented=presented,
        label_mapping=mapping_df,
        centroids_hellinger=centroids_ordered,
        inertia_hellinger=float(model.inertia_),
        n_iter=n_iter,
        converged=converged,
    )


def evaluate_k_grid(
    data: HellingerAnalysisData,
    cfg: Settings,
    logger: logging.Logger,
) -> tuple[dict[int, KMeansFitResult], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate k = 1 (WSS baseline) and candidate k = 2..8 in Hellinger space."""
    n = data.H.shape[0]
    global_centroid = data.H.mean(axis=0, keepdims=True)
    wss_k1 = float(((data.H - global_centroid) ** 2).sum())

    wss_rows: list[dict[str, object]] = [{
        "k": 1,
        "wss_hellinger": wss_k1,
        "wss_hellinger_per_school": wss_k1 / n,
        "pct_wss_reduction_from_k1": 0.0,
        "marginal_wss_drop_from_prev_k": np.nan,
    }]

    fits: dict[int, KMeansFitResult] = {}
    metrics_rows: list[dict[str, object]] = []
    size_rows: list[dict[str, object]] = []

    prev_wss = wss_k1
    for k in sorted(cfg.k_values):
        logger.info("Fitting Hellinger K-Means for k=%d (n=%d, n_init=%d)...", k, n, cfg.n_init)
        fit = fit_hellinger_kmeans(data.H, data.P, k, cfg)
        fits[k] = fit

        sil_exact = float(silhouette_score(data.H, fit.labels_presented, metric="euclidean"))
        ch_score = float(calinski_harabasz_score(data.H, fit.labels_presented))
        db_score = float(davies_bouldin_score(data.H, fit.labels_presented))

        counts_by_cluster = pd.Series(fit.labels_presented).value_counts().sort_index()
        if int(counts_by_cluster.sum()) != n:
            raise AssertionError(f"Cluster sizes for k={k} do not sum to n={n}.")

        smallest_n = int(counts_by_cluster.min())
        largest_n = int(counts_by_cluster.max())

        metrics_rows.append({
            "k": k,
            "n_schools": n,
            "inertia_wss_hellinger": fit.inertia_hellinger,
            "wss_hellinger_per_school": fit.inertia_hellinger / n,
            "silhouette_exact_hellinger": sil_exact,
            "silhouette_computation": "exact_full_sample",
            "calinski_harabasz_hellinger": ch_score,
            "davies_bouldin_hellinger": db_score,
            "smallest_cluster_n": smallest_n,
            "smallest_cluster_pct": smallest_n / n * 100.0,
            "largest_cluster_n": largest_n,
            "largest_cluster_pct": largest_n / n * 100.0,
            "n_iter": fit.n_iter,
            "converged": fit.converged,
        })

        wss_rows.append({
            "k": k,
            "wss_hellinger": fit.inertia_hellinger,
            "wss_hellinger_per_school": fit.inertia_hellinger / n,
            "pct_wss_reduction_from_k1": (wss_k1 - fit.inertia_hellinger) / wss_k1 * 100.0,
            "marginal_wss_drop_from_prev_k": prev_wss - fit.inertia_hellinger,
        })
        prev_wss = fit.inertia_hellinger

        for cluster_id, c_size in counts_by_cluster.items():
            size_rows.append({
                "k": k,
                "cluster": int(cluster_id),
                "school_count": int(c_size),
                "school_pct": int(c_size) / n * 100.0,
            })

    return (
        fits,
        pd.DataFrame(metrics_rows),
        pd.DataFrame(wss_rows),
        pd.DataFrame(size_rows),
    )


def matched_agreement(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Optimal one-to-one cluster label alignment accuracy via Hungarian algorithm."""
    ct = pd.crosstab(pd.Series(labels_a), pd.Series(labels_b)).to_numpy()
    row_ind, col_ind = linear_sum_assignment(-ct)
    return float(ct[row_ind, col_ind].sum() / ct.sum())


# =============================================================================
# 7. STABILITY ANALYSES (INITIALIZATION & RESAMPLING)
# =============================================================================

def run_initialization_stability(
    data: HellingerAnalysisData,
    fits: dict[int, KMeansFitResult],
    cfg: Settings,
    logger: logging.Logger,
    inertia_rtol: float = 1e-6,
    inertia_atol: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A. Repeated initialization stability across 30 distinct random seeds (each n_init=50)."""
    seed_seq = np.random.SeedSequence(cfg.random_state + 10_000)
    run_seeds = [int(s.generate_state(1)[0]) for s in seed_seq.spawn(cfg.init_stability_repeats)]

    detail_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for k in sorted(cfg.k_values):
        ref_fit = fits[k]
        logger.info("Running initialization stability for k=%d (%d seeds, n_init=%d)...",
                    k, cfg.init_stability_repeats, cfg.n_init)
        aris: list[float] = []
        matched_inertia_count = 0
        for rep_idx, seed in enumerate(run_seeds, start=1):
            model = build_kmeans(cfg, n_clusters=k, random_state=seed, n_init=cfg.n_init)
            labels = model.fit_predict(data.H)
            ari = float(adjusted_rand_score(ref_fit.labels_raw, labels))
            inertia = float(model.inertia_)
            reached_ref = bool(np.isclose(inertia, ref_fit.inertia_hellinger, rtol=inertia_rtol, atol=inertia_atol))
            if reached_ref:
                matched_inertia_count += 1
            aris.append(ari)
            detail_rows.append({
                "k": k,
                "repetition": rep_idx,
                "seed": seed,
                "n_init": cfg.n_init,
                "reference_seed": cfg.random_state,
                "ari_vs_reference": ari,
                "inertia_hellinger": inertia,
                "reference_inertia_hellinger": ref_fit.inertia_hellinger,
                "inertia_diff": inertia - ref_fit.inertia_hellinger,
                "reached_reference_inertia": reached_ref,
                "n_iter": int(model.n_iter_),
            })

        ari_arr = np.asarray(aris, dtype=float)
        summary_rows.append({
            "k": k,
            "n_repeats": cfg.init_stability_repeats,
            "n_init_per_fit": cfg.n_init,
            "reference_seed": cfg.random_state,
            "mean_ari": float(ari_arr.mean()),
            "sd_ari": float(ari_arr.std(ddof=1)) if len(ari_arr) > 1 else 0.0,
            "min_ari": float(ari_arr.min()),
            "max_ari": float(ari_arr.max()),
            "runs_reaching_reference_inertia": matched_inertia_count,
            "pct_runs_reaching_reference_inertia": matched_inertia_count / cfg.init_stability_repeats * 100.0,
            "interpretation_note": "seed stability measures optimization consistency, not cluster validity",
        })

    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows)


def run_resampling_stability(
    data: HellingerAnalysisData,
    fits: dict[int, KMeansFitResult],
    cfg: Settings,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """B. Subsampling stability across 30 repetitions at 80% without replacement."""
    n = data.H.shape[0]
    sample_n = int(round(n * cfg.resampling_fraction))
    if sample_n <= max(cfg.k_values):
        raise ValueError(f"Subsample size {sample_n} too small for candidate k values.")

    seed_seq = np.random.SeedSequence(cfg.random_state + 20_000)
    rep_seeds = [int(s.generate_state(1)[0]) for s in seed_seq.spawn(cfg.resampling_repeats)]

    # Pre-draw deterministic subsamples so all k values are evaluated on identical subsamples
    subsamples: list[tuple[int, int, np.ndarray]] = []
    for rep_idx, seed in enumerate(rep_seeds, start=1):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=sample_n, replace=False))
        subsamples.append((rep_idx, seed, idx))

    detail_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for k in sorted(cfg.k_values):
        ref_labels = fits[k].labels_presented
        ref_ids = data.school_ids
        logger.info("Running resampling stability for k=%d (%d repeats, %.0f%% subsample)...",
                    k, cfg.resampling_repeats, cfg.resampling_fraction * 100.0)
        aris: list[float] = []
        for rep_idx, seed, idx in subsamples:
            sub_ids = ref_ids[idx]
            if not np.array_equal(sub_ids, data.school_ids[idx]):
                raise AssertionError("School ID alignment failed during resampling stability.")
            model = build_kmeans(cfg, n_clusters=k, random_state=seed, n_init=cfg.n_init)
            sub_labels = model.fit_predict(data.H[idx])
            ari = float(adjusted_rand_score(ref_labels[idx], sub_labels))
            aris.append(ari)
            detail_rows.append({
                "k": k,
                "repetition": rep_idx,
                "seed": seed,
                "subsample_fraction": cfg.resampling_fraction,
                "sampled_school_count": sample_n,
                "ari_vs_reference_same_school_ids": ari,
            })

        ari_arr = np.asarray(aris, dtype=float)
        summary_rows.append({
            "k": k,
            "n_repeats": cfg.resampling_repeats,
            "subsample_fraction": cfg.resampling_fraction,
            "sampled_school_count": sample_n,
            "mean_ari": float(ari_arr.mean()),
            "sd_ari": float(ari_arr.std(ddof=1)) if len(ari_arr) > 1 else 0.0,
            "min_ari": float(ari_arr.min()),
            "p05_ari": float(np.percentile(ari_arr, 5)),
            "max_ari": float(ari_arr.max()),
        })

    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows)


# =============================================================================
# 8. ZERO-PATTERN DIAGNOSTICS & CRAMER'S V
# =============================================================================

def cramers_v_from_crosstab(ct: pd.DataFrame) -> tuple[float, float, int]:
    """Compute Cramér's V, chi-square p-value, and degrees of freedom from a contingency table."""
    obs = ct.to_numpy(dtype=float)
    n = obs.sum()
    if n <= 0 or obs.shape[0] < 2 or obs.shape[1] < 2:
        return float("nan"), float("nan"), 0
    chi2, p_val, dof, _ = chi2_contingency(obs, correction=False)
    r, c = obs.shape
    denom = n * min(r - 1, c - 1)
    v = float(np.sqrt(chi2 / denom)) if denom > 0 else float("nan")
    return v, float(p_val), int(dof)


def encode_zero_bitmasks(counts: np.ndarray) -> np.ndarray:
    """Encode 5-band zero indicators as a 5-character bitmask in order (LE, HE, D, T, AGL)."""
    zero_int = (counts == 0).astype(int)
    return np.array(["".join(map(str, row)) for row in zero_int], dtype=object)


def compute_zero_pattern_diagnostics(
    data: HellingerAnalysisData,
    fits: dict[int, KMeansFitResult],
    cfg: Settings,
) -> dict[str, pd.DataFrame]:
    """Compute zero-status, per-band zero, exact 5-bit pattern, and Cramér's V tables across k."""
    zero_mask = data.counts == 0
    has_any_zero = zero_mask.any(axis=1)
    bitmasks = encode_zero_bitmasks(data.counts)
    n_total = len(bitmasks)

    status_rows: list[dict[str, object]] = []
    band_zero_rows: list[dict[str, object]] = []
    pattern_rows: list[dict[str, object]] = []
    contingency_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []

    for k in sorted(cfg.k_values):
        labels = fits[k].labels_presented
        clusters = sorted(np.unique(labels).tolist())

        # A. Overall zero status by cluster + contingency table
        for c in clusters:
            in_c = labels == c
            c_total = int(in_c.sum())
            c_zero = int((in_c & has_any_zero).sum())
            c_free = c_total - c_zero
            status_rows.append({
                "k": k,
                "cluster": int(c),
                "total_schools": c_total,
                "zero_free_schools": c_free,
                "zero_containing_schools": c_zero,
                "pct_zero_free": c_free / c_total * 100.0,
                "pct_with_at_least_one_zero": c_zero / c_total * 100.0,
            })

            # B. Individual proficiency-band zeros per cluster
            for j, band in enumerate(BANDS):
                b_zeros = int((in_c & zero_mask[:, j]).sum())
                band_zero_rows.append({
                    "k": k,
                    "cluster": int(c),
                    "band": band,
                    "band_label": BAND_LABELS[band],
                    "band_code": BAND_SHORT_LABELS[band],
                    "cluster_schools": c_total,
                    "schools_with_zero_in_band": b_zeros,
                    "pct_with_zero_in_band": b_zeros / c_total * 100.0,
                })

        ct_any = pd.crosstab(
            pd.Series(labels, name="cluster"),
            pd.Series(np.where(has_any_zero, "has_zero", "zero_free"), name="zero_status"),
        )
        for col_name in ["zero_free", "has_zero"]:
            if col_name not in ct_any.columns:
                ct_any[col_name] = 0
        ct_any = ct_any[["zero_free", "has_zero"]]
        v_any, p_any, dof_any = cramers_v_from_crosstab(ct_any)
        effect_rows.append({
            "k": k,
            "comparison": "cluster_vs_any_zero_status",
            "cramers_v": v_any,
            "chi2_p_value": p_any,
            "dof": dof_any,
            "n_schools": n_total,
        })

        for c in clusters:
            row_ct = ct_any.loc[c]
            row_sum = float(row_ct.sum())
            contingency_rows.append({
                "k": k,
                "table_type": "cluster_vs_any_zero",
                "cluster": int(c),
                "zero_free_count": int(row_ct["zero_free"]),
                "has_zero_count": int(row_ct["has_zero"]),
                "row_total": int(row_sum),
                "zero_free_row_pct": float(row_ct["zero_free"] / row_sum * 100.0),
                "has_zero_row_pct": float(row_ct["has_zero"] / row_sum * 100.0),
            })

        # Individual band Cramér's V
        for j, band in enumerate(BANDS):
            ct_band = pd.crosstab(
                pd.Series(labels, name="cluster"),
                pd.Series(zero_mask[:, j].astype(int), name=f"{band}_is_zero"),
            )
            v_b, p_b, dof_b = cramers_v_from_crosstab(ct_band)
            effect_rows.append({
                "k": k,
                "comparison": f"cluster_vs_zero_{band}",
                "cramers_v": v_b,
                "chi2_p_value": p_b,
                "dof": dof_b,
                "n_schools": n_total,
            })

        # C. Exact 5-character bitmask zero patterns (LE, HE, D, T, AGL)
        ct_pat = pd.crosstab(
            pd.Series(bitmasks, name="zero_pattern_bitmask"),
            pd.Series(labels, name="cluster"),
        )
        for c in clusters:
            if c not in ct_pat.columns:
                ct_pat[c] = 0
        ct_pat = ct_pat[clusters]
        ct_pat["pattern_total"] = ct_pat.sum(axis=1)
        ct_pat = ct_pat.sort_values(by=["pattern_total", "zero_pattern_bitmask"], ascending=[False, True])

        for pattern, row in ct_pat.iterrows():
            pat_total = int(row["pattern_total"])
            cluster_counts = {int(c): int(row[c]) for c in clusters}
            dom_cluster = max(clusters, key=lambda c: (cluster_counts[int(c)], -int(c)))
            dom_count = cluster_counts[int(dom_cluster)]
            zero_bands_list = [
                BAND_SHORT_LABELS[BANDS[idx]] for idx, ch in enumerate(str(pattern)) if ch == "1"
            ]
            rec: dict[str, object] = {
                "k": k,
                "zero_pattern_bitmask": str(pattern),
                "zero_bands_description": "None (zero-free)" if not zero_bands_list else "+".join(zero_bands_list),
                "school_count": pat_total,
                "pct_of_retained_population": pat_total / n_total * 100.0,
                "sufficient_sample_support_n_ge_30": pat_total >= 30,
                "dominant_cluster": int(dom_cluster),
                "dominant_cluster_count": dom_count,
                "dominant_cluster_pct": dom_count / pat_total * 100.0,
            }
            for c in clusters:
                rec[f"cluster_{c}_count"] = cluster_counts[int(c)]
                rec[f"cluster_{c}_pct_of_pattern"] = cluster_counts[int(c)] / pat_total * 100.0
            pattern_rows.append(rec)

    return {
        "zero_status_by_cluster": pd.DataFrame(status_rows),
        "individual_band_zeros_by_cluster": pd.DataFrame(band_zero_rows),
        "exact_zero_patterns_by_cluster": pd.DataFrame(pattern_rows),
        "cluster_zero_contingency": pd.DataFrame(contingency_rows),
        "cluster_zero_effect_sizes": pd.DataFrame(effect_rows),
    }


# =============================================================================
# 9. SCHOOL-SIZE DIAGNOSTICS
# =============================================================================

def assign_size_category(n_series: pd.Series) -> pd.Series:
    return pd.cut(
        n_series,
        bins=SIZE_BINS,
        labels=SIZE_CATEGORIES,
        right=True,
    ).astype(str)


def compute_school_size_diagnostics(
    df_full: pd.DataFrame,
    data: HellingerAnalysisData,
    fits: dict[int, KMeansFitResult],
    cfg: Settings,
) -> dict[str, pd.DataFrame]:
    """Compute school-size distributions, crosstabs, Cramér's V, and stratified zero checks."""
    # Zero prevalence by school-size category across full dataset (includes <12) and primary sample
    full_counts = validate_schoolwide_count_matrix(df_full).to_numpy()
    full_has_zero = (full_counts == 0).any(axis=1)
    full_size_cat = assign_size_category(df_full["n_test_takers"])

    zero_by_size_rows: list[dict[str, object]] = []
    for scope_name, size_cat_s, zero_arr, n_arr in [
        ("full_dataset_all_schools", full_size_cat, full_has_zero, df_full["n_test_takers"].to_numpy()),
        ("primary_sample_n_ge_12", assign_size_category(data.n_test_takers), (data.counts == 0).any(axis=1), data.n_test_takers.to_numpy()),
    ]:
        for cat in SIZE_CATEGORIES:
            mask = (size_cat_s == cat).to_numpy()
            cnt = int(mask.sum())
            z_cnt = int((mask & zero_arr).sum())
            zero_by_size_rows.append({
                "sample_scope": scope_name,
                "size_category": cat,
                "school_count": cnt,
                "pct_of_scope": cnt / len(size_cat_s) * 100.0,
                "zero_containing_schools": z_cnt,
                "zero_free_schools": cnt - z_cnt,
                "zero_prevalence_pct": (z_cnt / cnt * 100.0) if cnt > 0 else np.nan,
                "median_test_takers": float(np.median(n_arr[mask])) if cnt > 0 else np.nan,
            })

    prim_size_cat = assign_size_category(data.n_test_takers)
    prim_has_zero = (data.counts == 0).any(axis=1)
    n_vals = data.n_test_takers.to_numpy(dtype=float)

    size_by_cluster_rows: list[dict[str, object]] = []
    crosstab_rows: list[dict[str, object]] = []
    strata_rows: list[dict[str, object]] = []

    for k in sorted(cfg.k_values):
        labels = fits[k].labels_presented
        clusters = sorted(np.unique(labels).tolist())

        ct_size = pd.crosstab(
            pd.Series(labels, name="cluster"),
            pd.Series(prim_size_cat.to_numpy(), name="size_category"),
        )
        for cat in SIZE_CATEGORIES:
            if cat not in ct_size.columns:
                ct_size[cat] = 0
        ct_size = ct_size[SIZE_CATEGORIES]
        # Exclude empty <12 column when computing Cramér's V on primary n >= 12 sample
        nonempty_cols = [col for col in SIZE_CATEGORIES if ct_size[col].sum() > 0]
        v_size, p_size, dof_size = cramers_v_from_crosstab(ct_size[nonempty_cols])

        for c in clusters:
            in_c = labels == c
            c_n = n_vals[in_c]
            c_total = len(c_n)
            q25, q50, q75 = np.percentile(c_n, [25, 50, 75])
            rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "school_count": c_total,
                "mean_test_takers": float(c_n.mean()),
                "median_test_takers": float(q50),
                "sd_test_takers": float(c_n.std(ddof=1)) if c_total > 1 else 0.0,
                "p25_test_takers": float(q25),
                "p75_test_takers": float(q75),
                "min_test_takers": int(c_n.min()),
                "max_test_takers": int(c_n.max()),
            }
            for cat in SIZE_CATEGORIES:
                cat_cnt = int(ct_size.loc[c, cat])
                rec[f"count_{cat}"] = cat_cnt
                rec[f"pct_{cat}"] = cat_cnt / c_total * 100.0
            size_by_cluster_rows.append(rec)

            ct_rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "cramers_v_cluster_vs_size_category": v_size,
                "chi2_p_value": p_size,
                "dof": dof_size,
                "row_total": c_total,
            }
            for cat in SIZE_CATEGORIES:
                ct_rec[f"count_{cat}"] = int(ct_size.loc[c, cat])
                ct_rec[f"row_pct_{cat}"] = float(ct_size.loc[c, cat] / c_total * 100.0)
            crosstab_rows.append(ct_rec)

        # Within-size-stratum association between cluster and zero status
        for cat in nonempty_cols:
            in_stratum = (prim_size_cat == cat).to_numpy()
            if int(in_stratum.sum()) < 10:
                continue
            ct_sub = pd.crosstab(
                pd.Series(labels[in_stratum], name="cluster"),
                pd.Series(prim_has_zero[in_stratum], name="has_zero"),
            )
            v_sub, p_sub, dof_sub = cramers_v_from_crosstab(ct_sub)
            strata_rows.append({
                "k": k,
                "size_category": cat,
                "stratum_schools": int(in_stratum.sum()),
                "stratum_zero_prevalence_pct": float(prim_has_zero[in_stratum].mean() * 100.0),
                "cramers_v_cluster_vs_zero_within_stratum": v_sub,
                "chi2_p_value": p_sub,
                "dof": dof_sub,
            })

    return {
        "school_size_by_cluster": pd.DataFrame(size_by_cluster_rows),
        "cluster_size_category_crosstab": pd.DataFrame(crosstab_rows),
        "zero_prevalence_by_school_size": pd.DataFrame(zero_by_size_rows),
        "cluster_zero_within_size_strata": pd.DataFrame(strata_rows),
    }


# =============================================================================
# 10. CLUSTER PROFILING, HELLINGER CENTROIDS, AND MEDOIDS
# =============================================================================

def compute_cluster_profiles_and_medoids(
    data: HellingerAnalysisData,
    fits: dict[int, KMeansFitResult],
    cfg: Settings,
) -> dict[str, pd.DataFrame]:
    """Compute original-proportion profiles, Hellinger centroids, and exact cluster medoids."""
    n_total = data.H.shape[0]
    pct_matrix = data.P * 100.0
    zero_mask = data.counts == 0
    school_ids = data.school_ids
    test_takers = data.n_test_takers.to_numpy()

    arith_rows: list[dict[str, object]] = []
    median_rows: list[dict[str, object]] = []
    disp_rows: list[dict[str, object]] = []
    centroid_rows: list[dict[str, object]] = []
    medoid_rows: list[dict[str, object]] = []

    for k in sorted(cfg.k_values):
        fit = fits[k]
        labels = fit.labels_presented
        clusters = sorted(np.unique(labels).tolist())

        # Exact within-cluster silhouette in Hellinger space
        sil_samples = silhouette_samples(data.H, labels, metric="euclidean")

        for c in clusters:
            idx = np.flatnonzero(labels == c)
            c_size = len(idx)
            c_pct_pop = c_size / n_total * 100.0
            c_props_pct = pct_matrix[idx]
            c_counts = data.counts[idx]
            c_zeros = zero_mask[idx]
            c_n = test_takers[idx]
            c_H = data.H[idx]

            # Pooled student-weighted composition (explicitly labeled supplementary)
            pooled_n = float(c_n.sum())
            pooled_pct = c_counts.sum(axis=0) / pooled_n * 100.0

            arith_rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "school_count": c_size,
                "pct_of_retained_schools": c_pct_pop,
                "mean_silhouette_hellinger": float(sil_samples[idx].mean()),
                "pooled_test_takers_supplementary": int(pooled_n),
            }
            med_rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "school_count": c_size,
                "pct_of_retained_schools": c_pct_pop,
            }

            for j, band in enumerate(BANDS):
                col_vals = c_props_pct[:, j]
                q25, q50, q75 = np.percentile(col_vals, [25, 50, 75])
                z_count = int(c_zeros[:, j].sum())

                arith_rec[f"mean_pct_{band}"] = float(col_vals.mean())
                arith_rec[f"supplementary_pooled_pct_{band}"] = float(pooled_pct[j])
                med_rec[f"median_pct_{band}"] = float(q50)

                disp_rows.append({
                    "k": k,
                    "cluster": int(c),
                    "band": band,
                    "band_label": BAND_LABELS[band],
                    "school_count": c_size,
                    "mean_pct": float(col_vals.mean()),
                    "median_pct": float(q50),
                    "sd_pct": float(col_vals.std(ddof=1)) if c_size > 1 else 0.0,
                    "p25_pct": float(q25),
                    "p75_pct": float(q75),
                    "iqr_pct": float(q75 - q25),
                    "min_pct": float(col_vals.min()),
                    "max_pct": float(col_vals.max()),
                    "zero_count": z_count,
                    "zero_pct": z_count / c_size * 100.0,
                })

            arith_rows.append(arith_rec)
            median_rows.append(med_rec)

            # Transformed Hellinger centroid (strictly labeled as square-root coordinates)
            h_cent = fit.centroids_hellinger[c - 1]
            cent_rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "coordinate_space": "hellinger_sqrt_proportions_NOT_percentages",
                "centroid_l2_norm": float(np.linalg.norm(h_cent)),
            }
            for j, band in enumerate(BANDS):
                cent_rec[f"hellinger_centroid_{band}"] = float(h_cent[j])
            centroid_rows.append(cent_rec)

            # Exact cluster medoid in Hellinger space (computed within cluster c only)
            if c_size == 1:
                med_local_idx = 0
                mean_h_dist = 0.0
            else:
                within_dists = cdist(c_H, c_H, metric="euclidean") / np.sqrt(2.0)
                mean_dists = within_dists.sum(axis=1) / (c_size - 1)
                med_local_idx = int(np.argmin(mean_dists))
                mean_h_dist = float(mean_dists[med_local_idx])

            global_med_idx = int(idx[med_local_idx])
            medoid_rec: dict[str, object] = {
                "k": k,
                "cluster": int(c),
                "medoid_school_id": str(school_ids[global_med_idx]),
                "region": str(data.schools.iloc[global_med_idx]["region"]) if "region" in data.schools.columns else "",
                "n_test_takers": int(test_takers[global_med_idx]),
                "mean_within_cluster_hellinger_distance": mean_h_dist,
                "note": "representative school minimizing mean Hellinger distance within cluster; not cluster average",
            }
            for j, band in enumerate(BANDS):
                medoid_rec[f"count_{band}"] = int(round(data.counts[global_med_idx, j]))
            for j, band in enumerate(BANDS):
                medoid_rec[f"proportion_{band}"] = float(data.P[global_med_idx, j])
            medoid_rows.append(medoid_rec)

    return {
        "cluster_profiles_arithmetic": pd.DataFrame(arith_rows),
        "cluster_profiles_median": pd.DataFrame(median_rows),
        "cluster_profile_dispersion": pd.DataFrame(disp_rows),
        "hellinger_centroids": pd.DataFrame(centroid_rows),
        "cluster_medoids": pd.DataFrame(medoid_rows),
    }


# =============================================================================
# 11. SUPPLEMENTARY ANALYSES: ZERO-FREE SUBSET, THRESHOLD SENSITIVITY, BASELINE
# =============================================================================

def run_zero_free_comparison(
    df_full: pd.DataFrame,
    primary_data: HellingerAnalysisData,
    primary_fits: dict[int, KMeansFitResult],
    cfg: Settings,
    logger: logging.Logger,
) -> tuple[HellingerAnalysisData, dict[int, KMeansFitResult], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Independently fit Hellinger K-Means on the zero-free subset (n = 3,747) and compare on matched IDs."""
    logger.info("Running supplementary zero-free Hellinger K-Means analysis...")
    zf_data = prepare_hellinger_data(
        df_full,
        min_school_size=cfg.min_school_size,
        subset_label="zero_free_subset",
        zero_free_only=True,
    )
    zf_fits, zf_metrics, _, _ = evaluate_k_grid(zf_data, cfg, logger)
    zf_profiles_bundle = compute_cluster_profiles_and_medoids(zf_data, zf_fits, cfg)
    zf_profiles = zf_profiles_bundle["cluster_profiles_arithmetic"]

    prim_series_map = {
        k: pd.Series(primary_fits[k].labels_presented, index=primary_data.school_ids)
        for k in sorted(cfg.k_values)
    }

    ari_rows: list[dict[str, object]] = []
    for k in sorted(cfg.k_values):
        zf_series = pd.Series(zf_fits[k].labels_presented, index=zf_data.school_ids)
        common_ids = prim_series_map[k].index.intersection(zf_series.index)
        if len(common_ids) != len(zf_data.school_ids):
            raise AssertionError("Zero-free subset IDs are not a strict subset of primary school IDs.")
        p_sub = prim_series_map[k].loc[common_ids].to_numpy()
        z_sub = zf_series.loc[common_ids].to_numpy()
        ari_rows.append({
            "k": k,
            "matched_zero_free_school_count": int(len(common_ids)),
            "ari_full_vs_zero_free_hellinger": float(adjusted_rand_score(p_sub, z_sub)),
            "matched_agreement_pct": matched_agreement(p_sub, z_sub) * 100.0,
            "interpretation_note": (
                "ARI measures partition agreement on identical zero-free school IDs; "
                "neither partition is ground truth."
            ),
        })

    return zf_data, zf_fits, zf_metrics, zf_profiles, pd.DataFrame(ari_rows)


def run_threshold_sensitivity(
    df_full: pd.DataFrame,
    primary_data: HellingerAnalysisData,
    primary_fits: dict[int, KMeansFitResult],
    cfg: Settings,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Repeat Hellinger K-Means at n >= 20 (5,407 schools) and compare on matched school IDs."""
    logger.info("Running school-size threshold sensitivity (n >= %d)...", cfg.alternative_min_school_size)
    alt_data = prepare_hellinger_data(
        df_full,
        min_school_size=cfg.alternative_min_school_size,
        subset_label=f"threshold_n_ge_{cfg.alternative_min_school_size}",
        zero_free_only=False,
    )
    alt_fits, _, _, _ = evaluate_k_grid(alt_data, cfg, logger)
    alt_profiles = compute_cluster_profiles_and_medoids(alt_data, alt_fits, cfg)["cluster_profiles_arithmetic"]
    prim_profiles = compute_cluster_profiles_and_medoids(primary_data, primary_fits, cfg)["cluster_profiles_arithmetic"]

    rows: list[dict[str, object]] = []
    for k in sorted(cfg.k_values):
        p_s = pd.Series(primary_fits[k].labels_presented, index=primary_data.school_ids)
        a_s = pd.Series(alt_fits[k].labels_presented, index=alt_data.school_ids)
        common_ids = p_s.index.intersection(a_s.index)
        if len(common_ids) != len(alt_data.school_ids):
            raise AssertionError("Threshold n >= 20 IDs are not a strict subset of primary n >= 12 IDs.")

        p_matched = p_s.loc[common_ids].to_numpy()
        a_matched = a_s.loc[common_ids].to_numpy()

        p_sizes = "|".join(
            f"C{c}:{int((primary_fits[k].labels_presented == c).sum())}" for c in range(1, k + 1)
        )
        a_sizes = "|".join(
            f"C{c}:{int((alt_fits[k].labels_presented == c).sum())}" for c in range(1, k + 1)
        )

        # Profile differences across aligned presentation clusters 1..k
        p_sub_prof = prim_profiles[prim_profiles["k"] == k].sort_values("cluster")
        a_sub_prof = alt_profiles[alt_profiles["k"] == k].sort_values("cluster")
        band_cols = [f"mean_pct_{b}" for b in BANDS]
        abs_diffs = np.abs(p_sub_prof[band_cols].to_numpy() - a_sub_prof[band_cols].to_numpy())

        rows.append({
            "k": k,
            "primary_threshold": cfg.min_school_size,
            "alternative_threshold": cfg.alternative_min_school_size,
            "primary_school_count": int(len(primary_data.school_ids)),
            "alternative_school_count": int(len(alt_data.school_ids)),
            "excluded_small_schools_12_to_19": int(len(primary_data.school_ids) - len(alt_data.school_ids)),
            "matched_school_count": int(len(common_ids)),
            "ari_on_matched_schools": float(adjusted_rand_score(p_matched, a_matched)),
            "matched_agreement_pct": matched_agreement(p_matched, a_matched) * 100.0,
            "max_abs_cluster_band_mean_diff_pp": float(abs_diffs.max()),
            "mean_abs_cluster_band_mean_diff_pp": float(abs_diffs.mean()),
            "primary_cluster_sizes": p_sizes,
            "alternative_cluster_sizes": a_sizes,
            "note": (
                "Compared strictly on matched school IDs present in both samples; "
                "excluded 12<=n<=19 schools are unverified by this comparison."
            ),
        })

    return pd.DataFrame(rows)


def compare_with_original_baseline(
    primary_data: HellingerAnalysisData,
    primary_fits: dict[int, KMeansFitResult],
    zf_data: HellingerAnalysisData | None,
    zf_fits: dict[int, KMeansFitResult] | None,
    cfg: Settings,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Compare Hellinger partitions against a historical GBM-CLR assignments CSV if supplied."""
    caveat = (
        "ARI measures partition agreement only. The historical GBM-CLR result is NOT ground truth; "
        "neither high nor low agreement validates or invalidates the Hellinger partition."
    )
    if cfg.baseline_assignments_path is None:
        return pd.DataFrame([{
            "status": "not_provided",
            "baseline_path": "None",
            "k": np.nan,
            "matched_schools": 0,
            "ari_original_vs_full_hellinger": np.nan,
            "matched_agreement_pct": np.nan,
            "ari_original_vs_zero_free_hellinger": np.nan,
            "note": (
                "No historical GBM-CLR assignments file was provided via --baseline-assignments-path. "
                "Old assignments were not fabricated or recomputed. " + caveat
            ),
        }])

    b_path = cfg.baseline_assignments_path.expanduser().resolve()
    if not b_path.is_file():
        raise FileNotFoundError(f"Baseline assignments file not found: {b_path}")

    base_df = pd.read_csv(b_path, encoding="utf-8-sig")
    if "school_id" not in base_df.columns:
        raise ValueError("Baseline assignments CSV must contain a 'school_id' column.")
    cluster_col = next(
        (c for c in ["cluster_presented", "cluster", "cluster_original"] if c in base_df.columns),
        None,
    )
    if cluster_col is None:
        raise ValueError("Baseline assignments CSV must contain 'cluster_presented' or 'cluster'.")

    base_df["school_id"] = base_df["school_id"].astype(str)
    base_k = int(base_df[cluster_col].nunique())
    if base_k not in primary_fits:
        raise ValueError(f"Baseline file has k={base_k}, which is not in evaluated k_values={list(cfg.k_values)}.")

    base_series = pd.Series(base_df[cluster_col].to_numpy(), index=base_df["school_id"])
    prim_series = pd.Series(primary_fits[base_k].labels_presented, index=primary_data.school_ids)
    common_all = prim_series.index.intersection(base_series.index)
    if common_all.empty:
        raise ValueError("No overlapping school_ids between baseline assignments and primary dataset.")

    ari_full = float(adjusted_rand_score(base_series.loc[common_all], prim_series.loc[common_all]))
    agree_full = matched_agreement(base_series.loc[common_all].to_numpy(), prim_series.loc[common_all].to_numpy()) * 100.0

    ari_zf = float("nan")
    matched_zf = 0
    if zf_data is not None and zf_fits is not None and base_k in zf_fits:
        zf_series = pd.Series(zf_fits[base_k].labels_presented, index=zf_data.school_ids)
        common_zf = zf_series.index.intersection(base_series.index)
        matched_zf = len(common_zf)
        if matched_zf > 0:
            ari_zf = float(adjusted_rand_score(base_series.loc[common_zf], zf_series.loc[common_zf]))

    logger.info("Compared historical baseline (k=%d) on %d matched schools: ARI=%.4f",
                base_k, len(common_all), ari_full)
    return pd.DataFrame([{
        "status": "compared",
        "baseline_path": str(b_path),
        "k": base_k,
        "matched_schools": int(len(common_all)),
        "ari_original_vs_full_hellinger": ari_full,
        "matched_agreement_pct": agree_full,
        "matched_zero_free_schools": int(matched_zf),
        "ari_original_vs_zero_free_hellinger": ari_zf,
        "note": caveat,
    }])


# =============================================================================
# 12. VISUALIZATIONS (FIGURES 1 - 10)
# =============================================================================

def generate_all_figures(
    wss_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    sizes_df: pd.DataFrame,
    profiles_arith: pd.DataFrame,
    zero_status_df: pd.DataFrame,
    size_by_cluster_df: pd.DataFrame,
    init_summary_df: pd.DataFrame,
    resamp_detail_df: pd.DataFrame,
    zf_profiles_df: pd.DataFrame | None,
    focus_k: int,
    figures_dir: Path,
) -> list[str]:
    """Generate all 10 high-resolution diagnostic and profile PNG figures."""
    generated: list[str] = []

    # 1. WSS elbow plot for k = 1..8
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(wss_df["k"], wss_df["wss_hellinger"], marker="o", linewidth=2, color="#1f4e78")
    ax.set_title("Within-Cluster Sum of Squares (WSS) in Hellinger Space (k = 1 to 8)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Total WSS (Hellinger squared Euclidean units)")
    ax.set_xticks(wss_df["k"].tolist())
    ax.grid(alpha=0.3)
    save_plot(figures_dir / "01_wss_elbow_k1_to_8.png", fig)
    generated.append("01_wss_elbow_k1_to_8.png")

    # 2. Silhouette comparison for k = 2..8
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(metrics_df["k"], metrics_df["silhouette_exact_hellinger"], marker="o", linewidth=2, color="#2e75b6")
    ax.set_title("Exact Full-Sample Silhouette Score in Hellinger Space (k = 2 to 8)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Mean silhouette score (Euclidean distance in Hellinger space)")
    ax.set_xticks(metrics_df["k"].tolist())
    ax.grid(alpha=0.3)
    save_plot(figures_dir / "02_silhouette_comparison_k2_to_8.png", fig)
    generated.append("02_silhouette_comparison_k2_to_8.png")

    # 3. Cluster-size comparison across candidate k
    pivot_sizes = sizes_df.pivot(index="k", columns="cluster", values="school_pct").fillna(0.0)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    pivot_sizes.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_title("Cluster Size Proportions Across Candidate k (n = 5,841 schools)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Percentage of retained schools (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(figures_dir / "03_cluster_sizes_across_k.png", fig)
    generated.append("03_cluster_sizes_across_k.png")

    # 4. Five-band cluster profile charts (multi-panel across k = 2..8)
    ks_sorted = sorted(profiles_arith["k"].unique().tolist())
    ncols = 4
    nrows = int(np.ceil(len(ks_sorted) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.3 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    band_cols = [f"mean_pct_{b}" for b in BANDS]
    x_pos = np.arange(len(BANDS))

    for idx, k_val in enumerate(ks_sorted):
        ax = axes_flat[idx]
        sub = profiles_arith[profiles_arith["k"] == k_val].sort_values("cluster")
        width = 0.8 / max(k_val, 1)
        for c_idx, (_, row) in enumerate(sub.iterrows()):
            offset = (c_idx - (k_val - 1) / 2.0) * width
            vals = [float(row[col]) for col in band_cols]
            ax.bar(x_pos + offset, vals, width=width, label=f"C{int(row['cluster'])} (n={int(row['school_count'])})")
        ax.set_title(f"k = {k_val}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([BAND_SHORT_LABELS[b] for b in BANDS])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    for idx in range(len(ks_sorted), len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.supylabel("Unweighted school mean share (%)")
    fig.suptitle("School-Level Five-Band Proficiency Profiles Across Candidate k (Original Percentages)", y=1.01)
    save_plot(figures_dir / "04_five_band_cluster_profiles.png", fig)
    generated.append("04_five_band_cluster_profiles.png")

    # 5. Heatmap of mean proficiency composition by cluster (focus_k)
    sub_focus = profiles_arith[profiles_arith["k"] == focus_k].sort_values("cluster")
    heat_mat = sub_focus[band_cols].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.9 * focus_k + 2.0)))
    im = ax.imshow(heat_mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(50.0, float(heat_mat.max())))
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean school-level proficiency share (%)")
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=20, ha="right")
    ax.set_yticks(range(len(sub_focus)))
    ax.set_yticklabels([
        f"Cluster {int(r['cluster'])} (n={int(r['school_count'])}, {r['pct_of_retained_schools']:.1f}%)"
        for _, r in sub_focus.iterrows()
    ])
    for r_i in range(heat_mat.shape[0]):
        for c_i in range(heat_mat.shape[1]):
            ax.text(c_i, r_i, f"{heat_mat[r_i, c_i]:.1f}%", ha="center", va="center", color="black", fontsize=9)
    ax.set_title(f"Mean School-Level Proficiency Composition by Cluster (k = {focus_k})")
    save_plot(figures_dir / "05_proficiency_composition_heatmap.png", fig)
    generated.append("05_proficiency_composition_heatmap.png")

    # 6. Zero-pattern distribution by cluster (focus_k)
    z_sub = zero_status_df[zero_status_df["k"] == focus_k].sort_values("cluster")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    c_labels = [f"Cluster {int(c)}" for c in z_sub["cluster"]]
    ax.bar(c_labels, z_sub["pct_zero_free"], label="Zero-free (all 5 bands > 0)", color="#4c78a8")
    ax.bar(
        c_labels,
        z_sub["pct_with_at_least_one_zero"],
        bottom=z_sub["pct_zero_free"],
        label="At least one zero band",
        color="#f58518",
    )
    for idx_c, (_, row) in enumerate(z_sub.iterrows()):
        ax.text(
            idx_c,
            row["pct_zero_free"] + row["pct_with_at_least_one_zero"] / 2.0,
            f"{row['pct_with_at_least_one_zero']:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax.set_title(f"Zero-Containing vs. Zero-Free School Share by Cluster (k = {focus_k})")
    ax.set_ylabel("Percentage of schools in cluster (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    save_plot(figures_dir / "06_zero_pattern_distribution_by_cluster.png", fig)
    generated.append("06_zero_pattern_distribution_by_cluster.png")

    # 7. School-size distribution by cluster (focus_k)
    sz_sub = size_by_cluster_df[size_by_cluster_df["k"] == focus_k].sort_values("cluster")
    active_cats = ["12-19", "20-49", "50-99", "100+"]
    sz_mat = sz_sub[[f"pct_{cat}" for cat in active_cats]].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bottoms = np.zeros(len(sz_sub))
    colors = ["#e45756", "#f58518", "#54a24b", "#4c78a8"]
    for cat_i, cat in enumerate(active_cats):
        ax.bar(
            [f"Cluster {int(c)}" for c in sz_sub["cluster"]],
            sz_mat[:, cat_i],
            bottom=bottoms,
            label=f"n = {cat}",
            color=colors[cat_i],
        )
        bottoms += sz_mat[:, cat_i]
    ax.set_title(f"School Size Category Composition by Cluster (k = {focus_k})")
    ax.set_ylabel("Percentage of schools in cluster (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Test-taker count", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(figures_dir / "07_school_size_distribution_by_cluster.png", fig)
    generated.append("07_school_size_distribution_by_cluster.png")

    # 8. Initialization stability plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.errorbar(
        init_summary_df["k"],
        init_summary_df["mean_ari"],
        yerr=init_summary_df["sd_ari"],
        marker="o",
        capsize=4,
        color="#1f4e78",
        label="Mean ARI ± 1 SD",
    )
    ax1.plot(
        init_summary_df["k"],
        init_summary_df["min_ari"],
        marker="s",
        linestyle="--",
        color="#d95f02",
        label="Minimum ARI",
    )
    ax1.set_title("Repeated Initialization Stability (30 Seeds, n_init=50)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("ARI vs. seed-42 reference")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xticks(init_summary_df["k"].tolist())
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.bar(
        init_summary_df["k"],
        init_summary_df["pct_runs_reaching_reference_inertia"],
        color="#2e75b6",
    )
    ax2.set_title("Runs Matching Reference Inertia (%)")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Percentage of 30 runs (%)")
    ax2.set_ylim(0, 105)
    ax2.set_xticks(init_summary_df["k"].tolist())
    ax2.grid(axis="y", alpha=0.3)
    save_plot(figures_dir / "08_initialization_stability.png", fig)
    generated.append("08_initialization_stability.png")

    # 9. Resampling stability plots (boxplots across k)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    grouped_aris = [
        resamp_detail_df.loc[resamp_detail_df["k"] == k_val, "ari_vs_reference_same_school_ids"].to_numpy()
        for k_val in ks_sorted
    ]
    ax.boxplot(grouped_aris, tick_labels=[str(k_val) for k_val in ks_sorted], patch_artist=True)
    ax.set_title("80% Subsampling Stability Across Candidate k (30 Repetitions)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("ARI vs. full-sample reference on matched school IDs")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", alpha=0.3)
    save_plot(figures_dir / "09_resampling_stability.png", fig)
    generated.append("09_resampling_stability.png")

    # 10. Comparison of full-sample vs zero-free Hellinger cluster profiles (focus_k)
    if zf_profiles_df is not None and not zf_profiles_df.empty:
        full_sub = profiles_arith[profiles_arith["k"] == focus_k].sort_values("cluster")
        zf_sub = zf_profiles_df[zf_profiles_df["k"] == focus_k].sort_values("cluster")
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
        for idx_c, (_, row) in enumerate(full_sub.iterrows()):
            vals = [float(row[col]) for col in band_cols]
            ax_l.plot(
                [BAND_SHORT_LABELS[b] for b in BANDS],
                vals,
                marker="o",
                linewidth=2,
                label=f"Cluster {int(row['cluster'])} (n={int(row['school_count'])})",
            )
        ax_l.set_title(f"Full Primary Sample (n = 5,841, k = {focus_k})")
        ax_l.set_ylabel("Mean school-level proficiency share (%)")
        ax_l.set_xlabel("Proficiency band")
        ax_l.grid(alpha=0.3)
        ax_l.legend(fontsize=8)

        for idx_c, (_, row) in enumerate(zf_sub.iterrows()):
            vals = [float(row[col]) for col in band_cols]
            ax_r.plot(
                [BAND_SHORT_LABELS[b] for b in BANDS],
                vals,
                marker="s",
                linestyle="--",
                linewidth=2,
                label=f"Cluster {int(row['cluster'])} (n={int(row['school_count'])})",
            )
        ax_r.set_title(f"Zero-Free Subset Only (n = 3,747, k = {focus_k})")
        ax_r.set_xlabel("Proficiency band")
        ax_r.grid(alpha=0.3)
        ax_r.legend(fontsize=8)
        fig.suptitle("Full-Sample vs. Zero-Free Subset Hellinger Cluster Profiles (Original Percentages)")
        save_plot(figures_dir / "10_full_vs_zero_free_profiles_comparison.png", fig)
        generated.append("10_full_vs_zero_free_profiles_comparison.png")

    return generated


# =============================================================================
# 13. SELECTED-K DETAILED / DESCRIPTIVE TABLES (REGIONS & GRADE-LANGUAGE BLOCKS)
# =============================================================================

def characterize_grade_language_blocks(analysis_df: pd.DataFrame, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive cluster x grade-language assessment block profiles."""
    clusters = sorted(analysis_df["cluster"].unique())
    profile_rows: list[dict[str, object]] = []
    diag_rows: list[dict[str, object]] = []

    for block_name, (prefix, total_col) in ASSESSMENT_BLOCKS.items():
        count_cols = [f"{prefix}_{b}" for b in BANDS]
        if total_col not in analysis_df.columns or any(c not in analysis_df.columns for c in count_cols):
            continue
        counts = analysis_df[count_cols].apply(pd.to_numeric, errors="coerce")
        totals = pd.to_numeric(analysis_df[total_col], errors="coerce")
        valid_mask = (
            counts.notna().all(axis=1)
            & totals.notna()
            & (totals > 0)
            & (counts >= 0).all(axis=1)
            & np.isclose(counts.sum(axis=1), totals, atol=1e-8)
        )
        diag_rows.append({
            "assessment_block": block_name,
            "total_eligible_schools": int(len(analysis_df)),
            "valid_positive_denominator_schools": int(valid_mask.sum()),
            "zero_denominator_schools": int((totals == 0).sum()),
            "median_block_denominator": float(totals[valid_mask].median()) if valid_mask.any() else np.nan,
        })
        for threshold in cfg.block_min_denominators:
            sub_valid = valid_mask & (totals >= threshold)
            for c in clusters:
                m = sub_valid & (analysis_df["cluster"] == c)
                n_sub = int(m.sum())
                rec: dict[str, object] = {
                    "assessment_block": block_name,
                    "min_block_n": threshold,
                    "analysis_role": "primary" if threshold == 1 else "sensitivity",
                    "cluster": int(c),
                    "valid_school_n": n_sub,
                    "pooled_student_n": int(totals[m].sum()) if n_sub > 0 else 0,
                }
                if n_sub > 0:
                    pct = counts.loc[m].div(totals[m], axis=0) * 100.0
                    for b, col in zip(BANDS, count_cols):
                        rec[f"school_mean_pct_{b}"] = float(pct[col].mean())
                        rec[f"school_median_pct_{b}"] = float(pct[col].median())
                else:
                    for b in BANDS:
                        rec[f"school_mean_pct_{b}"] = np.nan
                        rec[f"school_median_pct_{b}"] = np.nan
                profile_rows.append(rec)

    return pd.DataFrame(profile_rows), pd.DataFrame(diag_rows)


def write_final_selected_k_bundle(
    df_full: pd.DataFrame,
    primary_data: HellingerAnalysisData,
    fit: KMeansFitResult,
    cfg: Settings,
    final_dir: Path,
) -> None:
    """Write detailed descriptive tables for the selected (or primary inspection) k."""
    k = fit.k
    labels = fit.labels_presented
    save_table(fit.label_mapping, final_dir / f"cluster_label_mapping_k{k}.csv")
    (final_dir / "INTERPRETATION_NOTES.txt").write_text(INTERPRETATION_NOTE, encoding="utf-8")

    analysis_df = primary_data.schools.copy()
    analysis_df["cluster"] = labels

    for col in cfg.descriptor_columns:
        if col in analysis_df.columns:
            d = analysis_df.copy()
            d[col] = d[col].fillna("Missing").astype(str)
            ct = pd.crosstab(d["cluster"], d[col])
            ct.index = [f"Cluster {c}" for c in ct.index]
            ct.index.name = "cluster"
            save_table(ct, final_dir / f"cluster_by_{col}_counts_k{k}.csv", index=True, index_label="cluster")
            within_c = ct.div(ct.sum(axis=1), axis=0) * 100.0
            save_table(
                within_c,
                final_dir / f"cluster_by_{col}_row_pct_k{k}.csv",
                index=True,
                index_label="cluster",
            )
            save_table(
                retention_table(df_full, col, cfg.min_school_size),
                final_dir / f"{col}_retention_under_n_ge_{cfg.min_school_size}.csv",
            )

    block_prof, block_diag = characterize_grade_language_blocks(analysis_df, cfg)
    if not block_prof.empty:
        save_table(block_prof, final_dir / f"grade_language_block_profiles_k{k}.csv")
        save_table(block_diag, final_dir / f"grade_language_block_diagnostics_k{k}.csv")


# =============================================================================
# 14. METHODOLOGY DOCUMENTATION AND EXPERIMENT MANIFEST
# =============================================================================

def generate_methodology_document(
    doc_path: Path,
    cfg: Settings,
    identity: dict[str, object],
    n_total: int,
    n_primary: int,
    n_zero_schools: int,
    n_zero_free: int,
    n_zero_components: int,
    n_sens_20: int,
) -> None:
    """Write comprehensive methodological documentation and explicit interpretive cautions."""
    content = f"""# Methodological Documentation: Zero-Preserving Hellinger K-Means for DepEd CRLA 2025–2026 Data

## 1. Why the Pipeline Uses Hellinger Transformation
The DepEd CRLA 2025–2026 school-level dataset comprises {n_total:,} schools across five selected Philippine regions (CAR, Region I, Region III, Region VIII, Region IX), of which {n_primary:,} meet the primary inclusion criterion ($n_{{\\text{{test takers}}}} \\ge {cfg.min_school_size}$). Among these {n_primary:,} schools, {n_zero_schools:,} ({n_zero_schools / max(n_primary, 1) * 100:.2f}%) contain at least one observed zero count across the five proficiency bands (Low Emerging, High Emerging, Developing, Transitioning, At Grade Level), totaling {n_zero_components:,} zero components.

In the prior Bayesian-multiplicative Geometric Bayesian-Multiplicative (GBM) + Centered Log-Ratio (CLR) pipeline, 97.92% of zero replacements hit the column-minimum cap, and clustering assignments varied substantially with the zero-replacement hyperparameter choice (`OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`). Hellinger-transformed K-Means directly addresses this bottleneck by operating in a well-defined Euclidean geometry on the positive orthant of the unit hypersphere without replacing observed zeros.

## 2. Mathematical Relationship Between Square-Root Proportions and Hellinger Distance
For school $i$ with integer count vector $\\mathbf{{x}}_i = (x_{{i1}}, \\dots, x_{{i5}})$ and total $n_i = \\sum_{{j=1}}^5 x_{{ij}} \\ge {cfg.min_school_size}$, the observed proficiency proportion vector is:
$$p_{{ij}} = \\frac{{x_{{ij}}}}{{n_i}}, \\qquad \\sum_{{j=1}}^5 p_{{ij}} = 1, \\quad p_{{ij}} \\ge 0.$$

Applying the elementwise square-root transformation yields the Hellinger coordinate vector $\\mathbf{{h}}_i = (h_{{i1}}, \\dots, h_{{i5}})$ where $h_{{ij}} = \\sqrt{{p_{{ij}}}}$ and $\\|\\mathbf{{h}}_i\\|_2 = 1$. The Euclidean distance between two transformed schools $\\mathbf{{h}}_i$ and $\\mathbf{{h}}_l$ is:
$$\\|\\mathbf{{h}}_i - \\mathbf{{h}}_l\\|_2 = \\sqrt{{\\sum_{{j=1}}^5 (\\sqrt{{p_{{ij}}}} - \\sqrt{{p_{{lj}}}})^2}} = \\sqrt{{2}} \\, d_H(\\mathbf{{p}}_i, \\mathbf{{p}}_l),$$
where $d_H(\\mathbf{{p}}_i, \\mathbf{{p}}_l) = \\frac{{1}}{{\\sqrt{{2}}}} \\sqrt{{\\sum_{{j=1}}^5 (\\sqrt{{p_{{ij}}}} - \\sqrt{{p_{{lj}}}})^2}} \\in [0, 1]$ is the Hellinger distance. Because $\\sqrt{{2}}$ is a strictly positive constant scalar, minimizing Euclidean within-cluster sum of squares (WSS) on $H = \\sqrt{{P}}$ is mathematically identical to minimizing squared Hellinger distance WSS, and all relative pairwise distances and silhouette coefficients are invariant to this constant factor.

## 3. Why Zero Replacement Is Unnecessary
Unlike log-ratio transformations ($\\log p_{{ij}}$), which diverge to $-\\infty$ when $p_{{ij}} = 0$, the square-root function $\\sqrt{{0}} = 0$ is continuous, finite, and well-behaved on the boundary of the simplex. Observed zeros remain exact zeros in $H$ without requiring GBM imputation, additive pseudocounts, multiplicative smoothing, or arbitrary $\\epsilon$ offsets.

## 4. Contrast with CLR / Aitchison Geometry
- **Geometry:** CLR maps the open simplex $\\Delta^5$ onto a 4-dimensional hyperplane in $\\mathbb{{R}}^5$ defined by $\\sum_{{j=1}}^5 z_{{ij}} = 0$ (Aitchison geometry), which requires strictly positive components ($p_{{ij}} > 0$). Hellinger transformation maps the closed simplex $\\overline{{\\Delta}}^5$ onto the non-negative orthant of the unit sphere $S^4_+ = \\{{\\mathbf{{h}} \\in \\mathbb{{R}}^5_{{\\ge 0}} : \\sum_{{j=1}}^5 h_{{ij}}^2 = 1\\}}$.
- **Incomparability of WSS:** Because CLR distances and Hellinger distances measure fundamentally different metrics on different manifolds, WSS values from Hellinger K-Means must never be numerically compared against historical CLR WSS values.

## 5. Applying Euclidean K-Means to Square-Root Proportions
Ordinary Lloyd K-Means (`init="k-means++"`, `n_init={cfg.n_init}`, `max_iter={cfg.max_iter}`, `random_state={cfg.random_state}`) partitions $H$ by minimizing $\\sum_{{c=1}}^k \\sum_{{i \\in C_c}} \\|\\mathbf{{h}}_i - \\boldsymbol{{\\mu}}_c\\|_2^2$. Note that arithmetic centroids $\\boldsymbol{{\\mu}}_c = \\frac{{1}}{{|C_c|}} \\sum_{{i \\in C_c}} \\mathbf{{h}}_i$ reside in Hellinger coordinate space (with $\\|\\boldsymbol{{\\mu}}_c\\|_2 \\le 1$) and are never interpreted or squared as school-level percentage profiles.

## 6. Candidate $k$ Selection Strategy ($k = 2\\dots8$)
Candidate partitions across $k \\in \\{{{', '.join(map(str, cfg.k_values))}\\}}$ are evaluated jointly using:
1. Within-Cluster Sum of Squares (WSS) in Hellinger space (alongside the $k=1$ total sum of squares baseline).
2. Exact full-sample Euclidean silhouette score in Hellinger space ($n = {n_primary:,}$).
3. Calinski-Harabasz and Davies-Bouldin indices in Hellinger space.
4. Cluster size balance (smallest and largest cluster counts and percentages) and convergence diagnostics.

No value of $k$ (including the historical $k=3$) is pre-selected automatically.

## 7. Stability Evaluation
- **Repeated Initialization Stability:** K-Means is refit across {cfg.init_stability_repeats} independent random seeds (each using `n_init={cfg.n_init}`), comparing each resulting partition against the primary `seed={cfg.random_state}` partition via Adjusted Rand Index (ARI) and tracking how often the reference inertia is achieved.
- **Subsampling Stability:** Across {cfg.resampling_repeats} repetitions, {cfg.resampling_fraction * 100:.0f}% of schools are drawn without replacement, K-Means is refit from scratch, and ARI is calculated against the full-sample reference partition restricted to the exact same `school_id`s.

## 8. Zero-Pattern and School-Size Confounding Diagnostics
To verify that Hellinger clusters capture substantive proficiency patterns rather than merely partitioning schools by zero indicators or small-sample noise:
- Cluster-by-zero-status contingency tables, per-band zero rates, exact 5-character bitmasks (`LE, HE, D, T, AGL`), and Cramér's $V$ statistics are computed for every $k$.
- School-size distributions across categories (`<12`, `12-19`, `20-49`, `50-99`, `100+`), Cramér's $V$ against size categories, and within-size-stratum cluster-vs-zero Cramér's $V$ are evaluated.
- Supplementary analyses independently cluster the {n_zero_free:,} zero-free schools and test sensitivity at the stricter $n \\ge {cfg.alternative_min_school_size}$ threshold ({n_sens_20:,} schools).

## 9. Cluster Profiling and Medoids
Descriptive cluster profiles (`cluster_profiles_arithmetic.csv`, `cluster_profiles_median.csv`, `cluster_profile_dispersion.csv`) are computed strictly on the **original untransformed proficiency percentages** ($100 \\times p_{{ij}}$), treating each school with equal weight. Representative schools (`cluster_medoids.csv`) are identified as the observed schools within each cluster that minimize mean Hellinger distance to all other members of that cluster.

## 10. Limitations and Explicit Interpretive Cautions
1. **Unequal School Denominators:** School-level proportions weight a 12-learner school equally with a 500-learner school; small denominators exhibit higher discrete binomial/multinomial sampling granularity.
2. **Sampling vs. Structural Zeros:** Preserving an observed zero in Hellinger space prevents artificial imputation bias, but does not establish whether a zero count reflects structural absence or small-sample fluctuation.
3. **Sample-Size Uncertainty Remains:** Hellinger transformation does not stabilize variance across heterogeneous test-taker counts.
4. **Separation $\\neq$ Educational Quality:** Geometric cluster separation or high silhouette values do not measure instructional effectiveness or school quality.
5. **Partitioning Behavior of K-Means:** K-Means always produces $k$ clusters even when the underlying distribution is continuous without discrete natural boundaries.
6. **Exploratory Typology Only:** Cluster assignments are exploratory descriptive summaries and must not be treated as official DepEd school classifications or performance rankings.

---
*Dataset SHA-256:* `{identity.get("sha256", "unknown")}`
"""
    doc_path.write_text(content, encoding="utf-8")


def write_manifest(
    path: Path,
    cfg: Settings,
    run_dirs: dict[str, Path],
    project_root: Path,
    identity: dict[str, object],
    n_total: int,
    n_primary: int,
    n_zero_schools: int,
    n_zero_free: int,
    n_zero_components: int,
    n_sens_20: int,
    status: str,
    started_utc: str,
    figures_generated: list[str],
    error: str | None = None,
) -> None:
    manifest = {
        "status": status,
        "error": error,
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command_line": sys.argv,
        "project_root": str(project_root),
        "run_directory": str(run_dirs["root"]),
        "dataset": identity,
        "sample_counts": {
            "total_schools": n_total,
            "primary_eligible_n_ge_min": n_primary,
            "excluded_n_lt_min": n_total - n_primary,
            "primary_zero_containing_schools": n_zero_schools,
            "primary_zero_free_schools": n_zero_free,
            "primary_zero_components": n_zero_components,
            "sensitivity_eligible_n_ge_alt": n_sens_20,
        },
        "methodology": {
            "primary_model": "Hellinger-transformed Euclidean K-Means",
            "transformation": "h_ij = sqrt(x_ij / sum_m x_im)",
            "zero_handling": "exact_zero_preservation_no_replacement",
            "gbm_used": False,
            "clr_used": False,
            "pseudocounts_or_epsilon_used": False,
        },
        "configuration": {
            "min_school_size": cfg.min_school_size,
            "alternative_min_school_size": cfg.alternative_min_school_size,
            "k_candidates": list(cfg.k_values),
            "selected_k": cfg.selected_k,
            "random_state": cfg.random_state,
            "kmeans_kwargs": {
                "init": str(KMEANS_KWARGS["init"]),
                "n_init": cfg.n_init,
                "max_iter": cfg.max_iter,
                "algorithm": cfg.algorithm,
                "random_state": cfg.random_state,
            },
            "init_stability_repeats": cfg.init_stability_repeats,
            "resampling_repeats": cfg.resampling_repeats,
            "resampling_fraction": cfg.resampling_fraction,
            "quick_mode": cfg.quick_mode,
        },
        "figures_generated": figures_generated,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


# =============================================================================
# 15. MAIN PIPELINE EXECUTION
# =============================================================================

def main(cfg: Settings | None = None) -> Path:
    """Execute the complete zero-preserving Hellinger K-Means pipeline."""
    cfg = cfg or build_settings()
    if cfg.quick_mode:
        cfg = replace(
            cfg,
            n_init=min(cfg.n_init, 10),
            init_stability_repeats=min(cfg.init_stability_repeats, 5),
            resampling_repeats=min(cfg.resampling_repeats, 5),
        )
    validate_settings(cfg)

    project_root, data_path = resolve_data_path(cfg.data_path, cfg.project_root)
    output_root = cfg.output_root or (project_root / "outputs")
    run_dirs = create_run_directory(output_root)
    logger = configure_logger(run_dirs["validation"] / "pipeline.log")
    started_utc = datetime.now(timezone.utc).isoformat()

    logger.info("Hellinger K-Means Run Directory: %s", run_dirs["root"])
    logger.info(
        "Environment: Python %s | NumPy %s | pandas %s | scikit-learn %s | SciPy %s",
        platform.python_version(),
        np.__version__,
        pd.__version__,
        sklearn.__version__,
        scipy.__version__,
    )
    if cfg.quick_mode:
        logger.warning(
            "QUICK MODE ACTIVE: n_init=%d, init_stability_repeats=%d, resampling_repeats=%d. "
            "Use standard mode (without --quick-mode) for final publication outputs.",
            cfg.n_init,
            cfg.init_stability_repeats,
            cfg.resampling_repeats,
        )

    identity = file_identity(data_path)
    n_total = n_primary = n_zero_schools = n_zero_free = n_zero_components = n_sens_20 = 0
    figures_generated: list[str] = []

    try:
        logger.info("Loading dataset from %s", data_path)
        df = pd.read_csv(data_path, encoding="utf-8-sig")
        n_total = len(df)

        require_columns(df, ["school_id", "region", "n_test_takers", *COUNT_COLUMNS])
        if df["school_id"].isna().any():
            raise ValueError("school_id contains missing values.")
        if df["school_id"].duplicated().any():
            raise ValueError("school_id contains duplicate identifiers.")
        df["n_test_takers"] = pd.to_numeric(df["n_test_takers"], errors="coerce")
        if df["n_test_takers"].isna().any() or (df["n_test_takers"] <= 0).any():
            raise ValueError("n_test_takers must be strictly positive and numeric.")

        # Validate full dataset counts & prepare primary (n >= 12) and sensitivity (n >= 20)
        _ = validate_schoolwide_count_matrix(df)
        primary_data = prepare_hellinger_data(df, cfg.min_school_size, subset_label="primary_n_ge_12")
        sens20_data = prepare_hellinger_data(
            df, cfg.alternative_min_school_size, subset_label="sensitivity_n_ge_20"
        )

        n_primary = len(primary_data.schools)
        n_sens_20 = len(sens20_data.schools)
        zero_mask = primary_data.counts == 0
        n_zero_schools = int(zero_mask.any(axis=1).sum())
        n_zero_free = int((~zero_mask.any(axis=1)).sum())
        n_zero_components = int(zero_mask.sum())

        if cfg.strict_dataset_checks:
            strict_df = validate_strict_dataset_expectations(
                df, primary_data.schools, primary_data.counts, sens20_data.schools
            )
            save_table(strict_df, run_dirs["validation"] / "strict_dataset_assertions.csv")
            logger.info("All strict CRLA 2025-2026 dataset assertions passed (%d/%d).",
                        len(strict_df), len(strict_df))

        # Data quality & regional retention diagnostics
        dq_df = data_quality_checks(df)
        save_table(dq_df, run_dirs["validation"] / "data_quality_checks.csv")
        reg_val = validate_regions(df, cfg.expected_regions)
        save_table(reg_val, run_dirs["validation"] / "region_validation.csv")
        if (reg_val["status"] != "expected_present").any():
            warnings.warn("Region validation detected missing or unexpected region labels.")
        save_table(
            retention_table(df, "region", cfg.min_school_size),
            run_dirs["validation"] / "region_retention_under_min_school_size.csv",
        )

        # Stage 1: Candidate k = 2..8 Hellinger K-Means evaluation
        fits, metrics_df, wss_df, sizes_df = evaluate_k_grid(primary_data, cfg, logger)
        save_table(metrics_df, run_dirs["tables"] / "k_selection_metrics.csv")
        save_table(wss_df, run_dirs["tables"] / "wss_by_k.csv")
        save_table(sizes_df, run_dirs["tables"] / "cluster_sizes_by_k.csv")
        logger.info("\nCandidate k summary metrics:\n%s", metrics_df.round(4).to_string(index=False))

        # Stage 2: Stability analyses (Initialization + Resampling)
        init_detail, init_summary = run_initialization_stability(primary_data, fits, cfg, logger)
        save_table(init_detail, run_dirs["tables"] / "initialization_stability.csv")
        save_table(init_summary, run_dirs["tables"] / "initialization_stability_summary.csv")

        resamp_detail, resamp_summary = run_resampling_stability(primary_data, fits, cfg, logger)
        save_table(resamp_detail, run_dirs["tables"] / "resampling_stability.csv")
        save_table(resamp_summary, run_dirs["tables"] / "resampling_stability_summary.csv")

        # Stage 3: Cluster profiling, Hellinger centroids, and medoids
        prof_bundle = compute_cluster_profiles_and_medoids(primary_data, fits, cfg)
        for tbl_name, tbl_df in prof_bundle.items():
            save_table(tbl_df, run_dirs["tables"] / f"{tbl_name}.csv")

        # Stage 4: Zero-pattern diagnostics
        zero_bundle = compute_zero_pattern_diagnostics(primary_data, fits, cfg)
        for tbl_name, tbl_df in zero_bundle.items():
            save_table(
                tbl_df,
                run_dirs["tables"] / f"{tbl_name}.csv",
                mirror_paths=[run_dirs["diagnostics"] / f"{tbl_name}.csv"],
            )

        # Stage 5: School-size diagnostics
        size_bundle = compute_school_size_diagnostics(df, primary_data, fits, cfg)
        for tbl_name, tbl_df in size_bundle.items():
            save_table(
                tbl_df,
                run_dirs["tables"] / f"{tbl_name}.csv",
                mirror_paths=[run_dirs["diagnostics"] / f"{tbl_name}.csv"],
            )

        # Stage 6: Zero-free subset analysis (n = 3,747)
        zf_data = None
        zf_fits = None
        zf_profiles_df = None
        if cfg.run_zero_free_analysis:
            zf_data, zf_fits, zf_metrics, zf_profiles_df, zf_ari = run_zero_free_comparison(
                df, primary_data, fits, cfg, logger
            )
            save_table(zf_metrics, run_dirs["tables"] / "zero_free_k_selection_metrics.csv")
            save_table(zf_profiles_df, run_dirs["tables"] / "zero_free_cluster_profiles.csv")
            save_table(zf_ari, run_dirs["tables"] / "full_vs_zero_free_ari.csv")

        # Stage 7: School-size threshold sensitivity (n >= 20, n = 5,407)
        if cfg.run_threshold_sensitivity:
            thresh_df = run_threshold_sensitivity(df, primary_data, fits, cfg, logger)
            save_table(thresh_df, run_dirs["tables"] / "threshold_sensitivity.csv")

        # Stage 8: Optional comparison with historical GBM-CLR baseline assignments
        orig_comp_df = compare_with_original_baseline(
            primary_data, fits, zf_data, zf_fits, cfg, logger
        )
        save_table(orig_comp_df, run_dirs["tables"] / "original_model_comparison.csv")

        # Stage 9: Cluster assignments table (all candidate k columns + primary/selected cluster)
        focus_k = cfg.selected_k if cfg.selected_k is not None else (
            PRIMARY_INSPECTION_K if PRIMARY_INSPECTION_K in fits else sorted(fits.keys())[0]
        )
        meta_cols = [c for c in ["school_id", "region", "division", "language", "n_test_takers"] if c in primary_data.schools.columns]
        assignments_df = primary_data.schools[meta_cols].copy()
        assignments_df["has_zero_band"] = zero_mask.any(axis=1)
        assignments_df["zero_pattern_bitmask"] = encode_zero_bitmasks(primary_data.counts)
        for k_val in sorted(fits.keys()):
            assignments_df[f"cluster_k{k_val}"] = fits[k_val].labels_presented
        if cfg.selected_k is not None:
            assignments_df["selected_k"] = cfg.selected_k
            assignments_df["selected_cluster"] = fits[cfg.selected_k].labels_presented
        save_table(
            assignments_df,
            run_dirs["tables"] / "cluster_assignments.csv",
            mirror_paths=[run_dirs["final"] / "cluster_assignments.csv"],
        )

        # Write detailed final bundle for selected_k (or focus_k)
        write_final_selected_k_bundle(df, primary_data, fits[focus_k], cfg, run_dirs["final"])

        # Stage 10: Generate all 10 high-resolution figures
        logger.info("Generating high-resolution diagnostic and profile figures (focus_k=%d)...", focus_k)
        figures_generated = generate_all_figures(
            wss_df=wss_df,
            metrics_df=metrics_df,
            sizes_df=sizes_df,
            profiles_arith=prof_bundle["cluster_profiles_arithmetic"],
            zero_status_df=zero_bundle["zero_status_by_cluster"],
            size_by_cluster_df=size_bundle["school_size_by_cluster"],
            init_summary_df=init_summary,
            resamp_detail_df=resamp_detail,
            zf_profiles_df=zf_profiles_df,
            focus_k=focus_k,
            figures_dir=run_dirs["figures"],
        )

        # Stage 11: Methodology documentation & reproducible manifest
        generate_methodology_document(
            doc_path=run_dirs["documentation"] / "hellinger_kmeans_methodology.md",
            cfg=cfg,
            identity=identity,
            n_total=n_total,
            n_primary=n_primary,
            n_zero_schools=n_zero_schools,
            n_zero_free=n_zero_free,
            n_zero_components=n_zero_components,
            n_sens_20=n_sens_20,
        )
        write_manifest(
            path=run_dirs["validation"] / "experiment_manifest.json",
            cfg=cfg,
            run_dirs=run_dirs,
            project_root=project_root,
            identity=identity,
            n_total=n_total,
            n_primary=n_primary,
            n_zero_schools=n_zero_schools,
            n_zero_free=n_zero_free,
            n_zero_components=n_zero_components,
            n_sens_20=n_sens_20,
            status="completed",
            started_utc=started_utc,
            figures_generated=figures_generated,
        )

        logger.info("Pipeline completed successfully. Outputs saved to: %s", run_dirs["root"])
        return run_dirs["root"]

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        write_manifest(
            path=run_dirs["validation"] / "experiment_manifest.json",
            cfg=cfg,
            run_dirs=run_dirs,
            project_root=project_root,
            identity=identity,
            n_total=n_total,
            n_primary=n_primary,
            n_zero_schools=n_zero_schools,
            n_zero_free=n_zero_free,
            n_zero_components=n_zero_components,
            n_sens_20=n_sens_20,
            status="failed",
            started_utc=started_utc,
            figures_generated=figures_generated,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise


# =============================================================================
# 16. COMMAND-LINE INTERFACE
# =============================================================================

def settings_from_args(argv: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(
        description="Zero-Preserving Hellinger K-Means Clustering Pipeline for DepEd CRLA 2025-2026."
    )
    parser.add_argument("--project-root", type=Path, default=None, help="Root directory of the project.")
    parser.add_argument("--data-path", type=Path, default=None, help="Explicit path to CRLA_2025_2026.csv.")
    parser.add_argument("--output-root", type=Path, default=None, help="Base output directory.")
    parser.add_argument(
        "--baseline-assignments-path",
        type=Path,
        default=None,
        help="Optional CSV path to historical GBM-CLR school_assignments.csv for ARI comparison.",
    )
    parser.add_argument("--min-school-size", type=int, default=MIN_SCHOOL_SIZE, help="Primary threshold (default: 12).")
    parser.add_argument(
        "--alternative-min-school-size",
        type=int,
        default=ALTERNATIVE_MIN_SCHOOL_SIZE,
        help="Sensitivity threshold (default: 20).",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=K_CANDIDATES,
        help="Candidate k values to evaluate (default: 2 3 4 5 6 7 8).",
    )
    parser.add_argument(
        "--selected-k",
        type=int,
        default=None,
        help="Optional selected k for final descriptive bundle and focus figures.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Primary random seed (default: 42).")
    parser.add_argument("--n-init", type=int, default=int(KMEANS_KWARGS["n_init"]), help="K-Means n_init (default: 50).")
    parser.add_argument(
        "--stability-repeats",
        type=int,
        default=INIT_STABILITY_REPEATS,
        help="Number of repetitions for initialization and resampling stability (default: 30).",
    )
    parser.add_argument("--quick-mode", action="store_true", help="Fast verification mode with reduced repeats/n_init.")
    parser.add_argument("--skip-zero-free", action="store_true", help="Skip zero-free subset analysis.")
    parser.add_argument("--skip-threshold-sensitivity", action="store_true", help="Skip n >= 20 sensitivity analysis.")
    parser.add_argument(
        "--allow-custom-dataset",
        action="store_true",
        help="Disable exact 6,121/5,841 CRLA count assertions when testing on custom datasets.",
    )
    args = parser.parse_args(argv)

    return Settings(
        project_root=args.project_root,
        data_path=args.data_path,
        output_root=args.output_root,
        baseline_assignments_path=args.baseline_assignments_path,
        min_school_size=args.min_school_size,
        alternative_min_school_size=args.alternative_min_school_size,
        k_values=tuple(args.k_values),
        selected_k=args.selected_k,
        random_state=args.seed,
        n_init=args.n_init,
        init_stability_repeats=args.stability_repeats,
        resampling_repeats=args.stability_repeats,
        run_zero_free_analysis=not args.skip_zero_free,
        run_threshold_sensitivity=not args.skip_threshold_sensitivity,
        quick_mode=args.quick_mode,
        strict_dataset_checks=not args.allow_custom_dataset,
    )


if __name__ == "__main__":
    main(settings_from_args())