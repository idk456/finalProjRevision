"""CRLA 2025-2026 school-level clustering analysis (revision 2).

Initial adjusted experiment:
python .\scripts\crla_clustering_revised_v2.py --gbm-adjust true --no-resampling
Initial unadjusted experiment:
python .\scripts\crla_clustering_revised_v2.py --gbm-adjust false --no-resampling

 k-means clr, k=3
python .\scripts\crla_clustering_revised_v2.py --gbm-adjust true --selected-model kmeans_clr --selected-k 3 --resampling-repeats 30

Research design (unchanged)
---------------------------
1. ``baseline_kmeans_at_grade``: K-Means on ONE feature, the At Grade Level proportion.
2. ``kmeans_clr``: K-Means on five GBM-CLR coordinates.
3. ``ward_clr``: Ward hierarchical clustering on the same five GBM-CLR coordinates.

Unit of analysis: the school. Unweighted school-level profiles are the primary
descriptive result; pooled student-count compositions are supplementary.

Staged workflow (nothing here selects a final model or k)
---------------------------------------------------------
A. Data-quality diagnostics, regional retention/validation, GBM replacement and
   zero-proportion diagnostics.
B. GBM adjust=True vs adjust=False sensitivity.
C. Preliminary comparison of all three models, k = 2..8 (development/holdout).
D. Detailed candidate evaluation (default: kmeans_clr and ward_clr at k = 3 and 5).
E. Final characterization (4.6-4.8). Runs ONLY when both SELECTED_K and
   SELECTED_MODEL are set explicitly by the researcher.

Every execution writes to its own directory and never overwrites another run::

    <project_root>/outputs/crla_clustering_results/gbm_adjusted/run_YYYYMMDD_HHMMSS/
    <project_root>/outputs/crla_clustering_results/gbm_unadjusted/run_YYYYMMDD_HHMMSS/

Data location (first match wins): the CRLA_DATA_PATH environment variable, the
--data-path option, or data/CRLA_2025_2026.csv found by searching the current
directory, the script directory, and all their parents.

Evaluation geometry
-------------------
* "native" metrics use the features a model was actually fitted on (the baseline's
  native space is one-dimensional, so its silhouette is NOT comparable with the
  five-dimensional CLR models' native silhouettes).
* "clr" metrics evaluate every model's assignments in the common five-dimensional
  GBM-CLR space (Euclidean distance there is Aitchison distance).

Holdout note: the development/holdout split is an unsupervised transferability
diagnostic, not supervised validation. Ward has no predict(); holdout schools are
assigned to the nearest development-cluster centroid, which is an approximation.

Install:  pip install pandas numpy scipy scikit-learn matplotlib

Examples::

    python crla_clustering_revised_v2.py --gbm-adjust true     # preliminary, default GBM
    python crla_clustering_revised_v2.py --gbm-adjust false    # preliminary, unadjusted GBM
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.model_selection import train_test_split


# =============================================================================
# 0. CONFIGURATION -- EDIT THESE SETTINGS (or use command-line options)
# =============================================================================

DATA_FILE_RELATIVE = Path("data") / "CRLA_2025_2026.csv"
DATA_PATH_ENV_VAR = "CRLA_DATA_PATH"

MIN_SCHOOL_SIZE = 12                 # primary threshold (threshold-efficiency analysis)
ALTERNATIVE_MIN_SCHOOL_SIZE = 20     # sensitivity threshold
K_VALUES = range(2, 9)

RANDOM_STATE = 42                    # seeds the split, K-Means, silhouette sample, resampling
N_INIT = 20
MAX_ITER = 300
SILHOUETTE_SAMPLE_SIZE = 1500        # preliminary stage only; None = exact. Stages D/E use exact.

# GBM Bayesian-multiplicative zero replacement (zCompositions::cmultRepl defaults).
BAYESIAN_REPLACEMENT_FRAC = 0.65
BAYESIAN_REPLACEMENT_ADJUST = True
GBM_Z_WARNING = 0.8                  # reporting threshold only; nothing is removed or modified

RUN_GBM_ADJUST_SENSITIVITY = True
RUN_CANDIDATE_EVALUATION = True
CANDIDATE_MODELS = ["kmeans_clr", "ward_clr"]
CANDIDATE_KS = [3, 5]

# Stage E runs only if BOTH are set. Defaults are deliberately None.
SELECTED_K = None
SELECTED_MODEL = None                # baseline_kmeans_at_grade | kmeans_clr | ward_clr

RUN_RESAMPLING_STABILITY = True
RESAMPLING_REPEATS = 10
RESAMPLING_FRACTION = 0.80
RUN_SINGLE_INIT_SENSITIVITY = True   # K-Means with n_init=1 (see kmeans_single_init_sensitivity)
SINGLE_INIT_SEEDS = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101]

# 4.7: 1 = primary (any positive, internally consistent denominator);
# larger values are descriptive sensitivity analyses only.
BLOCK_MIN_DENOMINATORS = [1, 5, 10]
BLOCK_DENOMINATOR_REPORT_CUTS = [5, 10, 12]

# 4.8
EXPECTED_REGIONS = ["CAR", "Region I", "Region III", "Region VIII", "Region IX"]
DESCRIPTOR_COLUMNS = ["region", "division", "language"]


# =============================================================================
# 1. COLUMN DEFINITIONS AND MODEL SPECIFICATIONS
# =============================================================================

BANDS = ["low_emerging", "high_emerging", "developing", "transitioning", "at_grade_level"]
BAND_LABELS = {
    "low_emerging": "Low Emerging",
    "high_emerging": "High Emerging",
    "developing": "Developing",
    "transitioning": "Transitioning",
    "at_grade_level": "At Grade Level",
}
AT_GRADE_IDX = BANDS.index("at_grade_level")

SCHOOL_PERCENT_COLUMNS = [f"school_{band}_percent" for band in BANDS]
SCHOOL_TOTAL_COLUMNS = [f"school_{band}_total" for band in BANDS]

ASSESSMENT_BLOCKS = {
    "Grade 1 Mother Tongue": ("g1_mt", "g1_mt_total"),
    "Grade 2 Mother Tongue": ("g2_mt", "g2_mt_total"),
    "Grade 2 Filipino": ("g2_fil", "g2_fil_total"),
    "Grade 3 Mother Tongue": ("g3_mt", "g3_mt_total"),
    "Grade 3 Filipino": ("g3_fil", "g3_fil_total"),
    "Grade 3 English": ("g3_eng", "g3_eng_total"),
}


@dataclass(frozen=True)
class ModelSpec:
    """Declares a model's algorithm and whether its native space IS the CLR space."""

    algorithm: str          # "kmeans" or "ward"
    native_is_clr: bool
    native_space_description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "baseline_kmeans_at_grade": ModelSpec("kmeans", False, "1-D At Grade Level proportion"),
    "kmeans_clr": ModelSpec("kmeans", True, "5-D GBM-CLR coordinates"),
    "ward_clr": ModelSpec("ward", True, "5-D GBM-CLR coordinates"),
}
MODEL_NAMES = list(MODEL_SPECS)

DIAG_COLUMNS = [
    "row_index", "n_test_takers", "band", "zero_parts_in_school",
    "prior_strength_s", "prior_geometric_mean", "posterior_mean_uncapped",
    "column_min_positive_proportion", "cap_value", "exceeds_column_min",
    "was_adjusted", "replacement_before_rescale",
    "sum_replaced_zero_proportions_school", "nonzero_scaling_factor_school",
]

INTERPRETATION_NOTE = (
    "Interpretation notes\n"
    "--------------------\n"
    "* Cluster labels are ordered by ascending mean At Grade Level share FOR PRESENTATION ONLY.\n"
    "  The ordering is not a ranking of school quality.\n"
    "* Unweighted school-level means/medians are the primary descriptive results (the school is the\n"
    "  unit of analysis). Pooled student-count profiles are supplementary and student-weighted.\n"
    "* Regional tables are descriptive. They do not show that region causes a literacy profile;\n"
    "  region is entangled with school size, language and unequal retention under the n >= 12 rule.\n"
    "* Silhouette values from different native feature spaces are not directly comparable.\n"
)


# =============================================================================
# 2. SETTINGS
# =============================================================================

@dataclass(frozen=True)
class Settings:
    """All run settings, passed explicitly to every function that needs them."""

    data_path: Path | None = None
    output_root: Path | None = None
    min_school_size: int = MIN_SCHOOL_SIZE
    alternative_min_school_size: int = ALTERNATIVE_MIN_SCHOOL_SIZE
    k_values: tuple[int, ...] = tuple(K_VALUES)
    random_state: int = RANDOM_STATE
    n_init: int = N_INIT
    max_iter: int = MAX_ITER
    silhouette_sample_size: int | None = SILHOUETTE_SAMPLE_SIZE
    gbm_frac: float = BAYESIAN_REPLACEMENT_FRAC
    gbm_adjust: bool = BAYESIAN_REPLACEMENT_ADJUST
    gbm_z_warning: float = GBM_Z_WARNING
    run_gbm_adjust_sensitivity: bool = RUN_GBM_ADJUST_SENSITIVITY
    run_candidate_evaluation: bool = RUN_CANDIDATE_EVALUATION
    candidate_models: tuple[str, ...] = tuple(CANDIDATE_MODELS)
    candidate_ks: tuple[int, ...] = tuple(CANDIDATE_KS)
    selected_k: int | None = SELECTED_K
    selected_model: str | None = SELECTED_MODEL
    run_resampling_stability: bool = RUN_RESAMPLING_STABILITY
    resampling_repeats: int = RESAMPLING_REPEATS
    resampling_fraction: float = RESAMPLING_FRACTION
    run_single_init_sensitivity: bool = RUN_SINGLE_INIT_SENSITIVITY
    single_init_seeds: tuple[int, ...] = tuple(SINGLE_INIT_SEEDS)
    block_min_denominators: tuple[int, ...] = tuple(BLOCK_MIN_DENOMINATORS)
    block_report_cuts: tuple[int, ...] = tuple(BLOCK_DENOMINATOR_REPORT_CUTS)
    expected_regions: tuple[str, ...] = tuple(EXPECTED_REGIONS)
    descriptor_columns: tuple[str, ...] = tuple(DESCRIPTOR_COLUMNS)


def build_settings() -> Settings:
    """Settings from the module-level configuration constants."""
    return Settings()


def validate_settings(cfg: Settings) -> None:
    """Raise a ValueError describing the first inconsistent setting."""
    unknown = [m for m in cfg.candidate_models if m not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown candidate model(s) {unknown}; choose from {MODEL_NAMES}.")
    missing_k = [k for k in cfg.candidate_ks if k not in cfg.k_values]
    if missing_k:
        raise ValueError(f"candidate_ks {missing_k} are not in k_values {list(cfg.k_values)}.")
    if (cfg.selected_k is None) != (cfg.selected_model is None):
        raise ValueError("Set BOTH selected_k and selected_model for Stage E, or leave both None.")
    if cfg.selected_k is not None:
        if cfg.selected_k not in cfg.k_values:
            raise ValueError(f"selected_k must be one of {list(cfg.k_values)}.")
        if cfg.selected_model not in MODEL_SPECS:
            raise ValueError(f"selected_model must be one of {MODEL_NAMES}.")
    if not (0 < cfg.gbm_frac < 1):
        raise ValueError("gbm_frac must be strictly between 0 and 1.")
    if 1 not in cfg.block_min_denominators:
        raise ValueError("block_min_denominators must include 1 (the primary analysis).")
    if cfg.min_school_size == cfg.alternative_min_school_size:
        raise ValueError("alternative_min_school_size must differ from min_school_size.")


# =============================================================================
# 3. PATHS, RUN DIRECTORIES, FILE HELPERS
# =============================================================================

def _search_roots() -> list[Path]:
    starts = [Path.cwd().resolve()]
    try:
        starts.append(Path(__file__).resolve().parent)
    except NameError:  # running inside a notebook
        pass
    roots: list[Path] = []
    for start in starts:
        for directory in [start, *start.parents]:
            if directory not in roots:
                roots.append(directory)
    return roots


def resolve_data_path(
    explicit: Path | None = None, environ: dict | None = None, search_roots: list[Path] | None = None
) -> tuple[Path, Path]:
    """Return (project_root, data_path).

    Order: CRLA_DATA_PATH environment variable, then ``explicit``, then a search for
    data/CRLA_2025_2026.csv in the current directory, the script directory and all parents.
    Raises FileNotFoundError listing every location searched.
    """
    environ = os.environ if environ is None else environ
    from_env = environ.get(DATA_PATH_ENV_VAR)
    given = from_env or (str(explicit) if explicit else None)
    if given:
        path = Path(given).expanduser().resolve()
        if not path.is_file():
            source = f"environment variable {DATA_PATH_ENV_VAR}" if from_env else "data_path setting / --data-path"
            raise FileNotFoundError(f"Dataset not found at {path} (from {source}).")
        root = path.parent.parent if path.parent.name.lower() == "data" else path.parent
        return root, path

    searched: list[str] = []
    for directory in (search_roots if search_roots is not None else _search_roots()):
        candidate = directory / DATA_FILE_RELATIVE
        searched.append(str(candidate))
        if candidate.is_file():
            return directory, candidate
    raise FileNotFoundError(
        f"Could not find {DATA_FILE_RELATIVE}. Set {DATA_PATH_ENV_VAR} or pass --data-path. "
        "Locations searched:\n  " + "\n  ".join(searched)
    )


def create_run_directory(output_root: Path, gbm_adjust: bool, now: datetime | None = None) -> Path:
    """Create a NEW run directory; an existing directory is never reused or overwritten."""
    tag = "gbm_adjusted" if gbm_adjust else "gbm_unadjusted"
    parent = output_root / "crla_clustering_results" / tag
    stamp = (now or datetime.now()).strftime("run_%Y%m%d_%H%M%S")
    for suffix in [""] + [f"_{i:02d}" for i in range(1, 100)]:
        candidate = parent / (stamp + suffix)
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        (candidate / "tables").mkdir()
        (candidate / "figures").mkdir()
        return candidate
    raise RuntimeError(f"Could not create a unique run directory under {parent}.")


def save_table(table: pd.DataFrame, path: Path, index: bool = False, index_label: str | None = None) -> None:
    """Write a CSV. An index is written only if requested AND named (never accidentally)."""
    if index and index_label is None and table.index.name is None:
        raise ValueError(f"Refusing to write an unnamed index to {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index, index_label=index_label if index else None)


def save_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def file_identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "sha256": digest.hexdigest(),
    }


# =============================================================================
# 4. VALIDATION AND COMPOSITION HELPERS
# =============================================================================

def require_columns(data: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required columns:\n" + "\n".join(missing)
            + "\nCheck the dataset version and column names."
        )


def validate_and_close_compositions(data: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Accept 0-1 or 0-100 scale, reject inconsistent rows, close each row to sum 1."""
    values = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        bad = values.isna().sum()
        raise ValueError(f"Missing/non-numeric clustering features:\n{bad[bad > 0]}")
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Clustering features contain non-finite values.")
    if (array < 0).any():
        raise ValueError("Clustering features contain negative proportions.")
    row_sums = array.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError("At least one school has a zero sum across all five bands.")

    median_sum = float(np.median(row_sums))
    if np.allclose(row_sums, 1.0, atol=1e-5, rtol=0):
        proportions = array
    elif np.allclose(row_sums, 100.0, atol=1e-2, rtol=0):
        proportions = array / 100.0
    else:
        worst = np.max(np.abs(row_sums - median_sum))
        raise ValueError(
            "School-wide features do not consistently sum to 1 or 100. "
            f"Median row sum={median_sum:.8f}; max deviation={worst:.8f}."
        )
    proportions = proportions / proportions.sum(axis=1, keepdims=True)
    return pd.DataFrame(proportions, columns=feature_columns, index=data.index)


def validate_schoolwide_count_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the five school-wide band counts (non-negative integers summing to n_test_takers)."""
    counts = data[SCHOOL_TOTAL_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if counts.isna().any().any():
        bad = counts.isna().sum()
        raise ValueError(f"Missing/non-numeric school-wide band counts:\n{bad[bad > 0]}")
    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("School-wide band counts must be finite and non-negative.")
    if not np.allclose(values, np.round(values), atol=1e-8, rtol=0):
        raise ValueError("School-wide band counts must be integers.")
    row_totals = values.sum(axis=1)
    if (row_totals <= 0).any():
        raise ValueError("At least one school has zero total school-wide band counts.")

    expected = pd.to_numeric(data["n_test_takers"], errors="coerce").to_numpy(dtype=float)
    mismatches = ~np.isclose(row_totals, expected, atol=0, rtol=0)
    if mismatches.any():
        bad_ids = data.loc[mismatches, "school_id"].astype(str).head(10).tolist()
        raise ValueError(
            "School-wide band counts must sum exactly to n_test_takers. "
            "Mismatches include: " + ", ".join(bad_ids)
            + f". Total mismatches: {int(mismatches.sum())}."
        )
    return pd.DataFrame(
        np.round(values).astype(np.int64), columns=SCHOOL_TOTAL_COLUMNS, index=data.index
    )


def count_compositions_to_proportions(counts: np.ndarray) -> np.ndarray:
    x = np.asarray(counts, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(BANDS):
        raise ValueError(f"Expected a 2D count matrix with {len(BANDS)} columns.")
    totals = x.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Every count composition must have a positive total.")
    return x / totals


# =============================================================================
# 5. GBM BAYESIAN-MULTIPLICATIVE ZERO REPLACEMENT (algorithm unchanged)
# =============================================================================

def bayesian_multiplicative_zero_replacement(
    counts: np.ndarray,
    reference_counts: np.ndarray | None = None,
    frac: float = BAYESIAN_REPLACEMENT_FRAC,
    adjust: bool = BAYESIAN_REPLACEMENT_ADJUST,
) -> tuple[np.ndarray, pd.DataFrame]:
    """GBM replacement following zCompositions::cmultRepl(method="GBM").

    In-sample rows use a leave-one-school-out prior. If ``reference_counts`` is given
    (holdout data), that matrix is the prior reference, so the rows being replaced never
    contribute to their own prior (no holdout leakage).

    Returns (strictly positive compositions, component-level diagnostics). The
    diagnostics have one row per replaced zero component and record the uncapped
    posterior mean, the column minimum, the cap, and whether the cap was applied.
    """
    x = np.asarray(counts, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(BANDS):
        raise ValueError(f"Expected a 2D count matrix with {len(BANDS)} columns.")
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Counts must be finite and non-negative.")
    if not np.allclose(x, np.round(x), atol=1e-8, rtol=0):
        raise ValueError("Bayesian-multiplicative replacement requires integer counts.")
    if not (0 < frac < 1):
        raise ValueError("frac must be between 0 and 1.")
    row_totals = x.sum(axis=1)
    if (row_totals <= 0).any():
        raise ValueError("Every count composition must have a positive total.")

    leave_one_out = reference_counts is None
    reference = x if leave_one_out else np.asarray(reference_counts, dtype=float)
    if reference.ndim != 2 or reference.shape[1] != x.shape[1]:
        raise ValueError("reference_counts must have the same number of parts as counts.")
    if (
        not np.isfinite(reference).all()
        or (reference < 0).any()
        or not np.allclose(reference, np.round(reference), atol=1e-8, rtol=0)
    ):
        raise ValueError("reference_counts must be finite non-negative integers.")
    if (reference.sum(axis=1) <= 0).any():
        raise ValueError("Every reference count row must have a positive total.")

    reference_proportions = reference / reference.sum(axis=1)[:, None]
    pooled_reference = reference.sum(axis=0)
    if (pooled_reference <= 0).any():
        absent = [BANDS[j] for j in np.flatnonzero(pooled_reference <= 0)]
        raise ValueError(f"No positive reference count for parts: {absent}.")

    column_min_positive = np.empty(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        positive_values = reference_proportions[reference[:, j] > 0, j]
        column_min_positive[j] = float(positive_values.min())

    result = count_compositions_to_proportions(x)
    rows: list[dict] = []

    for i in range(x.shape[0]):
        zero_mask = x[i] == 0
        zero_idx = np.flatnonzero(zero_mask)
        if zero_idx.size == 0:
            continue

        prior_counts = pooled_reference - x[i] if leave_one_out else pooled_reference
        prior_total = float(prior_counts.sum())
        if prior_total <= 0 or (prior_counts <= 0).any():
            raise ValueError(f"Cannot form a positive GBM prior for row {i}.")

        t = prior_counts / prior_total
        geo_mean = float(np.exp(np.mean(np.log(t))))
        s = 1.0 / geo_mean
        n_i = float(row_totals[i])
        posterior = t * (s / (n_i + s))

        uncapped = posterior[zero_idx].copy()
        minima = column_min_positive[zero_idx]
        exceeds = uncapped > minima
        final = uncapped.copy()
        if adjust:
            final[exceeds] = frac * minima[exceeds]

        replacement_sum = float(final.sum())
        if replacement_sum >= 1.0:
            raise ValueError(f"GBM replacements for row {i} sum to {replacement_sum:.6g}.")

        result[i, zero_idx] = final
        nz = np.flatnonzero(~zero_mask)
        result[i, nz] *= 1.0 - replacement_sum

        for local, j in enumerate(zero_idx):
            rows.append({
                "row_index": int(i),
                "n_test_takers": int(n_i),
                "band": BANDS[j],
                "zero_parts_in_school": int(zero_idx.size),
                "prior_strength_s": s,
                "prior_geometric_mean": geo_mean,
                "posterior_mean_uncapped": float(uncapped[local]),
                "column_min_positive_proportion": float(minima[local]),
                "cap_value": float(frac * minima[local]),
                "exceeds_column_min": bool(exceeds[local]),
                "was_adjusted": bool(adjust and exceeds[local]),
                "replacement_before_rescale": float(final[local]),
                "sum_replaced_zero_proportions_school": replacement_sum,
                "nonzero_scaling_factor_school": 1.0 - replacement_sum,
            })

    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("GBM replacement failed to produce strictly positive compositions.")
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ValueError("GBM replacement produced compositions that do not sum to one.")

    return result, pd.DataFrame(rows, columns=DIAG_COLUMNS)


def clr_transform(compositions: np.ndarray) -> np.ndarray:
    """Centered log-ratio transform, row-wise. Input must be strictly positive."""
    if (compositions <= 0).any():
        raise ValueError("CLR input must be strictly positive; replace zeros first.")
    log_x = np.log(compositions)
    return log_x - log_x.mean(axis=1, keepdims=True)


def summarise_replacement_diagnostics(diag: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cap summaries (by band, by school size, overall) from component diagnostics."""
    if diag.empty:
        return {"by_band": pd.DataFrame(), "by_size": pd.DataFrame(), "overall": pd.DataFrame()}

    by_band = (
        diag.groupby("band")
        .agg(
            zero_components=("band", "size"),
            exceeds_column_min=("exceeds_column_min", "sum"),
            adjusted=("was_adjusted", "sum"),
            column_min_positive_pct=("column_min_positive_proportion", lambda s: s.iloc[0] * 100),
            cap_value_pct=("cap_value", lambda s: s.iloc[0] * 100),
        )
        .reindex(BANDS)
        .dropna(how="all")
    )
    by_band["pct_exceeding_column_min"] = by_band["exceeds_column_min"] / by_band["zero_components"] * 100
    by_band["pct_adjusted"] = by_band["adjusted"] / by_band["zero_components"] * 100
    by_band = by_band.rename_axis("band").reset_index()

    school = diag.groupby("row_index").agg(
        n_test_takers=("n_test_takers", "first"),
        mass_as_run=("replacement_before_rescale", "sum"),
        mass_uncapped=("posterior_mean_uncapped", "sum"),
        zero_components=("band", "size"),
    )
    school["size_group"] = pd.cut(
        school["n_test_takers"], bins=[0, 20, 50, np.inf], labels=["<=20", "21-50", ">50"]
    )
    by_size = (
        school.groupby("size_group", observed=True)
        .agg(
            zero_schools=("n_test_takers", "size"),
            zero_components=("zero_components", "sum"),
            median_mass_as_run_pct=("mass_as_run", lambda s: s.median() * 100),
            median_mass_uncapped_pct=("mass_uncapped", lambda s: s.median() * 100),
        )
        .reset_index()
    )
    overall = pd.DataFrame([{
        "zero_schools": int(school.shape[0]),
        "zero_components": int(len(diag)),
        "components_exceeding_column_min": int(diag["exceeds_column_min"].sum()),
        "components_adjusted": int(diag["was_adjusted"].sum()),
        "pct_components_adjusted": float(diag["was_adjusted"].mean() * 100),
    }])
    return {"by_band": by_band, "by_size": by_size, "overall": overall}


def zero_proportion_diagnostic(
    count_matrix: np.ndarray, z_warning: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report schools by proportion of zero-valued components versus ``z_warning``.

    Reporting only: no school is removed and no composition is modified. Schools
    EXCEEDING the threshold (zero proportion > z_warning) are reported separately from
    schools EXACTLY AT it (zero proportion == z_warning).
    """
    n_schools, n_parts = count_matrix.shape
    zeros = (count_matrix == 0).sum(axis=1)
    fraction = zeros / n_parts
    exceeds = fraction > z_warning + 1e-12
    at_threshold = np.isclose(fraction, z_warning, atol=1e-12, rtol=0)

    rows = []
    for z in range(n_parts + 1):
        zero_fraction = z / n_parts
        if zero_fraction > z_warning + 1e-12:
            status = "exceeds_z_warning"
        elif np.isclose(zero_fraction, z_warning, atol=1e-12, rtol=0):
            status = "exactly_at_z_warning"
        else:
            status = "below_z_warning"
        schools = int((zeros == z).sum())
        rows.append({
            "zero_components_in_school": z, "zero_proportion": zero_fraction,
            "schools": schools, "pct_of_schools": schools / n_schools * 100, "status": status,
        })
    summary = pd.DataFrame([{
        "z_warning": z_warning, "components_per_school": n_parts, "schools": n_schools,
        "schools_exceeding_z_warning": int(exceeds.sum()),
        "schools_exactly_at_z_warning": int(at_threshold.sum()),
        "schools_below_z_warning": int((~exceeds & ~at_threshold).sum()),
        "max_zero_components_observed": int(zeros.max()),
        "action": "reported_only; no school removed or modified",
    }])
    return pd.DataFrame(rows), summary


# =============================================================================
# 6. ANALYSIS DATA CONTAINER
# =============================================================================

@dataclass
class AnalysisData:
    """Validated eligible-school data, prepared once and reused by every stage."""

    schools: pd.DataFrame        # eligible schools (full original columns)
    counts_df: pd.DataFrame      # validated school-wide band counts (int)
    count_matrix: np.ndarray     # float copy of counts_df
    X_raw: np.ndarray            # count-derived proportions (zeros retained)
    X_clr: np.ndarray            # GBM-CLR coordinates (shared by BOTH CLR models)
    gbm_diagnostics: pd.DataFrame

    @property
    def n_test_takers(self) -> pd.Series:
        return self.schools["n_test_takers"]


def prepare_analysis_data(
    df_full: pd.DataFrame, min_school_size: int, gbm_frac: float, gbm_adjust: bool
) -> AnalysisData:
    schools = df_full.loc[df_full["n_test_takers"] >= min_school_size].copy()
    if schools.empty:
        raise ValueError(f"No schools remain with n_test_takers >= {min_school_size}.")
    counts_df = validate_schoolwide_count_matrix(schools)
    count_matrix = counts_df.to_numpy(dtype=float)
    X_raw = count_compositions_to_proportions(count_matrix)
    replaced, diagnostics = bayesian_multiplicative_zero_replacement(
        count_matrix, frac=gbm_frac, adjust=gbm_adjust
    )
    X_clr = clr_transform(replaced)
    diagnostics.insert(
        0, "school_id", schools["school_id"].astype(str).to_numpy()[diagnostics["row_index"].to_numpy()]
    )
    return AnalysisData(schools, counts_df, count_matrix, X_raw, X_clr, diagnostics)


# =============================================================================
# 7. FEATURE SPACES, FITTING AND METRICS
# =============================================================================

def native_space(model_name: str, X_raw: np.ndarray, X_clr: np.ndarray) -> np.ndarray:
    """The feature array a model is actually fitted on."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'; choose from {MODEL_NAMES}.")
    if MODEL_SPECS[model_name].native_is_clr:
        return X_clr
    return X_raw[:, [AT_GRADE_IDX]]  # exactly one feature: At Grade Level proportion


@dataclass(frozen=True)
class PartitionFit:
    labels: np.ndarray
    inertia_native: float | None  # K-Means inertia in native space; None for Ward


def make_kmeans(k: int, cfg: Settings, n_init: int | None = None, random_state: int | None = None) -> KMeans:
    return KMeans(
        n_clusters=k, init="k-means++",
        n_init=cfg.n_init if n_init is None else n_init,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state if random_state is None else random_state,
    )


def fit_partition(
    model_name: str, k: int, X_raw: np.ndarray, X_clr: np.ndarray, cfg: Settings,
    ward_tree: np.ndarray | None = None,
) -> PartitionFit:
    spec = MODEL_SPECS[model_name]
    if spec.algorithm == "kmeans":
        model = make_kmeans(k, cfg)
        labels = model.fit_predict(native_space(model_name, X_raw, X_clr))
        return PartitionFit(labels.astype(int), float(model.inertia_))
    tree = ward_tree if ward_tree is not None else linkage(X_clr, method="ward", metric="euclidean")
    return PartitionFit(cut_tree(tree, n_clusters=[k]).ravel().astype(int), None)


def cluster_centroids(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """k x d centroid matrix indexed by label id (labels must be exactly 0..k-1)."""
    if set(np.unique(labels)) != set(range(k)):
        raise ValueError(f"Expected labels 0..{k - 1}, found {sorted(set(np.unique(labels)))}.")
    return np.vstack([X[labels == c].mean(axis=0) for c in range(k)])


def assign_to_nearest_centroid(X_new: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Nearest-centroid assignment (the approximation used for Ward holdout schools)."""
    return np.argmin(cdist(X_new, centroids, "sqeuclidean"), axis=1)


def within_cluster_sum_squares(space: np.ndarray, labels: np.ndarray) -> float:
    """INTERNAL WSS: centroids are derived from the same data being evaluated."""
    total = 0.0
    for cluster_id in np.unique(labels):
        points = space[labels == cluster_id]
        total += float(((points - points.mean(axis=0)) ** 2).sum())
    return total


def transfer_wss(X_holdout: np.ndarray, holdout_labels: np.ndarray, development_centroids: np.ndarray) -> float:
    """TRANSFER WSS: sum_i || x_i(holdout) - mu_{c_i}(development) ||^2."""
    diffs = X_holdout - development_centroids[holdout_labels]
    return float((diffs ** 2).sum())


def sampled_silhouette(X: np.ndarray, labels: np.ndarray, cfg: Settings) -> float:
    """Silhouette using a seeded sample of cfg.silhouette_sample_size (same indices for every model)."""
    n, n_labels = len(labels), len(np.unique(labels))
    if n_labels < 2 or n_labels >= n:
        raise ValueError(f"Silhouette undefined: {n_labels} cluster(s) among {n} observations.")
    size = cfg.silhouette_sample_size
    try:
        if size is not None and size < n:
            size = min(max(size, n_labels + 1), n)
            return float(silhouette_score(
                X, labels, metric="euclidean", sample_size=size, random_state=cfg.random_state
            ))
        return float(silhouette_score(X, labels, metric="euclidean"))
    except ValueError as exc:
        raise ValueError(
            f"Silhouette failed (n={n}, clusters={n_labels}, sample_size={size}): {exc}"
        ) from exc


def exact_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    return float(silhouette_score(X, labels, metric="euclidean"))


def partition_metrics(
    X_native: np.ndarray, X_clr: np.ndarray, labels: np.ndarray, native_is_clr: bool, cfg: Settings
) -> dict:
    """Internal metrics in the model's native space and in common CLR space.

    ``native_is_clr`` is passed explicitly (from MODEL_SPECS); object identity is never used.
    """
    if native_is_clr and X_native.shape != X_clr.shape:
        raise ValueError("native_is_clr=True but native and CLR arrays have different shapes.")
    n = len(labels)
    sizes = pd.Series(labels).value_counts()
    sil_clr = sampled_silhouette(X_clr, labels, cfg)
    wss_clr = within_cluster_sum_squares(X_clr, labels)
    if native_is_clr:
        sil_native, wss_native = sil_clr, wss_clr
    else:
        sil_native = sampled_silhouette(X_native, labels, cfg)
        wss_native = within_cluster_sum_squares(X_native, labels)
    return {
        "silhouette_native": sil_native,
        "silhouette_clr": sil_clr,
        "wss_internal_native": wss_native,
        "wss_internal_clr": wss_clr,
        "wss_internal_native_per_school": wss_native / n,
        "wss_internal_clr_per_school": wss_clr / n,
        "smallest_cluster_n": int(sizes.min()),
        "largest_cluster_n": int(sizes.max()),
        "smallest_cluster_pct": float(sizes.min() / n * 100),
        "largest_cluster_pct": float(sizes.max() / n * 100),
        "number_of_clusters": int(len(sizes)),
    }


def relabel_by_at_grade(
    labels: np.ndarray, at_grade_proportion: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame]:
    """Presentation labels 1..k ordered by ascending mean At Grade Level share.

    Cluster ids from K-Means/Ward are arbitrary. This ordering is for presentation only
    and is NOT a ranking of school quality. The original-to-presented mapping is returned.
    """
    ids = np.unique(labels)
    means = {c: float(at_grade_proportion[labels == c].mean()) for c in ids}
    order = sorted(ids, key=lambda c: means[c])
    mapping = {old: new for new, old in enumerate(order, start=1)}
    relabeled = np.array([mapping[c] for c in labels], dtype=int)
    table = pd.DataFrame({
        "original_label": order,
        "presented_label": [mapping[c] for c in order],
        "mean_at_grade_level_pct": [means[c] * 100 for c in order],
        "school_count": [int((labels == c).sum()) for c in order],
        "ordering_note": "presentation order by ascending mean At Grade Level share; not a quality ranking",
    })
    return relabeled, table


def matched_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of schools that agree after optimally matching cluster labels."""
    ct = pd.crosstab(pd.Series(a), pd.Series(b)).to_numpy()
    r, c = linear_sum_assignment(-ct)
    return float(ct[r, c].sum() / ct.sum())


def summarise_ari(values: pd.Series, prefix: str) -> dict:
    return {
        f"{prefix}_n": int(len(values)),
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        f"{prefix}_min": float(values.min()),
    }


# =============================================================================
# 8. PROFILES (always computed from validated counts, never from a % column)
# =============================================================================

def compute_profiles(
    counts_df: pd.DataFrame, n_test_takers: pd.Series, labels: np.ndarray
) -> dict[str, pd.DataFrame]:
    """Cluster x band tables in percent.

    mean/median/sd: UNWEIGHTED across schools (primary; the school is the unit).
    pooled: aggregate band counts / aggregate test takers within each cluster
    (supplementary; student-weighted).
    """
    counts = counts_df.copy()
    counts.columns = BANDS
    lab = pd.Series(np.asarray(labels), index=counts.index, name="cluster")
    props = counts.div(counts.sum(axis=1), axis=0) * 100.0

    pooled_counts = counts.groupby(lab).sum()
    pooled_n = n_test_takers.groupby(lab).sum()
    if not np.array_equal(pooled_counts.sum(axis=1).to_numpy(), pooled_n.to_numpy()):
        raise ValueError("Aggregate band counts do not equal aggregate test takers within clusters.")
    sizes = lab.value_counts().sort_index()
    return {
        "mean": props.groupby(lab).mean(),
        "median": props.groupby(lab).median(),
        "sd": props.groupby(lab).std(ddof=1),
        "pooled": pooled_counts.div(pooled_n, axis=0) * 100.0,
        "sizes": pd.DataFrame({
            "cluster": sizes.index,
            "school_count": sizes.to_numpy(),
            "school_pct_of_eligible": sizes.to_numpy() / len(lab) * 100.0,
            "test_taker_count": pooled_n.to_numpy(),
            "test_taker_pct": pooled_n.to_numpy() / pooled_n.sum() * 100.0,
        }),
    }


def bands_by_cluster(table: pd.DataFrame) -> pd.DataFrame:
    """Report layout: proficiency bands as rows, clusters as columns."""
    wide = table.T.copy()
    wide.index = [BAND_LABELS[b] for b in wide.index]
    wide.columns = [f"Cluster {c}" for c in wide.columns]
    wide.index.name = "Proficiency band"
    return wide


def write_profile_tables(profiles: dict[str, pd.DataFrame], directory: Path) -> None:
    label = "Proficiency band"
    save_table(bands_by_cluster(profiles["mean"]), directory / "profile_school_mean_pct_bands_by_cluster.csv",
               index=True, index_label=label)
    save_table(bands_by_cluster(profiles["median"]), directory / "profile_school_median_pct_bands_by_cluster.csv",
               index=True, index_label=label)
    save_table(bands_by_cluster(profiles["sd"]), directory / "profile_school_sd_pct_bands_by_cluster.csv",
               index=True, index_label=label)
    save_table(bands_by_cluster(profiles["pooled"]),
               directory / "profile_SUPPLEMENTARY_pooled_student_weighted_pct_bands_by_cluster.csv",
               index=True, index_label=label)
    save_table(profiles["sizes"], directory / "cluster_sizes.csv")


# =============================================================================
# 9. STAGE A: DATA QUALITY, REGIONS
# =============================================================================

def data_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    checks: list[dict] = []

    def add_check(name: str, value, notes: str = "") -> None:
        checks.append({"check": name, "result": value, "notes": notes})

    add_check("rows", len(df))
    add_check("columns", len(df.columns))
    add_check("missing_cells", int(df.isna().sum().sum()))
    add_check("duplicate_school_ids", int(df["school_id"].duplicated().sum()))
    add_check("schools_below_10_test_takers", int((df["n_test_takers"] < 10).sum()))
    add_check("schools_below_20_test_takers", int((df["n_test_takers"] < 20).sum()))
    add_check("distinct_regions", int(df["region"].nunique()))

    add_check(
        "schoolwide_band_count_sum_mismatches",
        int((df[SCHOOL_TOTAL_COLUMNS].sum(axis=1) != df["n_test_takers"]).sum()),
        "Five school-wide band counts compared with n_test_takers.",
    )

    supplied = df[SCHOOL_PERCENT_COLUMNS].apply(pd.to_numeric, errors="coerce")
    sums = supplied.sum(axis=1).to_numpy(dtype=float)
    median_sum = float(np.nanmedian(sums))
    expected_sum = 1.0 if abs(median_sum - 1.0) < abs(median_sum - 100.0) else 100.0
    tol = 1e-5 if expected_sum == 1.0 else 1e-2
    add_check(
        "schoolwide_percentage_rows_outside_expected_sum",
        int((~np.isclose(sums, expected_sum, atol=tol, rtol=0)).sum()),
        f"Expected row sum approximately {expected_sum:g} before closure.",
    )

    closed = validate_and_close_compositions(df, SCHOOL_PERCENT_COLUMNS)
    count_derived = df[SCHOOL_TOTAL_COLUMNS].div(df["n_test_takers"].replace(0, np.nan), axis=0)
    count_derived.columns = SCHOOL_PERCENT_COLUMNS
    add_check(
        "max_abs_difference_supplied_vs_count_derived_proportions",
        float(np.nanmax(np.abs(closed.to_numpy() - count_derived.to_numpy()))),
        "Supplied school percentages (closed to proportions) vs band counts / n_test_takers.",
    )

    mt_sum = df["g1_mt_total"] + df["g2_mt_total"] + df["g3_mt_total"]
    add_check(
        "mother_tongue_sum_vs_n_test_takers_mismatches", int((mt_sum != df["n_test_takers"]).sum()),
        "Diagnostic only; not used to filter schools.",
    )

    zero_flag_columns = []
    for block_name, (prefix, total_col) in ASSESSMENT_BLOCKS.items():
        band_cols = [f"{prefix}_{band}" for band in BANDS]
        block_sum = df[band_cols].sum(axis=1)
        add_check(f"{block_name}_band_count_sum_mismatches", int((block_sum != df[total_col]).sum()))
        zero_flag = df[total_col].eq(0)
        add_check(f"{block_name}_zero_totals", int(zero_flag.sum()))
        add_check(f"{block_name}_zero_total_with_positive_band_count", int((zero_flag & block_sum.gt(0)).sum()))
        zero_flag_columns.append(zero_flag.rename(block_name))

    zero_flags = pd.concat(zero_flag_columns, axis=1)
    add_check("unique_schools_with_at_least_one_zero_assessment_block", int(zero_flags.any(axis=1).sum()))
    g3 = ["Grade 3 Mother Tongue", "Grade 3 Filipino", "Grade 3 English"]
    add_check("schools_with_all_three_grade3_blocks_zero", int(zero_flags[g3].all(axis=1).sum()))
    return pd.DataFrame(checks)


def validate_regions(df: pd.DataFrame, expected: tuple[str, ...]) -> pd.DataFrame:
    """Report expected, missing and unexpected region categories (never assumes they are fine)."""
    observed = df["region"].fillna("Missing").astype(str).value_counts()
    rows = []
    for region in expected:
        schools = int(observed.get(region, 0))
        rows.append({"region": region, "schools": schools,
                     "status": "expected_present" if schools else "expected_MISSING"})
    for region, schools in observed.items():
        if region not in expected:
            rows.append({"region": region, "schools": int(schools), "status": "UNEXPECTED_category"})
    return pd.DataFrame(rows)


def retention_table(df: pd.DataFrame, column: str, min_school_size: int) -> pd.DataFrame:
    """Schools before filtering, eligible, and excluded under n >= min_school_size, per category."""
    d = df.copy()
    d[column] = d[column].fillna("Missing").astype(str)
    eligible = d["n_test_takers"] >= min_school_size
    table = pd.DataFrame({
        "total_schools_before_filtering": d.groupby(column).size(),
        "eligible_schools": eligible.groupby(d[column]).sum().astype(int),
    })
    table["excluded_schools"] = table["total_schools_before_filtering"] - table["eligible_schools"]
    table.loc["Total"] = table.sum()
    table["pct_eligible"] = table["eligible_schools"] / table["total_schools_before_filtering"] * 100
    table["pct_excluded"] = table["excluded_schools"] / table["total_schools_before_filtering"] * 100
    return table.rename_axis(column).reset_index()


# =============================================================================
# 10. STAGE B: GBM adjust=True vs adjust=False
# =============================================================================

def gbm_adjustment_sensitivity(data: AnalysisData, cfg: Settings, run_dir: Path) -> pd.DataFrame:
    tables = run_dir / "tables"
    runs: dict[bool, dict] = {}
    need_ward = any(MODEL_SPECS[m].algorithm == "ward" for m in cfg.candidate_models)
    for adjust in (True, False):
        replaced, diag = bayesian_multiplicative_zero_replacement(
            data.count_matrix, frac=cfg.gbm_frac, adjust=adjust
        )
        clr = clr_transform(replaced)
        runs[adjust] = {
            "diag": diag, "clr": clr,
            "tree": linkage(clr, method="ward", metric="euclidean") if need_ward else None,
        }

    # Uncapped posteriors are recorded for every zero component, so the adjust=True
    # diagnostics describe both settings' replacement mass.
    summary = summarise_replacement_diagnostics(runs[True]["diag"])
    for name, frame in summary.items():
        save_table(frame, tables / f"gbm_adjust_sensitivity_cap_summary_{name}.csv")

    zero_mask = data.count_matrix == 0
    rows = []
    for adjust, run in runs.items():
        for j, band in enumerate(BANDS):
            values = run["clr"][zero_mask[:, j], j]
            if values.size:
                rows.append({
                    "gbm_adjust": adjust, "band": band, "replaced_components": int(values.size),
                    "clr_min": values.min(), "clr_p05": np.quantile(values, 0.05),
                    "clr_median": np.median(values), "clr_p95": np.quantile(values, 0.95),
                    "clr_max": values.max(),
                })
        rows.append({
            "gbm_adjust": adjust, "band": "ALL_PARTS_ALL_SCHOOLS",
            "replaced_components": int(zero_mask.sum()),
            "clr_min": run["clr"].min(), "clr_max": run["clr"].max(),
        })
    save_table(pd.DataFrame(rows), tables / "gbm_adjust_sensitivity_clr_distribution.csv")

    has_zero = zero_mask.any(axis=1)
    rows = []
    for model_name in cfg.candidate_models:
        for k in cfg.candidate_ks:
            labels = {
                adjust: fit_partition(model_name, k, data.X_raw, run["clr"], cfg, run["tree"]).labels
                for adjust, run in runs.items()
            }
            a, b = labels[True], labels[False]
            rows.append({
                "model": model_name, "k": k,
                "ari_adjust_true_vs_false": adjusted_rand_score(a, b),
                "matched_agreement_all": matched_agreement(a, b),
                "n_zero_containing_schools": int(has_zero.sum()),
                "ari_zero_containing_schools": adjusted_rand_score(a[has_zero], b[has_zero]) if has_zero.sum() > 1 else np.nan,
                "n_zero_free_schools": int((~has_zero).sum()),
                "ari_zero_free_schools": adjusted_rand_score(a[~has_zero], b[~has_zero]) if (~has_zero).sum() > 1 else np.nan,
                "silhouette_clr_exact_adjust_true": exact_silhouette(runs[True]["clr"], a),
                "silhouette_clr_exact_adjust_false": exact_silhouette(runs[False]["clr"], b),
                "cluster_sizes_adjust_true": "|".join(map(str, pd.Series(a).value_counts().sort_values(ascending=False))),
                "cluster_sizes_adjust_false": "|".join(map(str, pd.Series(b).value_counts().sort_values(ascending=False))),
            })
    result = pd.DataFrame(rows)
    save_table(result, tables / "gbm_adjust_sensitivity_clustering.csv")
    return result


# =============================================================================
# 11. STAGE C: PRELIMINARY COMPARISON (development / holdout)
# =============================================================================

def run_preliminary_comparison(
    data: AnalysisData, cfg: Settings
) -> tuple[pd.DataFrame, dict[str, dict[int, np.ndarray]], np.ndarray, pd.DataFrame]:
    """Fit on a development split; evaluate on holdout with internal AND transfer metrics.

    GBM priors: development rows use leave-one-out priors from the development counts;
    holdout rows use the development counts as the prior reference, so holdout counts never
    influence their own replacement (no leakage).

    Returns (comparison table, development labels per model/k, development Ward tree,
    split table).
    """
    indices = np.arange(len(data.count_matrix))
    train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=cfg.random_state)
    X_raw_train, X_raw_test = data.X_raw[train_idx], data.X_raw[test_idx]
    counts_train, counts_test = data.count_matrix[train_idx], data.count_matrix[test_idx]

    P_train, _ = bayesian_multiplicative_zero_replacement(counts_train, frac=cfg.gbm_frac, adjust=cfg.gbm_adjust)
    P_test, _ = bayesian_multiplicative_zero_replacement(
        counts_test, reference_counts=counts_train, frac=cfg.gbm_frac, adjust=cfg.gbm_adjust
    )
    X_clr_train, X_clr_test = clr_transform(P_train), clr_transform(P_test)

    split = pd.DataFrame({
        "school_id": data.schools["school_id"].astype(str).to_numpy()[np.concatenate([train_idx, test_idx])],
        "role": ["development"] * len(train_idx) + ["holdout"] * len(test_idx),
    })
    print(f"\nUnsupervised development/holdout split: {len(train_idx):,} development, "
          f"{len(test_idx):,} holdout schools (random_state={cfg.random_state})")
    print("Ward holdout assignment = nearest development centroid (approximation; Ward has no predict).")
    ward_tree_train = linkage(X_clr_train, method="ward", metric="euclidean")

    labels_by_model: dict[str, dict[int, np.ndarray]] = {name: {} for name in MODEL_NAMES}
    rows = []
    for model_name in MODEL_NAMES:
        spec = MODEL_SPECS[model_name]
        print(f"\nTuning {model_name} ({spec.native_space_description})...")
        Xn_train = native_space(model_name, X_raw_train, X_clr_train)
        Xn_test = native_space(model_name, X_raw_test, X_clr_test)
        for k in cfg.k_values:
            if spec.algorithm == "kmeans":
                model = make_kmeans(k, cfg)
                train_labels = model.fit_predict(Xn_train)
                holdout_labels = model.predict(Xn_test)
                centroids_native = model.cluster_centers_
                method = f"KMeans.predict on {spec.native_space_description}"
            else:
                train_labels = cut_tree(ward_tree_train, n_clusters=[k]).ravel().astype(int)
                centroids_native = cluster_centroids(Xn_train, train_labels, k)
                holdout_labels = assign_to_nearest_centroid(Xn_test, centroids_native)
                method = "APPROXIMATE nearest-development-centroid assignment (Ward has no predict)"
            centroids_clr = cluster_centroids(X_clr_train, train_labels, k)

            labels_by_model[model_name][k] = train_labels
            dev = partition_metrics(Xn_train, X_clr_train, train_labels, spec.native_is_clr, cfg)
            hold = partition_metrics(Xn_test, X_clr_test, holdout_labels, spec.native_is_clr, cfg)

            n_hold = len(holdout_labels)
            t_native = transfer_wss(Xn_test, holdout_labels, centroids_native)
            t_clr = transfer_wss(X_clr_test, holdout_labels, centroids_clr)
            rows.append({
                "model": model_name, "k": k,
                "native_space": spec.native_space_description,
                **{f"development_{key}": v for key, v in dev.items()},
                **{f"holdout_{key}": v for key, v in hold.items()},
                "holdout_wss_transfer_native": t_native,
                "holdout_wss_transfer_clr": t_clr,
                "holdout_wss_transfer_native_per_school": t_native / n_hold,
                "holdout_wss_transfer_clr_per_school": t_clr / n_hold,
                "holdout_assignment_method": method,
            })
            print(f"  k={k}: silhouette (native/CLR) dev={dev['silhouette_native']:.4f}/{dev['silhouette_clr']:.4f} "
                  f"holdout={hold['silhouette_native']:.4f}/{hold['silhouette_clr']:.4f}")

    return pd.DataFrame(rows), labels_by_model, ward_tree_train, split


def compare_partitions(labels_by_model: dict[str, dict[int, np.ndarray]], ks) -> pd.DataFrame:
    pairs = [("baseline_kmeans_at_grade", "kmeans_clr"),
             ("baseline_kmeans_at_grade", "ward_clr"),
             ("kmeans_clr", "ward_clr")]
    rows = []
    for k in ks:
        for a, b in pairs:
            rows.append({
                "k": k, "model_a": a, "model_b": b,
                "ari_development_set": adjusted_rand_score(labels_by_model[a][k], labels_by_model[b][k]),
            })
    return pd.DataFrame(rows)


def plot_model_comparison(comparison: pd.DataFrame, ks, run_dir: Path) -> None:
    specs = [
        ("development_silhouette_native", "Development silhouette (each model's native space)"),
        ("development_silhouette_clr", "Development silhouette (common CLR space)"),
        ("holdout_silhouette_native", "Holdout silhouette (each model's native space)"),
        ("holdout_silhouette_clr", "Holdout silhouette (common CLR space)"),
        ("development_wss_internal_clr_per_school", "Development internal WSS per school (CLR space)"),
        ("holdout_wss_internal_clr_per_school", "Holdout INTERNAL WSS per school (CLR space)"),
        ("holdout_wss_transfer_clr_per_school", "Holdout TRANSFER WSS per school (CLR, development centroids)"),
    ]
    for column, title in specs:
        plt.figure(figsize=(10, 6))
        for model_name, group in comparison.groupby("model"):
            plt.plot(group["k"], group[column], marker="o", label=model_name)
        plt.xlabel("Number of clusters (k)")
        plt.ylabel(title)
        plt.title(title)
        plt.xticks(list(ks))
        plt.grid(alpha=0.3)
        plt.legend()
        save_plot(run_dir / "figures" / f"{column}.png")


def save_ward_dendrogram(ward_tree: np.ndarray, path: Path, title: str) -> None:
    plt.figure(figsize=(15, 7))
    dendrogram(ward_tree, truncate_mode="lastp", p=30, show_leaf_counts=True)
    plt.title(title)
    plt.xlabel("Merged groups (leaf counts shown)")
    plt.ylabel("Ward linkage distance")
    save_plot(path)


# =============================================================================
# 12. STABILITY AND SENSITIVITY
# =============================================================================

def kmeans_single_init_sensitivity(
    X_native: np.ndarray, reference_labels: np.ndarray, k: int,
    primary_inertia: float, cfg: Settings,
) -> pd.DataFrame:
    """K-Means refits with n_init=1 and different seeds.

    This deliberately tests sensitivity to a SINGLE random initialization. Each refit is
    NOT equivalent to the primary fit, which keeps the best of cfg.n_init initializations.
    """
    rows = []
    for seed in cfg.single_init_seeds:
        model = make_kmeans(k, cfg, n_init=1, random_state=seed)
        labels = model.fit_predict(X_native)
        rows.append({
            "seed": seed, "n_init": 1, "k": k,
            "ari_vs_primary_fit": adjusted_rand_score(reference_labels, labels),
            "inertia_native": float(model.inertia_),
            "primary_fit_inertia_native": primary_inertia,
            "inertia_ratio_to_primary": float(model.inertia_) / primary_inertia,
        })
    return pd.DataFrame(rows)


def resampling_stability(
    data: AnalysisData, references: dict[tuple[str, int], np.ndarray], cfg: Settings
) -> pd.DataFrame:
    """Repeated subsampling stability for every (model, k) in ``references``.

    Each repeat draws one subsample (shared by all models), re-estimates the GBM prior
    inside the subsample, and compares the subsample partition with the full-data partition
    on the same schools.
    """
    rng = np.random.default_rng(cfg.random_state)
    n = len(data.count_matrix)
    sample_n = int(round(n * cfg.resampling_fraction))
    need_ward = any(MODEL_SPECS[m].algorithm == "ward" for m, _ in references)
    rows = []
    for repeat in range(cfg.resampling_repeats):
        idx = np.sort(rng.choice(n, size=sample_n, replace=False))
        replaced, _ = bayesian_multiplicative_zero_replacement(
            data.count_matrix[idx], frac=cfg.gbm_frac, adjust=cfg.gbm_adjust
        )
        sub_clr = clr_transform(replaced)
        tree = linkage(sub_clr, method="ward", metric="euclidean") if need_ward else None
        for (model_name, k), reference in references.items():
            fit = fit_partition(model_name, k, data.X_raw[idx], sub_clr, cfg, tree)
            rows.append({
                "model": model_name, "k": k, "repeat": repeat + 1,
                "sampled_school_count": sample_n,
                "resampling_fraction": cfg.resampling_fraction,
                "ari_vs_full_partition_on_same_schools": adjusted_rand_score(reference[idx], fit.labels),
            })
    return pd.DataFrame(rows)


def threshold_sensitivity(
    df_full: pd.DataFrame, primary: AnalysisData, primary_labels: np.ndarray,
    model_name: str, k: int, cfg: Settings,
) -> pd.DataFrame:
    """Re-run the selected model at the alternative threshold; compare on shared schools."""
    alt = prepare_analysis_data(df_full, cfg.alternative_min_school_size, cfg.gbm_frac, cfg.gbm_adjust)
    if len(alt.schools) <= k:
        raise ValueError("Too few schools under the alternative threshold for this k.")
    alt_labels = fit_partition(model_name, k, alt.X_raw, alt.X_clr, cfg).labels
    p = pd.Series(primary_labels, index=primary.schools["school_id"].astype(str))
    a = pd.Series(alt_labels, index=alt.schools["school_id"].astype(str))
    common = p.index.intersection(a.index)
    return pd.DataFrame([{
        "selected_model": model_name, "selected_k": k,
        "primary_threshold": cfg.min_school_size,
        "alternative_threshold": cfg.alternative_min_school_size,
        "primary_school_count": len(primary.schools),
        "alternative_school_count": len(alt.schools),
        "shared_school_count": len(common),
        "ari_on_shared_schools": adjusted_rand_score(p.loc[common], a.loc[common]),
    }])


# =============================================================================
# 13. STAGE D: CANDIDATE EVALUATION
# =============================================================================

def cluster_diagnostics(X_clr: np.ndarray, labels: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Exact silhouette and separation diagnostics in common CLR space.

    Returns (per-cluster table, centroid-distance matrix, overall summary dict).
    """
    ids = np.unique(labels)
    if len(ids) < 2:
        raise ValueError("At least two clusters are required for cluster diagnostics.")
    n = len(labels)
    sil = silhouette_samples(X_clr, labels, metric="euclidean")
    centroids = np.vstack([X_clr[labels == c].mean(axis=0) for c in ids])
    dmat = cdist(centroids, centroids)

    rows = []
    for i, c in enumerate(ids):
        points = X_clr[labels == c]
        dist = np.linalg.norm(points - centroids[i], axis=1)
        others = np.delete(np.arange(len(ids)), i)
        j = others[np.argmin(dmat[i, others])]
        radius = float(dist.mean())
        rows.append({
            "cluster": int(c),
            "school_count": int(len(points)),
            "school_pct": float(len(points) / n * 100),
            "mean_silhouette": float(sil[labels == c].mean()),
            "pct_negative_silhouette": float((sil[labels == c] < 0).mean() * 100),
            "wss_clr": float((dist ** 2).sum()),
            "mean_distance_to_centroid_clr": radius,
            "nearest_centroid_cluster": int(ids[j]),
            "nearest_centroid_distance_clr": float(dmat[i, j]),
            "nearest_distance_over_mean_radius": float(dmat[i, j] / radius),
        })
    per_cluster = pd.DataFrame(rows)
    matrix = pd.DataFrame(dmat, index=ids, columns=ids)
    matrix.index.name = "cluster"
    upper = dmat[np.triu_indices(len(ids), 1)]
    overall = {
        "silhouette_clr_exact": float(sil.mean()),
        "pct_negative_silhouette_overall": float((sil < 0).mean() * 100),
        "wss_clr_total": float(per_cluster["wss_clr"].sum()),
        "smallest_cluster_n": int(per_cluster["school_count"].min()),
        "smallest_cluster_pct": float(per_cluster["school_pct"].min()),
        "largest_cluster_n": int(per_cluster["school_count"].max()),
        "largest_cluster_pct": float(per_cluster["school_pct"].max()),
        "min_pairwise_centroid_distance_clr": float(upper.min()),
        "max_pairwise_centroid_distance_clr": float(upper.max()),
        "lowest_cluster_mean_silhouette": float(per_cluster["mean_silhouette"].min()),
        "min_nearest_distance_over_mean_radius": float(per_cluster["nearest_distance_over_mean_radius"].min()),
    }
    return per_cluster, matrix, overall


def pairwise_profile_differences(mean_profile: pd.DataFrame, dmat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ids = list(mean_profile.index)
    for ia, a in enumerate(ids):
        for b in ids[ia + 1:]:
            diff = (mean_profile.loc[a] - mean_profile.loc[b]).abs()
            rows.append({
                "cluster_a": a, "cluster_b": b,
                "max_abs_band_difference_pp": float(diff.max()),
                "band_with_max_difference": diff.idxmax(),
                "centroid_distance_clr": float(dmat.loc[a, b]),
            })
    return pd.DataFrame(rows)


def nesting_tables(
    coarse: np.ndarray, fine: np.ndarray, coarse_k: int, fine_k: int
) -> dict[str, pd.DataFrame]:
    """How a finer partition relates to a coarser one (descriptive; not proof of redundancy)."""
    ct = pd.crosstab(
        pd.Series(coarse, name=f"k{coarse_k}_cluster"), pd.Series(fine, name=f"k{fine_k}_cluster")
    )
    row_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    parent_rows = []
    for fine_cluster in ct.columns:
        column = ct[fine_cluster]
        parent = column.idxmax()
        parent_rows.append({
            f"k{fine_k}_cluster": int(fine_cluster),
            f"k{fine_k}_cluster_school_count": int(column.sum()),
            f"most_common_k{coarse_k}_parent_cluster": int(parent),
            "schools_in_modal_parent": int(column.max()),
            f"pct_of_k{fine_k}_cluster_in_modal_parent": float(column.max() / column.sum() * 100),
            f"pct_of_k{coarse_k}_parent_in_this_k{fine_k}_cluster": float(column[parent] / ct.loc[parent].sum() * 100),
        })
    parent = pd.DataFrame(parent_rows)
    share_col = f"pct_of_k{fine_k}_cluster_in_modal_parent"
    count_col = f"k{fine_k}_cluster_school_count"
    agreement = pd.DataFrame([{
        "coarse_k": coarse_k, "fine_k": fine_k,
        "ari_between_partitions": adjusted_rand_score(coarse, fine),
        "school_weighted_mean_pct_in_modal_parent": float(
            (parent[share_col] * parent[count_col]).sum() / parent[count_col].sum()
        ),
        "min_pct_in_modal_parent": float(parent[share_col].min()),
    }])
    return {"counts": ct, "row_pct": row_pct, "parent_summary": parent, "agreement": agreement}


def evaluate_candidate_partition(
    model_name: str, k: int, fits: dict[tuple[str, int], PartitionFit],
    resampling: pd.DataFrame | None, data: AnalysisData, cfg: Settings, kdir: Path,
) -> tuple[dict, np.ndarray]:
    """Write all diagnostics for one (model, k); return (summary row, presented labels)."""
    fit = fits[(model_name, k)]
    labels, mapping = relabel_by_at_grade(fit.labels, data.X_raw[:, AT_GRADE_IDX])
    save_table(mapping, kdir / "label_mapping.csv")

    per_cluster, dmat, overall = cluster_diagnostics(data.X_clr, labels)
    save_table(per_cluster, kdir / "per_cluster_diagnostics.csv")
    save_table(dmat, kdir / "centroid_distances_clr.csv", index=True, index_label="cluster")

    profiles = compute_profiles(data.counts_df, data.n_test_takers, labels)
    write_profile_tables(profiles, kdir)
    save_table(pairwise_profile_differences(profiles["mean"], dmat), kdir / "pairwise_profile_differences.csv")
    save_table(pd.DataFrame({
        "school_id": data.schools["school_id"].astype(str).to_numpy(),
        "cluster_presented": labels, "cluster_original": fit.labels,
    }), kdir / "school_assignments.csv")

    row = {"model": model_name, "k": k,
           "native_space": MODEL_SPECS[model_name].native_space_description, **overall}
    for other in MODEL_NAMES:
        if other != model_name:
            row[f"matched_k_ari_vs_{other}"] = adjusted_rand_score(fit.labels, fits[(other, k)].labels)

    if cfg.run_single_init_sensitivity and MODEL_SPECS[model_name].algorithm == "kmeans":
        single = kmeans_single_init_sensitivity(
            native_space(model_name, data.X_raw, data.X_clr), fit.labels, k, fit.inertia_native, cfg
        )
        save_table(single, kdir / "kmeans_single_init_sensitivity.csv")
        row.update(summarise_ari(single["ari_vs_primary_fit"], "single_init_ari"))
    if resampling is not None:
        subset = resampling[(resampling["model"] == model_name) & (resampling["k"] == k)]
        save_table(subset, kdir / "resampling_stability.csv")
        row.update(summarise_ari(subset["ari_vs_full_partition_on_same_schools"], "resampling_ari"))
    return row, labels


def candidate_evaluation(data: AnalysisData, cfg: Settings, run_dir: Path) -> dict[tuple[str, int], np.ndarray]:
    """Stage D: independent evaluation of every candidate model at every candidate k."""
    root = run_dir / "candidate_k_evaluation"
    ks = sorted(cfg.candidate_ks)
    print(f"\nCandidate evaluation: models={list(cfg.candidate_models)}, k={ks}")

    ward_tree = linkage(data.X_clr, method="ward", metric="euclidean")
    fits = {
        (m, k): fit_partition(m, k, data.X_raw, data.X_clr, cfg, ward_tree)
        for m in MODEL_NAMES for k in ks
    }

    resampling = None
    if cfg.run_resampling_stability:
        references = {(m, k): fits[(m, k)].labels for m in cfg.candidate_models for k in ks}
        resampling = resampling_stability(data, references, cfg)

    presented: dict[tuple[str, int], np.ndarray] = {}
    all_rows = []
    for model_name in cfg.candidate_models:
        mdir = root / model_name
        rows = []
        for k in ks:
            row, labels = evaluate_candidate_partition(
                model_name, k, fits, resampling, data, cfg, mdir / f"k{k}"
            )
            rows.append(row)
            presented[(model_name, k)] = labels
        save_table(pd.DataFrame(rows), mdir / "summary.csv")
        all_rows.extend(rows)

        nesting_rows = []
        for ia, ka in enumerate(ks):
            for kb in ks[ia + 1:]:
                tables = nesting_tables(presented[(model_name, ka)], presented[(model_name, kb)], ka, kb)
                ndir = mdir / f"nesting_k{ka}_vs_k{kb}"
                save_table(tables["counts"], ndir / "contingency_counts.csv", index=True,
                           index_label=f"k{ka}_cluster")
                save_table(tables["row_pct"], ndir / "contingency_row_pct.csv", index=True,
                           index_label=f"k{ka}_cluster")
                save_table(tables["parent_summary"], ndir / "parent_summary.csv")
                save_table(tables["agreement"], ndir / "partition_agreement.csv")
                nesting_rows.append(tables["agreement"])
                plt.figure(figsize=(7, 4.5))
                plt.imshow(tables["row_pct"].to_numpy(), aspect="auto")
                plt.colorbar(label=f"% of k={ka} cluster")
                plt.xticks(range(tables["row_pct"].shape[1]), tables["row_pct"].columns)
                plt.yticks(range(tables["row_pct"].shape[0]), tables["row_pct"].index)
                plt.xlabel(f"k={kb} cluster")
                plt.ylabel(f"k={ka} cluster")
                plt.title(f"{model_name}: how k={ka} clusters divide into k={kb}")
                save_plot(ndir / "contingency_heatmap.png")
        if nesting_rows:
            save_table(pd.concat(nesting_rows, ignore_index=True), mdir / "nesting_summary.csv")

        fig, axes = plt.subplots(1, len(ks), figsize=(6 * len(ks), 5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, k in zip(axes, ks):
            profile = compute_profiles(data.counts_df, data.n_test_takers, presented[(model_name, k)])["mean"]
            profile.columns = [BAND_LABELS[b] for b in profile.columns]
            profile.T.plot(kind="bar", ax=ax)
            ax.set_title(f"{model_name}, k = {k}")
            ax.set_xlabel("Proficiency band")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(title="Cluster")
        axes[0].set_ylabel("Mean school-level share (%)")
        save_plot(mdir / "profiles_by_k.png")

    combined = pd.DataFrame(all_rows)
    save_table(combined, root / "combined_summary.csv")
    print(combined[["model", "k", "silhouette_clr_exact", "smallest_cluster_pct",
                    "min_pairwise_centroid_distance_clr"]].round(4).to_string(index=False))
    return presented


# =============================================================================
# 14. STAGE E: FINAL CHARACTERIZATION (4.6 - 4.8)
# =============================================================================

def block_validity(counts_raw: pd.DataFrame, totals_raw: pd.Series) -> pd.DataFrame:
    """Row-level validity flags for one assessment block."""
    counts = counts_raw.apply(pd.to_numeric, errors="coerce")
    totals = pd.to_numeric(totals_raw, errors="coerce")
    arr = counts.to_numpy(dtype=float)
    missing_counts = counts.isna().any(axis=1).to_numpy()
    with np.errstate(invalid="ignore"):
        negative = (arr < 0).any(axis=1)
        noninteger = ~np.isclose(arr, np.round(arr), atol=1e-8, rtol=0).all(axis=1)
    invalid_counts = missing_counts | negative | noninteger
    missing_total = totals.isna().to_numpy()
    zero_total = (totals == 0).to_numpy()
    negative_total = (totals < 0).to_numpy()
    sum_mismatch = (~invalid_counts) & (~missing_total) & (counts.sum(axis=1).to_numpy() != totals.to_numpy())
    valid = (~invalid_counts) & (~missing_total) & (~zero_total) & (~negative_total) & (~sum_mismatch)
    return pd.DataFrame({
        "invalid_count_values": invalid_counts, "missing_total": missing_total,
        "zero_total": zero_total, "negative_total": negative_total,
        "count_sum_mismatch": sum_mismatch, "valid": valid,
    }, index=counts_raw.index)


def characterize_blocks(analysis_df: pd.DataFrame, cfg: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """4.7: cluster x block profiles and denominator diagnostics.

    Primary analysis = any positive, internally consistent block denominator. Thresholds 5
    and 10 are descriptive sensitivity analyses. The school-wide n >= 12 rule is NOT
    applied to blocks.
    """
    clusters = sorted(analysis_df["cluster"].unique())
    profile_rows, diag_rows = [], []

    for block_name, (prefix, total_col) in ASSESSMENT_BLOCKS.items():
        count_cols = [f"{prefix}_{band}" for band in BANDS]
        flags = block_validity(analysis_df[count_cols], analysis_df[total_col])
        counts = analysis_df[count_cols].apply(pd.to_numeric, errors="coerce")
        totals = pd.to_numeric(analysis_df[total_col], errors="coerce")

        scopes = [("All", pd.Series(True, index=analysis_df.index))] + [
            (c, analysis_df["cluster"] == c) for c in clusters
        ]
        for scope, in_scope in scopes:
            v = flags["valid"] & in_scope
            t = totals[v]
            q = t.quantile([0.10, 0.25, 0.5, 0.75, 0.90]) if len(t) else pd.Series(dtype=float)
            row = {
                "assessment_block": block_name, "cluster": scope,
                "schools_in_scope": int(in_scope.sum()),
                "invalid_count_values": int((flags["invalid_count_values"] & in_scope).sum()),
                "missing_total": int((flags["missing_total"] & in_scope).sum()),
                "zero_total": int((flags["zero_total"] & in_scope).sum()),
                "negative_total": int((flags["negative_total"] & in_scope).sum()),
                "count_sum_mismatch": int((flags["count_sum_mismatch"] & in_scope).sum()),
                "valid_schools": int(v.sum()),
                "valid_pct_of_scope": float(v.sum() / max(int(in_scope.sum()), 1) * 100),
                "denominator_min": float(t.min()) if len(t) else np.nan,
                "denominator_p10": float(q.get(0.10, np.nan)),
                "denominator_p25": float(q.get(0.25, np.nan)),
                "denominator_median": float(q.get(0.5, np.nan)),
                "denominator_p75": float(q.get(0.75, np.nan)),
                "denominator_p90": float(q.get(0.90, np.nan)),
                "denominator_max": float(t.max()) if len(t) else np.nan,
            }
            for cut in cfg.block_report_cuts:
                row[f"pct_valid_with_denominator_lt_{cut}"] = float((t < cut).mean() * 100) if len(t) else np.nan
            diag_rows.append(row)

        for threshold in cfg.block_min_denominators:
            valid = flags["valid"] & totals.ge(threshold)
            for c in clusters:
                m = valid & (analysis_df["cluster"] == c)
                n = int(m.sum())
                row = {
                    "assessment_block": block_name, "min_block_n": threshold,
                    "analysis_role": "primary" if threshold == 1 else "sensitivity",
                    "cluster": c, "valid_school_n": n,
                    "pooled_student_n": int(totals[m].sum()) if n else 0,
                }
                if n:
                    pct = counts.loc[m].div(totals[m], axis=0) * 100.0
                    pooled = counts.loc[m].sum() / totals[m].sum() * 100.0
                    for b, col in zip(BANDS, count_cols):
                        row[f"school_mean_pct_{b}"] = float(pct[col].mean())
                        row[f"school_median_pct_{b}"] = float(pct[col].median())
                        row[f"SUPPLEMENTARY_pooled_pct_{b}"] = float(pooled[col])
                else:
                    for b in BANDS:
                        row[f"school_mean_pct_{b}"] = np.nan
                        row[f"school_median_pct_{b}"] = np.nan
                        row[f"SUPPLEMENTARY_pooled_pct_{b}"] = np.nan
                profile_rows.append(row)
    return pd.DataFrame(profile_rows), pd.DataFrame(diag_rows)


def regional_tables(
    df_full: pd.DataFrame, analysis_df: pd.DataFrame, column: str, out_dir: Path, cfg: Settings
) -> None:
    """4.8: counts, composition within cluster, cluster mix within category, retention."""
    d = analysis_df.copy()
    d[column] = d[column].fillna("Missing").astype(str)
    counts = pd.crosstab(d["cluster"], d[column])
    counts.index = [f"Cluster {c}" for c in counts.index]
    counts.index.name = "cluster"
    counts.columns.name = None

    with_margins = counts.copy()
    with_margins["Total"] = with_margins.sum(axis=1)
    with_margins.loc["Total"] = with_margins.sum()
    save_table(with_margins, out_dir / f"cluster_by_{column}_counts.csv", index=True, index_label="cluster")

    within_cluster = counts.div(counts.sum(axis=1), axis=0) * 100
    save_table(within_cluster, out_dir / f"cluster_by_{column}_pct_{column}_within_cluster.csv",
               index=True, index_label="cluster")
    within_category = counts.div(counts.sum(axis=0), axis=1) * 100
    save_table(within_category, out_dir / f"cluster_by_{column}_pct_cluster_within_{column}.csv",
               index=True, index_label="cluster")
    save_table(retention_table(df_full, column, cfg.min_school_size),
               out_dir / f"{column}_retention_under_min_school_size.csv")

    if column == "region":
        save_table(validate_regions(analysis_df, cfg.expected_regions),
                   out_dir / "region_validation_eligible_schools.csv")

    if counts.shape[1] <= 12:
        ax = within_category.T.plot(kind="bar", stacked=True, figsize=(10, 6))
        ax.set_ylabel(f"% of eligible schools in the {column}")
        ax.set_xlabel(column.capitalize())
        ax.set_title(f"Cluster composition within each {column} (descriptive; not causal)")
        ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=25)
        save_plot(out_dir / f"cluster_mix_within_{column}.png")


def final_characterization(
    df_full: pd.DataFrame, data: AnalysisData, raw_labels: np.ndarray,
    model_name: str, k: int, cfg: Settings, out_dir: Path,
) -> np.ndarray:
    labels, mapping = relabel_by_at_grade(raw_labels, data.X_raw[:, AT_GRADE_IDX])
    save_table(mapping, out_dir / "cluster_label_mapping.csv")
    (out_dir / "INTERPRETATION_NOTES.txt").write_text(INTERPRETATION_NOTE, encoding="utf-8")

    analysis_df = data.schools.copy()
    analysis_df["cluster"] = labels

    # 4.6 A: school-level (primary) and B: pooled (supplementary), from validated counts.
    profiles = compute_profiles(data.counts_df, data.n_test_takers, labels)
    write_profile_tables(profiles, out_dir)

    plot_df = profiles["mean"].copy()
    plot_df.columns = [BAND_LABELS[b] for b in plot_df.columns]
    ax = plot_df.T.plot(kind="bar", figsize=(12, 6))
    ax.set_title(f"School-wide proficiency profiles (unweighted school means): {model_name}, k={k}")
    ax.set_xlabel("Proficiency band")
    ax.set_ylabel("Mean school-level share (%)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Cluster")
    save_plot(out_dir / "schoolwide_cluster_profiles.png")

    # 4.7
    block_profiles, block_diag = characterize_blocks(analysis_df, cfg)
    primary = block_profiles[block_profiles["analysis_role"] == "primary"]
    sensitivity = block_profiles[block_profiles["analysis_role"] == "sensitivity"]
    save_table(primary, out_dir / "grade_language_profiles_primary_any_positive_denominator.csv")
    save_table(sensitivity, out_dir / "grade_language_profiles_denominator_sensitivity.csv")
    save_table(block_diag, out_dir / "grade_language_block_denominator_diagnostics.csv")

    if not primary.empty:
        heat = primary.copy()
        heat["row_label"] = heat["assessment_block"] + " | Cluster " + heat["cluster"].astype(str)
        matrix = heat.set_index("row_label")[[f"school_mean_pct_{b}" for b in BANDS]]
        plt.figure(figsize=(11, max(6, 0.35 * len(matrix))))
        image = plt.imshow(matrix.to_numpy(dtype=float), aspect="auto")
        plt.colorbar(image, label="Mean school-level share (%)")
        plt.xticks(range(len(BANDS)), [BAND_LABELS[b] for b in BANDS], rotation=25, ha="right")
        plt.yticks(range(len(matrix)), matrix.index)
        plt.title("Grade/language profiles by cluster (unweighted school means)")
        save_plot(out_dir / "grade_language_profiles_heatmap.png")

    # 4.8
    for column in cfg.descriptor_columns:
        if column in analysis_df.columns:
            regional_tables(df_full, analysis_df, column, out_dir, cfg)

    assignments = analysis_df[[c for c in ["school_id", "region", "division", "language", "n_test_takers"]
                               if c in analysis_df.columns]].copy()
    assignments["cluster_presented"] = labels
    assignments["cluster_original"] = raw_labels
    save_table(assignments, out_dir / "cluster_assignments.csv")

    print("\nMean school-level composition (%), bands x clusters:")
    print(bands_by_cluster(profiles["mean"]).round(2).to_string())
    print("\nCluster sizes:")
    print(profiles["sizes"].round(2).to_string(index=False))
    return labels


# =============================================================================
# 15. RUN RECORD (configuration saved BEFORE any early return)
# =============================================================================

def write_run_record(run_dir: Path, record: dict) -> None:
    (run_dir / "analysis_configuration.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )


def build_run_record(
    cfg: Settings, run_dir: Path, project_root: Path, identity: dict, n_rows: int,
    n_eligible: int | None, status: str, stages_completed: list[str], started: str,
    region_validation: pd.DataFrame | None = None, error: str | None = None,
) -> dict:
    return {
        "status": status,
        "stages_completed": list(stages_completed),
        "error": error,
        "started_utc": started,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "command_line": sys.argv,
        "run_directory": str(run_dir),
        "project_root": str(project_root),
        "dataset": identity,
        "dataset_row_count": n_rows,
        "eligible_school_count": n_eligible,
        "primary_min_school_size": cfg.min_school_size,
        "alternative_min_school_size": cfg.alternative_min_school_size,
        "gbm": {
            "method": "GBM Bayesian-multiplicative replacement for count zeros "
                      "(zCompositions::cmultRepl, method='GBM')",
            "frac": cfg.gbm_frac, "adjust": cfg.gbm_adjust,
            "z_warning_reporting_threshold": cfg.gbm_z_warning,
            "prior": "leave-one-school-out pooled proportions in-sample; development schools as the "
                     "reference for holdout schools",
        },
        "baseline_definition": "K-Means on the single At Grade Level proportion",
        "development_holdout_split": {
            "development_fraction": 0.80, "holdout_fraction": 0.20,
            "purpose": "unsupervised transferability diagnostic, not supervised validation",
            "ward_holdout_assignment": "nearest development-cluster centroid (approximation)",
        },
        "random_seed": cfg.random_state,
        "k_values": list(cfg.k_values),
        "candidate_models": list(cfg.candidate_models),
        "candidate_ks": list(cfg.candidate_ks),
        "kmeans": {"n_init": cfg.n_init, "max_iter": cfg.max_iter,
                   "single_init_sensitivity_n_init": 1, "single_init_seeds": list(cfg.single_init_seeds)},
        "silhouette": {"preliminary_sample_size": cfg.silhouette_sample_size,
                       "candidate_and_final": "exact"},
        "resampling": {"enabled": cfg.run_resampling_stability, "repeats": cfg.resampling_repeats,
                       "fraction": cfg.resampling_fraction},
        "block_min_denominators": list(cfg.block_min_denominators),
        "expected_regions": list(cfg.expected_regions),
        "region_validation": None if region_validation is None else region_validation.to_dict("records"),
        "selected_model": cfg.selected_model,
        "selected_k": cfg.selected_k,
        "software": {
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }


# =============================================================================
# 16. MAIN
# =============================================================================

def main(cfg: Settings | None = None) -> Path:
    """Run the staged pipeline and return the run directory."""
    cfg = cfg or build_settings()
    validate_settings(cfg)

    project_root, data_path = resolve_data_path(cfg.data_path)
    output_root = cfg.output_root or (project_root / "outputs")
    run_dir = create_run_directory(output_root, cfg.gbm_adjust)
    tables = run_dir / "tables"
    started = datetime.now(timezone.utc).isoformat()
    print(f"Run directory: {run_dir}")
    print(f"Python {platform.python_version()} / pandas {pd.__version__} / NumPy {np.__version__} / "
          f"SciPy {scipy.__version__} / scikit-learn {sklearn.__version__} / matplotlib {matplotlib.__version__}")
    print(f"GBM settings: adjust={cfg.gbm_adjust}, frac={cfg.gbm_frac}")

    identity = file_identity(data_path)
    stages: list[str] = []
    n_rows, n_eligible, region_validation = 0, None, None

    def record(status: str, error: str | None = None) -> None:
        write_run_record(run_dir, build_run_record(
            cfg, run_dir, project_root, identity, n_rows, n_eligible, status, stages, started,
            region_validation, error,
        ))

    try:
        print(f"\nLoading {data_path}")
        df = pd.read_csv(data_path, encoding="utf-8-sig")
        n_rows = len(df)

        required = ["school_id", "region", "division", "language", "n_test_takers",
                    *SCHOOL_PERCENT_COLUMNS, *SCHOOL_TOTAL_COLUMNS]
        for prefix, total_col in ASSESSMENT_BLOCKS.values():
            required.append(total_col)
            required.extend(f"{prefix}_{band}" for band in BANDS)
        require_columns(df, required)
        if df["school_id"].isna().any():
            raise ValueError("school_id contains missing values.")
        if df["school_id"].duplicated().any():
            raise ValueError("school_id contains duplicates.")
        df["n_test_takers"] = pd.to_numeric(df["n_test_takers"], errors="coerce")
        if df["n_test_takers"].isna().any() or (df["n_test_takers"] <= 0).any():
            raise ValueError("n_test_takers must be positive and numeric.")

        # ---- Stage A
        print(f"Dataset shape: {df.shape}\n\nStage A: data quality and GBM diagnostics")
        quality = data_quality_checks(df)
        save_table(quality, tables / "data_quality_checks.csv")
        print(quality.to_string(index=False))

        region_validation = validate_regions(df, cfg.expected_regions)
        save_table(region_validation, tables / "region_validation_all_schools.csv")
        flagged = region_validation[region_validation["status"] != "expected_present"]
        if not flagged.empty:
            warnings.warn("Region validation found problems:\n" + flagged.to_string(index=False))
        else:
            print("Region validation: all expected regions present, none unexpected.")

        for column in cfg.descriptor_columns:
            if column in df.columns:
                save_table(retention_table(df, column, cfg.min_school_size),
                           tables / f"{column}_retention_under_min_school_size.csv")
        print(f"\nRetention by region under n >= {cfg.min_school_size}:")
        print(retention_table(df, "region", cfg.min_school_size).round(2).to_string(index=False))

        data = prepare_analysis_data(df, cfg.min_school_size, cfg.gbm_frac, cfg.gbm_adjust)
        n_eligible = len(data.schools)
        if n_eligible <= max(cfg.k_values):
            raise ValueError("Too few schools remain for the requested k range.")
        print(f"\nEligible sample: {n_eligible:,} schools; excluded: {n_rows - n_eligible:,}")

        print("Zero-valued school-wide band counts (eligible sample):")
        print((data.counts_df == 0).sum().to_string())

        z_dist, z_summary = zero_proportion_diagnostic(data.count_matrix, cfg.gbm_z_warning)
        save_table(z_dist, tables / "gbm_zero_proportion_distribution.csv")
        save_table(z_summary, tables / "gbm_zero_proportion_summary.csv")
        print("\nZero-proportion diagnostic (reported only):")
        print(z_summary.to_string(index=False))

        save_table(data.gbm_diagnostics, tables / "gbm_zero_replacement_component_diagnostics.csv")
        cap = summarise_replacement_diagnostics(data.gbm_diagnostics)
        for name, frame in cap.items():
            save_table(frame, tables / f"gbm_cap_summary_{name}.csv")
        if not data.gbm_diagnostics.empty:
            print(cap["overall"].round(3).to_string(index=False))
        print("Max |CLR row sum| (should be ~0):", float(np.abs(data.X_clr.sum(axis=1)).max()))
        stages.append("A")

        # Save the configuration NOW, before any later stage or early return.
        record("running")

        # ---- Stage B
        if cfg.run_gbm_adjust_sensitivity:
            print("\nStage B: GBM adjust=True vs adjust=False")
            print(gbm_adjustment_sensitivity(data, cfg, run_dir).round(4).to_string(index=False))
            stages.append("B")

        # ---- Stage C
        print("\nStage C: preliminary comparison")
        comparison, dev_labels, ward_tree_dev, split = run_preliminary_comparison(data, cfg)
        save_table(comparison, tables / "model_comparison.csv")
        save_table(split, tables / "development_holdout_split.csv")
        ari_table = compare_partitions(dev_labels, cfg.k_values)
        save_table(ari_table, tables / "matched_k_ari_development.csv")
        print("\nMatched-k ARI (development set only):")
        print(ari_table.round(4).to_string(index=False))
        plot_model_comparison(comparison, cfg.k_values, run_dir)
        save_ward_dendrogram(ward_tree_dev, run_dir / "figures" / "ward_dendrogram_development.png",
                             "Truncated Ward dendrogram (development schools)")
        stages.append("C")
        record("running")

        # ---- Stage D
        if cfg.run_candidate_evaluation:
            print("\nStage D: candidate evaluation")
            candidate_evaluation(data, cfg, run_dir)
            stages.append("D")

        # ---- Stage E (only on an explicit researcher decision)
        if cfg.selected_k is None or cfg.selected_model is None:
            record("completed_preliminary")
            print("\nPRELIMINARY STAGES COMPLETE. No final model or k has been selected.")
            print(f"Review tables in {tables} and {run_dir / 'candidate_k_evaluation'}.")
            print("To run Stage E, set SELECTED_K and SELECTED_MODEL explicitly and rerun.")
            return run_dir

        print(f"\nStage E: final characterization ({cfg.selected_model}, k={cfg.selected_k})")
        final_dir = run_dir / "final"
        final_dir.mkdir()
        ward_tree_full = linkage(data.X_clr, method="ward", metric="euclidean")
        full_fits = {m: fit_partition(m, cfg.selected_k, data.X_raw, data.X_clr, cfg, ward_tree_full)
                     for m in MODEL_NAMES}
        pairs = [("baseline_kmeans_at_grade", "kmeans_clr"), ("baseline_kmeans_at_grade", "ward_clr"),
                 ("kmeans_clr", "ward_clr")]
        save_table(pd.DataFrame([
            {"k": cfg.selected_k, "model_a": a, "model_b": b,
             "ari_full_data": adjusted_rand_score(full_fits[a].labels, full_fits[b].labels)}
            for a, b in pairs
        ]), final_dir / "matched_k_ari_full_data.csv")
        save_ward_dendrogram(ward_tree_full, final_dir / "ward_dendrogram_full_data.png",
                             "Truncated Ward dendrogram (all eligible schools)")

        selected = full_fits[cfg.selected_model]
        stability: dict = {}
        if cfg.run_single_init_sensitivity and MODEL_SPECS[cfg.selected_model].algorithm == "kmeans":
            single = kmeans_single_init_sensitivity(
                native_space(cfg.selected_model, data.X_raw, data.X_clr), selected.labels,
                cfg.selected_k, selected.inertia_native, cfg,
            )
            save_table(single, final_dir / "kmeans_single_init_sensitivity.csv")
            stability.update(summarise_ari(single["ari_vs_primary_fit"], "single_init_ari"))
        if cfg.run_resampling_stability:
            resampled = resampling_stability(
                data, {(cfg.selected_model, cfg.selected_k): selected.labels}, cfg
            )
            save_table(resampled, final_dir / "resampling_stability.csv")
            stability.update(summarise_ari(resampled["ari_vs_full_partition_on_same_schools"], "resampling_ari"))
        if stability:
            save_table(pd.DataFrame([stability]), final_dir / "stability_summary.csv")
            print("Stability:", {key: round(v, 4) for key, v in stability.items()})

        threshold = threshold_sensitivity(df, data, selected.labels, cfg.selected_model, cfg.selected_k, cfg)
        save_table(threshold, final_dir / "school_size_threshold_sensitivity.csv")
        print(threshold.round(4).to_string(index=False))

        final_characterization(df, data, selected.labels, cfg.selected_model, cfg.selected_k, cfg, final_dir)
        stages.append("E")
        record("completed_final")
        print(f"\nDONE. Outputs saved in: {run_dir}")
        return run_dir

    except Exception as exc:  # record the failure, then re-raise unchanged
        record("failed", error=f"{type(exc).__name__}: {exc}")
        raise


# =============================================================================
# 17. COMMAND LINE
# =============================================================================

def _bool_arg(text: str) -> bool:
    if text.lower() in ("true", "1", "yes"):
        return True
    if text.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def settings_from_args(argv: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(description="CRLA school-level clustering pipeline.")
    parser.add_argument("--gbm-adjust", type=_bool_arg, default=None,
                        help="true|false (default: BAYESIAN_REPLACEMENT_ADJUST)")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--selected-k", type=int, default=None, help="Stage E only; requires --selected-model")
    parser.add_argument("--selected-model", choices=MODEL_NAMES, default=None)
    parser.add_argument("--candidate-models", nargs="+", choices=MODEL_NAMES, default=None)
    parser.add_argument("--candidate-ks", nargs="+", type=int, default=None)
    parser.add_argument("--resampling-repeats", type=int, default=None)
    parser.add_argument("--no-resampling", action="store_true")
    args = parser.parse_args(argv)

    changes: dict = {}
    if args.gbm_adjust is not None:
        changes["gbm_adjust"] = args.gbm_adjust
    if args.data_path is not None:
        changes["data_path"] = args.data_path
    if args.output_root is not None:
        changes["output_root"] = args.output_root
    if args.selected_k is not None:
        changes["selected_k"] = args.selected_k
    if args.selected_model is not None:
        changes["selected_model"] = args.selected_model
    if args.candidate_models is not None:
        changes["candidate_models"] = tuple(args.candidate_models)
    if args.candidate_ks is not None:
        changes["candidate_ks"] = tuple(args.candidate_ks)
    if args.resampling_repeats is not None:
        changes["resampling_repeats"] = args.resampling_repeats
    if args.no_resampling:
        changes["run_resampling_stability"] = False
    return replace(build_settings(), **changes)


if __name__ == "__main__":
    main(settings_from_args())