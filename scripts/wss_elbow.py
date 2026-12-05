
"""
Generate a WSS elbow plot for K-Means CLR models, k = 1..8.

Uses the exact preprocessing pipeline and K-Means configuration
from crla_clustering_revised_v2.py.

Outputs:
    - WSS results CSV
    - WSS elbow plot (PNG)
    - Reproducibility report (JSON)

The same preprocessed CLR matrix is used for every value of k.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys

from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from crla_clustering_revised_v2 import (
    BAYESIAN_REPLACEMENT_FRAC,
    BAYESIAN_REPLACEMENT_ADJUST,
    RANDOM_STATE,
    N_INIT,
    MAX_ITER,
    MIN_SCHOOL_SIZE,
    prepare_analysis_data,
    make_kmeans,
    resolve_data_path,
    build_settings,  # ADD THIS
)
CFG = build_settings()
# ============================================================
# 1. IMPORT EXISTING CLUSTERING PIPELINE
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# Allows the pipeline module to be located in the script directory
# or its parent directory.
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from crla_clustering_revised_v2 import (
    BAYESIAN_REPLACEMENT_FRAC,
    BAYESIAN_REPLACEMENT_ADJUST,
    RANDOM_STATE,
    N_INIT,
    MAX_ITER,
    MIN_SCHOOL_SIZE,
    prepare_analysis_data,
    make_kmeans,
    resolve_data_path,
)


# ============================================================
# 2. PROJECT AND DATASET CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"E:\Data Science\FinalProjRevision"
)

DATA_PATH = PROJECT_ROOT / "data" / "CRLA_2025_2026.csv"

# Use the pipeline's dataset resolver if the specified path
# does not exist.
if not DATA_PATH.is_file():

    resolved_root, resolved_path = resolve_data_path()

    PROJECT_ROOT = Path(resolved_root)
    DATA_PATH = Path(resolved_path)

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"CRLA dataset not found: {DATA_PATH}"
    )


# ============================================================
# 3. LOAD DATASET
# ============================================================

df_full = pd.read_csv(DATA_PATH)

REQUIRED_COLUMNS = [
    "n_test_takers",
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df_full.columns
]

if missing_columns:
    raise KeyError(
        f"Missing required dataset columns: {missing_columns}"
    )

n_before = len(df_full)

eligible_by_size = int(
    (
        pd.to_numeric(
            df_full["n_test_takers"],
            errors="coerce"
        ) >= MIN_SCHOOL_SIZE
    ).sum()
)


# ============================================================
# 4. REPRODUCE ESTABLISHED PREPROCESSING
# ============================================================

analysis = prepare_analysis_data(
    df_full=df_full,
    min_school_size=MIN_SCHOOL_SIZE,
    gbm_frac=BAYESIAN_REPLACEMENT_FRAC,
    gbm_adjust=BAYESIAN_REPLACEMENT_ADJUST,
)

# Convert to a numerical NumPy array for explicit validation.
X_clr = np.asarray(analysis.X_clr, dtype=np.float64)

n_schools, n_features = X_clr.shape

# Validate matrix dimensions.
if n_schools == 0:
    raise ValueError("The preprocessing pipeline returned no schools.")

if n_features != 5:
    raise ValueError(
        f"Expected 5 CLR features, received {n_features}."
    )

# Validate numerical values.
if not np.isfinite(X_clr).all():
    raise ValueError(
        "CLR matrix contains NaN or infinite values."
    )

# CLR coordinates should sum approximately to zero
# for each school.
clr_row_sum_error = float(
    np.max(np.abs(X_clr.sum(axis=1)))
)

if not np.allclose(
    X_clr.sum(axis=1),
    0.0,
    atol=1e-6
):
    raise ValueError(
        "CLR validation failed: row coordinates do not sum to zero."
    )

print("Preprocessing completed successfully.")
print(f"Schools before filtering: {n_before:,}")
print(
    f"Schools meeting n >= {MIN_SCHOOL_SIZE}: "
    f"{eligible_by_size:,}"
)
print(f"Schools retained in CLR matrix: {n_schools:,}")
print(f"CLR dimensions: {X_clr.shape}")
print(f"Maximum CLR row-sum error: {clr_row_sum_error:.3e}")


# ============================================================
# 5. FIT K-MEANS FOR K = 1..8
# ============================================================

k_values = list(range(1, 9))

wss_values = []
iteration_values = []

kmeans_parameters = None

for k in k_values:

    print(f"Fitting K-Means: k = {k}")

    # Use the existing K-Means factory.
    model = make_kmeans(k, CFG)

    # Record the actual configuration used by the pipeline.
    if kmeans_parameters is None:
        kmeans_parameters = {
            key: value
            for key, value in model.get_params(
                deep=False
            ).items()
            if key != "n_clusters"
        }

    # Fit on the same CLR matrix for every k.
    model.fit(X_clr)

    # WSS = sum of squared distances from observations
    # to their assigned cluster centroids.
    wss_values.append(float(model.inertia_))

    iteration_values.append(int(model.n_iter_))


# ============================================================
# 6. CALCULATE WSS REDUCTIONS
# ============================================================

rows = []

for i, (k, wss) in enumerate(
    zip(k_values, wss_values)
):

    if i == 0:

        abs_reduction = None
        pct_reduction = None

    else:

        previous_wss = wss_values[i - 1]

        abs_reduction = previous_wss - wss

        if previous_wss > 0:
            pct_reduction = (
                abs_reduction / previous_wss
            ) * 100.0
        else:
            pct_reduction = None

    rows.append({
        "k": k,
        "WSS": wss,
        "Absolute WSS Reduction": abs_reduction,
        "Percentage WSS Reduction": pct_reduction,
        "Iterations": iteration_values[i],
    })


results = pd.DataFrame(rows)


# ============================================================
# 7. CHECK WSS MONOTONICITY
# ============================================================

# The globally optimal WSS cannot increase when k increases.
# However, practical K-Means optimization can produce
# occasional increases because it finds local solutions.

wss_monotonic = all(
    wss_values[i] <= wss_values[i - 1] + 1e-9
    for i in range(1, len(wss_values))
)

if not wss_monotonic:

    print(
        "\nWARNING: WSS increased for at least one larger k."
    )

    print(
        "Inspect initialization and K-Means convergence."
    )

else:

    print("\nWSS decreases monotonically across tested k values.")


# ============================================================
# 8. CREATE UNIQUE OUTPUT DIRECTORY
# ============================================================

out_root = (
    PROJECT_ROOT
    / "outputs"
    / "crla_clustering_results"
    / "gbm_adjusted"
)

out_root.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().astimezone().strftime(
    "run_%Y%m%d_%H%M%S"
)

candidate = out_root / timestamp

suffix = 0

while candidate.exists():

    suffix += 1

    candidate = out_root / f"{timestamp}_{suffix:02d}"

candidate.mkdir(parents=True, exist_ok=False)

tables_dir = candidate / "tables"
figures_dir = candidate / "figures"

tables_dir.mkdir()
figures_dir.mkdir()


# ============================================================
# 9. SAVE WSS TABLE
# ============================================================

csv_path = tables_dir / "wss_elbow_k1_k8.csv"

results.to_csv(
    csv_path,
    index=False,
    float_format="%.12f"
)


# ============================================================
# 10. GENERATE WSS ELBOW PLOT
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    results["k"],
    results["WSS"],
    marker="o",
    linewidth=1.8,
    markersize=7,
)

ax.set_xlabel(
    "Number of Clusters (k)",
    fontsize=11
)

ax.set_ylabel(
    "Within-Cluster Sum of Squares (WSS)",
    fontsize=11
)

ax.set_title(
    "WSS Elbow Method: K-Means on GBM-CLR Coordinates\n"
    f"CRLA 2025–2026 | {n_schools:,} Schools | k = 1–8",
    fontsize=12,
    pad=12,
)

ax.set_xticks(k_values)

ax.grid(
    True,
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig_path = figures_dir / "wss_elbow_k1_k8.png"

fig.savefig(
    fig_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 11. DATASET SHA-256
# ============================================================

def sha256(path: Path) -> str:

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


# ============================================================
# 12. REPRODUCIBILITY REPORT
# ============================================================

report = {

    "generated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "project": {
        "name": "CRLA 2025–2026 Clustering",
        "analysis": "WSS Elbow Method",
        "tested_k_values": k_values,
    },

    "dataset": {
        "path": str(DATA_PATH),
        "sha256": sha256(DATA_PATH),
        "schools_before_filtering": int(n_before),
        "schools_meeting_sample_threshold": int(
            eligible_by_size
        ),
        "schools_retained_after_preprocessing": int(
            n_schools
        ),
    },

    "sample_size_filter": {
        "column": "n_test_takers",
        "operator": ">=",
        "minimum": int(MIN_SCHOOL_SIZE),
    },

    "features_used": REQUIRED_COLUMNS[1:],

    "preprocessing": {

        "zero_replacement": {
            "method": (
                "GBM-adjusted Bayesian multiplicative "
                "replacement as implemented in the "
                "existing preprocessing pipeline"
            ),
            "frac": BAYESIAN_REPLACEMENT_FRAC,
            "adjust": BAYESIAN_REPLACEMENT_ADJUST,
        },

        "transformation": (
            "Centered log-ratio (CLR), row-wise"
        ),

        "clr_matrix_shape": [
            int(n_schools),
            int(n_features)
        ],

        "maximum_absolute_row_sum_error": (
            clr_row_sum_error
        ),

        "additional_scaling": False,
        "pca": False,
    },

    "kmeans": {

        "algorithm": "KMeans",

        "init": "k-means++",
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,

        "actual_factory_parameters": kmeans_parameters,

        "iterations_per_k": {
            str(k): iteration_values[i]
            for i, k in enumerate(k_values)
        },
    },

    "wss": {

        "source": "KMeans.inertia_",

        "definition": (
            "Sum of squared Euclidean distances between "
            "observations and their assigned cluster "
            "centroids in CLR space."
        ),

        "distance_interpretation": (
            "Euclidean distance in CLR coordinates "
            "corresponds to Aitchison distance between "
            "compositions."
        ),

        "monotonically_nonincreasing": bool(
            wss_monotonic
        ),

        "values": {
            str(k): wss_values[i]
            for i, k in enumerate(k_values)
        },
    },

    "environment": {

        "python": sys.version.split()[0],
        "platform": platform.platform(),

        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    },
}


# ============================================================
# 13. SAVE REPRODUCIBILITY REPORT
# ============================================================

report_path = candidate / "wss_reproducibility_report.json"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
        default=str
    )


# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("WSS ELBOW ANALYSIS COMPLETED")
print("=" * 60)

print(f"\nOutput directory: {candidate}")

print(f"\nCSV: {csv_path}")
print(f"Plot: {fig_path}")
print(f"Report: {report_path}")

print(f"\nSchools retained: {n_schools:,}")
print(f"CLR dimensions: {X_clr.shape}")

print("\nWSS RESULTS:")
print(results.to_string(index=False))

print("\nWSS monotonicity:", wss_monotonic)
