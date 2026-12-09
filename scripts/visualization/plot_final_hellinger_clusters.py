"""
Publication-Quality Visualization Suite for Final Hellinger K-Means Clustering
Project: Early Grade Literacy Profiling and Intervention Prioritization (CRLA SY 2025–2026)

Methodological Scope:
- Strictly visualizes the authoritative k = 2 partition stored in:
  outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448/final/cluster_assignments.csv
- Reconstructs the five school-wide Hellinger features h_ij = sqrt(p_ij) directly from
  data/CRLA_2025_2026.csv without modifying cluster labels or re-running K-Means.
- Uses 2D Principal Component Analysis (PCA) strictly as a descriptive projection of the
  5D Hellinger space; does not alter distances or cluster assignments.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for reproducible 300 DPI rendering
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


# =============================================================================
# Authoritative Constants & Publication Design Tokens
# =============================================================================

DEFAULT_RUN_ID = "run_20261206_180448"
EXPECTED_RAW_SCHOOLS = 6121
EXPECTED_ELIGIBLE_SCHOOLS = 5841
MIN_TEST_TAKERS = 12

BAND_NAMES: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]

BAND_TOTAL_COLS: Dict[str, str] = {
    "Low Emerging": "school_low_emerging_total",
    "High Emerging": "school_high_emerging_total",
    "Developing": "school_developing_total",
    "Transitioning": "school_transitioning_total",
    "At Grade Level": "school_at_grade_level_total",
}

BAND_PERCENT_COLS: Dict[str, str] = {
    "Low Emerging": "school_low_emerging_percent",
    "High Emerging": "school_high_emerging_percent",
    "Developing": "school_developing_percent",
    "Transitioning": "school_transitioning_percent",
    "At Grade Level": "school_at_grade_level_percent",
}

# Reference benchmarks from the validated Hellinger K-Means (k=2) run
REFERENCE_COUNTS: Dict[str, int] = {
    "Cluster 1": 2717,
    "Cluster 2": 3124,
}

REFERENCE_MEANS_PCT: Dict[str, Dict[str, float]] = {
    "Cluster 1": {
        "Low Emerging": 38.08,
        "High Emerging": 14.06,
        "Developing": 16.43,
        "Transitioning": 26.08,
        "At Grade Level": 5.35,
    },
    "Cluster 2": {
        "Low Emerging": 24.41,
        "High Emerging": 6.51,
        "Developing": 11.21,
        "Transitioning": 35.53,
        "At Grade Level": 22.33,
    },
}

CLUSTER_DESCRIPTIONS: Dict[str, str] = {
    "Cluster 1": "Emerging-concentrated composition",
    "Cluster 2": "Transitioning / At Grade Level-shifted composition",
}

# Okabe-Ito colorblind-safe palette used consistently across every figure
CLUSTER_PALETTE: Dict[str, str] = {
    "Cluster 1": "#D55E00",  # Vermilion (high luminance contrast)
    "Cluster 2": "#0072B2",  # Deep Blue (colorblind-safe counterpart)
}


# =============================================================================
# Global Matplotlib Typography & Styling
# =============================================================================


def configure_publication_style() -> None:
    """Apply consistent academic typography and clean figure aesthetics."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.18,
        }
    )


# =============================================================================
# Data Loading, Column Resolution & Strict Integrity Audits
# =============================================================================


def _normalize_col_key(col_name: str) -> str:
    """Normalize column headers for summary CSV keys."""
    return (
        col_name.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )


def _normalize_pct_or_prop_array(values: np.ndarray, label: str) -> Tuple[np.ndarray, str]:
    """Detect whether a 5-band array is on [0, 1] or [0, 100] scale and return [0, 1] proportions."""
    row_sums = values.sum(axis=1)
    median_sum = float(np.median(row_sums))
    if np.isclose(median_sum, 100.0, atol=1.0):
        return values / 100.0, "[0, 100] percentage scale"
    if np.isclose(median_sum, 1.0, atol=0.05):
        return values.copy(), "[0, 1] proportion scale"
    raise ValueError(
        f"Unexpected row-sum scale in {label} (median sum = {median_sum:.4f}; expected ~1.0 or ~100.0)."
    )


def resolve_proficiency_proportions(
    df: pd.DataFrame, audit_lines: List[str]
) -> Tuple[pd.DataFrame, str]:
    """
    Reconstruct the five school-wide proficiency proportions p_ij in [0, 1].

    Uses exact school-wide counts (school_<band>_total / n_test_takers) when
    available so simplex closure holds to floating-point precision, and
    cross-checks against school_<band>_percent. Falls back to
    school_<band>_percent if count columns are absent.
    """
    has_totals = all(col in df.columns for col in BAND_TOTAL_COLS.values()) and (
        "n_test_takers" in df.columns
    )
    has_percents = all(col in df.columns for col in BAND_PERCENT_COLS.values())

    if has_totals:
        source_mode = "school_band_total_divided_by_n_test_takers"
        audit_lines.append(f"Proficiency extraction mode    : {source_mode}")
        for band in BAND_NAMES:
            audit_lines.append(
                f"  - {band:<15} <- '{BAND_TOTAL_COLS[band]}' / 'n_test_takers'"
            )

        counts_df = df[[BAND_TOTAL_COLS[b] for b in BAND_NAMES]].apply(
            pd.to_numeric, errors="raise"
        )
        counts = counts_df.to_numpy(dtype=np.float64)

        if np.isnan(counts).any():
            nan_counts = np.isnan(counts).sum(axis=0)
            raise ValueError(
                f"Missing (NaN) school band counts detected: {dict(zip(BAND_NAMES, nan_counts))}"
            )
        if np.any(counts < 0):
            raise ValueError("Negative learner counts detected in school_<band>_total columns.")

        denominators = pd.to_numeric(df["n_test_takers"], errors="raise").to_numpy(
            dtype=np.float64
        )
        if np.any(denominators <= 0):
            raise ValueError("Non-positive n_test_takers encountered.")

        row_count_sums = counts.sum(axis=1)
        if not np.allclose(row_count_sums, denominators, atol=1e-6):
            max_diff = float(np.max(np.abs(row_count_sums - denominators)))
            raise ValueError(
                f"Sum of five school_<band>_total columns does not equal n_test_takers (max diff = {max_diff})."
            )

        props = counts / denominators[:, None]

        # Cross-check reconstructed proportions against school_<band>_percent if present
        if has_percents:
            pct_df = df[[BAND_PERCENT_COLS[b] for b in BAND_NAMES]].apply(
                pd.to_numeric, errors="raise"
            )
            pct_vals = pct_df.to_numpy(dtype=np.float64)
            pct_as_prop, detected_scale = _normalize_pct_or_prop_array(
                pct_vals, "school_<band>_percent"
            )
            max_pct_diff = float(np.max(np.abs((props - pct_as_prop) * 100.0)))
            audit_lines.append(
                f"Cross-check vs *_percent cols  : PASSED ({detected_scale}; max diff = {max_pct_diff:.4f} pp)"
            )
            if max_pct_diff > 0.5:
                raise ValueError(
                    f"Reconstructed proportions disagree with school_<band>_percent columns "
                    f"(max discrepancy = {max_pct_diff:.4f} pp)."
                )

    elif has_percents:
        source_mode = "school_band_percent"
        audit_lines.append(f"Proficiency extraction mode    : {source_mode}")
        for band in BAND_NAMES:
            audit_lines.append(f"  - {band:<15} <- '{BAND_PERCENT_COLS[band]}'")

        pct_df = df[[BAND_PERCENT_COLS[b] for b in BAND_NAMES]].apply(
            pd.to_numeric, errors="raise"
        )
        pct_vals = pct_df.to_numpy(dtype=np.float64)
        if np.isnan(pct_vals).any():
            raise ValueError("Missing (NaN) values detected in school_<band>_percent columns.")
        props, detected_scale = _normalize_pct_or_prop_array(
            pct_vals, "school_<band>_percent"
        )
        audit_lines.append(f"Detected *_percent column scale: {detected_scale}")

    else:
        raise KeyError(
            "Required school-wide proficiency columns not found in CRLA_2025_2026.csv. "
            f"Expected {list(BAND_TOTAL_COLS.values())} or {list(BAND_PERCENT_COLS.values())}. "
            f"Available columns: {list(df.columns)}"
        )

    if np.any(props < -1e-9):
        raise ValueError(f"Negative proficiency proportion encountered (min = {props.min()}).")

    # Preserve exact zeros cleanly (eliminate -0.0 floating-point artifacts)
    props = np.where(props <= 0.0, 0.0, props)

    prop_sums = props.sum(axis=1)
    max_simplex_dev = float(np.max(np.abs(prop_sums - 1.0)))
    if not np.allclose(prop_sums, 1.0, atol=1e-3):
        raise ValueError(
            f"Simplex constraint violated: proficiency proportions do not sum to 1.0 "
            f"(min sum = {prop_sums.min():.6f}, max sum = {prop_sums.max():.6f}, max abs dev = {max_simplex_dev:.6f})."
        )

    audit_lines.append(
        f"Simplex closure verification   : PASSED across {len(props):,} schools "
        f"(min_sum={prop_sums.min():.6f}, max_sum={prop_sums.max():.6f}, max_dev={max_simplex_dev:.2e})"
    )

    prop_df = pd.DataFrame(props, columns=BAND_NAMES, index=df.index)
    return prop_df, source_mode


def load_and_validate_cohort(
    dataset_path: Path, assignments_path: Path, run_id: str
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, List[str]]:
    """
    Load CRLA data and authoritative cluster assignments, enforce all data-integrity
    assertions, reconstruct Hellinger features, and return validated structures.
    """
    audit_lines: List[str] = [
        "================================================================================",
        "CRLA SY 2025–2026 FINAL HELLINGER K-MEANS VISUALIZATION VALIDATION REPORT",
        "================================================================================",
        f"Generated at       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Authoritative Run  : {run_id}",
        f"Dataset Path       : {dataset_path}",
        f"Assignments Path   : {assignments_path}",
        "",
    ]

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Original CRLA dataset not found at: {dataset_path}")
    if not assignments_path.is_file():
        raise FileNotFoundError(
            f"Authoritative cluster assignment file not found at: {assignments_path}"
        )

    df_raw = pd.read_csv(dataset_path)
    df_assign = pd.read_csv(assignments_path)

    audit_lines.append(f"Raw CRLA dataset rows          : {len(df_raw):,}")
    audit_lines.append(f"Assignment CSV rows            : {len(df_assign):,}")

    # 1. Verify required identifier & assignment columns exist
    if "school_id" not in df_raw.columns:
        raise KeyError(f"'school_id' column missing from {dataset_path}.")
    if "school_id" not in df_assign.columns:
        raise KeyError(f"'school_id' column missing from {assignments_path}.")
    if "cluster_k2" not in df_assign.columns:
        raise KeyError(
            f"Authoritative column 'cluster_k2' missing from {assignments_path}. "
            f"Found columns: {list(df_assign.columns)}"
        )

    # 2. Verify school_id non-null and strict uniqueness in both files
    if df_raw["school_id"].isna().any():
        raise ValueError("Null school_id values detected in CRLA_2025_2026.csv.")
    if df_assign["school_id"].isna().any():
        raise ValueError("Null school_id values detected in cluster_assignments.csv.")

    raw_dups = int(df_raw["school_id"].duplicated().sum())
    assign_dups = int(df_assign["school_id"].duplicated().sum())
    if raw_dups > 0:
        raise ValueError(
            f"Duplicate school_id values detected in CRLA_2025_2026.csv ({raw_dups} duplicates). "
            "Refusing to silently drop duplicates."
        )
    if assign_dups > 0:
        raise ValueError(
            f"Duplicate school_id values detected in cluster_assignments.csv ({assign_dups} duplicates). "
            "Refusing to silently drop duplicates."
        )
    audit_lines.append("school_id uniqueness check     : PASSED (0 duplicates in both files)")

    # 3. Verify inclusion rule n_test_takers >= 12
    if "n_test_takers" not in df_raw.columns:
        raise KeyError("'n_test_takers' column missing from CRLA_2025_2026.csv.")

    df_raw["n_test_takers"] = pd.to_numeric(df_raw["n_test_takers"], errors="raise")
    eligible_mask = df_raw["n_test_takers"] >= MIN_TEST_TAKERS
    n_eligible_rule = int(eligible_mask.sum())
    audit_lines.append(
        f"Eligibility rule (n >= {MIN_TEST_TAKERS})    : {n_eligible_rule:,} eligible / {len(df_raw):,} raw schools"
    )
    if n_eligible_rule != EXPECTED_ELIGIBLE_SCHOOLS:
        raise ValueError(
            f"Eligibility filter n_test_takers >= {MIN_TEST_TAKERS} produced {n_eligible_rule} schools, "
            f"expected exactly {EXPECTED_ELIGIBLE_SCHOOLS}."
        )

    # 4. Validate assignment file completeness and exact cohort size
    if len(df_assign) != EXPECTED_ELIGIBLE_SCHOOLS:
        raise ValueError(
            f"Authoritative assignment file has {len(df_assign)} rows, "
            f"expected exactly {EXPECTED_ELIGIBLE_SCHOOLS}."
        )

    if df_assign["cluster_k2"].isna().any():
        n_null_clusters = int(df_assign["cluster_k2"].isna().sum())
        raise ValueError(
            f"Found {n_null_clusters} missing (NaN) assignments in 'cluster_k2'."
        )

    # 5. Join on school_id using authoritative cluster_k2 from cluster_assignments.csv
    df_raw_clean = df_raw.drop(
        columns=[c for c in ("cluster_k2", "selected_cluster", "cluster_label") if c in df_raw.columns]
    )
    df_joined = pd.merge(
        df_assign[["school_id", "cluster_k2"]],
        df_raw_clean,
        on="school_id",
        how="inner",
        validate="one_to_one",
    )

    if len(df_joined) != EXPECTED_ELIGIBLE_SCHOOLS:
        missing_ids = set(df_assign["school_id"]) - set(df_raw["school_id"])
        raise ValueError(
            f"Joined cohort has {len(df_joined)} schools, expected {EXPECTED_ELIGIBLE_SCHOOLS}. "
            f"Unmatched assignment school_ids: {len(missing_ids)}"
        )

    below_min = int((df_joined["n_test_takers"] < MIN_TEST_TAKERS).sum())
    if below_min > 0:
        raise ValueError(
            f"Joined cohort contains {below_min} schools violating n_test_takers >= {MIN_TEST_TAKERS}."
        )

    audit_lines.append(
        f"1-to-1 Join verification       : PASSED (exact {len(df_joined):,} matched eligible schools)"
    )

    # 6. Verify cluster_k2 contains exactly 2 unique labels and normalize label naming
    unique_raw_labels = sorted(df_joined["cluster_k2"].unique().tolist())
    if len(unique_raw_labels) != 2:
        raise ValueError(
            f"Expected exactly 2 unique cluster labels in 'cluster_k2', found {len(unique_raw_labels)}: {unique_raw_labels}"
        )

    if unique_raw_labels == [0, 1]:
        label_map = {0: "Cluster 1", 1: "Cluster 2"}
    elif unique_raw_labels == [1, 2]:
        label_map = {1: "Cluster 1", 2: "Cluster 2"}
    elif [str(x).strip() for x in unique_raw_labels] == ["Cluster 1", "Cluster 2"]:
        label_map = {unique_raw_labels[0]: "Cluster 1", unique_raw_labels[1]: "Cluster 2"}
    else:
        raise ValueError(
            f"Unrecognized cluster_k2 label encoding: {unique_raw_labels}. "
            "Expected [0, 1], [1, 2], or ['Cluster 1', 'Cluster 2']."
        )

    df_joined["cluster_label"] = df_joined["cluster_k2"].map(label_map)
    audit_lines.append(f"Cluster label mapping          : {label_map}")

    # 7. Reconstruct original-scale proportions p_ij and Hellinger features h_ij = sqrt(p_ij)
    prop_df, _ = resolve_proficiency_proportions(df_joined, audit_lines)
    hellinger_matrix = np.sqrt(prop_df.to_numpy(dtype=np.float64))

    zero_mask_p = prop_df.to_numpy(dtype=np.float64) == 0.0
    zero_mask_h = hellinger_matrix == 0.0
    if not np.array_equal(zero_mask_p, zero_mask_h):
        raise ValueError("Exact zero preservation failed during Hellinger square-root transformation.")

    zero_counts = dict(zip(BAND_NAMES, zero_mask_p.sum(axis=0).astype(int)))
    audit_lines.append(f"Exact zero counts per band     : {zero_counts}")

    # 8. Verify authoritative cluster counts and compare unweighted means against reference checks
    actual_counts = df_joined["cluster_label"].value_counts().to_dict()
    audit_lines.append("")
    audit_lines.append("Cluster Size Verification:")
    for cname in ["Cluster 1", "Cluster 2"]:
        obs_n = actual_counts.get(cname, 0)
        exp_n = REFERENCE_COUNTS[cname]
        pct = (obs_n / EXPECTED_ELIGIBLE_SCHOOLS) * 100.0
        audit_lines.append(
            f"  - {cname}: n = {obs_n:,} ({pct:.2f}%) | Reference: n = {exp_n:,}"
        )
        if obs_n != exp_n:
            raise ValueError(
                f"Cluster size mismatch for {cname}: observed n={obs_n}, expected n={exp_n}. "
                f"Verify that cluster_assignments.csv is from {run_id}."
            )

    audit_lines.append("")
    audit_lines.append("Unweighted Mean School-Level Proficiency Verification (%):")
    for cname in ["Cluster 1", "Cluster 2"]:
        mask = (df_joined["cluster_label"] == cname).to_numpy()
        obs_means = prop_df.loc[mask, BAND_NAMES].mean(axis=0) * 100.0
        audit_lines.append(f"  {cname} ({CLUSTER_DESCRIPTIONS[cname]}):")
        for band in BAND_NAMES:
            obs_val = float(obs_means[band])
            ref_val = REFERENCE_MEANS_PCT[cname][band]
            diff = obs_val - ref_val
            audit_lines.append(
                f"    * {band:<15}: Observed = {obs_val:6.2f}% | Reference = {ref_val:6.2f}% | Diff = {diff:+.4f} pp"
            )
            if abs(diff) > 0.05:
                raise ValueError(
                    f"Mean proficiency mismatch for {cname} - {band}: "
                    f"observed {obs_val:.2f}% vs reference {ref_val:.2f}%."
                )

    return df_joined, prop_df, hellinger_matrix, audit_lines


# =============================================================================
# Summary Tables & Validation Artifact Writers
# =============================================================================


def build_cluster_profile_summary(
    df_joined: pd.DataFrame, prop_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute unweighted school-level descriptive statistics per cluster."""
    rows = []
    total_n = len(df_joined)

    for cname in ["Cluster 1", "Cluster 2"]:
        mask = (df_joined["cluster_label"] == cname).to_numpy()
        sub = prop_df.loc[mask, BAND_NAMES] * 100.0
        n_c = int(mask.sum())
        row: Dict[str, object] = {
            "cluster": cname,
            "descriptive_interpretation": CLUSTER_DESCRIPTIONS[cname],
            "n_schools": n_c,
            "pct_eligible_cohort": round((n_c / total_n) * 100.0, 4),
        }
        for band in BAND_NAMES:
            slug = _normalize_col_key(band)
            row[f"{slug}_mean_pct"] = round(float(sub[band].mean()), 4)
            row[f"{slug}_sd_pct"] = round(float(sub[band].std(ddof=1)), 4)
            row[f"{slug}_median_pct"] = round(float(sub[band].median()), 4)
            q75, q25 = np.percentile(sub[band], [75, 25])
            row[f"{slug}_iqr_pct"] = round(float(q75 - q25), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def fit_hellinger_pca(
    hellinger_matrix: np.ndarray,
) -> Tuple[PCA, np.ndarray, pd.DataFrame]:
    """
    Fit covariance-based PCA on the 5D Hellinger-transformed matrix.
    Centered (unscaled) PCA preserves Euclidean Hellinger distances in 5D space.
    """
    pca_full = PCA(n_components=5, random_state=42)
    scores_full = pca_full.fit_transform(hellinger_matrix)

    pca_rows = []
    cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100.0
    for idx in range(5):
        row: Dict[str, object] = {
            "component": f"PC{idx + 1}",
            "eigenvalue": round(float(pca_full.explained_variance_[idx]), 6),
            "explained_variance_pct": round(
                float(pca_full.explained_variance_ratio_[idx] * 100.0), 4
            ),
            "cumulative_variance_pct": round(float(cum_var[idx]), 4),
        }
        for b_idx, band in enumerate(BAND_NAMES):
            slug = _normalize_col_key(band)
            row[f"loading_sqrt_{slug}"] = round(
                float(pca_full.components_[idx, b_idx]), 6
            )
        pca_rows.append(row)

    pca_summary_df = pd.DataFrame(pca_rows)
    return pca_full, scores_full[:, :2], pca_summary_df


# =============================================================================
# Visualization Builders (300 DPI Publication Figures)
# =============================================================================


def plot_01_pca_cluster_scatter(
    scores_2d: np.ndarray,
    hellinger_matrix: np.ndarray,
    pca_model: PCA,
    cluster_labels: pd.Series,
    out_path: Path,
) -> None:
    """Figure 1: 2D PCA projection of the 5D Hellinger-transformed school profiles."""
    fig, ax = plt.subplots(figsize=(9.2, 6.6))

    var_pc1 = pca_model.explained_variance_ratio_[0] * 100.0
    var_pc2 = pca_model.explained_variance_ratio_[1] * 100.0
    total_2d_var = var_pc1 + var_pc2

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(scores_2d))
    scores_shuffled = scores_2d[perm]
    labels_shuffled = cluster_labels.to_numpy()[perm]

    for cname in ["Cluster 1", "Cluster 2"]:
        mask_shuf = labels_shuffled == cname
        n_c = int((cluster_labels == cname).sum())
        pct_c = (n_c / len(cluster_labels)) * 100.0
        ax.scatter(
            scores_shuffled[mask_shuf, 0],
            scores_shuffled[mask_shuf, 1],
            s=18,
            c=CLUSTER_PALETTE[cname],
            alpha=0.36,
            edgecolors="none",
            label=f"{cname} (n = {n_c:,}; {pct_c:.2f}%)\n[{CLUSTER_DESCRIPTIONS[cname]}]",
            zorder=2,
        )

    for cname in ["Cluster 1", "Cluster 2"]:
        mask_orig = (cluster_labels == cname).to_numpy()
        centroid_5d = hellinger_matrix[mask_orig].mean(axis=0, keepdims=True)
        centroid_2d = pca_model.transform(centroid_5d)[0, :2]
        ax.scatter(
            centroid_2d[0],
            centroid_2d[1],
            s=210,
            c=CLUSTER_PALETTE[cname],
            marker="X",
            edgecolors="#111111",
            linewidths=1.4,
            label=f"{cname} Centroid (Projected Group Mean)",
            zorder=5,
        )

    ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    ax.axvline(0.0, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    ax.grid(True, linestyle="--", alpha=0.25, color="#888888", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel(f"PC1 ({var_pc1:.2f}% Variance Explained)")
    ax.set_ylabel(f"PC2 ({var_pc2:.2f}% Variance Explained)")
    ax.set_title(
        "Two-Dimensional PCA Projection of 5D Hellinger Literacy Profiles (k = 2)",
        loc="left",
        pad=24,
    )
    fig.text(
        0.125,
        0.915,
        f"N = {len(scores_2d):,} eligible schools (n_test_takers ≥ 12) | 2D cumulative variance retained: {total_2d_var:.2f}%",
        fontsize=9.8,
        color="#444444",
    )

    ax.legend(
        loc="upper right",
        framealpha=0.94,
        borderpad=0.65,
        labelspacing=0.65,
        fontsize=8.8,
    )

    fig.text(
        0.125,
        0.01,
        "Methodological Note: Clustering was executed in the full 5D Hellinger space (h_ij = √p_ij). "
        "This 2D PCA view is strictly an exploratory projection; centroids represent projected group means, not individual schools.",
        fontsize=8.3,
        color="#555555",
        style="italic",
    )

    fig.tight_layout(rect=[0, 0.035, 1, 0.90])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_02_cluster_profile_heatmap(
    prop_df: pd.DataFrame,
    cluster_labels: pd.Series,
    out_path: Path,
) -> None:
    """Figure 2: Heatmap of unweighted mean original-scale proficiency percentages."""
    fig, ax = plt.subplots(figsize=(9.4, 4.3))

    mean_matrix = np.zeros((2, len(BAND_NAMES)), dtype=np.float64)
    row_labels: List[str] = []

    for r_idx, cname in enumerate(["Cluster 1", "Cluster 2"]):
        mask = (cluster_labels == cname).to_numpy()
        n_c = int(mask.sum())
        mean_matrix[r_idx, :] = prop_df.loc[mask, BAND_NAMES].mean(axis=0).to_numpy() * 100.0
        row_labels.append(f"{cname} (n = {n_c:,})\n{CLUSTER_DESCRIPTIONS[cname]}")

    annot_labels = np.array([[f"{val:.2f}%" for val in row] for row in mean_matrix])

    sns.heatmap(
        mean_matrix,
        ax=ax,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=45.0,
        annot=annot_labels,
        fmt="",
        annot_kws={"size": 11.5, "weight": "bold"},
        xticklabels=BAND_NAMES,
        yticklabels=row_labels,
        linewidths=1.8,
        linecolor="white",
        cbar_kws={
            "label": "Unweighted Mean School-Level Proficiency (%)",
            "shrink": 0.86,
        },
    )

    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("CRLA Proficiency Band (Ordered from Lowest to Highest Proficiency)", labelpad=10)
    ax.set_ylabel("")

    ax.set_title(
        "Unweighted Mean School-Level Proficiency Profile Heatmap (k = 2)",
        loc="left",
        pad=24,
    )
    fig.text(
        0.125,
        0.885,
        "Cell values show unweighted arithmetic means of school-wide proficiency percentages across N = 5,841 eligible schools.",
        fontsize=9.5,
        color="#444444",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_03_cluster_composition_comparison(
    prop_df: pd.DataFrame,
    cluster_labels: pd.Series,
    out_path: Path,
) -> None:
    """Figure 3: Grouped bar chart comparing unweighted proficiency-band means."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))

    x = np.arange(len(BAND_NAMES))
    bar_width = 0.37

    means_by_cluster: Dict[str, np.ndarray] = {}
    for cname in ["Cluster 1", "Cluster 2"]:
        mask = (cluster_labels == cname).to_numpy()
        means_by_cluster[cname] = prop_df.loc[mask, BAND_NAMES].mean(axis=0).to_numpy() * 100.0

    for idx, cname in enumerate(["Cluster 1", "Cluster 2"]):
        offset = (-bar_width / 2.0) if idx == 0 else (bar_width / 2.0)
        n_c = int((cluster_labels == cname).sum())
        bars = ax.bar(
            x + offset,
            means_by_cluster[cname],
            width=bar_width,
            color=CLUSTER_PALETTE[cname],
            edgecolor="#222222",
            linewidth=0.7,
            label=f"{cname} (n = {n_c:,}) — {CLUSTER_DESCRIPTIONS[cname]}",
            zorder=3,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#111111",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(BAND_NAMES, fontweight="bold")
    ax.set_ylim(0, 44.5)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylabel("Unweighted Mean School-Level Proficiency (%)")
    ax.set_xlabel("CRLA Proficiency Band", labelpad=8)

    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(
        "Comparison of Unweighted Mean School-Level Proficiency Profiles Across Clusters",
        loc="left",
        pad=24,
    )
    fig.text(
        0.125,
        0.905,
        "Group-level arithmetic means of school-wide proficiency distributions (N = 5,841 eligible schools; 5 bands sum to 100% per cluster).",
        fontsize=9.5,
        color="#444444",
    )

    ax.legend(loc="upper right", framealpha=0.95, fontsize=9.2)

    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_04_cluster_size_distribution(
    cluster_labels: pd.Series,
    out_path: Path,
) -> None:
    """Figure 4: School counts and cohort proportions across the two clusters."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(9.2, 4.8),
        gridspec_kw={"height_ratios": [1.0, 2.2]},
    )

    total_n = len(cluster_labels)
    clusters = ["Cluster 1", "Cluster 2"]
    counts = [int((cluster_labels == c).sum()) for c in clusters]
    pcts = [(n / total_n) * 100.0 for n in counts]

    left_offset = 0.0
    for cname, n_c, pct_c in zip(clusters, counts, pcts):
        ax_top.barh(
            [0],
            [pct_c],
            left=left_offset,
            height=0.52,
            color=CLUSTER_PALETTE[cname],
            edgecolor="white",
            linewidth=1.5,
        )
        ax_top.text(
            left_offset + pct_c / 2.0,
            0,
            f"{cname}: {pct_c:.2f}% ({n_c:,})",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=10.2,
        )
        left_offset += pct_c

    ax_top.set_xlim(0, 100)
    ax_top.set_yticks([])
    ax_top.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_top.set_xlabel("Share of Eligible School Cohort (%)", fontsize=9.8)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)

    y_pos = np.arange(len(clusters))
    y_labels = [f"{c}\n({CLUSTER_DESCRIPTIONS[c]})" for c in clusters]

    bars = ax_bot.barh(
        y_pos,
        counts,
        height=0.52,
        color=[CLUSTER_PALETTE[c] for c in clusters],
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    ax_bot.invert_yaxis()
    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels(y_labels, fontweight="bold", fontsize=9.8)
    ax_bot.set_xlim(0, max(counts) * 1.28)
    ax_bot.set_xlabel("Number of Eligible Schools (n)")
    ax_bot.grid(axis="x", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    for bar, n_c, pct_c in zip(bars, counts, pcts):
        ax_bot.annotate(
            f"{n_c:,} schools ({pct_c:.2f}%)",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2.0),
            xytext=(8, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )

    fig.suptitle(
        "Eligible School Distribution Across Hellinger K-Means Clusters (k = 2)",
        x=0.125,
        y=0.97,
        ha="left",
    )
    fig.text(
        0.125,
        0.905,
        f"Total Eligible Cohort: N = {total_n:,} schools (filtered from {EXPECTED_RAW_SCHOOLS:,} total schools via n_test_takers ≥ {MIN_TEST_TAKERS}).",
        fontsize=9.5,
        color="#444444",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_05_pca_loadings(
    pca_model: PCA,
    out_path: Path,
) -> None:
    """
    Figure 5: Supplementary PCA component loadings of the five Hellinger features
    on PC1 and PC2. Explicitly labeled as projection weights in square-root space.
    """
    fig, ax = plt.subplots(figsize=(9.4, 5.4))

    feature_labels = [f"√({band})" for band in BAND_NAMES]
    x = np.arange(len(feature_labels))
    bar_width = 0.36

    var_pc1 = pca_model.explained_variance_ratio_[0] * 100.0
    var_pc2 = pca_model.explained_variance_ratio_[1] * 100.0

    loadings_pc1 = pca_model.components_[0]
    loadings_pc2 = pca_model.components_[1]

    bars1 = ax.bar(
        x - bar_width / 2.0,
        loadings_pc1,
        width=bar_width,
        color="#332288",
        edgecolor="#111111",
        linewidth=0.7,
        label=f"PC1 Loadings ({var_pc1:.2f}% variance explained)",
        zorder=3,
    )
    bars2 = ax.bar(
        x + bar_width / 2.0,
        loadings_pc2,
        width=bar_width,
        color="#44AA99",
        edgecolor="#111111",
        linewidth=0.7,
        label=f"PC2 Loadings ({var_pc2:.2f}% variance explained)",
        zorder=3,
    )

    for bars in (bars1, bars2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            y_offset = 4 if val >= 0 else -4
            ax.annotate(
                f"{val:+.3f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, val),
                xytext=(0, y_offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8.8,
                fontweight="bold",
                color="#111111",
            )

    ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(feature_labels, fontweight="bold")
    ax.set_ylim(-0.92, 0.92)
    ax.set_ylabel("Principal Component Loading Weight (Eigenvector Element)")
    ax.set_xlabel("Hellinger-Transformed Feature (h_j = √p_j)", labelpad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(
        "PCA Component Loadings of the Five Hellinger-Transformed Features",
        loc="left",
        pad=24,
    )
    fig.text(
        0.125,
        0.905,
        "Linear projection weights for PC1 and PC2 in 5D square-root space (not a measure of original-scale proficiency importance).",
        fontsize=9.4,
        color="#444444",
    )

    ax.legend(loc="upper right", framealpha=0.95, fontsize=9.2)

    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Generate publication-quality visualizations for final Hellinger K-Means CRLA clustering."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help="Path to the repository root (defaults to two levels above this script).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=DEFAULT_RUN_ID,
        help=f"Run directory name under hellinger_kmeans (default: {DEFAULT_RUN_ID}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    run_id = args.run_id

    dataset_path = repo_root / "data" / "CRLA_2025_2026.csv"
    run_dir = (
        repo_root
        / "outputs"
        / "crla_clustering_results"
        / "hellinger_kmeans"
        / run_id
    )
    assignments_path = run_dir / "final" / "cluster_assignments.csv"
    vis_dir = run_dir / "visualizations"

    try:
        configure_publication_style()

        df_joined, prop_df, hellinger_matrix, audit_lines = load_and_validate_cohort(
            dataset_path=dataset_path,
            assignments_path=assignments_path,
            run_id=run_id,
        )

        profile_summary_df = build_cluster_profile_summary(df_joined, prop_df)
        pca_model, scores_2d, pca_summary_df = fit_hellinger_pca(hellinger_matrix)

        vis_dir.mkdir(parents=True, exist_ok=True)

        out_fig_01 = vis_dir / "01_pca_cluster_scatter.png"
        out_fig_02 = vis_dir / "02_cluster_profile_heatmap.png"
        out_fig_03 = vis_dir / "03_cluster_composition_comparison.png"
        out_fig_04 = vis_dir / "04_cluster_size_distribution.png"
        out_fig_05 = vis_dir / "05_pca_loadings.png"
        out_csv_profile = vis_dir / "cluster_profile_summary.csv"
        out_csv_pca = vis_dir / "pca_explained_variance.csv"
        out_report = vis_dir / "visualization_validation_report.txt"

        plot_01_pca_cluster_scatter(
            scores_2d=scores_2d,
            hellinger_matrix=hellinger_matrix,
            pca_model=pca_model,
            cluster_labels=df_joined["cluster_label"],
            out_path=out_fig_01,
        )
        plot_02_cluster_profile_heatmap(
            prop_df=prop_df,
            cluster_labels=df_joined["cluster_label"],
            out_path=out_fig_02,
        )
        plot_03_cluster_composition_comparison(
            prop_df=prop_df,
            cluster_labels=df_joined["cluster_label"],
            out_path=out_fig_03,
        )
        plot_04_cluster_size_distribution(
            cluster_labels=df_joined["cluster_label"],
            out_path=out_fig_04,
        )
        plot_05_pca_loadings(
            pca_model=pca_model,
            out_path=out_fig_05,
        )

        profile_summary_df.to_csv(out_csv_profile, index=False)
        pca_summary_df.to_csv(out_csv_pca, index=False)

        audit_lines.extend(
            [
                "",
                "PCA Explained Variance Summary (5D Hellinger Space):",
                f"  - PC1 : {pca_model.explained_variance_ratio_[0] * 100.0:.2f}%",
                f"  - PC2 : {pca_model.explained_variance_ratio_[1] * 100.0:.2f}%",
                f"  - 2D Cumulative Variance Retained : {sum(pca_model.explained_variance_ratio_[:2]) * 100.0:.2f}%",
                "",
                "Generated Artifacts:",
                f"  - {out_fig_01.relative_to(repo_root)}",
                f"  - {out_fig_02.relative_to(repo_root)}",
                f"  - {out_fig_03.relative_to(repo_root)}",
                f"  - {out_fig_04.relative_to(repo_root)}",
                f"  - {out_fig_05.relative_to(repo_root)}",
                f"  - {out_csv_profile.relative_to(repo_root)}",
                f"  - {out_csv_pca.relative_to(repo_root)}",
                f"  - {out_report.relative_to(repo_root)}",
                "================================================================================",
                "STATUS: ALL DATA INTEGRITY & VISUALIZATION CHECKS PASSED",
                "================================================================================",
            ]
        )

        out_report.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
        print("\n".join(audit_lines))
        return 0

    except Exception as exc:
        print(f"[VALIDATION / EXECUTION ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())