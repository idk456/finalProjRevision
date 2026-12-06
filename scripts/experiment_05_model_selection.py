#!/usr/bin/env python3
"""Experiment 5 — Model Selection and Clustering Stability for CRLA Compositional Profiles.

Reassesses the number of clusters (k = 2..5, WSS elbow k = 1..8) and evaluates
clustering stability under repeated full-config initialization (n_init=20 across
30 seeds, plus n_init=1 diagnostic), 80% subsampling without replacement (30 repeats),
Ward hierarchical clustering comparison, and alternative zero-treatment assumptions.

All outputs are written exclusively to:
    outputs/robustness_investigation/06_model_selection/

Nothing outside that directory is modified.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.linalg import helmert
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

# -----------------------------------------------------------------------------
# Constants & Configuration
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "robustness_investigation" / "06_model_selection"
FIG_DIR = OUT_DIR / "figures"

DATA_PATH = ROOT / "data" / "CRLA_2025_2026.csv"
PRIMARY_RUN_DIR = (
    ROOT / "outputs" / "crla_clustering_results" / "gbm_adjusted" / "run_20261205_185110"
)
CANDIDATE_K4_RUN_DIR = (
    ROOT / "outputs" / "crla_clustering_results" / "gbm_adjusted" / "run_20261205_181732"
)
WSS_RUN_DIR = (
    ROOT / "outputs" / "crla_clustering_results" / "gbm_adjusted" / "run_20261205_184205"
)
EXP03_DIR = ROOT / "outputs" / "robustness_investigation" / "03_zero_replacement"
EXP04_DIR = ROOT / "outputs" / "robustness_investigation" / "04_zero_free_geometry"

MIN_SCHOOL_SIZE = 12
ALT_MIN_SCHOOL_SIZE = 20
PRIMARY_SEED = 42
N_INIT_FULL = 20
MAX_ITER = 300

ELBOW_KS = list(range(1, 9))
CANDIDATE_KS = [2, 3, 4, 5]
RESAMPLING_KS = [2, 3, 4, 5]

# 30 distinct random seeds (all != PRIMARY_SEED=42) for Experiment B
INIT_SEEDS_30 = list(range(100, 130))
# Original 10 single-init diagnostic seeds from crla_clustering_revised_v2.py
ORIGINAL_SINGLE_INIT_SEEDS = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101]

RESAMPLE_REPEATS = 30
RESAMPLE_FRACTION = 0.80
RESAMPLE_RNG_SEED = 42

BAND_SHORT = ["LE", "HE", "D", "T", "AGL"]
EXPECTED_COUNTS = {
    "total_schools": 6121,
    "eligible_n12": 5841,
    "eligible_n20": 5407,
    "zero_free": 3747,
    "zero_containing": 2094,
    "zero_components": 2789,
    "capped_components": 2731,
}

LOG = logging.getLogger("exp05")


# -----------------------------------------------------------------------------
# Logging & I/O helpers
# -----------------------------------------------------------------------------
def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "experiment_05.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    LOG.info("wrote %s (%d rows)", path.relative_to(OUT_DIR), len(df))


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    LOG.info("wrote %s", path.relative_to(OUT_DIR))


def load_original_module():
    """Import scripts/crla_clustering_revised_v2.py read-only without writing bytecode."""
    sys.dont_write_bytecode = True
    impl_path = ROOT / "scripts" / "crla_clustering_revised_v2.py"
    if not impl_path.is_file():
        raise FileNotFoundError(f"Original module not found: {impl_path}")
    spec = importlib.util.spec_from_file_location("crla_original_v2", impl_path)
    mod = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sys.modules["crla_original_v2"] = mod
        spec.loader.exec_module(mod)
    return mod


# -----------------------------------------------------------------------------
# Compositional & Clustering Helpers
# -----------------------------------------------------------------------------
def closure(x: np.ndarray) -> np.ndarray:
    return x / x.sum(axis=-1, keepdims=True)


def geo_center_from_clr(clr_vec: np.ndarray) -> np.ndarray:
    """Inverse CLR of a CLR-space vector = closed geometric mean in the simplex."""
    shifted = clr_vec - np.max(clr_vec, axis=-1, keepdims=True)
    return closure(np.exp(shifted))


def ilr_helmert_basis() -> np.ndarray:
    """Orthonormal 4x5 Helmert contrast matrix for 5-part simplex -> R^4."""
    return helmert(5, full=False)


def ilr_transform(compositions: np.ndarray, basis: np.ndarray, P) -> np.ndarray:
    return P.clr_transform(compositions) @ basis.T


def fit_kmeans_checked(
    X: np.ndarray, k: int, n_init: int = N_INIT_FULL, random_state: int = PRIMARY_SEED
) -> tuple[KMeans, bool, int]:
    """Fit Lloyd k-means++ and capture any convergence warnings or empty clusters."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            max_iter=MAX_ITER,
            random_state=random_state,
            algorithm="lloyd",
        ).fit(X)
    conv_warnings = [w for w in caught if "converge" in str(w.message).lower()]
    converged = len(conv_warnings) == 0 and (model.n_iter_ < MAX_ITER or k == 1)
    n_unique = len(np.unique(model.labels_))
    empty_clusters = max(0, k - n_unique)
    return model, converged, empty_clusters


def hungarian_match_labels(ref_labels: np.ndarray, test_labels: np.ndarray) -> tuple[np.ndarray, dict[int, int], float]:
    """Optimally match test_labels to ref_labels via maximum contingency overlap.

    Returns (aligned_test_labels, mapping_test_to_ref, matched_agreement).
    """
    ref_s = pd.Series(ref_labels)
    test_s = pd.Series(test_labels)
    ct = pd.crosstab(ref_s, test_s)
    r_idx, c_idx = linear_sum_assignment(-ct.to_numpy())
    mapping = {int(ct.columns[c]): int(ct.index[r]) for r, c in zip(r_idx, c_idx)}
    aligned = np.array([mapping.get(int(lbl), int(lbl)) for lbl in test_labels], dtype=int)
    agreement = float(ct.to_numpy()[r_idx, c_idx].sum() / ct.to_numpy().sum())
    return aligned, mapping, agreement


def per_cluster_jaccards(ref_labels: np.ndarray, aligned_labels: np.ndarray, ref_ids: list[int]) -> dict[int, float]:
    """Jaccard similarity for each cluster ID after optimal matching."""
    out: dict[int, float] = {}
    for c in ref_ids:
        a = ref_labels == c
        b = aligned_labels == c
        union = int((a | b).sum())
        out[int(c)] = float((a & b).sum() / union) if union > 0 else 0.0
    return out


def compute_wss(X: np.ndarray, labels: np.ndarray) -> float:
    total = 0.0
    for c in np.unique(labels):
        pts = X[labels == c]
        total += float(((pts - pts.mean(axis=0)) ** 2).sum())
    return total


def cluster_geometry_diagnostics(
    X_geom: np.ndarray, labels: np.ndarray, clr_coords: np.ndarray
) -> tuple[pd.DataFrame, dict]:
    """Exact silhouette, WSS, CH, DB, and CLR centroid separation diagnostics."""
    ids = sorted(np.unique(labels).tolist())
    n = len(labels)
    sil_all = silhouette_samples(X_geom, labels, metric="euclidean")
    sil_mean = float(sil_all.mean())
    ch = float(calinski_harabasz_score(X_geom, labels))
    db = float(davies_bouldin_score(X_geom, labels))

    centroids_geom = np.vstack([X_geom[labels == c].mean(axis=0) for c in ids])
    centroids_clr = np.vstack([clr_coords[labels == c].mean(axis=0) for c in ids])
    dmat_clr = cdist(centroids_clr, centroids_clr, metric="euclidean")

    rows = []
    for i, c in enumerate(ids):
        mask = labels == c
        pts = clr_coords[mask]
        dist = np.linalg.norm(pts - centroids_clr[i], axis=1)
        radius = float(dist.mean())
        others = np.delete(np.arange(len(ids)), i)
        j = others[np.argmin(dmat_clr[i, others])]
        nearest_dist = float(dmat_clr[i, j])
        rows.append({
            "cluster": int(c),
            "school_count": int(mask.sum()),
            "school_pct": float(mask.mean() * 100.0),
            "mean_silhouette": float(sil_all[mask].mean()),
            "pct_negative_silhouette": float((sil_all[mask] < 0).mean() * 100.0),
            "wss_geom": float(((X_geom[mask] - centroids_geom[i]) ** 2).sum()),
            "wss_clr": float((dist ** 2).sum()),
            "mean_radius_clr": radius,
            "nearest_centroid_cluster": int(ids[j]),
            "nearest_centroid_dist_clr": nearest_dist,
            "nearest_dist_over_mean_radius": float(nearest_dist / radius) if radius > 0 else np.nan,
        })
    per_cluster = pd.DataFrame(rows)
    upper = dmat_clr[np.triu_indices(len(ids), 1)]
    summary = {
        "silhouette_exact": sil_mean,
        "pct_negative_silhouette": float((sil_all < 0).mean() * 100.0),
        "wss_geom": float(per_cluster["wss_geom"].sum()),
        "wss_clr": float(per_cluster["wss_clr"].sum()),
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "min_pairwise_centroid_dist_clr": float(upper.min()),
        "max_pairwise_centroid_dist_clr": float(upper.max()),
        "lowest_cluster_mean_silhouette": float(per_cluster["mean_silhouette"].min()),
        "min_nearest_dist_over_mean_radius": float(per_cluster["nearest_dist_over_mean_radius"].min()),
    }
    return per_cluster, summary


def summarize_ari_series(values: pd.Series) -> dict:
    q25 = float(values.quantile(0.25))
    q75 = float(values.quantile(0.75))
    return {
        "ari_mean": float(values.mean()),
        "ari_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "ari_min": float(values.min()),
        "ari_q25": q25,
        "ari_median": float(values.median()),
        "ari_q75": q75,
        "ari_max": float(values.max()),
        "ari_iqr": float(q75 - q25),
    }


def zero_pattern_label(counts: np.ndarray) -> np.ndarray:
    """Classify each school into exact zero-band pattern categories."""
    zero_mask = counts == 0
    n_zeros = zero_mask.sum(axis=1)
    out = np.empty(len(counts), dtype=object)
    for i in range(len(counts)):
        if n_zeros[i] == 0:
            out[i] = "zero_free"
        elif n_zeros[i] == 1:
            idx = int(np.flatnonzero(zero_mask[i])[0])
            out[i] = f"only_{BAND_SHORT[idx]}_zero"
        else:
            bands_z = "+".join(BAND_SHORT[j] for j in np.flatnonzero(zero_mask[i]))
            out[i] = f"multi_zero({bands_z})"
    return out


# -----------------------------------------------------------------------------
# Treatment Preparation for Experiment D
# -----------------------------------------------------------------------------
@dataclass
class TreatmentSpace:
    tid: str
    label: str
    population: str
    feature_geometry: str
    school_ids: np.ndarray
    counts: np.ndarray
    X_raw: np.ndarray
    X_geom: np.ndarray       # matrix passed to KMeans (5D CLR or 4D ILR)
    X_clr: np.ndarray        # 5D CLR coordinates (for geometric centers)
    positive_comp: np.ndarray
    df_meta: pd.DataFrame


def build_treatment_spaces(df_full: pd.DataFrame, P, zero_free_sample_df: pd.DataFrame | None) -> dict[str, TreatmentSpace]:
    """Construct all exact feature spaces for Experiment D without altering original files."""
    spaces: dict[str, TreatmentSpace] = {}
    basis = ilr_helmert_basis()

    # Primary sample n >= 12 (5,841 schools)
    d_adj = P.prepare_analysis_data(df_full, MIN_SCHOOL_SIZE, gbm_frac=0.65, gbm_adjust=True)
    ids_12 = d_adj.schools["school_id"].astype(str).to_numpy()
    pos_adj, _ = P.bayesian_multiplicative_zero_replacement(d_adj.count_matrix, frac=0.65, adjust=True)
    spaces["gbm_adj_true_f0.65"] = TreatmentSpace(
        tid="gbm_adj_true_f0.65",
        label="Original GBM (adjust=True, frac=0.65)",
        population="n>=12 (5,841)",
        feature_geometry="5D GBM-CLR",
        school_ids=ids_12,
        counts=d_adj.count_matrix,
        X_raw=d_adj.X_raw,
        X_geom=d_adj.X_clr,
        X_clr=d_adj.X_clr,
        positive_comp=pos_adj,
        df_meta=d_adj.schools.reset_index(drop=True),
    )

    # GBM adjust=False (5,841 schools)
    d_unadj = P.prepare_analysis_data(df_full, MIN_SCHOOL_SIZE, gbm_frac=0.65, gbm_adjust=False)
    pos_unadj, _ = P.bayesian_multiplicative_zero_replacement(d_unadj.count_matrix, frac=0.65, adjust=False)
    spaces["gbm_adj_false"] = TreatmentSpace(
        tid="gbm_adj_false",
        label="GBM Unadjusted (adjust=False)",
        population="n>=12 (5,841)",
        feature_geometry="5D GBM-CLR (unadjusted)",
        school_ids=ids_12,
        counts=d_unadj.count_matrix,
        X_raw=d_unadj.X_raw,
        X_geom=d_unadj.X_clr,
        X_clr=d_unadj.X_clr,
        positive_comp=pos_unadj,
        df_meta=d_unadj.schools.reset_index(drop=True),
    )

    # Fixed pseudocount 0.5 and 1.0 (5,841 schools)
    for pc, tid in [(0.5, "pseudocount_0.5"), (1.0, "pseudocount_1.0")]:
        pos_pc = closure(d_adj.count_matrix + pc)
        clr_pc = P.clr_transform(pos_pc)
        spaces[tid] = TreatmentSpace(
            tid=tid,
            label=f"Fixed Pseudocount (+{pc})",
            population="n>=12 (5,841)",
            feature_geometry=f"5D CLR (+{pc} pseudocount)",
            school_ids=ids_12,
            counts=d_adj.count_matrix,
            X_raw=d_adj.X_raw,
            X_geom=clr_pc,
            X_clr=clr_pc,
            positive_comp=pos_pc,
            df_meta=d_adj.schools.reset_index(drop=True),
        )

    # Zero-free ILR subset (3,747 schools)
    zf_mask = (d_adj.count_matrix > 0).all(axis=1)
    zf_ids = ids_12[zf_mask]
    zf_counts = d_adj.count_matrix[zf_mask]
    zf_raw = d_adj.X_raw[zf_mask]
    zf_clr = P.clr_transform(zf_raw)
    zf_ilr = zf_clr @ basis.T
    zf_meta = d_adj.schools.loc[zf_mask].reset_index(drop=True)

    # Verify against saved 04_zero_free_geometry/zero_free_sample.csv if available
    if zero_free_sample_df is not None:
        saved_zf_ids = zero_free_sample_df["school_id"].astype(str).to_numpy()
        assert np.array_equal(zf_ids, saved_zf_ids), "Zero-free school ID order mismatch!"
        saved_ilr = zero_free_sample_df[["ilr_1", "ilr_2", "ilr_3", "ilr_4"]].to_numpy()
        max_ilr_diff = float(np.max(np.abs(zf_ilr - saved_ilr)))
        if max_ilr_diff > 1e-10:
            raise ValueError(f"ILR coordinates differ from 04_zero_free_geometry by {max_ilr_diff}")

    spaces["zero_free_ilr"] = TreatmentSpace(
        tid="zero_free_ilr",
        label="Zero-Free Subset (4D Helmert ILR)",
        population="zero_free (3,747)",
        feature_geometry="4D Helmert ILR",
        school_ids=zf_ids,
        counts=zf_counts,
        X_raw=zf_raw,
        X_geom=zf_ilr,
        X_clr=zf_clr,
        positive_comp=zf_raw,
        df_meta=zf_meta,
    )

    # Sensitivity sample n >= 20 (5,407 schools)
    d_n20 = P.prepare_analysis_data(df_full, ALT_MIN_SCHOOL_SIZE, gbm_frac=0.65, gbm_adjust=True)
    ids_20 = d_n20.schools["school_id"].astype(str).to_numpy()
    pos_20, _ = P.bayesian_multiplicative_zero_replacement(d_n20.count_matrix, frac=0.65, adjust=True)
    spaces["n_ge_20_gbm_adj_true"] = TreatmentSpace(
        tid="n_ge_20_gbm_adj_true",
        label="Stricter n>=20 Sample (GBM adjust=True)",
        population="n>=20 (5,407)",
        feature_geometry="5D GBM-CLR (n>=20)",
        school_ids=ids_20,
        counts=d_n20.count_matrix,
        X_raw=d_n20.X_raw,
        X_geom=d_n20.X_clr,
        X_clr=d_n20.X_clr,
        positive_comp=pos_20,
        df_meta=d_n20.schools.reset_index(drop=True),
    )

    return spaces


# -----------------------------------------------------------------------------
# Main Experiment Pipeline
# -----------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    setup_logging(OUT_DIR)
    LOG.info("Starting Experiment 5: Model Selection & Clustering Stability")

    P = load_original_module()
    validation_rows: list[dict] = []

    def add_val(name: str, passed: bool, observed: str, expected: str) -> None:
        validation_rows.append({
            "check": name,
            "passed": bool(passed),
            "observed": str(observed),
            "expected": str(expected),
        })
        if not passed:
            LOG.error("VALIDATION FAILED [%s]: observed=%s expected=%s", name, observed, expected)
            raise AssertionError(f"Validation check failed: {name} (obs={observed}, exp={expected})")

    # -------------------------------------------------------------------------
    # 1. Repository Inspection & Alignment Verification
    # -------------------------------------------------------------------------
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset missing: {DATA_PATH}")
    df_full = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    add_val("raw_row_count", len(df_full) == EXPECTED_COUNTS["total_schools"], len(df_full), EXPECTED_COUNTS["total_schools"])
    add_val("unique_school_ids", df_full["school_id"].astype(str).is_unique, df_full["school_id"].nunique(), len(df_full))
    add_val("division_count", df_full["division"].nunique() == 44, df_full["division"].nunique(), 44)
    add_val("region_count", df_full["region"].nunique() == 5, df_full["region"].nunique(), 5)

    zf_sample_path = EXP04_DIR / "zero_free_sample.csv"
    zero_free_sample_df = pd.read_csv(zf_sample_path) if zf_sample_path.is_file() else None

    spaces = build_treatment_spaces(df_full, P, zero_free_sample_df)
    primary = spaces["gbm_adj_true_f0.65"]
    n_primary = len(primary.school_ids)
    add_val("primary_eligible_count", n_primary == EXPECTED_COUNTS["eligible_n12"], n_primary, EXPECTED_COUNTS["eligible_n12"])
    add_val("n20_eligible_count", len(spaces["n_ge_20_gbm_adj_true"].school_ids) == EXPECTED_COUNTS["eligible_n20"], len(spaces["n_ge_20_gbm_adj_true"].school_ids), EXPECTED_COUNTS["eligible_n20"])
    add_val("zero_free_count", len(spaces["zero_free_ilr"].school_ids) == EXPECTED_COUNTS["zero_free"], len(spaces["zero_free_ilr"].school_ids), EXPECTED_COUNTS["zero_free"])

    clr_row_err = float(np.max(np.abs(primary.X_clr.sum(axis=1))))
    add_val("primary_clr_row_sum_zero", clr_row_err < 1e-12, f"{clr_row_err:.3e}", "< 1e-12")

    # Verify saved original assignments alignment
    saved_assign_path = PRIMARY_RUN_DIR / "final" / "cluster_assignments.csv"
    saved_assign = pd.read_csv(saved_assign_path)
    saved_assign["school_id"] = saved_assign["school_id"].astype(str)
    add_val(
        "saved_assignments_id_alignment",
        np.array_equal(saved_assign["school_id"].to_numpy(), primary.school_ids),
        len(saved_assign),
        n_primary,
    )

    # Verify existing WSS table, candidate summary, and Exp 03 outputs
    saved_wss = pd.read_csv(WSS_RUN_DIR / "tables" / "wss_elbow_k1_k8.csv")
    saved_cand = pd.read_csv(CANDIDATE_K4_RUN_DIR / "candidate_k_evaluation" / "kmeans_clr" / "summary.csv")
    exp03_assign = pd.read_csv(EXP03_DIR / "school_assignments_all_treatments.csv")
    exp03_assign["school_id"] = exp03_assign["school_id"].astype(str)
    add_val(
        "exp03_id_alignment",
        np.array_equal(exp03_assign["school_id"].to_numpy(), primary.school_ids),
        len(exp03_assign),
        n_primary,
    )

    # -------------------------------------------------------------------------
    # 2. Experiment A — Repeat Model Selection (k=2..5 & WSS k=1..8)
    # -------------------------------------------------------------------------
    LOG.info("Running Experiment A: Repeat model selection on primary 5D GBM-CLR matrix...")
    wss_rows = []
    k_selection_rows = []
    primary_fits: dict[int, dict] = {}
    candidate_size_rows = []
    geometric_center_rows = []

    tss = float(((primary.X_clr - primary.X_clr.mean(axis=0)) ** 2).sum())
    prev_wss = None
    for k in ELBOW_KS:
        if k == 1:
            wss_k1 = tss
            n_iter_k1 = 2  # match sklearn KMeans(n_clusters=1)
            km1, conv1, emp1 = fit_kmeans_checked(primary.X_clr, 1, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            add_val("wss_k1_matches_tss", abs(float(km1.inertia_) - tss) < 1e-6, km1.inertia_, tss)
            wss_val = float(km1.inertia_)
            n_iter_val = int(km1.n_iter_)
        else:
            km, conv, emp = fit_kmeans_checked(primary.X_clr, k, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            add_val(f"primary_k{k}_converged_no_empty", conv and emp == 0, f"conv={conv},empty={emp}", "conv=True,empty=0")
            wss_val = float(km.inertia_)
            n_iter_val = int(km.n_iter_)
            if k in CANDIDATE_KS:
                labels_pres, _ = P.relabel_by_at_grade(km.labels_, primary.X_raw[:, P.AT_GRADE_IDX])
                per_c, overall_diag = cluster_geometry_diagnostics(primary.X_clr, labels_pres, primary.X_clr)
                wss_match = np.isclose(
                overall_diag["wss_clr"],
                wss_val,
                rtol=1e-6,
                atol=1e-8,
                )

                wss_rel_diff = (
                abs(overall_diag["wss_clr"] - wss_val)
                / max(abs(wss_val), 1.0)
                )

                add_val(
                    f"primary_k{k}_wss_matches_inertia",
                    bool(wss_match),
                    (
                     f"manual={overall_diag['wss_clr']:.12f}, "
                    f"inertia={wss_val:.12f}, "
                    f"relative_difference={wss_rel_diff:.3e}"
                          ),
                    "relative difference <= 1e-6",
                                    )
                primary_fits[k] = {
                    "model": km,
                    "raw_labels": km.labels_.copy(),
                    "labels": labels_pres,
                    "per_cluster": per_c,
                    "summary": overall_diag,
                    "n_iter": n_iter_val,
                    "converged": conv,
                    "empty_clusters": emp,
                }

        abs_red = np.nan if prev_wss is None else (prev_wss - wss_val)
        pct_red = np.nan if prev_wss is None else ((prev_wss - wss_val) / prev_wss * 100.0)
        wss_rows.append({
            "k": k,
            "n_schools": n_primary,
            "wss": wss_val,
            "wss_per_school": wss_val / n_primary,
            "abs_wss_reduction": abs_red,
            "pct_wss_reduction": pct_red,
            "explained_variance_pct": (1.0 - wss_val / tss) * 100.0,
            "n_iter": n_iter_val,
        })
        prev_wss = wss_val

    wss_df = pd.DataFrame(wss_rows)
    wss_monotonic = bool(all(wss_df["wss"].iloc[i] <= wss_df["wss"].iloc[i - 1] + 1e-9 for i in range(1, len(wss_df))))
    wss_df["monotonically_decreasing"] = wss_monotonic
    add_val("wss_monotonic_k1_k8", wss_monotonic, wss_monotonic, True)

    # Cross-check k=3 against saved final assignments and WSS against saved WSS table
    ari_saved_k3 = float(adjusted_rand_score(saved_assign["cluster_presented"].to_numpy(), primary_fits[3]["labels"]))
    exact_saved_k3 = bool(np.array_equal(saved_assign["cluster_presented"].to_numpy(), primary_fits[3]["labels"]))
    add_val("reproduce_saved_k3_assignments", ari_saved_k3 == 1.0 and exact_saved_k3, f"ARI={ari_saved_k3},exact={exact_saved_k3}", "ARI=1.0,exact=True")

    max_wss_diff = float(np.max(np.abs(wss_df["wss"].to_numpy() - saved_wss["WSS"].to_numpy())))
    add_val("reproduce_saved_wss_k1_k8", max_wss_diff < 1e-4, f"{max_wss_diff:.3e}", "< 1e-4")

    for k in [3, 4, 5]:
        row_saved = saved_cand.loc[saved_cand["k"] == k].iloc[0]
        sil_diff = abs(primary_fits[k]["summary"]["silhouette_exact"] - float(row_saved["silhouette_clr_exact"]))
        add_val(f"reproduce_saved_cand_k{k}_silhouette", sil_diff < 1e-6, f"{sil_diff:.3e}", "< 1e-6")

    # Populate k_selection_metrics.csv, candidate_cluster_sizes.csv, candidate_geometric_centers.csv for primary KMeans
    z_pat_primary = zero_pattern_label(primary.counts)
    for k in CANDIDATE_KS:
        fit_info = primary_fits[k]
        labels = fit_info["labels"]
        per_c = fit_info["per_cluster"]
        s = fit_info["summary"]
        sizes_sorted = per_c.sort_values("cluster")["school_count"].tolist()
        props_sorted = per_c.sort_values("cluster")["school_pct"].tolist()

        k_selection_rows.append({
            "k": k,
            "n_schools": n_primary,
            "silhouette_exact": s["silhouette_exact"],
            "pct_negative_silhouette": s["pct_negative_silhouette"],
            "wss": s["wss_clr"],
            "wss_per_school": s["wss_clr"] / n_primary,
            "calinski_harabasz": s["calinski_harabasz"],
            "davies_bouldin": s["davies_bouldin"],
            "n_iter": fit_info["n_iter"],
            "converged": fit_info["converged"],
            "empty_clusters": fit_info["empty_clusters"],
            "smallest_cluster_n": int(per_c["school_count"].min()),
            "smallest_cluster_pct": float(per_c["school_pct"].min()),
            "largest_cluster_n": int(per_c["school_count"].max()),
            "largest_cluster_pct": float(per_c["school_pct"].max()),
            "cluster_sizes_asc_agl": "|".join(str(x) for x in sizes_sorted),
            "cluster_proportions_pct_asc_agl": "|".join(f"{x:.2f}" for x in props_sorted),
            "min_pairwise_centroid_dist_clr": s["min_pairwise_centroid_dist_clr"],
            "max_pairwise_centroid_dist_clr": s["max_pairwise_centroid_dist_clr"],
            "lowest_cluster_mean_silhouette": s["lowest_cluster_mean_silhouette"],
            "min_nearest_dist_over_mean_radius": s["min_nearest_dist_over_mean_radius"],
        })

        for _, crow in per_c.iterrows():
            c = int(crow["cluster"])
            mask = labels == c
            clr_mean = primary.X_clr[mask].mean(axis=0)
            geom_center = geo_center_from_clr(clr_mean) * 100.0
            arith_mean = primary.X_raw[mask].mean(axis=0) * 100.0
            n_tt = primary.df_meta["n_test_takers"].to_numpy()[mask]
            n_zc = int((primary.counts[mask] == 0).any(axis=1).sum())

            candidate_size_rows.append({
                "model_or_treatment": "primary_kmeans_clr",
                "population": primary.population,
                "n_schools_total": n_primary,
                "k": k,
                "cluster_presented": c,
                "school_count": int(mask.sum()),
                "school_pct": float(mask.mean() * 100.0),
                "test_taker_count": int(n_tt.sum()),
                "test_taker_pct": float(n_tt.sum() / primary.df_meta["n_test_takers"].sum() * 100.0),
                "zero_containing_count": n_zc,
                "zero_containing_pct": float(n_zc / mask.sum() * 100.0),
                "mean_n_test_takers": float(n_tt.mean()),
                "median_n_test_takers": float(np.median(n_tt)),
            })

            geometric_center_rows.append({
                "model_or_treatment": "primary_kmeans_clr",
                "population": primary.population,
                "k": k,
                "cluster_presented": c,
                "school_count": int(mask.sum()),
                "school_pct": float(mask.mean() * 100.0),
                "geom_center_LE_pct": float(geom_center[0]),
                "geom_center_HE_pct": float(geom_center[1]),
                "geom_center_D_pct": float(geom_center[2]),
                "geom_center_T_pct": float(geom_center[3]),
                "geom_center_AGL_pct": float(geom_center[4]),
                "clr_centroid_LE": float(clr_mean[0]),
                "clr_centroid_HE": float(clr_mean[1]),
                "clr_centroid_D": float(clr_mean[2]),
                "clr_centroid_T": float(clr_mean[3]),
                "clr_centroid_AGL": float(clr_mean[4]),
                "arith_mean_LE_pct": float(arith_mean[0]),
                "arith_mean_HE_pct": float(arith_mean[1]),
                "arith_mean_D_pct": float(arith_mean[2]),
                "arith_mean_T_pct": float(arith_mean[3]),
                "arith_mean_AGL_pct": float(arith_mean[4]),
                "cluster_mean_silhouette": float(crow["mean_silhouette"]),
                "pct_negative_silhouette": float(crow["pct_negative_silhouette"]),
                "nearest_centroid_dist_clr": float(crow["nearest_centroid_dist_clr"]),
                "nearest_dist_over_mean_radius": float(crow["nearest_dist_over_mean_radius"]),
            })

    # -------------------------------------------------------------------------
    # 3. Experiment B — Full-data Repeated Initialization
    # -------------------------------------------------------------------------
    LOG.info("Running Experiment B: Full-data repeated initialization (n_init=20 x 30 seeds + n_init=1 diagnostics)...")
    init_rows = []
    init_cluster_recovery: dict[tuple[str, int], list[dict[int, float]]] = {}

    init_configs = [
        ("n_init_20_full_config", "30_seeds_100_to_129", N_INIT_FULL, INIT_SEEDS_30),
        ("n_init_1_diagnostic", "30_seeds_100_to_129", 1, INIT_SEEDS_30),
        ("n_init_1_diagnostic", "original_10_seeds", 1, ORIGINAL_SINGLE_INIT_SEEDS),
    ]

    for mode, seed_set, n_init_val, seed_list in init_configs:
        for k in CANDIDATE_KS:
            ref_labels = primary_fits[k]["labels"]
            ref_wss = primary_fits[k]["summary"]["wss_clr"]
            ref_centroids_clr = np.vstack([primary.X_clr[ref_labels == c].mean(axis=0) for c in range(1, k + 1)])
            key = (f"{mode}__{seed_set}", k)
            init_cluster_recovery[key] = []

            for seed in seed_list:
                km, conv, emp = fit_kmeans_checked(primary.X_clr, k, n_init=n_init_val, random_state=seed)
                aligned, mapping, agree = hungarian_match_labels(ref_labels, km.labels_)
                jaccards = per_cluster_jaccards(ref_labels, aligned, list(range(1, k + 1)))
                init_cluster_recovery[key].append(jaccards)

                ari = float(adjusted_rand_score(ref_labels, km.labels_))
                sil = float(silhouette_score(primary.X_clr, km.labels_, metric="euclidean"))
                wss_val = float(km.inertia_)

                # Matched CLR centroids & geometric centers
                matched_centroids_clr = np.vstack([
                    primary.X_clr[aligned == c].mean(axis=0) if (aligned == c).any() else np.full(5, np.nan)
                    for c in range(1, k + 1)
                ])
                centroid_shifts = np.linalg.norm(matched_centroids_clr - ref_centroids_clr, axis=1)
                matched_sizes = [int((aligned == c).sum()) for c in range(1, k + 1)]
                pres_labels, _ = P.relabel_by_at_grade(km.labels_, primary.X_raw[:, P.AT_GRADE_IDX])
                asc_sizes = [int((pres_labels == c).sum()) for c in range(1, k + 1)]
                geom_centers = {
                    f"C{c}": np.round(geo_center_from_clr(matched_centroids_clr[c - 1]) * 100.0, 4).tolist()
                    for c in range(1, k + 1)
                }

                init_rows.append({
                    "mode": mode,
                    "seed_set": seed_set,
                    "k": k,
                    "seed": seed,
                    "n_init": n_init_val,
                    "n_schools": n_primary,
                    "ari_vs_primary": ari,
                    "matched_agreement_vs_primary": agree,
                    "silhouette_exact": sil,
                    "wss": wss_val,
                    "wss_diff_vs_primary": wss_val - ref_wss,
                    "wss_ratio_vs_primary": wss_val / ref_wss,
                    "n_iter": int(km.n_iter_),
                    "converged": conv,
                    "empty_clusters": emp,
                    "cluster_sizes_matched_to_primary": "|".join(str(x) for x in matched_sizes),
                    "cluster_sizes_asc_agl": "|".join(str(x) for x in asc_sizes),
                    "smallest_cluster_n": int(min(asc_sizes)),
                    "smallest_cluster_pct": float(min(asc_sizes) / n_primary * 100.0),
                    "max_clr_centroid_shift_vs_primary": float(np.nanmax(centroid_shifts)),
                    "min_matched_cluster_jaccard": float(min(jaccards.values())),
                    "matched_cluster_jaccards_json": json.dumps({f"C{c}": round(v, 5) for c, v in jaccards.items()}),
                    "geom_centers_pct_json": json.dumps(geom_centers),
                })

    init_df = pd.DataFrame(init_rows)
    init_summary_rows = []
    for (mode, seed_set, k), grp in init_df.groupby(["mode", "seed_set", "k"], sort=False):
        ari_stats = summarize_ari_series(grp["ari_vs_primary"])
        init_summary_rows.append({
            "mode": mode,
            "seed_set": seed_set,
            "k": int(k),
            "n_runs": int(len(grp)),
            "n_init": int(grp["n_init"].iloc[0]),
            **ari_stats,
            "exact_partition_matches": int((grp["ari_vs_primary"] >= 1.0 - 1e-12).sum()),
            "matched_agreement_mean": float(grp["matched_agreement_vs_primary"].mean()),
            "matched_agreement_min": float(grp["matched_agreement_vs_primary"].min()),
            "wss_mean": float(grp["wss"].mean()),
            "wss_sd": float(grp["wss"].std(ddof=1)),
            "wss_min": float(grp["wss"].min()),
            "wss_max": float(grp["wss"].max()),
            "silhouette_mean": float(grp["silhouette_exact"].mean()),
            "silhouette_min": float(grp["silhouette_exact"].min()),
            "silhouette_max": float(grp["silhouette_exact"].max()),
            "min_matched_cluster_jaccard_mean": float(grp["min_matched_cluster_jaccard"].mean()),
            "min_matched_cluster_jaccard_min": float(grp["min_matched_cluster_jaccard"].min()),
            "any_empty_clusters": bool((grp["empty_clusters"] > 0).any()),
            "any_convergence_warnings": bool((~grp["converged"]).any()),
        })
    init_summary_df = pd.DataFrame(init_summary_rows)

    # Cross-check original 10-seed n_init=1 against prompt/saved values
    for k, expected_mean in [(3, 0.99766), (4, 0.69090), (5, 0.63194)]:
        obs = float(
            init_summary_df.loc[
                (init_summary_df["mode"] == "n_init_1_diagnostic")
                & (init_summary_df["seed_set"] == "original_10_seeds")
                & (init_summary_df["k"] == k),
                "ari_mean",
            ].iloc[0]
        )
        add_val(f"reproduce_single_init_k{k}_mean_ari", abs(obs - expected_mean) < 1e-4, f"{obs:.5f}", f"{expected_mean:.5f}")

    # -------------------------------------------------------------------------
    # 4. Experiment C — Repeated 80% Resampling
    # -------------------------------------------------------------------------
    LOG.info("Running Experiment C: 30 repeated 80%% subsamples without replacement...")
    sample_n = int(round(n_primary * RESAMPLE_FRACTION))
    rng = np.random.default_rng(RESAMPLE_RNG_SEED)
    subsample_indices: list[np.ndarray] = []
    subsample_clr_list: list[np.ndarray] = []
    subsample_manifest_rows = []
    sampled_id_matrix = np.empty((RESAMPLE_REPEATS, sample_n), dtype=object)

    for rep in range(RESAMPLE_REPEATS):
        idx = np.sort(rng.choice(n_primary, size=sample_n, replace=False))
        subsample_indices.append(idx)
        sampled_ids = primary.school_ids[idx]
        sampled_id_matrix[rep] = sampled_ids
        replaced_sub, _ = P.bayesian_multiplicative_zero_replacement(
            primary.counts[idx], frac=0.65, adjust=True
        )
        sub_clr = P.clr_transform(replaced_sub)
        subsample_clr_list.append(sub_clr)
        subsample_manifest_rows.append({
            "repeat": rep + 1,
            "rng_seed": RESAMPLE_RNG_SEED,
            "sample_n": sample_n,
            "resampling_fraction": RESAMPLE_FRACTION,
            "school_ids_sha256": hashlib.sha256(",".join(sampled_ids).encode("utf-8")).hexdigest(),
        })

    # Save sampled school IDs & manifest for full reproducibility
    np.savez_compressed(
        OUT_DIR / "resampling_sampled_school_ids.npz",
        sampled_school_ids=sampled_id_matrix,
        subsample_indices=np.vstack(subsample_indices),
    )
    save_csv(pd.DataFrame(subsample_manifest_rows), OUT_DIR / "resampling_subsample_manifest.csv")

    resampling_rows = []
    resampling_cluster_jaccards: dict[int, list[dict[int, float]]] = {k: [] for k in RESAMPLING_KS}
    resampling_cluster_sizes_matched: dict[int, list[dict[int, int]]] = {k: [] for k in RESAMPLING_KS}

    for k in RESAMPLING_KS:
        ref_labels = primary_fits[k]["labels"]
        for rep in range(RESAMPLE_REPEATS):
            idx = subsample_indices[rep]
            sub_clr = subsample_clr_list[rep]
            ref_shared = ref_labels[idx]
            add_val(f"resampling_k{k}_rep{rep+1}_size", len(idx) == sample_n, len(idx), sample_n)

            # Fit on subsample with re-estimated GBM (primary pipeline protocol)
            km_sub, conv_sub, emp_sub = fit_kmeans_checked(sub_clr, k, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            ari_shared = float(adjusted_rand_score(ref_shared, km_sub.labels_))
            aligned, _, agree_shared = hungarian_match_labels(ref_shared, km_sub.labels_)
            jaccards = per_cluster_jaccards(ref_shared, aligned, list(range(1, k + 1)))
            resampling_cluster_jaccards[k].append(jaccards)

            matched_sizes = {c: int((aligned == c).sum()) for c in range(1, k + 1)}
            resampling_cluster_sizes_matched[k].append(matched_sizes)

            pres_sub, _ = P.relabel_by_at_grade(km_sub.labels_, primary.X_raw[idx, P.AT_GRADE_IDX])
            asc_sizes = [int((pres_sub == c).sum()) for c in range(1, k + 1)]
            sil_sub = float(silhouette_score(sub_clr, km_sub.labels_, metric="euclidean"))

            # Secondary diagnostic: fit on sliced full-sample CLR (isolates KMeans from GBM re-estimation)
            km_fixed, _, _ = fit_kmeans_checked(primary.X_clr[idx], k, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            ari_fixed_clr = float(adjusted_rand_score(ref_shared, km_fixed.labels_))

            resampling_rows.append({
                "k": k,
                "repeat": rep + 1,
                "rng_seed": RESAMPLE_RNG_SEED,
                "kmeans_seed": PRIMARY_SEED,
                "n_init": N_INIT_FULL,
                "sample_n": sample_n,
                "resampling_fraction": RESAMPLE_FRACTION,
                "ari_vs_full_on_shared": ari_shared,
                "ari_vs_full_fixed_clr_diagnostic": ari_fixed_clr,
                "matched_agreement_on_shared": agree_shared,
                "subsample_silhouette_exact": sil_sub,
                "subsample_wss": float(km_sub.inertia_),
                "n_iter": int(km_sub.n_iter_),
                "converged": conv_sub,
                "empty_clusters": emp_sub,
                "cluster_sizes_matched_to_full": "|".join(str(matched_sizes[c]) for c in range(1, k + 1)),
                "cluster_sizes_asc_agl": "|".join(str(x) for x in asc_sizes),
                "smallest_cluster_n": int(min(asc_sizes)),
                "smallest_cluster_pct": float(min(asc_sizes) / sample_n * 100.0),
                "largest_cluster_n": int(max(asc_sizes)),
                "largest_cluster_pct": float(max(asc_sizes) / sample_n * 100.0),
                "unusually_small_lt_2pct": bool(min(asc_sizes) / sample_n * 100.0 < 2.0),
                "min_matched_cluster_jaccard": float(min(jaccards.values())),
                "matched_cluster_jaccards_json": json.dumps({f"C{c}": round(v, 5) for c, v in jaccards.items()}),
            })

    resampling_df = pd.DataFrame(resampling_rows)
    resampling_summary_rows = []
    for k, grp in resampling_df.groupby("k"):
        k_int = int(k)
        ari_stats = summarize_ari_series(grp["ari_vs_full_on_shared"])
        # Per-cluster Jaccard summary
        j_summary = {}
        for c in range(1, k_int + 1):
            vals = [d[c] for d in resampling_cluster_jaccards[k_int]]
            s_vals = [d[c] for d in resampling_cluster_sizes_matched[k_int]]
            j_summary[f"C{c}_jaccard_median"] = round(float(np.median(vals)), 4)
            j_summary[f"C{c}_jaccard_min"] = round(float(np.min(vals)), 4)
            j_summary[f"C{c}_size_median"] = int(np.median(s_vals))
            j_summary[f"C{c}_size_min"] = int(np.min(s_vals))

        resampling_summary_rows.append({
            "k": k_int,
            "is_primary_candidate_k": k_int in (3, 4, 5),
            "n_repeats": int(len(grp)),
            "sample_n": sample_n,
            "resampling_fraction": RESAMPLE_FRACTION,
            **ari_stats,
            "ari_fixed_clr_mean": float(grp["ari_vs_full_fixed_clr_diagnostic"].mean()),
            "ari_fixed_clr_min": float(grp["ari_vs_full_fixed_clr_diagnostic"].min()),
            "matched_agreement_mean": float(grp["matched_agreement_on_shared"].mean()),
            "matched_agreement_min": float(grp["matched_agreement_on_shared"].min()),
            "smallest_cluster_n_min": int(grp["smallest_cluster_n"].min()),
            "smallest_cluster_n_median": float(grp["smallest_cluster_n"].median()),
            "smallest_cluster_n_max": int(grp["smallest_cluster_n"].max()),
            "smallest_cluster_pct_min": float(grp["smallest_cluster_pct"].min()),
            "smallest_cluster_pct_median": float(grp["smallest_cluster_pct"].median()),
            "smallest_cluster_pct_max": float(grp["smallest_cluster_pct"].max()),
            "empty_cluster_runs": int((grp["empty_clusters"] > 0).sum()),
            "unusually_small_cluster_runs_lt_2pct": int(grp["unusually_small_lt_2pct"].sum()),
            "min_matched_cluster_jaccard_mean": float(grp["min_matched_cluster_jaccard"].mean()),
            "min_matched_cluster_jaccard_min": float(grp["min_matched_cluster_jaccard"].min()),
            "per_cluster_survival_json": json.dumps(j_summary),
        })
    resampling_summary_df = pd.DataFrame(resampling_summary_rows)

    for k, expected_mean in [(3, 0.97835), (4, 0.97220), (5, 0.90250)]:
        obs = float(resampling_summary_df.loc[resampling_summary_df["k"] == k, "ari_mean"].iloc[0])
        add_val(f"reproduce_resampling_k{k}_mean_ari", abs(obs - expected_mean) < 1e-4, f"{obs:.5f}", f"{expected_mean:.5f}")

    # -------------------------------------------------------------------------
    # 5. Experiment E — Ward Hierarchical Clustering Comparison
    # -------------------------------------------------------------------------
    LOG.info("Running Experiment E: Ward hierarchical clustering on primary 5D GBM-CLR matrix...")
    ward_tree = linkage(primary.X_clr, method="ward", metric="euclidean")
    ward_rows = []
    ward_fits: dict[int, np.ndarray] = {}

    for k in CANDIDATE_KS:
        raw_w = cut_tree(ward_tree, n_clusters=[k]).ravel().astype(int)
        labels_w, _ = P.relabel_by_at_grade(raw_w, primary.X_raw[:, P.AT_GRADE_IDX])
        ward_fits[k] = labels_w
        per_w, diag_w = cluster_geometry_diagnostics(primary.X_clr, labels_w, primary.X_clr)

        km_labels = primary_fits[k]["labels"]
        km_diag = primary_fits[k]["summary"]
        ari_wk = float(adjusted_rand_score(labels_w, km_labels))
        aligned_w, _, agree_wk = hungarian_match_labels(km_labels, labels_w)
        jacc_wk = per_cluster_jaccards(km_labels, aligned_w, list(range(1, k + 1)))
        # Identify smallest KMeans cluster id
        km_sizes = {c: int((km_labels == c).sum()) for c in range(1, k + 1)}
        smallest_km_c = min(km_sizes, key=km_sizes.get)

        sizes_w = per_w.sort_values("cluster")["school_count"].tolist()
        props_w = per_w.sort_values("cluster")["school_pct"].tolist()

        ward_rows.append({
            "k": k,
            "n_schools": n_primary,
            "ward_silhouette_exact": diag_w["silhouette_exact"],
            "ward_pct_negative_silhouette": diag_w["pct_negative_silhouette"],
            "ward_wss": diag_w["wss_clr"],
            "ward_calinski_harabasz": diag_w["calinski_harabasz"],
            "ward_davies_bouldin": diag_w["davies_bouldin"],
            "ward_cluster_sizes_asc_agl": "|".join(str(x) for x in sizes_w),
            "ward_cluster_proportions_pct": "|".join(f"{x:.2f}" for x in props_w),
            "ward_smallest_cluster_n": int(per_w["school_count"].min()),
            "ward_smallest_cluster_pct": float(per_w["school_pct"].min()),
            "ward_largest_cluster_pct": float(per_w["school_pct"].max()),
            "kmeans_silhouette_exact": km_diag["silhouette_exact"],
            "kmeans_wss": km_diag["wss_clr"],
            "kmeans_smallest_cluster_pct": float(primary_fits[k]["per_cluster"]["school_pct"].min()),
            "ari_ward_vs_kmeans": ari_wk,
            "matched_agreement_ward_vs_kmeans": agree_wk,
            "smallest_kmeans_cluster_ward_jaccard": float(jacc_wk[smallest_km_c]),
        })

        for _, crow in per_w.iterrows():
            c = int(crow["cluster"])
            mask = labels_w == c
            clr_mean = primary.X_clr[mask].mean(axis=0)
            geom_center = geo_center_from_clr(clr_mean) * 100.0
            arith_mean = primary.X_raw[mask].mean(axis=0) * 100.0
            n_tt = primary.df_meta["n_test_takers"].to_numpy()[mask]
            n_zc = int((primary.counts[mask] == 0).any(axis=1).sum())

            candidate_size_rows.append({
                "model_or_treatment": "ward_clr",
                "population": primary.population,
                "n_schools_total": n_primary,
                "k": k,
                "cluster_presented": c,
                "school_count": int(mask.sum()),
                "school_pct": float(mask.mean() * 100.0),
                "test_taker_count": int(n_tt.sum()),
                "test_taker_pct": float(n_tt.sum() / primary.df_meta["n_test_takers"].sum() * 100.0),
                "zero_containing_count": n_zc,
                "zero_containing_pct": float(n_zc / mask.sum() * 100.0),
                "mean_n_test_takers": float(n_tt.mean()),
                "median_n_test_takers": float(np.median(n_tt)),
            })

            geometric_center_rows.append({
                "model_or_treatment": "ward_clr",
                "population": primary.population,
                "k": k,
                "cluster_presented": c,
                "school_count": int(mask.sum()),
                "school_pct": float(mask.mean() * 100.0),
                "geom_center_LE_pct": float(geom_center[0]),
                "geom_center_HE_pct": float(geom_center[1]),
                "geom_center_D_pct": float(geom_center[2]),
                "geom_center_T_pct": float(geom_center[3]),
                "geom_center_AGL_pct": float(geom_center[4]),
                "clr_centroid_LE": float(clr_mean[0]),
                "clr_centroid_HE": float(clr_mean[1]),
                "clr_centroid_D": float(clr_mean[2]),
                "clr_centroid_T": float(clr_mean[3]),
                "clr_centroid_AGL": float(clr_mean[4]),
                "arith_mean_LE_pct": float(arith_mean[0]),
                "arith_mean_HE_pct": float(arith_mean[1]),
                "arith_mean_D_pct": float(arith_mean[2]),
                "arith_mean_T_pct": float(arith_mean[3]),
                "arith_mean_AGL_pct": float(arith_mean[4]),
                "cluster_mean_silhouette": float(crow["mean_silhouette"]),
                "pct_negative_silhouette": float(crow["pct_negative_silhouette"]),
                "nearest_centroid_dist_clr": float(crow["nearest_centroid_dist_clr"]),
                "nearest_dist_over_mean_radius": float(crow["nearest_dist_over_mean_radius"]),
            })

    ward_df = pd.DataFrame(ward_rows)
    for k, expected_ari in [(3, 0.76827), (4, 0.76424), (5, 0.42332)]:
        obs = float(ward_df.loc[ward_df["k"] == k, "ari_ward_vs_kmeans"].iloc[0])
        add_val(f"reproduce_ward_ari_k{k}", abs(obs - expected_ari) < 1e-4, f"{obs:.5f}", f"{expected_ari:.5f}")

    # -------------------------------------------------------------------------
    # 6. Experiment D — Alternative Zero-Treatment Model Selection
    # -------------------------------------------------------------------------
    LOG.info("Running Experiment D: Alternative zero-treatment model selection (k=2..5)...")
    treatment_order = [
        "gbm_adj_true_f0.65",
        "gbm_adj_false",
        "pseudocount_0.5",
        "pseudocount_1.0",
        "zero_free_ilr",
        "n_ge_20_gbm_adj_true",
    ]
    treatment_labels_map: dict[tuple[str, int], pd.Series] = {}
    replacement_rows = []
    treatment_wss_rows = []

    for tid in treatment_order:
        sp = spaces[tid]
        n_t = len(sp.school_ids)
        LOG.info("  Evaluating treatment: %s (n=%d, geom=%s)", tid, n_t, sp.feature_geometry)

        # Own-geometry WSS curve for k = 1..8
        prev_w = None
        for k_w in ELBOW_KS:
            km_w, _, _ = fit_kmeans_checked(sp.X_geom, k_w, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            w_val = float(km_w.inertia_)
            treatment_wss_rows.append({
                "treatment": tid,
                "population": sp.population,
                "feature_geometry": sp.feature_geometry,
                "k": k_w,
                "wss_own_geometry": w_val,
                "wss_per_school_own_geometry": w_val / n_t,
                "pct_reduction_within_treatment": np.nan if prev_w is None else (prev_w - w_val) / prev_w * 100.0,
            })
            prev_w = w_val

        # Full k=2..5 evaluation + 30-seed init stability + 30-repeat resampling stability
        sample_n_t = int(round(n_t * RESAMPLE_FRACTION))
        rng_t = np.random.default_rng(RESAMPLE_RNG_SEED)
        t_sub_indices = [np.sort(rng_t.choice(n_t, size=sample_n_t, replace=False)) for _ in range(RESAMPLE_REPEATS)]
        # Precompute subsample feature matrices (re-estimate GBM inside subsample when GBM treatment)
        t_sub_geom = []
        basis = ilr_helmert_basis()
        for idx in t_sub_indices:
            if tid == "gbm_adj_true_f0.65":
                rep_p, _ = P.bayesian_multiplicative_zero_replacement(sp.counts[idx], frac=0.65, adjust=True)
                t_sub_geom.append(P.clr_transform(rep_p))
            elif tid == "gbm_adj_false":
                rep_p, _ = P.bayesian_multiplicative_zero_replacement(sp.counts[idx], frac=0.65, adjust=False)
                t_sub_geom.append(P.clr_transform(rep_p))
            elif tid == "n_ge_20_gbm_adj_true":
                rep_p, _ = P.bayesian_multiplicative_zero_replacement(sp.counts[idx], frac=0.65, adjust=True)
                t_sub_geom.append(P.clr_transform(rep_p))
            elif tid in ("pseudocount_0.5", "pseudocount_1.0", "zero_free_ilr"):
                t_sub_geom.append(sp.X_geom[idx])
            else:
                raise ValueError(f"Unknown treatment {tid}")

        for k in CANDIDATE_KS:
            km, conv, emp = fit_kmeans_checked(sp.X_geom, k, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
            labels_pres, _ = P.relabel_by_at_grade(km.labels_, sp.X_raw[:, P.AT_GRADE_IDX])
            s_series = pd.Series(labels_pres, index=sp.school_ids, name=f"{tid}_k{k}")
            treatment_labels_map[(tid, k)] = s_series

            per_c, diag = cluster_geometry_diagnostics(sp.X_geom, labels_pres, sp.X_clr)

            # 30-seed n_init=20 stability within treatment
            seed_aris = []
            for seed in INIT_SEEDS_30:
                km_s, _, _ = fit_kmeans_checked(sp.X_geom, k, n_init=N_INIT_FULL, random_state=seed)
                seed_aris.append(float(adjusted_rand_score(labels_pres, km_s.labels_)))

            # 30-repeat 80% resampling stability within treatment
            resamp_aris = []
            for rep in range(RESAMPLE_REPEATS):
                idx = t_sub_indices[rep]
                km_r, _, _ = fit_kmeans_checked(t_sub_geom[rep], k, n_init=N_INIT_FULL, random_state=PRIMARY_SEED)
                resamp_aris.append(float(adjusted_rand_score(labels_pres[idx], km_r.labels_)))

            # Compare against primary on identical school IDs
            prim_series = pd.Series(primary_fits[k]["labels"], index=primary.school_ids)
            common_ids = prim_series.index.intersection(s_series.index)
            prim_aligned = prim_series.loc[common_ids].to_numpy()
            t_aligned_raw = s_series.loc[common_ids].to_numpy()
            ari_vs_prim = float(adjusted_rand_score(prim_aligned, t_aligned_raw))
            matched_t, _, agree_vs_prim = hungarian_match_labels(prim_aligned, t_aligned_raw)

            # Profile differences on shared school IDs after optimal cluster matching
            prim_mask_common = np.isin(primary.school_ids, common_ids)
            t_mask_common = np.isin(sp.school_ids, common_ids)
            # Reindex to exact common_ids order
            prim_raw_common = pd.DataFrame(primary.X_raw, index=primary.school_ids).loc[common_ids].to_numpy()
            t_clr_common = pd.DataFrame(sp.X_clr, index=sp.school_ids).loc[common_ids].to_numpy()
            t_raw_common = pd.DataFrame(sp.X_raw, index=sp.school_ids).loc[common_ids].to_numpy()
            prim_clr_common = pd.DataFrame(primary.X_clr, index=primary.school_ids).loc[common_ids].to_numpy()

            max_arith_shift = 0.0
            max_geom_shift = 0.0
            for c in range(1, k + 1):
                pm = prim_aligned == c
                tm = matched_t == c
                if pm.any() and tm.any():
                    a_diff = np.max(np.abs(prim_raw_common[pm].mean(axis=0) - t_raw_common[tm].mean(axis=0))) * 100.0
                    g_p = geo_center_from_clr(prim_clr_common[pm].mean(axis=0)) * 100.0
                    g_t = geo_center_from_clr(t_clr_common[tm].mean(axis=0)) * 100.0
                    g_diff = np.max(np.abs(g_p - g_t))
                    max_arith_shift = max(max_arith_shift, float(a_diff))
                    max_geom_shift = max(max_geom_shift, float(g_diff))

            sizes_sorted = per_c.sort_values("cluster")["school_count"].tolist()
            props_sorted = per_c.sort_values("cluster")["school_pct"].tolist()

            replacement_rows.append({
                "treatment": tid,
                "treatment_label": sp.label,
                "population": sp.population,
                "feature_geometry": sp.feature_geometry,
                "n_schools": n_t,
                "k": k,
                "native_silhouette": diag["silhouette_exact"],
                "pct_negative_silhouette": diag["pct_negative_silhouette"],
                "wss_own_geometry": diag["wss_geom"],
                "wss_per_school_own_geometry": diag["wss_geom"] / n_t,
                "calinski_harabasz_own_geometry": diag["calinski_harabasz"],
                "davies_bouldin_own_geometry": diag["davies_bouldin"],
                "cluster_sizes_asc_agl": "|".join(str(x) for x in sizes_sorted),
                "cluster_proportions_pct": "|".join(f"{x:.2f}" for x in props_sorted),
                "smallest_cluster_n": int(per_c["school_count"].min()),
                "smallest_cluster_pct": float(per_c["school_pct"].min()),
                "largest_cluster_pct": float(per_c["school_pct"].max()),
                "init_n20_ari_mean": float(np.mean(seed_aris)),
                "init_n20_ari_sd": float(np.std(seed_aris, ddof=1)),
                "init_n20_ari_min": float(np.min(seed_aris)),
                "resampling_ari_mean": float(np.mean(resamp_aris)),
                "resampling_ari_sd": float(np.std(resamp_aris, ddof=1)),
                "resampling_ari_min": float(np.min(resamp_aris)),
                "shared_n_vs_primary": int(len(common_ids)),
                "ari_vs_primary_same_k": ari_vs_prim,
                "matched_agreement_vs_primary_same_k": agree_vs_prim,
                "max_abs_arith_profile_diff_pp": max_arith_shift,
                "max_abs_geom_profile_diff_pp": max_geom_shift,
                "converged": conv,
                "empty_clusters": emp,
            })

            # Add cluster sizes and geometric centers for alternative treatments (skip primary already added)
            if tid != "gbm_adj_true_f0.65":
                for _, crow in per_c.iterrows():
                    c = int(crow["cluster"])
                    mask = labels_pres == c
                    clr_mean = sp.X_clr[mask].mean(axis=0)
                    geom_center = geo_center_from_clr(clr_mean) * 100.0
                    arith_mean = sp.X_raw[mask].mean(axis=0) * 100.0
                    n_tt = sp.df_meta["n_test_takers"].to_numpy()[mask]
                    n_zc = int((sp.counts[mask] == 0).any(axis=1).sum())

                    candidate_size_rows.append({
                        "model_or_treatment": tid,
                        "population": sp.population,
                        "n_schools_total": n_t,
                        "k": k,
                        "cluster_presented": c,
                        "school_count": int(mask.sum()),
                        "school_pct": float(mask.mean() * 100.0),
                        "test_taker_count": int(n_tt.sum()),
                        "test_taker_pct": float(n_tt.sum() / sp.df_meta["n_test_takers"].sum() * 100.0),
                        "zero_containing_count": n_zc,
                        "zero_containing_pct": float(n_zc / mask.sum() * 100.0),
                        "mean_n_test_takers": float(n_tt.mean()),
                        "median_n_test_takers": float(np.median(n_tt)),
                    })

                    geometric_center_rows.append({
                        "model_or_treatment": tid,
                        "population": sp.population,
                        "k": k,
                        "cluster_presented": c,
                        "school_count": int(mask.sum()),
                        "school_pct": float(mask.mean() * 100.0),
                        "geom_center_LE_pct": float(geom_center[0]),
                        "geom_center_HE_pct": float(geom_center[1]),
                        "geom_center_D_pct": float(geom_center[2]),
                        "geom_center_T_pct": float(geom_center[3]),
                        "geom_center_AGL_pct": float(geom_center[4]),
                        "clr_centroid_LE": float(clr_mean[0]),
                        "clr_centroid_HE": float(clr_mean[1]),
                        "clr_centroid_D": float(clr_mean[2]),
                        "clr_centroid_T": float(clr_mean[3]),
                        "clr_centroid_AGL": float(clr_mean[4]),
                        "arith_mean_LE_pct": float(arith_mean[0]),
                        "arith_mean_HE_pct": float(arith_mean[1]),
                        "arith_mean_D_pct": float(arith_mean[2]),
                        "arith_mean_T_pct": float(arith_mean[3]),
                        "arith_mean_AGL_pct": float(arith_mean[4]),
                        "cluster_mean_silhouette": float(crow["mean_silhouette"]),
                        "pct_negative_silhouette": float(crow["pct_negative_silhouette"]),
                        "nearest_centroid_dist_clr": float(crow["nearest_centroid_dist_clr"]),
                        "nearest_dist_over_mean_radius": float(crow["nearest_dist_over_mean_radius"]),
                    })

    rep_df = pd.DataFrame(replacement_rows)
    # Annotate preferred k per treatment by internal metrics
    pref_sil = rep_df.loc[rep_df.groupby("treatment")["native_silhouette"].idxmax()].set_index("treatment")["k"].to_dict()
    pref_ch = rep_df.loc[rep_df.groupby("treatment")["calinski_harabasz_own_geometry"].idxmax()].set_index("treatment")["k"].to_dict()
    pref_db = rep_df.loc[rep_df.groupby("treatment")["davies_bouldin_own_geometry"].idxmin()].set_index("treatment")["k"].to_dict()
    rep_df["preferred_k_by_silhouette"] = rep_df["treatment"].map(pref_sil)
    rep_df["preferred_k_by_ch"] = rep_df["treatment"].map(pref_ch)
    rep_df["preferred_k_by_db"] = rep_df["treatment"].map(pref_db)

    # Cross-check Exp 03 adjust=True vs adjust=False at k=3
    obs_ab_ari = float(
        rep_df.loc[(rep_df["treatment"] == "gbm_adj_false") & (rep_df["k"] == 3), "ari_vs_primary_same_k"].iloc[0]
    )
    add_val("reproduce_gbm_adjust_false_k3_ari", abs(obs_ab_ari - 0.39992) < 1e-4, f"{obs_ab_ari:.5f}", "0.39992")

    # Add Ward to label map for candidate_ari_matrix.csv
    for k in CANDIDATE_KS:
        treatment_labels_map[("ward_clr", k)] = pd.Series(ward_fits[k], index=primary.school_ids, name=f"ward_clr_k{k}")

    matrix_models = [
        "gbm_adj_true_f0.65",
        "ward_clr",
        "gbm_adj_false",
        "pseudocount_0.5",
        "pseudocount_1.0",
        "zero_free_ilr",
        "n_ge_20_gbm_adj_true",
    ]
    ari_matrix_wide_rows = []
    ari_pairwise_long_rows = []
    for k in CANDIDATE_KS:
        for ma in matrix_models:
            sa = treatment_labels_map[(ma, k)]
            row_w = {"k": k, "model": ma, "n_schools": int(len(sa))}
            for mb in matrix_models:
                sb = treatment_labels_map[(mb, k)]
                common = sa.index.intersection(sb.index)
                a_vals = sa.loc[common].to_numpy()
                b_vals = sb.loc[common].to_numpy()
                ari_ab = float(adjusted_rand_score(a_vals, b_vals))
                _, _, agree_ab = hungarian_match_labels(a_vals, b_vals)
                row_w[mb] = ari_ab
                ari_pairwise_long_rows.append({
                    "k": k,
                    "model_a": ma,
                    "model_b": mb,
                    "shared_n": int(len(common)),
                    "ari": ari_ab,
                    "matched_agreement": agree_ab,
                })
            ari_matrix_wide_rows.append(row_w)

    ari_matrix_df = pd.DataFrame(ari_matrix_wide_rows)
    ari_long_df = pd.DataFrame(ari_pairwise_long_rows)

    # -------------------------------------------------------------------------
    # 7. Section 12 — Small-Cluster & Nesting Diagnostics (k=3, 4, 5)
    # -------------------------------------------------------------------------
    LOG.info("Running small-cluster, zero-pattern, division, and nesting diagnostics...")
    small_cluster_rows = []
    for k in [3, 4, 5]:
        labels = primary_fits[k]["labels"]
        per_c = primary_fits[k]["per_cluster"]
        init_j_list = init_cluster_recovery[("n_init_20_full_config__30_seeds_100_to_129", k)]
        resamp_j_list = resampling_cluster_jaccards[k]

        for _, crow in per_c.iterrows():
            c = int(crow["cluster"])
            mask = labels == c
            sub_meta = primary.df_meta.loc[mask]
            sub_zpat = pd.Series(z_pat_primary[mask]).value_counts()
            top_zpat = str(sub_zpat.index[0])
            top_zpat_pct = float(sub_zpat.iloc[0] / mask.sum() * 100.0)
            zf_pct = float((z_pat_primary[mask] == "zero_free").mean() * 100.0)
            he0_pct = float((primary.counts[mask, 1] == 0).mean() * 100.0)
            agl0_pct = float((primary.counts[mask, 4] == 0).mean() * 100.0)
            le0_pct = float((primary.counts[mask, 0] == 0).mean() * 100.0)
            d0_pct = float((primary.counts[mask, 2] == 0).mean() * 100.0)
            t0_pct = float((primary.counts[mask, 3] == 0).mean() * 100.0)

            div_vc = sub_meta["division"].value_counts()
            top_div = str(div_vc.index[0])
            top_div_pct = float(div_vc.iloc[0] / mask.sum() * 100.0)
            reg_vc = sub_meta["region"].value_counts()
            top_reg = str(reg_vc.index[0])
            top_reg_pct = float(reg_vc.iloc[0] / mask.sum() * 100.0)

            seed_j = [d[c] for d in init_j_list]
            resamp_j = [d[c] for d in resamp_j_list]

            # Survival under Ward and alternative zero treatments (matched Jaccard on shared IDs)
            ward_aligned, _, _ = hungarian_match_labels(labels, ward_fits[k])
            ward_j = per_cluster_jaccards(labels, ward_aligned, list(range(1, k + 1)))[c]

            alt_j = {}
            for alt_tid in ["gbm_adj_false", "pseudocount_0.5", "pseudocount_1.0", "zero_free_ilr"]:
                s_alt = treatment_labels_map[(alt_tid, k)]
                prim_s = pd.Series(labels, index=primary.school_ids)
                common = prim_s.index.intersection(s_alt.index)
                p_c = prim_s.loc[common].to_numpy()
                a_c = s_alt.loc[common].to_numpy()
                a_aligned, _, _ = hungarian_match_labels(p_c, a_c)
                alt_j[alt_tid] = per_cluster_jaccards(p_c, a_aligned, list(range(1, k + 1)))[c]

            small_cluster_rows.append({
                "k": k,
                "cluster_presented": c,
                "school_count": int(mask.sum()),
                "school_pct": float(mask.mean() * 100.0),
                "mean_silhouette": float(crow["mean_silhouette"]),
                "pct_negative_silhouette": float(crow["pct_negative_silhouette"]),
                "nearest_centroid_dist_clr": float(crow["nearest_centroid_dist_clr"]),
                "nearest_dist_over_mean_radius": float(crow["nearest_dist_over_mean_radius"]),
                "zero_free_pct": zf_pct,
                "LE_zero_pct": le0_pct,
                "HE_zero_pct": he0_pct,
                "D_zero_pct": d0_pct,
                "T_zero_pct": t0_pct,
                "AGL_zero_pct": agl0_pct,
                "modal_zero_pattern": top_zpat,
                "modal_zero_pattern_pct": top_zpat_pct,
                "median_n_test_takers": float(sub_meta["n_test_takers"].median()),
                "n_divisions_present": int(div_vc.shape[0]),
                "top_division": top_div,
                "top_division_pct": top_div_pct,
                "top_region": top_reg,
                "top_region_pct": top_reg_pct,
                "seed_n20_jaccard_mean": float(np.mean(seed_j)),
                "seed_n20_jaccard_min": float(np.min(seed_j)),
                "resampling_jaccard_mean": float(np.mean(resamp_j)),
                "resampling_jaccard_median": float(np.median(resamp_j)),
                "resampling_jaccard_min": float(np.min(resamp_j)),
                "ward_matched_jaccard": float(ward_j),
                "gbm_adj_false_matched_jaccard": float(alt_j["gbm_adj_false"]),
                "pc0.5_matched_jaccard": float(alt_j["pseudocount_0.5"]),
                "pc1.0_matched_jaccard": float(alt_j["pseudocount_1.0"]),
                "zero_free_ilr_matched_jaccard": float(alt_j["zero_free_ilr"]),
            })

    small_cluster_df = pd.DataFrame(small_cluster_rows)

    # Nesting transitions k=3->4, k=4->5, k=3->5
    nesting_rows = []
    for ka, kb in [(3, 4), (4, 5), (3, 5)]:
        ct = pd.crosstab(
            pd.Series(primary_fits[ka]["labels"], name="coarse"),
            pd.Series(primary_fits[kb]["labels"], name="fine"),
        )
        for fine_c in ct.columns:
            col = ct[fine_c]
            parent_c = int(col.idxmax())
            nesting_rows.append({
                "coarse_k": ka,
                "fine_k": kb,
                "fine_cluster": int(fine_c),
                "fine_cluster_n": int(col.sum()),
                "modal_coarse_parent": parent_c,
                "overlap_n": int(col.max()),
                "pct_of_fine_in_parent": float(col.max() / col.sum() * 100.0),
                "pct_of_parent_in_fine": float(col.loc[parent_c] / ct.loc[parent_c].sum() * 100.0),
                "ari_coarse_vs_fine": float(adjusted_rand_score(primary_fits[ka]["labels"], primary_fits[kb]["labels"])),
            })
    nesting_df = pd.DataFrame(nesting_rows)

    # -------------------------------------------------------------------------
    # 8. Save All Required & Supporting CSVs
    # -------------------------------------------------------------------------
    k_selection_df = pd.DataFrame(k_selection_rows)
    candidate_sizes_df = pd.DataFrame(candidate_size_rows)
    geom_centers_df = pd.DataFrame(geometric_center_rows)

    save_csv(k_selection_df, OUT_DIR / "k_selection_metrics.csv")
    save_csv(wss_df, OUT_DIR / "wss_elbow_values.csv")
    save_csv(init_df, OUT_DIR / "repeated_initialization_results.csv")
    save_csv(init_summary_df, OUT_DIR / "initialization_stability_summary.csv")
    save_csv(resampling_df, OUT_DIR / "resampling_results.csv")
    save_csv(resampling_summary_df, OUT_DIR / "resampling_stability_summary.csv")
    save_csv(ward_df, OUT_DIR / "ward_comparison.csv")
    save_csv(candidate_sizes_df, OUT_DIR / "candidate_cluster_sizes.csv")
    save_csv(geom_centers_df, OUT_DIR / "candidate_geometric_centers.csv")
    save_csv(rep_df, OUT_DIR / "replacement_k_sensitivity.csv")
    save_csv(ari_matrix_df, OUT_DIR / "candidate_ari_matrix.csv")

    # Supporting diagnostic CSVs
    save_csv(ari_long_df, OUT_DIR / "candidate_ari_pairwise_long.csv")
    save_csv(pd.DataFrame(treatment_wss_rows), OUT_DIR / "treatment_wss_curves_own_geometry.csv")
    save_csv(small_cluster_df, OUT_DIR / "small_cluster_diagnostics.csv")
    save_csv(nesting_df, OUT_DIR / "nesting_transitions.csv")

    # -------------------------------------------------------------------------
    # 9. Generate All 7 Required Figures
    # -------------------------------------------------------------------------
    LOG.info("Generating 7 diagnostic figures...")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Fig 1: WSS elbow (k=1..8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(wss_df["k"], wss_df["wss"], marker="o", lw=2.2, color="#1f4e79")
    for k_mark, col in [(3, "#d95f02"), (4, "#7570b3"), (5, "#1b9e77")]:
        val = float(wss_df.loc[wss_df["k"] == k_mark, "wss"].iloc[0])
        ax1.scatter([k_mark], [val], s=95, zorder=5, color=col, label=f"k={k_mark} ({val:,.0f})")
    ax1.set_xticks(ELBOW_KS)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Total WSS in 5D GBM-CLR space")
    ax1.set_title("A. Primary 5D GBM-CLR WSS Elbow (n = 5,841)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False)

    sub_red = wss_df.dropna(subset=["pct_wss_reduction"])
    bars = ax2.bar(sub_red["k"], sub_red["pct_wss_reduction"], color="#4c72b0", alpha=0.85)
    for bar, val in zip(bars, sub_red["pct_wss_reduction"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(sub_red["k"])
    ax2.set_xlabel("Transition to k")
    ax2.set_ylabel("Marginal WSS reduction (%)")
    ax2.set_title("B. Stepwise Percentage WSS Reduction")
    ax2.set_ylim(0, max(sub_red["pct_wss_reduction"]) * 1.16)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("Experiment A — Primary 5D GBM-CLR WSS Elbow & Marginal Gain", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig1_wss_elbow.png")

    # Fig 2: Silhouette by k (plus CH/DB and alternative treatments)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    treat_styles = {
        "gbm_adj_true_f0.65": ("Original GBM (adj=True, n=5,841)", "#1f4e79", "-", "o"),
        "gbm_adj_false": ("GBM Unadjusted (adj=False, n=5,841)", "#c0392b", "--", "s"),
        "pseudocount_0.5": ("Pseudocount +0.5 (n=5,841)", "#e67e22", "-.", "^"),
        "pseudocount_1.0": ("Pseudocount +1.0 (n=5,841)", "#8e44ad", ":", "v"),
        "zero_free_ilr": ("Zero-Free 4D ILR (n=3,747)", "#16a085", "-", "D"),
        "n_ge_20_gbm_adj_true": ("Stricter n>=20 (n=5,407)", "#7f8c8d", "--", "P"),
    }
    for tid, (lbl, col, ls, mk) in treat_styles.items():
        sub = rep_df.loc[rep_df["treatment"] == tid].sort_values("k")
        ax1.plot(sub["k"], sub["native_silhouette"], label=lbl, color=col, linestyle=ls, marker=mk, lw=2)
    ax1.plot(ward_df["k"], ward_df["ward_silhouette_exact"], label="Ward 5D GBM-CLR (n=5,841)", color="#2c3e50", linestyle=":", marker="*", lw=2, markersize=9)
    ax1.set_xticks(CANDIDATE_KS)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Exact silhouette score (native space)")
    ax1.set_title("A. Native-Space Silhouette by k Across Treatments")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, frameon=False, loc="best")

    # Panel B: Zoom in on Primary KMeans + Ward + CH/DB normalized or annotated
    ax2.plot(k_selection_df["k"], k_selection_df["silhouette_exact"], "o-", color="#1f4e79", lw=2.2, label="Primary K-Means Silhouette")
    ax2.plot(ward_df["k"], ward_df["ward_silhouette_exact"], "*-", color="#2c3e50", lw=2, markersize=9, label="Ward Silhouette")
    for _, r in k_selection_df.iterrows():
        ax2.annotate(f"{r['silhouette_exact']:.4f}", (r["k"], r["silhouette_exact"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1f4e79")
    ax2_r = ax2.twinx()
    ax2_r.plot(k_selection_df["k"], k_selection_df["davies_bouldin"], "s--", color="#d95f02", lw=1.8, label="K-Means Davies-Bouldin (lower=better)")
    ax2_r.spines["top"].set_visible(False)
    ax2.set_xticks(CANDIDATE_KS)
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Exact silhouette (5D GBM-CLR)")
    ax2_r.set_ylabel("Davies-Bouldin index", color="#d95f02")
    ax2.set_ylim(0.32, 0.43)
    ax2.set_title("B. Primary Space Detail: Silhouette vs. Davies-Bouldin")
    ax2.grid(alpha=0.25)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Experiment A & D — Silhouette and Internal Validity Across Candidate k", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig2_silhouette_by_k.png")

    # Fig 3: Cluster sizes by k
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    palette = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1"]
    for ax, m_name, title in [
        (ax1, "primary_kmeans_clr", "A. Primary K-Means (5D GBM-CLR)"),
        (ax2, "ward_clr", "B. Ward Hierarchical (5D GBM-CLR)"),
    ]:
        sub_m = candidate_sizes_df.loc[candidate_sizes_df["model_or_treatment"] == m_name]
        bottoms = np.zeros(len(CANDIDATE_KS))
        for c in range(1, max(CANDIDATE_KS) + 1):
            heights = []
            for k in CANDIDATE_KS:
                match = sub_m.loc[(sub_m["k"] == k) & (sub_m["cluster_presented"] == c), "school_pct"]
                heights.append(float(match.iloc[0]) if not match.empty else 0.0)
            bars = ax.bar([str(k) for k in CANDIDATE_KS], heights, bottom=bottoms, color=palette[c - 1], edgecolor="white", label=f"Cluster {c}")
            for i_b, h in enumerate(heights):
                if h >= 3.5:
                    ax.text(i_b, bottoms[i_b] + h / 2, f"{h:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            bottoms += np.array(heights)
        ax.set_xlabel("Candidate k (ordered by ascending mean AGL)")
        ax.set_title(title)
        ax.set_ylim(0, 103)
    ax1.set_ylabel("Share of eligible schools (%)")
    ax2.legend(title="Presentation label", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.suptitle("Experiments A & E — Cluster Size Proportions by k", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig3_cluster_sizes_by_k.png")

    # Fig 4: Initialization ARI distributions (n_init=20 vs n_init=1)
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    positions_20 = np.array(CANDIDATE_KS) - 0.17
    positions_1 = np.array(CANDIDATE_KS) + 0.17
    data_20 = [
        init_df.loc[(init_df["mode"] == "n_init_20_full_config") & (init_df["k"] == k), "ari_vs_primary"].to_numpy()
        for k in CANDIDATE_KS
    ]
    data_1 = [
        init_df.loc[
            (init_df["mode"] == "n_init_1_diagnostic")
            & (init_df["seed_set"] == "30_seeds_100_to_129")
            & (init_df["k"] == k),
            "ari_vs_primary",
        ].to_numpy()
        for k in CANDIDATE_KS
    ]
    bp20 = ax.boxplot(data_20, positions=positions_20, widths=0.28, patch_artist=True,
                      boxprops=dict(facecolor="#1f4e79", alpha=0.8), medianprops=dict(color="white", lw=1.8))
    bp1 = ax.boxplot(data_1, positions=positions_1, widths=0.28, patch_artist=True,
                     boxprops=dict(facecolor="#d95f02", alpha=0.75), medianprops=dict(color="black", lw=1.8))
    for pos, vals in zip(positions_20, data_20):
        jitter = np.linspace(-0.05, 0.05, len(vals))
        ax.scatter(pos + jitter, vals, color="#0d2c4a", s=14, alpha=0.75, zorder=4)
    for pos, vals in zip(positions_1, data_1):
        jitter = np.linspace(-0.05, 0.05, len(vals))
        ax.scatter(pos + jitter, vals, color="#8c3b00", s=14, alpha=0.65, zorder=4)
    ax.set_xticks(CANDIDATE_KS)
    ax.set_xticklabels([f"k = {k}" for k in CANDIDATE_KS])
    ax.set_ylabel("ARI vs. primary fit (random_state=42, n_init=20)")
    ax.set_ylim(0.35, 1.03)
    ax.grid(axis="y", alpha=0.25)
    ax.legend([bp20["boxes"][0], bp1["boxes"][0]],
              ["Full config: n_init = 20 (30 seeds)", "Diagnostic: n_init = 1 (30 seeds)"],
              frameon=False, loc="lower left")
    ax.set_title("Experiment B — Repeated Initialization Stability Across 30 Seeds", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig4_initialization_ari_distributions.png")

    # Fig 5: Resampling ARI distributions & per-cluster survival
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    res_data = [resampling_df.loc[resampling_df["k"] == k, "ari_vs_full_on_shared"].to_numpy() for k in [3, 4, 5]]
    bp_r = ax1.boxplot(res_data, positions=[3, 4, 5], widths=0.42, patch_artist=True,
                       boxprops=dict(facecolor="#2b7bba", alpha=0.75), medianprops=dict(color="white", lw=1.8))
    for k_pos, vals in zip([3, 4, 5], res_data):
        jitter = np.linspace(-0.1, 0.1, len(vals))
        ax1.scatter(k_pos + jitter, vals, color="#123a5c", s=18, alpha=0.75, zorder=4)
    ax1.set_xticks([3, 4, 5])
    ax1.set_xticklabels(["k = 3", "k = 4", "k = 5"])
    ax1.set_ylabel("ARI vs. full-data reference (shared 4,673 schools)")
    ax1.set_ylim(0.60, 1.02)
    ax1.set_title("A. 30-Repeat 80% Resampling ARI Distributions")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Per-cluster median & min Jaccard survival across 30 resamples
    x_labels = []
    med_j, min_j, bar_cols = [], [], []
    k_cols = {3: "#1f4e79", 4: "#7570b3", 5: "#1b9e77"}
    for _, r in small_cluster_df.iterrows():
        x_labels.append(f"k={int(r['k'])} C{int(r['cluster_presented'])}\n({r['school_pct']:.1f}%)")
        med_j.append(r["resampling_jaccard_median"])
        min_j.append(r["resampling_jaccard_min"])
        bar_cols.append(k_cols[int(r["k"])])
    x_idx = np.arange(len(x_labels))
    ax2.bar(x_idx, med_j, color=bar_cols, alpha=0.85, label="Median Jaccard across 30 resamples")
    ax2.scatter(x_idx, min_j, color="#c0392b", marker="v", s=45, zorder=5, label="Minimum Jaccard")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels, fontsize=7.8, rotation=25, ha="right")
    ax2.set_ylabel("Matched cluster Jaccard overlap")
    ax2.set_ylim(0, 1.08)
    ax2.set_title("B. Per-Cluster Survival Under 80% Resampling")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Experiment C — 80% Resampling Stability & Small-Cluster Survival", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig5_resampling_ari_distributions.png")

    # Fig 6: Pairwise ARI heatmaps across treatments at k = 3, 4, 5
    short_names = {
        "gbm_adj_true_f0.65": "GBM adj=T",
        "ward_clr": "Ward CLR",
        "gbm_adj_false": "GBM adj=F",
        "pseudocount_0.5": "PC +0.5",
        "pseudocount_1.0": "PC +1.0",
        "zero_free_ilr": "ZF ILR",
        "n_ge_20_gbm_adj_true": "n>=20",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ax, k in zip(axes, [3, 4, 5]):
        sub = ari_matrix_df.loc[ari_matrix_df["k"] == k].set_index("model")[matrix_models]
        mat = sub.to_numpy(dtype=float)
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        labels_short = [short_names[m] for m in matrix_models]
        ax.set_xticks(range(len(matrix_models)))
        ax.set_xticklabels(labels_short, rotation=38, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(matrix_models)))
        ax.set_yticklabels(labels_short if k == 3 else [], fontsize=8.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if val > 0.62 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=7.8)
        ax.set_title(f"k = {k}")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="ARI on identical school IDs")
    fig.suptitle("Experiment D & E — Pairwise ARI Across Preprocessing & Models (Aligned School IDs)", fontsize=12.5, fontweight="bold")
    save_fig(fig, FIG_DIR / "fig6_pairwise_ari_heatmap.png")

    # Fig 7: Geometric center comparison across k=3, 4, 5 & key treatments
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharey=True)
    x_bands = np.arange(len(BAND_SHORT))
    for col_idx, k in enumerate([3, 4, 5]):
        # Row 0: Primary K-Means geometric centers
        ax_top = axes[0, col_idx]
        sub_p = geom_centers_df.loc[(geom_centers_df["model_or_treatment"] == "primary_kmeans_clr") & (geom_centers_df["k"] == k)].sort_values("cluster_presented")
        width = 0.8 / k
        for idx_c, (_, r) in enumerate(sub_p.iterrows()):
            vals = [r[f"geom_center_{b}_pct"] for b in BAND_SHORT]
            offset = (idx_c - (k - 1) / 2) * width
            ax_top.bar(x_bands + offset, vals, width=width, color=palette[idx_c], label=f"C{int(r['cluster_presented'])} ({r['school_pct']:.1f}%)")
        ax_top.set_xticks(x_bands)
        ax_top.set_xticklabels(BAND_SHORT)
        ax_top.set_title(f"Primary GBM-CLR K-Means (k = {k})")
        ax_top.legend(fontsize=7.5, frameon=False, loc="upper right")
        ax_top.grid(axis="y", alpha=0.25)

        # Row 1: Zero-Free 4D ILR geometric centers
        ax_bot = axes[1, col_idx]
        sub_zf = geom_centers_df.loc[(geom_centers_df["model_or_treatment"] == "zero_free_ilr") & (geom_centers_df["k"] == k)].sort_values("cluster_presented")
        for idx_c, (_, r) in enumerate(sub_zf.iterrows()):
            vals = [r[f"geom_center_{b}_pct"] for b in BAND_SHORT]
            offset = (idx_c - (k - 1) / 2) * width
            ax_bot.bar(x_bands + offset, vals, width=width, color=palette[idx_c], label=f"C{int(r['cluster_presented'])} ({r['school_pct']:.1f}%)")
        ax_bot.set_xticks(x_bands)
        ax_bot.set_xticklabels(BAND_SHORT)
        ax_bot.set_title(f"Zero-Free 4D ILR (k = {k})")
        ax_bot.legend(fontsize=7.5, frameon=False, loc="upper right")
        ax_bot.grid(axis="y", alpha=0.25)

    axes[0, 0].set_ylabel("Closed geometric center share (%)")
    axes[1, 0].set_ylabel("Closed geometric center share (%)")
    fig.suptitle("Closed Geometric Cluster Centers — Primary GBM-CLR vs. Zero-Free ILR (k = 3, 4, 5)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, FIG_DIR / "fig7_geometric_center_comparison.png")

    # -------------------------------------------------------------------------
    # 10. Save Validation Checks & Experiment Manifest
    # -------------------------------------------------------------------------
    val_df = pd.DataFrame(validation_rows)
    save_csv(val_df, OUT_DIR / "validation_checks.csv")
    runtime_sec = round(time.perf_counter() - t0, 2)

    manifest = {
        "experiment": "06_model_selection",
        "title": "Experiment 5 — Model Selection and Clustering Stability for CRLA Compositional Profiles",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime_sec,
        "git_commit": git_commit(ROOT),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": {
            "dataset": {"path": str(DATA_PATH.relative_to(ROOT)), "sha256": sha256(DATA_PATH), "rows": len(df_full)},
            "original_assignments": {"path": str(saved_assign_path.relative_to(ROOT)), "sha256": sha256(saved_assign_path)},
            "original_implementation": str((ROOT / "scripts" / "crla_clustering_revised_v2.py").relative_to(ROOT)),
            "exp03_assignments": str((EXP03_DIR / "school_assignments_all_treatments.csv").relative_to(ROOT)),
            "exp04_zero_free_sample": str(zf_sample_path.relative_to(ROOT)) if zf_sample_path.is_file() else None,
        },
        "configuration": {
            "primary_min_school_size": MIN_SCHOOL_SIZE,
            "sensitivity_min_school_size": ALT_MIN_SCHOOL_SIZE,
            "primary_seed": PRIMARY_SEED,
            "kmeans_n_init_full": N_INIT_FULL,
            "kmeans_max_iter": MAX_ITER,
            "elbow_ks": ELBOW_KS,
            "candidate_ks": CANDIDATE_KS,
            "init_seeds_30": INIT_SEEDS_30,
            "original_single_init_seeds": ORIGINAL_SINGLE_INIT_SEEDS,
            "resampling_repeats": RESAMPLE_REPEATS,
            "resampling_fraction": RESAMPLE_FRACTION,
            "resampling_rng_seed": RESAMPLE_RNG_SEED,
            "resampling_sample_n": sample_n,
        },
        "validation": {
            "total_checks": int(len(val_df)),
            "all_passed": bool(val_df["passed"].all()),
        },
    }
    (OUT_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("Done in %.2f s (%d/%d validation checks passed).", runtime_sec, int(val_df["passed"].sum()), len(val_df))


if __name__ == "__main__":
    main()
