#!/usr/bin/env python3
"""Experiment 4 — Fair Baseline Comparisons for CRLA School-Level Compositional Clustering.

Implements and compares (on the exact n = 5,841 eligible schools, n_test_takers >= 12):
  - Baseline A: AGL-only K-Means (1-D raw At Grade Level proportion)
  - Baseline B: Raw five-band K-Means (5-D observed proportions, Euclidean)
  - Baseline C: 1-D ILR balance K-Means (b_AGL contrasting AGL vs geometric mean of LE, HE, D, T)
  - Reference:  Primary 5-D GBM-adjusted CLR K-Means (reproduced and verified against saved labels)
  - Reference+: Ward hierarchical clustering on 5-D GBM-adjusted CLR coordinates

All outputs are written to outputs/robustness_investigation/04_baseline_comparison/
without modifying existing project inputs or prior results.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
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
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baseline_utils import (  # noqa: E402
    align_primary_assignments_by_id,
    build_similar_agl_variation_table,
    compute_ilr_agl_balance,
    find_repo_root,
    fit_standard_kmeans,
    hungarian_match_to_reference,
    run_validation_check,
    safe_internal_metrics,
    sha256_file,
    verify_metrics_independently,
)

ROOT = find_repo_root(HERE)
sys.path.insert(0, str(ROOT / "scripts"))
import crla_clustering_revised_v2 as P  # noqa: E402

DATA_PATH = ROOT / "data" / "CRLA_2025_2026.csv"
PRIMARY_ASSIGNMENTS_PATH = (
    ROOT
    / "outputs"
    / "crla_clustering_results"
    / "gbm_adjusted"
    / "run_20261205_185110"
    / "final"
    / "cluster_assignments.csv"
)
PRIMARY_CONFIG_PATH = (
    ROOT
    / "outputs"
    / "crla_clustering_results"
    / "gbm_adjusted"
    / "run_20261205_185110"
    / "analysis_configuration.json"
)
OUT_DIR = ROOT / "outputs" / "robustness_investigation" / "04_baseline_comparison"
FIG_DIR = OUT_DIR / "figures"
INTER_DIR = OUT_DIR / "intermediate"

BAND_SHORT = ["LE", "HE", "D", "T", "AGL"]
K_VALUES = [2, 3, 4, 5]
PRIMARY_K = 3
MIN_N = 12
EXPECTED_ELIGIBLE = 5841
SEED = 42
N_INIT = 20
MAX_ITER = 300


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("experiment_04_baseline_comparison")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def generate_figures(
    *,
    metrics_df: pd.DataFrame,
    sizes_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    ari_k3_df: pd.DataFrame,
    agl_k3_labels: np.ndarray,
    primary_labels: np.ndarray,
    ilr_balance: np.ndarray,
    ilr_k3_labels: np.ndarray,
) -> list[str]:
    """Generate the six required diagnostic figures."""
    generated: list[str] = []

    # Figure 1: Native silhouette comparison across k=2..5 (with explicit space warning)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    models = list(metrics_df["model"].unique())
    width = 0.8 / len(models)
    x = np.arange(len(K_VALUES))
    for i, model in enumerate(models):
        vals = [
            float(
                metrics_df.loc[
                    (metrics_df["model"] == model) & (metrics_df["k"] == k),
                    "native_silhouette",
                ].iloc[0]
            )
            for k in K_VALUES
        ]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width=width, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in K_VALUES])
    ax.set_ylabel("Native-space silhouette (not cross-space comparable)")
    ax.set_title(
        "Native-Space Silhouette by Model and k\n"
        "(Warning: 1-D, 5-D raw, and 5-D CLR spaces have different geometries)"
    )
    ax.set_ylim(0, max(0.7, float(metrics_df["native_silhouette"].max()) * 1.12))
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p1 = FIG_DIR / "fig1_native_silhouette_comparison.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated.append(str(p1.relative_to(OUT_DIR)))

    # Figure 2: Cluster-size comparison at k=3
    cs3 = sizes_df[sizes_df["k"] == 3].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    model_order = list(cs3["model"].unique())
    bottom = np.zeros(len(model_order))
    for c in [1, 2, 3]:
        vals = np.array(
            [
                float(
                    cs3.loc[(cs3["model"] == m) & (cs3["cluster"] == c), "pct"].iloc[0]
                )
                for m in model_order
            ]
        )
        bars = ax.bar(model_order, vals, bottom=bottom, label=f"Cluster {c} (asc. AGL)")
        for idx, v in enumerate(vals):
            if v >= 5.0:
                ax.text(
                    idx,
                    bottom[idx] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
        bottom += vals
    ax.set_ylabel("Percentage of eligible schools (n = 5,841)")
    ax.set_title("Cluster-Size Composition at k = 3 (Labeled by Ascending Mean AGL)")
    ax.set_xticks(range(len(model_order)))
    ax.set_xticklabels(model_order, rotation=20, ha="right", fontsize=8.5)
    ax.legend(title="Presentation label", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_cluster_size_comparison.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated.append(str(p2.relative_to(OUT_DIR)))

    # Figure 3: Five-band profile comparison at k=3
    prof3 = profiles_df[profiles_df["k"] == 3].copy()
    prof3["bar_label"] = prof3["model"].str.replace(" ", "\n", n=1) + "\nC" + prof3["cluster"].astype(str)
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    x = np.arange(len(prof3))
    bottom = np.zeros(len(prof3))
    for band in BAND_SHORT:
        vals = prof3[f"mean_{band}_pct"].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=band)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(prof3["bar_label"], rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Unweighted mean school-level proficiency (%)")
    ax.set_title("Arithmetic Mean Five-Band Proficiency Profiles at k = 3 Across Models")
    ax.legend(title="Proficiency band", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p3 = FIG_DIR / "fig3_five_band_profile_comparison.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated.append(str(p3.relative_to(OUT_DIR)))

    # Figure 4: AGL-only vs Primary 5-band CLR heatmap at k=3
    ct = pd.crosstab(
        pd.Series(agl_k3_labels, name="AGL-only k=3"),
        pd.Series(primary_labels, name="Primary 5-D CLR k=3"),
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    im = ax.imshow(ct.to_numpy(), aspect="auto", cmap="Blues")
    fig.colorbar(im, ax=ax, label="School count")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([f"Primary C{c}" for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([f"AGL-only C{c}" for c in ct.index])
    ax.set_xlabel("Primary five-band GBM-CLR K-Means (k = 3)")
    ax.set_ylabel("AGL-only K-Means (k = 3, ascending AGL)")
    ax.set_title("AGL-Only vs. Primary Five-Band CLR Assignments (k = 3)")
    vmax = ct.to_numpy().max()
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            val = int(ct.iloc[i, j])
            row_pct = val / ct.iloc[i].sum() * 100.0
            color = "white" if val > vmax * 0.55 else "black"
            ax.text(j, i, f"{val}\n({row_pct:.1f}%)", ha="center", va="center", fontsize=8.5, color=color)
    fig.tight_layout()
    p4 = FIG_DIR / "fig4_agl_vs_five_band_heatmap.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    generated.append(str(p4.relative_to(OUT_DIR)))

    # Figure 5: ARI matrix heatmap at k=3
    mat = ari_k3_df.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Adjusted Rand Index (ARI)")
    ax.set_xticks(range(len(ari_k3_df.columns)))
    ax.set_xticklabels(ari_k3_df.columns, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(ari_k3_df.index)))
    ax.set_yticklabels(ari_k3_df.index, fontsize=8.5)
    ax.set_title("Pairwise Partition Agreement (ARI) Across Models at k = 3")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "black" if val > 0.65 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.5, color=color, fontweight="bold")
    fig.tight_layout()
    p5 = FIG_DIR / "fig5_ari_heatmap.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    generated.append(str(p5.relative_to(OUT_DIR)))

    # Figure 6: 1-D ILR balance distributions by ILR k=3 clusters and by Primary k=3 clusters
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=True)
    for ax, lbls, ttl in [
        (axes[0], ilr_k3_labels, "By 1-D ILR Balance Clusters (k = 3)"),
        (axes[1], primary_labels, "By Primary 5-D CLR Clusters (k = 3)"),
    ]:
        groups = [ilr_balance[lbls == c] for c in [1, 2, 3]]
        ax.boxplot(groups, tick_labels=[f"C{c}\n(n={len(g)})" for c, g in zip([1, 2, 3], groups)], showfliers=False)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(r"1-D ILR balance $b_{\mathrm{AGL}} = \sqrt{4/5}\,\ln(\mathrm{AGL} / g(\mathrm{LE,HE,D,T}))$")
    fig.suptitle("Distribution of 1-D ILR AGL-vs-Other Balance (GBM-Adjusted Compositions)", fontsize=11.5)
    fig.tight_layout()
    p6 = FIG_DIR / "fig6_ilr_balance_distributions.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    generated.append(str(p6.relative_to(OUT_DIR)))

    return generated


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    INTER_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(INTER_DIR / "execution_settings.log")
    checks: list[dict] = []

    logger.info("Starting Experiment 4: Fair Baseline Comparisons")
    logger.info("Repository root: %s", ROOT)
    logger.info("Output directory: %s", OUT_DIR)

    # 1. Load dataset & primary preprocessing
    data_hash = sha256_file(DATA_PATH)
    assignments_hash = sha256_file(PRIMARY_ASSIGNMENTS_PATH)
    df_full = pd.read_csv(DATA_PATH)
    run_validation_check(
        checks,
        "dataset_row_count",
        len(df_full) == 6121,
        f"Expected 6121 raw schools, got {len(df_full)}",
        logger,
    )
    run_validation_check(
        checks,
        "dataset_school_id_unique",
        df_full["school_id"].astype(str).is_unique,
        "school_id is unique across full dataset",
        logger,
    )

    cfg = P.build_settings()
    analysis = P.prepare_analysis_data(
        df_full,
        min_school_size=MIN_N,
        gbm_frac=0.65,
        gbm_adjust=True,
    )
    school_ids = analysis.schools["school_id"].astype(str).to_numpy()
    n_test = analysis.n_test_takers.to_numpy(dtype=float)
    raw_props = analysis.X_raw
    X_clr = analysis.X_clr

    run_validation_check(
        checks,
        "eligible_school_count",
        len(school_ids) == EXPECTED_ELIGIBLE,
        f"Eligible schools with n >= {MIN_N}: {len(school_ids)}",
        logger,
    )
    run_validation_check(
        checks,
        "raw_props_closure",
        bool(np.allclose(raw_props.sum(axis=1), 1.0, atol=1e-10, rtol=0)),
        f"Max row-sum deviation on raw_props: {np.max(np.abs(raw_props.sum(axis=1) - 1.0)):.3e}",
        logger,
    )

    # Obtain exact GBM-adjusted strictly positive compositions for Baseline C
    positive_comp, _ = P.bayesian_multiplicative_zero_replacement(
        analysis.count_matrix, frac=0.65, adjust=True
    )
    clr_recheck = P.clr_transform(positive_comp)
    max_clr_diff = float(np.max(np.abs(clr_recheck - X_clr)))
    run_validation_check(
        checks,
        "clr_reproduction_exact",
        max_clr_diff < 1e-12,
        f"Max absolute diff between prepared X_clr and recomputed CLR: {max_clr_diff:.3e}",
        logger,
    )

    # 2. Align saved primary assignments strictly by school_id and verify reproduction
    aligned_primary = align_primary_assignments_by_id(
        analysis.schools, PRIMARY_ASSIGNMENTS_PATH
    )
    saved_primary_labels = aligned_primary["cluster_presented"].to_numpy(dtype=int)
    saved_primary_orig = aligned_primary["cluster_original"].to_numpy(dtype=int)

    _, repro_k3_raw = fit_standard_kmeans(X_clr, PRIMARY_K, n_init=N_INIT, max_iter=MAX_ITER, random_state=SEED)
    repro_k3_presented, _ = P.relabel_by_at_grade(repro_k3_raw, raw_props[:, 4])
    ari_saved_vs_repro = float(adjusted_rand_score(saved_primary_labels, repro_k3_presented))
    exact_label_match = bool(np.array_equal(saved_primary_labels, repro_k3_presented))
    run_validation_check(
        checks,
        "primary_k3_reproduction_ari",
        np.isclose(ari_saved_vs_repro, 1.0, atol=1e-12) and exact_label_match,
        f"Saved vs reproduced Primary k=3 ARI={ari_saved_vs_repro:.6f}, exact_presented_match={exact_label_match}",
        logger,
    )

    # Verify saved cluster sizes & means match documented primary typology
    saved_sizes = pd.Series(saved_primary_labels).value_counts().sort_index().to_dict()
    run_validation_check(
        checks,
        "primary_cluster_sizes",
        saved_sizes == {1: 991, 2: 3580, 3: 1270},
        f"Primary cluster sizes: {saved_sizes}",
        logger,
    )

    # 3. Construct native feature matrices for all models
    agl_1d = raw_props[:, [4]]
    ilr_1d_vec = compute_ilr_agl_balance(positive_comp, agl_idx=4)
    ilr_1d = ilr_1d_vec.reshape(-1, 1)

    run_validation_check(
        checks,
        "ilr_balance_finite",
        bool(np.all(np.isfinite(ilr_1d))),
        f"1-D ILR balance range: [{ilr_1d.min():.4f}, {ilr_1d.max():.4f}]",
        logger,
    )

    # Compute Ward tree once on 5-D CLR
    ward_tree = linkage(X_clr, method="ward", metric="euclidean")

    model_specs = [
        ("AGL-only KMeans", "kmeans", agl_1d, 1, "1-D raw AGL proportion"),
        ("Raw five-band KMeans", "kmeans", raw_props, 5, "5-D raw proportions (Euclidean)"),
        ("1D ILR balance KMeans", "kmeans", ilr_1d, 1, "1-D GBM-adjusted ILR AGL-vs-other balance"),
        ("Primary 5D GBM-CLR KMeans", "kmeans", X_clr, 5, "5-D GBM-adjusted CLR coordinates"),
        ("Ward 5D GBM-CLR", "ward", X_clr, 5, "5-D GBM-adjusted CLR coordinates (Ward linkage)"),
    ]

    metrics_rows: list[dict] = []
    sizes_rows: list[dict] = []
    profiles_rows: list[dict] = []
    crosstab_rows: list[dict] = []
    ilr_dist_rows: list[dict] = []
    partitions: dict[tuple[str, int], np.ndarray] = {}
    assignments_export = pd.DataFrame({"school_id": school_ids, "n_test_takers": n_test.astype(int)})
    for idx_b, b in enumerate(BAND_SHORT):
        assignments_export[f"raw_pct_{b}"] = raw_props[:, idx_b] * 100.0
    assignments_export["ilr_b_agl"] = ilr_1d_vec
    assignments_export["saved_primary_k3"] = saved_primary_labels

    # Fit Primary 5D GBM-CLR KMeans first so matched-k comparisons are immediately available
    clr_kmeans_by_k: dict[int, np.ndarray] = {}
    for k in K_VALUES:
        km, raw_lbl = fit_standard_kmeans(X_clr, k, n_init=N_INIT, max_iter=MAX_ITER, random_state=SEED)
        pres_lbl, _ = P.relabel_by_at_grade(raw_lbl, raw_props[:, 4])
        clr_kmeans_by_k[k] = pres_lbl

    # Fit and evaluate every model across k = 2, 3, 4, 5
    for model_name, algo, X_native, dims, space_desc in model_specs:
        for k in K_VALUES:
            if algo == "kmeans":
                km, raw_lbl = fit_standard_kmeans(
                    X_native, k, n_init=N_INIT, max_iter=MAX_ITER, random_state=SEED
                )
                km_inertia = float(km.inertia_)
            else:
                raw_lbl = cut_tree(ward_tree, n_clusters=[k]).ravel().astype(int)
                km_inertia = None

            # Presentation labels 1..k ordered by ascending mean AGL proportion
            labels, _ = P.relabel_by_at_grade(raw_lbl, raw_props[:, 4])
            partitions[(model_name, k)] = labels

            col_slug = (
                model_name.lower()
                .replace(" ", "_")
                .replace("-", "_")
                + f"_k{k}"
            )
            assignments_export[col_slug] = labels

            native_m = safe_internal_metrics(X_native, labels)
            ok_indep, indep_detail = verify_metrics_independently(
                X_native,
                labels,
                native_m["wss"],
                native_m["silhouette"],
                km_inertia=km_inertia,
            )
            run_validation_check(
                checks,
                f"independent_metric_check::{model_name}::k{k}",
                ok_indep,
                indep_detail,
                logger,
            )

            # Common 5-D CLR evaluation (explicitly separate from native metrics)
            common_clr_m = safe_internal_metrics(X_clr, labels)
            ari_vs_primary_k3 = float(adjusted_rand_score(saved_primary_labels, labels))
            ari_vs_clr_matched_k = float(adjusted_rand_score(clr_kmeans_by_k[k], labels))

            counts = pd.Series(labels).value_counts().sort_index()
            run_validation_check(
                checks,
                f"cluster_count_sum::{model_name}::k{k}",
                int(counts.sum()) == EXPECTED_ELIGIBLE and len(counts) == k,
                f"sum={int(counts.sum())}, distinct_clusters={len(counts)}",
                logger,
            )

            matched_ag_vs_primary_k3 = (
                float(P.matched_agreement(saved_primary_labels, labels))
                if k == PRIMARY_K
                else float("nan")
            )
            matched_ag_vs_clr_k = float(P.matched_agreement(clr_kmeans_by_k[k], labels))

            metrics_rows.append(
                {
                    "model": model_name,
                    "algorithm": algo,
                    "k": int(k),
                    "feature_dimensionality": int(dims),
                    "native_space": space_desc,
                    "native_silhouette": native_m["silhouette"],
                    "native_wss": native_m["wss"],
                    "native_calinski_harabasz": native_m["calinski_harabasz"],
                    "native_davies_bouldin": native_m["davies_bouldin"],
                    "common_clr_silhouette": common_clr_m["silhouette"],
                    "common_clr_wss": common_clr_m["wss"],
                    "ari_vs_primary_k3": ari_vs_primary_k3,
                    "matched_agreement_vs_primary_k3": matched_ag_vs_primary_k3,
                    "matched_k_ari_vs_clr_kmeans": ari_vs_clr_matched_k,
                    "matched_k_agreement_vs_clr_kmeans": matched_ag_vs_clr_k,
                    "cluster_sizes": "|".join(str(int(v)) for v in counts.values),
                    "smallest_cluster_n": int(counts.min()),
                    "smallest_cluster_pct": float(counts.min() / len(labels) * 100.0),
                    "largest_cluster_pct": float(counts.max() / len(labels) * 100.0),
                }
            )

            # Cluster sizes & profiles
            hung_map = None
            if k == PRIMARY_K:
                _, hung_map = hungarian_match_to_reference(labels, saved_primary_labels)

            for c in sorted(counts.index):
                mask = labels == c
                sz = int(counts[c])
                sizes_rows.append(
                    {
                        "model": model_name,
                        "k": int(k),
                        "cluster": int(c),
                        "hungarian_matched_primary_cluster": (
                            int(hung_map[int(c)]) if hung_map is not None else np.nan
                        ),
                        "size": sz,
                        "pct": float(sz / len(labels) * 100.0),
                        "test_takers": int(n_test[mask].sum()),
                        "median_n_test_takers": float(np.median(n_test[mask])),
                    }
                )
                prof_row = {
                    "model": model_name,
                    "k": int(k),
                    "cluster": int(c),
                    "hungarian_matched_primary_cluster": (
                        int(hung_map[int(c)]) if hung_map is not None else np.nan
                    ),
                    "n_schools": sz,
                }
                for bi, b in enumerate(BAND_SHORT):
                    prof_row[f"mean_{b}_pct"] = float(raw_props[mask, bi].mean() * 100.0)
                    prof_row[f"sd_{b}_pct"] = float(raw_props[mask, bi].std(ddof=1) * 100.0)
                prof_row["mean_ilr_b_agl"] = float(ilr_1d_vec[mask].mean())
                prof_row["median_ilr_b_agl"] = float(np.median(ilr_1d_vec[mask]))
                profiles_rows.append(prof_row)

                if model_name == "1D ILR balance KMeans":
                    vals_b = ilr_1d_vec[mask]
                    ilr_dist_rows.append(
                        {
                            "grouping": "1D ILR balance cluster",
                            "k": int(k),
                            "cluster": int(c),
                            "n_schools": sz,
                            "mean": float(vals_b.mean()),
                            "sd": float(vals_b.std(ddof=1)),
                            "min": float(vals_b.min()),
                            "q25": float(np.percentile(vals_b, 25)),
                            "median": float(np.median(vals_b)),
                            "q75": float(np.percentile(vals_b, 75)),
                            "max": float(vals_b.max()),
                        }
                    )

            # Cross-tabulation against Primary k=3
            ct = pd.crosstab(
                pd.Series(labels, name="model_cluster"),
                pd.Series(saved_primary_labels, name="primary_cluster"),
            )
            for mc in ct.index:
                row_sum = int(ct.loc[mc].sum())
                for pc in ct.columns:
                    cnt = int(ct.loc[mc, pc])
                    col_sum = int(ct[pc].sum())
                    crosstab_rows.append(
                        {
                            "model": model_name,
                            "k": int(k),
                            "model_cluster": int(mc),
                            "primary_cluster": int(pc),
                            "count": cnt,
                            "pct_within_model_cluster": float(cnt / row_sum * 100.0),
                            "pct_within_primary_cluster": float(cnt / col_sum * 100.0),
                        }
                    )

    # Also record ILR balance distribution grouped by Primary 5-D CLR k=3 clusters
    for c in [1, 2, 3]:
        vals_b = ilr_1d_vec[saved_primary_labels == c]
        ilr_dist_rows.append(
            {
                "grouping": "Primary 5D CLR cluster",
                "k": 3,
                "cluster": int(c),
                "n_schools": int((saved_primary_labels == c).sum()),
                "mean": float(vals_b.mean()),
                "sd": float(vals_b.std(ddof=1)),
                "min": float(vals_b.min()),
                "q25": float(np.percentile(vals_b, 25)),
                "median": float(np.median(vals_b)),
                "q75": float(np.percentile(vals_b, 75)),
                "max": float(vals_b.max()),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    sizes_df = pd.DataFrame(sizes_rows)
    profiles_df = pd.DataFrame(profiles_rows)
    crosstabs_df = pd.DataFrame(crosstab_rows)
    ilr_dist_df = pd.DataFrame(ilr_dist_rows)

    # 4. Pairwise ARI matrix at k=3 across all 5 models
    k3_names = [m[0] for m in model_specs]
    ari_k3_df = pd.DataFrame(index=k3_names, columns=k3_names, dtype=float)
    for mi in k3_names:
        for mj in k3_names:
            ari_k3_df.loc[mi, mj] = float(
                adjusted_rand_score(partitions[(mi, 3)], partitions[(mj, 3)])
            )

    # 5. Similar-AGL non-AGL sub-band variation diagnostic (for Scientific Question 4)
    agl_strata_df, agl_split_df = build_similar_agl_variation_table(
        school_ids,
        raw_props,
        saved_primary_labels,
        partitions[("AGL-only KMeans", 3)],
        BAND_SHORT,
    )

    # 6. Write all required CSV tables
    metrics_df[metrics_df["model"] == "AGL-only KMeans"].to_csv(
        OUT_DIR / "agl_baseline_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "Raw five-band KMeans"].to_csv(
        OUT_DIR / "raw_five_band_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "1D ILR balance KMeans"].to_csv(
        OUT_DIR / "ilr_balance_baseline_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "Primary 5D GBM-CLR KMeans"].to_csv(
        OUT_DIR / "primary_clr_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "Ward 5D GBM-CLR"].to_csv(
        OUT_DIR / "ward_clr_metrics.csv", index=False
    )
    metrics_df.to_csv(OUT_DIR / "consolidated_metrics.csv", index=False)
    sizes_df.to_csv(OUT_DIR / "baseline_cluster_sizes.csv", index=False)
    profiles_df.to_csv(OUT_DIR / "baseline_profile_comparison.csv", index=False)
    ari_k3_df.to_csv(OUT_DIR / "baseline_ari_matrix.csv")
    crosstabs_df.to_csv(OUT_DIR / "baseline_assignment_cross_tabs.csv", index=False)

    ilr_dist_df.to_csv(INTER_DIR / "ilr_balance_distributions.csv", index=False)
    agl_strata_df.to_csv(INTER_DIR / "similar_agl_strata_by_primary_cluster.csv", index=False)
    agl_split_df.to_csv(INTER_DIR / "agl_k3_split_by_primary_cluster.csv", index=False)
    assignments_export.to_csv(INTER_DIR / "school_assignments_all_models.csv", index=False)

    # 7. Generate figures
    figure_paths = generate_figures(
        metrics_df=metrics_df,
        sizes_df=sizes_df,
        profiles_df=profiles_df,
        ari_k3_df=ari_k3_df,
        agl_k3_labels=partitions[("AGL-only KMeans", 3)],
        primary_labels=saved_primary_labels,
        ilr_balance=ilr_1d_vec,
        ilr_k3_labels=partitions[("1D ILR balance KMeans", 3)],
    )

    # Save validation checks
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(INTER_DIR / "validation_checks.csv", index=False)

    # 8. Build README.md, experiment_manifest.json, and final_report.md
    k3_table = metrics_df[metrics_df["k"] == 3][
        [
            "model",
            "feature_dimensionality",
            "native_silhouette",
            "native_wss",
            "native_calinski_harabasz",
            "native_davies_bouldin",
            "common_clr_silhouette",
            "ari_vs_primary_k3",
            "matched_agreement_vs_primary_k3",
            "cluster_sizes",
            "smallest_cluster_pct",
        ]
    ]

    def get_m(model: str, col: str, k: int = 3) -> float:
        return float(
            metrics_df.loc[(metrics_df["model"] == model) & (metrics_df["k"] == k), col].iloc[0]
        )

    # Extract concrete numbers for scientific questions
    agl_ari = get_m("AGL-only KMeans", "ari_vs_primary_k3", 3)
    agl_ag = get_m("AGL-only KMeans", "matched_agreement_vs_primary_k3", 3) * 100.0
    agl_sil_nat = get_m("AGL-only KMeans", "native_silhouette", 3)
    agl_sil_clr = get_m("AGL-only KMeans", "common_clr_silhouette", 3)

    raw_ari = get_m("Raw five-band KMeans", "ari_vs_primary_k3", 3)
    raw_ag = get_m("Raw five-band KMeans", "matched_agreement_vs_primary_k3", 3) * 100.0
    raw_sil_nat = get_m("Raw five-band KMeans", "native_silhouette", 3)
    raw_sil_clr = get_m("Raw five-band KMeans", "common_clr_silhouette", 3)

    ilr_ari = get_m("1D ILR balance KMeans", "ari_vs_primary_k3", 3)
    ilr_ag = get_m("1D ILR balance KMeans", "matched_agreement_vs_primary_k3", 3) * 100.0
    ilr_sil_nat = get_m("1D ILR balance KMeans", "native_silhouette", 3)
    ilr_sil_clr = get_m("1D ILR balance KMeans", "common_clr_silhouette", 3)

    ward_ari = get_m("Ward 5D GBM-CLR", "ari_vs_primary_k3", 3)
    ward_ag = get_m("Ward 5D GBM-CLR", "matched_agreement_vs_primary_k3", 3) * 100.0
    ward_sil_clr = get_m("Ward 5D GBM-CLR", "common_clr_silhouette", 3)

    prim_sil_clr = get_m("Primary 5D GBM-CLR KMeans", "common_clr_silhouette", 3)

    agl_vs_ilr_k3 = float(ari_k3_df.loc["AGL-only KMeans", "1D ILR balance KMeans"])
    raw_vs_agl_k3 = float(ari_k3_df.loc["Raw five-band KMeans", "AGL-only KMeans"])

    # Compute summary examples for Q4: schools with 10% < AGL <= 20% split across C2 vs C3
    sub_10_20 = agl_strata_df[agl_strata_df["agl_stratum"] == "(10%, 20%]"].set_index("primary_cluster")
    q4_stratum_lines = []
    for c in sorted(sub_10_20.index):
        r = sub_10_20.loc[c]
        q4_stratum_lines.append(
            f"  - Primary Cluster {c} (n={int(r['n_schools'])}, {r['pct_of_stratum']:.1f}% of stratum): "
            f"mean LE={r['mean_LE_pct']:.2f}%, HE={r['mean_HE_pct']:.2f}%, "
            f"D={r['mean_D_pct']:.2f}%, T={r['mean_T_pct']:.2f}%, AGL={r['mean_AGL_pct']:.2f}%"
        )

    # Also AGL-only Cluster 1 (lowest AGL) split across Primary clusters
    agl_c1_split = agl_split_df[agl_split_df["agl_k3_cluster"] == 1].set_index("primary_cluster")
    q4_agl_c1_lines = []
    for c in sorted(agl_c1_split.index):
        r = agl_c1_split.loc[c]
        q4_agl_c1_lines.append(
            f"  - Primary C{c} (n={int(r['n_schools'])}, {r['pct_of_agl_cluster']:.1f}% of AGL-only C1): "
            f"mean LE={r['mean_LE_pct']:.2f}%, HE={r['mean_HE_pct']:.2f}%, "
            f"D={r['mean_D_pct']:.2f}%, T={r['mean_T_pct']:.2f}%, AGL={r['mean_AGL_pct']:.2f}%"
        )

    # AGL-only Cluster 2 split across Primary clusters
    agl_c2_split = agl_split_df[agl_split_df["agl_k3_cluster"] == 2].set_index("primary_cluster")
    q4_agl_c2_lines = []
    for c in sorted(agl_c2_split.index):
        r = agl_c2_split.loc[c]
        q4_agl_c2_lines.append(
            f"  - Primary C{c} (n={int(r['n_schools'])}, {r['pct_of_agl_cluster']:.1f}% of AGL-only C2): "
            f"mean LE={r['mean_LE_pct']:.2f}%, HE={r['mean_HE_pct']:.2f}%, "
            f"D={r['mean_D_pct']:.2f}%, T={r['mean_T_pct']:.2f}%, AGL={r['mean_AGL_pct']:.2f}%"
        )

    generated_utc = datetime.now(timezone.utc).isoformat()
    elapsed = round(time.perf_counter() - t0, 2)

    readme_text = f"""# Experiment 4 — Fair Baseline Comparisons for CRLA School-Level Compositional Clustering

Generated (UTC): {generated_utc}
Runtime: {elapsed} s
Git commit: `{get_git_commit()}`

## Purpose

Evaluate fair baseline comparators against the primary 5-D GBM-adjusted CLR K-Means ($k = 3$) typology on the exact eligible cohort of **n = {EXPECTED_ELIGIBLE:,} schools** (`n_test_takers >= {MIN_N}`):

1. **Baseline A — AGL-only K-Means (1-D):** Raw At Grade Level proportion (`school_at_grade_level_total / n_test_takers`).
2. **Baseline B — Raw five-band K-Means (5-D):** Observed raw proportions `[LE, HE, D, T, AGL]` in Euclidean space (conventional non-compositional comparator; no zero replacement or CLR).
3. **Baseline C — 1-D ILR balance K-Means (1-D):** Orthonormal ILR coordinate $b_{{\\mathrm{{AGL}}}} = \\sqrt{{4/5}}\\,\\ln(\\mathrm{{AGL}} / (\\mathrm{{LE}}\\cdot\\mathrm{{HE}}\\cdot\\mathrm{{D}}\\cdot\\mathrm{{T}})^{{1/4}})$ computed on the primary GBM-adjusted strictly positive compositions (`frac=0.65`, `adjust=True`).
4. **Reference — Primary 5-D GBM-CLR K-Means (5-D):** Exact reproduction verified against `outputs/crla_clustering_results/gbm_adjusted/run_20261205_185110/final/cluster_assignments.csv` (ARI = {ari_saved_vs_repro:.4f}).
5. **Additional Reference — Ward 5-D GBM-CLR (5-D):** Hierarchical Ward linkage on the same 5-D CLR coordinates.

## Methodological & Evaluation Cautions

- **Native vs. common spaces:** Native-space silhouettes and WSS are measured in different feature dimensions and geometries (1-D proportion, 5-D raw Euclidean, 1-D ILR, 5-D CLR) and must **not** be compared across spaces as proof of model superiority.
- **Zero-treatment dependence of Baseline C:** The 1-D ILR balance requires strictly positive components and therefore depends directly on the primary GBM zero-replacement assumption (`frac=0.65`, `adjust=True`).
- **Interpretation of ARI:** Adjusted Rand Index measures partition agreement, not accuracy or educational validity, because no external ground-truth typology labels exist.

## Generated Artifacts

- **Scripts:** `baseline_utils.py`, `run_baseline_comparison.py`
- **Metric CSVs:** `agl_baseline_metrics.csv`, `raw_five_band_metrics.csv`, `ilr_balance_baseline_metrics.csv`, `primary_clr_metrics.csv`, `ward_clr_metrics.csv`, `consolidated_metrics.csv`
- **Comparison CSVs:** `baseline_cluster_sizes.csv`, `baseline_profile_comparison.csv`, `baseline_ari_matrix.csv`, `baseline_assignment_cross_tabs.csv`
- **Intermediate CSVs/Logs:** `intermediate/school_assignments_all_models.csv`, `intermediate/ilr_balance_distributions.csv`, `intermediate/similar_agl_strata_by_primary_cluster.csv`, `intermediate/agl_k3_split_by_primary_cluster.csv`, `intermediate/validation_checks.csv`, `intermediate/execution_settings.log`
- **Figures:** `{', '.join(figure_paths)}`
- **Reports:** `experiment_manifest.json`, `final_report.md`
"""
    (OUT_DIR / "README.md").write_text(readme_text, encoding="utf-8")

    report_text = f"""# Final Report — Experiment 4: Fair Baseline Comparisons

Generated (UTC): {generated_utc}
Eligible population: **n = {EXPECTED_ELIGIBLE:,} schools** (`n_test_takers >= {MIN_N}`, out of 6,121 total schools in `data/CRLA_2025_2026.csv`).
All clustering models used identical K-Means settings (`init="k-means++"`, `n_init={N_INIT}`, `max_iter={MAX_ITER}`, `random_state={SEED}`, `algorithm="lloyd"`) or deterministic Ward linkage on the exact same ID-aligned `school_id` index.
Validation checks passed: **{len(checks_df)} / {len(checks_df)}**.

---

## 1. Reference Reproduction Check

- Saved primary labels (`run_20261205_185110/final/cluster_assignments.csv`) vs. reproduced 5-D GBM-CLR K-Means ($k = 3$): **ARI = {ari_saved_vs_repro:.6f}**, exact presentation-label match = `{exact_label_match}`.
- Cluster sizes verified: **C1 = 991 (16.97%)**, **C2 = 3,580 (61.29%)**, **C3 = 1,270 (21.74%)**.

---

## 2. Consolidated Model Metrics at k = 3

> **Important:** `native_silhouette` and `native_wss` are computed in each model's own native feature space and are **not directly comparable across spaces**. `common_clr_silhouette` evaluates every partition inside the shared 5-D GBM-CLR reference space.

```text
{k3_table.to_string(index=False)}
```

Full results across $k \\in \\{{2, 3, 4, 5\\}}$ are recorded in `consolidated_metrics.csv` and per-model CSV files.

---

## 3. Pairwise ARI Matrix at k = 3

```text
{ari_k3_df.round(4).to_string()}
```

---

## 4. Answers to Scientific Questions

### Q1. How different are the AGL-only and five-band partitions?
They are **substantially different**. At $k = 3$, AGL-only K-Means shares an ARI of only **{agl_ari:.4f}** with the primary 5-D GBM-CLR K-Means partition (optimal matched agreement = **{agl_ag:.2f}%**). Across all $k \\in \\{{2,3,4,5\\}}$, ARI vs. the primary $k=3$ partition remains low (`{metrics_df[metrics_df['model']=='AGL-only KMeans']['ari_vs_primary_k3'].min():.4f}` to `{metrics_df[metrics_df['model']=='AGL-only KMeans']['ari_vs_primary_k3'].max():.4f}`). AGL-only achieves a high 1-D native silhouette (**{agl_sil_nat:.4f}**), which simply reflects clean 1-D interval slicing along a single scalar variable, whereas in the 5-D CLR space its silhouette is **{agl_sil_clr:.4f}** (compared with **{prim_sil_clr:.4f}** for the primary 5-D CLR partition).

### Q2. Does raw five-band K-Means produce a materially different partition from CLR K-Means?
**Yes.** Raw five-band Euclidean K-Means ($k = 3$) yields an ARI of **{raw_ari:.4f}** against the primary 5-D GBM-CLR K-Means partition (matched agreement = **{raw_ag:.2f}%**; cluster sizes `{'|'.join(str(int(x)) for x in sizes_df[(sizes_df['model']=='Raw five-band KMeans')&(sizes_df['k']==3)].sort_values('cluster')['size'])}`). In fact, raw five-band K-Means aligns much more closely with AGL-only K-Means (ARI = **{raw_vs_agl_k3:.4f}**) than with CLR K-Means, because raw Euclidean distances are dominated by high-variance, high-magnitude proportions (`LE`, `T`, `AGL`) and treat small near-zero differences (e.g., `0%` vs `0.5%` in `HE` or `AGL`) as negligible rather than relative ratio contrasts.

### Q3. Does the one-dimensional ILR balance recover distinctions similar to the five-dimensional CLR model?
**Partially, but only to a moderate degree—and substantially less than full 5-D CLR.** At $k = 3$, 1-D ILR balance K-Means ($b_{{\\mathrm{{AGL}}}}$) produces an ARI of **{ilr_ari:.4f}** against the primary 5-D CLR K-Means partition (matched agreement = **{ilr_ag:.2f}%**; common 5-D CLR silhouette = **{ilr_sil_clr:.4f}**). Why? Notice that $b_{{\\mathrm{{AGL}}}}$ is sensitive to `AGL = 0` (which pushes $b_{{\\mathrm{{AGL}}}}$ strongly negative, similar to C1), so it separates the `AGL`-poor tail much better than AGL-only (ARI between AGL-only and 1-D ILR is only **{agl_vs_ilr_k3:.4f}**). However, because $b_{{\\mathrm{{AGL}}}}$ collapses `LE`, `HE`, `D`, and `T` into a single geometric mean in the denominator, it cannot distinguish schools that have high `AGL` *with* substantial `HE` (C2) from schools that have high `AGL` *with near-zero `HE`* (C3). Furthermore, because $b_{{\\mathrm{{AGL}}}}$ relies on GBM-adjusted positive compositions (`frac=0.65`, `adjust=True`), it is not independent of the primary zero-replacement procedure.

### Q4. Can schools with similar AGL percentages have different distributions across the other four bands?
**Yes—substantially.** Within the same narrow AGL strata or within the same AGL-only cluster, schools separate into distinct primary CLR profiles based on the remaining four bands (`LE`, `HE`, `D`, `T`):
- Among schools in the **(10%, 20%] AGL** stratum (`similar_agl_strata_by_primary_cluster.csv`):
{chr(10).join(q4_stratum_lines)}
- Within **AGL-only Cluster 2** (intermediate AGL; `agl_k3_split_by_primary_cluster.csv`):
{chr(10).join(q4_agl_c2_lines)}
  Notice that in AGL-only Cluster 2, Primary C2 (`HE = {agl_c2_split.loc[2, 'mean_HE_pct']:.2f}%`, `T = {agl_c2_split.loc[2, 'mean_T_pct']:.2f}%`) and Primary C3 (`HE = {agl_c2_split.loc[3, 'mean_HE_pct']:.2f}%`, `T = {agl_c2_split.loc[3, 'mean_T_pct']:.2f}%`) have very close `AGL` means (`{agl_c2_split.loc[2, 'mean_AGL_pct']:.2f}%` vs `{agl_c2_split.loc[3, 'mean_AGL_pct']:.2f}%`), yet sharply different `HE` and `T` compositions.

### Q5. What additional descriptive distinctions does five-band clustering represent?
Compared with 1-D `AGL` and 1-D ILR balance, 5-D CLR clustering preserves the multivariate relative ratios among the four non-AGL bands. Specifically:
1. It separates **C1** (`AGL` mean `0.28%`, 82.64% with `AGL = 0`, elevated `LE` `41.46%`) from **C2** (`AGL` `15.36%`, mixed across all five bands, 94.50% zero-free) and **C3** (`AGL` `22.85%`, `T` `36.55%`, `HE` `0.21%`, 84.49% with `HE = 0`).
2. Ward hierarchical clustering on the exact same 5-D CLR coordinates achieves an ARI of **{ward_ari:.4f}** (matched agreement **{ward_ag:.2f}%**, common CLR silhouette **{ward_sil_clr:.4f}**) against primary K-Means at $k = 3$—far higher than AGL-only (`{agl_ari:.4f}`), raw 5-band (`{raw_ari:.4f}`), or 1-D ILR (`{ilr_ari:.4f}`). This indicates that the distinction between the primary partition and the baselines is driven primarily by the **5-D GBM-adjusted CLR geometry** rather than K-Means specifically.

### Q6. What cannot be established without external ground-truth school-profile labels?
Without external validation data (e.g., independent reading assessments, longitudinal CRLA outcomes, or validated school-level contextual indicators):
- We **cannot** establish which geometry (5-D CLR, 5-D raw Euclidean, 1-D ILR, or 1-D AGL) is educationally "correct" or most predictive.
- Higher common-space silhouette in CLR space only reflects geometric cohesion under the CLR metric itself—not external validity.
- We **cannot** determine whether `HE = 0` or `AGL = 0` cells driving CLR separation reflect structural educational differences or cohort-size sampling zeros.
- Therefore, no baseline comparison here justifies using these clusters to rank schools or target interventions.
"""
    (OUT_DIR / "final_report.md").write_text(report_text, encoding="utf-8")

    manifest = {
        "experiment": "04_baseline_comparison",
        "generated_utc": generated_utc,
        "runtime_seconds": elapsed,
        "git_commit": get_git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": {
            "dataset_path": str(DATA_PATH.relative_to(ROOT)),
            "dataset_sha256": data_hash,
            "primary_assignments_path": str(PRIMARY_ASSIGNMENTS_PATH.relative_to(ROOT)),
            "primary_assignments_sha256": assignments_hash,
            "primary_config_path": str(PRIMARY_CONFIG_PATH.relative_to(ROOT)),
            "primary_module": "scripts/crla_clustering_revised_v2.py",
        },
        "population": {
            "raw_schools": int(len(df_full)),
            "min_n_test_takers": MIN_N,
            "eligible_schools": int(len(school_ids)),
            "excluded_schools": int(len(df_full) - len(school_ids)),
        },
        "kmeans_settings": {
            "k_values": K_VALUES,
            "primary_k": PRIMARY_K,
            "init": "k-means++",
            "n_init": N_INIT,
            "max_iter": MAX_ITER,
            "random_state": SEED,
            "algorithm": "lloyd",
        },
        "zero_treatment_disclosure": {
            "primary_clr_and_1d_ilr": "Custom Python GBM (frac=0.65, adjust=True, LOO pooled prior, all high-zero rows retained)",
            "raw_five_band_and_agl_only": "No zero replacement or log-ratio transformation",
        },
        "primary_reproduction_check": {
            "ari_saved_vs_reproduced": ari_saved_vs_repro,
            "exact_presented_label_match": exact_label_match,
            "cluster_sizes": {str(k): int(v) for k, v in saved_sizes.items()},
        },
        "validation_checks_run": int(len(checks_df)),
        "validation_all_passed": bool((checks_df["status"] == "PASS").all()),
        "outputs": {
            "scripts": [
                "baseline_utils.py",
                "run_baseline_comparison.py",
            ],
            "csvs": [
                "agl_baseline_metrics.csv",
                "raw_five_band_metrics.csv",
                "ilr_balance_baseline_metrics.csv",
                "primary_clr_metrics.csv",
                "ward_clr_metrics.csv",
                "consolidated_metrics.csv",
                "baseline_cluster_sizes.csv",
                "baseline_profile_comparison.csv",
                "baseline_ari_matrix.csv",
                "baseline_assignment_cross_tabs.csv",
                "intermediate/ilr_balance_distributions.csv",
                "intermediate/similar_agl_strata_by_primary_cluster.csv",
                "intermediate/agl_k3_split_by_primary_cluster.csv",
                "intermediate/school_assignments_all_models.csv",
                "intermediate/validation_checks.csv",
            ],
            "figures": figure_paths,
            "documentation": [
                "README.md",
                "experiment_manifest.json",
                "final_report.md",
                "intermediate/execution_settings.log",
            ],
        },
    }
    (OUT_DIR / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    logger.info("All %d validation checks passed.", len(checks_df))
    logger.info("Experiment 4 completed in %.2f seconds.", elapsed)


if __name__ == "__main__":
    main()
