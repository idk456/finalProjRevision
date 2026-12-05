#!/usr/bin/env python3
"""
Experiment 4 — Fair baseline comparisons for CRLA school-level compositional clustering.

This script implements:
  A. AGL-only K-Means baseline
  B. Raw five-band proportion K-Means baseline
  C. One-dimensional ILR AGL-vs-other balance K-Means baseline
  D. Primary five-band GBM-CLR K-Means reference reproduction/check

It requires the actual dataset paths and column names. It does not guess them.

Example:
python run_baseline_comparisons.py \
  --data path/to/crla_school_data.csv \
  --school-id <SCHOOL_ID_COL> \
  --n-test-takers <N_TEST_TAKERS_COL> \
  --band-cols <LE_COL>,<HE_COL>,<D_COL>,<T_COL>,<AGL_COL> \
  --primary-labels path/to/primary_labels.csv \
  --primary-label-col <PRIMARY_CLUSTER_COL> \
  --primary-clr path/to/primary_clr.csv \
  --primary-clr-cols <CLR_LE_COL>,<CLR_HE_COL>,<CLR_D_COL>,<CLR_T_COL>,<CLR_AGL_COL> \
  --output-dir outputs/robustness_investigation/05_baseline_comparison

Notes:
- band-cols must be ordered [LE, HE, D, T, AGL].
- primary-clr-cols must be ordered consistently with band-cols.
- If --positive-cols is omitted, positive GBM-adjusted compositions are recovered by
  inverse CLR from --primary-clr. This assumes the supplied CLR matrix is the existing
  GBM-adjusted primary matrix.
- If --primary-clr is omitted, it is computed from --positive-cols.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

RANDOM_STATE = 42
K_RANGE = [2, 3, 4, 5]
PRIMARY_K = 3


def parse_csv_arg(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


def ensure_output_dir(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = path.parent / f"{path.name}_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return float("nan")
    try:
        return float(silhouette_score(X, labels, metric="euclidean"))
    except Exception as exc:  # pragma: no cover
        print(f"Warning: silhouette failed: {exc}", file=sys.stderr)
        return float("nan")


def clr_from_composition(comp: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    comp = np.asarray(comp, dtype=float)
    if np.any(comp <= 0):
        raise ValueError("CLR requires strictly positive compositions.")
    logc = np.log(comp)
    return logc - logc.mean(axis=1, keepdims=True)


def composition_from_clr(clr: np.ndarray) -> np.ndarray:
    clr = np.asarray(clr, dtype=float)
    shifted = clr - clr.max(axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)


def align_labels(
    df: pd.DataFrame,
    labels_path: Path,
    id_col: str,
    label_col: str,
) -> np.ndarray:
    labels = pd.read_csv(labels_path)
    if id_col not in labels.columns:
        raise ValueError(f"Primary labels file missing ID column: {id_col}")
    if label_col not in labels.columns:
        raise ValueError(f"Primary labels file missing label column: {label_col}")
    if not labels[id_col].is_unique:
        raise ValueError("Primary labels file has duplicated school IDs.")
    merged = df[[id_col]].merge(
        labels[[id_col, label_col]],
        on=id_col,
        how="left",
        validate="one_to_one",
    )
    if merged[label_col].isna().any():
        missing = int(merged[label_col].isna().sum())
        raise ValueError(f"{missing} schools have no primary label after alignment.")
    return merged[label_col].to_numpy()


def align_matrix(
    df: pd.DataFrame,
    matrix_path: Path,
    id_col: str,
    matrix_cols: list[str] | None,
    expected_cols: int = 5,
) -> np.ndarray:
    matrix_path = Path(matrix_path)
    if matrix_path.suffix.lower() == ".npy":
        arr = np.load(matrix_path)
        if arr.ndim != 2 or arr.shape[1] != expected_cols:
            raise ValueError(f"Expected 2D matrix with {expected_cols} columns, got {arr.shape}")
        if arr.shape[0] != len(df):
            raise ValueError(
                f"Matrix row count {arr.shape[0]} does not match filtered data {len(df)}."
            )
        return arr.astype(float)

    mat = pd.read_csv(matrix_path)
    if id_col not in mat.columns:
        raise ValueError(f"Matrix CSV missing ID column: {id_col}")

    if matrix_cols is None:
        numeric_cols = [
            c for c in mat.columns
            if c != id_col and pd.api.types.is_numeric_dtype(mat[c])
        ]
        if len(numeric_cols) != expected_cols:
            raise ValueError(
                f"Could not infer exactly {expected_cols} numeric matrix columns; "
                f"found {numeric_cols}. Supply --primary-clr-cols."
            )
        matrix_cols = numeric_cols[:expected_cols]

    for c in matrix_cols:
        if c not in mat.columns:
            raise ValueError(f"Matrix column not found: {c}")

    merged = df[[id_col]].merge(
        mat[[id_col] + matrix_cols],
        on=id_col,
        how="left",
        validate="one_to_one",
    )
    if merged[matrix_cols].isna().any().any():
        raise ValueError("Matrix alignment produced missing values.")
    return merged[matrix_cols].to_numpy(dtype=float)


def fit_kmeans(X: np.ndarray, k: int) -> tuple[KMeans, np.ndarray]:
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=RANDOM_STATE,
        algorithm="lloyd",
    )
    labels = km.fit_predict(X)
    return km, labels


def record_partition(
    *,
    model: str,
    k: int,
    labels: np.ndarray,
    native_space: str,
    native_silhouette: float | None,
    native_wss: float | None,
    primary_clr: np.ndarray,
    primary_labels: np.ndarray,
    raw_props: np.ndarray,
    band_cols: list[str],
    balance: np.ndarray | None,
    metrics_rows: list[dict],
    cluster_sizes_rows: list[dict],
    profile_rows: list[dict],
    cross_tab_rows: list[dict],
) -> None:
    labels = np.asarray(labels)
    sizes = pd.Series(labels).value_counts().sort_index()
    common_sil = safe_silhouette(primary_clr, labels)
    ari = float(adjusted_rand_score(primary_labels, labels))

    metrics_rows.append({
        "model": model,
        "k": int(k),
        "native_space": native_space,
        "native_silhouette": native_silhouette,
        "native_wss": native_wss,
        "common_clr_silhouette": common_sil,
        "ari_vs_primary": ari,
        "cluster_sizes": ";".join(str(int(v)) for v in sizes.values),
        "smallest_cluster_pct": float(sizes.min() / len(labels) * 100.0),
    })

    for cluster, size in sizes.items():
        cluster_sizes_rows.append({
            "model": model,
            "k": int(k),
            "cluster": int(cluster),
            "size": int(size),
            "pct": float(size / len(labels) * 100.0),
        })

        mask = labels == cluster
        mean_raw = raw_props[mask].mean(axis=0)
        row = {
            "model": model,
            "k": int(k),
            "cluster": int(cluster),
            "n": int(mask.sum()),
        }
        for i, band in enumerate(band_cols):
            row[f"mean_{band}"] = float(mean_raw[i])
        if balance is not None:
            row["mean_ilr_balance"] = float(np.asarray(balance)[mask].mean())
        profile_rows.append(row)

    ct = pd.crosstab(
        pd.Series(labels, name="model_cluster"),
        pd.Series(primary_labels, name="primary_cluster"),
    )
    for model_cluster in ct.index:
        for primary_cluster in ct.columns:
            cross_tab_rows.append({
                "model": model,
                "k": int(k),
                "model_cluster": int(model_cluster),
                "primary_cluster": int(primary_cluster),
                "count": int(ct.loc[model_cluster, primary_cluster]),
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--school-id", required=True)
    parser.add_argument("--n-test-takers", required=True)
    parser.add_argument("--band-cols", required=True,
                        help="Comma-separated, ordered: LE,HE,D,T,AGL")
    parser.add_argument("--primary-labels", required=True, type=Path)
    parser.add_argument("--primary-label-col", required=True)
    parser.add_argument("--primary-clr", type=Path, default=None)
    parser.add_argument("--primary-clr-cols", default=None)
    parser.add_argument("--positive-cols", default=None,
                        help="Optional comma-separated GBM-adjusted positive compositions, "
                             "ordered consistently with --band-cols.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-min", type=int, default=12)
    args = parser.parse_args()

    out_dir = ensure_output_dir(args.output_dir)

    band_cols = parse_csv_arg(args.band_cols)
    if band_cols is None or len(band_cols) != 5:
        raise ValueError("--band-cols must contain exactly five ordered columns.")
    clr_cols = parse_csv_arg(args.primary_clr_cols)
    pos_cols = parse_csv_arg(args.positive_cols)

    df = pd.read_csv(args.data)
    required = [args.school_id, args.n_test_takers] + band_cols
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Data missing required columns: {missing}")

    if not df[args.school_id].is_unique:
        raise ValueError("School ID is not unique in the input data.")

    df = df.copy()
    df[args.n_test_takers] = pd.to_numeric(df[args.n_test_takers], errors="raise")
    for c in band_cols:
        df[c] = pd.to_numeric(df[c], errors="raise")

    filtered = df[df[args.n_test_takers] >= args.n_min].copy()
    if len(filtered) == 0:
        raise ValueError("No schools remain after n_test_takers filter.")
    print(f"Filtered schools: {len(filtered)} (n_test_takers >= {args.n_min})")

    primary_labels = align_labels(
        filtered, args.primary_labels, args.school_id, args.primary_label_col
    )

    if args.primary_clr is not None:
        primary_clr = align_matrix(
            filtered, args.primary_clr, args.school_id, clr_cols, expected_cols=5
        )
    else:
        primary_clr = None

    if pos_cols is not None:
        missing_pos = [c for c in pos_cols if c not in filtered.columns]
        if missing_pos:
            raise ValueError(f"Positive-composition columns missing: {missing_pos}")
        positive_comp = filtered[pos_cols].to_numpy(dtype=float)
    elif primary_clr is not None:
        positive_comp = composition_from_clr(primary_clr)
    else:
        raise ValueError(
            "Supply either --primary-clr or --positive-cols. "
            "The ILR baseline needs strictly positive compositions."
        )

    if primary_clr is None:
        primary_clr = clr_from_composition(positive_comp)

    if positive_comp.shape[1] != 5:
        raise ValueError("Positive compositions must have five columns.")
    if not np.all(np.isfinite(primary_clr)):
        raise ValueError("Primary CLR matrix contains non-finite values.")
    if not np.all(np.isfinite(positive_comp)):
        raise ValueError("Positive compositions contain non-finite values.")

    comp_sums = positive_comp.sum(axis=1)
    if not np.allclose(comp_sums, 1.0, atol=1e-6):
        raise ValueError("Positive compositions do not sum to one after alignment.")

    counts = filtered[band_cols].to_numpy(dtype=float)
    n_test = filtered[args.n_test_takers].to_numpy(dtype=float)
    if np.any(n_test <= 0):
        raise ValueError("n_test_takers must be positive after filtering.")
    raw_props = counts / n_test[:, None]
    if not np.allclose(raw_props.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Raw band proportions do not sum to one.")

    # ILR balance: AGL against geometric mean of other four bands.
    agl_idx = 4  # because band_cols order is LE, HE, D, T, AGL
    other_idx = [0, 1, 2, 3]
    ilr_balance = np.sqrt(4.0 / 5.0) * np.log(
        positive_comp[:, agl_idx]
        / np.prod(positive_comp[:, other_idx], axis=1) ** 0.25
    )

    metrics_rows: list[dict] = []
    cluster_sizes_rows: list[dict] = []
    profile_rows: list[dict] = []
    cross_tab_rows: list[dict] = []
    assignments: dict[tuple[str, int], np.ndarray] = {}

    # Primary reference partition.
    record_partition(
        model="Primary five-band GBM-CLR KMeans",
        k=PRIMARY_K,
        labels=primary_labels,
        native_space="not applicable",
        native_silhouette=None,
        native_wss=None,
        primary_clr=primary_clr,
        primary_labels=primary_labels,
        raw_props=raw_props,
        band_cols=band_cols,
        balance=None,
        metrics_rows=metrics_rows,
        cluster_sizes_rows=cluster_sizes_rows,
        profile_rows=profile_rows,
        cross_tab_rows=cross_tab_rows,
    )
    assignments[("Primary five-band GBM-CLR KMeans", PRIMARY_K)] = primary_labels

    # Baseline A: AGL-only K-Means.
    agl_native = raw_props[:, agl_idx].reshape(-1, 1)
    for k in K_RANGE:
        km, labels = fit_kmeans(agl_native, k)
        record_partition(
            model="AGL-only KMeans",
            k=k,
            labels=labels,
            native_space="1D AGL proportion",
            native_silhouette=safe_silhouette(agl_native, labels),
            native_wss=float(km.inertia_),
            primary_clr=primary_clr,
            primary_labels=primary_labels,
            raw_props=raw_props,
            band_cols=band_cols,
            balance=None,
            metrics_rows=metrics_rows,
            cluster_sizes_rows=cluster_sizes_rows,
            profile_rows=profile_rows,
            cross_tab_rows=cross_tab_rows,
        )
        assignments[("AGL-only KMeans", k)] = labels

    # Baseline B: Raw five-band proportion K-Means.
    for k in K_RANGE:
        km, labels = fit_kmeans(raw_props, k)
        record_partition(
            model="Raw five-band KMeans",
            k=k,
            labels=labels,
            native_space="5D raw proportions",
            native_silhouette=safe_silhouette(raw_props, labels),
            native_wss=float(km.inertia_),
            primary_clr=primary_clr,
            primary_labels=primary_labels,
            raw_props=raw_props,
            band_cols=band_cols,
            balance=None,
            metrics_rows=metrics_rows,
            cluster_sizes_rows=cluster_sizes_rows,
            profile_rows=profile_rows,
            cross_tab_rows=cross_tab_rows,
        )
        assignments[("Raw five-band KMeans", k)] = labels

    # Baseline C: 1D ILR AGL-vs-other balance K-Means.
    ilr_native = ilr_balance.reshape(-1, 1)
    for k in K_RANGE:
        km, labels = fit_kmeans(ilr_native, k)
        record_partition(
            model="ILR balance KMeans",
            k=k,
            labels=labels,
            native_space="1D ILR AGL-vs-other balance",
            native_silhouette=safe_silhouette(ilr_native, labels),
            native_wss=float(km.inertia_),
            primary_clr=primary_clr,
            primary_labels=primary_labels,
            raw_props=raw_props,
            band_cols=band_cols,
            balance=ilr_balance,
            metrics_rows=metrics_rows,
            cluster_sizes_rows=cluster_sizes_rows,
            profile_rows=profile_rows,
            cross_tab_rows=cross_tab_rows,
        )
        assignments[("ILR balance KMeans", k)] = labels

    metrics_df = pd.DataFrame(metrics_rows)
    cluster_sizes_df = pd.DataFrame(cluster_sizes_rows)
    profile_df = pd.DataFrame(profile_rows)
    cross_tabs_df = pd.DataFrame(cross_tab_rows)

    # Required CSV outputs.
    metrics_df[metrics_df["model"] == "AGL-only KMeans"].to_csv(
        out_dir / "agl_baseline_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "Raw five-band KMeans"].to_csv(
        out_dir / "raw_five_band_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "ILR balance KMeans"].to_csv(
        out_dir / "ilr_balance_baseline_metrics.csv", index=False
    )
    metrics_df[metrics_df["model"] == "Primary five-band GBM-CLR KMeans"].to_csv(
        out_dir / "primary_clr_metrics.csv", index=False
    )
    metrics_df.to_csv(out_dir / "consolidated_metrics.csv", index=False)
    cluster_sizes_df.to_csv(out_dir / "baseline_cluster_sizes.csv", index=False)
    profile_df.to_csv(out_dir / "baseline_profile_comparison.csv", index=False)
    cross_tabs_df.to_csv(out_dir / "baseline_assignment_cross_tabs.csv", index=False)

    # ARI matrix at k=3.
    keys = [
        ("AGL-only KMeans", 3),
        ("Raw five-band KMeans", 3),
        ("ILR balance KMeans", 3),
        ("Primary five-band GBM-CLR KMeans", 3),
    ]
    key_names = [f"{m} k={k}" for m, k in keys]
    ari_mat = pd.DataFrame(index=key_names, columns=key_names, dtype=float)
    for i, (mi, ki) in enumerate(keys):
        for j, (mj, kj) in enumerate(keys):
            ari_mat.iloc[i, j] = adjusted_rand_score(
                assignments[(mi, ki)], assignments[(mj, kj)]
            )
    ari_mat.to_csv(out_dir / "baseline_ari_matrix.csv")

    # Figure: native silhouette comparison.
    native_df = metrics_df.dropna(subset=["native_silhouette"])
    if not native_df.empty:
        plt.figure(figsize=(10, 5))
        models = list(native_df["model"].unique())
        ks = sorted(native_df["k"].unique())
        width = 0.8 / max(len(models), 1)
        x = np.arange(len(ks))
        for i, model in enumerate(models):
            vals = []
            for k in ks:
                row = native_df[(native_df["model"] == model) & (native_df["k"] == k)]
                vals.append(row["native_silhouette"].iloc[0] if len(row) else np.nan)
            plt.bar(x + i * width, vals, width=width, label=model)
        plt.xticks(x + width * (len(models) - 1) / 2, [str(k) for k in ks])
        plt.xlabel("k")
        plt.ylabel("Native-space silhouette")
        plt.title("Native-space silhouette by model and k")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "native_silhouette_comparison.png", dpi=200)
        plt.close()

    # Figure: cluster-size comparison at k=3.
    cs3 = cluster_sizes_df[cluster_sizes_df["k"] == 3]
    if not cs3.empty:
        plt.figure(figsize=(10, 5))
        models = list(cs3["model"].unique())
        clusters = sorted(cs3["cluster"].unique())
        bottom = np.zeros(len(models))
        for cluster in clusters:
            vals = []
            for model in models:
                row = cs3[(cs3["model"] == model) & (cs3["cluster"] == cluster)]
                vals.append(row["pct"].iloc[0] if len(row) else 0.0)
            vals_arr = np.array(vals)
            plt.bar(models, vals_arr, bottom=bottom, label=f"cluster {cluster}")
            bottom += vals_arr
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Percent of schools")
        plt.title("Cluster-size comparison at k=3")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "cluster_size_comparison.png", dpi=200)
        plt.close()

    # Figure: five-band profile comparison at k=3.
    prof3 = profile_df[profile_df["k"] == 3].copy()
    if not prof3.empty:
        prof3["label"] = prof3["model"] + "\nC" + prof3["cluster"].astype(str)
        bottom = np.zeros(len(prof3))
        plt.figure(figsize=(12, 6))
        x = np.arange(len(prof3))
        for band in band_cols:
            vals = prof3[f"mean_{band}"].to_numpy(dtype=float)
            plt.bar(x, vals, bottom=bottom, label=band)
            bottom += vals
        plt.xticks(x, prof3["label"], rotation=60, ha="right", fontsize=7)
        plt.ylabel("Mean raw proportion")
        plt.title("Five-band profile comparison at k=3")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "five_band_profile_comparison.png", dpi=200)
        plt.close()

    # Figure: AGL vs five-band assignment heatmap at k=3.
    agl3 = assignments.get(("AGL-only KMeans", 3))
    if agl3 is not None:
        ct = pd.crosstab(agl3, primary_labels)
        plt.figure(figsize=(7, 5))
        plt.imshow(ct.to_numpy(), aspect="auto", cmap="Blues")
        plt.colorbar(label="Count")
        plt.xticks(range(len(ct.columns)), [str(c) for c in ct.columns])
        plt.yticks(range(len(ct.index)), [str(c) for c in ct.index])
        plt.xlabel("Primary five-band cluster")
        plt.ylabel("AGL-only cluster")
        plt.title("AGL-only vs five-band assignments at k=3")
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                plt.text(j, i, str(ct.iloc[i, j]), ha="center", va="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "agl_vs_five_band_heatmap.png", dpi=200)
        plt.close()

    # Figure: ARI comparison heatmap.
    plt.figure(figsize=(8, 6))
    plt.imshow(ari_mat.to_numpy(dtype=float), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="ARI")
    plt.xticks(range(len(ari_mat.columns)), ari_mat.columns, rotation=45, ha="right", fontsize=8)
    plt.yticks(range(len(ari_mat.index)), ari_mat.index, fontsize=8)
    plt.title("ARI matrix at k=3")
    plt.tight_layout()
    plt.savefig(out_dir / "ari_comparison_heatmap.png", dpi=200)
    plt.close()

    # Figure: ILR balance distributions by ILR cluster at k=3.
    ilr3 = assignments.get(("ILR balance KMeans", 3))
    if ilr3 is not None:
        clusters = sorted(pd.Series(ilr3).unique())
        data = [ilr_balance[ilr3 == c] for c in clusters]
        plt.figure(figsize=(8, 5))
        plt.boxplot(data, labels=[str(c) for c in clusters])
        plt.xlabel("ILR balance cluster")
        plt.ylabel("ILR AGL-vs-other balance")
        plt.title("ILR balance distributions by cluster at k=3")
        plt.tight_layout()
        plt.savefig(out_dir / "ilr_balance_distributions.png", dpi=200)
        plt.close()

    # README.
    readme = f"""# Experiment 4 — Fair Baseline Comparisons

Generated: {datetime.now(timezone.utc).isoformat()}

## Inputs used

- Data: `{args.data}`
- School ID: `{args.school_id}`
- n_test_takers: `{args.n_test_takers}`
- Band columns, ordered LE, HE, D, T, AGL: `{band_cols}`
- Primary labels: `{args.primary_labels}`, column `{args.primary_label_col}`
- Primary CLR: `{args.primary_clr}`
- Positive compositions: `{args.positive_cols if args.positive_cols else 'derived by inverse CLR from primary CLR'}`
- Filter: n_test_takers >= {args.n_min}
- Filtered schools: {len(filtered)}

## Metric-space warnings

- Native-space silhouettes and WSS are computed in the geometry used by each baseline.
- Common five-dimensional CLR-space silhouettes are computed in the supplied/derived primary CLR space.
- WSS values are not comparable across different geometries.
- ARI measures partition agreement, not correctness or model superiority.
- The ILR baseline depends on the zero-treatment procedure used to obtain positive compositions.

## Outputs

- CSV files: metrics, cluster sizes, profiles, cross-tabs, ARI matrix.
- Figures: native silhouette, cluster-size, five-band profile, AGL-vs-five-band heatmap, ARI heatmap, ILR distributions.
- `experiment_manifest.json`
- `final_report.md`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    # Final report.
    def metric_value(model: str, column: str, k: int = 3) -> float | str:
        row = metrics_df[(metrics_df["model"] == model) & (metrics_df["k"] == k)]
        if row.empty:
            return "NA"
        return row[column].iloc[0]

    primary_ct = pd.crosstab(agl3, primary_labels) if agl3 is not None else pd.DataFrame()
    report = f"""# Final Report — Fair Baseline Comparisons

Generated: {datetime.now(timezone.utc).isoformat()}

## Population

- Filtered schools: {len(filtered)}
- Primary label count: {len(pd.unique(primary_labels))}
- k range for baselines: {K_RANGE}

## Consolidated metrics at k=3

```text
{metrics_df[metrics_df["k"] == 3].to_string(index=False)}