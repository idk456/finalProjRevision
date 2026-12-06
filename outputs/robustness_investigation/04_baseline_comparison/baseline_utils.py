#!/usr/bin/env python3
"""Helper utilities for Experiment 4: fair baseline comparisons for CRLA clustering."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def find_repo_root(start: Path) -> Path:
    """Walk upward from ``start`` until ``data/CRLA_2025_2026.csv`` is found."""
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "CRLA_2025_2026.csv").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate data/CRLA_2025_2026.csv above {start}."
    )


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_ilr_agl_balance(positive_comp: np.ndarray, agl_idx: int = 4) -> np.ndarray:
    """Compute the 1-D orthonormal ILR balance contrasting AGL vs the other 4 bands.

    Formula: b_AGL = sqrt(4/5) * ln(AGL / (LE * HE * D * T)^(1/4)).
    Requires strictly positive compositions summing to 1.
    """
    comp = np.asarray(positive_comp, dtype=float)
    if comp.ndim != 2 or comp.shape[1] != 5:
        raise ValueError(f"Expected 2D array with 5 columns, got {comp.shape}.")
    if not np.isfinite(comp).all() or (comp <= 0).any():
        raise ValueError("ILR balance requires finite, strictly positive compositions.")
    if not np.allclose(comp.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError("ILR balance input compositions do not sum to 1.")

    other_idx = [i for i in range(5) if i != agl_idx]
    other_geom = np.exp(np.mean(np.log(comp[:, other_idx]), axis=1))
    return np.sqrt(4.0 / 5.0) * np.log(comp[:, agl_idx] / other_geom)


def fit_standard_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_init: int = 20,
    max_iter: int = 300,
    random_state: int = 42,
) -> tuple[KMeans, np.ndarray]:
    """Fit K-Means using the primary project configuration."""
    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
        algorithm="lloyd",
    )
    labels = km.fit_predict(X).astype(int)
    return km, labels


def compute_wss(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute internal within-cluster sum of squares in feature matrix ``X``."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    total = 0.0
    for cid in np.unique(lbl):
        pts = arr[lbl == cid]
        total += float(((pts - pts.mean(axis=0)) ** 2).sum())
    return total


def safe_internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute exact Euclidean silhouette, WSS, Calinski-Harabasz, and Davies-Bouldin."""
    lbl = np.asarray(labels)
    uniq = np.unique(lbl)
    wss = compute_wss(X, lbl)
    if len(uniq) < 2 or len(uniq) >= len(lbl):
        return {
            "silhouette": float("nan"),
            "wss": wss,
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }
    return {
        "silhouette": float(silhouette_score(X, lbl, metric="euclidean")),
        "wss": wss,
        "calinski_harabasz": float(calinski_harabasz_score(X, lbl)),
        "davies_bouldin": float(davies_bouldin_score(X, lbl)),
    }


def hungarian_match_to_reference(
    labels: np.ndarray, reference_labels: np.ndarray
) -> tuple[np.ndarray, dict[int, int]]:
    """Map cluster IDs in ``labels`` to maximize overlap with ``reference_labels`` (when same k)."""
    ct = pd.crosstab(pd.Series(labels), pd.Series(reference_labels))
    row_ind, col_ind = linear_sum_assignment(-ct.to_numpy())
    mapping = {
        int(ct.index[r]): int(ct.columns[c]) for r, c in zip(row_ind, col_ind)
    }
    matched = np.array([mapping[int(x)] for x in labels], dtype=int)
    return matched, mapping


def align_primary_assignments_by_id(
    eligible_df: pd.DataFrame, assignments_path: Path
) -> pd.DataFrame:
    """Load saved primary assignments and join strictly by ``school_id``."""
    saved = pd.read_csv(assignments_path)
    required = {"school_id", "cluster_presented", "cluster_original"}
    missing = required - set(saved.columns)
    if missing:
        raise ValueError(f"Primary assignments file missing columns: {sorted(missing)}")

    left = eligible_df[["school_id"]].copy()
    left["school_id"] = left["school_id"].astype(str)
    right = saved[["school_id", "cluster_presented", "cluster_original"]].copy()
    right["school_id"] = right["school_id"].astype(str)

    if not left["school_id"].is_unique:
        raise ValueError("Duplicate school_id found in filtered dataset.")
    if not right["school_id"].is_unique:
        raise ValueError("Duplicate school_id found in saved assignments.")

    merged = left.merge(right, on="school_id", how="inner", validate="one_to_one")
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError(
            f"ID alignment mismatch: filtered={len(left)}, saved={len(right)}, merged={len(merged)}."
        )
    # Re-align to exact eligible_df order via left merge
    ordered = left.merge(right, on="school_id", how="left", validate="one_to_one")
    if ordered["cluster_presented"].isna().any():
        raise ValueError("Missing cluster_presented after ID alignment.")
    return ordered


def run_validation_check(
    checks: list[dict],
    name: str,
    condition: bool,
    detail: str,
    logger: logging.Logger,
) -> None:
    """Record a validation assertion and raise ValueError if it fails."""
    status = "PASS" if condition else "FAIL"
    checks.append({"check_name": name, "status": status, "detail": detail})
    if condition:
        logger.info("[PASS] %s: %s", name, detail)
    else:
        logger.error("[FAIL] %s: %s", name, detail)
        raise ValueError(f"Validation check '{name}' failed: {detail}")


def manual_silhouette(X: np.ndarray, labels: np.ndarray, chunk_size: int = 500) -> float:
    """Compute exact Euclidean silhouette independently of sklearn via chunked cdist."""
    from scipy.spatial.distance import cdist

    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    uniq = np.unique(lbl)
    n = len(arr)
    if len(uniq) < 2 or len(uniq) >= n:
        return float("nan")

    cluster_indices = {c: np.flatnonzero(lbl == c) for c in uniq}
    sil_values = np.empty(n, dtype=float)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dmat = cdist(arr[start:end], arr, metric="euclidean")
        for local_i, global_i in enumerate(range(start, end)):
            ci = lbl[global_i]
            own_idx = cluster_indices[ci]
            if len(own_idx) <= 1:
                sil_values[global_i] = 0.0
                continue
            a_i = float(dmat[local_i, own_idx].sum() / (len(own_idx) - 1))
            b_i = min(
                float(dmat[local_i, other_idx].mean())
                for c, other_idx in cluster_indices.items()
                if c != ci
            )
            denom = max(a_i, b_i)
            sil_values[global_i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(sil_values.mean())


def verify_metrics_independently(
    X: np.ndarray,
    labels: np.ndarray,
    reported_wss: float,
    reported_sil: float,
    km_inertia: float | None = None,
) -> tuple[bool, str]:
    """Independently cross-check WSS (against manual formula and KMeans inertia) and silhouette."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    manual_wss = 0.0
    for cid in np.unique(lbl):
        pts = arr[lbl == cid]
        centroid = pts.mean(axis=0)
        manual_wss += float(np.sum(np.square(pts - centroid)))
    wss_ok = bool(np.isclose(manual_wss, reported_wss, rtol=1e-9, atol=1e-9))
    inertia_note = ""
    if km_inertia is not None:
        # KMeans.inertia_ uses pre-convergence tol=1e-4 centroids, so manual_wss <= km_inertia + eps
        inertia_ok = bool(
            np.isclose(manual_wss, km_inertia, rtol=1e-3, atol=1e-3)
            and manual_wss <= km_inertia + 1e-7
        )
        wss_ok = wss_ok and inertia_ok
        inertia_note = f", km_inertia={km_inertia:.6f}"

    man_sil = manual_silhouette(arr, lbl)
    sil_ok = bool(np.isclose(man_sil, reported_sil, rtol=1e-9, atol=1e-9))
    detail = (
        f"manual_wss={manual_wss:.6f}, reported_wss={reported_wss:.6f}{inertia_note}, "
        f"manual_sil={man_sil:.6f}, reported_sil={reported_sil:.6f}"
    )
    return bool(wss_ok and sil_ok), detail


def build_similar_agl_variation_table(
    school_ids: np.ndarray,
    raw_props: np.ndarray,
    primary_labels: np.ndarray,
    agl_k3_labels: np.ndarray,
    band_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify non-AGL band variation among schools with similar AGL shares."""
    df = pd.DataFrame(raw_props * 100.0, columns=band_names)
    df.insert(0, "school_id", school_ids)
    df["primary_cluster"] = primary_labels
    df["agl_k3_cluster"] = agl_k3_labels

    # 1. Variation within fixed AGL strata
    bins = [(-1e-9, 1e-9), (1e-9, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 100.1)]
    bin_labels = ["0%", "(0%, 10%]", "(10%, 20%]", "(20%, 30%]", ">30%"]
    strata_rows = []
    for (lo, hi), blabel in zip(bins, bin_labels):
        sub = df[(df["AGL"] > lo) & (df["AGL"] <= hi)]
        if sub.empty:
            continue
        for c in sorted(sub["primary_cluster"].unique()):
            csub = sub[sub["primary_cluster"] == c]
            row = {
                "agl_stratum": blabel,
                "primary_cluster": int(c),
                "n_schools": int(len(csub)),
                "pct_of_stratum": float(len(csub) / len(sub) * 100.0),
            }
            for b in band_names:
                row[f"mean_{b}_pct"] = float(csub[b].mean())
                row[f"sd_{b}_pct"] = float(csub[b].std(ddof=1)) if len(csub) > 1 else 0.0
            strata_rows.append(row)

    # 2. Variation within each AGL-only k=3 cluster split by primary CLR cluster
    split_rows = []
    for ac in sorted(df["agl_k3_cluster"].unique()):
        asub = df[df["agl_k3_cluster"] == ac]
        for pc in sorted(asub["primary_cluster"].unique()):
            psub = asub[asub["primary_cluster"] == pc]
            row = {
                "agl_k3_cluster": int(ac),
                "primary_cluster": int(pc),
                "n_schools": int(len(psub)),
                "pct_of_agl_cluster": float(len(psub) / len(asub) * 100.0),
            }
            for b in band_names:
                row[f"mean_{b}_pct"] = float(psub[b].mean())
            split_rows.append(row)

    return pd.DataFrame(strata_rows), pd.DataFrame(split_rows)
