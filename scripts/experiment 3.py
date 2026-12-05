#!/usr/bin/env python3
"""Robustness investigation 04: zero-free ILR clustering and zero-replacement geometry.

Reproducible companion to ``crla_clustering_revised_v2.py``.  It imports that module's
own GBM replacement / CLR / K-Means helpers so the original model is reproduced exactly
rather than re-implemented.

Run from anywhere:   python scripts/robustness_04_zero_free_geometry.py
Outputs:             outputs/robustness_investigation/04_zero_free_geometry/
Nothing in the existing project outputs is modified.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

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
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import crla_clustering_revised_v2 as P  # noqa: E402  (original project module)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATA_PATH = ROOT / "data" / "CRLA_2025_2026.csv"
ORIGINAL_ASSIGNMENTS = (ROOT / "outputs" / "crla_clustering_results" / "gbm_adjusted"
                        / "run_20261205_185110" / "final" / "cluster_assignments.csv")
OUT = ROOT / "outputs" / "robustness_investigation" / "04_zero_free_geometry"

MIN_N = 12
EXPECTED_SCHOOLS_ELIGIBLE = 5841
EXPECTED_ZERO_FREE = 3747
EXPECTED_ZERO_CONTAINING = 2094
SEED = 42
N_INIT = 20
MAX_ITER = 300
KS = (2, 3, 4, 5)
STABILITY_SEEDS_N20 = list(range(0, 10))          # n_init=20 fits with different seeds
STABILITY_SEEDS_N1 = list(range(100, 120))        # single-initialisation fits
RESAMPLE_REPEATS = 30
RESAMPLE_FRACTION = 0.80
NULL_REPS = 30
N_PAIRS_PER_STRATUM = 500_000
BANDS = P.BANDS
BAND_SHORT = ["LE", "HE", "D", "T", "AGL"]
BAND_NAMES = [P.BAND_LABELS[b] for b in BANDS]
QUANTS = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
REF = "gbm_adj_f0.65"      # the project's original treatment

TREATMENTS = {
    "gbm_adj_f0.65":  dict(kind="gbm", adjust=True,  frac=0.65, role="ORIGINAL project model"),
    "gbm_unadjusted": dict(kind="gbm", adjust=False, frac=0.65, role="project's own unadjusted GBM"),
    "gbm_adj_f0.30":  dict(kind="gbm", adjust=True,  frac=0.30, role="supplementary: tighter cap"),
    "gbm_adj_f0.95":  dict(kind="gbm", adjust=True,  frac=0.95, role="supplementary: looser cap"),
    "mult_half_count": dict(kind="mult", role="supplementary: simple multiplicative, delta=0.5/n"),
    "additive_half_count": dict(kind="add", role="supplementary: +0.5 count to ALL parts (alters zero-free rows)"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(OUT / name, index=index)


# ----------------------------------------------------------------------------
# Compositional helpers
# ----------------------------------------------------------------------------
def clr(x: np.ndarray) -> np.ndarray:
    return P.clr_transform(x)


def closure(x: np.ndarray) -> np.ndarray:
    return x / x.sum(axis=-1, keepdims=True)


def geo_center_from_clr(c: np.ndarray) -> np.ndarray:
    """Inverse CLR of a CLR-space mean = closed geometric mean of the members."""
    return closure(np.exp(c))


def kmeans(X: np.ndarray, k: int, seed: int = SEED, n_init: int = N_INIT) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=MAX_ITER,
                  random_state=seed, algorithm="lloyd").fit(X)


def relabel(labels: np.ndarray, agl_prop: np.ndarray) -> np.ndarray:
    """Presentation labels 1..k by ascending mean AGL share (same convention as project)."""
    out, _ = P.relabel_by_at_grade(labels, agl_prop)
    return out


def ari_ids(a: pd.Series, b: pd.Series, ids: pd.Index) -> tuple[float, float, int]:
    """ARI + optimally-matched agreement on an explicit, identical set of school IDs."""
    assert a.index.is_unique and b.index.is_unique
    assert ids.isin(a.index).all() and ids.isin(b.index).all(), "IDs missing from a label set"
    la, lb = a.loc[ids].to_numpy(), b.loc[ids].to_numpy()
    assert len(la) == len(lb) == len(ids)
    return (float(adjusted_rand_score(la, lb)), float(P.matched_agreement(la, lb)), len(ids))


def model_metrics(Xilr: np.ndarray, labels: np.ndarray) -> dict:
    sizes = np.bincount(labels)[1:] if labels.min() == 1 else np.bincount(labels)
    n = len(labels)
    return dict(
        silhouette=float(silhouette_score(Xilr, labels)),
        wss=float(P.within_cluster_sum_squares(Xilr, labels)),
        calinski_harabasz=float(calinski_harabasz_score(Xilr, labels)),
        davies_bouldin=float(davies_bouldin_score(Xilr, labels)),
        cluster_sizes="|".join(map(str, sizes)),
        smallest_cluster_n=int(sizes.min()),
        smallest_cluster_pct=float(sizes.min() / n * 100),
        largest_cluster_pct=float(sizes.max() / n * 100),
    )


def profile_rows(model: str, k: int, labels: np.ndarray, prop: np.ndarray, clr_x: np.ndarray,
                 extra: dict | None = None) -> list[dict]:
    rows = []
    for c in np.unique(labels):
        m = labels == c
        arith = prop[m].mean(axis=0) * 100
        geo = geo_center_from_clr(clr_x[m].mean(axis=0)) * 100
        row = dict(model=model, k=k, cluster=int(c), n=int(m.sum()), pct_of_sample=m.mean() * 100)
        for j, s in enumerate(BAND_SHORT):
            row[f"arith_{s}_pct"] = arith[j]
        for j, s in enumerate(BAND_SHORT):
            row[f"geo_{s}_pct"] = geo[j]
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Replacement treatments
# ----------------------------------------------------------------------------
def build_treatment(name: str, counts: np.ndarray, n_tt: np.ndarray) -> dict:
    spec = TREATMENTS[name]
    diag = None
    if spec["kind"] == "gbm":
        prop, diag = P.bayesian_multiplicative_zero_replacement(
            counts, frac=spec["frac"], adjust=spec["adjust"])
    elif spec["kind"] == "mult":
        prop = counts / n_tt[:, None]
        zero = counts == 0
        delta = np.where(zero, 0.5 / n_tt[:, None], 0.0)
        s = delta.sum(axis=1, keepdims=True)
        prop = np.where(zero, delta, prop * (1 - s))
    elif spec["kind"] == "add":
        prop = closure(counts + 0.5)
    else:
        raise ValueError(name)
    assert np.isfinite(prop).all() and (prop > 0).all()
    assert np.allclose(prop.sum(axis=1), 1.0, atol=1e-10)
    return dict(prop=prop, clr=clr(prop), diag=diag, spec=spec)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    checks: list[dict] = []
    key: dict = {}

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
        assert ok, f"VALIDATION FAILED: {name} {detail}"

    # ------------------------------------------------------------------ data
    log("loading data via the project's own preparation code")
    df = pd.read_csv(DATA_PATH)
    d = P.prepare_analysis_data(df, MIN_N, 0.65, True)
    schools = d.schools.reset_index(drop=True)
    sid = pd.Index(schools["school_id"].to_numpy(), name="school_id")
    counts = d.count_matrix                       # float, original integer counts
    n_tt = schools["n_test_takers"].to_numpy(float)
    zero_mask = counts == 0
    zero_free = ~zero_mask.any(axis=1)            # defined from ORIGINAL COUNTS only
    zf_idx = np.flatnonzero(zero_free)
    zc_idx = np.flatnonzero(~zero_free)
    sid_zf = sid[zero_free]
    sid_zc = sid[~zero_free]

    check("eligible schools == 5841", len(schools) == EXPECTED_SCHOOLS_ELIGIBLE, str(len(schools)))
    check("zero-free schools == 3747", zero_free.sum() == EXPECTED_ZERO_FREE, str(zero_free.sum()))
    check("zero-containing schools == 2094", (~zero_free).sum() == EXPECTED_ZERO_CONTAINING)
    check("school IDs unique", sid.is_unique)
    check("counts sum to n_test_takers", np.array_equal(counts.sum(axis=1), n_tt))
    check("zero-free counts all strictly positive", (counts[zero_free] > 0).all())

    # original assignments, matched on school_id
    orig_df = pd.read_csv(ORIGINAL_ASSIGNMENTS)
    orig = pd.Series(orig_df["cluster_presented"].to_numpy(), index=pd.Index(orig_df["school_id"], name="school_id"))
    check("original assignment IDs == analysis IDs (same order)", np.array_equal(orig.index.to_numpy(), sid.to_numpy()))
    orig_sizes = orig.value_counts().sort_index().tolist()
    check("original cluster sizes 991|3580|1270", orig_sizes == [991, 3580, 1270], str(orig_sizes))

    # ------------------------------------------------------------ treatments
    log("building replacement treatments")
    T = {name: build_treatment(name, counts, n_tt) for name in TREATMENTS}
    agl = BANDS.index("at_grade_level")
    # reproduce the original partition exactly from the project's pipeline
    km0 = kmeans(T[REF]["clr"], 3)
    lab0 = relabel(km0.labels_, T[REF]["prop"][:, agl])
    ari_repro = adjusted_rand_score(lab0, orig.to_numpy())
    check("original model reproduced exactly (ARI vs saved == 1)", np.isclose(ari_repro, 1.0), f"{ari_repro:.6f}")
    check("reproduced labels identical to saved", np.array_equal(lab0, orig.to_numpy()))

    # GBM treatments leave zero-free rows untouched (structural property of the implementation)
    base_zf = closure(counts[zero_free])
    for name in ("gbm_adj_f0.65", "gbm_unadjusted", "gbm_adj_f0.30", "gbm_adj_f0.95", "mult_half_count"):
        check(f"{name}: zero-free rows identical to raw proportions",
              np.allclose(T[name]["prop"][zero_free], base_zf, atol=1e-13, rtol=0))
    key["additive_alters_zero_free"] = bool(not np.allclose(T["additive_half_count"]["prop"][zero_free], base_zf))

    # ============================================================ EXPERIMENT A
    log("Experiment A: zero-free sample, CLR, ILR (Helmert)")
    P_zf = base_zf                                   # NO replacement
    check("zero-free proportions strictly positive", (P_zf > 0).all())
    check("zero-free proportions sum to one", np.allclose(P_zf.sum(axis=1), 1.0, atol=1e-12))
    CLR_zf = clr(P_zf)
    check("CLR finite", np.isfinite(CLR_zf).all())
    check("CLR row sums ~ 0", np.abs(CLR_zf.sum(axis=1)).max() < 1e-12, f"{np.abs(CLR_zf.sum(axis=1)).max():.2e}")
    V = helmert(5, full=False)                       # 4x5 orthonormal contrast matrix
    check("ILR basis rows orthonormal (V V' = I4)", np.allclose(V @ V.T, np.eye(4), atol=1e-14))
    check("ILR basis orthogonal to constant vector (V 1 = 0)", np.allclose(V @ np.ones(5), 0, atol=1e-14))
    ILR_zf = CLR_zf @ V.T                            # ilr(x) = V log(x) = V clr(x)
    check("ILR finite", np.isfinite(ILR_zf).all())
    check("CLR recoverable from ILR (ILR @ V == CLR)", np.allclose(ILR_zf @ V, CLR_zf, atol=1e-12))
    dc, di = pdist(CLR_zf), pdist(ILR_zf)
    check("ILR and CLR Euclidean distances agree (all 3747 choose 2 pairs)", np.abs(dc - di).max() < 1e-10,
          f"max |diff|={np.abs(dc - di).max():.2e}; pairs={len(dc)}")
    # independent Aitchison definition: sqrt(1/(2D) sum_ij (log(xi/xj) - log(yi/yj))^2)
    rng0 = np.random.default_rng(SEED)
    ii, jj = rng0.integers(0, len(P_zf), 2000), rng0.integers(0, len(P_zf), 2000)
    lx = np.log(P_zf)
    a_def = np.sqrt(np.sum((lx[ii][:, :, None] - lx[ii][:, None, :] - lx[jj][:, :, None] + lx[jj][:, None, :]) ** 2,
                           axis=(1, 2)) / (2 * 5))
    check("Aitchison distance (log-ratio definition) == CLR Euclidean", np.allclose(a_def, np.linalg.norm(CLR_zf[ii] - CLR_zf[jj], axis=1), atol=1e-10))

    sample = schools.loc[zero_free, ["school_id", "region", "division", "language", "n_test_takers"]].reset_index(drop=True)
    for j, b in enumerate(BAND_SHORT):
        sample[f"count_{b}"] = counts[zero_free][:, j].astype(int)
    for j, b in enumerate(BAND_SHORT):
        sample[f"prop_{b}"] = P_zf[:, j]
    for j, b in enumerate(BAND_SHORT):
        sample[f"clr_{b}"] = CLR_zf[:, j]
    for j in range(4):
        sample[f"ilr_{j + 1}"] = ILR_zf[:, j]
    sample["original_cluster"] = orig.loc[sid_zf].to_numpy()
    save(sample, "zero_free_sample.csv")
    pd.DataFrame(V, columns=BAND_SHORT, index=[f"ilr_{j + 1}" for j in range(4)]).to_csv(OUT / "ilr_helmert_basis.csv")

    # zero-status population summary (selection-effect context)
    pop_rows = []
    for lab, m in (("zero_free", zero_free), ("zero_containing", ~zero_free)):
        r = dict(population=lab, n=int(m.sum()), median_n_test_takers=float(np.median(n_tt[m])),
                 mean_n_test_takers=float(n_tt[m].mean()), pct_n_le_20=float((n_tt[m] <= 20).mean() * 100))
        for j, b in enumerate(BAND_SHORT):
            r[f"mean_raw_prop_{b}_pct"] = float(closure(counts[m])[:, j].mean() * 100)
        for c in (1, 2, 3):
            r[f"pct_orig_cluster_{c}"] = float((orig.to_numpy()[m] == c).mean() * 100)
        pop_rows.append(r)
    save(pd.DataFrame(pop_rows), "zero_status_population_summary.csv")
    save(pd.crosstab(schools["region"], np.where(zero_free, "zero_free", "zero_containing"), normalize="index").mul(100).round(2)
         .reset_index(), "zero_status_by_region_pct.csv")

    # ============================================================ EXPERIMENT B
    log("Experiment B: zero-free clustering k=2..5 (K-Means + Ward) on ILR")
    metrics_rows, size_rows, profile_all, iso_rows = [], [], [], []
    ZF = {}                                   # (algo, k) -> presented labels 1..k  (Series by school_id)
    agl_zf = P_zf[:, agl]
    ward_tree = linkage(ILR_zf, method="ward", metric="euclidean")
    for k in KS:
        for algo in ("kmeans", "ward"):
            if algo == "kmeans":
                fit = kmeans(ILR_zf, k)
                raw = fit.labels_
                # K-Means in ILR must match K-Means in CLR (isometry) -> check once per k
                fit_clr = kmeans(CLR_zf, k)
                raw_clr = fit_clr.labels_
                a_ic = adjusted_rand_score(raw, raw_clr)
                w_i = P.within_cluster_sum_squares(ILR_zf, raw)
                w_c = P.within_cluster_sum_squares(CLR_zf, raw_clr)
                iso_rows.append(dict(k=k, ari_ilr_vs_clr_fit=a_ic, wss_ilr_fit=w_i, wss_clr_fit=w_c,
                                     wss_rel_diff=abs(w_i - w_c) / w_c,
                                     n_schools_label_differs=int((relabel(raw, agl_zf) != relabel(raw_clr, agl_zf)).sum())))
                # isometry => same objective; tiny label differences come only from sklearn's convergence
                # tolerance / floating point on boundary schools, so require near-identity, not bit-identity.
                check(f"K-Means in ILR vs CLR equivalent up to convergence tolerance (k={k})",
                      a_ic > 0.99 and abs(w_i - w_c) / w_c < 1e-3, f"ARI={a_ic:.6f}; WSS rel diff={abs(w_i - w_c) / w_c:.2e}")
            else:
                raw = cut_tree(ward_tree, n_clusters=[k]).ravel().astype(int)
            lab = relabel(raw, agl_zf)
            ZF[(algo, k)] = pd.Series(lab, index=sid_zf)
            m = model_metrics(ILR_zf, lab)
            check(f"{algo} k={k} cluster sizes sum to 3747", sum(map(int, m["cluster_sizes"].split("|"))) == EXPECTED_ZERO_FREE)
            metrics_rows.append(dict(algorithm=algo, k=k, n_schools=len(lab), **m))
            for c, n in zip(range(1, k + 1), m["cluster_sizes"].split("|")):
                size_rows.append(dict(algorithm=algo, k=k, cluster=c, n=int(n), pct=int(n) / len(lab) * 100))
            profile_all += profile_rows(f"zero_free_{algo}", k, lab, P_zf, CLR_zf)
    save(pd.DataFrame(metrics_rows), "zero_free_kmeans_metrics.csv")
    save(pd.DataFrame(iso_rows), "ilr_vs_clr_kmeans_equivalence.csv")
    save(pd.DataFrame(size_rows), "zero_free_cluster_sizes.csv")

    # original partition restricted to zero-free schools (for profile comparison)
    orig_zf = orig.loc[sid_zf]
    profile_all += profile_rows("original_gbm_k3_zero_free_members_only", 3, orig_zf.to_numpy(), P_zf, CLR_zf)
    profile_all += profile_rows("original_gbm_k3_full_sample_arith_raw_prop", 3, orig.to_numpy(),
                                closure(counts), T[REF]["clr"])
    save(pd.DataFrame(profile_all), "zero_free_cluster_profiles.csv")

    # --- initialisation stability
    log("  initialisation stability")
    stab = []
    for k in KS:
        ref_lab = ZF[("kmeans", k)].to_numpy()
        for tag, seeds, ni in (("n_init20", STABILITY_SEEDS_N20, N_INIT), ("n_init1", STABILITY_SEEDS_N1, 1)):
            aris, inert = [], []
            for s in seeds:
                f = kmeans(ILR_zf, k, seed=s, n_init=ni)
                aris.append(adjusted_rand_score(ref_lab, f.labels_))
                inert.append(f.inertia_)
            ref_inertia = P.within_cluster_sum_squares(ILR_zf, ref_lab)
            stab.append(dict(k=k, setting=tag, n_fits=len(seeds), ari_vs_seed42_min=min(aris),
                             ari_vs_seed42_mean=float(np.mean(aris)), ari_vs_seed42_max=max(aris),
                             inertia_min=min(inert), inertia_max=max(inert), reference_wss=ref_inertia,
                             fits_reaching_reference_wss=int(np.sum(np.array(inert) <= ref_inertia * (1 + 1e-9)))))
    save(pd.DataFrame(stab), "zero_free_kmeans_seed_stability.csv")

    # --- resampling stability (fit on 80%, assign all, ARI vs reference)
    log("  resampling stability")
    rs = []
    rng = np.random.default_rng(SEED)
    for k in KS:
        ref_lab = ZF[("kmeans", k)].to_numpy()
        vals = []
        for r in range(RESAMPLE_REPEATS):
            idx = rng.choice(len(ILR_zf), int(RESAMPLE_FRACTION * len(ILR_zf)), replace=False)
            f = kmeans(ILR_zf[idx], k, seed=SEED + r, n_init=10)
            pred = f.predict(ILR_zf)
            vals.append(adjusted_rand_score(ref_lab, pred))
        rs.append(dict(k=k, repeats=RESAMPLE_REPEATS, fraction=RESAMPLE_FRACTION, ari_mean=np.mean(vals),
                       ari_sd=np.std(vals, ddof=1), ari_min=np.min(vals), ari_p05=np.quantile(vals, .05)))
    save(pd.DataFrame(rs), "zero_free_resampling_stability.csv")

    # --- Gaussian reference (null) for silhouette
    log("  Gaussian reference simulation for silhouette")
    mu, cov = ILR_zf.mean(axis=0), np.cov(ILR_zf, rowvar=False)
    rng = np.random.default_rng(SEED)
    nul = []
    for r in range(NULL_REPS):
        Z = rng.multivariate_normal(mu, cov, size=len(ILR_zf))
        for k in KS:
            f = kmeans(Z, k, seed=SEED, n_init=10)
            nul.append(dict(rep=r, k=k, silhouette=silhouette_score(Z, f.labels_)))
    nul = pd.DataFrame(nul)
    nul_s = nul.groupby("k")["silhouette"].agg(null_mean="mean", null_p95=lambda s: s.quantile(.95), null_max="max").reset_index()
    obs = pd.DataFrame(metrics_rows).query("algorithm=='kmeans'")[["k", "silhouette"]].rename(columns={"silhouette": "observed"})
    nul_s = nul_s.merge(obs, on="k")
    save(nul_s, "zero_free_silhouette_gaussian_reference.csv")

    # ============================================================ EXPERIMENT C
    log("Experiment C: zero-free solutions vs original assignments (identical 3,747 IDs)")
    ari_rows, xtab_rows = [], []
    csize_rows = []
    for (algo, k), lab in ZF.items():
        a, ag, n = ari_ids(lab, orig, sid_zf)
        ari_rows.append(dict(experiment="C", comparison="zero_free_fit_vs_original_restricted", model_a=f"zero_free_{algo}_k{k}",
                             model_b="original_gbm_adj_k3", population="zero_free", n_ids=n, ARI=a,
                             matched_agreement_pct=ag * 100))
        ct = pd.crosstab(orig_zf.rename("original_cluster"), lab.rename("zero_free_cluster"))
        for oc in ct.index:
            for zc in ct.columns:
                xtab_rows.append(dict(algorithm=algo, k=k, original_cluster=int(oc), zero_free_cluster=int(zc),
                                      n=int(ct.loc[oc, zc]), row_pct=float(ct.loc[oc, zc] / ct.loc[oc].sum() * 100),
                                      col_pct=float(ct.loc[oc, zc] / ct[zc].sum() * 100)))
        if k == 3:
            for c in (1, 2, 3):
                csize_rows.append(dict(algorithm=algo, original_n_restricted=int((orig_zf == c).sum()),
                                       original_n_full=int((orig == c).sum()), zero_free_fit_n=int((lab == c).sum()), cluster=c))
    save(pd.DataFrame(xtab_rows), "zero_free_assignment_cross_tabs.csv")
    save(pd.DataFrame(csize_rows), "zero_free_cluster_size_changes_k3.csv")

    # profile & geometric-centre differences for k=3 under optimal matching to original-restricted clusters
    diffs = []
    for algo in ("kmeans", "ward"):
        lab = ZF[(algo, 3)].to_numpy()
        ct = pd.crosstab(orig_zf.to_numpy(), lab).to_numpy()
        r_i, c_i = linear_sum_assignment(-ct)
        for ro, co in zip(r_i + 1, c_i + 1):
            mo, mz = orig_zf.to_numpy() == ro, lab == co
            a_o, a_z = P_zf[mo].mean(0) * 100, P_zf[mz].mean(0) * 100
            g_o, g_z = geo_center_from_clr(CLR_zf[mo].mean(0)) * 100, geo_center_from_clr(CLR_zf[mz].mean(0)) * 100
            row = dict(algorithm=algo, original_cluster=ro, matched_zero_free_cluster=co,
                       overlap_n=int((mo & mz).sum()), original_n=int(mo.sum()), zero_free_n=int(mz.sum()),
                       aitchison_distance_between_geometric_centres=float(np.linalg.norm(CLR_zf[mo].mean(0) - CLR_zf[mz].mean(0))))
            for j, b in enumerate(BAND_SHORT):
                row[f"arith_diff_{b}_pp"] = a_z[j] - a_o[j]
            for j, b in enumerate(BAND_SHORT):
                row[f"geo_diff_{b}_pp"] = g_z[j] - g_o[j]
            diffs.append(row)
    save(pd.DataFrame(diffs), "zero_free_k3_profile_differences_matched.csv")

    # ---- how the ORIGINAL clusters relate to zero patterns, school size and zero-free geometry
    zrows = []
    for c in (1, 2, 3):
        m = orig.to_numpy() == c
        r = dict(original_cluster=c, n=int(m.sum()), pct_zero_free=float((~zero_mask[m].any(1)).mean() * 100),
                 median_n_test_takers=float(np.median(n_tt[m])), mean_zero_components=float(zero_mask[m].sum(1).mean()))
        for j, b in enumerate(BAND_SHORT):
            r[f"pct_with_zero_{b}"] = float(zero_mask[m, j].mean() * 100)
        zrows.append(r)
    save(pd.DataFrame(zrows), "original_clusters_by_zero_pattern.csv")
    pat = pd.Series(["+".join(BAND_SHORT[j] for j in range(5) if zero_mask[i, j]) or "none" for i in range(len(sid))], index=sid)
    pt = pd.crosstab(pat, orig).rename(columns=lambda c: f"orig_cluster_{c}")
    pt["total"] = pt.sum(1)
    pt["median_n_test_takers"] = pd.Series(n_tt, index=sid).groupby(pat).median()
    save(pt.sort_values("total", ascending=False).reset_index().rename(columns={"index": "zero_pattern", "row_0": "zero_pattern"}), "original_cluster_by_exact_zero_pattern.csv")
    ol = orig_zf.to_numpy()
    save(pd.DataFrame([dict(partition="original GBM k=3 labels, zero-free members only (ILR geometry)", **model_metrics(ILR_zf, ol)),
                       dict(partition="zero-free-only K-Means k=3 (reference)", **model_metrics(ILR_zf, ZF[("kmeans", 3)].to_numpy()))]),
         "original_partition_diagnostics_on_zero_free.csv")

    # ============================================================ EXPERIMENT D
    log("Experiment D1: full-sample fit under each treatment, restricted to the zero-free IDs")
    D1 = {}                         # treatment -> Series (presented labels, all 5841)
    d1_rows, d1_sil = [], []
    for name, t in T.items():
        fit = kmeans(t["clr"], 3)
        lab = relabel(fit.labels_, t["prop"][:, agl])
        D1[name] = pd.Series(lab, index=sid)
        r = dict(experiment="D1_full_5841_fit", treatment=name, k=3,
                 cluster_sizes_full="|".join(map(str, np.bincount(lab)[1:])),
                 cluster_sizes_on_zero_free_ids="|".join(map(str, np.bincount(lab[zero_free], minlength=4)[1:])),
                 silhouette_clr_full_exact=float(silhouette_score(t["clr"], lab)))
        for pop, ids in (("zero_free", sid_zf), ("zero_containing", sid_zc), ("overall", sid)):
            a, ag, n = ari_ids(D1[name], orig, ids)
            r[f"n_{pop}"] = n
            r[f"ARI_{pop}"] = a
            r[f"matched_agreement_pct_{pop}"] = ag * 100
        d1_rows.append(r)
        for k in KS:
            f = kmeans(t["clr"], k)
            d1_sil.append(dict(treatment=name, k=k, silhouette_clr_full_exact=float(silhouette_score(t["clr"], f.labels_)),
                               sizes="|".join(map(str, sorted(np.bincount(f.labels_), reverse=True)))))
    d1 = pd.DataFrame(d1_rows)
    check("D1 reference treatment reproduces ARI=1 on all populations", np.allclose(d1.loc[d1.treatment == REF, ["ARI_zero_free", "ARI_zero_containing", "ARI_overall"]].to_numpy(), 1.0))
    check("D1: every ARI used identical ID sets (3747 / 2094 / 5841)",
          (d1.n_zero_free == 3747).all() and (d1.n_zero_containing == 2094).all() and (d1.n_overall == 5841).all())
    for _, r in d1.iterrows():
        sizes = list(map(int, r.cluster_sizes_full.split("|")))
        check(f"D1 {r.treatment}: cluster sizes sum to 5841", sum(sizes) == 5841)
    save(pd.DataFrame(d1_sil), "treatment_silhouette_by_k_full_sample.csv")

    # within-treatment seed stability for D1 (is the global optimum itself multi-modal?)
    log("  D1 within-treatment seed stability")
    d1s = []
    for name, t in T.items():
        ref = D1[name].to_numpy()
        for tag, seeds, ni in (("n_init20", STABILITY_SEEDS_N20, N_INIT), ("n_init1", STABILITY_SEEDS_N1, 1)):
            a_all, a_zf, inert = [], [], []
            for s in seeds:
                f = kmeans(t["clr"], 3, seed=s, n_init=ni)
                a_all.append(adjusted_rand_score(ref, f.labels_))
                a_zf.append(adjusted_rand_score(ref[zero_free], f.labels_[zero_free]))
                inert.append(f.inertia_)
            d1s.append(dict(treatment=name, setting=tag, n_fits=len(seeds), ari_all_min=min(a_all), ari_all_mean=np.mean(a_all),
                            ari_zero_free_min=min(a_zf), ari_zero_free_mean=np.mean(a_zf),
                            inertia_min=min(inert), inertia_max=max(inert)))
    save(pd.DataFrame(d1s), "treatment_d1_within_treatment_seed_stability.csv")

    log("Experiment D2: zero-free-only fit vs original restricted")
    d2_rows = []
    for k in (3,):
        a, ag, n = ari_ids(ZF[("kmeans", k)], orig, sid_zf)
        d2_rows.append(dict(experiment="D2_zero_free_only_fit", treatment="all GBM variants + mult (zero-free rows are untouched, so identical)",
                            k=k, cluster_sizes_full="|".join(map(str, np.bincount(ZF[('kmeans', k)].to_numpy())[1:])),
                            silhouette_clr_full_exact=float(silhouette_score(ILR_zf, ZF[("kmeans", k)].to_numpy())),
                            n_zero_free=n, ARI_zero_free=a, matched_agreement_pct_zero_free=ag * 100))
    # additive treatment alters zero-free rows -> own D2
    Xa = T["additive_half_count"]["clr"][zero_free]
    fa = kmeans(Xa, 3)
    la = pd.Series(relabel(fa.labels_, T["additive_half_count"]["prop"][zero_free][:, agl]), index=sid_zf)
    a, ag, n = ari_ids(la, orig, sid_zf)
    d2_rows.append(dict(experiment="D2_zero_free_only_fit", treatment="additive_half_count", k=3,
                        cluster_sizes_full="|".join(map(str, np.bincount(la.to_numpy())[1:])),
                        silhouette_clr_full_exact=float(silhouette_score(Xa, la.to_numpy())),
                        n_zero_free=n, ARI_zero_free=a, matched_agreement_pct_zero_free=ag * 100))
    d2 = pd.DataFrame(d2_rows)
    treat_cmp = pd.concat([d1, d2], ignore_index=True)
    save(treat_cmp, "treatment_subset_comparison.csv")

    # ARI comparisons table (adds D1 rows) + pairwise matrix on identical 3,747 IDs
    for _, r in d1.iterrows():
        for pop, ids in (("zero_free", sid_zf), ("zero_containing", sid_zc), ("overall", sid)):
            ari_rows.append(dict(experiment="D1", comparison="full_fit_treatment_vs_original", model_a=f"D1_{r.treatment}_k3",
                                 model_b="original_gbm_adj_k3", population=pop, n_ids=r[f"n_{pop}"], ARI=r[f"ARI_{pop}"],
                                 matched_agreement_pct=r[f"matched_agreement_pct_{pop}"]))
    ari_rows.append(dict(experiment="D2", comparison="zero_free_only_fit_vs_original_restricted", model_a="D2_zero_free_kmeans_k3",
                         model_b="original_gbm_adj_k3", population="zero_free", n_ids=3747,
                         ARI=d2.ARI_zero_free.iloc[0], matched_agreement_pct=d2.matched_agreement_pct_zero_free.iloc[0]))
    # pairwise matrix
    models = {f"ZF-{'KM' if a == 'kmeans' else 'Ward'}-k{k}": s for (a, k), s in ZF.items()}
    models["Original-k3 (restricted)"] = orig_zf
    for name in T:
        models[f"D1-{name}-k3"] = D1[name].loc[sid_zf]
    names = list(models)
    M = pd.DataFrame(np.nan, index=names, columns=names)
    for a_ in names:
        for b_ in names:
            M.loc[a_, b_] = ari_ids(models[a_], models[b_], sid_zf)[0]
    check("pairwise ARI matrix: diagonal == 1", np.allclose(np.diag(M.to_numpy()), 1))
    M.to_csv(OUT / "zero_free_pairwise_ari_matrix.csv")
    for i, a_ in enumerate(names):
        for b_ in names[i + 1:]:
            ari_rows.append(dict(experiment="pairwise", comparison="pairwise_on_zero_free_ids", model_a=a_, model_b=b_,
                                 population="zero_free", n_ids=3747, ARI=M.loc[a_, b_],
                                 matched_agreement_pct=ari_ids(models[a_], models[b_], sid_zf)[1] * 100))
    save(pd.DataFrame(ari_rows), "zero_free_ari_comparisons.csv")

    # ============================================================ EXPERIMENT E
    log("Experiment E: CLR coordinate distributions")
    erows, rep_rows = [], []
    for name, t in T.items():
        X = t["clr"]
        for j, b in enumerate(BAND_SHORT):
            groups = {
                "zero_free_school": X[zero_free, j],
                "zero_containing_school_all_components": X[~zero_free, j],
                "zero_containing_school_component_was_zero": X[~zero_free & zero_mask[:, j], j],
                "zero_containing_school_component_positive": X[~zero_free & ~zero_mask[:, j], j],
                "all_schools": X[:, j],
            }
            for g, v in groups.items():
                if v.size == 0:
                    continue
                row = dict(treatment=name, band=b, group=g, n=int(v.size), mean=v.mean(), sd=v.std(ddof=1) if v.size > 1 else np.nan,
                           min=v.min(), max=v.max())
                for q in QUANTS:
                    row[f"q{int(q * 100):02d}"] = float(np.quantile(v, q))
                erows.append(row)
            # repeated-value diagnostics for replaced components
            zc_vals_prop = t["prop"][zero_mask[:, j], j]
            if zc_vals_prop.size:
                vc = pd.Series(np.round(zc_vals_prop, 14)).value_counts()
                zf_vals = X[zero_free, j]
                rv = X[zero_mask[:, j], j]
                row = dict(treatment=name, band=b, n_replaced_components=int(zc_vals_prop.size),
                           n_distinct_replacement_proportions=int(len(vc)),
                           modal_replacement_proportion=float(vc.index[0]), modal_share_pct=float(vc.iloc[0] / zc_vals_prop.size * 100),
                           clr_sd_of_replaced=float(rv.std(ddof=1)), clr_min_replaced=float(rv.min()), clr_max_replaced=float(rv.max()),
                           zero_free_clr_min=float(zf_vals.min()), zero_free_clr_p01=float(np.quantile(zf_vals, .01)),
                           pct_replaced_below_zero_free_min=float((rv < zf_vals.min()).mean() * 100),
                           pct_replaced_below_zero_free_p01=float((rv < np.quantile(zf_vals, .01)).mean() * 100))
                if t["diag"] is not None and len(t["diag"]):
                    dd = t["diag"][t["diag"]["band"] == BANDS[j]]
                    row["pct_capped_by_adjust"] = float(dd["was_adjusted"].mean() * 100)
                    row["pct_uncapped_posterior_exceeds_column_min"] = float(dd["exceeds_column_min"].mean() * 100)
                rep_rows.append(row)
    save(pd.DataFrame(erows), "clr_coordinate_distributions.csv")
    save(pd.DataFrame(rep_rows), "clr_replacement_value_repetition.csv")

    # ============================================================ EXPERIMENT F
    log("Experiment F: Aitchison distances over sampled school pairs")
    rng = np.random.default_rng(SEED)

    def draw(pool_a: np.ndarray, pool_b: np.ndarray, n: int, same_pool: bool) -> np.ndarray:
        i = rng.choice(pool_a, n)
        j = rng.choice(pool_b, n)
        if same_pool:
            clash = i == j
            while clash.any():
                j[clash] = rng.choice(pool_b, clash.sum())
                clash = i == j
        return np.column_stack([i, j])

    strata = {
        "zero_free__zero_free": draw(zf_idx, zf_idx, N_PAIRS_PER_STRATUM, True),
        "zero_free__zero_containing": draw(zf_idx, zc_idx, N_PAIRS_PER_STRATUM, False),
        "zero_containing__zero_containing": draw(zc_idx, zc_idx, N_PAIRS_PER_STRATUM, True),
    }
    nzero = zero_mask.sum(axis=1)
    dist = {s: {} for s in strata}
    for s, pr in strata.items():
        assert (pr[:, 0] != pr[:, 1]).all()
        for name, t in T.items():
            dist[s][name] = np.linalg.norm(t["clr"][pr[:, 0]] - t["clr"][pr[:, 1]], axis=1)
    check("pair sample sizes", all(len(v) == N_PAIRS_PER_STRATUM for v in strata.values()),
          f"{N_PAIRS_PER_STRATUM} pairs x 3 strata = {3 * N_PAIRS_PER_STRATUM}")
    # structural check: zero-free/zero-free distances unchanged under GBM/mult treatments
    for name in ("gbm_unadjusted", "gbm_adj_f0.30", "gbm_adj_f0.95", "mult_half_count"):
        mx = np.abs(dist["zero_free__zero_free"][name] - dist["zero_free__zero_free"][REF]).max()
        check(f"zero-free/zero-free Aitchison distance unchanged under {name}", mx < 1e-10, f"max|diff|={mx:.2e}")

    def summarise(d0, d1, **meta):
        ch = d1 - d0
        ok = d0 > 1e-12
        rel = ch[ok] / d0[ok]
        row = dict(**meta, n_pairs=int(len(d0)), mean_dist_reference=d0.mean(), mean_dist_treatment=d1.mean(),
                   mean_change=ch.mean(), median_change=np.median(ch), mean_abs_change=np.abs(ch).mean(),
                   max_abs_change=np.abs(ch).max(),
                   mean_relative_change_pct=rel.mean() * 100, median_relative_change_pct=np.median(rel) * 100,
                   pct_pairs_abs_rel_change_gt_10=(np.abs(rel) > .10).mean() * 100,
                   pct_pairs_abs_rel_change_gt_25=(np.abs(rel) > .25).mean() * 100)
        for q in QUANTS:
            row[f"change_q{int(q * 100):02d}"] = float(np.quantile(ch, q))
        for q in (0.05, 0.50, 0.95):
            row[f"rel_change_q{int(q * 100):02d}_pct"] = float(np.quantile(rel, q) * 100)
        if np.std(d0) > 0 and np.std(d1) > 0:
            row["pearson_r"] = float(pearsonr(d0, d1)[0])
            row["spearman_rho"] = float(spearmanr(d0, d1)[0])
        else:
            row["pearson_r"] = row["spearman_rho"] = np.nan
        return row

    frows = []
    for name in T:
        if name == REF:
            continue
        for s, pr in strata.items():
            d0, d1_ = dist[s][REF], dist[s][name]
            frows.append(summarise(d0, d1_, reference=REF, treatment=name, stratum=s, pattern_family="all_pairs_in_stratum", pattern="all"))
            if s == "zero_free__zero_free":
                continue
            nz_pair = np.maximum(nzero[pr[:, 0]], nzero[pr[:, 1]])
            for lab, m in (("max_zero_components=1", nz_pair == 1), ("max_zero_components=2", nz_pair == 2),
                           ("max_zero_components>=3", nz_pair >= 3)):
                if m.sum() > 50:
                    frows.append(summarise(d0[m], d1_[m], reference=REF, treatment=name, stratum=s,
                                           pattern_family="zero_count_of_more_zero_school", pattern=lab))
            for j, b in enumerate(BAND_SHORT):
                m = zero_mask[pr[:, 0], j] | zero_mask[pr[:, 1], j]
                if m.sum() > 50:
                    frows.append(summarise(d0[m], d1_[m], reference=REF, treatment=name, stratum=s,
                                           pattern_family="pair_includes_school_with_zero_in_band", pattern=b))
    aitch = pd.DataFrame(frows)
    save(aitch, "aitchison_distance_comparisons.csv")
    np.savez_compressed(OUT / "aitchison_pair_sample_indices.npz", school_id=sid.to_numpy(),
                        **{k: v.astype(np.int32) for k, v in strata.items()})

    # ============================================================ EXPERIMENT G
    log("Experiment G: centroid movement (Hungarian matching on CLR Euclidean distance)")
    Xref = T[REF]["clr"]
    ref_lab = D1[REF].to_numpy()
    ref_cent = np.vstack([Xref[ref_lab == c].mean(0) for c in (1, 2, 3)])
    ref_rms = [float(np.sqrt(((Xref[ref_lab == c] - ref_cent[c - 1]) ** 2).sum(1).mean())) for c in (1, 2, 3)]
    inter = pdist(ref_cent)
    grows = []

    def match_rows(kind, treatment, lab_t, X_t, prop_t, ref_c, ref_labels, ref_X, ref_prop, ref_member_mask=None):
        cent_t = np.vstack([X_t[lab_t == c].mean(0) for c in (1, 2, 3)])
        cost = np.linalg.norm(ref_c[:, None, :] - cent_t[None, :, :], axis=2)
        r_i, c_i = linear_sum_assignment(cost)
        nn = cost.argmin(1)
        for rr, cc in zip(r_i, c_i):
            m_ref = ref_labels == (rr + 1)
            m_t = lab_t == (cc + 1)
            row = dict(comparison=kind, treatment=treatment, reference_cluster=int(rr + 1), matched_treatment_cluster=int(cc + 1),
                       displacement_clr_euclid=float(cost[rr, cc]),
                       matched_is_also_nearest_centroid=bool(nn[rr] == cc),
                       nearest_treatment_cluster_distance=float(cost[rr].min()),
                       displacement_relative_to_ref_rms_radius=float(cost[rr, cc] / ref_rms[rr]),
                       displacement_relative_to_min_intercentroid=float(cost[rr, cc] / inter.min()),
                       n_reference=int(m_ref.sum()), n_treatment=int(m_t.sum()))
            for j, b in enumerate(BAND_SHORT):
                row[f"clr_shift_{b}"] = float(cent_t[cc, j] - ref_c[rr, j])
            ga, gb = geo_center_from_clr(ref_c[rr]) * 100, geo_center_from_clr(cent_t[cc]) * 100
            for j, b in enumerate(BAND_SHORT):
                row[f"geo_ref_{b}_pct"] = float(ga[j])
                row[f"geo_trt_{b}_pct"] = float(gb[j])
            aa = ref_prop[m_ref].mean(0) * 100
            ab = prop_t[m_t].mean(0) * 100
            for j, b in enumerate(BAND_SHORT):
                row[f"arith_ref_{b}_pct"] = float(aa[j])
                row[f"arith_trt_{b}_pct"] = float(ab[j])
            grows.append(row)

    for name, t in T.items():
        if name == REF:
            continue
        match_rows("full_fit_vs_original_full_centroids", name, D1[name].to_numpy(), t["clr"], t["prop"],
                   ref_cent, ref_lab, Xref, T[REF]["prop"])
    # zero-free-only fit vs original clusters' centroids computed on zero-free members and on all members
    lab_zf3 = ZF[("kmeans", 3)].to_numpy()
    orig_zf_arr = orig_zf.to_numpy()
    ref_cent_zf = np.vstack([CLR_zf[orig_zf_arr == c].mean(0) for c in (1, 2, 3)])
    match_rows("zero_free_only_fit_vs_original_zero_free_members", "zero_free_kmeans_k3", lab_zf3, CLR_zf, P_zf,
               ref_cent_zf, orig_zf_arr, CLR_zf, P_zf)
    match_rows("zero_free_only_fit_vs_original_full_sample_centroids", "zero_free_kmeans_k3", lab_zf3, CLR_zf, P_zf,
               ref_cent, ref_lab, Xref, T[REF]["prop"])
    cen = pd.DataFrame(grows)
    cen["reference_cluster_rms_radius"] = cen["reference_cluster"].map(lambda c: ref_rms[c - 1])
    cen["reference_min_intercentroid_distance"] = float(inter.min())
    save(cen, "centroid_displacement.csv")
    key["ref_rms_radius"] = ref_rms
    key["ref_intercentroid"] = inter.tolist()

    # ============================================================ FIGURES
    log("figures")
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

    # 1 silhouette by k
    mdf = pd.DataFrame(metrics_rows)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for algo, ls in (("kmeans", "-o"), ("ward", "--s")):
        s = mdf[mdf.algorithm == algo]
        ax[0].plot(s.k, s.silhouette, ls, label=algo)
    ax[0].fill_between(nul_s.k, nul_s.null_mean, nul_s.null_p95, color="grey", alpha=.3, label="Gaussian ref. (mean-p95)")
    ax[0].set(xlabel="k", ylabel="silhouette (exact, ILR)", title="Zero-free silhouette by k"); ax[0].legend(fontsize=7)
    s = mdf[mdf.algorithm == "kmeans"]
    ax[1].plot(s.k, s.wss, "-o"); ax[1].set(xlabel="k", ylabel="WSS", title="Zero-free WSS (K-Means)")
    ax[2].plot(s.k, s.calinski_harabasz, "-o", label="CH"); ax[2].set(xlabel="k", ylabel="Calinski-Harabasz", title="CH and DB")
    a2 = ax[2].twinx(); a2.plot(s.k, s.davies_bouldin, "--s", color="C3"); a2.set_ylabel("Davies-Bouldin", color="C3")
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig1_zero_free_silhouette_by_k.png"); plt.close()

    # 2 profiles
    pdf = pd.DataFrame(profile_all)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for r_, kind in enumerate(("arith", "geo")):
        for c_, k in enumerate(KS):
            ax = axes[r_, c_]
            sub = pdf[(pdf.model == "zero_free_kmeans") & (pdf.k == k)].sort_values("cluster")
            x = np.arange(5); w = .8 / k
            for i, (_, row) in enumerate(sub.iterrows()):
                ax.bar(x + i * w - .4 + w / 2, [row[f"{kind}_{b}_pct"] for b in BAND_SHORT], w,
                       label=f"C{int(row.cluster)} (n={int(row.n)})", color=colors[i])
            ax.set_xticks(x); ax.set_xticklabels(BAND_SHORT)
            ax.set_title(f"{'Arithmetic mean' if kind == 'arith' else 'Geometric centre'} %, k={k}")
            ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig2_zero_free_cluster_profiles.png"); plt.close()

    # 3 ARI heatmap
    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(M.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if M.iloc[i, j] < .6 else "black")
    plt.colorbar(im, label="ARI"); ax.set_title("Pairwise ARI on the identical 3,747 zero-free school IDs")
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig3_zero_free_pairwise_ari_heatmap.png"); plt.close()

    # 4 CLR distributions (boxplots by band & zero status, one row per treatment) + density
    ed = pd.DataFrame(erows)
    fig, axes = plt.subplots(len(T), 5, figsize=(16, 2.6 * len(T)), sharex="col")
    for r_, name in enumerate(T):
        X = T[name]["clr"]
        for j, b in enumerate(BAND_SHORT):
            ax = axes[r_, j]
            data = [X[zero_free, j], X[~zero_free & ~zero_mask[:, j], j]]
            labs = ["zero-free", "ZC: comp>0"]
            if zero_mask[:, j].any():
                data.append(X[zero_mask[:, j], j]); labs.append("ZC: comp=0 (replaced)")
            ax.boxplot(data, orientation='horizontal', tick_labels=labs, whis=(1, 99), showfliers=False, widths=.6)
            if r_ == 0:
                ax.set_title(BAND_NAMES[j])
            if j == 0:
                ax.set_ylabel(name, fontsize=7)
            ax.tick_params(labelsize=6)
    fig.suptitle("CLR coordinates by band and zero status (whiskers = 1st-99th percentile)", y=1.0)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig4a_clr_boxplots_by_band_and_zero_status.png"); plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for j, b in enumerate(BAND_SHORT):
        for r_, (ttl, mask) in enumerate((("zero-free schools", zero_free), ("zero-containing schools", ~zero_free))):
            ax = axes[r_, j]
            allv = np.concatenate([T[n]["clr"][mask, j] for n in T])
            lo, hi = np.quantile(allv, [.001, .999])
            grid = np.linspace(lo, hi, 300)
            for i, name in enumerate(T):
                v = T[name]["clr"][mask, j]
                v = v[(v >= lo) & (v <= hi)]
                if np.std(v) > 0:
                    ax.plot(grid, gaussian_kde(v)(grid), color=colors[i], label=name, lw=1.2,
                            ls="-" if i == 0 else "--")
            ax.set_title(f"{BAND_NAMES[j]} - {ttl}", fontsize=8)
            if j == 0 and r_ == 0:
                ax.legend(fontsize=5.5)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig4b_clr_density_by_band.png"); plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for j, b in enumerate(BAND_SHORT):
        for r_, name in enumerate((REF, "gbm_unadjusted")):
            ax = axes[r_, j]
            X = T[name]["clr"][:, j]
            bins = np.linspace(np.quantile(X, .0005), X.max(), 70)
            ax.hist(X[zero_free], bins=bins, alpha=.6, label="zero-free", density=True)
            ax.hist(X[~zero_free & ~zero_mask[:, j]], bins=bins, alpha=.5, label="ZC comp>0", density=True)
            if zero_mask[:, j].any():
                ax.hist(X[zero_mask[:, j]], bins=bins, alpha=.6, label="ZC comp=0", density=True)
            ax.set_title(f"{BAND_NAMES[j]} | {name}", fontsize=8)
            if j == 0 and r_ == 0:
                ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig4c_clr_histograms_ref_vs_unadjusted.png"); plt.close()

    # 5 Aitchison distance distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for c_, s in enumerate(strata):
        ax = axes[0, c_]
        hi = np.quantile(np.concatenate(list(dist[s].values())), .995)
        bins = np.linspace(0, hi, 80)
        for i, name in enumerate(T):
            ax.hist(dist[s][name], bins=bins, histtype="step", density=True, color=colors[i], label=name)
        ax.set_title(s.replace("__", " / "), fontsize=9); ax.set_xlabel("Aitchison distance")
        if c_ == 0:
            ax.legend(fontsize=6)
        ax = axes[1, c_]
        rel = []
        labs = []
        for name in T:
            if name == REF:
                continue
            d0 = dist[s][REF]; ok = d0 > 1e-12
            rel.append((dist[s][name][ok] - d0[ok]) / d0[ok] * 100); labs.append(name)
        ax.boxplot(rel, tick_labels=labs, whis=(1, 99), showfliers=False)
        ax.axhline(0, color="k", lw=.6); ax.set_ylabel("relative change vs original (%)")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig5_pairwise_aitchison_distance_distributions.png"); plt.close()

    # 6 centroid displacement
    fc = cen[cen.comparison == "full_fit_vs_original_full_centroids"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    names_t = fc.treatment.unique()
    w = .8 / 3
    for c in (1, 2, 3):
        sub = fc[fc.reference_cluster == c]
        ax[0].bar(np.arange(len(names_t)) + (c - 2) * w, [sub[sub.treatment == n].displacement_clr_euclid.iloc[0] for n in names_t], w, label=f"orig C{c}")
    ax[0].axhline(inter.min(), color="k", ls="--", lw=.8, label="min inter-centroid dist (orig)")
    ax[0].set_xticks(range(len(names_t))); ax[0].set_xticklabels(names_t, rotation=25, ha="right", fontsize=7)
    ax[0].set_ylabel("Aitchison displacement of matched centroid"); ax[0].set_title("Full-sample fit: centroid displacement vs original")
    ax[0].legend(fontsize=7)
    zz = cen[cen.comparison.str.startswith("zero_free_only")]
    lbls, vals = [], []
    for comp, g in zz.groupby("comparison"):
        for _, r in g.iterrows():
            lbls.append(f"{'ZF-members' if 'members' in comp else 'full-sample'} ref C{int(r.reference_cluster)}")
            vals.append(r.displacement_clr_euclid)
    ax[1].bar(range(len(vals)), vals, color=["#4C72B0"] * 3 + ["#DD8452"] * 3)
    ax[1].axhline(inter.min(), color="k", ls="--", lw=.8)
    ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(lbls, rotation=40, ha="right", fontsize=7)
    ax[1].set_title("Zero-free-only K-Means (k=3) vs original centroids"); ax[1].set_ylabel("Aitchison displacement")
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig6_centroid_displacement.png"); plt.close()

    # 7 original vs zero-free assignments
    xt = pd.DataFrame(xtab_rows)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, k in zip(axes, KS):
        s = xt[(xt.algorithm == "kmeans") & (xt.k == k)].pivot(index="original_cluster", columns="zero_free_cluster", values="row_pct")
        n_ = xt[(xt.algorithm == "kmeans") & (xt.k == k)].pivot(index="original_cluster", columns="zero_free_cluster", values="n")
        ax.imshow(s.to_numpy(), vmin=0, vmax=100, cmap="Blues")
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                ax.text(j, i, f"{s.iloc[i, j]:.0f}%\n(n={int(n_.iloc[i, j])})", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(k)); ax.set_xticklabels([f"ZF{c}" for c in s.columns]); ax.set_yticks(range(3)); ax.set_yticklabels([f"Orig {c}" for c in s.index])
        ax.set_title(f"Zero-free K-Means k={k}\nARI={ari_ids(ZF[('kmeans', k)], orig, sid_zf)[0]:.3f}", fontsize=9)
    plt.suptitle("Original (GBM, restricted to 3,747 zero-free IDs) vs zero-free-only K-Means: row %", y=1.02)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig7_original_vs_zero_free_assignments.png"); plt.close()

    # ============================================================ finalise
    save(pd.DataFrame(checks), "validation_checks.csv")
    key.update(dict(
        n_checks=len(checks), n_zero_free=int(zero_free.sum()),
        zero_free_metrics=pd.DataFrame(metrics_rows).to_dict("records"),
    ))
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    manifest = dict(
        experiment="04_zero_free_geometry", generated_utc=pd.Timestamp.now('UTC').isoformat(), runtime_seconds=round(time.time() - t0, 1),
        repository_commit=commit,
        dataset=dict(path=str(DATA_PATH.relative_to(ROOT)), sha256=hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
                     rows=int(len(df)), eligible_min_n=MIN_N, eligible_schools=int(len(schools)),
                     zero_free=int(zero_free.sum()), zero_containing=int((~zero_free).sum())),
        original_assignments=str(ORIGINAL_ASSIGNMENTS.relative_to(ROOT)),
        project_code_imported=dict(module="scripts/crla_clustering_revised_v2.py",
                                   functions=["prepare_analysis_data", "bayesian_multiplicative_zero_replacement", "clr_transform", "relabel_by_at_grade", "within_cluster_sum_squares", "matched_agreement"]),
        kmeans=dict(init="k-means++", n_init=N_INIT, max_iter=MAX_ITER, algorithm="lloyd", seed=SEED),
        ilr_basis="scipy.linalg.helmert(5, full=False) (4x5, orthonormal, rows orthogonal to 1)",
        treatments={k: v for k, v in TREATMENTS.items()}, reference_treatment=REF,
        note_experiment2="No Experiment 2 outputs exist in the repository; the project's own adjust=True/False GBM runs are the only pre-existing treatments. The remaining four are supplementary and implemented in this script.",
        aitchison_pairs=dict(per_stratum=N_PAIRS_PER_STRATUM, strata=list(strata), total=3 * N_PAIRS_PER_STRATUM, seed=SEED),
        stability=dict(seeds_n_init20=STABILITY_SEEDS_N20, seeds_n_init1=STABILITY_SEEDS_N1, resample_repeats=RESAMPLE_REPEATS,
                       resample_fraction=RESAMPLE_FRACTION, gaussian_reference_reps=NULL_REPS),
        validation=dict(n_checks=len(checks), all_passed=all(c["passed"] for c in checks)),
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        outputs=sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()),
    )
    (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (OUT / "key_results.json").write_text(json.dumps(key, indent=2, default=str))
    log(f"done in {time.time() - t0:.0f}s; {len(checks)} validation checks passed")


if __name__ == "__main__":
    main()