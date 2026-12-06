#!/usr/bin/env python3
"""Experiment 6 -- school-size, sample-threshold and division-level sensitivity.

Project : A Cluster-Based Analysis of School-Level Literacy Proficiency Patterns Across
          Selected Philippine Regions Using DepEd CRLA 2025-2026 Data
Run     : python run_experiment_06.py [--repo-root PATH] [--out-dir PATH] [--quick] [--force]

What this script does (Experiments A-G of the brief)
  A  school-size profile                       E  alternative n-threshold re-clustering
  B  school-size x cluster association         F  division-level concentration
  C  school-size vs zero prevalence            G  leave-one-division-out sensitivity
  D  threshold cost-weight (alpha) sensitivity

Design rules
  * Imports the project's own preprocessing (GBM zero replacement, closure, CLR) from
    scripts/crla_clustering_revised_v2.py, so nothing is re-implemented or altered.
  * Never writes outside the output directory. Never commits, pushes or edits sources.
  * Three kinds of sensitivity are kept apart and labelled in every output:
      (1) sample-selection sensitivity  -> which schools are eligible
      (2) zero-prior sensitivity        -> the pooled GBM prior is rebuilt from a different reference
      (3) clustering sensitivity        -> K-Means refit on a fixed or rebuilt matrix
    Wherever a refit is reported twice, "rebuilt_prior" = (1)+(2)+(3) and
    "fixed_prior" = (1)+(3) only. Their gap isolates (2).
  * Experiment D measures sensitivity to the cost-function weights, NOT clustering stability.
  * n = 12 is a marginal-efficiency heuristic, not a proven stability threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

EXPERIMENT = "06_size_division"
MASTER_SEED = 20261206
SHORT = ["LE", "HE", "D", "T", "AGL"]
SIZE_LABELS = ["<12", "12-19", "20-49", "50-99", "100+"]
SIZE_BINS = [0, 11, 19, 49, 99, np.inf]  # integer n; right-closed bins
PRIMARY_SIZE_LABELS = SIZE_LABELS[1:]
THRESHOLDS_E = [12, 15, 20, 25, 30]
ALPHAS = [0.25, 0.50, 0.75]
EXPECTED = dict(total=6121, primary=5841, n20=5407, small=434, excluded=280, divisions=44,
                any_zero=2094, zero_free=3747, zero_components=2789,
                cluster_sizes=[991, 3580, 1270],
                full_band_zero={"LE": 203, "HE": 1458, "D": 603, "T": 145, "AGL": 971})

REQUIRED_CSVS = [
    "school_size_summary.csv", "size_cluster_cross_tabs.csv", "size_zero_summary.csv",
    "school_size_zero_patterns.csv", "small_school_12_19_summary.csv",
    "threshold_cost_sensitivity.csv", "threshold_cluster_sensitivity.csv",
    "division_cluster_cross_tabs.csv", "division_zero_summary.csv",
    "division_zero_pattern_summary.csv", "leave_one_division_out_results.csv",
    "division_stability_summary.csv",
]

M = None  # project module (loaded in main)
CFG = None  # frozen primary-model settings read from the project module


# =============================================================================
# 0. Setup helpers
# =============================================================================
def find_repo_root(explicit: str | None) -> Path:
    cands = [Path(explicit)] if explicit else []
    here = Path(__file__).resolve().parent
    cands += [here, *here.parents, Path.cwd(), *Path.cwd().parents]
    for p in cands:
        if (p / "scripts" / "crla_clustering_revised_v2.py").exists() and (p / "data" / "CRLA_2025_2026.csv").exists():
            return p.resolve()
    raise SystemExit("Could not locate the repository root (needs scripts/crla_clustering_revised_v2.py "
                     "and data/CRLA_2025_2026.csv). Pass --repo-root.")


def load_project_module(root: Path):
    path = root / "scripts" / "crla_clustering_revised_v2.py"
    spec = importlib.util.spec_from_file_location("crla_main", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["crla_main"] = mod  # required: the module defines dataclasses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"git unavailable: {exc}"


def save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"  wrote {path.name} ({len(df)} rows)")


def fig_save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  wrote figures/{path.name}")


def pfmt(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def fmt(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}%" if pct else f"{x:.{d}f}"


# =============================================================================
# 1. Statistics helpers
# =============================================================================
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def odds_ratio(a, b, c, d):
    """2x2 [[a,b],[c,d]] odds ratio with Haldane-Anscombe 0.5 correction when any cell is 0, Woolf CI."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    orr = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)


def contingency_stats(tab: pd.DataFrame, mc_reps: int, rng: np.random.Generator) -> dict:
    """Chi-square, Cramer's V (plain + Bergsma bias-corrected), sparsity diagnostics and a
    Monte-Carlo permutation p-value (valid when expected counts are small)."""
    obs = tab.to_numpy(float)
    R, C = obs.shape
    N = obs.sum()
    exp = obs.sum(1, keepdims=True) @ obs.sum(0, keepdims=True) / N
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    dof = (R - 1) * (C - 1)
    k = min(R - 1, C - 1)
    v = float(np.sqrt(chi2 / (N * k))) if k > 0 else np.nan
    phi2 = max(0.0, chi2 / N - dof / (N - 1))
    rc, cc = R - (R - 1) ** 2 / (N - 1), C - (C - 1) ** 2 / (N - 1)
    vbc = float(np.sqrt(phi2 / min(rc - 1, cc - 1))) if min(rc, cc) > 1 else np.nan
    # Monte-Carlo permutation test: shuffle the column labels against fixed row labels
    ri, ci = np.divmod(np.repeat(np.arange(R * C), obs.astype(int).ravel()), C)
    cnt = 0
    for _ in range(mc_reps):
        perm = rng.permutation(ci)
        t = np.bincount(ri * C + perm, minlength=R * C).reshape(R, C)
        if ((t - exp) ** 2 / exp).sum() >= chi2 - 1e-9:
            cnt += 1
    p_mc = (1 + cnt) / (mc_reps + 1)
    frac5, frac1 = float((exp < 5).mean()), float((exp < 1).mean())
    return dict(rows=R, cols=C, N=int(N), chi2=chi2, dof=dof, p_asymptotic=float(stats.chi2.sf(chi2, dof)),
                cramers_v=v, cramers_v_bias_corrected=vbc, min_expected=float(exp.min()),
                pct_cells_expected_lt5=100 * frac5, pct_cells_expected_lt1=100 * frac1,
                p_monte_carlo=p_mc, mc_reps=mc_reps,
                asymptotic_ok_cochran=bool(exp.min() >= 1 and frac5 <= 0.20))


def residual_table(tab: pd.DataFrame, row_name: str, col_name: str) -> pd.DataFrame:
    obs = tab.to_numpy(float)
    N = obs.sum()
    r, c = obs.sum(1, keepdims=True), obs.sum(0, keepdims=True)
    exp = r @ c / N
    std = (obs - exp) / np.sqrt(exp)
    adj = (obs - exp) / np.sqrt(exp * (1 - r / N) * (1 - c / N))
    out = []
    for i, rl in enumerate(tab.index):
        for j, cl in enumerate(tab.columns):
            out.append({row_name: rl, col_name: cl, "count": int(obs[i, j]), "expected": exp[i, j],
                        "row_total": int(r[i, 0]), "col_total": int(c[0, j]),
                        "row_pct": 100 * obs[i, j] / r[i, 0], "col_pct": 100 * obs[i, j] / c[0, j],
                        "std_resid": std[i, j], "adj_std_resid": adj[i, j]})
    return pd.DataFrame(out)


def logit_fit(X: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Plain Newton/IRLS logistic regression (no extra dependency)."""
    beta = np.zeros(X.shape[1])
    for _ in range(200):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-10 * np.eye(len(beta)), X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    mu = np.clip(1 / (1 + np.exp(-(X @ beta))), 1e-12, 1 - 1e-12)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = float((y * np.log(mu) + (1 - y) * np.log(1 - mu)).sum())
    p0 = y.mean()
    ll0 = float((y * np.log(p0) + (1 - y) * np.log(1 - p0)).sum())
    rows = []
    for nm, b, s in zip(names, beta, se):
        z = b / s
        rows.append(dict(term=nm, coef=b, se=s, z=z, p_value=2 * stats.norm.sf(abs(z)),
                         odds_ratio=np.exp(b), or_ci_low=np.exp(b - 1.96 * s), or_ci_high=np.exp(b + 1.96 * s),
                         n_obs=len(y), n_events=int(y.sum()), log_lik=ll, mcfadden_r2=1 - ll / ll0))
    return pd.DataFrame(rows)


def p_any_zero_null(n: np.ndarray, p: np.ndarray) -> np.ndarray:
    """P(at least one of five bands has count 0) for a school with n test takers whose learners fall
    independently into bands with the SAME pooled probabilities p (homogeneous-school null).
    Inclusion-exclusion. A benchmark only: real schools are heterogeneous."""
    n = np.asarray(n, float)
    tot = np.zeros_like(n)
    for r in range(6):
        for S in combinations(range(5), r):
            tot += (-1) ** r * np.clip(1 - p[list(S)].sum(), 0, 1) ** n
    return np.clip(1 - tot, 0, 1)


# =============================================================================
# 2. Model helpers (wrap the project's own functions)
# =============================================================================
def kmeans_labels(X: np.ndarray, seed: int | None = None) -> np.ndarray:
    return KMeans(n_clusters=3, init="k-means++", n_init=CFG.n_init, max_iter=CFG.max_iter,
                  random_state=CFG.seed if seed is None else seed, algorithm="lloyd").fit(X).labels_


def run_model(df: pd.DataFrame, min_n: int, seed: int | None = None) -> SimpleNamespace:
    """Full primary pipeline on df filtered to n>=min_n: leave-one-school-out GBM prior built from
    THIS eligible set -> closure -> CLR -> K-Means(k=3). Labels 1..3 ordered by mean AGL share."""
    a = M.prepare_analysis_data(df, min_n, CFG.frac, CFG.adjust)
    lab, _ = M.relabel_by_at_grade(kmeans_labels(a.X_clr, seed), a.X_raw[:, 4])
    d = a.gbm_diagnostics
    return SimpleNamespace(
        ids=a.schools["school_id"].astype(str).to_numpy(), n=a.schools["n_test_takers"].to_numpy(),
        division=a.schools["division"].to_numpy(), counts=a.count_matrix, X_raw=a.X_raw, X_clr=a.X_clr,
        diag=d, labels=lab, n_zero_components=int(len(d)),
        cap_hit_rate=float(d["was_adjusted"].mean()) if len(d) else np.nan,
        mean_prior_s=float(d["prior_strength_s"].mean()) if len(d) else np.nan)


def fixed_refit(ref: SimpleNamespace, keep: np.ndarray, seed: int | None = None) -> np.ndarray:
    """Clustering-only refit on the ORIGINAL preprocessing matrix (prior NOT rebuilt)."""
    lab, _ = M.relabel_by_at_grade(kmeans_labels(ref.X_clr[keep], seed), ref.X_raw[keep, 4])
    return lab


def centers(X_clr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.vstack([X_clr[labels == c].mean(0) for c in (1, 2, 3)])


def softmax_closed(c: np.ndarray) -> np.ndarray:
    e = np.exp(c)
    return e / e.sum(1, keepdims=True)


def align_centers(new_c: np.ndarray, ref_c: np.ndarray):
    """Match new clusters to reference clusters by minimum total CLR (=Aitchison) distance."""
    dist = cdist(ref_c, new_c)
    r, c = linear_sum_assignment(dist)
    shift = dist[r, c]  # per reference cluster
    return shift, bool((c != np.arange(3)).any())


def compare(ref_lab: pd.Series, ids: np.ndarray, lab: np.ndarray) -> dict:
    a = ref_lab.loc[ids].to_numpy()
    return dict(ari=float(adjusted_rand_score(a, lab)), matched_agreement=float(M.matched_agreement(a, lab)),
                n_shared=int(len(ids)))


def prior_documentation(counts: np.ndarray) -> dict:
    pooled = counts.sum(0)
    props = counts / counts.sum(1, keepdims=True)
    colmin = [float(props[counts[:, j] > 0, j].min()) for j in range(5)]
    t = pooled / pooled.sum()
    s = float(1 / np.exp(np.log(t).mean()))
    d = {"reference_n_schools": int(len(counts)), "reference_total_learners": int(pooled.sum()),
         "pooled_prior_geometric_mean": float(np.exp(np.log(t).mean())), "pooled_prior_strength_s": s}
    for j, b in enumerate(SHORT):
        d[f"pooled_count_{b}"] = int(pooled[j])
        d[f"pooled_share_{b}_pct"] = float(100 * t[j])
        d[f"column_min_positive_prop_{b}"] = colmin[j]
        d[f"cap_value_{b}"] = CFG.frac * colmin[j]
    return d


# =============================================================================
# 3. Main
# =============================================================================
def main() -> int:
    global M, CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root")
    ap.add_argument("--out-dir")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 divisions, few controls, few MC reps")
    ap.add_argument("--random-controls", type=int, default=10, help="random same-size removals per division")
    ap.add_argument("--mc-reps", type=int, default=2000)
    ap.add_argument("--force", action="store_true", help="overwrite this experiment's own previous outputs")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(MASTER_SEED)

    root = find_repo_root(args.repo_root)
    out = Path(args.out_dir).resolve() if args.out_dir else root / "outputs" / "robustness_investigation" / EXPERIMENT
    figd = out / "figures"
    if any((out / f).exists() for f in REQUIRED_CSVS) and not args.force:
        raise SystemExit(f"{out} already holds Experiment 6 outputs. Use --force to overwrite them "
                         "(only this experiment's own files are touched).")
    out.mkdir(parents=True, exist_ok=True)
    figd.mkdir(exist_ok=True)
    mc_reps = 200 if args.quick else args.mc_reps
    n_controls = 2 if args.quick else args.random_controls

    print(f"Repo root : {root}\nOutput dir: {out}")
    git_before = git(root, "status", "--porcelain")
    if git_before:
        print("NOTE: git working tree has local changes (left untouched):\n" + git_before)

    M = load_project_module(root)
    CFG = SimpleNamespace(n_init=M.N_INIT, max_iter=M.MAX_ITER, seed=M.RANDOM_STATE,
                          frac=M.BAYESIAN_REPLACEMENT_FRAC, adjust=M.BAYESIAN_REPLACEMENT_ADJUST,
                          min_n=M.MIN_SCHOOL_SIZE)
    assert (CFG.n_init, CFG.max_iter, CFG.seed, CFG.frac, CFG.adjust, CFG.min_n) == (20, 300, 42, 0.65, True, 12), \
        "Project module settings differ from the documented primary configuration."

    # ------------------------------------------------------------------ data
    data_path = root / "data" / "CRLA_2025_2026.csv"
    df = pd.read_csv(data_path)
    tot_cols = M.SCHOOL_TOTAL_COLUMNS
    df["school_id"] = df["school_id"].astype(str)
    counts_all = M.validate_schoolwide_count_matrix(df)[tot_cols].to_numpy()
    Z = counts_all == 0

    sch = df[["school_id", "region", "division", "language", "n_test_takers"]].copy()
    sch = sch.rename(columns={"n_test_takers": "n"})
    sch["size_cat"] = pd.Categorical(pd.cut(sch["n"], SIZE_BINS, labels=SIZE_LABELS), categories=SIZE_LABELS, ordered=True)
    for j, b in enumerate(SHORT):
        sch[f"z_{b}"] = Z[:, j]
    sch["n_zero"] = Z.sum(1)
    sch["any_zero"] = sch["n_zero"] > 0
    sch["pattern"] = ["+".join(SHORT[j] for j in np.flatnonzero(r)) or "none" for r in Z]
    sch = sch.set_index("school_id", drop=False)
    sch["primary"] = sch["n"] >= CFG.min_n

    # ------------------------------------------- reference model + saved labels
    ref = run_model(df, CFG.min_n)
    ref_lab = pd.Series(ref.labels, index=ref.ids, name="cluster")
    saved_path, saved_col = None, None
    for rel, col in [("outputs/robustness_investigation/04_baseline_comparison/intermediate/school_assignments_all_models.csv", "saved_primary_k3"),
                     ("outputs/robustness_investigation/03_zero_replacement/school_assignments_all_treatments.csv", "cluster_presented_original")]:
        if (root / rel).exists():
            saved_path, saved_col = root / rel, col
            break
    saved_match = None
    if saved_path is not None:
        sv = pd.read_csv(saved_path, usecols=["school_id", saved_col]).astype({"school_id": str}).set_index("school_id")[saved_col]
        saved_match = bool(len(sv) == len(ref_lab) and (sv.reindex(ref_lab.index).to_numpy() == ref_lab.to_numpy()).all())
        original_lab = sv.rename("cluster")  # ORIGINAL assignments, matched by school_id
    else:
        print("WARNING: no saved original assignment file found; using the reproduced reference labels.")
        original_lab = ref_lab
    sch["cluster"] = original_lab.reindex(sch.index)
    prim = sch[sch["primary"]].copy()
    prim["cluster"] = prim["cluster"].astype(int)
    ref_pos = pd.Series(np.arange(len(ref.ids)), index=ref.ids)

    checks = []

    def check(name, expected, observed, ok=None):
        ok = (expected == observed) if ok is None else ok
        checks.append(dict(check=name, expected=str(expected), observed=str(observed), passed=bool(ok)))

    # ============================================================== EXPERIMENT A
    print("\n[A] school-size profile")
    zero_cols = [f"z_{b}" for b in SHORT]
    pooled_p = counts_all.sum(0) / counts_all.sum()  # null composition (all 6121 schools)
    sch["null_p_any_zero"] = p_any_zero_null(sch["n"].to_numpy(), pooled_p)

    def zero_block(g: pd.DataFrame, prefix="") -> dict:
        d = {f"{prefix}n_any_zero": int(g["any_zero"].sum()),
             f"{prefix}pct_any_zero": 100 * g["any_zero"].mean() if len(g) else np.nan,
             f"{prefix}mean_zero_components": g["n_zero"].mean() if len(g) else np.nan}
        lo, hi = wilson(int(g["any_zero"].sum()), len(g))
        d[f"{prefix}any_zero_ci_low"], d[f"{prefix}any_zero_ci_high"] = lo, hi
        for b in SHORT:
            d[f"{prefix}n_zero_{b}"] = int(g[f"z_{b}"].sum())
            d[f"{prefix}pct_zero_{b}"] = 100 * g[f"z_{b}"].mean() if len(g) else np.nan
        return d

    rows = []
    groups = [(c, sch[sch["size_cat"] == c]) for c in SIZE_LABELS] + [("ALL_6121", sch), ("PRIMARY_n>=12", sch[sch["primary"]])]
    for lab_, g in groups:
        r = {"size_category": lab_, "n_schools": len(g), "pct_of_original_6121": 100 * len(g) / len(sch),
             "denominator_for_pct_of_original": len(sch), "mean_n": g["n"].mean(), "median_n": g["n"].median(),
             "min_n": g["n"].min(), "max_n": g["n"].max(), "denominator_for_zero_pcts": len(g)}
        r.update(zero_block(g))
        asg = g["cluster"].dropna()
        r["n_with_cluster_assignment"] = len(asg)
        for c in (1, 2, 3):
            r[f"cluster{c}_n"] = int((asg == c).sum())
            r[f"cluster{c}_pct_of_assigned"] = 100 * (asg == c).mean() if len(asg) else np.nan
        rows.append(r)
    size_summary = pd.DataFrame(rows)
    save(size_summary, out / "school_size_summary.csv")

    # joint zero patterns by size
    pat_rows = []
    for lab_, g in groups:
        vc = g["pattern"].value_counts()
        for pat, c in vc.items():
            pat_rows.append({"size_category": lab_, "pattern": pat, "n_zero_bands": 0 if pat == "none" else pat.count("+") + 1,
                             "count": int(c), "denominator": len(g), "pct_of_category": 100 * c / len(g)})
    size_patterns = pd.DataFrame(pat_rows).sort_values(["size_category", "count"], ascending=[True, False])
    save(size_patterns, out / "school_size_zero_patterns.csv")

    # ============================================================== EXPERIMENT C (zero summary)
    print("[C] size vs zero prevalence")
    sz_rows = []
    sch["n_decile"] = pd.qcut(sch["n"], 10, duplicates="drop").astype(str)
    for grouping, col, levels in [("size_category", "size_cat", SIZE_LABELS),
                                  ("n_decile", "n_decile", list(pd.qcut(sch["n"], 10, duplicates="drop").cat.categories.astype(str)))]:
        for lv in levels:
            g = sch[sch[col].astype(str) == lv]
            if not len(g):
                continue
            r = {"grouping": grouping, "group": lv, "n_schools": len(g), "mean_n": g["n"].mean()}
            r.update(zero_block(g))
            for k in range(0, 5):
                r[f"n_with_{k}_zero_components"] = int((g["n_zero"] == k).sum())
                r[f"pct_with_{k}_zero_components"] = 100 * (g["n_zero"] == k).mean()
            r["null_expected_pct_any_zero_homogeneous_multinomial"] = 100 * g["null_p_any_zero"].mean()
            sz_rows.append(r)
    size_zero = pd.DataFrame(sz_rows)
    save(size_zero, out / "size_zero_summary.csv")

    # logistic regressions (exploratory)
    lg = []
    for sample, g in [("all_6121", sch), ("primary_n>=12", sch[sch["primary"]])]:
        X = np.column_stack([np.ones(len(g)), np.log2(g["n"].to_numpy())])
        res = logit_fit(X, g["any_zero"].to_numpy(float), ["intercept", "log2(n_test_takers)"])
        res.insert(0, "model", "M1: any_zero ~ log2(n)")
        res.insert(0, "sample", sample)
        lg.append(res)
    g = sch[sch["primary"]]
    dummies = pd.get_dummies(g["region"], drop_first=True).astype(float)
    X = np.column_stack([np.ones(len(g)), np.log2(g["n"].to_numpy()), dummies.to_numpy()])
    res = logit_fit(X, g["any_zero"].to_numpy(float), ["intercept", "log2(n_test_takers)"] + [f"region[{c}]" for c in dummies.columns])
    res.insert(0, "model", "M2: any_zero ~ log2(n) + region")
    res.insert(0, "sample", "primary_n>=12")
    lg.append(res)
    logit_df = pd.concat(lg, ignore_index=True)
    rho_n, p_rho = stats.spearmanr(sch["n"], sch["n_zero"])
    logit_df["note"] = ("Exploratory, association only. Zero counts fall mechanically with n (a school with fewer learners than "
                        "bands must have a zero), so a negative size coefficient is expected even with no reporting effect; see "
                        "null_expected_pct_any_zero_homogeneous_multinomial in size_zero_summary.csv. Schools nested in "
                        "divisions/regions are not independent; p-values are descriptive.")
    save(logit_df, out / "size_zero_logistic.csv")

    # ============================================================== small-school 12-19 group
    print("[A] dedicated 12-19 group")
    small = prim[prim["size_cat"] == "12-19"]
    comp = prim[prim["size_cat"] != "12-19"]  # = n>=20 schools in primary sample
    sm_rows = []

    def add(section, stratum, measure, a, na, b, nb, p=None, orr=None, ci=None, note=""):
        sm_rows.append(dict(section=section, stratum=stratum, measure=measure, small_12_19=a, comparison_n_ge_20=b,
                            difference=(a - b) if a is not None and b is not None else np.nan,
                            odds_ratio=orr, or_ci_low=ci[0] if ci else np.nan, or_ci_high=ci[1] if ci else np.nan,
                            p_value=p, denominator_small=na, denominator_comparison=nb, note=note))

    def prop_row(section, stratum, measure, ks, ns, kc, nc, note=""):
        orr, lo, hi = odds_ratio(ks, ns - ks, kc, nc - kc)
        p = stats.fisher_exact([[ks, ns - ks], [kc, nc - kc]])[1]
        add(section, stratum, measure, 100 * ks / ns if ns else np.nan, ns, 100 * kc / nc if nc else np.nan, nc, p, orr, (lo, hi),
            note or "values are % of the stated denominator; Fisher exact p (two-sided)")

    prop_row("zero_prevalence", "all", "any_zero", int(small["any_zero"].sum()), len(small), int(comp["any_zero"].sum()), len(comp))
    for b in SHORT:
        prop_row("zero_prevalence", "all", f"zero_{b}", int(small[f"z_{b}"].sum()), len(small), int(comp[f"z_{b}"].sum()), len(comp),
                 "band-level tests are exploratory; 5 tests, no multiplicity correction")
    mw = stats.mannwhitneyu(small["n_zero"], comp["n_zero"], alternative="two-sided")
    add("zero_prevalence", "all", "mean_zero_components", small["n_zero"].mean(), len(small), comp["n_zero"].mean(), len(comp),
        mw.pvalue, note="Mann-Whitney U p")
    for pat in ["HE", "AGL", "HE+AGL", "D", "LE"]:
        prop_row("zero_pattern", "all", f"pattern_{pat}", int((small["pattern"] == pat).sum()), len(small),
                 int((comp["pattern"] == pat).sum()), len(comp))
    t_all = pd.crosstab(prim["size_cat"].astype(str).eq("12-19").map({True: "12-19", False: "20+"}), prim["cluster"])
    cs_all = contingency_stats(t_all, mc_reps, rng)
    for c in (1, 2, 3):
        prop_row("cluster_share", "all primary", f"cluster_{c}", int((small["cluster"] == c).sum()), len(small),
                 int((comp["cluster"] == c).sum()), len(comp), "share of that group's primary-sample schools")
    add("cluster_share", "all primary", "chi2_2x3_cramers_v", cs_all["cramers_v"], len(small), np.nan, len(comp), cs_all["p_asymptotic"],
        note=f"chi2={cs_all['chi2']:.2f}, dof={cs_all['dof']}, min expected={cs_all['min_expected']:.1f}")
    for stratum, mask_s, mask_c in [("zero-free", ~small["any_zero"], ~comp["any_zero"]), ("zero-containing", small["any_zero"], comp["any_zero"])]:
        s_, c_ = small[mask_s], comp[mask_c]
        for c in (1, 2, 3):
            prop_row("cluster_share_by_zero_stratum", stratum, f"cluster_{c}", int((s_["cluster"] == c).sum()), len(s_),
                     int((c_["cluster"] == c).sum()), len(c_),
                     "stratified so zero status does not drive the comparison; % of that stratum's group")
    small_summary = pd.DataFrame(sm_rows)
    save(small_summary, out / "small_school_12_19_summary.csv")

    # ============================================================== EXPERIMENT B
    print("[B] size x cluster")
    tab_sc = pd.crosstab(prim["size_cat"].astype(str), prim["cluster"]).reindex(PRIMARY_SIZE_LABELS)
    tab_sc.columns = [int(c) for c in tab_sc.columns]
    size_cluster_long = residual_table(tab_sc, "size_group", "cluster")
    size_cluster_long["denominator_row_pct"] = size_cluster_long["row_total"]
    size_cluster_long["denominator_col_pct"] = size_cluster_long["col_total"]
    save(size_cluster_long, out / "size_cluster_cross_tabs.csv")
    assoc_size = [dict(table="size_group(4) x cluster(3)", **contingency_stats(tab_sc, mc_reps, rng))]
    assoc_size.append(dict(table="12-19 vs 20+ x cluster(3)", **cs_all))
    save(pd.DataFrame(assoc_size), out / "size_association_stats.csv")

    # ============================================================== EXPERIMENT D
    print("[D] threshold cost sensitivity")
    nmax = int(df["n_test_takers"].max())
    thr = np.arange(1, nmax + 1)
    srt = np.sort(df["n_test_takers"].to_numpy())
    excl = np.searchsorted(srt, thr, side="left")  # schools with n < threshold
    I = 1.0 / thr
    E = excl / len(df)
    I_min, I_max, E_min, E_max = I.min(), I.max(), E.min(), E.max()
    I_norm = (I - I_min) / (I_max - I_min)
    E_norm = (E - E_min) / (E_max - E_min)
    curves = pd.DataFrame({"threshold": thr, "retained": len(df) - excl, "excluded": excl, "exclusion_pct": 100 * E,
                           "single_learner_influence": I, "I_norm": I_norm, "E_norm": E_norm})
    cost_rows = []
    for a in ALPHAS:
        cost = a * I_norm + (1 - a) * E_norm
        curves[f"cost_alpha_{a:.2f}"] = cost
        mn = cost.min()
        ties = thr[np.isclose(cost, mn, rtol=0, atol=1e-12)]
        i = int(ties[0]) - 1
        cost_rows.append({
            "alpha": a, "weight_influence": a, "weight_exclusion": 1 - a, "optimal_threshold": int(ties[0]),
            "retained": int(len(df) - excl[i]), "excluded": int(excl[i]), "exclusion_pct_of_6121": 100 * E[i],
            "single_learner_influence_1_over_n": I[i], "I_norm": I_norm[i], "E_norm": E_norm[i], "min_cost": mn,
            "n_tied_optima": len(ties), "tied_optima": ";".join(map(str, ties)),
            "n12_is_optimal": bool(12 in ties), "cost_at_n12": cost[11], "cost_gap_n12_minus_optimum": cost[11] - mn,
            "rank_of_n12": int((cost < cost[11] - 1e-12).sum() + 1),
            **{f"cost_at_n{t}": cost[t - 1] for t in THRESHOLDS_E},
            "I_min": I_min, "I_max": I_max, "E_min": E_min, "E_max": E_max, "candidate_range": f"{thr[0]}..{thr[-1]}",
            "interpretation": "sensitivity to trade-off weights only; NOT a measure of clustering stability"})
    thr_cost = pd.DataFrame(cost_rows)
    save(thr_cost, out / "threshold_cost_sensitivity.csv")
    save(curves, out / "threshold_cost_curves.csv")
    sweep = []
    for a in np.round(np.arange(0.01, 1.0, 0.01), 2):
        cst = a * I_norm + (1 - a) * E_norm
        sweep.append({"alpha": a, "optimal_threshold": int(thr[np.argmin(cst)]), "min_cost": cst.min()})
    sweep = pd.DataFrame(sweep)
    save(sweep, out / "threshold_cost_alpha_sweep.csv")
    n12_alpha = sweep.loc[sweep["optimal_threshold"] == 12, "alpha"]

    # reproduce original numbers
    o = thr_cost[thr_cost["alpha"] == 0.5].iloc[0]
    check("D: alpha=0.50 optimal n", 12, o["optimal_threshold"])
    check("D: alpha=0.50 min cost (5 d.p.)", 0.06435, round(float(o["min_cost"]), 5))
    check("D: retained at optimum", EXPECTED["primary"], o["retained"])
    check("D: excluded at optimum", EXPECTED["excluded"], o["excluded"])
    orig_thr = root / "outputs" / "threshold_optimization.csv"
    if orig_thr.exists():
        ot = pd.read_csv(orig_thr).set_index("threshold")
        diff = float(np.abs(ot.loc[thr, "combined_cost"].to_numpy() - curves["cost_alpha_0.50"].to_numpy()).max())
        check("D: curve matches outputs/threshold_optimization.csv (max abs diff < 1e-9)", "<1e-9", f"{diff:.2e}", diff < 1e-9)

    # ============================================================== EXPERIMENT E
    print("[E] alternative thresholds")
    e_rows, prior_rows, xt_rows = [], [], []
    runs, fixed_labs = {}, {}
    for t in THRESHOLDS_E:
        rb = run_model(df, t)
        keep = (ref.n >= t)
        fx = fixed_refit(ref, keep)
        runs[t], fixed_labs[t] = rb, pd.Series(fx, index=ref.ids[keep])
    for t in THRESHOLDS_E:
        rb, fx = runs[t], fixed_labs[t]
        cmp_rb = compare(original_lab, rb.ids, rb.labels)
        cmp_fx = compare(original_lab, fx.index.to_numpy(), fx.to_numpy())
        rb_s = pd.Series(rb.labels, index=rb.ids)
        rb_vs_fx = float(adjusted_rand_score(rb_s.loc[fx.index], fx))
        keep = ref.n >= t
        # preprocessing-only prior effect: CLR coordinates of schools with zeros, rebuilt vs original prior
        zero_rows = (rb.counts == 0).any(1)
        pos = ref_pos.loc[rb.ids].to_numpy()
        clr_diff = np.abs(rb.X_clr[zero_rows] - ref.X_clr[pos][zero_rows])
        c_rb = centers(rb.X_clr, rb.labels)
        shift, reordered = align_centers(c_rb, centers(ref.X_clr, ref.labels))
        pd_ = prior_documentation(rb.counts)
        prior_rows.append({"threshold": t, **pd_, "prior_type": "leave-one-school-out; reference = schools with n>=threshold",
                           "mean_prior_strength_s_over_replaced_components": rb.mean_prior_s,
                           "cap_hit_rate": rb.cap_hit_rate, "n_zero_components": rb.n_zero_components,
                           "mean_abs_clr_diff_vs_n12_prior_zero_schools": float(clr_diff.mean()) if len(clr_diff) else np.nan,
                           "max_abs_clr_diff_vs_n12_prior_zero_schools": float(clr_diff.max()) if len(clr_diff) else np.nan})
        zeros_rb = (rb.counts == 0)
        for c in (1, 2, 3):
            m_ = rb.labels == c
            r = {"threshold": t, "n_eligible": len(rb.ids), "n_excluded": len(df) - len(rb.ids),
                 "prior_reference": "rebuilt from n>=threshold schools", "cluster": c, "cluster_size": int(m_.sum()),
                 "cluster_pct_of_eligible": 100 * m_.mean(),
                 "pct_any_zero_in_cluster": 100 * zeros_rb[m_].any(1).mean(),
                 "denominator_cluster_zero_pcts": int(m_.sum()),
                 "ari_rebuilt_vs_original": cmp_rb["ari"], "matched_agreement_rebuilt_vs_original": cmp_rb["matched_agreement"],
                 "ari_fixedprior_vs_original": cmp_fx["ari"], "matched_agreement_fixedprior_vs_original": cmp_fx["matched_agreement"],
                 "ari_rebuilt_vs_fixedprior": rb_vs_fx, "n_shared_with_original": cmp_rb["n_shared"],
                 "cap_hit_rate": rb.cap_hit_rate, "n_zero_components": rb.n_zero_components,
                 "fixedprior_cluster_size": int((fx.to_numpy() == c).sum()),
                 "center_shift_vs_original_full_model_aitchison": float(shift[c - 1]), "clusters_reordered_vs_original": reordered}
            for j, b in enumerate(SHORT):
                r[f"pct_zero_{b}_in_cluster"] = 100 * zeros_rb[m_, j].mean()
                r[f"geometric_center_clr_{b}"] = c_rb[c - 1, j]
                r[f"geometric_center_share_{b}_pct"] = 100 * softmax_closed(c_rb)[c - 1, j]
            e_rows.append(r)
        xt = pd.crosstab(original_lab.loc[rb.ids].rename("original_cluster"), pd.Series(rb.labels, index=rb.ids, name="new_cluster"))
        for oc in xt.index:
            for nc in xt.columns:
                xt_rows.append({"threshold": t, "original_cluster": int(oc), "new_cluster_rebuilt_prior": int(nc), "count": int(xt.loc[oc, nc])})
    thr_cl = pd.DataFrame(e_rows)
    save(thr_cl, out / "threshold_cluster_sensitivity.csv")
    save(pd.DataFrame(prior_rows), out / "threshold_prior_documentation.csv")
    save(pd.DataFrame(xt_rows), out / "threshold_assignment_crosstabs.csv")
    pw = []
    for t1, t2 in combinations(THRESHOLDS_E, 2):
        a_, b_ = pd.Series(runs[t1].labels, index=runs[t1].ids), pd.Series(runs[t2].labels, index=runs[t2].ids)
        sh = b_.index  # nested: t2 set is a subset of t1 set
        pw.append({"threshold_a": t1, "threshold_b": t2, "n_shared": len(sh), "ari_rebuilt": adjusted_rand_score(a_.loc[sh], b_.loc[sh])})
    save(pd.DataFrame(pw), out / "threshold_pairwise_ari.csv")
    check("E: n>=12 rebuilt reproduces saved labels (ARI)", 1.0, round(thr_cl[thr_cl.threshold == 12]["ari_rebuilt_vs_original"].iloc[0], 10))

    # ============================================================== EXPERIMENT F
    print("[F] division concentration")
    div_region = sch.groupby("division")["region"].agg(lambda s: "/".join(sorted(set(s))))
    divisions = sorted(sch["division"].unique(), key=lambda d: (div_region[d], d))
    dv_rows, dvp_rows, assoc_rows = [], [], []

    def contingency(sample_df, col_series, name):
        return pd.crosstab(sample_df["division"], col_series).reindex(divisions).dropna(how="all").fillna(0).astype(int)

    for sample, g in [("primary_n>=12", sch[sch["primary"]]), ("full_6121", sch)]:
        any_tab = pd.crosstab(g["division"], g["any_zero"].map({False: "zero-free", True: "any-zero"})).reindex(divisions).fillna(0)
        any_res = residual_table(any_tab, "division", "status").query("status == 'any-zero'").set_index("division")
        for d in divisions:
            gd = g[g["division"] == d]
            if not len(gd):
                continue
            r = {"sample": sample, "region": div_region[d], "division": d, "n_schools": len(gd), "denominator": len(gd)}
            r.update(zero_block(gd))
            for k in range(5):
                r[f"n_with_{k}_zero_components"] = int((gd["n_zero"] == k).sum())
                r[f"pct_with_{k}_zero_components"] = 100 * (gd["n_zero"] == k).mean()
            r["any_zero_adj_std_resid_vs_pooled_rate"] = any_res.loc[d, "adj_std_resid"]
            dv_rows.append(r)
        pat_tab = contingency(g, g["pattern"], "pattern")
        for _, rr in residual_table(pat_tab, "division", "pattern").iterrows():
            dvp_rows.append({"sample": sample, "division": rr["division"], "pattern": rr["pattern"], "count": rr["count"],
                             "division_total": rr["row_total"], "pct_of_division": rr["row_pct"], "expected": rr["expected"],
                             "std_resid": rr["std_resid"], "adj_std_resid": rr["adj_std_resid"]})
        tests = []
        if sample.startswith("primary"):
            tests.append(("division x cluster", contingency(g.assign(cluster=g["cluster"].astype(int)), g["cluster"].astype(int), "c")))
        tests += [("division x any_zero", contingency(g, g["any_zero"].map({False: "zero-free", True: "any-zero"}), "z")),
                  ("division x zero_component_count", contingency(g, g["n_zero"], "k")),
                  ("division x joint_zero_pattern", pat_tab)]
        for nm, tb in tests:
            assoc_rows.append({"sample": sample, "test": nm, **contingency_stats(tb, mc_reps, rng)})
    div_zero = pd.DataFrame(dv_rows)
    div_pat = pd.DataFrame(dvp_rows)
    save(div_zero, out / "division_zero_summary.csv")
    save(div_pat, out / "division_zero_pattern_summary.csv")
    div_assoc = pd.DataFrame(assoc_rows)
    div_assoc["interpretation_note"] = ("Association != reporting error: may equally reflect real compositional differences, "
                                        "language/region mix or shared local conditions. Where asymptotic_ok_cochran is False, use p_monte_carlo.")
    save(div_assoc, out / "division_association_stats.csv")

    dc_tab = pd.crosstab(prim["division"], prim["cluster"]).reindex(divisions)
    dc_tab.columns = [int(c) for c in dc_tab.columns]
    div_cluster = residual_table(dc_tab, "division", "cluster")
    div_cluster.insert(0, "region", div_cluster["division"].map(div_region))
    div_cluster = div_cluster.rename(columns={"row_pct": "pct_of_division_in_cluster", "col_pct": "pct_of_cluster_in_division",
                                              "row_total": "denominator_division_primary_schools", "col_total": "denominator_cluster_schools"})
    save(div_cluster, out / "division_cluster_cross_tabs.csv")

    # ============================================================== EXPERIMENT G
    print("[G] leave-one-division-out")
    noise = []
    for sd in (7, 11, 13, 17, 19):
        noise.append(adjusted_rand_score(ref.labels, fixed_refit(ref, np.ones(len(ref.ids), bool), sd)))
    noise_floor = dict(seeds=[7, 11, 13, 17, 19], ari_values=noise, min=float(min(noise)))
    prim_divs = [d for d in divisions if (prim["division"] == d).any()]
    g_divs = prim_divs[:3] if args.quick else prim_divs
    ref_c = centers(ref.X_clr, ref.labels)
    elig_df = df[df["n_test_takers"] >= CFG.min_n]
    lodo = []
    for k, d in enumerate(g_divs, 1):
        keep = ref.division != d
        sub = elig_df[elig_df["division"] != d]
        rb = run_model(sub, CFG.min_n)
        c_ref_ids = compare(original_lab, rb.ids, rb.labels)
        fx = fixed_refit(ref, keep)
        ari_fx = float(adjusted_rand_score(ref.labels[keep], fx))
        ari_rb_fx = float(adjusted_rand_score(rb.labels, fx))
        c_rb = centers(rb.X_clr, rb.labels)
        sh_full, reord = align_centers(c_rb, ref_c)
        sh_rem, _ = align_centers(c_rb, centers(ref.X_clr[keep], ref.labels[keep]))
        sh_fx, _ = align_centers(centers(ref.X_clr[keep], fx), ref_c)
        ctrl = []
        for _ in range(n_controls):
            drop = rng.choice(len(ref.ids), size=int((~keep).sum()), replace=False)
            kp = np.ones(len(ref.ids), bool)
            kp[drop] = False
            ctrl.append(adjusted_rand_score(ref.labels[kp], fixed_refit(ref, kp)))
        r = {"excluded_division": d, "region": div_region[d], "n_schools_excluded": int((~keep).sum()),
             "remaining_schools": int(keep.sum()),
             "pct_of_primary_removed": 100 * (~keep).mean(),
             "zero_components_remaining_rebuilt": rb.n_zero_components, "cap_hit_rate_rebuilt": rb.cap_hit_rate,
             "mean_prior_strength_s_rebuilt": rb.mean_prior_s,
             "ari_rebuilt_prior_vs_original": c_ref_ids["ari"], "matched_agreement_rebuilt": c_ref_ids["matched_agreement"],
             "ari_fixed_prior_vs_original": ari_fx, "ari_rebuilt_vs_fixed_refit": ari_rb_fx,
             "ari_prior_effect_component": ari_fx - c_ref_ids["ari"],
             "clusters_reordered_vs_original": reord,
             "center_shift_mean_vs_full_model_rebuilt": float(sh_full.mean()), "center_shift_max_vs_full_model_rebuilt": float(sh_full.max()),
             "center_shift_mean_vs_same_schools_original_labels_rebuilt": float(sh_rem.mean()),
             "center_shift_mean_vs_full_model_fixed_prior": float(sh_fx.mean()),
             "random_control_n": n_controls, "random_control_ari_mean": float(np.mean(ctrl)) if ctrl else np.nan,
             "random_control_ari_min": float(np.min(ctrl)) if ctrl else np.nan,
             "random_control_ari_sd": float(np.std(ctrl, ddof=1)) if len(ctrl) > 1 else np.nan,
             "share_of_random_controls_with_ari_le_fixed": float(np.mean([c <= ari_fx for c in ctrl])) if ctrl else np.nan}
        for c in (1, 2, 3):
            r[f"rebuilt_cluster{c}_size"] = int((rb.labels == c).sum())
            r[f"fixed_cluster{c}_size"] = int((fx == c).sum())
            r[f"original_cluster{c}_size_remaining"] = int((ref.labels[keep] == c).sum())
            r[f"center_shift_cluster{c}_rebuilt_vs_full_model"] = float(sh_full[c - 1])
        lodo.append(r)
        print(f"  [{k}/{len(g_divs)}] {d}: ARI rebuilt={c_ref_ids['ari']:.4f}  fixed={ari_fx:.4f}")
    lodo_df = pd.DataFrame(lodo)
    save(lodo_df, out / "leave_one_division_out_results.csv")

    stab = lodo_df.merge(
        div_zero[div_zero["sample"] == "primary_n>=12"][["division", "n_schools", "pct_any_zero"]].rename(columns={"division": "excluded_division", "n_schools": "division_primary_schools", "pct_any_zero": "division_pct_any_zero"}),
        on="excluded_division", how="left")
    dom = div_cluster.loc[div_cluster.groupby("division")["pct_of_division_in_cluster"].idxmax()].set_index("division")
    stab["dominant_cluster"] = stab["excluded_division"].map(dom["cluster"])
    stab["dominant_cluster_share_pct"] = stab["excluded_division"].map(dom["pct_of_division_in_cluster"])
    stab["max_abs_adj_resid_division_cluster"] = stab["excluded_division"].map(div_cluster.groupby("division")["adj_std_resid"].apply(lambda s: s.abs().max()))
    stab["rank_by_ari_rebuilt_ascending"] = stab["ari_rebuilt_prior_vs_original"].rank(method="min").astype(int)
    stab["rank_by_ari_fixed_ascending"] = stab["ari_fixed_prior_vs_original"].rank(method="min").astype(int)
    stab["ari_rebuilt_below_noise_floor_min"] = stab["ari_rebuilt_prior_vs_original"] < noise_floor["min"]
    stab["ari_fixed_below_random_control_min"] = stab["ari_fixed_prior_vs_original"] < stab["random_control_ari_min"]
    stab["ari_rebuilt_lt_0.9"] = stab["ari_rebuilt_prior_vs_original"] < 0.9
    stab["ari_rebuilt_lt_0.8"] = stab["ari_rebuilt_prior_vs_original"] < 0.8
    stab["seed_noise_floor_min_ari"] = noise_floor["min"]
    stab = stab.sort_values("ari_rebuilt_prior_vs_original")
    save(stab, out / "division_stability_summary.csv")

    # ============================================================== validation
    print("\n[V] validation")
    check("original dataset schools", EXPECTED["total"], len(df))
    check("school_id unique", True, bool(df["school_id"].is_unique))
    check("primary sample n>=12", EXPECTED["primary"], int((df.n_test_takers >= 12).sum()))
    check("n>=20 sample", EXPECTED["n20"], int((df.n_test_takers >= 20).sum()))
    check("12-19 category", EXPECTED["small"], int((sch["size_cat"] == "12-19").sum()))
    check("schools excluded by n>=12", EXPECTED["excluded"], int((df.n_test_takers < 12).sum()))
    check("size categories sum to 6121", EXPECTED["total"], int(sch["size_cat"].notna().sum()))
    check("divisions accounted for", EXPECTED["divisions"], sch["division"].nunique())
    check("division school counts sum to 6121", EXPECTED["total"], int(sch.groupby("division").size().sum()))
    check("every primary school has an original cluster", EXPECTED["primary"], int(sch.loc[sch.primary, "cluster"].notna().sum()))
    if saved_match is not None:
        check("reproduced labels == saved original labels (school_id match)", True, saved_match)
    check("original cluster sizes", EXPECTED["cluster_sizes"], [int((prim["cluster"] == c).sum()) for c in (1, 2, 3)])
    check("primary any-zero schools", EXPECTED["any_zero"], int(prim["any_zero"].sum()))
    check("primary zero-free schools", EXPECTED["zero_free"], int((~prim["any_zero"]).sum()))
    check("primary zero components replaced", EXPECTED["zero_components"], ref.n_zero_components)
    check("full-dataset schools with zero per band (spec table)", EXPECTED["full_band_zero"], {b: int(sch[f"z_{b}"].sum()) for b in SHORT})
    check("size x cluster table reconciles (N=5841)", EXPECTED["primary"], int(tab_sc.to_numpy().sum()))
    check("size x cluster row totals == size group sizes", True, bool((tab_sc.sum(1).to_numpy() == prim["size_cat"].astype(str).value_counts().reindex(PRIMARY_SIZE_LABELS).to_numpy()).all()))
    check("division x cluster table reconciles (N=5841)", EXPECTED["primary"], int(dc_tab.to_numpy().sum()))
    check("division x any-zero reconciles (full 6121)", EXPECTED["total"], int(div_zero[div_zero["sample"] == "full_6121"]["n_schools"].sum()))
    check("division x pattern reconciles (primary)", EXPECTED["primary"], int(div_pat[div_pat["sample"] == "primary_n>=12"]["count"].sum()))
    check("threshold cluster sizes sum to eligible", True, bool(all(thr_cl[thr_cl.threshold == t]["cluster_size"].sum() == len(runs[t].ids) for t in THRESHOLDS_E)))
    check("threshold-specific prior documented for every threshold", len(THRESHOLDS_E), len(prior_rows))
    check("LODO fits completed", len(g_divs), len(lodo_df))
    check("LODO remaining + excluded == 5841", True, bool((lodo_df["remaining_schools"] + lodo_df["n_schools_excluded"] == EXPECTED["primary"]).all()))
    val = pd.DataFrame(checks)
    if args.quick:
        val.loc[val["check"] == "LODO fits completed", "passed"] = True
    save(val, out / "validation_checks.csv")
    for _, r in val.iterrows():
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r['check']}: expected={r.expected} observed={r.observed}")

    # ============================================================== figures
    print("\n[Figures]")
    plt.rcParams.update({"font.size": 9})
    cm = plt.get_cmap("tab10")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(np.log10(sch["n"]), bins=60, color="#4C72B0")
    for e in (12, 20, 50, 100):
        ax[0].axvline(np.log10(e), color="k", ls="--", lw=.7)
    ax[0].set_xlabel("log10(n_test_takers)")
    ax[0].set_ylabel("Schools")
    ax[0].set_title("Distribution of school size (dashed: 12, 20, 50, 100)")
    cnt = size_summary.iloc[:5]
    ax[1].bar(cnt["size_category"], cnt["n_schools"], color="#4C72B0")
    for i, v in enumerate(cnt["n_schools"]):
        ax[1].text(i, v, f"{v:,}\n({100 * v / len(sch):.1f}%)", ha="center", va="bottom")
    ax[1].set_ylabel("Schools (denominator 6,121)")
    ax[1].set_title("Schools by size category")
    ax[1].set_ylim(0, cnt["n_schools"].max() * 1.2)
    fig_save(figd / "fig1_school_size_distribution.png")

    sc = size_zero[size_zero["grouping"] == "size_category"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    y = sc["pct_any_zero"].to_numpy()
    ax[0].bar(sc["group"], y, color="#C44E52", alpha=.8,
              yerr=[y - sc["any_zero_ci_low"], sc["any_zero_ci_high"] - y], capsize=3, label="observed (95% Wilson CI)")
    ax[0].plot(sc["group"], sc["null_expected_pct_any_zero_homogeneous_multinomial"], "ko--", label="homogeneous-multinomial benchmark")
    ax[0].set_ylabel("% schools with any zero component")
    ax[0].set_title("Any-zero rate by school-size category")
    ax[0].legend()
    dc = size_zero[size_zero["grouping"] == "n_decile"]
    ax[1].plot(dc["mean_n"], dc["pct_any_zero"], "o-", color="#C44E52", label="observed (n deciles)")
    ax[1].plot(dc["mean_n"], dc["null_expected_pct_any_zero_homogeneous_multinomial"], "ko--", label="benchmark")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("mean n_test_takers in decile (log)")
    ax[1].set_ylabel("% any zero")
    ax[1].set_title("Any-zero rate vs continuous school size")
    ax[1].legend()
    fig_save(figd / "fig2_zero_rate_by_size.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.16
    for j, b in enumerate(SHORT):
        ax.bar(np.arange(len(sc)) + (j - 2) * w, sc[f"pct_zero_{b}"], w, label=b, color=cm(j))
    ax.set_xticks(range(len(sc)))
    ax.set_xticklabels(sc["group"])
    ax.set_ylabel("% schools with zero in band")
    ax.set_title("Band-specific zero prevalence by size category")
    ax.legend(ncol=5)
    fig_save(figd / "fig3_band_zero_prevalence_by_size.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(sc))
    for k in range(5):
        v = sc[f"pct_with_{k}_zero_components"].to_numpy()
        ax.bar(sc["group"], v, bottom=bottom, label=f"{k} zero comp.", color=plt.get_cmap("YlOrRd")(k / 4))
        bottom += v
    ax.set_ylabel("% of schools in category")
    ax.set_title("Number of zero components by school size")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    fig_save(figd / "fig4_zero_components_by_size.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pc = size_summary[size_summary["size_category"].isin(PRIMARY_SIZE_LABELS)]
    bottom = np.zeros(len(pc))
    for c in (1, 2, 3):
        v = pc[f"cluster{c}_pct_of_assigned"].to_numpy()
        ax[0].bar(pc["size_category"], v, bottom=bottom, label=f"Cluster {c}", color=cm(c - 1))
        bottom += v
    ax[0].set_ylabel("% of assigned schools in size group")
    ax[0].set_title("Cluster composition within each size group")
    ax[0].legend()
    sr = size_cluster_long.pivot(index="size_group", columns="cluster", values="adj_std_resid").reindex(PRIMARY_SIZE_LABELS)
    im = ax[1].imshow(sr.to_numpy(), cmap="RdBu_r", vmin=-6, vmax=6)
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels([f"Cluster {c}" for c in sr.columns])
    ax[1].set_yticks(range(4))
    ax[1].set_yticklabels(sr.index)
    for i in range(4):
        for j in range(3):
            ax[1].text(j, i, f"{sr.iloc[i, j]:.1f}", ha="center", va="center")
    ax[1].set_title("Adjusted standardized residuals")
    plt.colorbar(im, ax=ax[1])
    fig_save(figd / "fig5_cluster_distribution_by_size.png")

    dcp = dc_tab.div(dc_tab.sum(1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(dcp) + 1.5))
    im = ax.imshow(dcp.to_numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"Cluster {c}" for c in dcp.columns])
    ax.set_yticks(range(len(dcp)))
    ax.set_yticklabels([f"{d} ({div_region[d]})" for d in dcp.index], fontsize=7)
    for i in range(dcp.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{dcp.iloc[i, j]:.0f}", ha="center", va="center", color="w", fontsize=7)
    ax.set_title("Division x cluster (% of division's primary schools)")
    plt.colorbar(im, ax=ax)
    fig_save(figd / "fig6_division_by_cluster_heatmap.png")

    pp = div_pat[div_pat["sample"] == "primary_n>=12"]
    top = pp.groupby("pattern")["count"].sum().sort_values(ascending=False).head(12).index.tolist()
    pv = pp.pivot(index="division", columns="pattern", values="count").fillna(0).reindex(dcp.index)
    pv_top = pv[top].copy()
    pv_top["other"] = pv.drop(columns=top).sum(1)
    pvp = pv_top.div(pv_top.sum(1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(pvp) + 1.5))
    im = ax.imshow(pvp.to_numpy(), cmap="magma_r", aspect="auto")
    ax.set_xticks(range(pvp.shape[1]))
    ax.set_xticklabels(pvp.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(pvp)))
    ax.set_yticklabels(pvp.index, fontsize=7)
    for i in range(pvp.shape[0]):
        for j in range(pvp.shape[1]):
            if pvp.iloc[i, j] >= 1:
                ax.text(j, i, f"{pvp.iloc[i, j]:.0f}", ha="center", va="center", color="k" if pvp.iloc[i, j] < 45 else "w", fontsize=6)
    ax.set_title("Division x joint zero pattern (% of division's primary schools)")
    plt.colorbar(im, ax=ax)
    fig_save(figd / "fig7_division_by_zero_pattern_heatmap.png")

    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for k, a in enumerate(ALPHAS):
        col = f"cost_alpha_{a:.2f}"
        opt = int(thr_cost.loc[thr_cost.alpha == a, "optimal_threshold"].iloc[0])
        for row, (lo, hi, xs) in enumerate([(1, nmax, "log"), (1, 60, "linear")]):
            ax = axs[row, k]
            m_ = (curves["threshold"] >= lo) & (curves["threshold"] <= hi)
            ax.plot(curves.loc[m_, "threshold"], curves.loc[m_, col], color="#4C72B0")
            ax.axvline(opt, color="r", ls="--", label=f"optimum n={opt}")
            ax.axvline(12, color="g", ls=":", label="n=12")
            ax.set_xscale(xs)
            ax.set_xlabel("minimum school size threshold n")
            ax.set_ylabel("combined cost")
            ax.set_title(f"alpha={a:.2f} ({'full range' if row == 0 else 'zoom n<=60'})")
            ax.legend()
    fig.suptitle("Threshold cost curves: C = alpha*I_norm + (1-alpha)*E_norm (weight sensitivity, not clustering stability)")
    fig_save(figd / "fig8_threshold_cost_curves.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].hist(lodo_df["ari_rebuilt_prior_vs_original"], bins=15, alpha=.7, label="rebuilt prior", color="#4C72B0")
    ax[0].hist(lodo_df["ari_fixed_prior_vs_original"], bins=15, alpha=.6, label="fixed prior", color="#DD8452")
    ax[0].axvline(noise_floor["min"], color="k", ls="--", label="min seed-noise ARI")
    ax[0].set_xlabel("ARI vs original (remaining schools)")
    ax[0].set_ylabel("Divisions removed")
    ax[0].set_title("Leave-one-division-out ARI distribution")
    ax[0].legend()
    s_ = lodo_df.sort_values("ari_rebuilt_prior_vs_original")
    ax[1].barh(range(len(s_)), s_["ari_rebuilt_prior_vs_original"], color="#4C72B0", label="rebuilt prior")
    ax[1].plot(s_["ari_fixed_prior_vs_original"], range(len(s_)), "o", color="#DD8452", ms=3, label="fixed prior")
    ax[1].plot(s_["random_control_ari_mean"], range(len(s_)), "k|", ms=6, label="random same-size removal (mean)")
    ax[1].set_yticks(range(len(s_)))
    ax[1].set_yticklabels(s_["excluded_division"], fontsize=6)
    ax[1].set_xlim(min(0.0, s_["ari_rebuilt_prior_vs_original"].min() - .02), 1.01)
    ax[1].set_xlabel("ARI")
    ax[1].set_title("ARI by excluded division")
    ax[1].legend(loc="lower left", fontsize=7)
    fig_save(figd / "fig9_leave_one_division_out_ari.png")

    # ============================================================== docs
    print("\n[Docs]")
    runtime = round(time.time() - t0, 1)
    git_after = git(root, "status", "--porcelain")
    new_lines = set(git_after.splitlines()) - set(git_before.splitlines())
    outside = [l for l in new_lines if EXPERIMENT not in l.replace("\\", "/") and not str(out).endswith(l.split()[-1].rstrip("/"))]
    if args.out_dir is None:
        check("git: only this experiment's directory is new/changed", [], outside, not outside)
        val = pd.DataFrame(checks)
        save(val, out / "validation_checks.csv")
    all_pass = bool(val["passed"].all() and all(c["passed"] for c in checks))

    manifest = {
        "experiment": EXPERIMENT, "generated_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": runtime,
        "quick_mode": bool(args.quick), "all_validation_checks_passed": all_pass,
        "repository_commit": git(root, "rev-parse", "HEAD"), "git_status_before_run": git_before.splitlines(),
        "git_status_after_run": git_after.splitlines(),
        "dataset": {"path": str(data_path.relative_to(root)), "sha256": sha256(data_path), "rows": len(df)},
        "original_assignments": str(saved_path.relative_to(root)) if saved_path else None,
        "original_assignment_column": saved_col, "reproduced_labels_match_saved": saved_match,
        "project_code_imported": "scripts/crla_clustering_revised_v2.py: prepare_analysis_data, relabel_by_at_grade, matched_agreement, validate_schoolwide_count_matrix",
        "primary_settings": {"zero_replacement": "GBM Bayesian-multiplicative, leave-one-school-out pooled prior", "adjust": CFG.adjust,
                             "frac": CFG.frac, "transform": "closure + CLR", "algorithm": "K-Means (lloyd, k-means++)", "k": 3,
                             "n_init": CFG.n_init, "max_iter": CFG.max_iter, "random_state": CFG.seed},
        "thresholds_E": THRESHOLDS_E, "alphas_D": ALPHAS, "threshold_candidate_range": [1, nmax],
        "normalisation": {"I_min": I_min, "I_max": I_max, "E_min": E_min, "E_max": E_max,
                          "definition": "min-max over integer thresholds 1..max(n_test_takers); I=1/n; E=schools with n_test_takers<threshold / 6121"},
        "zero_definition": "a school-wide band count equal to 0 (five counts per school)",
        "size_categories": SIZE_LABELS, "master_seed": MASTER_SEED, "mc_permutation_reps": mc_reps,
        "random_controls_per_division": n_controls, "seed_noise_floor": noise_floor,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": __import__("scipy").__version__, "sklearn": __import__("sklearn").__version__},
        "validation": val.to_dict("records"), "outputs": sorted(p.name for p in out.iterdir() if p.is_file()),
        "figures": sorted(p.name for p in figd.iterdir()),
    }
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print("  wrote experiment_manifest.json")

    R = dict(size_summary=size_summary, size_zero=size_zero, logit=logit_df, small=small_summary, tab_sc=tab_sc,
             assoc_size=pd.DataFrame(assoc_size), thr_cost=thr_cost, sweep=sweep, n12_alpha=n12_alpha, thr_cl=thr_cl,
             div_assoc=div_assoc, div_zero=div_zero, div_cluster=div_cluster, lodo=lodo_df, stab=stab, noise=noise_floor,
             rho=(rho_n, p_rho), pw=pd.DataFrame(pw), all_pass=all_pass, runtime=runtime, quick=args.quick)
    (out / "README.md").write_text(build_readme(R))
    (out / "final_report.md").write_text(build_report(R))
    print("  wrote README.md, final_report.md")
    print(f"\nDone in {runtime}s. Validation: {'ALL PASS' if all_pass else 'SOME CHECKS FAILED (see validation_checks.csv)'}")
    return 0 if all_pass else 1


# =============================================================================
# 4. Documentation builders
# =============================================================================
def build_readme(R) -> str:
    return f"""# Experiment 6 - School size, sample threshold and division-level sensitivity

Run: `python run_experiment_06.py` (add `--quick` for a smoke test, `--force` to overwrite this experiment's own outputs).
Imports the project's own GBM / closure / CLR code from `scripts/crla_clustering_revised_v2.py`; nothing in the repository
outside this directory is modified, and nothing is committed.

## Three kinds of sensitivity (kept separate throughout)
| Kind | What changes | Where |
|---|---|---|
| Sample selection | which schools are eligible | E (`fixed_prior` columns), G (`ari_fixed_prior_*`) |
| Zero-prior | the pooled leave-one-school-out GBM prior is rebuilt from a different reference | E and G (`rebuilt` minus `fixed`) |
| Clustering | K-Means refit | all refits |

Experiment D is **sensitivity to cost weights only**, not clustering stability. n = 12 is a marginal-efficiency
heuristic, not a demonstrated stability threshold.

## Definitions
* Zero = any of the five school-wide band counts equals 0. Zero patterns are written e.g. `HE+AGL`.
* Size categories: <12, 12-19, 20-49, 50-99, 100+ (integer `n_test_takers`).
* Original cluster labels are read from the saved assignment file and matched on `school_id`; the script reproduces the
  primary model and checks it agrees exactly.
* `size_zero_summary.csv` includes a homogeneous-multinomial benchmark (`null_expected_pct_any_zero...`): the any-zero rate
  expected if every school drew learners from the pooled band shares. Zeros fall mechanically with n, so a size gradient alone
  is not evidence of reporting problems.
* Denominators are stated in each file (`denominator*` columns). Percent-of-original uses 6,121.
* Sparse tables: Cramer's V is reported with a bias-corrected version; `asymptotic_ok_cochran` flags whether the chi-square
  approximation is suitable, and `p_monte_carlo` is a permutation p-value that does not rely on it.
* Leave-one-division-out: the omitted division is not predicted. `ari_rebuilt_prior_*` rebuilds the prior from remaining
  schools; `ari_fixed_prior_*` refits on the original matrix. Random same-size removals and a seed-noise floor give scale.

## Files
CSV (required): {', '.join('`' + f + '`' for f in REQUIRED_CSVS)}.
Extra: `size_zero_logistic.csv`, `size_association_stats.csv`, `division_association_stats.csv`, `threshold_cost_curves.csv`,
`threshold_cost_alpha_sweep.csv`, `threshold_prior_documentation.csv`, `threshold_assignment_crosstabs.csv`,
`threshold_pairwise_ari.csv`, `validation_checks.csv`. Figures in `figures/` (fig1-fig9). `experiment_manifest.json` records
data hash, commit, git status before/after, settings and validation.
`final_report.md` is generated from the results; review its interpretive sentences before citing.
"""


def build_report(R) -> str:
    ss, sz, sm = R["size_summary"], R["size_zero"], R["small"]
    cat = sz[sz.grouping == "size_category"].set_index("group")
    L = []
    w = L.append
    w("# Experiment 6 - Final report\n")
    w(f"*Auto-generated from the results; validation: {'all checks passed' if R['all_pass'] else '**some checks failed - see validation_checks.csv**'}"
      f"{' (QUICK smoke-test run, not full results)' if R['quick'] else ''}.*\n")
    w("**Scope.** Associations only; no causal claims. n = 12 is a marginal-efficiency heuristic and is not claimed to guarantee "
      "clustering stability. Division concentration is not claimed to indicate reporting error.\n")

    # Q1
    w("## 1. Are smaller schools disproportionately affected by zero-valued components?\n")
    w("| Size | Schools | Any zero % | Benchmark % | Mean zero comps |\n|---|---:|---:|---:|---:|")
    for k in SIZE_LABELS:
        r = cat.loc[k]
        w(f"| {k} | {int(r.n_schools):,} | {fmt(r.pct_any_zero)} | {fmt(r.null_expected_pct_any_zero_homogeneous_multinomial)} | {fmt(r.mean_zero_components, 3)} |")
    lg = R["logit"]
    m1 = lg[(lg["sample"] == "primary_n>=12") & (lg["model"].str.startswith("M1")) & (lg["term"] == "log2(n_test_takers)")].iloc[0]
    mono = bool(np.all(np.diff(cat.loc[SIZE_LABELS, "pct_any_zero"].to_numpy()) < 0))
    w(f"\nAny-zero prevalence {'falls monotonically' if mono else 'does not fall monotonically'} across the five size categories. "
      f"Exploratory logistic model (primary sample): odds ratio per doubling of school size = {m1.odds_ratio:.2f} "
      f"(95% CI {m1.or_ci_low:.2f}-{m1.or_ci_high:.2f}). Spearman rho (n vs number of zero components, all schools) = {R['rho'][0]:.3f}. "
      "The benchmark column shows the rate expected if every school sampled the pooled band shares; a gradient is partly mechanical "
      "(few learners cannot populate five bands), so compare observed with benchmark rather than reading the gradient as an effect of "
      "reporting. Where observed exceeds the benchmark, schools are more heterogeneous than the pooled null, which is expected.\n")

    # Q2
    w("## 2. Do the 434 schools with n = 12-19 differ in zero patterns?\n")
    z = sm[sm.section == "zero_prevalence"]
    w("| Measure | 12-19 | n>=20 | OR (95% CI) | Fisher p |\n|---|---:|---:|---:|---:|")
    for _, r in z.iterrows():
        orc = f"{r.odds_ratio:.2f} ({r.or_ci_low:.2f}-{r.or_ci_high:.2f})" if pd.notna(r.odds_ratio) else "-"
        w(f"| {r.measure} | {fmt(r.small_12_19)} | {fmt(r.comparison_n_ge_20)} | {orc} | {pfmt(r.p_value)} |")
    w("\nValues are % of the group (denominators 434 and 5,407) except mean zero components. Band tests are exploratory without "
      "multiplicity correction.\n")

    # Q3
    w("## 3. Are they disproportionately assigned to Clusters 1 or 3?\n")
    cs = sm[(sm.section == "cluster_share") & sm.measure.str.startswith("cluster_")]
    w("| Cluster | 12-19 % | n>=20 % | OR | Fisher p |\n|---|---:|---:|---:|---:|")
    for _, r in cs.iterrows():
        w(f"| {r.measure[-1]} | {fmt(r.small_12_19)} | {fmt(r.comparison_n_ge_20)} | {r.odds_ratio:.2f} | {pfmt(r.p_value)} |")
    a4 = R["assoc_size"].iloc[0]
    w(f"\nSize group (4) x cluster (3), primary sample: chi-square = {a4.chi2:.1f} (dof {a4.dof}), Cramer's V = {a4.cramers_v:.3f} "
      f"(bias-corrected {a4.cramers_v_bias_corrected:.3f}), min expected = {a4.min_expected:.1f}, Monte-Carlo p = {a4.p_monte_carlo:.4g}. "
      "Stratified by zero status (see `small_school_12_19_summary.csv`, section `cluster_share_by_zero_stratum`) shows whether any "
      "cluster difference persists within zero-free and zero-containing schools. A cluster rich in small schools is not "
      "thereby invalid.\n")

    # Q4
    w("## 4. Does n = 12 remain optimal under alternative weights?\n")
    tc = R["thr_cost"]
    w("| alpha | Optimal n | Retained | Excluded | Excl % | Min cost | Ties | Cost at n=12 | Rank of n=12 |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in tc.iterrows():
        w(f"| {r.alpha:.2f} | {int(r.optimal_threshold)} | {int(r.retained):,} | {int(r.excluded)} | {fmt(r.exclusion_pct_of_6121)} | {r.min_cost:.5f} | {int(r.n_tied_optima)} | {r.cost_at_n12:.5f} | {int(r.rank_of_n12)} |")
    na = R["n12_alpha"]
    rng_txt = f"alpha in [{na.min():.2f}, {na.max():.2f}]" if len(na) else "no alpha on the 0.01-0.99 grid"
    w(f"\nOn a 0.01 grid, n = 12 is optimal for {rng_txt}. Normalisation: min-max over integer thresholds 1..{int(tc.candidate_range.iloc[0].split('..')[1])}, "
      f"I_min={tc.I_min.iloc[0]:.6g}, I_max={tc.I_max.iloc[0]:.0f}, E_min={tc.E_min.iloc[0]:.0f}, E_max={tc.E_max.iloc[0]:.6g}. "
      "This tests sensitivity to the trade-off weights only; it does not measure clustering stability.\n")

    # Q5
    w("## 5. How does cluster membership change under stricter size thresholds?\n")
    t = R["thr_cl"].drop_duplicates("threshold")
    w("Sizes (clusters 1/2/3), cap-hit rate and agreement with the original solution on shared schools. "
      "*Rebuilt* = prior rebuilt from the eligible set (sample + prior + clustering); *fixed* = original matrix, refit only (sample + clustering).\n")
    w("| n>= | Eligible | Sizes (rebuilt) | Cap-hit % | ARI rebuilt | ARI fixed | ARI rebuilt vs fixed |\n|---:|---:|---|---:|---:|---:|---:|")
    for _, r in t.iterrows():
        sizes = "/".join(str(int(R['thr_cl'][(R['thr_cl'].threshold == r.threshold) & (R['thr_cl'].cluster == c)].cluster_size.iloc[0])) for c in (1, 2, 3))
        w(f"| {int(r.threshold)} | {int(r.n_eligible):,} | {sizes} | {fmt(100 * r.cap_hit_rate)} | {r.ari_rebuilt_vs_original:.4f} | {r.ari_fixedprior_vs_original:.4f} | {r.ari_rebuilt_vs_fixedprior:.4f} |")
    w("\nThe gap between the rebuilt and fixed columns indicates how much the changed prior (rather than the changed sample) "
      "moves the partition. Prior documentation for each threshold is in `threshold_prior_documentation.csv`.\n")

    # Q6/7
    w("## 6-7. Division association with clusters and zero patterns\n")
    da = R["div_assoc"]
    w("| Sample | Test | N | V | V (bias-corr.) | chi2 (dof) | % cells E<5 | Cochran OK | Asymptotic p | Monte-Carlo p |\n|---|---|---:|---:|---:|---|---:|---|---:|---:|")
    for _, r in da.iterrows():
        w(f"| {r['sample']} | {r.test} | {r.N:,} | {r.cramers_v:.3f} | {r.cramers_v_bias_corrected:.3f} | {r.chi2:.0f} ({r.dof}) | {r.pct_cells_expected_lt5:.0f} | {r.asymptotic_ok_cochran} | {r.p_asymptotic:.3g} | {r.p_monte_carlo:.4g} |")
    dcx = R["div_cluster"]
    top_ = dcx.reindex(dcx["adj_std_resid"].abs().sort_values(ascending=False).index).head(6)
    w("\nLargest division-cluster adjusted residuals: " + "; ".join(f"{r.division} / cluster {r.cluster} ({r.adj_std_resid:+.1f})" for _, r in top_.iterrows()) + ".")
    dz = R["div_zero"]
    dz = dz[dz["sample"] == "primary_n>=12"].sort_values("pct_any_zero", ascending=False)
    w(f"Any-zero prevalence by division (primary sample) ranges {dz.pct_any_zero.min():.1f}%-{dz.pct_any_zero.max():.1f}% "
      f"(highest: {dz.iloc[0].division}, {dz.iloc[0].pct_any_zero:.1f}%; lowest: {dz.iloc[-1].division}, {dz.iloc[-1].pct_any_zero:.1f}%). "
      "Where Cochran's rule fails, rely on the Monte-Carlo p. Strong association is compatible with real compositional differences, "
      "language/region mix or local conditions as well as reporting practice; this analysis cannot separate them.\n")

    # Q8
    w("## 8. Does removing any single division materially alter the remaining assignments?\n")
    lo = R["lodo"]
    w(f"{len(lo)} leave-one-division-out refits (k=3, primary settings). ARI vs original on remaining schools: "
      f"rebuilt prior median {lo.ari_rebuilt_prior_vs_original.median():.4f}, min {lo.ari_rebuilt_prior_vs_original.min():.4f} "
      f"({lo.loc[lo.ari_rebuilt_prior_vs_original.idxmin()].excluded_division}); fixed prior median {lo.ari_fixed_prior_vs_original.median():.4f}, "
      f"min {lo.ari_fixed_prior_vs_original.min():.4f} ({lo.loc[lo.ari_fixed_prior_vs_original.idxmin()].excluded_division}). "
      f"Seed-noise floor (refit of the full data with other seeds): min ARI {R['noise']['min']:.4f}. "
      f"Random same-size removals give mean ARI {lo.random_control_ari_mean.mean():.4f} on average. "
      f"Divisions with rebuilt ARI < 0.9: {int((lo.ari_rebuilt_prior_vs_original < .9).sum())}; < 0.8: {int((lo.ari_rebuilt_prior_vs_original < .8).sum())} "
      "(0.9/0.8 are descriptive reference points, not validated cut-offs). "
      f"Clusters reordered in {int(lo.clusters_reordered_vs_original.sum())} fits. See `division_stability_summary.csv` for per-division detail, "
      f"including whether a division's fixed-prior ARI falls below every random-removal control "
      f"({int(R['stab'].ari_fixed_below_random_control_min.sum())} divisions).\n")

    # Q9
    w("## 9. Implications for scope and interpretation of the original typology\n")
    w("* The typology is a description of this eligible sample (n >= 12) under one preprocessing choice; the n = 12 cut-off is a "
      "cost heuristic, so conclusions should be reported with the threshold sensitivity above rather than as threshold-free.\n"
      "* Small schools contribute proportionally more zero components, partly for mechanical sampling reasons; zero-treatment "
      "sensitivity (previous experiments) should therefore be read together with school size.\n"
      "* Divisional structure is part of the data's geography; interpret clusters as school-level profiles that co-vary with "
      "administrative area, not as division-independent categories, and avoid inferring reporting error from concentration alone.\n"
      "* Refits, not the raw ARI of a single run, are the appropriate yardstick: compare each ARI above with the seed-noise "
      "floor and the random-removal controls.\n"
      "* Reviewers should check the numbers above before adopting these sentences; the report is generated mechanically.\n")
    w("## Distinguishing the sensitivities\n"
      "Sample selection (Experiment E, fixed-prior columns; G fixed-prior columns), zero-prior (rebuilt minus fixed), and clustering "
      "(K-Means refit noise, via the seed floor) are reported separately; Experiment D is weight sensitivity only.\n")
    w(f"\nRuntime: {R['runtime']} s.\n")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())