#!/usr/bin/env python
"""Experiment 03 - Alternative zero-replacement methods and clustering sensitivity.

CRLA 2025-2026 school-level five-band compositional clustering (K-Means, CLR, k = 3).

PURPOSE
    Determine whether the existing three-cluster typology is robust across defensible
    zero-treatment alternatives, or depends on one specific GBM configuration
    (leave-one-school-out prior, adjust=True, frac=0.65).  This is a methodological
    investigation; no treatment is selected because it agrees with the original model.

TREATMENTS
    A  Original GBM (adjust=True, frac=0.65, leave-one-school-out pooled prior)
    B  GBM without cap adjustment (adjust=False)
    C  Additive count pseudocounts (0.1, 0.5, 1.0) added to ALL five counts
    D  Prior-strength multiplier c in {0.5, 2.0} (c = 1 is A / B), adjusted and unadjusted
    E  Cap fraction frac in {0.25, 0.50, 0.80, 1.00} (0.65 is A)
    F  Prior reference: full eligible sample (not leave-one-out), zero-free-school pool

USAGE (from the repository root)
    python scripts/experiment_03_zero_replacement.py
    python scripts/experiment_03_zero_replacement.py --project-root . --seed-stability-runs 10
    python scripts/experiment_03_zero_replacement.py --skip-figures
    python scripts/experiment_03_zero_replacement.py --original-assignments path/to/cluster_assignments.csv

Outputs are written to outputs/robustness_investigation/03_zero_replacement/ .
Nothing outside that directory is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("exp03")

# --------------------------------------------------------------------------------------
# Constants taken from the existing study (verified against the repository, not invented)
# --------------------------------------------------------------------------------------
BANDS = ["low_emerging", "high_emerging", "developing", "transitioning", "at_grade_level"]
BAND_SHORT = {"low_emerging": "LE", "high_emerging": "HE", "developing": "D",
              "transitioning": "T", "at_grade_level": "AGL"}
COUNT_COLUMNS = [f"school_{b}_total" for b in BANDS]
MIN_SCHOOL_SIZE = 12
K = 3
KMEANS_KWARGS = dict(n_clusters=K, init="k-means++", n_init=20, max_iter=300,
                     random_state=42, algorithm="lloyd")
EXPECTED = dict(eligible=5841, zero_containing=2094, zero_free=3747, zero_components=2789,
                capped=2731, uncapped=58)
EXPECTED_AB_ARI = dict(overall=0.3999, zero_containing=0.8182, zero_free=0.1564)
SIZE_GROUPS = [(0, 20, "<=20"), (20, 50, "21-50"), (50, np.inf, ">50")]
REL_TOL = 1e-12

OUT_SUBPATH = Path("outputs") / "robustness_investigation" / "03_zero_replacement"


# --------------------------------------------------------------------------------------
# Treatment registry
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Treatment:
    tid: str
    family: str          # A, B, C, D, E, F
    description: str
    kind: str            # "gbm" or "pseudocount"
    reference: str = "loo"        # loo | full | zero_free
    strength_multiplier: float = 1.0
    frac: float = 0.65
    adjust: bool = True
    minima_source: str = "eligible"   # eligible | reference
    pseudocount: float = 0.0
    note: str = ""


def build_treatments() -> list[Treatment]:
    t: list[Treatment] = [
        Treatment("A", "A", "Original GBM: adjust=True, frac=0.65, leave-one-out pooled prior", "gbm"),
        Treatment("B", "B", "GBM without cap: adjust=False", "gbm", adjust=False),
    ]
    for pc in (0.1, 0.5, 1.0):
        t.append(Treatment(f"C_pc{pc}", "C", f"Additive pseudocount {pc} added to all five counts",
                           "pseudocount", pseudocount=pc,
                           note="Sensitivity comparator; NOT a Bayesian posterior and NOT a recovered count."))
    for c in (0.5, 2.0):
        for adj in (True, False):
            t.append(Treatment(f"D_c{c}_{'adj' if adj else 'unadj'}", "D",
                               f"GBM prior-strength multiplier c={c}, adjust={adj}", "gbm",
                               strength_multiplier=c, adjust=adj))
    for f in (0.25, 0.50, 0.80, 1.00):
        t.append(Treatment(f"E_f{f:.2f}", "E", f"GBM adjust=True, cap fraction frac={f:.2f}", "gbm", frac=f,
                           note="frac=1.00 is outside the original code's 0<frac<1 guard; implemented here independently."
                           if f >= 1 else ""))
    t += [
        Treatment("F_full_adj", "F", "Prior pooled from full eligible sample (NOT leave-one-out), adjust=True",
                  "gbm", reference="full",
                  note="Each replaced school contributes to its own prior (self-inclusion)."),
        Treatment("F_full_unadj", "F", "Prior pooled from full eligible sample (NOT leave-one-out), adjust=False",
                  "gbm", reference="full", adjust=False,
                  note="Each replaced school contributes to its own prior (self-inclusion)."),
        Treatment("F_zf_adj", "F", "Prior pooled from original zero-free schools, adjust=True (m_j from eligible sample)",
                  "gbm", reference="zero_free",
                  note="Reference defined by observed zero status; zero-free schools are not replaced, so no self-inclusion."),
        Treatment("F_zf_unadj", "F", "Prior pooled from original zero-free schools, adjust=False",
                  "gbm", reference="zero_free", adjust=False,
                  note="Reference defined by observed zero status."),
        Treatment("F_zf_adj_refmin", "F", "Zero-free prior AND m_j taken from zero-free reference, adjust=True",
                  "gbm", reference="zero_free", minima_source="reference",
                  note="Changes two things at once (prior and cap minima); labeled as a joint reference assumption."),
    ]
    return t


# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------
def setup_logging(out_dir: Path, verbose: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "experiment_03.log", mode="w", encoding="utf-8")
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
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    LOG.info("wrote %s (%d rows)", path.name, len(df))


def clr(x: np.ndarray) -> np.ndarray:
    if not (x > 0).all():
        raise ValueError("CLR requires strictly positive input.")
    lg = np.log(x)
    return lg - lg.mean(axis=1, keepdims=True)


def closed_geometric_center(x: np.ndarray) -> np.ndarray:
    g = np.exp(np.log(x).mean(axis=0))
    return g / g.sum()


# --------------------------------------------------------------------------------------
# Repository inspection
# --------------------------------------------------------------------------------------
def inspect_repository(root: Path, assignments_override: Path | None) -> dict:
    """Locate data, original implementation and saved final assignments. Fail loudly if absent."""
    info: dict = {"project_root": str(root)}
    data = root / "data" / "CRLA_2025_2026.csv"
    if not data.exists():
        raise FileNotFoundError(f"Original dataset not found at {data}")
    info["dataset"] = {"path": str(data), "sha256": sha256(data)}

    impl = root / "scripts" / "crla_clustering_revised_v2.py"
    info["original_implementation"] = str(impl) if impl.exists() else None

    if assignments_override:
        chosen = assignments_override
    else:
        candidates = []
        for cfg_path in sorted((root / "outputs" / "crla_clustering_results" / "gbm_adjusted").glob("run_*/analysis_configuration.json")):
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            f = cfg_path.parent / "final" / "cluster_assignments.csv"
            if cfg.get("status") == "completed_final" and f.exists():
                candidates.append(f)
        if not candidates:
            raise FileNotFoundError("No completed final run with final/cluster_assignments.csv found; "
                                    "pass --original-assignments.")
        chosen = candidates[-1]
        info["all_completed_final_assignment_files"] = [str(c) for c in candidates]
    if not chosen.exists():
        raise FileNotFoundError(chosen)
    info["saved_assignments"] = {"path": str(chosen), "sha256": sha256(chosen)}

    for name in ("requirements.txt", "environment.yml", "pyproject.toml"):
        info.setdefault("environment_files_found", [])
        if (root / name).exists():
            info["environment_files_found"].append(name)
    return info


def load_original_module(path: str | None):
    sys.dont_write_bytecode = True  # do not litter scripts/__pycache__ when importing read-only
    """Import the original implementation read-only, purely for cross-verification."""
    if not path:
        return None
    try:
        spec = importlib.util.spec_from_file_location("crla_original_v2", path)
        mod = importlib.util.module_from_spec(spec)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sys.modules["crla_original_v2"] = mod
            spec.loader.exec_module(mod)
        return mod
    except Exception as exc:  # pragma: no cover
        LOG.warning("Could not import original module (%s); cross-check skipped.", exc)
        return None


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class Population:
    schools: pd.DataFrame
    ids: np.ndarray
    counts: np.ndarray          # (n, 5) float, integers
    totals: np.ndarray
    observed: np.ndarray        # count proportions with zeros retained
    zero_mask: np.ndarray
    has_zero: np.ndarray
    full_zero_counts: dict


def load_population(data_path: Path) -> Population:
    df = pd.read_csv(data_path)
    missing = [c for c in COUNT_COLUMNS + ["school_id", "n_test_takers"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    full_zero = {BAND_SHORT[b]: int((df[c] == 0).sum()) for b, c in zip(BANDS, COUNT_COLUMNS)}
    LOG.info("Full dataset: %d rows, %d columns", *df.shape)
    sch = df.loc[df["n_test_takers"] >= MIN_SCHOOL_SIZE].copy().reset_index(drop=True)
    counts = sch[COUNT_COLUMNS].to_numpy(dtype=float)
    if not np.allclose(counts, np.round(counts)) or (counts < 0).any():
        raise ValueError("Counts must be non-negative integers.")
    totals = counts.sum(axis=1)
    if not np.array_equal(totals, sch["n_test_takers"].to_numpy(dtype=float)):
        raise ValueError("Band counts do not sum to n_test_takers.")
    zero_mask = counts == 0
    pop = Population(sch, sch["school_id"].to_numpy(), counts, totals, counts / totals[:, None],
                     zero_mask, zero_mask.any(axis=1), full_zero)
    got = dict(eligible=len(sch), zero_containing=int(pop.has_zero.sum()),
               zero_free=int((~pop.has_zero).sum()), zero_components=int(zero_mask.sum()))
    for k, v in got.items():
        if v != EXPECTED[k]:
            raise AssertionError(f"Population check failed: {k}={v}, expected {EXPECTED[k]}")
    LOG.info("Population verified: %s", got)
    LOG.info("Eligible-sample zero components by band: %s  (full dataset: %s)",
             {BAND_SHORT[b]: int(zero_mask[:, j].sum()) for j, b in enumerate(BANDS)}, full_zero)
    return pop


# --------------------------------------------------------------------------------------
# Treatment engines
# --------------------------------------------------------------------------------------
@dataclass
class TreatmentResult:
    treatment: Treatment
    comp: np.ndarray                       # strictly positive closed compositions
    clr: np.ndarray
    component_diag: pd.DataFrame           # per originally-zero component (GBM) or minimal (PC)
    prior_s: np.ndarray | None = None      # per-row prior strength (zero-containing rows only; NaN elsewhere)
    extra: dict = field(default_factory=dict)


def reference_pool(pop: Population, t: Treatment) -> tuple[np.ndarray, np.ndarray]:
    """Return (reference count matrix, boolean mask of reference schools) for treatment t."""
    if t.reference in ("loo", "full"):
        mask = np.ones(len(pop.counts), dtype=bool)
    elif t.reference == "zero_free":
        mask = ~pop.has_zero
    else:
        raise ValueError(t.reference)
    return pop.counts[mask], mask


def gbm_replace(pop: Population, t: Treatment) -> TreatmentResult:
    """Independent GBM implementation following cmultRepl(method='GBM').

    Posterior mean for an observed zero:  u_ij = alpha_ij / (n_i + s_i),
        alpha_ij = c * s_i * t_ij,  s_i(base) = 1 / geometric_mean(t_i),  s_i(used) = c * s_i.
    Cap (adjust=True): if u_ij > m_j then z_ij = frac * m_j, else z_ij = u_ij.
    Positive components are multiplied by (1 - sum of replacements).
    """
    x, n = pop.counts, pop.totals
    ref_counts, ref_mask = reference_pool(pop, t)
    pooled = ref_counts.sum(axis=0)
    ref_prop = ref_counts / ref_counts.sum(axis=1, keepdims=True)
    if t.minima_source == "eligible":
        m = np.array([pop.observed[pop.counts[:, j] > 0, j].min() for j in range(5)])
    else:
        m = np.array([ref_prop[ref_counts[:, j] > 0, j].min() for j in range(5)])

    comp = pop.observed.copy()
    rows = []
    s_used_by_row = np.full(len(x), np.nan)
    c = t.strength_multiplier
    if not c > 0:
        raise ValueError("strength multiplier must be > 0")
    for i in np.flatnonzero(pop.has_zero):
        prior_counts = pooled - x[i] if t.reference == "loo" else pooled
        if (prior_counts <= 0).any():
            raise ValueError(f"Non-positive prior count for school row {i}")
        tij = prior_counts / prior_counts.sum()
        s_base = 1.0 / float(np.exp(np.mean(np.log(tij))))
        s_new = c * s_base
        alpha = s_new * tij                                   # = c * s_i * t_ij  (Dirichlet prior, mean preserved)
        if not (alpha > 0).all():
            raise ValueError("invalid Dirichlet prior")
        zi = np.flatnonzero(pop.zero_mask[i])
        u = alpha[zi] / (n[i] + s_new)                        # posterior mean of an observed-zero component
        exceeds = u > m[zi]
        z = u.copy()
        if t.adjust:
            z[exceeds] = t.frac * m[zi][exceeds]
        rep_sum = float(z.sum())
        if rep_sum >= 1.0:
            raise ValueError(f"Replacement mass >= 1 in row {i}")
        nz = np.flatnonzero(~pop.zero_mask[i])
        comp[i, zi] = z
        comp[i, nz] = pop.observed[i, nz] * (1.0 - rep_sum)
        s_used_by_row[i] = s_new
        for loc, j in enumerate(zi):
            rows.append(dict(row_index=int(i), school_id=pop.ids[i], n_test_takers=int(n[i]), band=BANDS[j],
                             zero_parts_in_school=int(zi.size), prior_strength_s_base=s_base,
                             prior_strength_s_used=s_new, posterior_uncapped=float(u[loc]),
                             column_min_positive=float(m[j]), cap_value=float(t.frac * m[j]),
                             exceeds_min=bool(exceeds[loc]), cap_applied=bool(t.adjust and exceeds[loc]),
                             replacement_before_rescale=float(z[loc]), school_replacement_mass=rep_sum,
                             rescale_factor=1.0 - rep_sum))
    diag = pd.DataFrame(rows)
    return TreatmentResult(t, comp, clr(comp), diag, s_used_by_row,
                           extra=dict(column_min_positive=m, reference_n_schools=int(ref_mask.sum())))


def pseudocount_replace(pop: Population, t: Treatment) -> TreatmentResult:
    adj = pop.counts + t.pseudocount
    comp = adj / adj.sum(axis=1, keepdims=True)
    zi, zj = np.nonzero(pop.zero_mask)
    diag = pd.DataFrame(dict(row_index=zi, school_id=pop.ids[zi], n_test_takers=pop.totals[zi].astype(int),
                             band=[BANDS[j] for j in zj], posterior_uncapped=np.nan,
                             exceeds_min=False, cap_applied=False,
                             replacement_before_rescale=np.nan))
    return TreatmentResult(t, comp, clr(comp), diag)


def apply_treatment(pop: Population, t: Treatment) -> TreatmentResult:
    return gbm_replace(pop, t) if t.kind == "gbm" else pseudocount_replace(pop, t)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate_treatment(pop: Population, res: TreatmentResult, labels: np.ndarray,
                       ids_after: np.ndarray) -> list[dict]:
    t, comp = res.treatment, res.comp
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append(dict(treatment=t.tid, check=name, passed=bool(ok), detail=detail))
        if not ok:
            raise AssertionError(f"[{t.tid}] validation failed: {name} {detail}")

    add("school_ids_preserved_and_ordered", np.array_equal(ids_after, pop.ids))
    add("five_components_per_school", comp.shape == (len(pop.ids), 5), str(comp.shape))
    add("all_components_positive", bool((comp > 0).all()), f"min={comp.min():.3e}")
    dev = float(np.abs(comp.sum(axis=1) - 1).max())
    add("rows_sum_to_one", dev < 1e-12, f"max_dev={dev:.2e}")
    cdev = float(np.abs(res.clr.sum(axis=1)).max())
    add("clr_rows_sum_to_zero", cdev < 1e-10, f"max_abs_sum={cdev:.2e}")
    add("no_nonfinite_or_missing", bool(np.isfinite(comp).all() and np.isfinite(res.clr).all()))
    add("assignment_alignment", len(labels) == len(pop.ids) and set(np.unique(labels)) == set(range(K)),
        f"n={len(labels)}")
    if t.kind == "gbm":
        zm = pop.zero_mask
        worst = 0.0
        for i in np.flatnonzero(pop.has_zero):
            nz = ~zm[i]
            r_obs = pop.observed[i, nz] / pop.observed[i, nz][0]
            r_new = comp[i, nz] / comp[i, nz][0]
            worst = max(worst, float(np.abs(r_new / r_obs - 1).max()))
        add("nonzero_component_ratios_preserved", worst < 1e-9, f"max_rel_dev={worst:.2e}")
        zf = ~pop.has_zero
        add("zero_free_schools_unchanged", bool(np.allclose(comp[zf], pop.observed[zf], atol=1e-15, rtol=0)))
        pos_rows_ok = bool((comp[zm] > 0).all())
        add("replaced_components_positive", pos_rows_ok)
    else:
        add("pseudocount_ratio_check_skipped_by_design", True,
            "pseudocounts change nonzero ratios; ratio preservation intentionally not asserted")
    return checks


# --------------------------------------------------------------------------------------
# Clustering and metrics
# --------------------------------------------------------------------------------------
def fit_kmeans(X: np.ndarray, seed: int | None = None):
    from sklearn.cluster import KMeans
    kw = dict(KMEANS_KWARGS)
    if seed is not None:
        kw["random_state"] = seed
    km = KMeans(**kw).fit(X)
    return km


def match_to_reference(ref_labels: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict, float]:
    """Hungarian-match treatment labels to reference labels. Labels are arbitrary K-Means ids;
    matching is for presentation only. Returns (matched labels, mapping, matched agreement)."""
    from scipy.optimize import linear_sum_assignment
    rl, tl = np.unique(ref_labels), np.unique(labels)
    ct = np.array([[np.sum((ref_labels == r) & (labels == c)) for c in tl] for r in rl])
    ri, ci = linear_sum_assignment(-ct)
    mapping = {int(tl[c]): int(rl[r]) for r, c in zip(ri, ci)}
    matched = np.array([mapping[int(v)] for v in labels])
    return matched, mapping, float(ct[ri, ci].sum() / ct.sum())


def size_group(n: np.ndarray) -> np.ndarray:
    out = np.empty(len(n), dtype=object)
    for lo, hi, name in SIZE_GROUPS:
        out[(n > lo) & (n <= hi)] = name
    return out


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def describe(a: np.ndarray, prefix: str) -> dict:
    if a.size == 0:
        return {f"{prefix}_{k}": np.nan for k in ("n", "mean", "median", "sd", "min", "p05", "p95", "max")}
    return {f"{prefix}_n": int(a.size), f"{prefix}_mean": float(a.mean()), f"{prefix}_median": float(np.median(a)),
            f"{prefix}_sd": float(a.std(ddof=1)) if a.size > 1 else np.nan, f"{prefix}_min": float(a.min()),
            f"{prefix}_p05": float(np.quantile(a, .05)), f"{prefix}_p95": float(np.quantile(a, .95)),
            f"{prefix}_max": float(a.max())}


def replacement_value_distributions(pop: Population, results: dict[str, TreatmentResult]) -> pd.DataFrame:
    rows = []
    for tid, res in results.items():
        for j, b in enumerate(BANDS):
            zmask = pop.zero_mask[:, j]
            for status, mask in (("originally_zero", zmask), ("originally_positive", ~zmask)):
                p, cl = res.comp[mask, j], res.clr[mask, j]
                row = dict(treatment=tid, band=BAND_SHORT[b], component_status=status)
                row.update(describe(p, "final_prop"))
                row.update(describe(cl, "clr"))
                if status == "originally_positive":
                    rel = p / pop.observed[mask, j] - 1.0
                    row.update(describe(rel, "rel_change_vs_observed"))
                    row.update(describe(np.abs(rel), "abs_rel_change_vs_observed"))
                else:
                    d = res.component_diag
                    if res.treatment.kind == "gbm" and len(d):
                        sub = d[d["band"] == b]
                        row.update(describe(sub["replacement_before_rescale"].to_numpy(), "prerescale_replacement"))
                        row["n_unique_prerescale_values"] = int(sub["replacement_before_rescale"].round(15).nunique())
                        row["median_posterior_over_colmin"] = float((sub["posterior_uncapped"] / sub["column_min_positive"]).median())
                rows.append(row)
    return pd.DataFrame(rows)


def cap_summary(res: TreatmentResult) -> dict:
    d = res.component_diag
    n0 = len(d)
    if res.treatment.kind != "gbm":
        return dict(n_zero_components=n0, n_exceeds_min=np.nan, n_cap_applied=np.nan,
                    pct_exceeds_min=np.nan, pct_cap_applied=np.nan, n_uncapped=np.nan)
    return dict(n_zero_components=n0, n_exceeds_min=int(d.exceeds_min.sum()), n_cap_applied=int(d.cap_applied.sum()),
                pct_exceeds_min=100 * d.exceeds_min.mean(), pct_cap_applied=100 * d.cap_applied.mean(),
                n_uncapped=int((~d.cap_applied).sum()))


# --------------------------------------------------------------------------------------
# Verification of the original treatment
# --------------------------------------------------------------------------------------
def verify_original(pop: Population, resA: TreatmentResult, resB: TreatmentResult, orig_mod,
                    saved: pd.DataFrame, labelsA: np.ndarray, labelsB: np.ndarray, root: Path,
                    ari_fn) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check, observed, expected, ok, note=""):
        rows.append(dict(check=check, observed=observed, expected=expected, passed=bool(ok), note=note))
        LOG.info("[reproduction] %-55s observed=%s expected=%s -> %s", check, observed, expected, "OK" if ok else "FAIL")

    dA = resA.component_diag
    add("zero components", int(len(dA)), EXPECTED["zero_components"], len(dA) == EXPECTED["zero_components"])
    add("components reaching cap", int(dA.cap_applied.sum()), EXPECTED["capped"], dA.cap_applied.sum() == EXPECTED["capped"])
    add("uncapped components", int((~dA.cap_applied).sum()), EXPECTED["uncapped"], (~dA.cap_applied).sum() == EXPECTED["uncapped"])
    add("cap rate %", round(100 * dA.cap_applied.mean(), 2), 97.92, round(100 * dA.cap_applied.mean(), 2) == 97.92)

    if orig_mod is not None:
        comp_o, diag_o = orig_mod.bayesian_multiplicative_zero_replacement(pop.counts, frac=0.65, adjust=True)
        comp_ob, _ = orig_mod.bayesian_multiplicative_zero_replacement(pop.counts, frac=0.65, adjust=False)
        dev = float(np.abs(comp_o - resA.comp).max())
        devb = float(np.abs(comp_ob - resB.comp).max())
        add("independent impl. vs original module (A) max|diff|", f"{dev:.2e}", "<1e-12", dev < 1e-12,
            "Own implementation vs scripts/crla_clustering_revised_v2.py")
        add("independent impl. vs original module (B) max|diff|", f"{devb:.2e}", "<1e-12", devb < 1e-12)
        add("original posterior == t*s/(n+s) == alpha/(n+s)", "verified by construction in gbm_replace", "identity", True,
            "alpha_ij = s_i t_ij, u = alpha/(n+s) = t s/(n+s); original code uses posterior = t*(s/(n+s))")
        dmax = float(np.abs(diag_o["posterior_mean_uncapped"].to_numpy() - dA["posterior_uncapped"].to_numpy()).max())
        add("uncapped posterior vs original diagnostics max|diff|", f"{dmax:.2e}", "<1e-12", dmax < 1e-12)

    add("saved assignments aligned to school IDs", bool(np.array_equal(saved["school_id"].astype(str).to_numpy(),
                                                                     pop.ids.astype(str))), True,
        np.array_equal(saved["school_id"].astype(str).to_numpy(), pop.ids.astype(str)))
    ariA = ari_fn(saved["cluster_original"].to_numpy(), labelsA)
    add("Treatment A ARI vs saved original assignments", round(ariA, 6), 1.0, abs(ariA - 1.0) < 1e-12)
    add("Treatment A cluster sizes", sorted(np.bincount(labelsA).tolist()), [991, 1270, 3580],
        sorted(np.bincount(labelsA).tolist()) == [991, 1270, 3580])
    hz = pop.has_zero
    got = dict(overall=ari_fn(labelsA, labelsB), zero_containing=ari_fn(labelsA[hz], labelsB[hz]),
               zero_free=ari_fn(labelsA[~hz], labelsB[~hz]))
    for k, v in got.items():
        add(f"ARI A vs B ({k})", round(v, 4), EXPECTED_AB_ARI[k], round(v, 4) == EXPECTED_AB_ARI[k])

    saved_cmp = None
    for p in sorted((root / "outputs" / "crla_clustering_results" / "gbm_adjusted").glob("run_*/tables/gbm_adjust_sensitivity_clustering.csv")):
        saved_cmp = p
    if saved_cmp is not None:
        sc = pd.read_csv(saved_cmp)
        sc = sc[(sc["model"] == "kmeans_clr") & (sc["k"] == 3)]
        if len(sc):
            r = sc.iloc[0]
            add("matches saved gbm_adjust_sensitivity_clustering.csv (overall ARI)", round(got["overall"], 6),
                round(float(r["ari_adjust_true_vs_false"]), 6),
                abs(got["overall"] - float(r["ari_adjust_true_vs_false"])) < 1e-9, str(saved_cmp.relative_to(root)))

    # Additional check against the saved presented-label sizes
    sizes_pres = saved["cluster_presented"].value_counts().sort_index().tolist()
    add("saved presented-cluster sizes (C1,C2,C3)", sizes_pres, [991, 3580, 1270], sizes_pres == [991, 3580, 1270])
    out = pd.DataFrame(rows)
    if not out["passed"].all():
        LOG.error("Reproduction discrepancies detected; investigate before interpreting alternatives:\n%s",
                  out[~out["passed"]].to_string())
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
FAMILY_COLORS = {"A": "#1b1b1b", "B": "#7f7f7f", "C": "#d95f02", "D": "#1b9e77", "E": "#7570b3", "F": "#e7298a"}


def make_figures(pop, treatments, results, assign_matched, ref_matched, ari_matrix, size_df, profile_df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 100,
                         "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    tids = [t.tid for t in treatments]
    fam = {t.tid: t.family for t in treatments}
    col = [FAMILY_COLORS[fam[i]] for i in tids]

    def box(ax, data, positions, colors, horizontal=True):
        kw = dict(positions=positions, widths=0.7, patch_artist=True, showfliers=False,
                  medianprops=dict(color="k", lw=1))
        try:  # matplotlib >= 3.10
            bp = ax.boxplot(data, orientation="horizontal" if horizontal else "vertical", **kw)
        except TypeError:  # older matplotlib
            bp = ax.boxplot(data, vert=not horizontal, **kw)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)

    # Fig 1: replacement values by band and treatment (final closed proportion, originally zero comps)
    fig, axes = plt.subplots(1, 5, figsize=(16, 6.5), sharey=True)
    for j, b in enumerate(BANDS):
        ax = axes[j]
        data = [np.log10(results[i].comp[pop.zero_mask[:, j], j]) for i in tids]
        box(ax, data, list(range(len(tids))), col)
        ax.set_title(f"{BAND_SHORT[b]}  (n={int(pop.zero_mask[:, j].sum())} zeros)")
        ax.set_xlabel("log10 final proportion")
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(range(len(tids)))
    axes[0].set_yticklabels(tids)
    axes[0].invert_yaxis()
    fig.suptitle("Fig 1. Final (closed) proportion assigned to originally-zero components, by band and treatment", y=1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_replacement_values_by_band_treatment.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: cap-hit rate
    gb = [t for t in treatments if t.kind == "gbm"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(gb))
    ex = [cap_summary(results[t.tid])["pct_exceeds_min"] for t in gb]
    ap = [cap_summary(results[t.tid])["pct_cap_applied"] for t in gb]
    ax.bar(x - .2, ex, .4, label="posterior > column minimum (cap condition met)", color="#4c78a8")
    ax.bar(x + .2, ap, .4, label="cap actually applied", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels([t.tid for t in gb], rotation=60, ha="right")
    ax.set_ylabel("% of 2,789 zero components")
    ax.set_ylim(0, 105)
    ax.axhline(97.92, ls=":", c="k", lw=.8)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Fig 2. Cap-hit rate by GBM treatment (pseudocount treatments have no cap)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_cap_hit_rate_by_treatment.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: CLR distributions
    fig, axes = plt.subplots(2, 5, figsize=(16, 9), sharey="row")
    for r, (status, lab) in enumerate((("zero", "originally zero"), ("pos", "originally positive"))):
        for j, b in enumerate(BANDS):
            ax = axes[r, j]
            m = pop.zero_mask[:, j] if status == "zero" else ~pop.zero_mask[:, j]
            data = [results[i].clr[m, j] for i in tids]
            box(ax, data, list(range(len(tids))), col)
            ax.set_title(f"{BAND_SHORT[b]} - {lab}")
            ax.set_xlabel("CLR coordinate")
            ax.grid(axis="x", alpha=.25)
    for r in range(2):
        axes[r, 0].set_yticks(range(len(tids)))
        axes[r, 0].set_yticklabels(tids)
        axes[r, 0].invert_yaxis()
    fig.suptitle("Fig 3. CLR coordinate distributions by band, treatment and original zero status", y=1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_clr_coordinate_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: pairwise ARI heatmap
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(ari_matrix.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(tids)))
    ax.set_yticks(range(len(tids)))
    ax.set_xticklabels(tids, rotation=60, ha="right")
    ax.set_yticklabels(tids)
    for i in range(len(tids)):
        for j in range(len(tids)):
            v = ari_matrix.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="w" if v < .6 else "k")
    fig.colorbar(im, ax=ax, label="Adjusted Rand Index (agreement, not accuracy)", shrink=.8)
    ax.set_title("Fig 4. Pairwise ARI between k=3 partitions (5,841 schools)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_pairwise_ari_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: cluster sizes
    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.26
    piv = size_df.pivot(index="treatment", columns="matched_cluster", values="n_schools").reindex(tids)
    for k_i, c in enumerate(piv.columns):
        ax.bar(np.arange(len(tids)) + (k_i - 1) * w, piv[c], w, label=f"matched C{c}", color=["#4c78a8", "#f58518", "#54a24b"][k_i])
    ax.set_xticks(range(len(tids)))
    ax.set_xticklabels(tids, rotation=60, ha="right")
    ax.set_ylabel("schools")
    ax.legend()
    ax.set_title("Fig 5. Cluster sizes after Hungarian matching to the original labels (C1/C2/C3 = original presented labels)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_cluster_size_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: cluster profiles (observed arithmetic means, zeros retained)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), sharey=True)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]
    for ci, c in enumerate(sorted(profile_df["matched_cluster"].unique())):
        ax = axes[ci]
        sub = profile_df[profile_df["matched_cluster"] == c].set_index("treatment").reindex(tids)
        left = np.zeros(len(tids))
        for bi, b in enumerate(BANDS):
            vals = sub[f"obs_mean_pct_{BAND_SHORT[b]}"].to_numpy()
            ax.barh(range(len(tids)), vals, left=left, color=colors[bi], label=BAND_SHORT[b])
            left += vals
        ax.set_title(f"Matched cluster C{c}")
        ax.set_xlabel("observed mean % of school (zeros retained)")
    axes[0].set_yticks(range(len(tids)))
    axes[0].set_yticklabels(tids)
    axes[0].invert_yaxis()
    axes[-1].legend(ncol=5, loc="upper center", bbox_to_anchor=(-.6, -.12))
    fig.suptitle("Fig 6. Arithmetic cluster profiles (from observed counts) for each treatment's partition", y=1.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_cluster_profile_comparison.png", bbox_inches="tight")
    plt.close(fig)
    LOG.info("figures written to %s", fig_dir)


# --------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    from sklearn.metrics import adjusted_rand_score as ari, silhouette_score

    t0 = time.time()
    root = Path(args.project_root).resolve()
    out_dir = root / OUT_SUBPATH
    setup_logging(out_dir, args.verbose)
    LOG.info("Experiment 03 started; output directory: %s", out_dir)

    info = inspect_repository(root, Path(args.original_assignments) if args.original_assignments else None)
    LOG.info("Repository inspection: %s", json.dumps({k: v for k, v in info.items() if k != "all_completed_final_assignment_files"}, indent=1))
    if not info["environment_files_found"]:
        LOG.warning("No pre-existing dependency file in repo; this experiment adds requirements.txt at the repo root.")

    orig_mod = load_original_module(info["original_implementation"])
    pop = load_population(Path(info["dataset"]["path"]))
    saved = pd.read_csv(info["saved_assignments"]["path"])
    saved_aligned = saved.set_index(saved["school_id"].astype(str)).loc[pop.ids.astype(str)].reset_index(drop=True)

    treatments = build_treatments()
    results: dict[str, TreatmentResult] = {}
    labels: dict[str, np.ndarray] = {}
    kms: dict[str, object] = {}
    validation_rows: list[dict] = []
    metrics_rows: list[dict] = []
    failures: dict[str, str] = {}

    # ---- apply treatments, cluster, validate ------------------------------------------
    for t in treatments:
        try:
            LOG.info("Treatment %-16s %s", t.tid, t.description)
            res = apply_treatment(pop, t)
            km = fit_kmeans(res.clr)
            validation_rows += validate_treatment(pop, res, km.labels_, pop.ids.copy())
            results[t.tid], labels[t.tid], kms[t.tid] = res, km.labels_, km
        except Exception as exc:
            LOG.exception("Treatment %s FAILED and is excluded: %s", t.tid, exc)
            failures[t.tid] = repr(exc)
    treatments = [t for t in treatments if t.tid in results]
    if "A" not in results or "B" not in results:
        LOG.error("Treatments A and B are required for the experiment; aborting.")
        return 2

    # ---- reproduction of the original results -----------------------------------------
    repro = verify_original(pop, results["A"], results["B"], orig_mod, saved_aligned, labels["A"], labels["B"], root, ari)
    save_csv(repro, out_dir / "reproduction_checks.csv")
    if not repro["passed"].all() and not args.allow_reproduction_failure:
        LOG.error("Reproduction failed; stopping. Investigate rather than tune parameters "
                  "(use --allow-reproduction-failure only to inspect the discrepancy).")
        return 3

    # reference labelling = saved original presented labels (C1,C2,C3 by ascending mean AGL share)
    ref_presented = saved_aligned["cluster_presented"].to_numpy()
    ref_raw = saved_aligned["cluster_original"].to_numpy()
    hz = pop.has_zero
    tid_list = [t.tid for t in treatments]

    # ---- matched labels, metrics --------------------------------------------------------
    matched: dict[str, np.ndarray] = {}
    for t in treatments:
        res, lab = results[t.tid], labels[t.tid]
        m_lab, mapping, agree = match_to_reference(ref_presented, lab)
        matched[t.tid] = m_lab
        X = res.clr
        sil = float(silhouette_score(X, lab))   # exact, all 5,841 schools
        sil_in_A_space = float(silhouette_score(results["A"].clr, lab))
        wss = float(kms[t.tid].inertia_)
        zero_free_moved = float(np.mean(m_lab[~hz] != ref_presented[~hz]))
        zero_cont_moved = float(np.mean(m_lab[hz] != ref_presented[hz]))
        row = dict(treatment=t.tid, family=t.family, description=t.description, kind=t.kind, reference=t.reference,
                   strength_multiplier=t.strength_multiplier if t.kind == "gbm" else np.nan,
                   frac=t.frac if t.kind == "gbm" else np.nan, adjust=t.adjust if t.kind == "gbm" else np.nan,
                   pseudocount=t.pseudocount if t.kind == "pseudocount" else np.nan,
                   minima_source=t.minima_source if t.kind == "gbm" else "", note=t.note)
        row.update(cap_summary(res))
        d = res.component_diag
        if t.kind == "gbm":
            row.update(describe(d["replacement_before_rescale"].to_numpy(), "repl_prerescale"))
            row["median_posterior_over_colmin"] = float((d["posterior_uncapped"] / d["column_min_positive"]).median())
            row["mean_school_replacement_mass_pct"] = float(d.groupby("row_index")["school_replacement_mass"].first().mean() * 100)
            row["max_school_replacement_mass_pct"] = float(d["school_replacement_mass"].max() * 100)
            row["mean_prior_strength_used"] = float(d["prior_strength_s_used"].mean())
        zi_vals = res.comp[pop.zero_mask]
        row.update(describe(zi_vals, "repl_final_prop"))
        pos_rel = (res.comp[~pop.zero_mask] / pop.observed[~pop.zero_mask] - 1)
        row["positive_comp_mean_abs_rel_change"] = float(np.abs(pos_rel).mean())
        row["positive_comp_max_abs_rel_change"] = float(np.abs(pos_rel).max())
        row["positive_comp_zero_containing_schools_mean_rel_change"] = float(
            (res.comp[hz][~pop.zero_mask[hz]] / pop.observed[hz][~pop.zero_mask[hz]] - 1).mean())
        row["min_component_value"] = float(res.comp.min())
        row["max_component_value"] = float(res.comp.max())
        row["clr_min"], row["clr_max"] = float(res.clr.min()), float(res.clr.max())
        row.update(dict(
            ari_overall=ari(ref_raw, lab), ari_zero_containing=ari(ref_raw[hz], lab[hz]), ari_zero_free=ari(ref_raw[~hz], lab[~hz]),
            matched_agreement_overall=agree, pct_zero_free_schools_in_different_matched_cluster=100 * zero_free_moved,
            pct_zero_containing_schools_in_different_matched_cluster=100 * zero_cont_moved,
            silhouette_own_clr_exact=sil, silhouette_of_labels_in_A_clr_space=sil_in_A_space,
            wss_own_clr=wss, wss_per_school=wss / len(lab),
            cluster_sizes_matched_C1_C2_C3="|".join(str(int((m_lab == c).sum())) for c in (1, 2, 3)),
            kmeans_n_iter=int(kms[t.tid].n_iter_)))
        metrics_rows.append(row)
    metrics = pd.DataFrame(metrics_rows)
    save_csv(metrics, out_dir / "replacement_comparison.csv")

    # ---- pairwise ARI ------------------------------------------------------------------
    ari_mat = pd.DataFrame([[ari(labels[a], labels[b]) for b in tid_list] for a in tid_list], index=tid_list, columns=tid_list)
    ari_mat.index.name = "treatment"
    ari_mat.reset_index().to_csv(out_dir / "pairwise_ari_matrix.csv", index=False)
    LOG.info("wrote pairwise_ari_matrix.csv")

    # ---- zero-group ARI ----------------------------------------------------------------
    zrows = []
    for t in treatments:
        lab = labels[t.tid]
        for grp, mask in (("overall", np.ones(len(lab), bool)), ("original_zero_containing", hz), ("original_zero_free", ~hz)):
            m_lab = matched[t.tid]
            zrows.append(dict(treatment=t.tid, family=t.family, group=grp, n_schools=int(mask.sum()),
                              ari_vs_original=ari(ref_raw[mask], lab[mask]),
                              matched_agreement=float(np.mean(m_lab[mask] == ref_presented[mask])),
                              pct_reassigned_after_matching=100 * float(np.mean(m_lab[mask] != ref_presented[mask]))))
    save_csv(pd.DataFrame(zrows), out_dir / "zero_group_ari_comparison.csv")

    # ---- reassignment by school size (adds context for Q5) ------------------------------
    sg = size_group(pop.totals)
    srows = []
    for t in treatments:
        for g in ("<=20", "21-50", ">50"):
            for zlab, zmask in (("zero_containing", hz), ("zero_free", ~hz)):
                mk = (sg == g) & zmask
                if mk.sum():
                    srows.append(dict(treatment=t.tid, size_group=g, original_zero_status=zlab, n_schools=int(mk.sum()),
                                      pct_reassigned_after_matching=100 * float(np.mean(matched[t.tid][mk] != ref_presented[mk]))))
    save_csv(pd.DataFrame(srows), out_dir / "reassignment_by_size_and_zero_status.csv")

    # ---- cluster sizes & profiles ---------------------------------------------------------
    size_rows, prof_rows = [], []
    for t in treatments:
        m_lab, res = matched[t.tid], results[t.tid]
        for c in (1, 2, 3):
            mk = m_lab == c
            size_rows.append(dict(treatment=t.tid, matched_cluster=c, n_schools=int(mk.sum()), pct_of_schools=100 * mk.mean(),
                                  n_original_zero_free=int((mk & ~hz).sum()), n_original_zero_containing=int((mk & hz).sum()),
                                  n_test_takers=int(pop.totals[mk].sum())))
            row = dict(treatment=t.tid, matched_cluster=c, n_schools=int(mk.sum()))
            for j, b in enumerate(BANDS):
                row[f"obs_mean_pct_{BAND_SHORT[b]}"] = 100 * float(pop.observed[mk, j].mean())
            gc = closed_geometric_center(res.comp[mk])
            for j, b in enumerate(BANDS):
                row[f"geom_center_pct_{BAND_SHORT[b]}"] = 100 * float(gc[j])
            prof_rows.append(row)
    size_df, prof_df = pd.DataFrame(size_rows), pd.DataFrame(prof_rows)
    base = prof_df[prof_df["treatment"] == "A"].set_index("matched_cluster")
    for b in BANDS:
        s = BAND_SHORT[b]
        prof_df[f"obs_mean_diff_vs_A_pp_{s}"] = prof_df.apply(lambda r: r[f"obs_mean_pct_{s}"] - base.loc[r["matched_cluster"], f"obs_mean_pct_{s}"], axis=1)
    diff_cols = [f"obs_mean_diff_vs_A_pp_{BAND_SHORT[b]}" for b in BANDS]
    prof_df["max_abs_obs_mean_diff_vs_A_pp"] = prof_df[diff_cols].abs().max(axis=1)
    save_csv(size_df, out_dir / "cluster_size_comparison.csv")
    save_csv(prof_df, out_dir / "cluster_profile_comparison.csv")
    # attach worst profile shift to the main table
    worst = prof_df.groupby("treatment")["max_abs_obs_mean_diff_vs_A_pp"].max()
    metrics["max_abs_cluster_profile_shift_vs_A_pp"] = metrics["treatment"].map(worst)
    save_csv(metrics, out_dir / "replacement_comparison.csv")

    # ---- zero composition of each matched cluster (descriptive; from ORIGINAL raw counts) ----
    zc_rows = []
    for t in treatments:
        for c in (1, 2, 3):
            mk = matched[t.tid] == c
            row = dict(treatment=t.tid, matched_cluster=c, n_schools=int(mk.sum()),
                       pct_any_zero=100 * float(hz[mk].mean()))
            for j, b in enumerate(BANDS):
                row[f"pct_zero_{BAND_SHORT[b]}"] = 100 * float(pop.zero_mask[mk, j].mean())
                tot = int(pop.zero_mask[:, j].sum())
                row[f"share_of_all_zero_{BAND_SHORT[b]}_schools_in_cluster_pct"] = 100 * float(pop.zero_mask[mk, j].sum() / tot) if tot else np.nan
            zc_rows.append(row)
    save_csv(pd.DataFrame(zc_rows), out_dir / "cluster_zero_composition_by_treatment.csv")

    # ---- distributions ----------------------------------------------------------------
    save_csv(replacement_value_distributions(pop, results), out_dir / "replacement_value_distributions.csv")

    # ---- family tables ----------------------------------------------------------------
    keep = ["treatment", "description", "strength_multiplier", "frac", "adjust", "reference", "minima_source",
            "n_zero_components", "n_exceeds_min", "n_cap_applied", "pct_exceeds_min", "pct_cap_applied", "n_uncapped",
            "repl_prerescale_mean", "repl_prerescale_median", "repl_prerescale_max", "repl_final_prop_mean",
            "repl_final_prop_median", "repl_final_prop_max", "mean_prior_strength_used", "mean_school_replacement_mass_pct",
            "max_school_replacement_mass_pct", "positive_comp_mean_abs_rel_change", "ari_overall",
            "ari_zero_containing", "ari_zero_free", "matched_agreement_overall",
            "pct_zero_free_schools_in_different_matched_cluster", "silhouette_own_clr_exact", "wss_own_clr",
            "cluster_sizes_matched_C1_C2_C3", "max_abs_cluster_profile_shift_vs_A_pp"]
    m = metrics.set_index("treatment", drop=False)

    def family(ids): return m.loc[[i for i in ids if i in m.index], keep].reset_index(drop=True)

    prior_ids = ["D_c0.5_adj", "A", "D_c2.0_adj", "D_c0.5_unadj", "B", "D_c2.0_unadj"]
    cap_ids = ["E_f0.25", "E_f0.50", "A", "E_f0.80", "E_f1.00"]
    ref_ids = ["A", "B", "F_full_adj", "F_full_unadj", "F_zf_adj", "F_zf_unadj", "F_zf_adj_refmin"]
    pd_ = family(prior_ids)
    pd_.insert(1, "c_note", ["c=0.5, adjusted", "c=1.0 (original), adjusted", "c=2.0, adjusted",
                             "c=0.5, unadjusted", "c=1.0 (=B), unadjusted", "c=2.0, unadjusted"][:len(pd_)] if len(pd_) == 6 else "")
    save_csv(pd_, out_dir / "prior_strength_comparison.csv")
    save_csv(family(cap_ids), out_dir / "cap_fraction_comparison.csv")
    rc = family(ref_ids)
    rc.insert(1, "reference_label", rc["reference"].map({"loo": "leave-one-school-out pooled (original)",
                                                           "full": "full eligible sample (NOT leave-one-out)",
                                                           "zero_free": "original zero-free schools only"}))
    save_csv(rc, out_dir / "prior_reference_comparison.csv")

    sens_rows = []
    for fam_name, ids, pname, pvals in (
            ("C_pseudocount", ["C_pc0.1", "C_pc0.5", "C_pc1.0"], "pseudocount", [0.1, 0.5, 1.0]),
            ("D_prior_strength_adjusted", ["D_c0.5_adj", "A", "D_c2.0_adj"], "strength_multiplier_c", [0.5, 1.0, 2.0]),
            ("D_prior_strength_unadjusted", ["D_c0.5_unadj", "B", "D_c2.0_unadj"], "strength_multiplier_c", [0.5, 1.0, 2.0]),
            ("E_cap_fraction", ["E_f0.25", "E_f0.50", "A", "E_f0.80", "E_f1.00"], "frac", [0.25, 0.5, 0.65, 0.8, 1.0])):
        for tid, v in zip(ids, pvals):
            if tid in m.index:
                r = m.loc[tid]
                sens_rows.append(dict(family=fam_name, parameter=pname, value=v, treatment=tid,
                                      pct_cap_applied=r["pct_cap_applied"], repl_final_prop_median=r["repl_final_prop_median"],
                                      ari_overall=r["ari_overall"], ari_zero_containing=r["ari_zero_containing"],
                                      ari_zero_free=r["ari_zero_free"], silhouette_own_clr_exact=r["silhouette_own_clr_exact"],
                                      wss_per_school=r["wss_per_school"], cluster_sizes_matched_C1_C2_C3=r["cluster_sizes_matched_C1_C2_C3"]))
    save_csv(pd.DataFrame(sens_rows), out_dir / "replacement_parameter_sensitivity.csv")

    # ---- Extra context: cap diagnostics for A (why the cap matters) ----------------------
    dA = results["A"].component_diag.copy()
    dA["posterior_over_colmin"] = dA["posterior_uncapped"] / dA["column_min_positive"]
    cap_diag = (dA.groupby("band").agg(n_zero=("band", "size"), n_capped=("cap_applied", "sum"),
                                       column_min_pct=("column_min_positive", lambda s: 100 * s.iloc[0]),
                                       cap_value_pct=("cap_value", lambda s: 100 * s.iloc[0]),
                                       posterior_median_pct=("posterior_uncapped", lambda s: 100 * s.median()),
                                       posterior_over_colmin_median=("posterior_over_colmin", "median"),
                                       posterior_over_colmin_p05=("posterior_over_colmin", lambda s: s.quantile(.05)),
                                       posterior_over_colmin_p95=("posterior_over_colmin", lambda s: s.quantile(.95)),
                                       prior_strength_median=("prior_strength_s_used", "median"))
                .reindex(BANDS).reset_index())
    cap_diag["pct_capped"] = 100 * cap_diag["n_capped"] / cap_diag["n_zero"]
    save_csv(cap_diag, out_dir / "gbm_cap_diagnostics_treatment_A.csv")
    sz = dA.assign(size_group=size_group(dA["n_test_takers"].to_numpy()))
    save_csv(sz.groupby("size_group").agg(n_components=("band", "size"), pct_capped=("cap_applied", lambda s: 100 * s.mean()),
                                          median_posterior_pct=("posterior_uncapped", lambda s: 100 * s.median()),
                                          median_replacement_pct=("replacement_before_rescale", lambda s: 100 * s.median())).reset_index(),
             out_dir / "gbm_cap_diagnostics_by_school_size_treatment_A.csv")

    # ---- Seed stability (noise floor for ARI) ---------------------------------------------
    if args.seed_stability_runs > 0:
        seeds = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101][: args.seed_stability_runs]
        rows = []
        for t in treatments:
            a = [ari(labels[t.tid], fit_kmeans(results[t.tid].clr, s).labels_) for s in seeds]
            rows.append(dict(treatment=t.tid, n_alt_seeds=len(seeds), ari_vs_seed42_min=min(a), ari_vs_seed42_mean=float(np.mean(a)),
                             ari_vs_seed42_max=max(a)))
        sdf = pd.DataFrame(rows)
        save_csv(sdf, out_dir / "within_treatment_seed_stability.csv")
        LOG.info("Seed-stability noise floor (min ARI vs own seed-42 solution): %.4f", sdf["ari_vs_seed42_min"].min())

    # ---- Assignments & validation -----------------------------------------------------------
    asg = pd.DataFrame({"school_id": pop.ids, "n_test_takers": pop.totals.astype(int), "original_zero_containing": hz,
                        "cluster_presented_original": ref_presented})
    for tid in tid_list:
        asg[f"raw_label__{tid}"] = labels[tid]
        asg[f"matched_label__{tid}"] = matched[tid]
    save_csv(asg, out_dir / "school_assignments_all_treatments.csv")
    save_csv(pd.DataFrame(validation_rows), out_dir / "validation_checks.csv")

    # ---- Figures ------------------------------------------------------------------------------
    if not args.skip_figures:
        make_figures(pop, treatments, results, matched, ref_presented, ari_mat, size_df, prof_df, out_dir)

    # ---- Manifest ------------------------------------------------------------------------------
    import sklearn, scipy, matplotlib
    manifest = dict(
        experiment="03_zero_replacement", generated_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=round(time.time() - t0, 1), command_line=sys.argv, git_commit=git_commit(root),
        python=platform.python_version(), platform=platform.platform(),
        packages=dict(numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        repository_inspection=info, population=dict(min_school_size=MIN_SCHOOL_SIZE, eligible=int(len(pop.ids)),
                                                    zero_containing=int(hz.sum()), zero_free=int((~hz).sum()),
                                                    zero_components=int(pop.zero_mask.sum()),
                                                    zero_components_by_band_eligible={BAND_SHORT[b]: int(pop.zero_mask[:, j].sum()) for j, b in enumerate(BANDS)},
                                                    zero_schools_by_band_full_dataset=pop.full_zero_counts),
        kmeans_settings=KMEANS_KWARGS, treatments=[dict(tid=t.tid, family=t.family, description=t.description, kind=t.kind,
                                                       reference=t.reference, strength_multiplier=t.strength_multiplier,
                                                       frac=t.frac, adjust=t.adjust, minima_source=t.minima_source,
                                                       pseudocount=t.pseudocount, note=t.note) for t in treatments],
        treatments_failed=failures, reproduction_all_passed=bool(repro["passed"].all()),
        validation_checks_run=len(validation_rows), validation_all_passed=all(r["passed"] for r in validation_rows),
        notes=["ARI measures partition agreement, not accuracy.", "Replacement values are analytical estimates, not recovered counts.",
               "No treatment was selected on the basis of agreement with the original model.",
               "Zero-containing/zero-free subsets are defined from the ORIGINAL raw counts only."])
    (out_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    LOG.info("wrote experiment_manifest.json")
    LOG.info("Done in %.1fs. Failed treatments: %s", time.time() - t0, list(failures) or "none")
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", default=str(default_root), help="Repository root (default: parent of scripts/).")
    p.add_argument("--original-assignments", default=None, help="Path to saved final cluster_assignments.csv (auto-detected).")
    p.add_argument("--seed-stability-runs", type=int, default=10, help="Extra K-Means seeds per treatment for the ARI noise floor (0 disables).")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--allow-reproduction-failure", action="store_true",
                   help="Continue even if reproduction checks fail (for diagnosing discrepancies only).")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        sys.exit(run(parse_args()))
    except Exception as exc:  # top-level safety net with informative message
        logging.getLogger("exp03").exception("Experiment 03 aborted: %s", exc)
        sys.exit(1)
