#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXPERIMENT 02 -- MULTINOMIAL SAMPLING-ZERO NULL SIMULATION
===========================================================

Project : Early Grade Literacy Profiling and Intervention Prioritization in
          the Philippines (CRLA 2025-2026).
Location: scripts/experiments/final_verification/exp02_multinomial_zero_null.py

Question
--------
Are the observed zero frequencies in the five CRLA proficiency bands consistent
with ordinary multinomial sampling, conditional on each school's sample size
(n_test_takers) and on the pooled proficiency composition of the school's
Hellinger K-Means cluster?

Method (summary)
----------------
A. Validate the observed compositions and join the externally supplied Hellinger
   assignment file (its school membership is the authoritative cohort).
B. Pooled cluster composition  p_cj = sum_i n_i p_ij / sum_i n_i.
C. Theoretical marginal zero probability  P(X_ij = 0) = (1 - p_cj)^n_i, summed
   over schools; exact any-zero probability by inclusion-exclusion.
D. Full multinomial simulation (vectorised sequential-binomial draw, which is
   mathematically identical to a multinomial draw) with the actual n_i and the
   school's cluster composition. Only per-replicate zero-PATTERN counts are
   retained (32 patterns), never the simulated datasets themselves.
E. Summaries: median, 95% simulation PREDICTION interval (not a confidence
   interval), observed-minus-expected, Monte Carlo one-sided upper-tail p
   p = (1 + #(T_b >= T_obs)) / (B + 1), Holm correction within documented
   families of tests.

Limitation (stated in every output)
-----------------------------------
This is a plug-in simulation: the estimated cluster probabilities are treated
as FIXED. Their sampling uncertainty is not propagated, and a single common
composition per cluster ignores school-level heterogeneity. Because (1-p)^n is
convex in p, unmodelled heterogeneity generally INCREASES zero frequency
relative to this null. An excess of zeros is therefore NOT evidence of
reporting errors; a non-significant result is NOT proof of independence or of
the model being correct.

The script never installs packages and never modifies existing project files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import platform
import re
import sys
import time
import traceback
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import stats
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as _exc:  # pragma: no cover
    sys.stderr.write(
        "ERROR: a required dependency is missing (%s).\n"
        "Required: numpy, pandas, scipy, matplotlib. "
        "This script does NOT install packages; install them yourself.\n" % _exc
    )
    sys.exit(2)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SCRIPT_NAME = "exp02_multinomial_zero_null"
SCRIPT_RELATIVE = ("scripts", "experiments", "final_verification")

COMP_COLS: List[str] = [
    "school_low_emerging_percent",
    "school_high_emerging_percent",
    "school_developing_percent",
    "school_transitioning_percent",
    "school_at_grade_level_percent",
]
COMP_LABELS: List[str] = [
    "Low Emerging",
    "High Emerging",
    "Developing",
    "Transitioning",
    "At Grade Level",
]
N_COL = "n_test_takers"
N_COMP = 5
N_PATTERNS = 2 ** N_COMP  # bit j set  <=>  component j has zero learners
BITS = (np.arange(N_PATTERNS)[:, None] >> np.arange(N_COMP)[None, :]) & 1  # (32, 5)
POPCOUNT = BITS.sum(axis=1)

ALPHA = 0.05
PI_LEVEL = 95.0
CHUNK_CELLS = 2_000_000  # max (replicates x schools) cells per simulation chunk
MIN_VERSIONS = {"numpy": "1.22", "pandas": "1.5", "scipy": "1.9", "matplotlib": "3.5"}
ALL_LABEL = "ALL_CLUSTERS"


class DataValidationError(Exception):
    """Raised for fatal input-validation problems."""


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def _vtuple(v: str) -> Tuple[int, ...]:
    parts = re.findall(r"\d+", v)[:3]
    return tuple(int(x) for x in parts)


def check_dependencies(log: logging.Logger) -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    for mod, minimum in MIN_VERSIONS.items():
        if _vtuple(versions[mod]) < _vtuple(minimum):
            raise RuntimeError(
                f"{mod} {versions[mod]} is older than the minimum supported {minimum}. "
                "Please upgrade it yourself (this script never installs packages)."
            )
    log.info("Dependency versions: %s", versions)
    if sys.version_info < (3, 10):
        log.warning("Python %s is older than the intended 3.14.x target.", versions["python"])
    return versions


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if obj is pd.NA:
        return None
    return obj


def write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(payload), fh, indent=2, ensure_ascii=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    if len(here.parents) >= 4 and tuple(here.parent.parts[-3:]) == SCRIPT_RELATIVE:
        return here.parents[3]
    return Path.cwd().resolve()


def resolve_existing_file(path_str: str, project_root: Path) -> Path:
    p = Path(path_str).expanduser()
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, project_root / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"File not found: {path_str!r} (searched: {[str(c) for c in candidates]})"
    )


def make_run_dir(root: Path) -> Tuple[Path, Dict[str, Path]]:
    """Create a fresh timestamped run directory; never reuses an existing one."""
    root.mkdir(parents=True, exist_ok=True)
    while True:
        run_dir = root / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        try:
            run_dir.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            time.sleep(1.0)
    dirs = {"run": run_dir}
    for name in ("tables", "figures", "diagnostics", "logs"):
        d = run_dir / name
        d.mkdir(parents=True, exist_ok=False)
        dirs[name] = d
    return run_dir, dirs


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(SCRIPT_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def read_csv_robust(path: Path, id_cols: Sequence[str], force_str: Sequence[str]) -> pd.DataFrame:
    """Read a CSV keeping identifier-like columns as strings."""
    header = None
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            header = pd.read_csv(path, nrows=0, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if header is None:
        raise DataValidationError(f"Cannot decode {path}: {last_err}")
    missing = [c for c in id_cols if c not in header.columns]
    if missing:
        raise DataValidationError(
            f"{path.name}: required column(s) {missing} not found. "
            f"Available columns: {list(header.columns)}"
        )
    dtype = {c: str for c in force_str if c in header.columns}
    return pd.read_csv(path, dtype=dtype, encoding=enc)


def clean_str(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    return s.where(s.fillna("").ne(""), pd.NA)


def sort_labels(labels: Sequence[str]) -> List[str]:
    try:
        return sorted(labels, key=lambda s: float(s))
    except ValueError:
        return sorted(labels)


def holm_adjust(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- #
# Part A -- load, join, validate
# --------------------------------------------------------------------------- #
def load_and_validate(args: argparse.Namespace, data_path: Path, asg_path: Path,
                      log: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    count_cols: Optional[List[str]] = list(args.count_columns) if args.count_columns else None
    need = [args.school_id_col] + COMP_COLS + [N_COL] + (count_cols or [])
    df = read_csv_robust(data_path, need, force_str=[args.school_id_col])
    asg = read_csv_robust(asg_path, [args.assignment_id_col, args.cluster_col],
                          force_str=[args.assignment_id_col, args.cluster_col])
    log.info("Dataset rows: %d | assignment rows: %d", len(df), len(asg))

    excluded: List[Dict[str, Any]] = []

    # ---- assignment side ------------------------------------------------- #
    a = pd.DataFrame({
        "_sid": clean_str(asg[args.assignment_id_col]),
        "_cluster": clean_str(asg[args.cluster_col]),
    })
    miss_id = a["_sid"].isna()
    for _ in range(int(miss_id.sum())):
        excluded.append({"school_id": "<missing>", "cluster": None, "source": "assignments",
                         "reason": "missing school identifier in assignment file"})
    a = a[~miss_id]
    dup = a["_sid"][a["_sid"].duplicated(keep=False)]
    if len(dup):
        raise DataValidationError(
            f"Assignment file has duplicated school IDs (not one-to-one); examples: "
            f"{sorted(set(dup.astype(str)))[:10]}"
        )
    miss_cl = a["_cluster"].isna()
    for sid in a.loc[miss_cl, "_sid"]:
        excluded.append({"school_id": str(sid), "cluster": None, "source": "assignments",
                         "reason": "missing cluster assignment"})
    a = a[~miss_cl].copy()
    if a.empty:
        raise DataValidationError("No usable rows in the assignment file.")
    a["_sid"] = a["_sid"].astype(object)
    a["_cluster"] = a["_cluster"].astype(object)

    # ---- dataset side ---------------------------------------------------- #
    d = df.copy()
    d["_sid"] = clean_str(d[args.school_id_col]).astype(object)
    in_cohort = d["_sid"].isin(set(a["_sid"]))
    dups = d.loc[in_cohort, "_sid"]
    dups = dups[dups.duplicated(keep=False)]
    if len(dups):
        raise DataValidationError(
            f"Dataset has duplicated school IDs among cohort schools (join is not one-to-one); "
            f"examples: {sorted(set(map(str, dups)))[:10]}"
        )
    n_outside = int((~in_cohort).sum())
    log.info("Dataset schools outside the assignment cohort (not analysed): %d", n_outside)

    merged = a.merge(d.loc[in_cohort], on="_sid", how="left", validate="one_to_one",
                     indicator=True)
    notfound = merged["_merge"].eq("left_only")
    for _, r in merged.loc[notfound].iterrows():
        excluded.append({"school_id": str(r["_sid"]), "cluster": str(r["_cluster"]),
                         "source": "join",
                         "reason": "in assignment file but not found in dataset"})
    work = merged.loc[~notfound].copy()
    log.info("Cohort after join: %d schools (%d assignment IDs not found in dataset)",
             len(work), int(notfound.sum()))

    # ---- per-school validation ------------------------------------------- #
    tol = float(args.row_sum_tolerance)
    reasons = pd.Series("", index=work.index, dtype=object)

    def flag(mask: pd.Series, text: str) -> None:
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            cur = reasons[mask]
            reasons[mask] = np.where(cur == "", text, cur + "; " + text)

    num: Dict[str, pd.Series] = {}
    for c in COMP_COLS + [N_COL] + (count_cols or []):
        raw = work[c]
        co = pd.to_numeric(raw, errors="coerce")
        flag(raw.isna(), f"missing {c}")
        flag(raw.notna() & co.isna(), f"non-numeric {c}")
        flag(co.notna() & ~np.isfinite(co.astype(float)), f"non-finite {c}")
        num[c] = co.astype(float)

    pct = pd.DataFrame({c: num[c] for c in COMP_COLS})
    for c in COMP_COLS:
        flag((pct[c] < 0) | (pct[c] > 100), f"{c} outside [0, 100]")
    row_sum = pct.sum(axis=1, skipna=False)
    flag(row_sum.notna() & ((row_sum - 100.0).abs() > tol),
         f"composition sums differ from 100 by more than {tol}")
    n_raw = num[N_COL]
    flag(n_raw < 0, f"negative {N_COL}")
    flag(n_raw == 0, f"{N_COL} == 0 (no learners; no information)")
    flag(n_raw.notna() & ((n_raw - n_raw.round()).abs() > 1e-9), f"non-integer {N_COL}")

    if count_cols:
        cnt = pd.DataFrame({c: num[c] for c in count_cols})
        for c in count_cols:
            flag(cnt[c] < 0, f"negative count {c}")
            flag(cnt[c].notna() & ((cnt[c] - cnt[c].round()).abs() > 1e-9), f"non-integer count {c}")
        flag(cnt.sum(axis=1, skipna=False).round() != n_raw.round(),
             "learner counts do not sum to n_test_takers")
        for pc, cc in zip(COMP_COLS, count_cols):
            dev = (100.0 * cnt[cc] / n_raw - pct[pc]).abs()
            flag(dev > tol, f"count/percent inconsistency in {pc}")

    ok = reasons == ""
    for idx in work.index[~ok]:
        excluded.append({"school_id": str(work.at[idx, "_sid"]),
                         "cluster": str(work.at[idx, "_cluster"]),
                         "source": "validation", "reason": reasons[idx]})
    good = work.loc[ok]
    if good.empty:
        raise DataValidationError("No schools remain after validation.")

    out = pd.DataFrame({
        "school_id": good["_sid"].astype(str).to_numpy(),
        "cluster": good["_cluster"].astype(str).to_numpy(),
        "n": n_raw.loc[ok].round().astype(np.int64).to_numpy(),
    }, index=good.index)
    for j, c in enumerate(COMP_COLS):
        out[f"p{j}"] = pct.loc[ok, c].to_numpy() / 100.0
    if count_cols:
        for j, c in enumerate(count_cols):
            out[f"c{j}"] = num[c].loc[ok].round().astype(np.int64).to_numpy()
            out[f"z{j}"] = out[f"c{j}"] == 0
        zero_def = "learner counts == 0 (from --count-columns)"
    else:
        for j in range(N_COMP):
            out[f"z{j}"] = out[f"p{j}"].abs() < 1e-12
        zero_def = "reported percentage == 0 (no learner counts supplied)"
    out = out.reset_index(drop=True)

    # consistency diagnostics between percentages and integer learner counts
    pc_cols = [f"p{j}" for j in range(N_COMP)]
    implied = out[pc_cols].to_numpy() * out["n"].to_numpy()[:, None]
    frac_dev = np.abs(implied - np.round(implied))
    impossible = (out[pc_cols].to_numpy() > 0) & (implied < 0.5)
    diag = {
        "zero_definition": zero_def,
        "row_sum_tolerance_pct_points": tol,
        "row_sum_min": float(row_sum.min()), "row_sum_max": float(row_sum.max()),
        "n_schools_in_assignment_file": int(len(asg)),
        "n_dataset_schools_outside_cohort": n_outside,
        "n_cohort_after_join": int(len(work)),
        "n_excluded_total": len(excluded),
        "n_valid": int(len(out)),
        "implied_count_deviation_from_integer_median": float(np.median(frac_dev)),
        "implied_count_deviation_from_integer_p95": float(np.percentile(frac_dev, 95)),
        "n_school_components_positive_percent_but_implied_count_below_0.5": int(impossible.sum()),
        "count_columns_used": count_cols,
        "minimum_n_note": ("--minimum-n applies only when no assignment cohort is available; "
                           "an assignment file is mandatory here, so it was NOT applied."),
    }
    excl_df = pd.DataFrame(excluded, columns=["school_id", "cluster", "source", "reason"])
    if len(excl_df):
        log.warning("Excluded %d record(s). Breakdown:\n%s", len(excl_df),
                    excl_df["reason"].value_counts().to_string())
    return out, excl_df, diag


# --------------------------------------------------------------------------- #
# Parts B & C -- cluster compositions and theoretical zero probabilities
# --------------------------------------------------------------------------- #
def fit_clusters(df: pd.DataFrame, labels: List[str], tol_pct: float,
                 log: logging.Logger) -> Dict[str, Dict[str, Any]]:
    fitted: Dict[str, Dict[str, Any]] = {}
    pc_cols = [f"p{j}" for j in range(N_COMP)]
    for c in labels:
        g = df[df["cluster"] == c]
        n = g["n"].to_numpy(float)
        P = g[pc_cols].to_numpy(float)
        p_raw = (n[:, None] * P).sum(axis=0) / n.sum()
        total = float(p_raw.sum())
        dev = abs(total - 1.0)
        if dev > tol_pct / 100.0 + 1e-9:
            raise DataValidationError(
                f"Cluster {c}: pooled probabilities sum to {total:.6f}, outside the "
                f"allowed tolerance ({tol_pct / 100:.4f})."
            )
        p_sim = p_raw / total  # explicit, logged renormalisation required by multinomial sampling
        if dev > 1e-6:
            log.warning("Cluster %s: pooled probabilities sum to %.6f; renormalised by their "
                        "sum for simulation/expectation (deviation recorded).", c, total)
        fitted[c] = {
            "n_schools": int(len(g)),
            "pooled_learners": int(g["n"].sum()),
            "p_raw": p_raw, "p_sum_raw": total, "p_sum_deviation": dev,
            "p": p_sim,
            "n_min": int(g["n"].min()), "n_median": float(g["n"].median()),
            "n_max": int(g["n"].max()),
            "unweighted_mean_school_composition": P.mean(axis=0),
        }
    return fitted


def all_positive_prob(n: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Exact P(all five components > 0) per school by inclusion-exclusion."""
    total = np.zeros_like(n, dtype=float)
    for r in range(N_COMP + 1):
        for S in combinations(range(N_COMP), r):
            base = min(max(1.0 - float(p[list(S)].sum()), 0.0), 1.0)
            total += ((-1.0) ** r) * np.power(base, n)
    return np.clip(total, 0.0, 1.0)


def theoretical_zeros(n: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    n = n.astype(float)
    q = np.power(1.0 - p[None, :], n[:, None])  # (m, 5): P(X_ij = 0)
    pi_any = 1.0 - all_positive_prob(n, p)
    return {
        "exp_comp": q.sum(axis=0), "var_comp": (q * (1.0 - q)).sum(axis=0),
        "exp_any": float(pi_any.sum()), "var_any": float((pi_any * (1.0 - pi_any)).sum()),
    }


# --------------------------------------------------------------------------- #
# Part D -- full multinomial simulation (sequential binomial)
# --------------------------------------------------------------------------- #
def observed_pattern_counts(g: pd.DataFrame) -> np.ndarray:
    z = g[[f"z{j}" for j in range(N_COMP)]].to_numpy(bool)
    code = (z * (1 << np.arange(N_COMP))).sum(axis=1)
    return np.bincount(code, minlength=N_PATTERNS).astype(np.int64)


def simulate_cluster(n: np.ndarray, p: np.ndarray, B: int, seed_seq: np.random.SeedSequence,
                     log: logging.Logger, tag: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Returns (B, 32) array: for every replicate, how many schools show each of the
    32 zero patterns (bit j set <=> component j has zero learners).

    Sequential binomial: X_1 ~ Bin(n, p_1); X_2 | X_1 ~ Bin(n-X_1, p_2/(1-p_1)); ...
    which is exactly Multinomial(n; p). Replicates are processed in chunks and the
    simulated school-level datasets are discarded after tallying.
    """
    rng = np.random.default_rng(seed_seq)
    m = len(n)
    chunk = int(max(1, min(B, CHUNK_CELLS // max(m, 1))))
    out = np.zeros((B, N_PATTERNS), dtype=np.int32)
    n64 = n.astype(np.int64)
    done, neg_remaining, t0 = 0, 0, time.time()
    while done < B:
        b = min(chunk, B - done)
        rem = np.broadcast_to(n64, (b, m)).copy()
        code = np.zeros((b, m), dtype=np.int16)
        rp = 1.0
        for j in range(N_COMP - 1):
            pj = float(p[j])
            cond = pj / rp if rp > 1e-12 else 0.0
            cond = min(max(cond, 0.0), 1.0)
            x = rng.binomial(rem, cond)
            code |= ((x == 0).astype(np.int16) << j)
            rem -= x
            rp -= pj
        neg_remaining += int((rem < 0).sum())
        code |= ((rem == 0).astype(np.int16) << (N_COMP - 1))  # last category = remainder
        flat = (np.arange(b, dtype=np.int64)[:, None] * N_PATTERNS + code).ravel()
        out[done:done + b] = np.bincount(flat, minlength=b * N_PATTERNS).reshape(b, N_PATTERNS)
        done += b
    log.info("Simulated cluster %s: %d replicates x %d schools in %.1fs (chunk=%d).",
             tag, B, m, time.time() - t0, chunk)
    return out, {"chunk_size": chunk, "negative_remaining_cells": neg_remaining}


# --------------------------------------------------------------------------- #
# Part E -- summaries
# --------------------------------------------------------------------------- #
def mc_summary(sim: np.ndarray, obs: float) -> Dict[str, float]:
    B = len(sim)
    sim = np.asarray(sim, dtype=float)
    lo_q, hi_q = (100 - PI_LEVEL) / 2, 100 - (100 - PI_LEVEL) / 2
    p_up = (1 + int((sim >= obs).sum())) / (B + 1)
    p_lo = (1 + int((sim <= obs).sum())) / (B + 1)
    sd = float(sim.std(ddof=1)) if B > 1 else float("nan")
    return {
        "sim_mean": float(sim.mean()), "sim_sd": sd, "sim_median": float(np.median(sim)),
        "pi_lo": float(np.percentile(sim, lo_q, method="lower")),
        "pi_hi": float(np.percentile(sim, hi_q, method="higher")),
        "sim_min": float(sim.min()), "sim_max": float(sim.max()),
        "p_upper_mc": p_up, "p_lower_mc": p_lo,
        "mc_se_p_upper": math.sqrt(p_up * (1 - p_up) / B),
        "z_vs_simulation": (obs - sim.mean()) / sd if sd and sd > 0 else float("nan"),
    }


def result_rows(sd: Dict[str, Any]) -> List[Dict[str, Any]]:
    pc = sd["sim_pc"]
    sim_comp = pc @ BITS
    sim_any = pc[:, 1:].sum(axis=1)
    sim_all = pc[:, 0]
    obs_pc = sd["obs_pc"]
    obs_comp = obs_pc @ BITS
    obs_any = int(obs_pc[1:].sum())
    obs_all = int(obs_pc[0])
    m = sd["n_schools"]
    items = [(COMP_LABELS[j], "component", sim_comp[:, j], int(obs_comp[j]),
              float(sd["exp_comp"][j]), float(sd["var_comp"][j]),
              float(sd["p"][j]) if sd["p"] is not None else float("nan"))
             for j in range(N_COMP)]
    items.append(("any_zero", "any_zero", sim_any, obs_any, sd["exp_any"], sd["var_any"], float("nan")))
    items.append(("all_five_positive", "all_positive", sim_all, obs_all,
                  m - sd["exp_any"], sd["var_any"], float("nan")))
    rows = []
    for label, typ, sim, obs, exp, var, pj in items:
        s = mc_summary(sim, obs)
        rows.append({
            "scope": sd["scope"], "cluster": sd["cluster"], "outcome": label,
            "outcome_type": typ, "n_schools": m, "pooled_learners": sd["pooled_learners"],
            "estimated_probability": pj,
            "observed_count": obs, "observed_pct": 100.0 * obs / m,
            "expected_count": exp, "expected_pct": 100.0 * exp / m,
            "analytic_sd": math.sqrt(max(var, 0.0)),
            "obs_minus_expected": obs - exp,
            "obs_minus_expected_pct_points": 100.0 * (obs - exp) / m,
            "sim_median": s["sim_median"], "sim_mean": s["sim_mean"], "sim_sd": s["sim_sd"],
            "pi_lo": s["pi_lo"], "pi_hi": s["pi_hi"],
            "pi_lo_pct": 100.0 * s["pi_lo"] / m, "pi_hi_pct": 100.0 * s["pi_hi"] / m,
            "sim_min": s["sim_min"], "sim_max": s["sim_max"],
            "z_vs_simulation": s["z_vs_simulation"],
            "p_upper_mc": s["p_upper_mc"], "p_lower_mc": s["p_lower_mc"],
            "mc_se_p_upper": s["mc_se_p_upper"],
        })
    return rows


def assign_families(res: pd.DataFrame) -> pd.DataFrame:
    """Holm correction within clearly defined families (upper-tail tests only)."""
    def fam(r: pd.Series) -> Optional[str]:
        clustered = r["scope"] == "cluster"
        if r["outcome_type"] == "component":
            return "F1_cluster_x_component_upper_tail" if clustered else "F3_pooled_component_upper_tail"
        if r["outcome_type"] == "any_zero":
            return "F2_cluster_any_zero_upper_tail" if clustered else "F4_pooled_any_zero_upper_tail"
        return None

    res = res.copy()
    res["family"] = res.apply(fam, axis=1)
    res["m_in_family"] = np.nan
    res["p_holm"] = np.nan
    for f, idx in res[res["family"].notna()].groupby("family").groups.items():
        res.loc[idx, "p_holm"] = holm_adjust(res.loc[idx, "p_upper_mc"].to_numpy())
        res.loc[idx, "m_in_family"] = len(idx)

    def cls(r: pd.Series) -> str:
        if r["outcome_type"] == "all_positive":
            return "descriptive_complement_of_any_zero"
        if r["p_holm"] < ALPHA:
            return "excess_holm"
        if r["p_upper_mc"] < ALPHA:
            return "nominal_excess"
        if r["p_lower_mc"] <= (1 - PI_LEVEL / 100) / 2:
            return "deficit"
        return "consistent"

    res["classification"] = res.apply(cls, axis=1)
    return res


def pattern_label(code: int) -> str:
    names = [COMP_LABELS[j] for j in range(N_COMP) if (code >> j) & 1]
    return " + ".join(names) if names else "none (all five positive)"


def pattern_tables(scopes: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    prow, krow = [], []
    for sd in scopes:
        m = sd["n_schools"]
        for code in range(N_PATTERNS):
            s = mc_summary(sd["sim_pc"][:, code], sd["obs_pc"][code])
            prow.append({"scope": sd["scope"], "cluster": sd["cluster"], "pattern_code": code,
                         "zero_components": pattern_label(code),
                         "n_zero_components": int(POPCOUNT[code]),
                         "observed_schools": int(sd["obs_pc"][code]),
                         "observed_pct": 100.0 * sd["obs_pc"][code] / m,
                         "sim_mean": s["sim_mean"], "sim_median": s["sim_median"],
                         "sim_mean_pct": 100.0 * s["sim_mean"] / m,
                         "pi_lo": s["pi_lo"], "pi_hi": s["pi_hi"],
                         "p_upper_mc_unadjusted_descriptive": s["p_upper_mc"],
                         "p_lower_mc_unadjusted_descriptive": s["p_lower_mc"]})
        for k in range(N_COMP + 1):
            sel = POPCOUNT == k
            sim_k = sd["sim_pc"][:, sel].sum(axis=1)
            obs_k = int(sd["obs_pc"][sel].sum())
            s = mc_summary(sim_k, obs_k)
            krow.append({"scope": sd["scope"], "cluster": sd["cluster"],
                         "n_zero_components_in_school": k, "observed_schools": obs_k,
                         "observed_pct": 100.0 * obs_k / m, "sim_mean": s["sim_mean"],
                         "sim_mean_pct": 100.0 * s["sim_mean"] / m,
                         "sim_median": s["sim_median"], "pi_lo": s["pi_lo"], "pi_hi": s["pi_hi"],
                         "p_upper_mc_unadjusted_descriptive": s["p_upper_mc"],
                         "p_lower_mc_unadjusted_descriptive": s["p_lower_mc"]})
    return pd.DataFrame(prow), pd.DataFrame(krow)


# --------------------------------------------------------------------------- #
# Figures (matplotlib only, 300 DPI)
# --------------------------------------------------------------------------- #
DPI = 300


def fig_observed_expected(res: pd.DataFrame, labels: List[str], path: Path) -> None:
    comp = res[(res["scope"] == "cluster") & (res["outcome_type"] == "component")]
    k = len(labels)
    fig, axes = plt.subplots(1, k, figsize=(5.4 * k + 1.0, 5.2), sharey=True, squeeze=False)
    x = np.arange(N_COMP)
    w = 0.38
    for ax, c in zip(axes[0], labels):
        d = comp[comp["cluster"] == c].set_index("outcome").loc[COMP_LABELS]
        ax.bar(x - w / 2, d["observed_pct"], w, color="#1f4e79", label="Observed")
        ax.bar(x + w / 2, d["expected_pct"], w, color="#9ecae1", label="Theoretical expected")
        yerr = np.vstack([np.maximum(d["expected_pct"] - d["pi_lo_pct"], 0),
                          np.maximum(d["pi_hi_pct"] - d["expected_pct"], 0)])
        ax.errorbar(x + w / 2, d["expected_pct"], yerr=yerr, fmt="none", ecolor="black",
                    capsize=3, lw=1, label=f"{PI_LEVEL:.0f}% simulation prediction interval")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" ", "\n", 1) for s in COMP_LABELS], fontsize=8)
        ax.set_title(f"Cluster {c}  (n = {int(d['n_schools'].iloc[0])} schools)")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("% of schools with zero learners in band")
    axes[0][0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Observed vs theoretical expected zero percentages (multinomial null)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _hist(ax: Any, sim: np.ndarray, obs: float, color: str = "#9ecae1") -> None:
    lo, hi = min(sim.min(), obs), max(sim.max(), obs)
    bins: Any = np.arange(lo - 0.5, hi + 1.5, 1.0) if hi - lo <= 60 else 50
    ax.hist(sim, bins=bins, weights=np.ones(len(sim)) / len(sim), color=color, edgecolor="white")
    ax.axvline(obs, color="#c0392b", lw=2)


def fig_simulation_distributions(res: pd.DataFrame, sims: Dict[str, np.ndarray],
                                 labels: List[str], path: Path) -> None:
    k = len(labels)
    fig, axes = plt.subplots(k, N_COMP, figsize=(3.4 * N_COMP, 2.9 * k + 0.9), squeeze=False)
    for r, c in enumerate(labels):
        comp_sim = sims[c] @ BITS
        for j, name in enumerate(COMP_LABELS):
            row = res[(res["scope"] == "cluster") & (res["cluster"] == c) &
                      (res["outcome"] == name)].iloc[0]
            ax = axes[r][j]
            _hist(ax, comp_sim[:, j], row["observed_count"])
            ax.set_title(f"{name}\nobs={int(row['observed_count'])}, exp={row['expected_count']:.1f}, "
                         f"p={row['p_upper_mc']:.3g}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"Cluster {c}\nproportion of replicates", fontsize=8)
            if r == k - 1:
                ax.set_xlabel("schools with zero learners", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("Simulated zero-count distributions by cluster and band (red line = observed)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_any_zero(res: pd.DataFrame, sims: Dict[str, np.ndarray], labels: List[str],
                 path: Path) -> None:
    k = len(labels)
    fig, axes = plt.subplots(1, k, figsize=(5.4 * k + 0.6, 4.6), squeeze=False)
    for ax, c in zip(axes[0], labels):
        row = res[(res["scope"] == "cluster") & (res["cluster"] == c) &
                  (res["outcome"] == "any_zero")].iloc[0]
        s = sims[c][:, 1:].sum(axis=1)
        _hist(ax, s, row["observed_count"])
        ax.axvspan(row["pi_lo"], row["pi_hi"], color="grey", alpha=0.15,
                   label=f"{PI_LEVEL:.0f}% prediction interval")
        ax.set_title(f"Cluster {c}: obs={int(row['observed_count'])}, exp={row['expected_count']:.1f}, "
                     f"p={row['p_upper_mc']:.3g}", fontsize=9)
        ax.set_xlabel("schools with at least one zero component (full multinomial simulation)")
        ax.set_ylabel("proportion of replicates")
        ax.legend(fontsize=8)
    fig.suptitle("Any-zero status: observed (red) vs simulated distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_heatmap(res: pd.DataFrame, labels: List[str], path: Path) -> None:
    comp = res[(res["scope"] == "cluster") & (res["outcome_type"] == "component")]
    M1 = np.zeros((len(labels), N_COMP))
    M2 = np.zeros_like(M1)
    S = np.zeros_like(M1, dtype=bool)
    for r, c in enumerate(labels):
        d = comp[comp["cluster"] == c].set_index("outcome").loc[COMP_LABELS]
        M1[r] = d["obs_minus_expected"].to_numpy()
        M2[r] = d["obs_minus_expected_pct_points"].to_numpy()
        S[r] = (d["p_holm"] < ALPHA).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 1.5 * len(labels) + 3.2), squeeze=False)
    for ax, M, title in ((axes[0][0], M1, "Observed - expected (schools)"),
                         (axes[0][1], M2, "Observed - expected (percentage points)")):
        vmax = max(float(np.abs(M).max()), 1e-9)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(N_COMP))
        ax.set_xticklabels([s.replace(" ", "\n", 1) for s in COMP_LABELS], fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([f"Cluster {c}" for c in labels])
        for r in range(M.shape[0]):
            for j in range(N_COMP):
                ax.text(j, r, f"{M[r, j]:+.1f}" + ("*" if S[r, j] else ""), ha="center",
                        va="center", fontsize=9)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Observed-minus-expected zero frequencies (red = more zeros than expected; "
                 "* = Holm-adjusted upper-tail p < 0.05)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Interpretation text
# --------------------------------------------------------------------------- #
CLASS_TEXT = {
    "excess_holm": "MORE zeros than expected (Holm-adjusted upper-tail p < 0.05)",
    "nominal_excess": "nominally more zeros than expected (unadjusted p < 0.05, NOT significant after Holm)",
    "deficit": "FEWER zeros than expected (observed at/below the simulated 2.5th percentile; descriptive)",
    "consistent": "consistent with ordinary multinomial sampling under this model (absence of evidence "
                  "against the model, not proof that it is correct)",
}


def build_interpretation(res: pd.DataFrame, fitted: Dict[str, Dict[str, Any]], labels: List[str],
                         diag: Dict[str, Any], args: argparse.Namespace, B: int,
                         run_name: str) -> str:
    L: List[str] = []
    ex = 0.95 ** 20
    L += ["EXPERIMENT 02 -- MULTINOMIAL SAMPLING-ZERO NULL: AUTO-GENERATED FACTUAL SUMMARY",
          f"Run: {run_name} | replicates B = {B} | seed = {args.random_state}",
          "=" * 78, "",
          "1. COHORT",
          f"   Schools analysed: {diag['n_valid']} (excluded: {diag['n_excluded_total']}; "
          f"dataset schools outside the assignment cohort: {diag['n_dataset_schools_outside_cohort']}).",
          f"   Zero definition used for 'observed zero': {diag['zero_definition']}."]
    for c in labels:
        f = fitted[c]
        L.append(f"   Cluster {c}: {f['n_schools']} schools, {f['pooled_learners']} pooled learners "
                 f"(n per school: min {f['n_min']}, median {f['n_median']:.0f}, max {f['n_max']}).")
    L += ["",
          "2. WHY ZEROS ARE EXPECTED",
          "   Under multinomial sampling P(X = 0) = (1 - p)^n. Example: p = 0.05 and n = 20 gives "
          f"0.95^20 = {ex:.3f}, i.e. about {100 * ex:.1f}% of such schools would show no learners in "
          "that band purely by chance. A zero is therefore not by itself evidence of missing or invalid "
          "reporting.", "",
          "3. COMPONENT-SPECIFIC RESULTS (family F1: cluster x component upper-tail tests, Holm-adjusted)"]
    comp = res[(res["scope"] == "cluster") & (res["outcome_type"] == "component")]
    for c in labels:
        L.append(f"   Cluster {c}:")
        d = comp[comp["cluster"] == c].set_index("outcome").loc[COMP_LABELS]
        for name, r in d.iterrows():
            L.append(f"     - {name}: observed {int(r['observed_count'])}/{int(r['n_schools'])} "
                     f"({r['observed_pct']:.2f}%), expected {r['expected_count']:.1f} "
                     f"({r['expected_pct']:.2f}%), {PI_LEVEL:.0f}% PI [{r['pi_lo']:.0f}, {r['pi_hi']:.0f}], "
                     f"obs-exp {r['obs_minus_expected']:+.1f}, p_upper {r['p_upper_mc']:.4g}, "
                     f"Holm p {r['p_holm']:.4g} -> {CLASS_TEXT[r['classification']]}.")
    L.append("")
    L.append("4. CLASSIFICATION OVERVIEW")
    for key in ("consistent", "excess_holm", "nominal_excess", "deficit"):
        items = [f"cluster {r['cluster']} / {r['outcome']}" for _, r in comp.iterrows()
                 if r["classification"] == key]
        L.append(f"   {CLASS_TEXT[key].split(' (')[0]}: " + ("; ".join(items) if items else "none"))
    L += ["", "5. DO RESULTS DIFFER BETWEEN CLUSTERS?"]
    for name in COMP_LABELS:
        cl = {c: comp[(comp["cluster"] == c) & (comp["outcome"] == name)]["classification"].iloc[0]
              for c in labels}
        if len(set(cl.values())) > 1:
            L.append(f"   - {name}: differs between clusters ("
                     + "; ".join(f"cluster {c}: {v}" for c, v in cl.items()) + ").")
        else:
            L.append(f"   - {name}: same classification in all clusters ({next(iter(cl.values()))}).")
    anyz = res[(res["scope"] == "cluster") & (res["outcome_type"] == "any_zero")].set_index("cluster")
    L += ["", "6. ANY-ZERO STATUS VERSUS COMPONENT-SPECIFIC PATTERNS (family F2 for any-zero)"]
    for c in labels:
        a = anyz.loc[c]
        d = comp[comp["cluster"] == c]
        ex_c = d.loc[d["classification"] == "excess_holm", "outcome"].tolist()
        de_c = d.loc[d["classification"] == "deficit", "outcome"].tolist()
        L.append(f"   Cluster {c}: any-zero observed {int(a['observed_count'])} vs expected "
                 f"{a['expected_count']:.1f} (PI [{a['pi_lo']:.0f}, {a['pi_hi']:.0f}], p_upper "
                 f"{a['p_upper_mc']:.4g}, Holm p {a['p_holm']:.4g}) -> {CLASS_TEXT[a['classification']]}.")
        if ex_c and de_c:
            L.append(f"     Components with excess ({', '.join(ex_c)}) and with deficit ({', '.join(de_c)}) "
                     "coexist; a single any-zero statistic can mask such opposing component-specific patterns.")
        elif ex_c and a["classification"] != "excess_holm":
            L.append(f"     Excess zeros appear in {', '.join(ex_c)} although any-zero is not flagged: the "
                     "any-zero summary conceals component-specific departures.")
        elif ex_c:
            L.append(f"     Excess zeros in {', '.join(ex_c)} are consistent with the flagged any-zero result.")
        elif de_c:
            L.append(f"     Fewer-than-expected zeros appear in {', '.join(de_c)} without component excess.")
        else:
            L.append("     No component-specific departures were flagged.")
    for name in COMP_LABELS:
        cls_ = [comp[(comp["cluster"] == c) & (comp["outcome"] == name)]["classification"].iloc[0]
                for c in labels]
        if "excess_holm" in cls_ and "deficit" in cls_:
            L.append(f"   Opposing direction across clusters for {name}: excess in one cluster, deficit in another.")
    L += ["", "7. LIMITATIONS",
          "   - Plug-in simulation: estimated cluster probabilities are treated as FIXED; their sampling "
          "uncertainty is not propagated. Intervals shown are simulation PREDICTION intervals for the "
          "zero count under the fitted null, NOT confidence intervals for any parameter.",
          "   - One common composition per cluster ignores school-level heterogeneity. Because (1-p)^n is "
          "convex in p, unmodelled heterogeneity (overdispersion) generally raises zero frequency above this "
          "null, so excess zeros can arise from valid but heterogeneous data.",
          "   - Excess zeros may reflect unmodelled heterogeneity, overdispersion, structural zeros, model "
          "misspecification, or possible data-construction/reporting problems; they do NOT prove reporting errors.",
          "   - Non-significant results do NOT prove independence or that the multinomial model is correct; "
          "power depends on cluster size, n_i and B.",
          "   - Clusters were derived from the same compositions (including their zeros); cluster-specific "
          "probabilities are estimated from the same schools they are then tested on (no hold-out).",
          "   - Schools are assumed independent and learners within a school exchangeable given the cluster "
          "composition; n_test_takers is assumed to be the multinomial denominator.",
          "   - Without --count-columns, an observed zero is a reported percentage of exactly 0; rounding of "
          "percentages can in rare cases disguise a nonzero tiny count (see data-consistency diagnostics).",
          f"   - Monte Carlo p-values have resolution 1/(B+1) = {1 / (B + 1):.2e}; Holm adjustment multiplies "
          "this floor by up to the family size.",
          "   - Holm families: F1 = cluster x component upper-tail tests; F2 = cluster any-zero upper-tail tests; "
          "F3/F4 = pooled-across-clusters analogues (descriptive). Pattern tables and the all-five-positive "
          "row are unadjusted/descriptive.",
          "   - Reference statistics from earlier analyses (any-zero Cramer's V = 0.018, At-Grade-Level-zero "
          "V = 0.42, High-Emerging-zero V = 0.26) were NOT recomputed or verified here.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# CLI and main
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Experiment 02: multinomial sampling-zero null simulation (Hellinger K=2 clusters).")
    ap.add_argument("--input", required=True, help="CRLA CSV (e.g. data/CRLA_2025_2026.csv).")
    ap.add_argument("--assignments", required=True, help="Final Hellinger K=2 assignment CSV.")
    ap.add_argument("--school-id-col", required=True, help="School-ID column in --input.")
    ap.add_argument("--assignment-id-col", required=True, help="School-ID column in --assignments.")
    ap.add_argument("--cluster-col", required=True, help="Cluster-label column in --assignments.")
    ap.add_argument("--n-simulations", type=int, default=10000)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--minimum-n", type=int, default=12,
                    help="Only used when no assignment cohort exists (never the case here; recorded only).")
    ap.add_argument("--count-columns", nargs=N_COMP, default=None, metavar="COL",
                    help="Optional five exact learner-count columns, same order as the percentage columns.")
    ap.add_argument("--row-sum-tolerance", type=float, default=0.5,
                    help="Allowed |sum of 5 percentages - 100| in percentage points (default 0.5).")
    args = ap.parse_args(argv)
    if args.n_simulations < 1:
        ap.error("--n-simulations must be >= 1")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    project_root = find_project_root()
    try:
        data_path = resolve_existing_file(args.input, project_root)
        asg_path = resolve_existing_file(args.assignments, project_root)
    except FileNotFoundError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1

    out_root = project_root / "outputs" / "final_verification" / SCRIPT_NAME
    run_dir, dirs = make_run_dir(out_root)
    log = setup_logging(dirs["logs"] / "execution.log")
    meta: Dict[str, Any] = {
        "script": SCRIPT_NAME, "status": "started", "run_directory": str(run_dir),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "arguments": vars(args), "project_root": str(project_root),
        "input_file": {"path": str(data_path)}, "assignment_file": {"path": str(asg_path)},
    }
    rc = 0
    try:
        log.info("Run directory: %s", run_dir)
        meta["dependency_versions"] = check_dependencies(log)
        meta["input_file"]["sha256"] = sha256_file(data_path)
        meta["assignment_file"]["sha256"] = sha256_file(asg_path)
        B = int(args.n_simulations)
        if B < 1000:
            log.warning("Only %d replicates requested; p-value resolution is coarse.", B)

        # ---- A ------------------------------------------------------------ #
        df, excluded, diag = load_and_validate(args, data_path, asg_path, log)
        excluded.to_csv(dirs["tables"] / "excluded_schools.csv", index=False)
        meta["validation"] = diag
        labels = sort_labels(df["cluster"].unique().tolist())
        log.info("Clusters: %s (expected 2 for Hellinger K=2)", labels)
        if len(labels) != 2:
            log.warning("Found %d clusters, not 2; analysis proceeds generically.", len(labels))
        for c in labels:
            if (df["cluster"] == c).sum() < 5:
                log.warning("Cluster %s has fewer than 5 schools; results are unstable.", c)

        # ---- B / C -------------------------------------------------------- #
        fitted = fit_clusters(df, labels, args.row_sum_tolerance, log)
        theo: Dict[str, Dict[str, Any]] = {}
        for c in labels:
            g = df[df["cluster"] == c]
            n = g["n"].to_numpy()
            theo[c] = theoretical_zeros(n, fitted[c]["p"])
            raw_exp = np.power(1.0 - fitted[c]["p_raw"][None, :], n.astype(float)[:, None]).sum(axis=0)
            fitted[c]["expected_zero_counts_using_unnormalised_p"] = raw_exp
        write_json(dirs["diagnostics"] / "fitted_cluster_compositions.json", {
            "formula": "p_cj = sum_i n_i p_ij / sum_i n_i; probabilities renormalised by their "
                       "sum (deviation recorded) before simulation/expectation.",
            "component_order": COMP_LABELS, "clusters": fitted})

        # ---- D ------------------------------------------------------------ #
        root_ss = np.random.SeedSequence(args.random_state)
        children = root_ss.spawn(len(labels))
        scopes: List[Dict[str, Any]] = []
        sim_info: Dict[str, Any] = {}
        for c, ss in zip(labels, children):
            g = df[df["cluster"] == c]
            sim_pc, info = simulate_cluster(g["n"].to_numpy(), fitted[c]["p"], B, ss, log, c)
            sim_info[c] = info
            scopes.append({
                "scope": "cluster", "cluster": c, "n_schools": fitted[c]["n_schools"],
                "pooled_learners": fitted[c]["pooled_learners"], "p": fitted[c]["p"],
                "obs_pc": observed_pattern_counts(g), "sim_pc": sim_pc,
                "exp_comp": theo[c]["exp_comp"], "var_comp": theo[c]["var_comp"],
                "exp_any": theo[c]["exp_any"], "var_any": theo[c]["var_any"]})
        scopes.append({
            "scope": "pooled", "cluster": ALL_LABEL,
            "n_schools": int(sum(s["n_schools"] for s in scopes)),
            "pooled_learners": int(sum(s["pooled_learners"] for s in scopes)), "p": None,
            "obs_pc": sum(s["obs_pc"] for s in scopes),
            "sim_pc": sum(s["sim_pc"].astype(np.int64) for s in scopes),
            "exp_comp": sum(s["exp_comp"] for s in scopes),
            "var_comp": sum(s["var_comp"] for s in scopes),
            "exp_any": sum(s["exp_any"] for s in scopes),
            "var_any": sum(s["var_any"] for s in scopes)})

        # ---- E ------------------------------------------------------------ #
        rows: List[Dict[str, Any]] = []
        for sd in scopes:
            rows += result_rows(sd)
        res = assign_families(pd.DataFrame(rows))
        tdir = dirs["tables"]

        base_cols = ["scope", "cluster", "outcome", "n_schools", "pooled_learners"]
        res[base_cols + ["observed_count", "observed_pct"]].rename(
            columns={"observed_count": "observed_zero_count_or_schools",
                     "observed_pct": "observed_pct_of_schools"}
        ).to_csv(tdir / "observed_zero_frequencies.csv", index=False)
        res[base_cols + ["estimated_probability", "expected_count", "expected_pct",
                         "analytic_sd"]].to_csv(tdir / "expected_zero_frequencies.csv", index=False)
        res[base_cols + ["outcome_type", "sim_mean", "sim_sd", "sim_median", "pi_lo", "pi_hi",
                         "sim_min", "sim_max"]].assign(n_simulations=B,
                         prediction_interval=f"{PI_LEVEL:.0f}% simulation prediction interval "
                                             "(2.5th/97.5th percentiles; not a confidence interval)"
                         ).to_csv(tdir / "simulation_summary.csv", index=False)
        comp_res = res[res["outcome_type"] == "component"].rename(columns={
            "observed_count": "observed_zero_count", "observed_pct": "observed_zero_pct",
            "expected_count": "expected_zero_count", "expected_pct": "expected_zero_pct"})
        comp_res.to_csv(tdir / "component_cluster_results.csv", index=False)
        res[res["outcome_type"].isin(["any_zero", "all_positive"])].to_csv(
            tdir / "any_zero_results.csv", index=False)
        res[res["family"].notna()][
            ["family", "scope", "cluster", "outcome", "p_upper_mc", "mc_se_p_upper", "p_holm",
             "m_in_family"]].assign(alpha=ALPHA, reject_holm=lambda d: d["p_holm"] < ALPHA
                                    ).to_csv(tdir / "adjusted_p_values.csv", index=False)
        pat, kdist = pattern_tables(scopes)
        pat.to_csv(tdir / "observed_vs_simulated_zero_patterns.csv", index=False)
        kdist.to_csv(tdir / "observed_vs_simulated_zero_count_distribution.csv", index=False)
        pd.DataFrame([{"cluster": c, "n_schools": fitted[c]["n_schools"],
                       "pooled_learners": fitted[c]["pooled_learners"],
                       **{f"p_{COMP_LABELS[j]}": fitted[c]["p"][j] for j in range(N_COMP)}}
                      for c in labels]).to_csv(tdir / "cluster_overview.csv", index=False)

        # ---- diagnostics -------------------------------------------------- #
        val_rows, all_ok = [], True
        for _, r in res[res["outcome_type"].isin(["component", "any_zero"])].iterrows():
            se = r["sim_sd"] / math.sqrt(B) if r["sim_sd"] and r["sim_sd"] > 0 else float("nan")
            z = (r["sim_mean"] - r["expected_count"]) / se if se == se and se > 0 else float("nan")
            ok = (abs(z) < 4.0) if z == z else abs(r["sim_mean"] - r["expected_count"]) < 1e-9
            all_ok &= bool(ok)
            val_rows.append({"scope": r["scope"], "cluster": r["cluster"], "outcome": r["outcome"],
                             "analytic_expected": r["expected_count"], "simulated_mean": r["sim_mean"],
                             "monte_carlo_se_of_mean": se, "z_difference": z,
                             "analytic_sd": r["analytic_sd"], "simulated_sd": r["sim_sd"],
                             "pass_abs_z_lt_4": bool(ok)})
        pattern_totals_ok = all(bool((sd["sim_pc"].sum(axis=1) == sd["n_schools"]).all())
                                for sd in scopes)
        write_json(dirs["diagnostics"] / "simulation_validation.json", {
            "method": "vectorised sequential-binomial draw (exact multinomial), actual n_i, "
                      "cluster-specific fixed probabilities; only 32 zero-pattern tallies kept per replicate",
            "n_simulations": B, "random_state": args.random_state,
            "seed_handling": "numpy SeedSequence(random_state).spawn(one child per cluster, sorted labels)",
            "per_replicate_pattern_totals_equal_n_schools": pattern_totals_ok,
            "negative_remaining_cells_per_cluster": {c: sim_info[c]["negative_remaining_cells"] for c in labels},
            "chunk_sizes": {c: sim_info[c]["chunk_size"] for c in labels},
            "analytic_vs_simulated_means_all_pass": bool(all_ok and pattern_totals_ok),
            "analytic_any_zero_method": "inclusion-exclusion over the 32 subsets of components",
            "minimum_attainable_mc_p": 1.0 / (B + 1),
            "plug_in_limitation": "Estimated cluster probabilities are treated as fixed; parameter "
                                  "uncertainty is not represented.",
            "checks": val_rows})
        if not (all_ok and pattern_totals_ok):
            log.warning("Simulation validation flagged a discrepancy; inspect simulation_validation.json.")

        text = build_interpretation(res, fitted, labels, diag, args, B, run_dir.name)
        (dirs["diagnostics"] / "interpretation_summary.txt").write_text(text, encoding="utf-8")

        # ---- figures ------------------------------------------------------ #
        sims = {sd["cluster"]: sd["sim_pc"] for sd in scopes if sd["scope"] == "cluster"}
        fdir = dirs["figures"]
        fig_observed_expected(res, labels, fdir / "observed_expected_zero_rates.png")
        fig_simulation_distributions(res, sims, labels, fdir / "simulation_distributions.png")
        fig_any_zero(res, sims, labels, fdir / "any_zero_simulation.png")
        fig_heatmap(res, labels, fdir / "component_zero_heatmap.png")

        meta["status"] = "completed"
        meta["n_simulations"] = B
        meta["clusters"] = labels
        meta["holm_families"] = {
            "F1_cluster_x_component_upper_tail": "clusters x 5 components",
            "F2_cluster_any_zero_upper_tail": "one any-zero test per cluster",
            "F3_pooled_component_upper_tail": "5 pooled components (descriptive)",
            "F4_pooled_any_zero_upper_tail": "1 pooled any-zero test (descriptive)"}
        meta["notes"] = ["No data fabricated; all numbers derive from the supplied files.",
                         "Excess zeros are not interpreted as proof of reporting errors."]
        log.info("Completed successfully.")
    except DataValidationError as exc:
        log.error("DATA VALIDATION ERROR: %s", exc)
        meta["status"] = "failed_validation"
        meta["error"] = str(exc)
        rc = 1
    except Exception as exc:  # noqa: BLE001
        log.error("UNEXPECTED ERROR: %s\n%s", exc, traceback.format_exc())
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        rc = 2
    finally:
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["elapsed_seconds"] = round(time.time() - t_start, 2)
        try:
            meta["output_files"] = sorted(
                str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())
        except Exception:  # noqa: BLE001
            pass
        write_json(run_dir / "run_metadata.json", meta)
        for h in list(log.handlers):
            h.flush()
            h.close()
            log.removeHandler(h)
    return rc


if __name__ == "__main__":
    sys.exit(main())