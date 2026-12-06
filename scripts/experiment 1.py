#!/usr/bin/env python3
"""
EXPERIMENT 1 — Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset
================================================================================
Study: "A Cluster-Based Analysis of School-Level Literacy Proficiency Patterns
        Across Selected Philippine Regions Using DepEd CRLA 2025–2026 Data"

Purpose:
    Investigates whether the existing primary k = 3 school-level literacy cluster
    solution is disproportionately associated with structural/sampling zero patterns
    across the five proficiency bands (LE, HE, D, T, AGL) without refitting or
    altering the primary clustering model.

Author: Senior Data Scientist (Compositional & Educational Administrative Data)
"""

import os
import re
import sys
import hashlib
import json
import math
import argparse
import itertools
import warnings
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless reproducibility
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

# Suppress non-critical formatting warnings while retaining statistical warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# GLOBAL CONSTANTS & STUDY SPECIFICATIONS
# ==============================================================================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

ENV_PRIMARY_CLUSTER_FILE = "CRLA_PRIMARY_CLUSTER_FILE"

BAND_ORDER = ["LE", "HE", "D", "T", "AGL"]
BAND_FULL_NAMES = {
    "LE": "Low Emerging",
    "HE": "High Emerging",
    "D": "Developing",
    "T": "Transitioning",
    "AGL": "At Grade Level",
}

EXPECTED_FULL_N = 6121
EXPECTED_FILTERED_N = 5841
EXPECTED_EXCLUDED_N = 280
EXPECTED_SENSITIVITY_20_N = 5407
EXPECTED_ZERO_CONTAINING_N = 2094
EXPECTED_ZERO_FREE_N = 3747
EXPECTED_TOTAL_ZERO_CELLS = 2789
EXPECTED_CLUSTER_SIZES = {1: 991, 2: 3580, 3: 1270}
MEAN_TOLERANCE_PCT = 0.05

EXPECTED_CLUSTER_MEANS = {
    1: {"LE": 41.46, "HE": 13.25, "D": 17.74, "T": 27.28, "AGL": 0.28},
    2: {"LE": 28.24, "HE": 12.61, "D": 13.51, "T": 30.28, "AGL": 15.36},
    3: {"LE": 29.57, "HE": 0.21, "D": 10.82, "T": 36.55, "AGL": 22.85},
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_BASE_DIR = PROJECT_ROOT / "outputs" / "robustness_investigation" / "01_zero_patterns"
# These are reassigned to a timestamped run directory after preflight succeeds.
OUTPUT_DIR = OUTPUT_BASE_DIR
FIGURES_DIR = OUTPUT_DIR / "figures"
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"
EXPECTED_DATASET_SHA256 = "4a13a1caab0afbbc92f06ca92b2137369f40d2582bc78dfbe0c8455840867840"
EXPECTED_GBM_FRAC = 0.65


# ==============================================================================
# 1. CANDIDATE EVALUATION & DETERMINISTIC REPOSITORY INSPECTOR
# ==============================================================================
def normalize_cluster_labels(series: pd.Series) -> pd.Series:
    """
    Normalizes raw cluster labels (e.g., 0/1/2, 1/2/3, or 'Cluster 1') into clean
    string representations while preserving original label identity prior to
    canonical size+profile mapping.
    """
    if pd.api.types.is_numeric_dtype(series):
        # Convert float integers like 1.0 -> '1' cleanly
        return series.apply(lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else str(v))
    return series.astype(str).str.strip()


def resolve_canonical_cluster_mapping(
    df_filtered: pd.DataFrame,
    raw_label_col: str,
    schema: Dict[str, str],
    tolerance: float = MEAN_TOLERANCE_PCT,
) -> Tuple[bool, Dict[str, int], Dict[int, int], Dict[int, Dict[str, float]], List[str]]:
    """
    Evaluates all 3! = 6 bijections between the 3 observed cluster labels in a
    candidate file and canonical research Clusters {1, 2, 3}.
    Requires BOTH:
      1. Exact match on cluster sizes: {1: 991, 2: 3580, 3: 1270}
      2. Match within `tolerance` (0.05 pp) on all 15 (cluster x band) arithmetic
         mean percentages computed from original counts divided by n_test_takers.

    Returns:
      (is_exact_match, orig_to_canonical_map, actual_sizes_canonical,
       actual_means_canonical, failure_reasons)
    """
    ncol = schema["n_test_takers"]
    band_cols = [schema[b] for b in BAND_ORDER]

    labels = normalize_cluster_labels(df_filtered[raw_label_col])
    unique_labels = sorted(labels.unique().tolist())
    if len(unique_labels) != 3:
        return (
            False,
            {},
            {},
            {},
            [f"Expected exactly 3 distinct cluster labels, found {len(unique_labels)}: {unique_labels}"],
        )

    # Precompute size and arithmetic mean percentages per original label
    orig_sizes: Dict[str, int] = {}
    orig_means: Dict[str, Dict[str, float]] = {}
    pct_frame = df_filtered[band_cols].div(df_filtered[ncol], axis=0) * 100.0
    pct_frame.columns = BAND_ORDER
    pct_frame["_orig_lbl"] = labels.values

    for lbl, grp in pct_frame.groupby("_orig_lbl"):
        orig_sizes[lbl] = int(len(grp))
        orig_means[lbl] = {b: round(float(grp[b].mean()), 4) for b in BAND_ORDER}

    # Test all 6 permutations of mapping unique_labels -> (1, 2, 3)
    valid_mappings: List[Dict[str, int]] = []
    best_perm = None
    best_error = float("inf")

    for perm in itertools.permutations(unique_labels):
        mapping = {perm[0]: 1, perm[1]: 2, perm[2]: 3}
        size_ok = all(orig_sizes[perm[c - 1]] == EXPECTED_CLUSTER_SIZES[c] for c in [1, 2, 3])
        max_mean_diff = max(
            abs(orig_means[perm[c - 1]][b] - EXPECTED_CLUSTER_MEANS[c][b])
            for c in [1, 2, 3]
            for b in BAND_ORDER
        )
        if size_ok and max_mean_diff <= tolerance:
            valid_mappings.append(mapping)
        if max_mean_diff < best_error:
            best_error = max_mean_diff
            best_perm = mapping

    if len(valid_mappings) == 1:
        chosen = valid_mappings[0]
        inv = {v: k for k, v in chosen.items()}
        actual_sizes = {c: orig_sizes[inv[c]] for c in [1, 2, 3]}
        actual_means = {c: orig_means[inv[c]] for c in [1, 2, 3]}
        return True, chosen, actual_sizes, actual_means, []

    # Build informative diagnostic failure report using closest permutation
    reasons = []
    if len(valid_mappings) > 1:
        reasons.append(f"Ambiguous label mapping: multiple permutations matched ({valid_mappings}).")
    elif best_perm is not None:
        inv = {v: k for k, v in best_perm.items()}
        actual_sizes = {c: orig_sizes[inv[c]] for c in [1, 2, 3]}
        actual_means = {c: orig_means[inv[c]] for c in [1, 2, 3]}
        if actual_sizes != EXPECTED_CLUSTER_SIZES:
            reasons.append(
                f"Cluster sizes mismatch: expected {EXPECTED_CLUSTER_SIZES}, got {actual_sizes} "
                f"(raw counts by original label: {orig_sizes})."
            )
        mean_diffs = []
        for c in [1, 2, 3]:
            for b in BAND_ORDER:
                diff = abs(actual_means[c][b] - EXPECTED_CLUSTER_MEANS[c][b])
                if diff > tolerance:
                    mean_diffs.append(
                        f"C{c} {b}: got {actual_means[c][b]:.2f}% vs exp {EXPECTED_CLUSTER_MEANS[c][b]:.2f}%"
                    )
        if mean_diffs:
            reasons.append("Mean profile mismatch (>0.05 pp): " + "; ".join(mean_diffs))
        return False, best_perm, actual_sizes, actual_means, reasons

    return False, {}, {}, {}, reasons


class RepositoryInspector:
    """Resolve the CRLA data and verify the primary final K-Means/GBM/CLR k=3 run.

    Discovery is intentionally narrow: only final/cluster_assignments.csv files
    backed by their own analysis_configuration.json are eligible automatically.
    Candidate-k subruns and unrelated CSVs are audited separately, not mistaken
    for the primary assignment file.
    """

    REQUIRED_DATA_COLUMNS = [
        "school_id", "n_test_takers",
        "school_low_emerging_total", "school_high_emerging_total",
        "school_developing_total", "school_transitioning_total",
        "school_at_grade_level_total", "region", "division", "language",
    ]

    def __init__(self, root_dir: Path = PROJECT_ROOT):
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.manifest: Dict[str, Any] = {
            "inspection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "root_dir": str(self.root_dir),
            "selected_dataset_path": None,
            "selected_dataset_sha256": None,
            "selected_cluster_path": None,
            "selection_mode": None,
            "cluster_run_metadata": {},
            "schema_mapping": {},
            "candidate_audit": [],
            "equivalent_duplicate_candidates": [],
        }

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame:
        path = Path(path)
        ext = path.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(path, low_memory=False)
        if ext == ".tsv":
            return pd.read_csv(path, sep="\t", low_memory=False)
        if ext == ".parquet":
            return pd.read_parquet(path)
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        if ext == ".feather":
            return pd.read_feather(path)
        raise ValueError(f"Unsupported file extension: {ext}")

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def resolve_dataset_path(self, explicit_path: Optional[str] = None) -> Path:
        configured = explicit_path or os.environ.get("CRLA_DATA_PATH", "").strip()
        if configured:
            path = Path(configured).expanduser()
            if not path.is_absolute():
                path = self.root_dir / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Configured CRLA dataset does not exist: {path}")
            return path

        preferred = self.root_dir / "data" / "CRLA_2025_2026.csv"
        if preferred.is_file():
            return preferred

        # Narrow fallback: look only in data/ rather than scanning every output CSV.
        data_dir = self.root_dir / "data"
        candidates = sorted(data_dir.glob("*.csv")) if data_dir.is_dir() else []
        matching = []
        for candidate in candidates:
            try:
                head = pd.read_csv(candidate, nrows=0)
                if all(c in head.columns for c in self.REQUIRED_DATA_COLUMNS):
                    matching.append(candidate)
            except Exception:
                continue
        if len(matching) == 1:
            return matching[0]
        if len(matching) > 1:
            raise RuntimeError(
                "Multiple CRLA-like datasets found under data/. Pass --data-file to select one: "
                + "; ".join(str(p.relative_to(self.root_dir)) for p in matching)
            )
        raise FileNotFoundError(
            f"Could not find data/CRLA_2025_2026.csv under {self.root_dir}. "
            "Pass --data-file or set CRLA_DATA_PATH."
        )

    def candidate_assignment_paths(self, include_subruns: bool = False) -> List[Path]:
        """Return only assignment artifacts, never the hundreds of unrelated output tables."""
        results_dir = self.root_dir / "outputs" / "crla_clustering_results"
        if not results_dir.is_dir():
            return []
        paths = []
        for path in results_dir.rglob("cluster_assignments.csv"):
            rel = path.relative_to(self.root_dir).as_posix().lower()
            if "candidate_k_evaluation" in rel:
                continue
            if path.parent.name.lower() != "final":
                continue
            if "gbm_adjusted" not in rel:
                continue
            paths.append(path)
        if include_subruns:
            for path in results_dir.rglob("school_assignments.csv"):
                rel = path.relative_to(self.root_dir).as_posix().lower()
                if "candidate_k_evaluation" in rel:
                    paths.append(path)
        return sorted(set(paths), key=lambda p: p.as_posix().lower())

    def scan_workspace(self) -> List[Path]:
        """Compatibility helper for audit mode: dataset + actual assignment artifacts only."""
        result = []
        try:
            result.append(self.resolve_dataset_path())
        except FileNotFoundError:
            pass
        result.extend(self.candidate_assignment_paths(include_subruns=True))
        return sorted(set(result), key=lambda p: p.as_posix().lower())

    def _infer_raw_dataset_schema(self, raw_df: pd.DataFrame) -> Dict[str, str]:
        """Use the dataset's documented column names; do not infer bands from zero counts."""
        missing = [c for c in self.REQUIRED_DATA_COLUMNS if c not in raw_df.columns]
        if missing:
            raise KeyError("CRLA dataset is missing required columns: " + ", ".join(missing))
        if len(raw_df) != EXPECTED_FULL_N:
            raise ValueError(f"Expected {EXPECTED_FULL_N:,} CRLA rows, found {len(raw_df):,}.")
        if raw_df["school_id"].isna().any() or raw_df["school_id"].nunique() != EXPECTED_FULL_N:
            raise ValueError("school_id must be present and unique across all 6,121 source rows.")

        numeric_cols = [
            "n_test_takers", "school_low_emerging_total", "school_high_emerging_total",
            "school_developing_total", "school_transitioning_total", "school_at_grade_level_total",
        ]
        numeric = raw_df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            bad = numeric.isna().sum()
            raise ValueError("Non-numeric/missing count fields: " + str(bad[bad > 0].to_dict()))
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("CRLA count fields must be finite and non-negative.")
        if not np.allclose(values, np.round(values), atol=1e-8, rtol=0):
            raise ValueError("CRLA count fields must be integer-valued.")
        band_cols = [
            "school_low_emerging_total", "school_high_emerging_total",
            "school_developing_total", "school_transitioning_total",
            "school_at_grade_level_total",
        ]
        row_sums = numeric[band_cols].sum(axis=1).to_numpy(dtype=float)
        n_values = numeric["n_test_takers"].to_numpy(dtype=float)
        if not np.array_equal(row_sums, n_values):
            bad_n = int((row_sums != n_values).sum())
            raise ValueError(
                f"Five school-wide proficiency counts do not equal n_test_takers in {bad_n} rows. "
                "Do not proceed until the aggregation discrepancy is reconciled."
            )
        if (n_values <= 0).any():
            raise ValueError("n_test_takers must be positive for every source row.")

        categorical_expected = {"region": 5, "division": 44, "language": 13}
        for col, n_levels in categorical_expected.items():
            if raw_df[col].isna().any() or raw_df[col].nunique(dropna=True) != n_levels:
                raise ValueError(
                    f"Expected {n_levels} non-missing unique values in {col}; "
                    f"found {raw_df[col].nunique(dropna=True)}."
                )

        return {
            "school_id": "school_id",
            "n_test_takers": "n_test_takers",
            "LE": "school_low_emerging_total",
            "HE": "school_high_emerging_total",
            "D": "school_developing_total",
            "T": "school_transitioning_total",
            "AGL": "school_at_grade_level_total",
            "region": "region",
            "division": "division",
            "language": "language",
        }

    def _extract_run_metadata(self, assignment_path: Path) -> Dict[str, Any]:
        rel = self._display_path(assignment_path)
        run_dir = assignment_path.parent.parent if assignment_path.parent.name.lower() == "final" else assignment_path.parent
        config_path = run_dir / "analysis_configuration.json"
        meta: Dict[str, Any] = {
            "relative_path": rel,
            "file_path": rel,
            "run_id": run_dir.name if run_dir.name.startswith("run_") else "unknown_run",
            "algorithm": "unknown",
            "clr_treatment": "unknown",
            "gbm_adjustment": "unknown",
            "gbm_frac": None,
            "gbm_adjust": None,
            "selected_k": None,
            "selected_model": None,
            "status": "metadata_missing",
            "error": None,
            "started_utc": None,
            "written_utc": None,
            "dataset_sha256": None,
            "metadata_sources": [],
            "metadata_path": None,
        }
        if not config_path.is_file():
            return meta
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            meta["status"] = "metadata_unreadable"
            meta["metadata_error"] = str(exc)
            return meta

        gbm = payload.get("gbm") or {}
        dataset = payload.get("dataset") or {}
        selected_model = payload.get("selected_model")
        meta.update({
            "status": payload.get("status"),
            "error": payload.get("error"),
            "started_utc": payload.get("started_utc"),
            "written_utc": payload.get("written_utc"),
            "selected_model": selected_model,
            "selected_k": payload.get("selected_k"),
            "gbm_adjust": gbm.get("adjust"),
            "gbm_frac": gbm.get("frac"),
            "dataset_sha256": dataset.get("sha256"),
            "clr_treatment": "CLR" if "clr" in str(selected_model).lower() else "unknown",
            "algorithm": "K-Means" if selected_model == "kmeans_clr" else str(selected_model or "unknown"),
            "gbm_adjustment": "gbm_adjusted" if gbm.get("adjust") is True else (
                "gbm_unadjusted" if gbm.get("adjust") is False else "unknown"
            ),
            "metadata_sources": [self._display_path(config_path)],
            "metadata_path": self._display_path(config_path),
        })
        return meta

    def _display_path(self, path: Path) -> str:
        path = Path(path).resolve()
        try:
            return path.relative_to(self.root_dir).as_posix()
        except ValueError:
            return str(path)

    @staticmethod
    def _assignment_fingerprint(merged: pd.DataFrame, school_id_col: str, cluster_col: str) -> str:
        compact = pd.DataFrame({
            "school_id": merged[school_id_col].astype(str).str.strip(),
            "cluster_label": normalize_cluster_labels(merged[cluster_col]),
        }).sort_values("school_id", kind="mergesort")
        payload = compact.to_csv(index=False, lineterminator="\n").encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def inspect_candidate_assignment_file(
        self,
        candidate_path: Path,
        raw_df: pd.DataFrame,
        base_schema: Dict[str, str],
        dataset_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Check ID coverage, canonical cluster signature, and final-run metadata."""
        candidate_path = Path(candidate_path).expanduser().resolve()
        meta = self._extract_run_metadata(candidate_path)
        audit: Dict[str, Any] = {
            **meta,
            "n_assignment_records": 0,
            "n_matched_filtered_schools": 0,
            "n_unmatched_filtered_schools": EXPECTED_FILTERED_N,
            "n_distinct_clusters": 0,
            "cluster_id_key": None,
            "cluster_col": None,
            "canonical_label_mapping": {},
            "actual_cluster_sizes": {},
            "actual_cluster_means": {},
            "matches_expected_sizes_and_means": False,
            "matches_primary_model_metadata": False,
            "is_authoritative_match": False,
            "assignment_fingerprint": None,
            "dataset_sha256_matches": None,
            "validation_notes": [],
        }
        try:
            cdf = self._read_table(candidate_path)
        except Exception as exc:
            audit["validation_notes"].append(f"Unreadable assignment file: {exc}")
            return audit

        audit["n_assignment_records"] = int(len(cdf))
        if len(cdf) not in {EXPECTED_FILTERED_N, EXPECTED_FULL_N}:
            audit["validation_notes"].append(
                f"Row count {len(cdf)} is not {EXPECTED_FILTERED_N} or {EXPECTED_FULL_N}."
            )
            return audit

        sid = base_schema["school_id"]
        ncol = base_schema["n_test_takers"]
        if sid in cdf.columns:
            id_col = sid
        else:
            # Only permit an unambiguous exact full-set identifier match.
            raw_ids = set(raw_df[sid].astype(str).str.strip())
            matches = []
            for col in cdf.columns:
                vals = cdf[col].dropna().astype(str).str.strip()
                if vals.nunique() == len(cdf) and set(vals).issubset(raw_ids) and len(vals) == len(cdf):
                    matches.append(col)
            if len(matches) != 1:
                audit["validation_notes"].append(
                    f"Could not identify one unique school-ID column (candidates: {matches})."
                )
                return audit
            id_col = matches[0]

        preferred_cluster_cols = ["cluster_presented", "cluster_id", "cluster", "cluster_label", "label"]
        cluster_col = next((c for c in preferred_cluster_cols if c in cdf.columns and c != id_col), None)
        if cluster_col is None:
            likely = [
                c for c in cdf.columns
                if c != id_col and any(tok in c.lower() for tok in ("cluster", "label", "assign"))
                and cdf[c].dropna().nunique() == 3
            ]
            if len(likely) == 1:
                cluster_col = likely[0]
        if cluster_col is None:
            audit["validation_notes"].append("Could not identify an unambiguous 3-level cluster-label column.")
            return audit

        audit["cluster_id_key"] = id_col
        audit["cluster_col"] = cluster_col
        c_sub = cdf[[id_col, cluster_col]].copy()
        if c_sub[id_col].isna().any():
            audit["validation_notes"].append("Assignment school IDs contain missing values.")
            return audit
        c_sub[id_col] = c_sub[id_col].astype(str).str.strip()
        raw_for_join = raw_df.copy()
        raw_for_join[sid] = raw_for_join[sid].astype(str).str.strip()
        if (c_sub[id_col].str.len() == 0).any() or c_sub[id_col].duplicated().any():
            audit["validation_notes"].append("Assignment school IDs are blank or duplicated.")
            return audit
        if c_sub[cluster_col].isna().any():
            audit["validation_notes"].append("Assignment cluster labels contain missing values.")
            return audit

        filtered = raw_for_join.loc[pd.to_numeric(raw_for_join[ncol], errors="coerce") >= 12]
        try:
            merged = filtered.merge(
                c_sub, left_on=sid, right_on=id_col, how="inner", validate="one_to_one"
            )
        except Exception as exc:
            audit["validation_notes"].append(f"ID join failed one-to-one validation: {exc}")
            return audit

        audit["n_matched_filtered_schools"] = int(len(merged))
        audit["n_unmatched_filtered_schools"] = int(EXPECTED_FILTERED_N - len(merged))
        expected_ids = set(filtered[sid])
        matched_ids = set(merged[sid])
        if len(merged) != EXPECTED_FILTERED_N or matched_ids != expected_ids:
            audit["validation_notes"].append(
                f"Assignment IDs do not exactly cover the retained sample: {len(matched_ids)}/{EXPECTED_FILTERED_N}."
            )
            return audit

        audit["n_distinct_clusters"] = int(merged[cluster_col].nunique(dropna=True))
        matched_sig, mapping, actual_sizes, actual_means, reasons = resolve_canonical_cluster_mapping(
            merged, cluster_col, base_schema, tolerance=MEAN_TOLERANCE_PCT
        )
        audit["canonical_label_mapping"] = mapping
        audit["actual_cluster_sizes"] = actual_sizes
        audit["actual_cluster_means"] = actual_means
        audit["matches_expected_sizes_and_means"] = bool(matched_sig)
        audit["assignment_fingerprint"] = self._assignment_fingerprint(merged, sid, cluster_col)
        if not matched_sig:
            audit["validation_notes"].extend(reasons)

        config_exists = bool(meta.get("metadata_path"))
        sha_matches = None
        if meta.get("dataset_sha256") and dataset_sha256:
            sha_matches = str(meta["dataset_sha256"]).lower() == str(dataset_sha256).lower()
        audit["dataset_sha256_matches"] = sha_matches

        metadata_ok = (
            meta.get("status") == "completed_final"
            and meta.get("error") in (None, "")
            and meta.get("selected_model") == "kmeans_clr"
            and int(meta.get("selected_k") or -1) == 3
            and meta.get("gbm_adjust") is True
            and meta.get("gbm_frac") is not None
            and abs(float(meta["gbm_frac"]) - EXPECTED_GBM_FRAC) < 1e-12
            and sha_matches is True
            and "candidate_k_evaluation" not in self._display_path(candidate_path).lower()
        )
        audit["matches_primary_model_metadata"] = bool(metadata_ok)
        audit["is_authoritative_match"] = bool(matched_sig and metadata_ok)
        if matched_sig and not metadata_ok:
            reasons_meta = []
            if not config_exists:
                reasons_meta.append("analysis_configuration.json is missing")
            if meta.get("status") != "completed_final":
                reasons_meta.append(f"status={meta.get('status')!r}, expected 'completed_final'")
            if meta.get("selected_model") != "kmeans_clr" or int(meta.get("selected_k") or -1) != 3:
                reasons_meta.append(
                    f"selected_model/k={meta.get('selected_model')!r}/{meta.get('selected_k')!r}, expected kmeans_clr/k=3"
                )
            if meta.get("gbm_adjust") is not True or meta.get("gbm_frac") is None or abs(float(meta.get("gbm_frac") or 0) - EXPECTED_GBM_FRAC) >= 1e-12:
                reasons_meta.append("GBM metadata does not specify adjust=true and frac=0.65")
            if sha_matches is not True:
                reasons_meta.append("run dataset SHA-256 does not match the currently selected CRLA file")
            audit["validation_notes"].append("Primary metadata check failed: " + "; ".join(reasons_meta))
        elif audit["is_authoritative_match"]:
            audit["validation_notes"].append(
                "VERIFIED: final K-Means CLR k=3, GBM adjust=true frac=0.65; dataset hash and cluster signature match."
            )
        return audit

    def locate_authoritative_files(
        self,
        explicit_cluster_path: Optional[str] = None,
        explicit_data_path: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], Dict[str, Any]]:
        """Find the dataset and uniquely identify the final primary k=3 assignments.

        If multiple final runs match the full signature but their school-to-cluster
        assignments are identical, keep the newest completed run and record all
        duplicates. If they differ, stop and request an explicit --cluster-file.
        """
        data_path = self.resolve_dataset_path(explicit_data_path)
        raw_df = self._read_table(data_path)
        base_schema = self._infer_raw_dataset_schema(raw_df)
        dataset_sha = self._sha256(data_path)
        self.manifest["selected_dataset_path"] = self._display_path(data_path)
        self.manifest["selected_dataset_sha256"] = dataset_sha

        if explicit_cluster_path:
            target = Path(explicit_cluster_path).expanduser()
            if not target.is_absolute():
                target = self.root_dir / target
            target = target.resolve()
            if not target.is_file():
                raise FileNotFoundError(f"Explicit cluster assignment file does not exist: {target}")
            report = self.inspect_candidate_assignment_file(target, raw_df, base_schema, dataset_sha)
            if not report["matches_expected_sizes_and_means"]:
                raise AssertionError(
                    f"Explicit cluster file failed the primary k=3 signature check: {target}\n- "
                    + "\n- ".join(report["validation_notes"])
                )
            if report.get("metadata_path") and not report.get("matches_primary_model_metadata"):
                raise AssertionError(
                    "Explicit assignment file has a run configuration, but it does not verify as "
                    "the primary GBM-adjusted K-Means CLR k=3 run:\n- "
                    + "\n- ".join(report["validation_notes"])
                )
            report["is_authoritative_match"] = True
            self.manifest["selection_mode"] = "explicit_cli_argument"
            self.manifest["candidate_audit"] = [report]
            chosen_report = report
            selected_path = target
        else:
            candidates = self.candidate_assignment_paths(include_subruns=False)
            reports = [
                self.inspect_candidate_assignment_file(p, raw_df, base_schema, dataset_sha)
                for p in candidates
            ]
            self.manifest["candidate_audit"] = reports
            exact = [r for r in reports if r["is_authoritative_match"]]
            if not exact:
                summary = "\n".join(
                    f"- {r['file_path']}: signature={r['matches_expected_sizes_and_means']}, "
                    f"metadata={r['matches_primary_model_metadata']}; {'; '.join(r['validation_notes'])}"
                    for r in reports
                ) or "- No final GBM-adjusted cluster_assignments.csv artifacts were found."
                raise RuntimeError(
                    "Could not identify a verified primary assignment file. Expected a final "
                    "K-Means CLR k=3 run with GBM adjust=true, frac=0.65 and a matching dataset hash.\n"
                    "Use --cluster-file only after verifying the intended file. Candidate audit:\n" + summary
                )

            fingerprints = {r["assignment_fingerprint"] for r in exact}
            if len(fingerprints) > 1:
                summary = "\n".join(
                    f"- {r['file_path']} | run={r['run_id']} | fingerprint={r['assignment_fingerprint']} | "
                    f"written={r.get('written_utc')}"
                    for r in exact
                )
                raise RuntimeError(
                    "More than one verified primary run exists and the school-to-cluster assignments "
                    "are not identical. Automatic selection is unsafe. Select one explicitly with "
                    "--cluster-file after comparing the runs:\n" + summary
                )

            # Duplicate runs are harmless only because the full school-level partition is identical.
            def recency_key(report: Dict[str, Any]) -> Tuple[str, str]:
                return (str(report.get("written_utc") or ""), str(report.get("run_id") or ""))

            exact_sorted = sorted(exact, key=recency_key)
            chosen_report = exact_sorted[-1]
            selected_path = (self.root_dir / chosen_report["file_path"]).resolve()
            if len(exact_sorted) > 1:
                self.manifest["equivalent_duplicate_candidates"] = [
                    {
                        "file_path": r["file_path"],
                        "run_id": r["run_id"],
                        "written_utc": r.get("written_utc"),
                        "assignment_fingerprint": r["assignment_fingerprint"],
                    }
                    for r in exact_sorted
                ]
            self.manifest["selection_mode"] = (
                "automatic_unique_match" if len(exact_sorted) == 1
                else "automatic_latest_of_identical_verified_duplicates"
            )

        cluster_df = self._read_table(selected_path)
        full_schema = dict(base_schema)
        full_schema["cluster_id_key"] = chosen_report["cluster_id_key"]
        full_schema["cluster"] = chosen_report["cluster_col"]
        self.manifest["selected_cluster_path"] = self._display_path(selected_path)
        self.manifest["cluster_run_metadata"] = chosen_report
        self.manifest["schema_mapping"] = full_schema
        return raw_df, cluster_df, full_schema, chosen_report


# ==============================================================================
# 2. STATISTICAL & COMPOSITIONAL HELPER FUNCTIONS
# ==============================================================================
def cramers_v(contingency_table: pd.DataFrame) -> Tuple[float, float, int, float, np.ndarray, int]:
    """Pearson chi-square and Cramer's V, safely excluding empty margins.

    The returned expected-frequency matrix retains the original table shape so
    downstream crosstab exports remain aligned even when an ordered category is absent.
    """
    obs = contingency_table.to_numpy(dtype=float)
    expected_full = np.zeros_like(obs, dtype=float)
    row_keep = obs.sum(axis=1) > 0
    col_keep = obs.sum(axis=0) > 0
    reduced = obs[np.ix_(row_keep, col_keep)]
    n = float(reduced.sum())
    if n <= 0 or min(reduced.shape, default=0) < 2:
        return 0.0, 1.0, 0, 0.0, expected_full, 0

    chi2, p_val, dof, expected = stats.chi2_contingency(reduced, correction=False)
    expected_full[np.ix_(row_keep, col_keep)] = expected
    r, k = reduced.shape
    min_dim = min(r - 1, k - 1)
    v = math.sqrt(float(chi2) / (n * min_dim)) if min_dim > 0 else 0.0
    sparse_cells = int((expected < 5.0).sum())
    return float(chi2), float(p_val), int(dof), float(v), expected_full, sparse_cells


def permutation_chi2_test(
    x: np.ndarray, y: np.ndarray, n_permutations: int = 10000, seed: int = RANDOM_SEED
) -> Tuple[float, float, float]:
    """
    Monte Carlo permutation test for contingency tables with sparse cells where
    asymptotic chi-square approximation may be unreliable.
    Returns: (observed_chi2, permutation_p_value, cramers_v)
    """
    rng = np.random.default_rng(seed)
    ct = pd.crosstab(x, y)
    obs = ct.to_numpy(dtype=float)
    n = obs.sum()
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n

    with np.errstate(divide="ignore", invalid="ignore"):
        obs_chi2 = np.nansum((obs - expected) ** 2 / expected)

    r, k = obs.shape
    min_dim = min(r - 1, k - 1)
    v = math.sqrt(obs_chi2 / (n * min_dim)) if (n > 0 and min_dim > 0) else 0.0

    _, x_idx = np.unique(x, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    n_rows = int(x_idx.max()) + 1
    n_cols = int(y_idx.max()) + 1

    exceed_count = 0
    y_perm = y_idx.copy()
    for _ in range(n_permutations):
        rng.shuffle(y_perm)
        flat_idx = x_idx * n_cols + y_perm
        counts = np.bincount(flat_idx, minlength=n_rows * n_cols).reshape(n_rows, n_cols)
        with np.errstate(divide="ignore", invalid="ignore"):
            perm_chi2 = np.nansum((counts - expected) ** 2 / expected)
        if perm_chi2 >= obs_chi2 - 1e-12:
            exceed_count += 1

    perm_p = (exceed_count + 1) / (n_permutations + 1)
    return float(obs_chi2), float(perm_p), float(v)


def standardized_residuals(contingency_table: pd.DataFrame) -> pd.DataFrame:
    """Haberman adjusted standardized residuals; empty margins are returned as NaN."""
    obs = contingency_table.to_numpy(dtype=float)
    result = np.full_like(obs, np.nan, dtype=float)
    row_keep = obs.sum(axis=1) > 0
    col_keep = obs.sum(axis=0) > 0
    reduced = obs[np.ix_(row_keep, col_keep)]
    n = float(reduced.sum())
    if n <= 0 or min(reduced.shape, default=0) < 2:
        return pd.DataFrame(result, index=contingency_table.index, columns=contingency_table.columns)
    row_sums = reduced.sum(axis=1, keepdims=True)
    col_sums = reduced.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n
    p_i = row_sums / n
    p_j = col_sums / n
    denom = np.sqrt(expected * (1.0 - p_i) * (1.0 - p_j))
    with np.errstate(divide="ignore", invalid="ignore"):
        adjusted = np.where(denom > 0, (reduced - expected) / denom, np.nan)
    result[np.ix_(row_keep, col_keep)] = adjusted
    return pd.DataFrame(result, index=contingency_table.index, columns=contingency_table.columns)


def effect_size_label(v: float, df_star: int = 1) -> str:
    """Cohen (1988) interpretive benchmark adjusted for min(R-1, C-1)."""
    scale = math.sqrt(max(1, df_star))
    v_adj = v * scale
    if v_adj < 0.10:
        return "Negligible"
    elif v_adj < 0.30:
        return "Small"
    elif v_adj < 0.50:
        return "Medium"
    else:
        return "Large"


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm step-down family-wise adjustment, preserving NaNs and input order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted.tolist()
    p = np.clip(values[valid], 0.0, 1.0)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    m = len(ranked)
    ranked_adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    ranked_adj = np.clip(ranked_adj, 0.0, 1.0)
    restored = np.empty(m, dtype=float)
    restored[order] = ranked_adj
    adjusted[valid] = restored
    return adjusted.tolist()


def format_p_value(value: Any) -> str:
    """Format a p-value without inventing precision below floating-point resolution."""
    try:
        p = float(value)
    except (TypeError, ValueError):
        return "not available"
    if not np.isfinite(p):
        return "not available"
    if p == 0.0:
        return "< 1e-300 (numerical underflow)"
    if p < 0.001:
        return f"{p:.2g}"
    return f"{p:.3f}"


# ==============================================================================
# 3. PREFLIGHT DATA PREPARATION & STRICT VALIDATION
# ==============================================================================
def prepare_and_validate_data(
    raw_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    schema: Dict[str, str],
    run_metadata: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes comprehensive preflight validation before any statistical test or
    file write occurs:
      - Verifies 6,121 unique School IDs in raw CRLA dataset.
      - Verifies 5,841 retained schools (n_test_takers >= 12) and 280 excluded.
      - Verifies no duplicate School IDs in assignment file and 1-to-1 match.
      - Maps original cluster labels transparently to canonical {1, 2, 3} using
        simultaneous size and 5-band arithmetic mean profile verification.
      - Verifies exact dataset-level zero counts (2,094 zero-containing, 3,747
        zero-free, 2,789 total zero cells).
    """
    sid = schema["school_id"]
    cid_key = schema["cluster_id_key"]
    ccol = schema["cluster"]
    ncol = schema["n_test_takers"]

    # 1. Full dataset assertions
    assert len(raw_df) == EXPECTED_FULL_N, (
        f"Preflight Failed: Expected {EXPECTED_FULL_N} rows in full dataset, found {len(raw_df)}."
    )
    assert raw_df[sid].nunique(dropna=True) == EXPECTED_FULL_N, (
        "Preflight Failed: Duplicate or missing School IDs in raw CRLA dataset."
    )

    # 2. Inclusion filter (n_test_takers >= 12) assertions
    full_df = raw_df.copy()
    full_df["included_n12"] = full_df[ncol] >= 12
    assert int(full_df["included_n12"].sum()) == EXPECTED_FILTERED_N, (
        f"Preflight Failed: Filtered sample mismatch (expected {EXPECTED_FILTERED_N}, "
        f"got {int(full_df['included_n12'].sum())})."
    )
    assert int((~full_df["included_n12"]).sum()) == EXPECTED_EXCLUDED_N, (
        f"Preflight Failed: Excluded sample mismatch (expected {EXPECTED_EXCLUDED_N}, "
        f"got {int((~full_df['included_n12']).sum())})."
    )
    assert int((full_df[ncol] >= 20).sum()) == EXPECTED_SENSITIVITY_20_N, (
        f"Preflight Failed: Sensitivity n>=20 count mismatch (expected {EXPECTED_SENSITIVITY_20_N})."
    )

    # 3. Assignment file deduplication & School ID join
    c_sub = cluster_df[[cid_key, ccol]].copy()
    assert c_sub[cid_key].isna().sum() == 0, "Preflight Failed: Missing School IDs in cluster assignment file."
    assert c_sub[cid_key].nunique() == len(c_sub), (
        f"Preflight Failed: Duplicate School IDs in cluster assignment file "
        f"({len(c_sub)} rows vs {c_sub[cid_key].nunique()} unique IDs)."
    )

    filtered_raw = full_df[full_df["included_n12"]].copy()
    merged = pd.merge(
        filtered_raw,
        c_sub,
        left_on=sid,
        right_on=cid_key,
        how="inner",
        validate="one_to_one",
    )

    assert len(merged) == EXPECTED_FILTERED_N, (
        f"Preflight Failed: ID-based merge matched {len(merged)}/{EXPECTED_FILTERED_N} retained schools."
    )
    assert merged[ccol].isna().sum() == 0, "Preflight Failed: Missing cluster labels after School ID join."

    # 4. Transparent size-and-profile canonical cluster label mapping
    merged["original_cluster_label"] = normalize_cluster_labels(merged[ccol])
    is_valid_map, label_map, actual_sizes, actual_means, failure_reasons = resolve_canonical_cluster_mapping(
        merged, "original_cluster_label", schema, tolerance=MEAN_TOLERANCE_PCT
    )
    assert is_valid_map, (
        "Preflight Failed: Candidate cluster assignments do not match primary study cluster sizes "
        "or arithmetic mean proficiency profiles:\n  - " + "\n  - ".join(failure_reasons)
    )

    merged["cluster_id"] = merged["original_cluster_label"].map(label_map).astype(int)
    assert set(merged["cluster_id"].unique()) == {1, 2, 3}, "Canonical cluster IDs must be {1, 2, 3}."

    # Double-check canonical sizes & means post-mapping
    post_sizes = merged["cluster_id"].value_counts().sort_index().to_dict()
    assert post_sizes == EXPECTED_CLUSTER_SIZES, (
        f"Post-mapping cluster size mismatch: expected {EXPECTED_CLUSTER_SIZES}, got {post_sizes}."
    )
    for cid in [1, 2, 3]:
        sub = merged[merged["cluster_id"] == cid]
        for b in BAND_ORDER:
            pct_mean = float((sub[schema[b]] / sub[ncol] * 100.0).mean())
            assert abs(pct_mean - EXPECTED_CLUSTER_MEANS[cid][b]) <= MEAN_TOLERANCE_PCT, (
                f"Post-mapping mean mismatch in Cluster {cid} {b}: {pct_mean:.4f}% vs {EXPECTED_CLUSTER_MEANS[cid][b]:.2f}%"
            )

    # 5. Exact binary zero indicators & zero-pattern assertions
    for b in BAND_ORDER:
        count_col = schema[b]
        zero_col = f"zero_{b}"
        assert (merged[count_col] >= 0).all(), f"Negative counts detected in {count_col}."
        merged[zero_col] = (merged[count_col] == 0).astype(int)
        assert set(merged[zero_col].unique()).issubset({0, 1}), f"Non-binary values in {zero_col}."

    zero_cols = [f"zero_{b}" for b in BAND_ORDER]
    merged["n_zeros"] = merged[zero_cols].sum(axis=1).astype(int)
    merged["has_any_zero"] = (merged["n_zeros"] > 0).astype(int)

    def _zero_cat(k: int) -> str:
        if k == 0:
            return "0 zeros"
        elif k == 1:
            return "1 zero"
        elif k == 2:
            return "2 zeros"
        else:
            return "3 or more zeros"

    merged["zero_count_cat"] = merged["n_zeros"].map(_zero_cat)
    merged["zero_mask"] = (
        merged["zero_LE"].astype(str)
        + merged["zero_HE"].astype(str)
        + merged["zero_D"].astype(str)
        + merged["zero_T"].astype(str)
        + merged["zero_AGL"].astype(str)
    )
    assert (merged["zero_mask"].str.len() == 5).all(), "Every zero_mask must be 5 characters."

    n_with_zero = int(merged["has_any_zero"].sum())
    n_zero_free = int((1 - merged["has_any_zero"]).sum())
    total_zero_cells = int(merged["n_zeros"].sum())

    assert n_with_zero == EXPECTED_ZERO_CONTAINING_N, (
        f"Expected {EXPECTED_ZERO_CONTAINING_N} schools with >=1 zero, found {n_with_zero}."
    )
    assert n_zero_free == EXPECTED_ZERO_FREE_N, (
        f"Expected {EXPECTED_ZERO_FREE_N} zero-free schools, found {n_zero_free}."
    )
    assert n_with_zero + n_zero_free == EXPECTED_FILTERED_N, "Zero-containing + zero-free != 5,841."
    assert total_zero_cells == EXPECTED_TOTAL_ZERO_CELLS, (
        f"Expected {EXPECTED_TOTAL_ZERO_CELLS} total zero cells, found {total_zero_cells}."
    )

    merged["cluster_label"] = merged["cluster_id"].map({1: "Cluster 1", 2: "Cluster 2", 3: "Cluster 3"})

    preflight_summary = {
        "full_dataset_n": EXPECTED_FULL_N,
        "filtered_dataset_n": int(len(merged)),
        "excluded_n": EXPECTED_EXCLUDED_N,
        "sensitivity_n20_count": EXPECTED_SENSITIVITY_20_N,
        "matched_school_ids": int(len(merged)),
        "unmatched_school_ids": int(EXPECTED_FILTERED_N - len(merged)),
        "original_cluster_labels": sorted(merged["original_cluster_label"].unique().tolist()),
        "canonical_cluster_label_mapping": {str(k): int(v) for k, v in label_map.items()},
        "expected_cluster_sizes": {f"Cluster {k}": v for k, v in EXPECTED_CLUSTER_SIZES.items()},
        "actual_cluster_sizes": {f"Cluster {k}": int(v) for k, v in actual_sizes.items()},
        "expected_cluster_mean_profiles_pct": {f"Cluster {k}": v for k, v in EXPECTED_CLUSTER_MEANS.items()},
        "actual_cluster_mean_profiles_pct": {f"Cluster {k}": v for k, v in actual_means.items()},
        "zero_containing_schools": n_with_zero,
        "zero_free_schools": n_zero_free,
        "total_zero_band_cells": total_zero_cells,
        "unique_five_band_zero_masks": int(merged["zero_mask"].nunique()),
        "verified_run_id": run_metadata.get("run_id", "unknown"),
        "verified_algorithm": run_metadata.get("algorithm", "unknown"),
        "verified_clr_treatment": run_metadata.get("clr_treatment", "unknown"),
        "verified_gbm_adjustment": run_metadata.get("gbm_adjustment", "unknown"),
        "all_preflight_assertions_passed": True,
    }
    return full_df, merged, preflight_summary


# ==============================================================================
# 4. DIAGNOSTIC ANALYSES (SECTIONS A THROUGH F)
# ==============================================================================
def run_section_a_individual_zeros(
    full_df: pd.DataFrame, df: pd.DataFrame, schema: Dict[str, str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Section A: Individual zero indicators across full (N=6,121) vs filtered (n=5,841)
    and full contingency tables with cluster membership.
    """
    summary_rows = []
    crosstab_rows = []
    effect_rows = []

    for b in BAND_ORDER:
        count_col = schema[b]
        zcol = f"zero_{b}"

        full_zero_n = int((full_df[count_col] == 0).sum())
        filt_zero_n = int(df[zcol].sum())
        excluded_zero_n = full_zero_n - filt_zero_n

        ct = pd.crosstab(df[zcol], df["cluster_label"]).reindex(
            index=[0, 1], columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
        )
        assert int(ct.to_numpy().sum()) == EXPECTED_FILTERED_N

        chi2, p_val, dof, v, expected, sparse_n = cramers_v(ct)
        sparse_warning = (
            f"WARNING: {sparse_n} cell(s) have expected count < 5"
            if sparse_n > 0
            else "OK: All expected cell counts >= 5"
        )

        c1_zero_n = int(ct.loc[1, "Cluster 1"])
        c2_zero_n = int(ct.loc[1, "Cluster 2"])
        c3_zero_n = int(ct.loc[1, "Cluster 3"])

        summary_rows.append({
            "band": b,
            "band_name": BAND_FULL_NAMES[b],
            "full_dataset_n": EXPECTED_FULL_N,
            "full_dataset_zero_n": full_zero_n,
            "full_dataset_zero_pct": round(full_zero_n / EXPECTED_FULL_N * 100.0, 2),
            "excluded_n12_zero_n": excluded_zero_n,
            "filtered_n": EXPECTED_FILTERED_N,
            "filtered_zero_n": filt_zero_n,
            "filtered_zero_pct": round(filt_zero_n / EXPECTED_FILTERED_N * 100.0, 2),
            "cluster_1_zero_n": c1_zero_n,
            "cluster_1_zero_pct": round(c1_zero_n / EXPECTED_CLUSTER_SIZES[1] * 100.0, 2),
            "cluster_2_zero_n": c2_zero_n,
            "cluster_2_zero_pct": round(c2_zero_n / EXPECTED_CLUSTER_SIZES[2] * 100.0, 2),
            "cluster_3_zero_n": c3_zero_n,
            "cluster_3_zero_pct": round(c3_zero_n / EXPECTED_CLUSTER_SIZES[3] * 100.0, 2),
            "chi2": round(chi2, 4),
            "dof": dof,
            "p_value": p_val,
            "cramers_v": round(v, 4),
            "effect_size_interpretation": effect_size_label(v, min(ct.shape[0] - 1, ct.shape[1] - 1)),
            "sparse_expected_cells_lt5": sparse_n,
            "sparse_cell_warning": sparse_warning,
        })

        effect_rows.append({
            "association_pair": f"Cluster vs {zcol} ({BAND_FULL_NAMES[b]})",
            "analysis_section": "A_Individual_Zero_Indicator",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{ct.shape[0]}x{ct.shape[1]}",
            "chi2": round(chi2, 4),
            "dof": dof,
            "asymptotic_p_value": p_val,
            "permutation_p_value": np.nan,
            "cramers_v": round(v, 4),
            "effect_size_label": effect_size_label(v, min(ct.shape[0] - 1, ct.shape[1] - 1)),
            "min_expected_count": round(float(expected.min()), 2),
            "sparse_cells_lt5": sparse_n,
            "notes": sparse_warning,
        })

        row_totals = ct.sum(axis=1)
        col_totals = ct.sum(axis=0)
        for r_idx, r_val in enumerate([0, 1]):
            state_lbl = f"{b} > 0 (Positive)" if r_val == 0 else f"{b} = 0 (Zero)"
            for c_idx, cname in enumerate(["Cluster 1", "Cluster 2", "Cluster 3"]):
                cnt = int(ct.loc[r_val, cname])
                r_pct = cnt / row_totals.loc[r_val] * 100.0 if row_totals.loc[r_val] > 0 else 0.0
                c_pct = cnt / col_totals.loc[cname] * 100.0
                o_pct = cnt / EXPECTED_FILTERED_N * 100.0
                exp_val = float(expected[r_idx, c_idx])
                crosstab_rows.append({
                    "table_group": f"Individual Band: {b}",
                    "row_category": state_lbl,
                    "cluster": cname,
                    "count": cnt,
                    "row_pct": round(r_pct, 2),
                    "col_pct": round(c_pct, 2),
                    "overall_pct": round(o_pct, 2),
                    "expected_count": round(exp_val, 2),
                    "chi2": round(chi2, 4),
                    "dof": dof,
                    "p_value": p_val,
                    "cramers_v": round(v, 4),
                    "sparse_warning": sparse_warning,
                })

    # The five band-specific tests are one planned family; report Holm-adjusted p-values.
    adjusted = holm_adjust([row["p_value"] for row in summary_rows])
    for i, adjusted_p in enumerate(adjusted):
        summary_rows[i]["holm_adjusted_p_value"] = adjusted_p
        effect_rows[i]["holm_adjusted_p_value"] = adjusted_p

    return pd.DataFrame(summary_rows), pd.DataFrame(crosstab_rows), pd.DataFrame(effect_rows)


def run_section_b_zero_counts(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Section B: Number of zero components per school (0, 1, 2, 3+) cross-tabulated
    against the three existing clusters.
    """
    cat_order = ["0 zeros", "1 zero", "2 zeros", "3 or more zeros"]
    ct = pd.crosstab(df["zero_count_cat"], df["cluster_label"]).reindex(
        index=cat_order, columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    assert int(ct.to_numpy().sum()) == EXPECTED_FILTERED_N

    chi2, p_val, dof, v, expected, sparse_n = cramers_v(ct)
    sparse_warning = (
        f"WARNING: {sparse_n} cell(s) have expected count < 5"
        if sparse_n > 0
        else "OK: All expected cell counts >= 5"
    )

    crosstab_rows = []
    row_totals = ct.sum(axis=1)
    col_totals = ct.sum(axis=0)
    for r_idx, cat in enumerate(cat_order):
        for c_idx, cname in enumerate(["Cluster 1", "Cluster 2", "Cluster 3"]):
            cnt = int(ct.loc[cat, cname])
            r_pct = cnt / row_totals.loc[cat] * 100.0 if row_totals.loc[cat] > 0 else 0.0
            c_pct = cnt / col_totals.loc[cname] * 100.0
            o_pct = cnt / EXPECTED_FILTERED_N * 100.0
            crosstab_rows.append({
                "table_group": "Number of Zero Components",
                "row_category": cat,
                "cluster": cname,
                "count": cnt,
                "row_pct": round(r_pct, 2),
                "col_pct": round(c_pct, 2),
                "overall_pct": round(o_pct, 2),
                "expected_count": round(float(expected[r_idx, c_idx]), 2),
                "chi2": round(chi2, 4),
                "dof": dof,
                "p_value": p_val,
                "cramers_v": round(v, 4),
                "sparse_warning": sparse_warning,
            })

    effect_row = {
        "association_pair": "Cluster vs Zero-Component Count Category (0, 1, 2, 3+)",
        "analysis_section": "B_Zero_Component_Count",
        "n": EXPECTED_FILTERED_N,
        "table_dimensions": f"{ct.shape[0]}x{ct.shape[1]}",
        "chi2": round(chi2, 4),
        "dof": dof,
        "asymptotic_p_value": p_val,
        "permutation_p_value": np.nan,
        "cramers_v": round(v, 4),
        "effect_size_label": effect_size_label(v, min(ct.shape[0] - 1, ct.shape[1] - 1)),
        "min_expected_count": round(float(expected.min()), 2),
        "sparse_cells_lt5": sparse_n,
        "notes": sparse_warning,
    }

    exact_dist = pd.crosstab(df["n_zeros"], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    return pd.DataFrame(crosstab_rows), exact_dist, effect_row


def run_section_c_joint_patterns(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Section C: Complete 5-character binary zero mask (LE, HE, D, T, AGL) analysis.
    """
    ct = pd.crosstab(df["zero_mask"], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    ct["total_schools"] = ct.sum(axis=1)
    ct = ct.sort_values(by=["total_schools", "zero_mask"], ascending=[False, True])
    assert int(ct["total_schools"].sum()) == EXPECTED_FILTERED_N

    def _describe_mask(mask: str) -> str:
        zero_bands = [BAND_ORDER[i] for i, ch in enumerate(mask) if ch == "1"]
        if not zero_bands:
            return "No zeros (All 5 bands > 0)"
        return "Zero in: " + ", ".join(zero_bands)

    complete_rows = []
    dist_rows = []

    for mask, row in ct.iterrows():
        tot = int(row["total_schools"])
        c1 = int(row["Cluster 1"])
        c2 = int(row["Cluster 2"])
        c3 = int(row["Cluster 3"])
        n_z = mask.count("1")

        c_counts = {"Cluster 1": c1, "Cluster 2": c2, "Cluster 3": c3}
        dom_cluster = max(c_counts, key=c_counts.get)
        dom_share = c_counts[dom_cluster] / tot * 100.0 if tot > 0 else 0.0

        complete_rows.append({
            "zero_mask": mask,
            "zero_bands_description": _describe_mask(mask),
            "n_zeros": n_z,
            "total_schools": tot,
            "pct_of_eligible_sample": round(tot / EXPECTED_FILTERED_N * 100.0, 2),
            "cluster_1_n": c1,
            "cluster_2_n": c2,
            "cluster_3_n": c3,
            "cluster_1_row_pct": round(c1 / tot * 100.0, 2),
            "cluster_2_row_pct": round(c2 / tot * 100.0, 2),
            "cluster_3_row_pct": round(c3 / tot * 100.0, 2),
            "cluster_1_col_pct": round(c1 / EXPECTED_CLUSTER_SIZES[1] * 100.0, 2),
            "cluster_2_col_pct": round(c2 / EXPECTED_CLUSTER_SIZES[2] * 100.0, 2),
            "cluster_3_col_pct": round(c3 / EXPECTED_CLUSTER_SIZES[3] * 100.0, 2),
            "dominant_cluster_in_pattern": dom_cluster,
            "dominant_cluster_share_pct": round(dom_share, 2),
        })

        for cid, cname in [(1, "Cluster 1"), (2, "Cluster 2"), (3, "Cluster 3")]:
            cnt = int(row[cname])
            c_size = EXPECTED_CLUSTER_SIZES[cid]
            dist_rows.append({
                "cluster": cname,
                "cluster_total_n": c_size,
                "zero_mask": mask,
                "zero_bands_description": _describe_mask(mask),
                "n_zeros": n_z,
                "schools_in_cluster_with_pattern": cnt,
                "pct_within_cluster": round(cnt / c_size * 100.0, 2),
                "pct_of_pattern_total": round(cnt / tot * 100.0, 2),
                "pattern_total_schools": tot,
            })

    complete_df = pd.DataFrame(complete_rows)
    dist_df = pd.DataFrame(dist_rows).sort_values(
        by=["cluster", "schools_in_cluster_with_pattern", "zero_mask"],
        ascending=[True, False, True],
    )
    dist_df["rank_within_cluster"] = dist_df.groupby("cluster").cumcount() + 1

    top_df = complete_df[complete_df["total_schools"] >= 25].copy()
    rare_df = complete_df[complete_df["total_schools"] < 25]
    if len(rare_df) > 0:
        r_tot = int(rare_df["total_schools"].sum())
        r_c1 = int(rare_df["cluster_1_n"].sum())
        r_c2 = int(rare_df["cluster_2_n"].sum())
        r_c3 = int(rare_df["cluster_3_n"].sum())
        residual_row = pd.DataFrame([{
            "zero_mask": f"Other ({len(rare_df)} rare masks)",
            "zero_bands_description": "Combined sparse masks (<25 schools each)",
            "n_zeros": -1,
            "total_schools": r_tot,
            "pct_of_eligible_sample": round(r_tot / EXPECTED_FILTERED_N * 100.0, 2),
            "cluster_1_n": r_c1,
            "cluster_2_n": r_c2,
            "cluster_3_n": r_c3,
            "cluster_1_row_pct": round(r_c1 / r_tot * 100.0, 2) if r_tot > 0 else 0.0,
            "cluster_2_row_pct": round(r_c2 / r_tot * 100.0, 2) if r_tot > 0 else 0.0,
            "cluster_3_row_pct": round(r_c3 / r_tot * 100.0, 2) if r_tot > 0 else 0.0,
            "cluster_1_col_pct": round(r_c1 / EXPECTED_CLUSTER_SIZES[1] * 100.0, 2),
            "cluster_2_col_pct": round(r_c2 / EXPECTED_CLUSTER_SIZES[2] * 100.0, 2),
            "cluster_3_col_pct": round(r_c3 / EXPECTED_CLUSTER_SIZES[3] * 100.0, 2),
            "dominant_cluster_in_pattern": "Mixed",
            "dominant_cluster_share_pct": np.nan,
        }])
        presentation_df = pd.concat([top_df, residual_row], ignore_index=True)
    else:
        presentation_df = top_df

    return complete_df, dist_df, presentation_df


def run_section_d_cluster_associations(
    df: pd.DataFrame,
    effect_rows_a: pd.DataFrame,
    effect_row_b: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Section D: Consolidated Cluster-vs-Zero summary table and comprehensive
    Cramér's V table including permutation-based & aggregated testing for sparse
    joint zero masks.
    """
    consolidated_rows = []
    for cid in [1, 2, 3]:
        sub = df[df["cluster_id"] == cid]
        tot = len(sub)
        no_zero = int((sub["has_any_zero"] == 0).sum())
        any_zero = int((sub["has_any_zero"] == 1).sum())
        z_le = int(sub["zero_LE"].sum())
        z_he = int(sub["zero_HE"].sum())
        z_d = int(sub["zero_D"].sum())
        z_t = int(sub["zero_T"].sum())
        z_agl = int(sub["zero_AGL"].sum())
        mean_zeros = float(sub["n_zeros"].mean())
        sd_zeros = float(sub["n_zeros"].std(ddof=1))

        consolidated_rows.append({
            "cluster": f"Cluster {cid}",
            "total_schools": tot,
            "without_zeros_n": no_zero,
            "without_zeros_pct": round(no_zero / tot * 100.0, 2),
            "at_least_one_zero_n": any_zero,
            "at_least_one_zero_pct": round(any_zero / tot * 100.0, 2),
            "zero_LE_n": z_le,
            "zero_LE_pct": round(z_le / tot * 100.0, 2),
            "zero_HE_n": z_he,
            "zero_HE_pct": round(z_he / tot * 100.0, 2),
            "zero_D_n": z_d,
            "zero_D_pct": round(z_d / tot * 100.0, 2),
            "zero_T_n": z_t,
            "zero_T_pct": round(z_t / tot * 100.0, 2),
            "zero_AGL_n": z_agl,
            "zero_AGL_pct": round(z_agl / tot * 100.0, 2),
            "mean_zero_components": round(mean_zeros, 4),
            "sd_zero_components": round(sd_zeros, 4),
        })

    tot_all = len(df)
    consolidated_rows.append({
        "cluster": "All Retained Schools (n >= 12)",
        "total_schools": tot_all,
        "without_zeros_n": int((df["has_any_zero"] == 0).sum()),
        "without_zeros_pct": round((df["has_any_zero"] == 0).mean() * 100.0, 2),
        "at_least_one_zero_n": int((df["has_any_zero"] == 1).sum()),
        "at_least_one_zero_pct": round((df["has_any_zero"] == 1).mean() * 100.0, 2),
        "zero_LE_n": int(df["zero_LE"].sum()),
        "zero_LE_pct": round(df["zero_LE"].mean() * 100.0, 2),
        "zero_HE_n": int(df["zero_HE"].sum()),
        "zero_HE_pct": round(df["zero_HE"].mean() * 100.0, 2),
        "zero_D_n": int(df["zero_D"].sum()),
        "zero_D_pct": round(df["zero_D"].mean() * 100.0, 2),
        "zero_T_n": int(df["zero_T"].sum()),
        "zero_T_pct": round(df["zero_T"].mean() * 100.0, 2),
        "zero_AGL_n": int(df["zero_AGL"].sum()),
        "zero_AGL_pct": round(df["zero_AGL"].mean() * 100.0, 2),
        "mean_zero_components": round(float(df["n_zeros"].mean()), 4),
        "sd_zero_components": round(float(df["n_zeros"].std(ddof=1)), 4),
    })

    ct_any = pd.crosstab(df["has_any_zero"], df["cluster_label"]).reindex(
        index=[0, 1], columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_any, p_any, dof_any, v_any, exp_any, sparse_any = cramers_v(ct_any)

    any_ct_rows = []
    row_tots = ct_any.sum(axis=1)
    col_tots = ct_any.sum(axis=0)
    for r_idx, r_val in enumerate([0, 1]):
        lbl = "No zeros (Complete positive)" if r_val == 0 else "At least one zero (>= 1 zero)"
        for c_idx, cname in enumerate(["Cluster 1", "Cluster 2", "Cluster 3"]):
            cnt = int(ct_any.loc[r_val, cname])
            any_ct_rows.append({
                "table_group": "Any-Zero Status",
                "row_category": lbl,
                "cluster": cname,
                "count": cnt,
                "row_pct": round(cnt / row_tots.loc[r_val] * 100.0, 2),
                "col_pct": round(cnt / col_tots.loc[cname] * 100.0, 2),
                "overall_pct": round(cnt / EXPECTED_FILTERED_N * 100.0, 2),
                "expected_count": round(float(exp_any[r_idx, c_idx]), 2),
                "chi2": round(chi2_any, 4),
                "dof": dof_any,
                "p_value": p_any,
                "cramers_v": round(v_any, 4),
                "sparse_warning": "OK: All expected cell counts >= 5" if sparse_any == 0 else f"WARNING: {sparse_any} sparse cells",
            })

    effect_any = {
        "association_pair": "Cluster vs Any-Zero Status (0 vs >=1 zero)",
        "analysis_section": "D_Consolidated_Associations",
        "n": EXPECTED_FILTERED_N,
        "table_dimensions": f"{ct_any.shape[0]}x{ct_any.shape[1]}",
        "chi2": round(chi2_any, 4),
        "dof": dof_any,
        "asymptotic_p_value": p_any,
        "permutation_p_value": np.nan,
        "cramers_v": round(v_any, 4),
        "effect_size_label": effect_size_label(v_any, 1),
        "min_expected_count": round(float(exp_any.min()), 2),
        "sparse_cells_lt5": sparse_any,
        "notes": "OK: All expected cell counts >= 5",
    }

    ct_mask_full = pd.crosstab(df["zero_mask"], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_m, p_m, dof_m, v_m, exp_m, sparse_m = cramers_v(ct_mask_full)
    _, perm_p_m, _ = permutation_chi2_test(
        df["zero_mask"].to_numpy(), df["cluster_label"].to_numpy(), n_permutations=10000
    )

    effect_mask_full = {
        "association_pair": f"Cluster vs Complete 5-Band Zero Mask ({ct_mask_full.shape[0]} observed patterns)",
        "analysis_section": "D_Consolidated_Associations",
        "n": EXPECTED_FILTERED_N,
        "table_dimensions": f"{ct_mask_full.shape[0]}x{ct_mask_full.shape[1]}",
        "chi2": round(chi2_m, 4),
        "dof": dof_m,
        "asymptotic_p_value": p_m,
        "permutation_p_value": round(perm_p_m, 6),
        "cramers_v": round(v_m, 4),
        "effect_size_label": effect_size_label(v_m, 2),
        "min_expected_count": round(float(exp_m.min()), 2),
        "sparse_cells_lt5": sparse_m,
        "notes": (
            f"Asymptotic chi-square inappropriate due to {sparse_m}/{exp_m.size} cells with E < 5; "
            "verified via 10,000-iteration Monte Carlo permutation test."
        ),
    }

    mask_counts = df["zero_mask"].value_counts()
    frequent_masks = set(mask_counts[mask_counts >= 25].index)
    agg_mask_series = df["zero_mask"].where(df["zero_mask"].isin(frequent_masks), "RARE_TAIL_LT25")
    ct_mask_agg = pd.crosstab(agg_mask_series, df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_ma, p_ma, dof_ma, v_ma, exp_ma, sparse_ma = cramers_v(ct_mask_agg)

    perm_p_ma = np.nan
    if sparse_ma > 0:
        _, perm_p_ma, _ = permutation_chi2_test(
            agg_mask_series.to_numpy(), df["cluster_label"].to_numpy(), n_permutations=5000
        )
    effect_mask_agg = {
        "association_pair": f"Cluster vs Aggregated Joint Zero Mask ({ct_mask_agg.shape[0]} levels: masks n>=25 + pooled tail)",
        "analysis_section": "D_Consolidated_Associations",
        "n": EXPECTED_FILTERED_N,
        "table_dimensions": f"{ct_mask_agg.shape[0]}x{ct_mask_agg.shape[1]}",
        "chi2": round(chi2_ma, 4),
        "dof": dof_ma,
        "asymptotic_p_value": p_ma,
        "permutation_p_value": round(perm_p_ma, 6) if np.isfinite(perm_p_ma) else np.nan,
        "cramers_v": round(v_ma, 4),
        "effect_size_label": effect_size_label(v_ma, min(ct_mask_agg.shape[0] - 1, ct_mask_agg.shape[1] - 1)),
        "min_expected_count": round(float(exp_ma.min()), 2),
        "sparse_cells_lt5": sparse_ma,
        "notes": (
            "All expected cell counts >= 5 after pooling rare patterns (<25 schools)."
            if sparse_ma == 0 else
            f"{sparse_ma} expected cells remain below 5 after pooling; a 5,000-permutation test is also reported."
        ),
    }

    all_effects = pd.concat(
        [
            pd.DataFrame([effect_any, effect_row_b]),
            effect_rows_a,
            pd.DataFrame([effect_mask_full, effect_mask_agg]),
        ],
        ignore_index=True,
    )

    return pd.DataFrame(consolidated_rows), pd.DataFrame(any_ct_rows), all_effects


def run_section_e_divisions(
    df: pd.DataFrame, schema: Dict[str, str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """
    Section E: Division-level (44 SDOs) zero prevalence, cluster distribution,
    Cramér's V, and adjusted standardized residuals.
    """
    div_col = schema["division"]
    reg_col = schema["region"]
    n_col = schema["n_test_takers"]

    assert df[div_col].nunique() == 44, f"Expected 44 divisions, found {df[div_col].nunique()}."

    div_cluster_ct = pd.crosstab(df[div_col], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_dc, p_dc, dof_dc, v_dc, exp_dc, sparse_dc = cramers_v(div_cluster_ct)
    _, perm_p_dc, _ = permutation_chi2_test(
        df[div_col].to_numpy(), df["cluster_label"].to_numpy(), n_permutations=5000
    )
    res_dc = standardized_residuals(div_cluster_ct)

    div_zero_ct = pd.crosstab(df[div_col], df["has_any_zero"]).reindex(columns=[0, 1], fill_value=0)
    chi2_dz, p_dz, dof_dz, v_dz, exp_dz, sparse_dz = cramers_v(div_zero_ct)
    res_dz = standardized_residuals(div_zero_ct)

    div_he_ct = pd.crosstab(df[div_col], df["zero_HE"]).reindex(columns=[0, 1], fill_value=0)
    chi2_dhe, p_dhe, dof_dhe, v_dhe, exp_dhe, sparse_dhe = cramers_v(div_he_ct)
    res_dhe = standardized_residuals(div_he_ct)

    div_agl_ct = pd.crosstab(df[div_col], df["zero_AGL"]).reindex(columns=[0, 1], fill_value=0)
    chi2_dagl, p_dagl, dof_dagl, v_dagl, exp_dagl, sparse_dagl = cramers_v(div_agl_ct)
    res_dagl = standardized_residuals(div_agl_ct)

    mask_counts = df["zero_mask"].value_counts()
    freq_masks = set(mask_counts[mask_counts >= 25].index)
    agg_mask = df["zero_mask"].where(df["zero_mask"].isin(freq_masks), "RARE_TAIL_LT25")
    div_mask_ct = pd.crosstab(df[div_col], agg_mask)
    chi2_dm, p_dm, dof_dm, v_dm, exp_dm, sparse_dm = cramers_v(div_mask_ct)
    _, perm_p_dm, _ = permutation_chi2_test(
        df[div_col].to_numpy(), agg_mask.to_numpy(), n_permutations=5000
    )

    div_zero_rows = []
    div_cluster_rows = []

    for div_name, grp in df.groupby(div_col, sort=True):
        n_sch = len(grp)
        region_val = grp[reg_col].mode().iloc[0]
        any_z_n = int(grp["has_any_zero"].sum())
        z_le_n = int(grp["zero_LE"].sum())
        z_he_n = int(grp["zero_HE"].sum())
        z_d_n = int(grp["zero_D"].sum())
        z_t_n = int(grp["zero_T"].sum())
        z_agl_n = int(grp["zero_AGL"].sum())
        mean_z = float(grp["n_zeros"].mean())
        med_size = float(grp[n_col].median())
        mean_size = float(grp[n_col].mean())

        div_zero_rows.append({
            "division": div_name,
            "region": region_val,
            "school_count": n_sch,
            "median_test_takers": round(med_size, 1),
            "mean_test_takers": round(mean_size, 1),
            "any_zero_n": any_z_n,
            "any_zero_pct": round(any_z_n / n_sch * 100.0, 2),
            "std_res_any_zero": round(float(res_dz.loc[div_name, 1]), 3),
            "zero_LE_n": z_le_n,
            "zero_LE_pct": round(z_le_n / n_sch * 100.0, 2),
            "zero_HE_n": z_he_n,
            "zero_HE_pct": round(z_he_n / n_sch * 100.0, 2),
            "std_res_zero_HE": round(float(res_dhe.loc[div_name, 1]), 3),
            "zero_D_n": z_d_n,
            "zero_D_pct": round(z_d_n / n_sch * 100.0, 2),
            "zero_T_n": z_t_n,
            "zero_T_pct": round(z_t_n / n_sch * 100.0, 2),
            "zero_AGL_n": z_agl_n,
            "zero_AGL_pct": round(z_agl_n / n_sch * 100.0, 2),
            "std_res_zero_AGL": round(float(res_dagl.loc[div_name, 1]), 3),
            "mean_zero_components": round(mean_z, 4),
        })

        c1_n = int(div_cluster_ct.loc[div_name, "Cluster 1"])
        c2_n = int(div_cluster_ct.loc[div_name, "Cluster 2"])
        c3_n = int(div_cluster_ct.loc[div_name, "Cluster 3"])
        div_cluster_rows.append({
            "division": div_name,
            "region": region_val,
            "school_count": n_sch,
            "cluster_1_n": c1_n,
            "cluster_1_pct": round(c1_n / n_sch * 100.0, 2),
            "std_res_cluster_1": round(float(res_dc.loc[div_name, "Cluster 1"]), 3),
            "cluster_2_n": c2_n,
            "cluster_2_pct": round(c2_n / n_sch * 100.0, 2),
            "std_res_cluster_2": round(float(res_dc.loc[div_name, "Cluster 2"]), 3),
            "cluster_3_n": c3_n,
            "cluster_3_pct": round(c3_n / n_sch * 100.0, 2),
            "std_res_cluster_3": round(float(res_dc.loc[div_name, "Cluster 3"]), 3),
        })

    div_zero_df = pd.DataFrame(div_zero_rows).sort_values(by="any_zero_pct", ascending=False)
    div_cluster_df = pd.DataFrame(div_cluster_rows).sort_values(by=["region", "division"])

    div_effects = [
        {
            "association_pair": "Division (44 SDOs) vs Cluster Membership",
            "analysis_section": "E_Division_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{div_cluster_ct.shape[0]}x{div_cluster_ct.shape[1]}",
            "chi2": round(chi2_dc, 4),
            "dof": dof_dc,
            "asymptotic_p_value": p_dc,
            "permutation_p_value": round(perm_p_dc, 6),
            "cramers_v": round(v_dc, 4),
            "effect_size_label": effect_size_label(v_dc, 2),
            "min_expected_count": round(float(exp_dc.min()), 2),
            "sparse_cells_lt5": sparse_dc,
            "notes": f"{sparse_dc} sparse expected cells (<5); verified via 5,000 permutations.",
        },
        {
            "association_pair": "Division (44 SDOs) vs Any-Zero Status",
            "analysis_section": "E_Division_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{div_zero_ct.shape[0]}x{div_zero_ct.shape[1]}",
            "chi2": round(chi2_dz, 4),
            "dof": dof_dz,
            "asymptotic_p_value": p_dz,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_dz, 4),
            "effect_size_label": effect_size_label(v_dz, 1),
            "min_expected_count": round(float(exp_dz.min()), 2),
            "sparse_cells_lt5": sparse_dz,
            "notes": f"{sparse_dz} sparse expected cells (<5).",
        },
        {
            "association_pair": "Division (44 SDOs) vs Zero HE",
            "analysis_section": "E_Division_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{div_he_ct.shape[0]}x{div_he_ct.shape[1]}",
            "chi2": round(chi2_dhe, 4),
            "dof": dof_dhe,
            "asymptotic_p_value": p_dhe,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_dhe, 4),
            "effect_size_label": effect_size_label(v_dhe, 1),
            "min_expected_count": round(float(exp_dhe.min()), 2),
            "sparse_cells_lt5": sparse_dhe,
            "notes": f"{sparse_dhe} sparse expected cells (<5).",
        },
        {
            "association_pair": "Division (44 SDOs) vs Zero AGL",
            "analysis_section": "E_Division_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{div_agl_ct.shape[0]}x{div_agl_ct.shape[1]}",
            "chi2": round(chi2_dagl, 4),
            "dof": dof_dagl,
            "asymptotic_p_value": p_dagl,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_dagl, 4),
            "effect_size_label": effect_size_label(v_dagl, 1),
            "min_expected_count": round(float(exp_dagl.min()), 2),
            "sparse_cells_lt5": sparse_dagl,
            "notes": f"{sparse_dagl} sparse expected cells (<5).",
        },
        {
            "association_pair": "Division (44 SDOs) vs Aggregated Joint Zero Mask",
            "analysis_section": "E_Division_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{div_mask_ct.shape[0]}x{div_mask_ct.shape[1]}",
            "chi2": round(chi2_dm, 4),
            "dof": dof_dm,
            "asymptotic_p_value": p_dm,
            "permutation_p_value": round(perm_p_dm, 6),
            "cramers_v": round(v_dm, 4),
            "effect_size_label": effect_size_label(v_dm, min(div_mask_ct.shape[0] - 1, div_mask_ct.shape[1] - 1)),
            "min_expected_count": round(float(exp_dm.min()), 2),
            "sparse_cells_lt5": sparse_dm,
            "notes": f"{sparse_dm} sparse expected cells (<5); verified via 5,000 permutations.",
        },
    ]

    return div_zero_df, div_cluster_df, div_effects


def run_section_f_region_and_language(
    df: pd.DataFrame, schema: Dict[str, str]
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """
    Section F: Region (5 regions) and Assessment Language (13 languages) diagnostics,
    explicitly preserving the distinction between P(Language | Cluster) and P(Cluster | Language).
    """
    reg_col = schema["region"]
    lang_col = schema["language"]
    n_col = schema["n_test_takers"]

    assert df[reg_col].nunique() == 5, f"Expected 5 regions, found {df[reg_col].nunique()}."
    assert df[lang_col].nunique() == 13, f"Expected 13 languages, found {df[lang_col].nunique()}."

    reg_cluster_ct = pd.crosstab(df[reg_col], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_rc, p_rc, dof_rc, v_rc, exp_rc, sparse_rc = cramers_v(reg_cluster_ct)

    reg_zero_ct = pd.crosstab(df[reg_col], df["has_any_zero"]).reindex(columns=[0, 1], fill_value=0)
    chi2_rz, p_rz, dof_rz, v_rz, exp_rz, sparse_rz = cramers_v(reg_zero_ct)

    reg_rows = []
    for reg_name, grp in df.groupby(reg_col, sort=True):
        n_sch = len(grp)
        c1_n = int((grp["cluster_id"] == 1).sum())
        c2_n = int((grp["cluster_id"] == 2).sum())
        c3_n = int((grp["cluster_id"] == 3).sum())
        reg_rows.append({
            "region": reg_name,
            "school_count": n_sch,
            "pct_of_sample": round(n_sch / EXPECTED_FILTERED_N * 100.0, 2),
            "median_test_takers": round(float(grp[n_col].median()), 1),
            "any_zero_n": int(grp["has_any_zero"].sum()),
            "any_zero_pct": round(grp["has_any_zero"].mean() * 100.0, 2),
            "zero_LE_pct": round(grp["zero_LE"].mean() * 100.0, 2),
            "zero_HE_pct": round(grp["zero_HE"].mean() * 100.0, 2),
            "zero_D_pct": round(grp["zero_D"].mean() * 100.0, 2),
            "zero_T_pct": round(grp["zero_T"].mean() * 100.0, 2),
            "zero_AGL_pct": round(grp["zero_AGL"].mean() * 100.0, 2),
            "mean_zero_components": round(float(grp["n_zeros"].mean()), 4),
            "cluster_1_n": c1_n,
            "P_Cluster1_given_Region_pct": round(c1_n / n_sch * 100.0, 2),
            "P_Region_given_Cluster1_pct": round(c1_n / EXPECTED_CLUSTER_SIZES[1] * 100.0, 2),
            "cluster_2_n": c2_n,
            "P_Cluster2_given_Region_pct": round(c2_n / n_sch * 100.0, 2),
            "P_Region_given_Cluster2_pct": round(c2_n / EXPECTED_CLUSTER_SIZES[2] * 100.0, 2),
            "cluster_3_n": c3_n,
            "P_Cluster3_given_Region_pct": round(c3_n / n_sch * 100.0, 2),
            "P_Region_given_Cluster3_pct": round(c3_n / EXPECTED_CLUSTER_SIZES[3] * 100.0, 2),
        })

    lang_cluster_ct = pd.crosstab(df[lang_col], df["cluster_label"]).reindex(
        columns=["Cluster 1", "Cluster 2", "Cluster 3"], fill_value=0
    )
    chi2_lc, p_lc, dof_lc, v_lc, exp_lc, sparse_lc = cramers_v(lang_cluster_ct)
    _, perm_p_lc, _ = permutation_chi2_test(
        df[lang_col].to_numpy(), df["cluster_label"].to_numpy(), n_permutations=5000
    )

    lang_zero_ct = pd.crosstab(df[lang_col], df["has_any_zero"]).reindex(columns=[0, 1], fill_value=0)
    chi2_lz, p_lz, dof_lz, v_lz, exp_lz, sparse_lz = cramers_v(lang_zero_ct)

    lang_rows = []
    for lang_name, grp in df.groupby(lang_col, sort=True):
        n_sch = len(grp)
        c1_n = int((grp["cluster_id"] == 1).sum())
        c2_n = int((grp["cluster_id"] == 2).sum())
        c3_n = int((grp["cluster_id"] == 3).sum())
        lang_rows.append({
            "assessment_language": lang_name,
            "school_count": n_sch,
            "pct_of_sample": round(n_sch / EXPECTED_FILTERED_N * 100.0, 2),
            "median_test_takers": round(float(grp[n_col].median()), 1),
            "any_zero_n": int(grp["has_any_zero"].sum()),
            "any_zero_pct": round(grp["has_any_zero"].mean() * 100.0, 2),
            "zero_LE_pct": round(grp["zero_LE"].mean() * 100.0, 2),
            "zero_HE_pct": round(grp["zero_HE"].mean() * 100.0, 2),
            "zero_D_pct": round(grp["zero_D"].mean() * 100.0, 2),
            "zero_T_pct": round(grp["zero_T"].mean() * 100.0, 2),
            "zero_AGL_pct": round(grp["zero_AGL"].mean() * 100.0, 2),
            "mean_zero_components": round(float(grp["n_zeros"].mean()), 4),
            "cluster_1_n": c1_n,
            "P_Cluster1_given_Language_pct": round(c1_n / n_sch * 100.0, 2),
            "P_Language_given_Cluster1_pct": round(c1_n / EXPECTED_CLUSTER_SIZES[1] * 100.0, 2),
            "cluster_2_n": c2_n,
            "P_Cluster2_given_Language_pct": round(c2_n / n_sch * 100.0, 2),
            "P_Language_given_Cluster2_pct": round(c2_n / EXPECTED_CLUSTER_SIZES[2] * 100.0, 2),
            "cluster_3_n": c3_n,
            "P_Cluster3_given_Language_pct": round(c3_n / n_sch * 100.0, 2),
            "P_Language_given_Cluster3_pct": round(c3_n / EXPECTED_CLUSTER_SIZES[3] * 100.0, 2),
        })

    reg_df = pd.DataFrame(reg_rows).sort_values(by="school_count", ascending=False)
    lang_df = pd.DataFrame(lang_rows).sort_values(by="school_count", ascending=False)

    for cid in [1, 2, 3]:
        assert abs(reg_df[f"P_Region_given_Cluster{cid}_pct"].sum() - 100.0) < 0.15
        assert abs(lang_df[f"P_Language_given_Cluster{cid}_pct"].sum() - 100.0) < 0.15

    rl_effects = [
        {
            "association_pair": "Region (5 Regions) vs Cluster Membership",
            "analysis_section": "F_Region_Language_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{reg_cluster_ct.shape[0]}x{reg_cluster_ct.shape[1]}",
            "chi2": round(chi2_rc, 4),
            "dof": dof_rc,
            "asymptotic_p_value": p_rc,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_rc, 4),
            "effect_size_label": effect_size_label(v_rc, 2),
            "min_expected_count": round(float(exp_rc.min()), 2),
            "sparse_cells_lt5": sparse_rc,
            "notes": "OK: All expected cell counts >= 5" if sparse_rc == 0 else f"{sparse_rc} sparse cells",
        },
        {
            "association_pair": "Region (5 Regions) vs Any-Zero Status",
            "analysis_section": "F_Region_Language_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{reg_zero_ct.shape[0]}x{reg_zero_ct.shape[1]}",
            "chi2": round(chi2_rz, 4),
            "dof": dof_rz,
            "asymptotic_p_value": p_rz,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_rz, 4),
            "effect_size_label": effect_size_label(v_rz, 1),
            "min_expected_count": round(float(exp_rz.min()), 2),
            "sparse_cells_lt5": sparse_rz,
            "notes": "OK: All expected cell counts >= 5" if sparse_rz == 0 else f"{sparse_rz} sparse cells",
        },
        {
            "association_pair": "Assessment Language (13 Languages) vs Cluster Membership",
            "analysis_section": "F_Region_Language_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{lang_cluster_ct.shape[0]}x{lang_cluster_ct.shape[1]}",
            "chi2": round(chi2_lc, 4),
            "dof": dof_lc,
            "asymptotic_p_value": p_lc,
            "permutation_p_value": round(perm_p_lc, 6),
            "cramers_v": round(v_lc, 4),
            "effect_size_label": effect_size_label(v_lc, 2),
            "min_expected_count": round(float(exp_lc.min()), 2),
            "sparse_cells_lt5": sparse_lc,
            "notes": f"{sparse_lc} sparse expected cells (<5); verified via 5,000 permutations.",
        },
        {
            "association_pair": "Assessment Language (13 Languages) vs Any-Zero Status",
            "analysis_section": "F_Region_Language_Diagnostics",
            "n": EXPECTED_FILTERED_N,
            "table_dimensions": f"{lang_zero_ct.shape[0]}x{lang_zero_ct.shape[1]}",
            "chi2": round(chi2_lz, 4),
            "dof": dof_lz,
            "asymptotic_p_value": p_lz,
            "permutation_p_value": np.nan,
            "cramers_v": round(v_lz, 4),
            "effect_size_label": effect_size_label(v_lz, 1),
            "min_expected_count": round(float(exp_lz.min()), 2),
            "sparse_cells_lt5": sparse_lz,
            "notes": f"{sparse_lz} sparse expected cells (<5).",
        },
    ]

    return reg_df, lang_df, rl_effects


# ==============================================================================
# 5. PUBLICATION-QUALITY VISUALIZATIONS (FIGURES 1 TO 7)
# ==============================================================================
def generate_all_figures(
    df: pd.DataFrame,
    schema: Dict[str, str],
    consolidated_df: pd.DataFrame,
    indiv_summary_df: pd.DataFrame,
    complete_pattern_df: pd.DataFrame,
    div_zero_df: pd.DataFrame,
    div_cluster_df: pd.DataFrame,
) -> List[str]:
    """Generates all 7 required publication-resolution PNG figures (300 DPI)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"

    saved_files = []
    n_col = schema["n_test_takers"]
    clusters = ["Cluster 1", "Cluster 2", "Cluster 3"]
    cluster_ticks = [
        f"Cluster 1\n(n = {EXPECTED_CLUSTER_SIZES[1]:,})",
        f"Cluster 2\n(n = {EXPECTED_CLUSTER_SIZES[2]:,})",
        f"Cluster 3\n(n = {EXPECTED_CLUSTER_SIZES[3]:,})",
    ]

    # FIGURE 1: Stacked bar chart of zero prevalence by cluster
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    c_sub = consolidated_df[consolidated_df["cluster"].isin(clusters)].set_index("cluster").loc[clusters]
    no_zero_pct = c_sub["without_zeros_pct"].to_numpy()
    any_zero_pct = c_sub["at_least_one_zero_pct"].to_numpy()

    x = np.arange(len(clusters))
    width = 0.52
    ax.bar(x, no_zero_pct, width, label="No Zeros (All 5 Bands > 0)", color="#2b5c8f", edgecolor="white")
    ax.bar(x, any_zero_pct, width, bottom=no_zero_pct, label="At Least One Zero (>= 1 Band = 0)", color="#d95f02", edgecolor="white")

    for i in range(len(clusters)):
        if no_zero_pct[i] >= 6.0:
            ax.text(
                x[i], no_zero_pct[i] / 2.0,
                f"{no_zero_pct[i]:.1f}%\n({int(c_sub['without_zeros_n'].iloc[i]):,})",
                ha="center", va="center", color="white", fontweight="bold", fontsize=10,
            )
        if any_zero_pct[i] >= 6.0:
            ax.text(
                x[i], no_zero_pct[i] + any_zero_pct[i] / 2.0,
                f"{any_zero_pct[i]:.1f}%\n({int(c_sub['at_least_one_zero_n'].iloc[i]):,})",
                ha="center", va="center", color="white", fontweight="bold", fontsize=10,
            )

    ax.set_title(
        f"Prevalence of Zero-Valued Proficiency Bands Across Literacy Clusters\n"
        f"(DepEd CRLA 2025–2026 Filtered Sample, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_ylabel("Percentage of Schools Within Cluster (%)")
    ax.set_xlabel("Primary K-Means Literacy Cluster (GBM-Adjusted CLR Coordinates)")
    ax.set_xticks(x)
    ax.set_xticklabels(cluster_ticks)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    sns.despine(top=True, right=True)
    plt.tight_layout()
    f1 = FIGURES_DIR / "fig1_zero_prevalence_by_cluster.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f1.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 2: Heatmap of individual zero indicators by cluster
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    heat_df = indiv_summary_df.set_index("band")[
        ["cluster_1_zero_pct", "cluster_2_zero_pct", "cluster_3_zero_pct"]
    ].loc[BAND_ORDER]
    heat_df.columns = cluster_ticks
    heat_df.index = [f"{b} ({BAND_FULL_NAMES[b]})" for b in BAND_ORDER]

    annot_matrix = np.empty(heat_df.shape, dtype=object)
    for r_i, b in enumerate(BAND_ORDER):
        row_rec = indiv_summary_df.set_index("band").loc[b]
        counts = [row_rec["cluster_1_zero_n"], row_rec["cluster_2_zero_n"], row_rec["cluster_3_zero_n"]]
        pcts = [row_rec["cluster_1_zero_pct"], row_rec["cluster_2_zero_pct"], row_rec["cluster_3_zero_pct"]]
        for c_i in range(3):
            annot_matrix[r_i, c_i] = f"{pcts[c_i]:.1f}%\n(n = {int(counts[c_i]):,})"

    sns.heatmap(
        heat_df,
        annot=annot_matrix,
        fmt="",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Within-Cluster Zero Prevalence (%)", "format": "%.0f%%"},
        linewidths=1.2,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(
        f"Individual Proficiency-Band Zero Prevalence by Cluster\n"
        f"(Within-Cluster Conditional Percentages, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_xlabel("Primary Literacy Cluster")
    ax.set_ylabel("School-Wide Proficiency Band (Ordered)")
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    f2 = FIGURES_DIR / "fig2_individual_zero_heatmap.png"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f2.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 3: Heatmap of frequent joint zero patterns by cluster
    top_patterns = complete_pattern_df.head(10).copy()
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    p_heat = top_patterns.set_index("zero_mask")[
        ["cluster_1_col_pct", "cluster_2_col_pct", "cluster_3_col_pct"]
    ]
    p_heat.columns = cluster_ticks
    p_heat.index = [
        f"{row['zero_mask']}  [{row['zero_bands_description'].replace('Zero in: ', '0: ')}] (N={int(row['total_schools']):,})"
        for _, row in top_patterns.iterrows()
    ]

    p_annot = np.empty(p_heat.shape, dtype=object)
    for r_i, (_, row) in enumerate(top_patterns.iterrows()):
        cnts = [row["cluster_1_n"], row["cluster_2_n"], row["cluster_3_n"]]
        pcts = [row["cluster_1_col_pct"], row["cluster_2_col_pct"], row["cluster_3_col_pct"]]
        for c_i in range(3):
            p_annot[r_i, c_i] = f"{pcts[c_i]:.1f}% ({int(cnts[c_i]):,})"

    sns.heatmap(
        p_heat,
        annot=p_annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=85,
        cbar_kws={"label": "Share of Cluster Schools (%)", "format": "%.0f%%"},
        linewidths=1.0,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(
        f"Top 10 Joint 5-Band Zero Masks (LE-HE-D-T-AGL) Across Clusters\n"
        f"(Within-Cluster Composition & School Counts, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_xlabel("Primary Literacy Cluster")
    ax.set_ylabel("5-Band Binary Zero Mask [LE, HE, D, T, AGL]")
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    f3 = FIGURES_DIR / "fig3_joint_zero_patterns_heatmap.png"
    fig.savefig(f3, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f3.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 4: Bar chart of zero-component count distributions by cluster
    cat_order = ["0 zeros", "1 zero", "2 zeros", "3 or more zeros"]
    ct_cat = pd.crosstab(df["cluster_label"], df["zero_count_cat"], normalize="index").reindex(
        index=clusters, columns=cat_order, fill_value=0.0
    ) * 100.0
    ct_cat_n = pd.crosstab(df["cluster_label"], df["zero_count_cat"]).reindex(
        index=clusters, columns=cat_order, fill_value=0
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    x = np.arange(len(clusters))
    bar_w = 0.19
    palette = ["#1b9e77", "#7570b3", "#e7298a", "#666666"]

    for idx, cat in enumerate(cat_order):
        vals = ct_cat[cat].to_numpy()
        cnts = ct_cat_n[cat].to_numpy()
        offset = (idx - 1.5) * bar_w
        rects = ax.bar(x + offset, vals, bar_w, label=cat, color=palette[idx], edgecolor="white")
        for r_i, rect in enumerate(rects):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 1.0,
                f"{h:.1f}%\n({cnts[r_i]})",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    ax.set_title(
        f"Distribution of Zero-Valued Band Counts per School by Cluster\n"
        f"(Within-Cluster Percentages & Counts, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_ylabel("Percentage of Schools Within Cluster (%)")
    ax.set_xlabel("Primary Literacy Cluster")
    ax.set_xticks(x)
    ax.set_xticklabels(cluster_ticks)
    ax.set_ylim(0, 95)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(title="Zero-Valued Bands per School", frameon=True, loc="upper right")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    f4 = FIGURES_DIR / "fig4_zero_count_distribution_by_cluster.png"
    fig.savefig(f4, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f4.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 5: Division-level zero prevalence plot (44 SDOs ranked)
    div_sorted = div_zero_df.sort_values(by="any_zero_pct", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10.5, 12.5))
    y_pos = np.arange(len(div_sorted))

    reg_palette = dict(zip(sorted(div_sorted["region"].unique()), sns.color_palette("Set2", 5)))
    bar_colors = [reg_palette[r] for r in div_sorted["region"]]

    ax.barh(y_pos, div_sorted["any_zero_pct"], color=bar_colors, edgecolor="#333333", linewidth=0.5, height=0.75)
    overall_zero_pct = EXPECTED_ZERO_CONTAINING_N / EXPECTED_FILTERED_N * 100.0
    ax.axvline(
        overall_zero_pct, color="#b2182b", linestyle="--", linewidth=1.6,
        label=f"Overall Sample Mean ({overall_zero_pct:.1f}%)",
    )

    for i, (_, row) in enumerate(div_sorted.iterrows()):
        ax.text(
            row["any_zero_pct"] + 0.8, i,
            f"{row['any_zero_pct']:.1f}% (n={int(row['school_count'])})",
            va="center", fontsize=8.0,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=reg_palette[r], label=f"Region: {r}")
        for r in sorted(reg_palette.keys())
    ]
    handles.append(plt.Line2D([0], [0], color="#b2182b", linestyle="--", lw=1.6, label=f"Sample Mean ({overall_zero_pct:.1f}%)"))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(div_sorted["division"], fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Schools with At Least One Zero-Valued Band (%)")
    ax.set_ylabel("Schools Division Office (44 SDOs)")
    ax.set_title(
        f"Division-Level Prevalence of Zero-Containing Schools Across 44 SDOs\n"
        f"(Ranked by Any-Zero Prevalence, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.5)
    sns.despine(top=True, right=True)
    plt.tight_layout()
    f5 = FIGURES_DIR / "fig5_division_zero_prevalence.png"
    fig.savefig(f5, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f5.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 6: Division-by-cluster heatmap
    div_c_sorted = div_cluster_df.sort_values(by=["region", "cluster_3_pct", "cluster_1_pct"], ascending=[True, False, False]).copy()
    dc_mat = div_c_sorted.set_index("division")[["cluster_1_pct", "cluster_2_pct", "cluster_3_pct"]]
    dc_mat.columns = ["Cluster 1 (%)", "Cluster 2 (%)", "Cluster 3 (%)"]
    dc_mat.index = [f"{r['division']} [{r['region']}, n={int(r['school_count'])}]" for _, r in div_c_sorted.iterrows()]

    fig, ax = plt.subplots(figsize=(9.5, 13.5))
    sns.heatmap(
        dc_mat,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Within-Division Cluster Share (%)", "format": "%.0f%%"},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title(
        f"School-Level Cluster Composition Across All 44 Schools Division Offices\n"
        f"(Grouped by Region, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_xlabel("Primary Literacy Cluster")
    ax.set_ylabel("Schools Division Office [Region, School Count]")
    ax.tick_params(axis="y", labelsize=8.0, rotation=0)
    plt.tight_layout()
    f6 = FIGURES_DIR / "fig6_division_by_cluster_heatmap.png"
    fig.savefig(f6, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f6.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    # FIGURE 7: School-size versus zero-prevalence plot
    size_bins = [12, 20, 35, 60, 100, 175, 300, 100000]
    size_labels = [
        "12–19\n(n=434)",
        "20–34",
        "35–59",
        "60–99",
        "100–174",
        "175–299",
        "300+",
    ]
    df_tmp = df.copy()
    df_tmp["size_bin"] = pd.cut(df_tmp[n_col], bins=size_bins, right=False, labels=size_labels)
    bin_counts = df_tmp["size_bin"].value_counts().reindex(size_labels)
    exact_labels = [f"{lbl.splitlines()[0]}\n(n={int(bin_counts[lbl]):,})" for lbl in size_labels]
    df_tmp["size_bin_labeled"] = df_tmp["size_bin"].cat.rename_categories(exact_labels)

    size_summary = df_tmp.groupby("size_bin_labeled", observed=False).agg(
        any_zero_pct=("has_any_zero", lambda s: s.mean() * 100.0),
        zero_HE_pct=("zero_HE", lambda s: s.mean() * 100.0),
        zero_AGL_pct=("zero_AGL", lambda s: s.mean() * 100.0),
        zero_D_pct=("zero_D", lambda s: s.mean() * 100.0),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x_s = np.arange(len(size_summary))
    ax.plot(x_s, size_summary["any_zero_pct"], marker="o", lw=2.5, markersize=8, color="#111111", label="Any Zero (>= 1 Band = 0)")
    ax.plot(x_s, size_summary["zero_HE_pct"], marker="s", lw=2.2, markersize=7, color="#d95f02", label="Zero High Emerging (zero_HE = 1)")
    ax.plot(x_s, size_summary["zero_AGL_pct"], marker="^", lw=2.2, markersize=7, color="#7570b3", label="Zero At Grade Level (zero_AGL = 1)")
    ax.plot(x_s, size_summary["zero_D_pct"], marker="d", lw=1.8, linestyle="--", markersize=6, color="#1b9e77", label="Zero Developing (zero_D = 1)")

    for i, row in size_summary.iterrows():
        ax.annotate(
            f"{row['any_zero_pct']:.1f}%",
            (x_s[i], row["any_zero_pct"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title(
        f"Structural Sampling Zeros by School Test-Taker Cohort Size\n"
        f"(CRLA 2025–2026 Retained Sample, n = {EXPECTED_FILTERED_N:,} Schools)",
        pad=14,
    )
    ax.set_xlabel("School Test-Taker Cohort Size (n_test_takers = G1 + G2 + G3)")
    ax.set_ylabel("Prevalence of Zero-Valued Schools (%)")
    ax.set_xticks(x_s)
    ax.set_xticklabels(size_summary["size_bin_labeled"])
    ax.set_ylim(0, 102)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(frameon=True, loc="upper right")
    sns.despine(top=True, right=True)
    plt.tight_layout()
    f7 = FIGURES_DIR / "fig7_school_size_vs_zero_prevalence.png"
    fig.savefig(f7, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(str(f7.relative_to(OUTPUT_DIR)).replace("\\", "/"))

    return saved_files


# ==============================================================================
# 6. MARKDOWN REPORT & DOCUMENTATION GENERATOR
# ==============================================================================
def write_markdown_report(
    out_path: Path,
    schema: Dict[str, str],
    run_metadata: Dict[str, Any],
    preflight_summary: Dict[str, Any],
    indiv_summary_df: pd.DataFrame,
    consolidated_df: pd.DataFrame,
    effect_df: pd.DataFrame,
    complete_pattern_df: pd.DataFrame,
    dist_pattern_df: pd.DataFrame,
    div_zero_df: pd.DataFrame,
    div_cluster_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    lang_df: pd.DataFrame,
    df: pd.DataFrame,
) -> None:
    """
    Writes the comprehensive analytical Markdown report directly grounded in the
    executed statistics without fabricating figures or overstating causal claims.
    """
    v_any = effect_df.loc[effect_df["association_pair"].str.contains("Any-Zero"), "cramers_v"].iloc[0]
    chi2_any = effect_df.loc[effect_df["association_pair"].str.contains("Any-Zero"), "chi2"].iloc[0]

    cnt_effect = effect_df.loc[effect_df["association_pair"].str.contains("Zero-Component Count")].iloc[0]
    v_cnt = cnt_effect["cramers_v"]
    chi2_cnt = cnt_effect["chi2"]

    v_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "cramers_v"].iloc[0]
    chi2_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "chi2"].iloc[0]
    perm_p_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "permutation_p_value"].iloc[0]
    agg_mask_effect = effect_df.loc[effect_df["association_pair"].str.contains("Aggregated Joint Zero Mask")].iloc[0]
    agg_mask_p = agg_mask_effect["permutation_p_value"] if np.isfinite(agg_mask_effect["permutation_p_value"]) else agg_mask_effect["asymptotic_p_value"]
    agg_mask_p_label = "permutation p" if np.isfinite(agg_mask_effect["permutation_p_value"]) else "asymptotic p"

    indiv_map = indiv_summary_df.set_index("band")
    cons_map = consolidated_df.set_index("cluster")

    top_c1 = dist_pattern_df[dist_pattern_df["cluster"] == "Cluster 1"].head(4)
    top_c2 = dist_pattern_df[dist_pattern_df["cluster"] == "Cluster 2"].head(4)
    top_c3 = dist_pattern_df[dist_pattern_df["cluster"] == "Cluster 3"].head(4)

    n_col = schema["n_test_takers"]
    small_12_19 = df[(df[n_col] >= 12) & (df[n_col] < 20)]
    large_20_plus = df[df[n_col] >= 20]

    top_divs = div_zero_df.head(5)
    bot_divs = div_zero_df.tail(5)

    lines = [
        "# Experiment 1: Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset",
        "",
        "## Executive Summary & Verified Model Provenance",
        "",
        "This diagnostic report evaluates whether the primary school-level literacy clustering solution "
        "(*k* = 3 K-Means on five GBM-adjusted centered log-ratio [CLR] coordinates) in the DepEd "
        "2025–2026 Comprehensive Rapid Literacy Assessment (CRLA) dataset is systematically associated "
        "with zero-valued proficiency bands. **No clustering model was refitted or altered**; all "
        "analyses were conducted on the verified primary cluster assignments matched by unique School ID "
        f"(`{schema['school_id']}`) across the retained sample of **n = {EXPECTED_FILTERED_N:,} schools** "
        f"(`{schema['n_test_takers']} >= 12`, out of {EXPECTED_FULL_N:,} total schools).",
        "",
        f"- **Authoritative Assignment File:** `{run_metadata.get('file_path')}`",
        f"- **Run Identifier:** `{run_metadata.get('run_id')}`",
        f"- **Verified Algorithm & Compositional Treatment:** `{run_metadata.get('algorithm')}` | `{run_metadata.get('gbm_adjustment')}` | `{run_metadata.get('clr_treatment')}`",
        f"- **Original-to-Canonical Label Mapping:** `{preflight_summary.get('canonical_cluster_label_mapping')}`",
        "",
        "---",
        "",
        "## Sample Reconciliation & Band-Level Zero Prevalence (Full vs. Filtered)",
        "",
        f"- **Full Dataset:** {EXPECTED_FULL_N:,} schools across 5 regions, 44 divisions, and 13 assessment languages.",
        f"- **Excluded (`n_test_takers < 12`):** {EXPECTED_EXCLUDED_N:,} schools.",
        f"- **Retained Primary Sample (`n_test_takers >= 12`):** {EXPECTED_FILTERED_N:,} schools.",
        f"  - Schools with at least one zero-valued band: **{EXPECTED_ZERO_CONTAINING_N:,}** ({EXPECTED_ZERO_CONTAINING_N / EXPECTED_FILTERED_N * 100:.2f}%)",
        f"  - Schools with strictly positive counts in all five bands: **{EXPECTED_ZERO_FREE_N:,}** ({EXPECTED_ZERO_FREE_N / EXPECTED_FILTERED_N * 100:.2f}%)",
        f"  - Total zero-valued band cells across retained schools: **{EXPECTED_TOTAL_ZERO_CELLS:,}**",
        "",
        "| Band | Full Name | Full Dataset Zeros (N=6,121) | Excluded Zeros (n<12) | Retained Zeros (n=5,841) | Retained Zero % | Cluster 1 Zero % (n=991) | Cluster 2 Zero % (n=3,580) | Cluster 3 Zero % (n=1,270) | Cramér's V |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for b in BAND_ORDER:
        r = indiv_map.loc[b]
        lines.append(
            f"| **{b}** | {r['band_name']} | {int(r['full_dataset_zero_n']):,} ({r['full_dataset_zero_pct']:.2f}%) | "
            f"{int(r['excluded_n12_zero_n']):,} | **{int(r['filtered_zero_n']):,}** | **{r['filtered_zero_pct']:.2f}%** | "
            f"{r['cluster_1_zero_pct']:.2f}% ({int(r['cluster_1_zero_n']):,}) | "
            f"{r['cluster_2_zero_pct']:.2f}% ({int(r['cluster_2_zero_n']):,}) | "
            f"{r['cluster_3_zero_pct']:.2f}% ({int(r['cluster_3_zero_n']):,}) | **{r['cramers_v']:.4f}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Interpretation Boundary",
        "",
        "These are descriptive association diagnostics, not an independent validation of the clusters. "
        "The original clustering was fitted using the same five proficiency-band compositions after zero replacement and CLR transformation. "
        "Consequently, an association between cluster membership and the original zero indicators is expected to be possible by construction. "
        "The analyses can document how zero patterns are distributed across the fixed assignments, but cannot by themselves establish that zero replacement caused the clusters or that the clusters are educationally invalid.",
        "",
        "## Answers to Core Diagnostic Questions",
        "",
        "### 1. Are the existing clusters strongly associated with individual zero indicators?",
        "",
        "The five band-specific contingency tables quantify how frequently zero-valued components occur within each existing cluster. "
        "Cramér's *V* summarizes association magnitude; the five raw p-values are accompanied by Holm-adjusted values for this family of tests:", 
        "",
        *[
            f"- **`zero_{b}` ({BAND_FULL_NAMES[b]} = 0):** "
            f"$\\chi^2 = {indiv_map.loc[b, 'chi2']:,.2f}$ (df = 2; raw p = {format_p_value(indiv_map.loc[b, 'p_value'])}; "
            f"Holm-adjusted p = {format_p_value(indiv_map.loc[b, 'holm_adjusted_p_value'])}), "
            f"**Cramér's V = {indiv_map.loc[b, 'cramers_v']:.4f}** ({indiv_map.loc[b, 'effect_size_interpretation']})."
            for b in BAND_ORDER
        ],
        "",
        "### 2. How are zero AGL and zero HE distributed across the clusters?",
        "",
        "The following percentages report zero prevalence within each cluster and the distribution of zero-bearing schools across clusters. They describe the observed partition; they do not establish that a zero pattern caused cluster membership:",
        "",
        f"- **Cluster 1 and `zero_AGL`:** Of the {EXPECTED_CLUSTER_SIZES[1]:,} schools in Cluster 1, **{int(indiv_map.loc['AGL', 'cluster_1_zero_n']):,} ({indiv_map.loc['AGL', 'cluster_1_zero_pct']:.2f}%)** have zero learners in At Grade Level (`AGL = 0`). Conversely, out of all {int(indiv_map.loc['AGL', 'filtered_zero_n']):,} schools with `AGL = 0` in the filtered dataset, **{indiv_map.loc['AGL', 'cluster_1_zero_n'] / indiv_map.loc['AGL', 'filtered_zero_n'] * 100:.2f}%** belong to Cluster 1 (compared to {indiv_map.loc['AGL', 'cluster_2_zero_pct']:.2f}% in Cluster 2 and {indiv_map.loc['AGL', 'cluster_3_zero_pct']:.2f}% in Cluster 3).",
        f"- **Cluster 3 and `zero_HE`:** Of the {EXPECTED_CLUSTER_SIZES[3]:,} schools in Cluster 3, **{int(indiv_map.loc['HE', 'cluster_3_zero_n']):,} ({indiv_map.loc['HE', 'cluster_3_zero_pct']:.2f}%)** have zero learners in High Emerging (`HE = 0`). Conversely, out of all {int(indiv_map.loc['HE', 'filtered_zero_n']):,} schools with `HE = 0` in the filtered dataset, **{indiv_map.loc['HE', 'cluster_3_zero_n'] / indiv_map.loc['HE', 'filtered_zero_n'] * 100:.2f}%** belong to Cluster 3 (compared to {indiv_map.loc['HE', 'cluster_1_zero_pct']:.2f}% in Cluster 1 and {indiv_map.loc['HE', 'cluster_2_zero_pct']:.2f}% in Cluster 2).",
        f"- **Cluster 2 as the predominantly non-zero interior cluster:** Of the {EXPECTED_CLUSTER_SIZES[2]:,} schools in Cluster 2, **{int(cons_map.loc['Cluster 2', 'without_zeros_n']):,} ({cons_map.loc['Cluster 2', 'without_zeros_pct']:.2f}%)** have zero-free compositions across all five bands, accounting for **{cons_map.loc['Cluster 2', 'without_zeros_n'] / EXPECTED_ZERO_FREE_N * 100:.2f}%** of all zero-free schools in the dataset.",
        "",
        "### 3. Do certain joint zero patterns dominate particular clusters?",
        "",
        f"The retained sample contains **{len(complete_pattern_df)} observed 5-character zero masks** (`LE-HE-D-T-AGL`). "
        f"For the unaggregated table, the 10,000-iteration Monte Carlo permutation test gives $\\chi^2 = {chi2_mask:,.2f}$, "
        f"permutation $p = {format_p_value(perm_p_mask)}$, and **Cramér's V = {v_mask:.4f}**. "
        f"A supplementary table pools masks occurring in fewer than 25 schools: $\\chi^2 = {agg_mask_effect['chi2']:,.2f}$ "
        f"(df = {int(agg_mask_effect['dof'])}, {agg_mask_p_label} = {format_p_value(agg_mask_p)}; "
        f"Cramér's V = {agg_mask_effect['cramers_v']:.4f}; sparse expected cells = {int(agg_mask_effect['sparse_cells_lt5'])}). "
        "These tests quantify association in the observed contingency tables; they are not independent validation of the clustering.",
        "",
        "- **Cluster 1 Dominant Masks:**",
    ])

    for _, r in top_c1.iterrows():
        lines.append(
            f"  - `{r['zero_mask']}` ({r['zero_bands_description']}): **{int(r['schools_in_cluster_with_pattern']):,} schools** ({r['pct_within_cluster']:.2f}% of Cluster 1)"
        )

    lines.append("- **Cluster 2 Dominant Masks:**")
    for _, r in top_c2.iterrows():
        lines.append(
            f"  - `{r['zero_mask']}` ({r['zero_bands_description']}): **{int(r['schools_in_cluster_with_pattern']):,} schools** ({r['pct_within_cluster']:.2f}% of Cluster 2)"
        )

    lines.append("- **Cluster 3 Dominant Masks:**")
    for _, r in top_c3.iterrows():
        lines.append(
            f"  - `{r['zero_mask']}` ({r['zero_bands_description']}): **{int(r['schools_in_cluster_with_pattern']):,} schools** ({r['pct_within_cluster']:.2f}% of Cluster 3)"
        )

    lines.extend([
        "",
        "### 4. Does the number of zeros vary substantially between clusters?",
        "",
        f"Cross-tabulating the number of zero bands per school (0, 1, 2, 3+) against cluster membership yields "
        f"$\\chi^2 = {chi2_cnt:,.2f}$ (df = {int(cnt_effect['dof'])}, p = {format_p_value(cnt_effect['asymptotic_p_value'])}) "
        f"and **Cramér's V = {v_cnt:.4f}** ({cnt_effect['effect_size_label']} under the script's descriptive benchmark):",
        "",
        f"- **Cluster 1:** Mean = **{cons_map.loc['Cluster 1', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 1', 'sd_zero_components']:.3f}); only **{cons_map.loc['Cluster 1', 'without_zeros_pct']:.2f}%** are zero-free.",
        f"- **Cluster 2:** Mean = **{cons_map.loc['Cluster 2', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 2', 'sd_zero_components']:.3f}); **{cons_map.loc['Cluster 2', 'without_zeros_pct']:.2f}%** are zero-free.",
        f"- **Cluster 3:** Mean = **{cons_map.loc['Cluster 3', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 3', 'sd_zero_components']:.3f}); only **{cons_map.loc['Cluster 3', 'without_zeros_pct']:.2f}%** are zero-free.",
        "",
        "### 5. Are zero patterns concentrated in certain divisions, regions, or school-size groups?",
        "",
        "The tables below describe how the observed zero indicators vary across the two school-size groups, divisions, regions, and assessment languages:",
        "",
        f"- **School Size (`n_test_takers`):** Any-zero prevalence is **{small_12_19['has_any_zero'].mean() * 100:.2f}%** "
        f"among schools with `12 <= n_test_takers < 20` (n = {len(small_12_19):,}; mean = {small_12_19['n_zeros'].mean():.3f} zero components/school), "
        f"compared with **{large_20_plus['has_any_zero'].mean() * 100:.2f}%** among schools with `n_test_takers >= 20` (n = {len(large_20_plus):,}). "
        "This is a two-group contrast, not evidence of a monotonic trend across all school sizes.",
        "- **Divisions (44 SDOs):** Division-level any-zero prevalence spans from "
        f"**{bot_divs['any_zero_pct'].min():.2f}%** (`{bot_divs.iloc[-1]['division']}`) up to "
        f"**{top_divs['any_zero_pct'].max():.2f}%** (`{top_divs.iloc[0]['division']}`), with division-by-cluster "
        f"Cramér's V = **{effect_df.loc[effect_df['association_pair'].str.contains('Division \\(44 SDOs\\) vs Cluster'), 'cramers_v'].iloc[0]:.4f}** "
        f"and division-by-any-zero Cramér's V = **{effect_df.loc[effect_df['association_pair'].str.contains('Division \\(44 SDOs\\) vs Any-Zero'), 'cramers_v'].iloc[0]:.4f}**. "
        "Haberman adjusted standardized residuals (`std_res_any_zero`, `std_res_zero_HE`, `std_res_zero_AGL` in `division_zero_summary.csv`) are descriptive flags. Because many division-by-outcome cells are inspected, |z| thresholds should not be interpreted as multiplicity-adjusted discoveries; follow-up inference would require a prespecified correction or validation design.",
        "- **Regions & Assessment Languages:** Regional and language distributions are documented in `region_zero_summary.csv` and `language_zero_summary.csv`, explicitly separating $P(\\text{Cluster} \\mid \\text{Language})$ from $P(\\text{Language} \\mid \\text{Cluster})$ to prevent base-rate confusion across major vs. minority mother-tongue languages.",
        "",
        "### 6. What does the diagnostic establish, and what remains unproven?",
        "",
        "- **What is established:** The outputs document the distribution of individual zeros, joint zero masks, zero counts, and administrative descriptors across the fixed primary assignments. The CSV tables provide the corresponding counts, percentages, chi-square statistics, Cramér's V values, p-values, and exploratory division-level residuals.",
        "- **What remains unproven (critical methodological boundary):** Association alone **does not prove** that the GBM zero-replacement imputation values or CLR log-ratio boundary distortion artificially generated these clusters. Genuine educational differences (e.g., small remote schools truly having zero At Grade Level readers, or specific cohorts lacking High Emerging learners) could co-occur with small cohort sizes. Establishing whether the cluster geometry is robust or sensitive to zero-replacement imputation requires **subsequent perturbation and replacement-sensitivity experiments** (e.g., varying multiplicative/Bayesian-multiplicative replacement parameters $\\delta$, testing alternative simplex geometries, and evaluating cluster assignment stability across zero-modified vs. zero-free strata).",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# 7. MAIN EXECUTION PIPELINE & CLI
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EXPERIMENT 1 — Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset"
    )
    parser.add_argument(
        "--data-file", type=str, default=None,
        help="Optional CRLA CSV path. Defaults to data/CRLA_2025_2026.csv under the project root; CRLA_DATA_PATH is also supported.",
    )
    parser.add_argument(
        "--cluster-file", type=str, default=None,
        help="Explicit path to a primary final cluster_assignments.csv. Still subject to ID, cluster-size and profile validation.",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Optional exact output directory. By default, a new timestamped directory is created under outputs/robustness_investigation/01_zero_patterns/.",
    )
    parser.add_argument(
        "--audit-candidates-only", action="store_true",
        help="Audit final assignment artifacts and candidate-k subruns without running the diagnostic pipeline.",
    )
    return parser.parse_args()


def _new_output_directory(requested: Optional[str], root: Path) -> Path:
    if requested:
        path = Path(requested).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is not empty: {path}. "
                "Choose a new --output-dir so previous experiment results are preserved."
            )
        return path

    parent = root / "outputs" / "robustness_investigation" / "01_zero_patterns"
    stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    candidate = parent / stamp
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{stamp}_{suffix:02d}"
        suffix += 1
    return candidate


def main() -> None:
    global OUTPUT_DIR, FIGURES_DIR, INTERMEDIATE_DIR

    args = parse_args()
    print("=" * 88)
    print("EXPERIMENT 1: Zero-Pattern Diagnostics in Philippine CRLA 2025-2026 Dataset")
    print("=" * 88)

    inspector = RepositoryInspector(PROJECT_ROOT)

    if args.audit_candidates_only:
        data_path = inspector.resolve_dataset_path(args.data_file)
        raw_df = inspector._read_table(data_path)
        schema = inspector._infer_raw_dataset_schema(raw_df)
        data_sha = inspector._sha256(data_path)
        reports = [
            inspector.inspect_candidate_assignment_file(p, raw_df, schema, data_sha)
            for p in inspector.candidate_assignment_paths(include_subruns=True)
        ]
        print(json.dumps({
            "dataset": inspector._display_path(data_path),
            "dataset_sha256": data_sha,
            "primary_candidates": reports,
        }, indent=2, default=str))
        return

    # Step 1: dataset resolution + deterministic authoritative assignment selection.
    raw_df, cluster_df, schema, run_metadata = inspector.locate_authoritative_files(
        explicit_cluster_path=args.cluster_file,
        explicit_data_path=args.data_file,
    )
    dataset_path = inspector.manifest["selected_dataset_path"]
    selected_cluster = inspector.manifest["selected_cluster_path"]
    print(f"[1/6] Located dataset: {dataset_path} ({raw_df.shape[0]:,} x {raw_df.shape[1]})")
    print(f"      Dataset SHA256 : {inspector.manifest['selected_dataset_sha256']}")
    print(f"      Located clusters: {selected_cluster} ({len(cluster_df):,} rows)")
    print(f"      Selection mode  : {inspector.manifest['selection_mode']}")
    print(
        f"      Verified model  : run={run_metadata.get('run_id')} | algo={run_metadata.get('algorithm')} | "
        f"GBM adjust={run_metadata.get('gbm_adjust')} frac={run_metadata.get('gbm_frac')} | "
        f"k={run_metadata.get('selected_k')}"
    )
    if inspector.manifest.get("equivalent_duplicate_candidates"):
        print(
            "      Duplicate note : multiple final runs contain the identical school-to-cluster partition; "
            "the newest completed run was selected."
        )

    # Step 2: Strict preflight BEFORE creating outputs.
    full_df, df, preflight_summary = prepare_and_validate_data(
        raw_df, cluster_df, schema, run_metadata
    )
    print(
        f"[2/6] Preflight passed: n = {len(df):,} schools | "
        f"Label mapping: {preflight_summary['canonical_cluster_label_mapping']} | "
        f"Sizes: {preflight_summary['actual_cluster_sizes']}"
    )

    # Create a new output directory only after every core preflight check passes.
    OUTPUT_DIR = _new_output_directory(args.output_dir, PROJECT_ROOT)
    FIGURES_DIR = OUTPUT_DIR / "figures"
    INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"
    FIGURES_DIR.mkdir(parents=True, exist_ok=False)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=False)

    # Step 3: Save a school-level diagnostic extract. School IDs are retained for reproducibility;
    # no learner-level records are present in this file.
    sid = schema["school_id"]
    ncol = schema["n_test_takers"]
    intermediate_cols = [
        sid, "original_cluster_label", "cluster_id", "cluster_label", ncol,
        schema["LE"], schema["HE"], schema["D"], schema["T"], schema["AGL"],
        "zero_LE", "zero_HE", "zero_D", "zero_T", "zero_AGL", "n_zeros", "has_any_zero", "zero_mask",
    ]
    intermediate_path = INTERMEDIATE_DIR / "school_level_zero_diagnostics.csv"
    df[intermediate_cols].to_csv(intermediate_path, index=False)
    print(f"[3/6] Saved intermediate school-level diagnostic file: {intermediate_path}")

    # Step 4: Execute diagnostic sections A through F.
    indiv_summary_df, indiv_ct_df, effect_a_df = run_section_a_individual_zeros(full_df, df, schema)
    cnt_ct_df, _, effect_b_dict = run_section_b_zero_counts(df)
    complete_pattern_df, dist_pattern_df, pres_pattern_df = run_section_c_joint_patterns(df)
    consolidated_df, any_ct_df, all_effects_df = run_section_d_cluster_associations(df, effect_a_df, effect_b_dict)
    div_zero_df, div_cluster_df, div_effects = run_section_e_divisions(df, schema)
    reg_df, lang_df, rl_effects = run_section_f_region_and_language(df, schema)

    master_effects_df = pd.concat(
        [all_effects_df, pd.DataFrame(div_effects), pd.DataFrame(rl_effects)], ignore_index=True
    )
    master_crosstabs_df = pd.concat([any_ct_df, cnt_ct_df, indiv_ct_df], ignore_index=True)

    # Step 5: Export data tables and publication figures.
    outputs_saved = {}
    csv_specs = {
        "zero_pattern_counts.csv": complete_pattern_df,
        "zero_pattern_presentation_table.csv": pres_pattern_df,
        "zero_pattern_distribution_by_cluster.csv": dist_pattern_df,
        "cluster_zero_cross_tabs.csv": master_crosstabs_df,
        "cluster_zero_consolidated_summary.csv": consolidated_df,
        "cluster_zero_effect_sizes.csv": master_effects_df,
        "individual_band_zero_summary.csv": indiv_summary_df,
        "division_zero_summary.csv": div_zero_df,
        "division_cluster_summary.csv": div_cluster_df,
        "region_zero_summary.csv": reg_df,
        "language_zero_summary.csv": lang_df,
    }
    for fname, table_df in csv_specs.items():
        fpath = OUTPUT_DIR / fname
        table_df.to_csv(fpath, index=False)
        outputs_saved[fname] = {"rows": int(len(table_df)), "cols": int(table_df.shape[1])}
    print(f"[4/6] Exported {len(csv_specs)} diagnostic CSV tables to {OUTPUT_DIR}")

    figure_paths = generate_all_figures(
        df=df, schema=schema, consolidated_df=consolidated_df,
        indiv_summary_df=indiv_summary_df, complete_pattern_df=complete_pattern_df,
        div_zero_df=div_zero_df, div_cluster_df=div_cluster_df,
    )
    print(f"[5/6] Generated {len(figure_paths)} publication-resolution PNG figures in {FIGURES_DIR}")

    # Step 6: Write report + provenance manifest.
    readme_path = OUTPUT_DIR / "README.md"
    write_markdown_report(
        out_path=readme_path, schema=schema, run_metadata=run_metadata,
        preflight_summary=preflight_summary, indiv_summary_df=indiv_summary_df,
        consolidated_df=consolidated_df, effect_df=master_effects_df,
        complete_pattern_df=complete_pattern_df, dist_pattern_df=dist_pattern_df,
        div_zero_df=div_zero_df, div_cluster_df=div_cluster_df,
        reg_df=reg_df, lang_df=lang_df, df=df,
    )

    manifest_payload = {
        "experiment_id": "01_zero_patterns",
        "experiment_title": "EXPERIMENT 1 — Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset",
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "random_seed": RANDOM_SEED,
        "authoritative_dataset_path": inspector.manifest["selected_dataset_path"],
        "authoritative_dataset_sha256": inspector.manifest["selected_dataset_sha256"],
        "authoritative_cluster_assignment_path": inspector.manifest["selected_cluster_path"],
        "selection_mode": inspector.manifest["selection_mode"],
        "clustering_model_provenance": {
            "run_id": run_metadata.get("run_id"),
            "algorithm": run_metadata.get("algorithm"),
            "selected_model": run_metadata.get("selected_model"),
            "selected_k": run_metadata.get("selected_k"),
            "clr_treatment": run_metadata.get("clr_treatment"),
            "gbm_adjustment": run_metadata.get("gbm_adjustment"),
            "gbm_adjust": run_metadata.get("gbm_adjust"),
            "gbm_frac": run_metadata.get("gbm_frac"),
            "written_utc": run_metadata.get("written_utc"),
            "dataset_sha256": run_metadata.get("dataset_sha256"),
            "assignment_fingerprint": run_metadata.get("assignment_fingerprint"),
            "metadata_sources": run_metadata.get("metadata_sources", []),
        },
        "repository_inspection": inspector.manifest,
        "preflight_validation": preflight_summary,
        "generated_tables": outputs_saved,
        "generated_figures": [str(p) for p in figure_paths],
        "intermediate_file": str(intermediate_path.relative_to(OUTPUT_DIR)).replace("\\", "/"),
        "report_file": "README.md",
        "statistical_notes": {
            "holm_adjustment": "Applied to the five band-specific cluster-by-zero tests as one family.",
            "division_residuals": "Exploratory descriptive flags; no family-wise multiplicity correction is applied to the many division-level residuals.",
            "interpretation": "Associations are descriptive because the same five-part compositions were used to construct the clustering solution.",
        },
        "all_assertions_passed": True,
    }
    manifest_path = OUTPUT_DIR / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, default=str), encoding="utf-8")

    print(f"[6/6] Completed report ({readme_path}) and manifest ({manifest_path}).")
    print("=" * 88)


if __name__ == "__main__":
    main()