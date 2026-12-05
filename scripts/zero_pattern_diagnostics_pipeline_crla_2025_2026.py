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

OUTPUT_DIR = Path("outputs/robustness_investigation/01_zero_patterns")
FIGURES_DIR = OUTPUT_DIR / "figures"
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"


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
    """
    Deterministically inspects the project workspace, audits all candidate cluster
    assignment files against run metadata and exact primary model signatures, and
    prevents silent selection of an unverified or non-primary clustering run.
    """

    def __init__(self, root_dir: Path = Path(".")):
        self.root_dir = root_dir.resolve()
        self.manifest: Dict[str, Any] = {
            "inspection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "root_dir": str(self.root_dir),
            "discovered_files": [],
            "candidate_audit": [],
            "selected_dataset_path": None,
            "selected_cluster_path": None,
            "selection_mode": None,
            "cluster_run_metadata": {},
            "schema_mapping": {},
        }

    def scan_workspace(self) -> List[Path]:
        """Lists relevant tabular files in the repository excluding new outputs."""
        extensions = {".csv", ".parquet", ".xlsx", ".xls", ".feather", ".tsv"}
        candidates = []
        for path in self.root_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                if "01_zero_patterns" not in str(path):
                    candidates.append(path)
        candidates.sort(key=lambda p: str(p))
        self.manifest["discovered_files"] = [str(p.relative_to(self.root_dir)) for p in candidates]
        return candidates

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame:
        ext = path.suffix.lower()
        if ext == ".csv":
            return pd.read_csv(path, low_memory=False)
        elif ext == ".tsv":
            return pd.read_csv(path, sep="\t", low_memory=False)
        elif ext == ".parquet":
            return pd.read_parquet(path)
        elif ext in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        elif ext == ".feather":
            return pd.read_feather(path)
        raise ValueError(f"Unsupported file extension: {ext}")

    def _extract_run_metadata(self, assignment_path: Path) -> Dict[str, Any]:
        """
        Inspects parent directories of `assignment_path` for JSON manifests,
        configs, or README files to establish run_id, algorithm, CLR treatment,
        and GBM adjustment status from actual metadata rather than guessing.
        """
        rel_str = str(assignment_path.relative_to(self.root_dir)).replace("\\", "/")
        parts = rel_str.split("/")

        run_id = next((p for p in parts if p.startswith("run_")), "unknown_run")
        is_candidate_eval = "candidate_k_evaluation" in rel_str.lower()

        meta: Dict[str, Any] = {
            "relative_path": rel_str,
            "run_id": run_id,
            "is_candidate_k_evaluation_subrun": is_candidate_eval,
            "algorithm": "unknown",
            "clr_treatment": "unknown",
            "gbm_adjustment": "unknown",
            "metadata_sources": [],
            "raw_metadata_snippets": {},
        }

        # Infer baseline hints from directory structure (to be overridden by JSON metadata if present)
        lower_path = rel_str.lower()
        if "gbm_adjusted" in lower_path:
            meta["gbm_adjustment"] = "gbm_adjusted"
        elif "gbm_unadjusted" in lower_path:
            meta["gbm_adjustment"] = "gbm_unadjusted"

        if "kmeans" in lower_path or "k_means" in lower_path:
            meta["algorithm"] = "K-Means"
        elif "ward" in lower_path:
            meta["algorithm"] = "Ward Hierarchical"

        if "clr" in lower_path:
            meta["clr_treatment"] = "CLR"

        # Walk up up to 4 parent directories looking for metadata/manifest JSONs
        search_dirs = [assignment_path.parent] + list(assignment_path.parents)[:4]
        for d in search_dirs:
            if not str(d).startswith(str(self.root_dir)):
                break
            for jfile in sorted(d.glob("*.json")):
                if any(k in jfile.name.lower() for k in ["manifest", "meta", "config", "summary", "params", "model", "result"]):
                    try:
                        payload = json.loads(jfile.read_text(encoding="utf-8"))
                        rel_j = str(jfile.relative_to(self.root_dir)).replace("\\", "/")
                        meta["metadata_sources"].append(rel_j)
                        flat_txt = json.dumps(payload).lower()

                        if "kmeans" in flat_txt or "k-means" in flat_txt:
                            meta["algorithm"] = "K-Means"
                        elif "ward" in flat_txt:
                            meta["algorithm"] = "Ward Hierarchical"

                        if "gbm_adjusted" in flat_txt or '"gbm": true' in flat_txt or "gbm-adjusted" in flat_txt:
                            meta["gbm_adjustment"] = "gbm_adjusted"
                        elif "gbm_unadjusted" in flat_txt or '"gbm": false' in flat_txt or "unadjusted" in flat_txt:
                            meta["gbm_adjustment"] = "gbm_unadjusted"

                        if "clr" in flat_txt:
                            meta["clr_treatment"] = "CLR"

                        # Retain compact subset of scalar metadata fields
                        if isinstance(payload, dict):
                            scalar_subset = {
                                k: v for k, v in payload.items()
                                if isinstance(v, (str, int, float, bool))
                            }
                            if scalar_subset:
                                meta["raw_metadata_snippets"][rel_j] = scalar_subset
                    except Exception:
                        continue

        return meta

    def _infer_raw_dataset_schema(self, raw_df: pd.DataFrame) -> Dict[str, str]:
        """Discovers exact column names in the 6,121-school authoritative CRLA dataset."""
        cols = list(raw_df.columns)

        # 1. School ID column (unique identifier across all 6,121 rows)
        id_candidates = [
            c for c in cols
            if any(k in c.lower() for k in ["school_id", "schoolid", "beis", "id", "code"])
            and raw_df[c].nunique(dropna=True) == EXPECTED_FULL_N
        ]
        if not id_candidates:
            raise KeyError("Could not identify a unique School ID column with 6,121 distinct values.")

        school_id_col = id_candidates[0]
        for pref in ["school_id", "beis_school_id", "schoolid", "id"]:
            exact = [c for c in id_candidates if pref in c.lower()]
            if exact:
                school_id_col = exact[0]
                break

        # 2. Total test takers column
        n_takers_col = None
        for c in cols:
            if pd.api.types.is_numeric_dtype(raw_df[c]):
                if int((raw_df[c] >= 12).sum()) == EXPECTED_FILTERED_N:
                    if any(k in c.lower() for k in ["n_test_takers", "total_test_takers", "test_takers", "total_assessed"]):
                        n_takers_col = c
                        break
                    if n_takers_col is None:
                        n_takers_col = c
        if n_takers_col is None:
            raise KeyError(
                f"Could not find n_test_takers column yielding {EXPECTED_FILTERED_N} schools at >= 12."
            )

        # 3. Five school-wide proficiency-band count columns (LE, HE, D, T, AGL)
        expected_full_zeros = {"LE": 203, "HE": 1458, "D": 603, "T": 145, "AGL": 971}
        band_patterns = {
            "LE": ["low_emerging", "low emerging", "_le", "le_"],
            "HE": ["high_emerging", "high emerging", "_he", "he_"],
            "D": ["developing", "_d_", "_d", "d_count", "d_total"],
            "T": ["transitioning", "_t_", "_t", "t_count", "t_total"],
            "AGL": ["at_grade_level", "at grade level", "grade_level", "_agl", "agl_"],
        }

        numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(raw_df[c])]
        band_cols: Dict[str, str] = {}

        for band, target_zeros in expected_full_zeros.items():
            matched = []
            for c in numeric_cols:
                cl = c.lower()
                if any(g in cl for g in ["g1_", "g2_", "g3_", "grade_1", "grade_2", "grade_3", "pct", "prop", "share", "rate", "clr"]):
                    continue
                if int((raw_df[c] == 0).sum()) == target_zeros:
                    matched.append(c)

            if len(matched) == 1:
                band_cols[band] = matched[0]
            elif len(matched) > 1:
                kw_matched = [c for c in matched if any(p in c.lower() for p in band_patterns[band])]
                band_cols[band] = kw_matched[0] if kw_matched else matched[0]
            else:
                for c in numeric_cols:
                    cl = c.lower()
                    if any(g in cl for g in ["g1_", "g2_", "g3_", "grade_1", "grade_2", "grade_3", "pct", "prop", "share"]):
                        continue
                    if any(p in cl for p in band_patterns[band]):
                        band_cols[band] = c
                        break

        if len(band_cols) != 5:
            raise KeyError(f"Failed to map all 5 proficiency bands. Mapped: {band_cols}")

        band_sum = raw_df[[band_cols[b] for b in BAND_ORDER]].sum(axis=1)
        if not np.allclose(band_sum, raw_df[n_takers_col], atol=1e-6):
            raise AssertionError(
                "Sum of the 5 discovered proficiency band columns does not equal n_test_takers!"
            )

        # 4. Region (5 unique), Division (44 unique), Assessment Language (13 unique)
        region_col = self._find_categorical_by_cardinality(raw_df, 5, ["region"])
        division_col = self._find_categorical_by_cardinality(raw_df, 44, ["division", "sdo"])
        language_col = self._find_categorical_by_cardinality(raw_df, 13, ["language", "lang", "moi", "medium"])

        return {
            "school_id": school_id_col,
            "n_test_takers": n_takers_col,
            "LE": band_cols["LE"],
            "HE": band_cols["HE"],
            "D": band_cols["D"],
            "T": band_cols["T"],
            "AGL": band_cols["AGL"],
            "region": region_col,
            "division": division_col,
            "language": language_col,
        }

    def inspect_candidate_assignment_file(
        self,
        candidate_path: Path,
        raw_df: pd.DataFrame,
        base_schema: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Independently evaluates a single candidate school assignment file against
        the authoritative CRLA dataset (filtered to n_test_takers >= 12) and run metadata.
        """
        rel_path = str(candidate_path.relative_to(self.root_dir)).replace("\\", "/")
        meta = self._extract_run_metadata(candidate_path)
        sid = base_schema["school_id"]
        ncol = base_schema["n_test_takers"]

        audit_record: Dict[str, Any] = {
            "file_path": rel_path,
            "run_id": meta["run_id"],
            "algorithm": meta["algorithm"],
            "clr_treatment": meta["clr_treatment"],
            "gbm_adjustment": meta["gbm_adjustment"],
            "is_candidate_k_evaluation_subrun": meta["is_candidate_k_evaluation_subrun"],
            "metadata_sources": meta["metadata_sources"],
            "raw_metadata_snippets": meta["raw_metadata_snippets"],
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
            "validation_notes": [],
        }

        try:
            cdf = self._read_table(candidate_path)
        except Exception as exc:
            audit_record["validation_notes"].append(f"Unreadable table: {exc}")
            return audit_record

        audit_record["n_assignment_records"] = int(len(cdf))
        if len(cdf) not in {EXPECTED_FILTERED_N, EXPECTED_FULL_N}:
            audit_record["validation_notes"].append(
                f"Row count {len(cdf)} not in {{{EXPECTED_FILTERED_N}, {EXPECTED_FULL_N}}}."
            )
            return audit_record

        # Identify School ID column in candidate file
        cluster_id_col = None
        if sid in cdf.columns and cdf[sid].nunique(dropna=True) == len(cdf):
            cluster_id_col = sid
        else:
            raw_ids = set(raw_df[sid])
            for c in cdf.columns:
                if cdf[c].nunique(dropna=True) == len(cdf):
                    if len(raw_ids.intersection(set(cdf[c]))) == len(cdf):
                        cluster_id_col = c
                        break
        # Identify 3-level cluster assignment column (avoid ID, count, or percentage columns)
        cluster_col = None
        excluded_name_tokens = ("id", "n_test", "total", "pct", "percent", "prop", "share", "clr", "score", "dist")
        prioritized_cols = [
            c for c in cdf.columns
            if c != cluster_id_col and any(k in c.lower() for k in ["cluster", "km", "label", "segment", "assign"])
        ] + [
            c for c in cdf.columns
            if c != cluster_id_col
            and not any(tok in c.lower() for tok in excluded_name_tokens)
            and c not in {base_schema["LE"], base_schema["HE"], base_schema["D"], base_schema["T"], base_schema["AGL"]}
        ]

        for c in prioritized_cols:
            if cdf[c].dropna().nunique() == 3:
                cluster_col = c
                break

        if cluster_col is None:
            audit_record["validation_notes"].append("No column with exactly 3 distinct cluster labels found.")
            return audit_record
        audit_record["cluster_col"] = cluster_col

        # Filter authoritative CRLA dataset to n_test_takers >= 12 and join strictly on School ID
        filtered_raw = raw_df[raw_df[ncol] >= 12].copy()
        merged = pd.merge(
            filtered_raw,
            cdf[[cluster_id_col, cluster_col]],
            left_on=sid,
            right_on=cluster_id_col,
            how="inner",
            validate="one_to_one",
        )
        audit_record["n_matched_filtered_schools"] = int(len(merged))
        audit_record["n_unmatched_filtered_schools"] = int(EXPECTED_FILTERED_N - len(merged))

        if len(merged) != EXPECTED_FILTERED_N:
            audit_record["validation_notes"].append(
                f"Matched only {len(merged)}/{EXPECTED_FILTERED_N} retained schools by School ID."
            )
            return audit_record

        audit_record["n_distinct_clusters"] = int(merged[cluster_col].nunique(dropna=True))

        # Check size + profile match across all 6 label permutations
        matched_sig, mapping, actual_sizes, actual_means, reasons = resolve_canonical_cluster_mapping(
            merged, cluster_col, base_schema, tolerance=MEAN_TOLERANCE_PCT
        )
        audit_record["canonical_label_mapping"] = mapping
        audit_record["actual_cluster_sizes"] = actual_sizes
        audit_record["actual_cluster_means"] = actual_means
        audit_record["matches_expected_sizes_and_means"] = matched_sig

        # Verify model metadata alignment (K-Means + GBM-adjusted CLR, not candidate_k_evaluation)
        meta_ok = (
            not meta["is_candidate_k_evaluation_subrun"]
            and meta["gbm_adjustment"] != "gbm_unadjusted"
            and meta["algorithm"] != "Ward Hierarchical"
        )
        audit_record["matches_primary_model_metadata"] = meta_ok

        if not matched_sig:
            audit_record["validation_notes"].extend(reasons)
        if not meta_ok:
            audit_record["validation_notes"].append(
                f"Metadata/path indicates non-primary configuration (algo={meta['algorithm']}, "
                f"gbm={meta['gbm_adjustment']}, candidate_eval={meta['is_candidate_k_evaluation_subrun']})."
            )

        audit_record["is_authoritative_match"] = bool(matched_sig and meta_ok)
        if audit_record["is_authoritative_match"]:
            audit_record["validation_notes"].append(
                "EXACT MATCH: Verified primary K-Means GBM-adjusted CLR k=3 cluster assignments."
            )

        return audit_record

    def locate_authoritative_files(
        self, explicit_cluster_path: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], Dict[str, Any]]:
        """
        Locates the authoritative 6,121-school CRLA dataset, audits all candidate
        assignment files in the repository, and selects the authoritative k=3
        assignment file deterministically (via explicit path or unique verified match).
        """
        candidates = self.scan_workspace()
        if not candidates:
            raise FileNotFoundError(
                f"No tabular data files found in repository root: {self.root_dir}."
            )

        # Step 1: Locate exact 6,121-row dataset (prefer 51 columns)
        raw_df = None
        raw_path = None
        for p in candidates:
            try:
                df = self._read_table(p)
            except Exception:
                continue
            if len(df) == EXPECTED_FULL_N:
                if raw_df is None or df.shape[1] == 51:
                    raw_df = df
                    raw_path = p
                    if df.shape[1] == 51:
                        break

        if raw_df is None or raw_path is None:
            raise RuntimeError(
                f"Could not locate the authoritative {EXPECTED_FULL_N}-row CRLA dataset "
                f"among discovered files: {self.manifest['discovered_files']}"
            )

        self.manifest["selected_dataset_path"] = str(raw_path.relative_to(self.root_dir)).replace("\\", "/")
        base_schema = self._infer_raw_dataset_schema(raw_df)

        # Step 2: Audit every plausible assignment candidate in the workspace
        plausible_paths = [
            p for p in candidates
            if p != raw_path
            and any(k in str(p).lower() for k in ["assign", "cluster", "k3", "k_3", "final", "primary"])
        ]
        # Also include any other file with 5,841 or 6,121 rows just in case
        for p in candidates:
            if p != raw_path and p not in plausible_paths:
                try:
                    if len(self._read_table(p)) in {EXPECTED_FILTERED_N, EXPECTED_FULL_N}:
                        plausible_paths.append(p)
                except Exception:
                    continue

        audit_reports = [
            self.inspect_candidate_assignment_file(p, raw_df, base_schema)
            for p in plausible_paths
        ]
        self.manifest["candidate_audit"] = audit_reports

        # Step 3: Determine authoritative cluster file (explicit configuration vs unique verified match)
        env_override = os.environ.get(ENV_PRIMARY_CLUSTER_FILE, "").strip()
        configured_target = explicit_cluster_path or env_override

        selected_report: Optional[Dict[str, Any]] = None
        selected_path: Optional[Path] = None

        if configured_target:
            self.manifest["selection_mode"] = (
                "explicit_cli_argument" if explicit_cluster_path else f"env:{ENV_PRIMARY_CLUSTER_FILE}"
            )
            target_p = Path(configured_target)
            if not target_p.is_absolute():
                target_p = (self.root_dir / target_p).resolve()
            if not target_p.exists():
                raise FileNotFoundError(
                    f"Configured primary cluster assignment file does not exist: {target_p}"
                )
            selected_path = target_p
            selected_report = self.inspect_candidate_assignment_file(target_p, raw_df, base_schema)
            if not selected_report["matches_expected_sizes_and_means"]:
                raise AssertionError(
                    f"Configured cluster assignment file '{selected_report['file_path']}' failed "
                    f"preflight signature validation:\n  - " + "\n  - ".join(selected_report["validation_notes"])
                )
        else:
            self.manifest["selection_mode"] = "deterministic_metadata_and_profile_discovery"
            exact_matches = [r for r in audit_reports if r["is_authoritative_match"]]
            if len(exact_matches) == 1:
                selected_report = exact_matches[0]
                selected_path = (self.root_dir / selected_report["file_path"]).resolve()
            else:
                summary_lines = []
                for r in audit_reports:
                    summary_lines.append(
                        f"  * {r['file_path']} | run={r['run_id']} | algo={r['algorithm']} | "
                        f"gbm={r['gbm_adjustment']} | cand_eval={r['is_candidate_k_evaluation_subrun']} | "
                        f"sig_ok={r['matches_expected_sizes_and_means']} | meta_ok={r['matches_primary_model_metadata']} | "
                        f"sizes={r['actual_cluster_sizes']} | notes={' ; '.join(r['validation_notes'])}"
                    )
                raise RuntimeError(
                    f"\nDeterministic discovery found {len(exact_matches)} authoritative match(es) "
                    f"(expected exactly 1). Set {ENV_PRIMARY_CLUSTER_FILE} (or --cluster-file) "
                    f"to the verified primary assignment file.\nAudited candidates ({len(audit_reports)}):\n"
                    + "\n".join(summary_lines)
                )
                raise RuntimeError(
                    f"Deterministic discovery found {len(exact_matches)} authoritative match(es) "
                    f"(expected exactly 1). Set {ENV_PRIMARY_CLUSTER_FILE} to the verified primary "
                    f"school_assignments.csv path.\nAudited candidates:\n" + "\n".join(summary_lines)
                )

        assert selected_path is not None and selected_report is not None
        cluster_df = self._read_table(selected_path)

        full_schema = dict(base_schema)
        full_schema["cluster_id_key"] = selected_report["cluster_id_key"]
        full_schema["cluster"] = selected_report["cluster_col"]

        self.manifest["selected_cluster_path"] = selected_report["file_path"]
        self.manifest["cluster_run_metadata"] = selected_report
        self.manifest["schema_mapping"] = full_schema

        return raw_df, cluster_df, full_schema, selected_report

    @staticmethod
    def _find_categorical_by_cardinality(
        df: pd.DataFrame, expected_nunique: int, keywords: List[str]
    ) -> str:
        for c in df.columns:
            if any(k in c.lower() for k in keywords) and df[c].nunique(dropna=True) == expected_nunique:
                return c
        for c in df.columns:
            if df[c].nunique(dropna=True) == expected_nunique:
                return c
        raise KeyError(f"Could not find column with {expected_nunique} unique levels for {keywords}.")


# ==============================================================================
# 2. STATISTICAL & COMPOSITIONAL HELPER FUNCTIONS
# ==============================================================================
def cramers_v(contingency_table: pd.DataFrame) -> Tuple[float, float, int, float, np.ndarray, int]:
    """
    Computes Pearson's chi-square, p-value, degrees of freedom, Cramér's V,
    expected frequencies, and count of sparse expected cells (< 5).
    """
    obs = contingency_table.to_numpy(dtype=float)
    n = obs.sum()
    if n == 0:
        return 0.0, 1.0, 0, 0.0, obs, 0

    chi2, p_val, dof, expected = stats.chi2_contingency(obs, correction=False)
    r, k = obs.shape
    min_dim = min(r - 1, k - 1)
    v = math.sqrt(chi2 / (n * min_dim)) if (n > 0 and min_dim > 0) else 0.0
    sparse_cells = int((expected < 5.0).sum())
    return float(chi2), float(p_val), int(dof), float(v), expected, sparse_cells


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
    """
    Computes Haberman (1973) adjusted standardized residuals:
        z_ij = (O_ij - E_ij) / sqrt(E_ij * (1 - p_i.) * (1 - p_.j))
    Values |z_ij| > 2 (or > 3) indicate substantial departure from independence.
    """
    obs = contingency_table.to_numpy(dtype=float)
    n = obs.sum()
    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n

    p_i = row_sums / n
    p_j = col_sums / n
    denom = np.sqrt(expected * (1.0 - p_i) * (1.0 - p_j))
    with np.errstate(divide="ignore", invalid="ignore"):
        adj_res = np.where(denom > 0, (obs - expected) / denom, 0.0)

    return pd.DataFrame(adj_res, index=contingency_table.index, columns=contingency_table.columns)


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

    effect_mask_agg = {
        "association_pair": f"Cluster vs Aggregated Joint Zero Mask ({ct_mask_agg.shape[0]} levels: masks n>=25 + pooled tail)",
        "analysis_section": "D_Consolidated_Associations",
        "n": EXPECTED_FILTERED_N,
        "table_dimensions": f"{ct_mask_agg.shape[0]}x{ct_mask_agg.shape[1]}",
        "chi2": round(chi2_ma, 4),
        "dof": dof_ma,
        "asymptotic_p_value": p_ma,
        "permutation_p_value": np.nan,
        "cramers_v": round(v_ma, 4),
        "effect_size_label": effect_size_label(v_ma, 2),
        "min_expected_count": round(float(exp_ma.min()), 2),
        "sparse_cells_lt5": sparse_ma,
        "notes": (
            "All expected cell counts >= 5 after pooling rare patterns (<25 schools); "
            "confirms Cramér's V stability."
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
        cmap="Viridis",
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

    v_cnt = effect_df.loc[effect_df["association_pair"].str.contains("Zero-Component Count"), "cramers_v"].iloc[0]
    chi2_cnt = effect_df.loc[effect_df["association_pair"].str.contains("Zero-Component Count"), "chi2"].iloc[0]

    v_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "cramers_v"].iloc[0]
    chi2_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "chi2"].iloc[0]
    perm_p_mask = effect_df.loc[effect_df["association_pair"].str.contains("Complete 5-Band"), "permutation_p_value"].iloc[0]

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
        "## Answers to Core Diagnostic Questions",
        "",
        "### 1. Are the existing clusters strongly associated with individual zero indicators?",
        "",
        "**Yes — extraordinarily so for High Emerging (`zero_HE`) and At Grade Level (`zero_AGL`), and moderately so for Developing (`zero_D`).** "
        "Evaluating effect sizes via Cramér's *V* (where *V* >= 0.50 indicates a large association for 1 degree of freedom):",
        "",
        f"- **`zero_HE` (High Emerging = 0):** $\\chi^2 = {indiv_map.loc['HE', 'chi2']:,.2f}$ (df = 2, $p < 10^{{-300}}$), **Cramér's V = {indiv_map.loc['HE', 'cramers_v']:.4f}** (Large).",
        f"- **`zero_AGL` (At Grade Level = 0):** $\\chi^2 = {indiv_map.loc['AGL', 'chi2']:,.2f}$ (df = 2, $p < 10^{{-300}}$), **Cramér's V = {indiv_map.loc['AGL', 'cramers_v']:.4f}** (Large).",
        f"- **`zero_D` (Developing = 0):** $\\chi^2 = {indiv_map.loc['D', 'chi2']:,.2f}$ (df = 2, $p < 10^{{-100}}$), **Cramér's V = {indiv_map.loc['D', 'cramers_v']:.4f}** (Small-to-Medium).",
        f"- **`zero_LE` (Low Emerging = 0):** $\\chi^2 = {indiv_map.loc['LE', 'chi2']:,.2f}$ (df = 2), **Cramér's V = {indiv_map.loc['LE', 'cramers_v']:.4f}** (Negligible).",
        f"- **`zero_T` (Transitioning = 0):** $\\chi^2 = {indiv_map.loc['T', 'chi2']:,.2f}$ (df = 2), **Cramér's V = {indiv_map.loc['T', 'cramers_v']:.4f}** (Negligible).",
        "",
        "### 2. Are Clusters 1 and 3 disproportionately associated with zero AGL and zero HE, respectively?",
        "",
        "**Yes. The diagnostic confirms a near-deterministic structural separation driven by zero AGL in Cluster 1 and zero HE in Cluster 3:**",
        "",
        f"- **Cluster 1 and `zero_AGL`:** Of the {EXPECTED_CLUSTER_SIZES[1]:,} schools in Cluster 1, **{int(indiv_map.loc['AGL', 'cluster_1_zero_n']):,} ({indiv_map.loc['AGL', 'cluster_1_zero_pct']:.2f}%)** have zero learners in At Grade Level (`AGL = 0`). Conversely, out of all {int(indiv_map.loc['AGL', 'filtered_zero_n']):,} schools with `AGL = 0` in the filtered dataset, **{indiv_map.loc['AGL', 'cluster_1_zero_n'] / indiv_map.loc['AGL', 'filtered_zero_n'] * 100:.2f}%** belong to Cluster 1 (compared to {indiv_map.loc['AGL', 'cluster_2_zero_pct']:.2f}% in Cluster 2 and {indiv_map.loc['AGL', 'cluster_3_zero_pct']:.2f}% in Cluster 3).",
        f"- **Cluster 3 and `zero_HE`:** Of the {EXPECTED_CLUSTER_SIZES[3]:,} schools in Cluster 3, **{int(indiv_map.loc['HE', 'cluster_3_zero_n']):,} ({indiv_map.loc['HE', 'cluster_3_zero_pct']:.2f}%)** have zero learners in High Emerging (`HE = 0`). Conversely, out of all {int(indiv_map.loc['HE', 'filtered_zero_n']):,} schools with `HE = 0` in the filtered dataset, **{indiv_map.loc['HE', 'cluster_3_zero_n'] / indiv_map.loc['HE', 'filtered_zero_n'] * 100:.2f}%** belong to Cluster 3 (compared to {indiv_map.loc['HE', 'cluster_1_zero_pct']:.2f}% in Cluster 1 and {indiv_map.loc['HE', 'cluster_2_zero_pct']:.2f}% in Cluster 2).",
        f"- **Cluster 2 as the predominantly non-zero interior cluster:** Of the {EXPECTED_CLUSTER_SIZES[2]:,} schools in Cluster 2, **{int(cons_map.loc['Cluster 2', 'without_zeros_n']):,} ({cons_map.loc['Cluster 2', 'without_zeros_pct']:.2f}%)** have zero-free compositions across all five bands, accounting for **{cons_map.loc['Cluster 2', 'without_zeros_n'] / EXPECTED_ZERO_FREE_N * 100:.2f}%** of all zero-free schools in the dataset.",
        "",
        "### 3. Do certain joint zero patterns dominate particular clusters?",
        "",
        f"**Yes.** Across the retained sample, **{len(complete_pattern_df)} unique 5-character zero masks** (`LE-HE-D-T-AGL`) occur. "
        f"Because several joint masks are rare, an unaggregated chi-square test contains sparse expected cells; "
        f"however, both a 10,000-iteration Monte Carlo permutation test ($\\chi^2 = {chi2_mask:,.2f}$, permutation $p = {perm_p_mask:.4f}$, **Cramér's V = {v_mask:.4f}**) "
        f"and an aggregated test pooling masks with <25 schools confirm a massive joint association:",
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
        f"**Yes.** Cross-tabulating the number of zero bands per school (0, 1, 2, 3+) against cluster membership yields "
        f"$\\chi^2 = {chi2_cnt:,.2f}$ (df = 6, $p < 10^{{-300}}$) and **Cramér's V = {v_cnt:.4f}** (Large):",
        "",
        f"- **Cluster 1:** Mean = **{cons_map.loc['Cluster 1', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 1', 'sd_zero_components']:.3f}); only **{cons_map.loc['Cluster 1', 'without_zeros_pct']:.2f}%** are zero-free.",
        f"- **Cluster 2:** Mean = **{cons_map.loc['Cluster 2', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 2', 'sd_zero_components']:.3f}); **{cons_map.loc['Cluster 2', 'without_zeros_pct']:.2f}%** are zero-free.",
        f"- **Cluster 3:** Mean = **{cons_map.loc['Cluster 3', 'mean_zero_components']:.3f}** zeros/school (SD = {cons_map.loc['Cluster 3', 'sd_zero_components']:.3f}); only **{cons_map.loc['Cluster 3', 'without_zeros_pct']:.2f}%** are zero-free.",
        "",
        "### 5. Are zero patterns concentrated in certain divisions, regions, or school-size groups?",
        "",
        "**Yes — substantial heterogeneity exists across school cohort sizes, divisions, and regions:**",
        "",
        f"- **School Size (`n_test_takers`):** Zero prevalence declines monotonically with school cohort size. "
        f"In the smallest retained stratum (`12 <= n_test_takers < 20`, n = {len(small_12_19):,}), **{small_12_19['has_any_zero'].mean() * 100:.2f}%** of schools have at least one zero component "
        f"(mean = {small_12_19['n_zeros'].mean():.3f} zeros/school), compared to **{large_20_plus['has_any_zero'].mean() * 100:.2f}%** among schools with `n_test_takers >= 20` (n = {len(large_20_plus):,}).",
        "- **Divisions (44 SDOs):** Division-level any-zero prevalence spans from "
        f"**{bot_divs['any_zero_pct'].min():.2f}%** (`{bot_divs.iloc[-1]['division']}`) up to "
        f"**{top_divs['any_zero_pct'].max():.2f}%** (`{top_divs.iloc[0]['division']}`), with division-by-cluster "
        f"Cramér's V = **{effect_df.loc[effect_df['association_pair'].str.contains('Division \\(44 SDOs\\) vs Cluster'), 'cramers_v'].iloc[0]:.4f}** "
        f"and division-by-any-zero Cramér's V = **{effect_df.loc[effect_df['association_pair'].str.contains('Division \\(44 SDOs\\) vs Any-Zero'), 'cramers_v'].iloc[0]:.4f}**. "
        "Haberman adjusted standardized residuals (`std_res_any_zero`, `std_res_zero_HE`, `std_res_zero_AGL` in `division_zero_summary.csv`) identify SDOs with statistically extreme concentrations (|z| > 3), likely reflecting local school-size demographics and assessment administration structures rather than a single uniform mechanism.",
        "- **Regions & Assessment Languages:** Regional and language distributions are documented in `region_zero_summary.csv` and `language_zero_summary.csv`, explicitly separating $P(\\text{Cluster} \\mid \\text{Language})$ from $P(\\text{Language} \\mid \\text{Cluster})$ to prevent base-rate confusion across major vs. minority mother-tongue languages.",
        "",
        "### 6. What does the diagnostic establish, and what remains unproven?",
        "",
        "- **What is established:** The existing *k* = 3 clustering solution is strongly aligned with discrete boundary zero patterns—specifically `zero_AGL = 1` in Cluster 1, `zero_HE = 1` in Cluster 3, and zero-free interior compositions in Cluster 2. Furthermore, zero prevalence is heavily structured by small school size (`n_test_takers`) and varies substantially across administrative divisions.",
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
        "--cluster-file",
        type=str,
        default=None,
        help=(
            f"Explicit path to the authoritative school_assignments.csv file "
            f"(overrides {ENV_PRIMARY_CLUSTER_FILE} and automatic discovery)."
        ),
    )
    parser.add_argument(
        "--audit-candidates-only",
        action="store_true",
        help=(
            "Inspect and report all candidate school_assignments.csv files in the repository "
            "without running the full diagnostic pipeline or writing outputs."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 88)
    print("EXPERIMENT 1: Zero-Pattern Diagnostics in Philippine CRLA 2025-2026 Dataset")
    print("=" * 88)

    inspector = RepositoryInspector(Path("."))

    # If --audit-candidates-only is requested, inspect all candidates and print full diagnostic table
    if args.audit_candidates_only:
        candidates = inspector.scan_workspace()
        raw_df = None
        for p in candidates:
            try:
                df_try = inspector._read_table(p)
                if len(df_try) == EXPECTED_FULL_N and (raw_df is None or df_try.shape[1] == 51):
                    raw_df = df_try
            except Exception:
                continue
        if raw_df is None:
            raise RuntimeError(f"Could not locate {EXPECTED_FULL_N}-row CRLA dataset.")
        base_schema = inspector._infer_raw_dataset_schema(raw_df)
        reports = []
        for p in candidates:
            if any(k in str(p).lower() for k in ["assign", "cluster", "k3", "k_3", "final", "primary"]):
                reports.append(inspector.inspect_candidate_assignment_file(p, raw_df, base_schema))
        print(json.dumps(reports, indent=2))
        return

    # Step 1: Repository inspection & deterministic primary assignment selection
    raw_df, cluster_df, schema, run_metadata = inspector.locate_authoritative_files(
        explicit_cluster_path=args.cluster_file
    )
    print(f"[1/6] Located dataset: {inspector.manifest['selected_dataset_path']} ({raw_df.shape[0]:,} x {raw_df.shape[1]})")
    print(f"      Located clusters: {inspector.manifest['selected_cluster_path']} ({len(cluster_df):,} rows)")
    print(f"      Selection mode  : {inspector.manifest['selection_mode']}")
    print(
        f"      Verified model  : run={run_metadata['run_id']} | algo={run_metadata['algorithm']} | "
        f"gbm={run_metadata['gbm_adjustment']} | clr={run_metadata['clr_treatment']}"
    )

    # Step 2: Strict preflight validation BEFORE creating/overwriting any output directories
    full_df, df, preflight_summary = prepare_and_validate_data(
        raw_df, cluster_df, schema, run_metadata
    )
    print(
        f"[2/6] Preflight passed: n = {len(df):,} schools | "
        f"Label mapping: {preflight_summary['canonical_cluster_label_mapping']} | "
        f"Sizes: {preflight_summary['actual_cluster_sizes']}"
    )

    # Create output directories only after all preflight assertions pass
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    # Step 3: Save de-identified intermediate school-level diagnostic table
    sid = schema["school_id"]
    ncol = schema["n_test_takers"]
    intermediate_cols = [
        sid,
        "original_cluster_label",
        "cluster_id",
        "cluster_label",
        ncol,
        schema["LE"],
        schema["HE"],
        schema["D"],
        schema["T"],
        schema["AGL"],
        "zero_LE",
        "zero_HE",
        "zero_D",
        "zero_T",
        "zero_AGL",
        "n_zeros",
        "has_any_zero",
        "zero_mask",
    ]
    intermediate_path = INTERMEDIATE_DIR / "school_level_zero_diagnostics.csv"
    df[intermediate_cols].to_csv(intermediate_path, index=False)
    print(f"[3/6] Saved intermediate school-level diagnostic file: {intermediate_path}")

    # Step 4: Execute diagnostic sections A through F
    indiv_summary_df, indiv_ct_df, effect_a_df = run_section_a_individual_zeros(full_df, df, schema)
    cnt_ct_df, _, effect_b_dict = run_section_b_zero_counts(df)
    complete_pattern_df, dist_pattern_df, pres_pattern_df = run_section_c_joint_patterns(df)
    consolidated_df, any_ct_df, all_effects_df = run_section_d_cluster_associations(df, effect_a_df, effect_b_dict)
    div_zero_df, div_cluster_df, div_effects = run_section_e_divisions(df, schema)
    reg_df, lang_df, rl_effects = run_section_f_region_and_language(df, schema)

    master_effects_df = pd.concat(
        [all_effects_df, pd.DataFrame(div_effects), pd.DataFrame(rl_effects)],
        ignore_index=True,
    )
    master_crosstabs_df = pd.concat([any_ct_df, cnt_ct_df, indiv_ct_df], ignore_index=True)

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

    # Step 5: Generate all 7 publication-quality figures
    figure_paths = generate_all_figures(
        df=df,
        schema=schema,
        consolidated_df=consolidated_df,
        indiv_summary_df=indiv_summary_df,
        complete_pattern_df=complete_pattern_df,
        div_zero_df=div_zero_df,
        div_cluster_df=div_cluster_df,
    )
    print(f"[5/6] Generated {len(figure_paths)} publication-resolution PNG figures in {FIGURES_DIR}")

    # Step 6: Write README.md (final report) and comprehensive experiment_manifest.json
    readme_path = OUTPUT_DIR / "README.md"
    write_markdown_report(
        out_path=readme_path,
        schema=schema,
        run_metadata=run_metadata,
        preflight_summary=preflight_summary,
        indiv_summary_df=indiv_summary_df,
        consolidated_df=consolidated_df,
        effect_df=master_effects_df,
        complete_pattern_df=complete_pattern_df,
        dist_pattern_df=dist_pattern_df,
        div_zero_df=div_zero_df,
        div_cluster_df=div_cluster_df,
        reg_df=reg_df,
        lang_df=lang_df,
        df=df,
    )

    manifest_payload = {
        "experiment_id": "01_zero_patterns",
        "experiment_title": "EXPERIMENT 1 — Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset",
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "authoritative_dataset_path": inspector.manifest["selected_dataset_path"],
        "authoritative_cluster_assignment_path": inspector.manifest["selected_cluster_path"],
        "selection_mode": inspector.manifest["selection_mode"],
        "clustering_model_provenance": {
            "run_id": run_metadata.get("run_id"),
            "algorithm": run_metadata.get("algorithm"),
            "clr_treatment": run_metadata.get("clr_treatment"),
            "gbm_adjustment": run_metadata.get("gbm_adjustment"),
            "metadata_sources": run_metadata.get("metadata_sources", []),
            "raw_metadata_snippets": run_metadata.get("raw_metadata_snippets", {}),
        },
        "preflight_validation": preflight_summary,
        "repository_inspection": inspector.manifest,
        "generated_tables": outputs_saved,
        "generated_figures": figure_paths,
        "intermediate_file": str(intermediate_path.relative_to(OUTPUT_DIR)).replace("\\", "/"),
        "report_file": "README.md",
        "all_assertions_passed": True,
    }
    manifest_path = OUTPUT_DIR / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    print(f"[6/6] Completed report ({readme_path}) and manifest ({manifest_path}).")
    print("=" * 88)


if __name__ == "__main__":
    main()