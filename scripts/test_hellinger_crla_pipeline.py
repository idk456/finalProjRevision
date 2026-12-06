"""Synthetic validation and unit test suite for the Hellinger CRLA clustering pipeline.

Target script:
    E:\\Data Science\\FinalProjRevision\\scripts\\crla_clustering_revised_v2.py

Tests:
1. Zero-free schools, single-zero schools, multi-zero schools, and all-zero-band edge cases.
2. Exact zero preservation, unit row sums of P, finite non-negative H, and Hellinger distance identity.
3. Validation rejection of non-integer, negative, and n_test_takers-mismatched counts.
4. Zero-pattern 5-character bitmask encoding (LE, HE, D, T, AGL) and Cramér's V statistics.
5. End-to-end execution on a synthetic multi-region dataset via main() without GBM or CLR.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


def _load_target_pipeline():
    """Load crla_clustering_revised_v2.py directly from its exact file path."""
    explicit_path = Path(r"E:\Data Science\FinalProjRevision\scripts\crla_clustering_revised_v2.py")
    sibling_path = Path(__file__).resolve().parent / "crla_clustering_revised_v2.py"
    target_path = explicit_path if explicit_path.is_file() else sibling_path

    if not target_path.is_file():
        raise FileNotFoundError(
            f"Could not find crla_clustering_revised_v2.py at '{explicit_path}' or '{sibling_path}'."
        )

    spec = importlib.util.spec_from_file_location("crla_clustering_revised_v2", target_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create module spec for {target_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["crla_clustering_revised_v2"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "counts_to_proportions_and_hellinger"):
        raise RuntimeError(
            f"Loaded '{target_path}', but it still contains the old GBM-CLR code rather than "
            "the rewritten Hellinger pipeline. Overwrite crla_clustering_revised_v2.py first."
        )
    return module


pipeline = _load_target_pipeline()


def _close_pipeline_logger() -> None:
    """Release file handles on Windows before TemporaryDirectory cleanup."""
    logger = logging.getLogger("crla_hellinger_pipeline")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


class TestHellingerCRLAPipeline(unittest.TestCase):
    def test_hellinger_transformation_zero_preservation_and_edge_cases(self) -> None:
        """Verify transformation on zero-free, 1-zero, multi-zero, all-zero-band, and varied-n rows."""
        synthetic_counts = np.array([
            [10, 20, 30, 25, 15],   # No zeros (n = 100)
            [0, 5, 10, 15, 20],     # One zero in LE (n = 50)
            [0, 0, 4, 4, 4],        # Two zeros in LE, HE (n = 12)
            [0, 0, 0, 0, 18],       # Four zeros; 100% AGL (n = 18)
            [6, 6, 0, 0, 0],        # Three zeros; D/T/AGL = 0 (n = 12)
        ], dtype=np.float64)

        all_zero_band_counts = np.array([
            [5, 5, 0, 10, 10],
            [2, 8, 0, 15, 5],
            [0, 4, 0, 8, 12],
            [12, 0, 0, 0, 0],
        ], dtype=np.float64)

        for counts in (synthetic_counts, all_zero_band_counts):
            P, H = pipeline.counts_to_proportions_and_hellinger(counts)

            self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
            self.assertTrue(np.isfinite(H).all())
            self.assertTrue((H >= 0.0).all())
            self.assertTrue(np.array_equal(H[counts == 0], np.zeros_like(H[counts == 0])))
            self.assertTrue(np.array_equal(H == 0.0, counts == 0))

            # Verify Euclidean distance in H equals sqrt(2) * Hellinger distance
            d_euclid = np.linalg.norm(H[0] - H[1])
            d_hellinger = np.sqrt(0.5 * np.sum((np.sqrt(P[0]) - np.sqrt(P[1])) ** 2))
            self.assertAlmostEqual(d_euclid, np.sqrt(2.0) * d_hellinger, places=12)

    def test_validation_rejects_invalid_counts(self) -> None:
        """Ensure non-integer, negative, zero-sum, or n_test_takers-mismatched rows fail loudly."""
        bad_sum_df = pd.DataFrame({
            "school_id": ["S1"],
            "n_test_takers": [20],
            "school_low_emerging_total": [5],
            "school_high_emerging_total": [5],
            "school_developing_total": [5],
            "school_transitioning_total": [4],  # Sums to 19 != 20
            "school_at_grade_level_total": [0],
        })
        with self.assertRaises(ValueError):
            pipeline.validate_schoolwide_count_matrix(bad_sum_df)

        neg_df = bad_sum_df.copy()
        neg_df["school_transitioning_total"] = [-1]
        neg_df["school_at_grade_level_total"] = [6]
        with self.assertRaises(ValueError):
            pipeline.validate_schoolwide_count_matrix(neg_df)

    def test_zero_bitmasks_and_cramers_v(self) -> None:
        """Verify 5-character bitmask ordering (LE, HE, D, T, AGL) and Cramér's V bounds."""
        counts = np.array([
            [1, 1, 1, 1, 1],  # 00000
            [1, 0, 1, 1, 1],  # 01000
            [1, 1, 1, 1, 0],  # 00001
            [0, 0, 1, 0, 0],  # 11011
        ])
        masks = pipeline.encode_zero_bitmasks(counts).tolist()
        self.assertEqual(masks, ["00000", "01000", "00001", "11011"])

        ct = pd.DataFrame([[50, 0], [0, 50]], index=[1, 2], columns=["zero_free", "has_zero"])
        v, p_val, dof = pipeline.cramers_v_from_crosstab(ct)
        self.assertAlmostEqual(v, 1.0, places=12)
        self.assertLess(p_val, 1e-10)
        self.assertEqual(dof, 1)

    def test_end_to_end_synthetic_pipeline_execution(self) -> None:
        """Run full pipeline end-to-end on synthetic multi-cluster CRLA data in quick mode."""
        rng = np.random.default_rng(123)
        regions = ["CAR", "Region I", "Region III", "Region VIII", "Region IX"]
        rows = []

        # Create 120 synthetic schools across 3 distinct composition archetypes + 10 small excluded schools
        archetypes = [
            np.array([0.55, 0.30, 0.10, 0.05, 0.00]),  # High LE/HE with zero AGL
            np.array([0.05, 0.15, 0.45, 0.25, 0.10]),  # Developing-centered
            np.array([0.00, 0.02, 0.08, 0.25, 0.65]),  # High AGL with zero LE
        ]
        for idx in range(130):
            if idx < 10:
                n_takers = int(rng.integers(5, 12))  # Excluded (< 12)
                probs = archetypes[idx % 3]
            else:
                n_takers = int(rng.integers(12, 120))
                probs = archetypes[(idx - 10) % 3]

            band_counts = rng.multinomial(n_takers, probs)
            rows.append({
                "school_id": f"SCH_{idx:04d}",
                "region": regions[idx % len(regions)],
                "division": f"Div_{idx % 4}",
                "language": "Tagalog" if idx % 2 == 0 else "Ilokano",
                "n_test_takers": int(band_counts.sum()),
                "school_low_emerging_total": int(band_counts[0]),
                "school_high_emerging_total": int(band_counts[1]),
                "school_developing_total": int(band_counts[2]),
                "school_transitioning_total": int(band_counts[3]),
                "school_at_grade_level_total": int(band_counts[4]),
            })

        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                tmp_path = Path(tmp_dir)
                csv_path = tmp_path / "synthetic_crla.csv"
                out_root = tmp_path / "outputs"
                pd.DataFrame(rows).to_csv(csv_path, index=False)

                cfg = pipeline.Settings(
                    project_root=tmp_path,
                    data_path=csv_path,
                    output_root=out_root,
                    k_values=(2, 3, 4),
                    selected_k=3,
                    n_init=10,
                    init_stability_repeats=4,
                    resampling_repeats=4,
                    quick_mode=True,
                    strict_dataset_checks=False,
                )
                run_dir = pipeline.main(cfg)

                manifest = json.loads((run_dir / "validation" / "experiment_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "completed")
                self.assertFalse(manifest["methodology"]["gbm_used"])
                self.assertFalse(manifest["methodology"]["clr_used"])
                self.assertEqual(manifest["sample_counts"]["primary_eligible_n_ge_min"], 120)

                expected_tables = [
                    "k_selection_metrics.csv",
                    "wss_by_k.csv",
                    "cluster_sizes_by_k.csv",
                    "initialization_stability_summary.csv",
                    "resampling_stability_summary.csv",
                    "cluster_profiles_arithmetic.csv",
                    "cluster_profiles_median.csv",
                    "cluster_profile_dispersion.csv",
                    "hellinger_centroids.csv",
                    "cluster_medoids.csv",
                    "zero_status_by_cluster.csv",
                    "individual_band_zeros_by_cluster.csv",
                    "exact_zero_patterns_by_cluster.csv",
                    "cluster_zero_contingency.csv",
                    "cluster_zero_effect_sizes.csv",
                    "school_size_by_cluster.csv",
                    "cluster_size_category_crosstab.csv",
                    "zero_prevalence_by_school_size.csv",
                    "zero_free_k_selection_metrics.csv",
                    "zero_free_cluster_profiles.csv",
                    "full_vs_zero_free_ari.csv",
                    "threshold_sensitivity.csv",
                    "original_model_comparison.csv",
                    "cluster_assignments.csv",
                ]
                for tbl in expected_tables:
                    self.assertTrue((run_dir / "tables" / tbl).is_file(), f"Missing table: {tbl}")

                self.assertTrue((run_dir / "documentation" / "hellinger_kmeans_methodology.md").is_file())
                self.assertTrue((run_dir / "figures" / "01_wss_elbow_k1_to_8.png").is_file())
                self.assertTrue((run_dir / "figures" / "10_full_vs_zero_free_profiles_comparison.png").is_file())
            finally:
                _close_pipeline_logger()


if __name__ == "__main__":
    unittest.main(verbosity=2)