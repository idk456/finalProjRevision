# Evidence Bundle Input Contract (`evidence_bundle_schema.md`)

Place the outputs from Experiments 1–7 inside `--evidence-root` (default `evidence_bundle/`). The integration script searches recursively inside `--evidence-root` by filename and `experiment_manifest.json`.

## EXP01 — Zero-pattern diagnostics
- **Recommended Directory:** `01_zero_patterns/`
- **Mapped Research Questions:** RQ1
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `zero_pattern_counts.csv`
  - `cluster_zero_cross_tabs.csv`
  - `cluster_zero_effect_sizes.csv`
  - `division_zero_summary.csv`
  - `school_size_zero_summary.csv|school_size_summary.csv`

## EXP02 — Zero-replacement sensitivity
- **Recommended Directory:** `02_zero_replacement/`
- **Mapped Research Questions:** RQ1, RQ3
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `replacement_comparison.csv`
  - `replacement_parameter_sensitivity.csv`
  - `prior_strength_comparison.csv`
  - `cap_fraction_comparison.csv`
  - `pairwise_ari_matrix.csv`
  - `cluster_size_comparison.csv`
  - `cluster_profile_comparison.csv`
  - `zero_group_ari_comparison.csv`

## EXP03 — Zero-free geometry and clustering
- **Recommended Directory:** `03_zero_free_geometry/`
- **Mapped Research Questions:** RQ1, RQ3
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `zero_free_kmeans_metrics.csv`
  - `zero_free_cluster_sizes.csv`
  - `zero_free_cluster_profiles.csv`
  - `zero_free_ari_comparisons.csv`
  - `clr_coordinate_distributions.csv`
  - `aitchison_distance_comparisons.csv`
  - `centroid_displacement.csv`

## EXP04 — Baseline representation comparison
- **Recommended Directory:** `04_baseline_comparison/`
- **Mapped Research Questions:** RQ2, RQ3, RQ4
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `agl_baseline_metrics.csv`
  - `raw_five_band_metrics.csv`
  - `ilr_balance_baseline_metrics.csv`
  - `primary_clr_metrics.csv`
  - `baseline_profile_comparison.csv`
  - `baseline_ari_matrix.csv`

## EXP05 — Model selection and stability
- **Recommended Directory:** `05_model_selection/`
- **Mapped Research Questions:** RQ2, RQ3
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `k_selection_metrics.csv`
  - `repeated_initialization_results.csv`
  - `initialization_stability_summary.csv`
  - `resampling_results.csv`
  - `resampling_stability_summary.csv`
  - `ward_comparison.csv`
  - `candidate_cluster_sizes.csv`
  - `candidate_geometric_centers.csv`
  - `replacement_k_sensitivity.csv`

## EXP06 — School-size threshold and division sensitivity
- **Recommended Directory:** `06_size_division/`
- **Mapped Research Questions:** RQ1, RQ3
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `school_size_summary.csv`
  - `size_cluster_cross_tabs.csv`
  - `size_zero_summary.csv`
  - `threshold_cost_sensitivity.csv`
  - `threshold_cluster_sensitivity.csv`
  - `division_cluster_cross_tabs.csv`
  - `division_zero_summary.csv`
  - `leave_one_division_out_results.csv`

## EXP07 — Compositional cluster profiles and Wilcoxon effect sizes
- **Recommended Directory:** `07_cluster_profiles/`
- **Mapped Research Questions:** RQ4
- **Required Files:**
  - `experiment_manifest.json`
  - `final_report.md|README.md`
  - `arithmetic_cluster_profiles.csv`
  - `geometric_cluster_centers.csv`
  - `clr_centroids.csv`
  - `weighted_cluster_profiles.csv`
  - `profile_comparison.csv`
  - `grade_language_profiles.csv`
  - `assessment_overlap_classification.csv`
  - `wilcoxon_reproduced_results.csv`
  - `wilcoxon_effect_sizes.csv`
  - `division_bootstrap_results.csv`
