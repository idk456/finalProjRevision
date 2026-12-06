# Experiment 4 — Fair Baseline Comparisons for CRLA School-Level Compositional Clustering

Generated (UTC): 2026-12-06T04:43:32.320632+00:00
Runtime: 28.93 s
Git commit: `a41c16ca797efb820af676370d3f792e2061c048`

## Purpose

Evaluate fair baseline comparators against the primary 5-D GBM-adjusted CLR K-Means ($k = 3$) typology on the exact eligible cohort of **n = 5,841 schools** (`n_test_takers >= 12`):

1. **Baseline A — AGL-only K-Means (1-D):** Raw At Grade Level proportion (`school_at_grade_level_total / n_test_takers`).
2. **Baseline B — Raw five-band K-Means (5-D):** Observed raw proportions `[LE, HE, D, T, AGL]` in Euclidean space (conventional non-compositional comparator; no zero replacement or CLR).
3. **Baseline C — 1-D ILR balance K-Means (1-D):** Orthonormal ILR coordinate $b_{\mathrm{AGL}} = \sqrt{4/5}\,\ln(\mathrm{AGL} / (\mathrm{LE}\cdot\mathrm{HE}\cdot\mathrm{D}\cdot\mathrm{T})^{1/4})$ computed on the primary GBM-adjusted strictly positive compositions (`frac=0.65`, `adjust=True`).
4. **Reference — Primary 5-D GBM-CLR K-Means (5-D):** Exact reproduction verified against `outputs/crla_clustering_results/gbm_adjusted/run_20261205_185110/final/cluster_assignments.csv` (ARI = 1.0000).
5. **Additional Reference — Ward 5-D GBM-CLR (5-D):** Hierarchical Ward linkage on the same 5-D CLR coordinates.

## Methodological & Evaluation Cautions

- **Native vs. common spaces:** Native-space silhouettes and WSS are measured in different feature dimensions and geometries (1-D proportion, 5-D raw Euclidean, 1-D ILR, 5-D CLR) and must **not** be compared across spaces as proof of model superiority.
- **Zero-treatment dependence of Baseline C:** The 1-D ILR balance requires strictly positive components and therefore depends directly on the primary GBM zero-replacement assumption (`frac=0.65`, `adjust=True`).
- **Interpretation of ARI:** Adjusted Rand Index measures partition agreement, not accuracy or educational validity, because no external ground-truth typology labels exist.

## Generated Artifacts

- **Scripts:** `baseline_utils.py`, `run_baseline_comparison.py`
- **Metric CSVs:** `agl_baseline_metrics.csv`, `raw_five_band_metrics.csv`, `ilr_balance_baseline_metrics.csv`, `primary_clr_metrics.csv`, `ward_clr_metrics.csv`, `consolidated_metrics.csv`
- **Comparison CSVs:** `baseline_cluster_sizes.csv`, `baseline_profile_comparison.csv`, `baseline_ari_matrix.csv`, `baseline_assignment_cross_tabs.csv`
- **Intermediate CSVs/Logs:** `intermediate/school_assignments_all_models.csv`, `intermediate/ilr_balance_distributions.csv`, `intermediate/similar_agl_strata_by_primary_cluster.csv`, `intermediate/agl_k3_split_by_primary_cluster.csv`, `intermediate/validation_checks.csv`, `intermediate/execution_settings.log`
- **Figures:** `figures\fig1_native_silhouette_comparison.png, figures\fig2_cluster_size_comparison.png, figures\fig3_five_band_profile_comparison.png, figures\fig4_agl_vs_five_band_heatmap.png, figures\fig5_ari_heatmap.png, figures\fig6_ilr_balance_distributions.png`
- **Reports:** `experiment_manifest.json`, `final_report.md`
