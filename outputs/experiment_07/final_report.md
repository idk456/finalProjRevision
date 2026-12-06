# Experiment 7: Compositional Cluster Profiles, Weighted Summaries & Statistical Effect Sizes

> **CRLA 2025–2026 ANALYSIS:** Retained schools = 5,841 | GBM mode = `reconstructed_approximation`.

## Research Questions Synthesis

1. **Arithmetic vs. Geometric Profiles:** Maximum absolute discrepancy across all clusters and bands is **2.79 percentage points** (`profile_difference_metrics.csv`). Boundary zeros (e.g., near-zero AGL in Cluster 1 and near-zero HE in Cluster 3) create sharp differences between Euclidean averages and Aitchison-simplex CLR centers.
2. **Impact of Test-Taker Weighting:** Maximum absolute shift between unweighted school averages and test-taker-weighted pooled compositions is **1.27 percentage points**, reflecting school-size variation across clusters.
3. **School-Average vs. Pooled Estimands:** Arithmetic means treat each school equally as an organizational unit; geometric centers represent the K-Means clustering centroid in CLR space; test-taker-weighted proportions represent the pooled composition of the constructed school-level assessment population (`G1_MT + G2_FIL + G3_ENG`) and must not be interpreted as national learner census estimates.
4. **Directly Overlapping Blocks:** `G1_MT`, `G2_FIL`, and `G3_ENG` directly compose `n_test_takers` and are mechanically coupled to the clustering variables (not independent validation).
5. **Non-Overlapping Supplemental Blocks:** `G2_MT`, `G3_MT`, and `G3_FIL` are excluded from `n_test_takers` and provide directionally consistent supplemental characterization (`assessment_overlap_classification.csv`), but come from the same schools/assessment system and represent distinct learner cohorts rather than longitudinal learner gains.
6. **Wilcoxon Effect Sizes:** Matched-pairs rank-biserial correlations ($r_{rb}$) span **0.009** to **0.702** (`wilcoxon_effect_sizes.csv`), paired with exact Hodges-Lehmann pseudomedians.
7. **Statistically Significant but Practically Small Differences:** Comparisons with Holm $p < 0.05$ and $|r_{rb}| < 0.15$:

| pair       | band   |   mean_diff_pp |   rank_biserial_r |      holm_p |
|:-----------|:-------|---------------:|------------------:|------------:|
| G2_FIL-MT  | HE     |      -0.317161 |        -0.116608  | 0.0025819   |
| G2_FIL-MT  | AGL    |      -0.351856 |        -0.0689588 | 0.036108    |
| G3_FIL-MT  | HE     |       0.108065 |         0.132141  | 0.0025819   |
| G3_ENG-FIL | LE     |      -0.851817 |        -0.140783  | 1.55053e-12 |

8. **Division-Level Bootstrap Uncertainty:** Resampling divisions with replacement (`B=2000`, `seed=42`, `division_bootstrap_results.csv`) widens percentile 95% confidence intervals relative to i.i.d. school assumptions, though it cannot remove cross-division systemic correlation.
9. **Recommended Manuscript Artifacts:** `profile_comparison.csv`, `assessment_overlap_classification.csv`, `wilcoxon_effect_sizes.csv`, `division_bootstrap_results.csv`, `combined_profile_comparison.png`, `geometric_center_distance.png`, `grade_language_heatmap.png`, and `wilcoxon_effect_sizes.png`.
