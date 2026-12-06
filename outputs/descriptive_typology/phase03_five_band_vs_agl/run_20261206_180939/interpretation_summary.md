# Phase 03 Descriptive Summary: Five-Band Hellinger Profiling vs. AGL-Only Baselines

## Scope & Analytical Framing
- **Cohort:** 5,841 retained schools from CRLA 2025–2026 (`Cluster 1` = 2,717; `Cluster 2` = 3,124).
- **Purpose:** Descriptive compositional comparison between the authoritative five-band Hellinger K-Means partition and univariate AGL-only baselines. Both partitions are derived from the same underlying assessment records; this analysis does not constitute external validation, predictive modeling, or causal inference.

## Research Question 1: Alignment with AGL-Only Baselines
- **Raw AGL K-Means vs. Five-Band Hellinger:** ARI = `0.257002`, NMI = `0.322623`, aligned agreement = `75.38%` (1,438 discordant schools).
- **Square-Root AGL K-Means vs. Five-Band Hellinger:** ARI = `0.445820`, NMI = `0.364072`, aligned agreement = `83.39%` (970 discordant schools).
- **Matched-Size Univariate AGL Threshold (`tau = 0.108108`):** Realized sizes `Cluster 1 = 2,716`, `Cluster 2 = 3,125` (imbalance = `1` schools due to `7` tied schools at `tau`); ARI = `0.489494`, aligned agreement = `84.99%` (`877` discordant schools).

## Research Question 2: Where Disagreement Concentrates Across AGL Levels
- **Overall Discordant Cohort (`agl_cluster (matches clusters_agree_aligned 100%)`):** `n = 1,438` schools (`24.62%` of cohort), with AGL median = `0.1359` (IQR: `0.1000`–`0.1623`).
- **Peak Disagreement Decile:** `D6` (`(0.152466, 0.189474]`), where `82.53%` (482 of 584 schools) disagree with the recorded AGL-only baseline.
- Full decile-by-decile disagreement rates are recorded in `tables/agl_decile_cluster_crosstab.csv`.

## Research Question 3: Four-Band Subcomposition Differences at Matched AGL Levels
- **Denominator Handling:** `5,840` schools have positive non-AGL sums (`S_i > 0`); `1` schools have `AGL = 100%` (`S_i = 0`) and are excluded from `q_ij` ratios without zero-imputation (`diagnostics/agl_100_percent_schools.csv`).
- **Within-Decile Subcompositional Separation:** Across AGL deciles containing both Hellinger clusters, the median compositional Hellinger distance `d_H(mean q_C1, mean q_C2)` between the normalized four-band profiles is `0.2138`, peaking in `D1 (`[0.000000, 0.030303]`, d_H = 0.3489)`.
- Inspect `tables/non_agl_subcomposition_by_decile.csv` alongside `within_decile_agl_mean_diff_c1_minus_c2` to distinguish genuine non-AGL reallocation (e.g., Low Emerging vs. Transitioning concentration) from residual within-decile AGL variation.

## Research Question 4: Interpretive Caution
- Divergence between five-band Hellinger clustering and univariate AGL thresholds reflects sensitivity to how non-AGL students are distributed across Low Emerging, High Emerging, Developing, and Transitioning bands.
- Whether this compositional distinction adds practical value depends conditionally on whether the within-decile four-band differences in `tables/non_agl_subcomposition_by_decile.csv` correspond to distinct instructional or resource needs in Philippine early-grade classrooms.
