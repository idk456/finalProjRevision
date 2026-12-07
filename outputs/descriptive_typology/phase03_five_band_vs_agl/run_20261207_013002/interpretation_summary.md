# Phase 03 Descriptive Summary: Five-Band Hellinger Profiling vs. AGL-Only Baselines

## Scope & Methodological Framing
- **Authoritative Reference Partition:** Five-Band Hellinger K-Means (`k = 2`; `N = 5,841` schools; `645,545` learners; `Cluster 1 = 2,717`, `Cluster 2 = 3,124`).
- **Descriptive Scope:** All partitions are computed from the same CRLA 2025–2026 school-level assessment records. This comparison characterizes how five-band compositional grouping differs from univariate AGL baselines; it does not evaluate predictive accuracy, causal effects, or school quality.

## 1. Separated Concordance & Discordance Across All Three AGL Baselines
- **Legacy Reference — Raw AGL K-Means:** ARI = `0.257002`, NMI = `0.322623`, aligned agreement = `75.38%` (`4,403` concordant; `1,438` discordant). Profiles: `tables/raw_agl_concordance_profiles.csv` and `tables/raw_agl_discordant_profiles.csv`.
- **Baseline A — Square-Root AGL K-Means:** ARI = `0.445820`, NMI = `0.364072`, aligned agreement = `83.3933%` (`4,871` concordant; `970` discordant). Discordant median AGL = `0.1047` (IQR: `0.0833`–`0.1304`). Profiles: `tables/sqrt_agl_concordance_profiles.csv` and `tables/sqrt_agl_discordant_profiles.csv`.
- **Baseline B — Matched-Size Univariate AGL Threshold (`tau = 0.1081081081081081`):** Tie-retaining rule (`AGL < cutpoint_tau assigned to lower-AGL cluster`) yields `Cluster 1 = 2,716` and `Cluster 2 = 3,125` (imbalance = `1` school across `7` tied schools). ARI = `0.489494`, NMI = `0.388265`, aligned agreement = `84.9854%` (`4,964` concordant; `877` discordant). Discordant median AGL = `0.1081` (IQR: `0.0800`–`0.1337`). Profiles: `tables/matched_threshold_concordance_profiles.csv` and `tables/matched_threshold_discordant_profiles.csv`.

## 2. AGL Threshold-Distance Distribution (`|AGL - tau|`)
- **Concordant Schools (`n = 4,964`):** Mean `|AGL - tau|` = `0.1085`, median = `0.0919` (IQR: `0.0498`–`0.1214`; P10–P90: `0.0223`–`0.2208`).
- **Discordant Schools (`n = 877`):** Mean `|AGL - tau|` = `0.0346`, median = `0.0270` (IQR: `0.0123`–`0.0506`; P10–P90: `0.0047`–`0.0739`).
- See `tables/agl_threshold_distance_profiles.csv` and `figures/fig07_agl_threshold_distance_distributions.png` to inspect how strongly disagreement concentrates near `tau` versus extending into the tails.

## 3. Four-Cell Cross-Baseline Discordance Comparison (`N = 5,841`)
- **1. Concordant with Both AGL Baselines:** `n = 4,694` (`80.36%`; Hellinger C1 = `2,008`, C2 = `2,686`; median AGL = `0.1420`).
- **2. Discordant Only with Sqrt-AGL K-Means:** `n = 270` (`4.62%`; Hellinger C1 = `270`, C2 = `0`; median AGL = `0.0955`).
- **3. Discordant Only with Matched-Size AGL Threshold:** `n = 177` (`3.03%`; Hellinger C1 = `0`, C2 = `177`; median AGL = `0.0986`).
- **4. Discordant with Both AGL Baselines:** `n = 700` (`11.98%`; Hellinger C1 = `439`, C2 = `261`; median AGL = `0.1169`).
- Full five-band, learner-weighted, and positive-denominator four-band profiles for all four cells are recorded in `tables/cross_baseline_four_cell_profiles.csv`.

## 4. Tie-Safe AGL Decile & Subcomposition Summary
- **Denominator Handling:** `5,840` schools have positive non-AGL sums (`S_i > 0`); `1` schools have `AGL = 100%` (`S_i = 0`) and are excluded from `q_ij` ratios without zero-imputation.
- **Two-Cluster Support Caveat:** Extreme deciles have uneven cluster representation (`D1` has `36` Cluster 2 schools; `D8` has only `5` Cluster 1 schools; `D9` has `0` Cluster 1 schools). Descriptive within-decile comparisons are best supported in middle deciles (`D2`–`D7`), where peak disagreement occurs in `D4` (`57.09%` vs. Sqrt-AGL) and `D4` (`44.59%` vs. Matched-Size Threshold).
- Within-decile four-band subcompositions (`tables/non_agl_subcomposition_by_decile.csv`) must be read jointly with conditional cluster proportions, decile sizes, and within-decile mean AGL differences rather than relying on any single decile's Hellinger distance alone.
