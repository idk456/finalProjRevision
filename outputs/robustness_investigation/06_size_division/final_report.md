# Experiment 6 - Final report

*Auto-generated from the results; validation: all checks passed.*

**Scope.** Associations only; no causal claims. n = 12 is a marginal-efficiency heuristic and is not claimed to guarantee clustering stability. Division concentration is not claimed to indicate reporting error.

## 1. Are smaller schools disproportionately affected by zero-valued components?

| Size | Schools | Any zero % | Benchmark % | Mean zero comps |
|---|---:|---:|---:|---:|
| <12 | 280 | 97.14 | 80.33 | 2.111 |
| 12-19 | 434 | 83.87 | 35.41 | 1.371 |
| 20-49 | 1,849 | 54.52 | 6.17 | 0.734 |
| 50-99 | 1,666 | 31.51 | 0.16 | 0.369 |
| 100+ | 1,892 | 10.41 | 0.00 | 0.117 |

Any-zero prevalence falls monotonically across the five size categories. Exploratory logistic model (primary sample): odds ratio per doubling of school size = 0.35 (95% CI 0.33-0.38). Spearman rho (n vs number of zero components, all schools) = -0.559. The benchmark column shows the rate expected if every school sampled the pooled band shares; a gradient is partly mechanical (few learners cannot populate five bands), so compare observed with benchmark rather than reading the gradient as an effect of reporting. Where observed exceeds the benchmark, schools are more heterogeneous than the pooled null, which is expected.

## 2. Do the 434 schools with n = 12-19 differ in zero patterns?

| Measure | 12-19 | n>=20 | OR (95% CI) | Fisher p |
|---|---:|---:|---:|---:|
| any_zero | 83.87 | 32.00 | 11.05 (8.50-14.36) | <0.0001 |
| zero_LE | 11.29 | 1.35 | 9.30 (6.38-13.55) | <0.0001 |
| zero_HE | 51.84 | 19.40 | 4.47 (3.66-5.46) | <0.0001 |
| zero_D | 27.65 | 6.64 | 5.37 (4.24-6.80) | <0.0001 |
| zero_T | 7.83 | 1.07 | 7.84 (5.07-12.12) | <0.0001 |
| zero_AGL | 38.48 | 12.11 | 4.54 (3.68-5.60) | <0.0001 |
| mean_zero_components | 1.37 | 0.41 | - | <0.0001 |

Values are % of the group (denominators 434 and 5,407) except mean zero components. Band tests are exploratory without multiplicity correction.

## 3. Are they disproportionately assigned to Clusters 1 or 3?

| Cluster | 12-19 % | n>=20 % | OR | Fisher p |
|---|---:|---:|---:|---:|
| 1 | 38.48 | 15.24 | 3.48 | <0.0001 |
| 2 | 25.81 | 64.14 | 0.19 | <0.0001 |
| 3 | 35.71 | 20.62 | 2.14 | <0.0001 |

Size group (4) x cluster (3), primary sample: chi-square = 670.7 (dof 6), Cramer's V = 0.240 (bias-corrected 0.239), min expected = 73.6, Monte-Carlo p = 0.0004998. Stratified by zero status (see `small_school_12_19_summary.csv`, section `cluster_share_by_zero_stratum`) shows whether any cluster difference persists within zero-free and zero-containing schools. A cluster rich in small schools is not thereby invalid.

## 4. Does n = 12 remain optimal under alternative weights?

| alpha | Optimal n | Retained | Excluded | Excl % | Min cost | Ties | Cost at n=12 | Rank of n=12 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 8 | 6,003 | 118 | 1.93 | 0.04562 | 1 | 0.05505 | 8 |
| 0.50 | 12 | 5,841 | 280 | 4.57 | 0.06435 | 1 | 0.06435 | 1 |
| 0.75 | 18 | 5,541 | 580 | 9.48 | 0.06506 | 1 | 0.07364 | 14 |

On a 0.01 grid, n = 12 is optimal for alpha in [0.44, 0.56]. Normalisation: min-max over integer thresholds 1..2333, I_min=0.000428633, I_max=1, E_min=0, E_max=0.999837. This tests sensitivity to the trade-off weights only; it does not measure clustering stability.

## 5. How does cluster membership change under stricter size thresholds?

Sizes (clusters 1/2/3), cap-hit rate and agreement with the original solution on shared schools. *Rebuilt* = prior rebuilt from the eligible set (sample + prior + clustering); *fixed* = original matrix, refit only (sample + clustering).

| n>= | Eligible | Sizes (rebuilt) | Cap-hit % | ARI rebuilt | ARI fixed | ARI rebuilt vs fixed |
|---:|---:|---|---:|---:|---:|---:|
| 12 | 5,841 | 991/3580/1270 | 97.92 | 1.0000 | 1.0000 | 1.0000 |
| 15 | 5,696 | 927/3552/1217 | 97.74 | 0.9965 | 0.9965 | 1.0000 |
| 20 | 5,407 | 827/3468/1112 | 97.36 | 0.9925 | 0.9925 | 1.0000 |
| 25 | 5,090 | 731/3343/1016 | 96.86 | 0.9838 | 0.9838 | 1.0000 |
| 30 | 4,770 | 719/3148/903 | 96.48 | 0.9327 | 0.9353 | 0.9959 |

The gap between the rebuilt and fixed columns indicates how much the changed prior (rather than the changed sample) moves the partition. Prior documentation for each threshold is in `threshold_prior_documentation.csv`.

## 6-7. Division association with clusters and zero patterns

| Sample | Test | N | V | V (bias-corr.) | chi2 (dof) | % cells E<5 | Cochran OK | Asymptotic p | Monte-Carlo p |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| primary_n>=12 | division x cluster | 5,841 | 0.255 | 0.240 | 758 (86) | 2 | True | 3.26e-108 | 0.0004998 |
| primary_n>=12 | division x any_zero | 5,841 | 0.329 | 0.318 | 633 (43) | 0 | True | 5.91e-106 | 0.0004998 |
| primary_n>=12 | division x zero_component_count | 5,841 | 0.185 | 0.164 | 800 (172) | 46 | False | 1.15e-81 | 0.0004998 |
| primary_n>=12 | division x joint_zero_pattern | 5,841 | 0.112 | 0.072 | 1766 (1032) | 86 | False | 2.73e-41 | 0.0004998 |
| full_6121 | division x any_zero | 6,121 | 0.359 | 0.349 | 790 (43) | 0 | True | 4.38e-138 | 0.0004998 |
| full_6121 | division x zero_component_count | 6,121 | 0.201 | 0.183 | 989 (172) | 41 | False | 8.84e-115 | 0.0004998 |
| full_6121 | division x joint_zero_pattern | 6,121 | 0.110 | 0.072 | 2081 (1204) | 88 | False | 9.28e-50 | 0.0004998 |

Largest division-cluster adjusted residuals: Northern Samar / cluster 1 (+11.1); Samar (Western Samar) / cluster 2 (-7.5); Calbayog City / cluster 1 (+7.4); Northern Samar / cluster 2 (-7.4); Samar (Western Samar) / cluster 1 (+6.5); Bulacan / cluster 2 (+6.3).
Any-zero prevalence by division (primary sample) ranges 2.6%-62.7% (highest: Kalinga, 62.7%; lowest: City of San Jose Del Monte, 2.6%). Where Cochran's rule fails, rely on the Monte-Carlo p. Strong association is compatible with real compositional differences, language/region mix or local conditions as well as reporting practice; this analysis cannot separate them.

## 8. Does removing any single division materially alter the remaining assignments?

44 leave-one-division-out refits (k=3, primary settings). ARI vs original on remaining schools: rebuilt prior median 0.9968, min 0.9066 (Bataan); fixed prior median 0.9971, min 0.9920 (Northern Samar). Seed-noise floor (refit of the full data with other seeds): min ARI 0.9989. Random same-size removals give mean ARI 0.9979 on average. Divisions with rebuilt ARI < 0.9: 0; < 0.8: 0 (0.9/0.8 are descriptive reference points, not validated cut-offs). Clusters reordered in 0 fits. See `division_stability_summary.csv` for per-division detail, including whether a division's fixed-prior ARI falls below every random-removal control (7 divisions).

## 9. Implications for scope and interpretation of the original typology

* The typology is a description of this eligible sample (n >= 12) under one preprocessing choice; the n = 12 cut-off is a cost heuristic, so conclusions should be reported with the threshold sensitivity above rather than as threshold-free.
* Small schools contribute proportionally more zero components, partly for mechanical sampling reasons; zero-treatment sensitivity (previous experiments) should therefore be read together with school size.
* Divisional structure is part of the data's geography; interpret clusters as school-level profiles that co-vary with administrative area, not as division-independent categories, and avoid inferring reporting error from concentration alone.
* Refits, not the raw ARI of a single run, are the appropriate yardstick: compare each ARI above with the seed-noise floor and the random-removal controls.
* Reviewers should check the numbers above before adopting these sentences; the report is generated mechanically.

## Distinguishing the sensitivities
Sample selection (Experiment E, fixed-prior columns; G fixed-prior columns), zero-prior (rebuilt minus fixed), and clustering (K-Means refit noise, via the seed floor) are reported separately; Experiment D is weight sensitivity only.


Runtime: 41.1 s.
