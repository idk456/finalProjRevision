# Experiment 1: Zero-Pattern Diagnostics in the Philippine CRLA 2025–2026 Dataset

## Executive Summary & Verified Model Provenance

This diagnostic report evaluates whether the primary school-level literacy clustering solution (*k* = 3 K-Means on five GBM-adjusted centered log-ratio [CLR] coordinates) in the DepEd 2025–2026 Comprehensive Rapid Literacy Assessment (CRLA) dataset is systematically associated with zero-valued proficiency bands. **No clustering model was refitted or altered**; all analyses were conducted on the verified primary cluster assignments matched by unique School ID (`school_id`) across the retained sample of **n = 5,841 schools** (`n_test_takers >= 12`, out of 6,121 total schools).

- **Authoritative Assignment File:** `outputs/crla_clustering_results/gbm_adjusted/run_20261205_185110/final/cluster_assignments.csv`
- **Run Identifier:** `run_20261205_185110`
- **Verified Algorithm & Compositional Treatment:** `K-Means` | `gbm_adjusted` | `CLR`
- **Original-to-Canonical Label Mapping:** `{'1': 1, '2': 2, '3': 3}`

---

## Sample Reconciliation & Band-Level Zero Prevalence (Full vs. Filtered)

- **Full Dataset:** 6,121 schools across 5 regions, 44 divisions, and 13 assessment languages.
- **Excluded (`n_test_takers < 12`):** 280 schools.
- **Retained Primary Sample (`n_test_takers >= 12`):** 5,841 schools.
  - Schools with at least one zero-valued band: **2,094** (35.85%)
  - Schools with strictly positive counts in all five bands: **3,747** (64.15%)
  - Total zero-valued band cells across retained schools: **2,789**

| Band | Full Name | Full Dataset Zeros (N=6,121) | Excluded Zeros (n<12) | Retained Zeros (n=5,841) | Retained Zero % | Cluster 1 Zero % (n=991) | Cluster 2 Zero % (n=3,580) | Cluster 3 Zero % (n=1,270) | Cramér's V |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LE** | Low Emerging | 203 (3.32%) | 81 | **122** | **2.09%** | 1.21% (12) | 1.34% (48) | 4.88% (62) | **0.1030** |
| **HE** | High Emerging | 1,458 (23.82%) | 184 | **1,274** | **21.81%** | 20.18% (200) | 0.03% (1) | 84.49% (1,073) | **0.8195** |
| **D** | Developing | 603 (9.85%) | 124 | **479** | **8.20%** | 9.08% (90) | 3.99% (143) | 19.37% (246) | **0.2250** |
| **T** | Transitioning | 145 (2.37%) | 53 | **92** | **1.58%** | 6.36% (63) | 0.56% (20) | 0.71% (9) | **0.1737** |
| **AGL** | At Grade Level | 971 (15.86%) | 149 | **822** | **14.07%** | 82.64% (819) | 0.06% (2) | 0.08% (1) | **0.8914** |

---

## Interpretation Boundary

These are descriptive association diagnostics, not an independent validation of the clusters. The original clustering was fitted using the same five proficiency-band compositions after zero replacement and CLR transformation. Consequently, an association between cluster membership and the original zero indicators is expected to be possible by construction. The analyses can document how zero patterns are distributed across the fixed assignments, but cannot by themselves establish that zero replacement caused the clusters or that the clusters are educationally invalid.

## Answers to Core Diagnostic Questions

### 1. Are the existing clusters strongly associated with individual zero indicators?

The five band-specific contingency tables quantify how frequently zero-valued components occur within each existing cluster. Cramér's *V* summarizes association magnitude; the five raw p-values are accompanied by Holm-adjusted values for this family of tests:

- **`zero_LE` (Low Emerging = 0):** $\chi^2 = 61.98$ (df = 2; raw p = 3.5e-14; Holm-adjusted p = 3.5e-14), **Cramér's V = 0.1030** (Small).
- **`zero_HE` (High Emerging = 0):** $\chi^2 = 3,923.10$ (df = 2; raw p = < 1e-300 (numerical underflow); Holm-adjusted p = < 1e-300 (numerical underflow)), **Cramér's V = 0.8195** (Large).
- **`zero_D` (Developing = 0):** $\chi^2 = 295.62$ (df = 2; raw p = 6.4e-65; Holm-adjusted p = 1.9e-64), **Cramér's V = 0.2250** (Small).
- **`zero_T` (Transitioning = 0):** $\chi^2 = 176.20$ (df = 2; raw p = 5.5e-39; Holm-adjusted p = 1.1e-38), **Cramér's V = 0.1737** (Small).
- **`zero_AGL` (At Grade Level = 0):** $\chi^2 = 4,640.70$ (df = 2; raw p = < 1e-300 (numerical underflow); Holm-adjusted p = < 1e-300 (numerical underflow)), **Cramér's V = 0.8914** (Large).

### 2. How are zero AGL and zero HE distributed across the clusters?

The following percentages report zero prevalence within each cluster and the distribution of zero-bearing schools across clusters. They describe the observed partition; they do not establish that a zero pattern caused cluster membership:

- **Cluster 1 and `zero_AGL`:** Of the 991 schools in Cluster 1, **819 (82.64%)** have zero learners in At Grade Level (`AGL = 0`). Conversely, out of all 822 schools with `AGL = 0` in the filtered dataset, **99.64%** belong to Cluster 1 (compared to 0.06% in Cluster 2 and 0.08% in Cluster 3).
- **Cluster 3 and `zero_HE`:** Of the 1,270 schools in Cluster 3, **1,073 (84.49%)** have zero learners in High Emerging (`HE = 0`). Conversely, out of all 1,274 schools with `HE = 0` in the filtered dataset, **84.22%** belong to Cluster 3 (compared to 20.18% in Cluster 1 and 0.03% in Cluster 2).
- **Cluster 2 as the predominantly non-zero interior cluster:** Of the 3,580 schools in Cluster 2, **3,383 (94.50%)** have zero-free compositions across all five bands, accounting for **90.29%** of all zero-free schools in the dataset.

### 3. Do certain joint zero patterns dominate particular clusters?

The retained sample contains **25 observed 5-character zero masks** (`LE-HE-D-T-AGL`). For the unaggregated table, the 10,000-iteration Monte Carlo permutation test gives $\chi^2 = 9,300.28$, permutation $p = 0.0001$, and **Cramér's V = 0.8923**. A supplementary table pools masks occurring in fewer than 25 schools: $\chi^2 = 9,046.09$ (df = 22, asymptotic p = < 1e-300 (numerical underflow); Cramér's V = 0.8800; sparse expected cells = 0). These tests quantify association in the observed contingency tables; they are not independent validation of the clustering.

- **Cluster 1 Dominant Masks:**
  - `00001` (Zero in: AGL): **529 schools** (53.38% of Cluster 1)
  - `00000` (No zeros (All 5 bands > 0)): **172 schools** (17.36% of Cluster 1)
  - `01001` (Zero in: HE, AGL): **147 schools** (14.83% of Cluster 1)
  - `01101` (Zero in: HE, D, AGL): **37 schools** (3.73% of Cluster 1)
- **Cluster 2 Dominant Masks:**
  - `00000` (No zeros (All 5 bands > 0)): **3,383 schools** (94.50% of Cluster 2)
  - `00100` (Zero in: D): **130 schools** (3.63% of Cluster 2)
  - `10000` (Zero in: LE): **42 schools** (1.17% of Cluster 2)
  - `00010` (Zero in: T): **12 schools** (0.34% of Cluster 2)
- **Cluster 3 Dominant Masks:**
  - `01000` (Zero in: HE): **784 schools** (61.73% of Cluster 3)
  - `01100` (Zero in: HE, D): **219 schools** (17.24% of Cluster 3)
  - `00000` (No zeros (All 5 bands > 0)): **192 schools** (15.12% of Cluster 3)
  - `11000` (Zero in: LE, HE): **41 schools** (3.23% of Cluster 3)

### 4. Does the number of zeros vary substantially between clusters?

Cross-tabulating the number of zero bands per school (0, 1, 2, 3+) against cluster membership yields $\chi^2 = 3,829.23$ (df = 6, p = < 1e-300 (numerical underflow)) and **Cramér's V = 0.5725** (Large under the script's descriptive benchmark):

- **Cluster 1:** Mean = **1.195** zeros/school (SD = 0.819); only **17.36%** are zero-free.
- **Cluster 2:** Mean = **0.060** zeros/school (SD = 0.263); **94.50%** are zero-free.
- **Cluster 3:** Mean = **1.095** zeros/school (SD = 0.654); only **15.12%** are zero-free.

### 5. Are zero patterns concentrated in certain divisions, regions, or school-size groups?

The tables below describe how the observed zero indicators vary across the two school-size groups, divisions, regions, and assessment languages:

- **School Size (`n_test_takers`):** Any-zero prevalence is **83.87%** among schools with `12 <= n_test_takers < 20` (n = 434; mean = 1.371 zero components/school), compared with **32.00%** among schools with `n_test_takers >= 20` (n = 5,407). This is a two-group contrast, not evidence of a monotonic trend across all school sizes.
- **Divisions (44 SDOs):** Division-level any-zero prevalence spans from **2.63%** (`City of San Jose Del Monte`) up to **62.75%** (`Kalinga`), with division-by-cluster Cramér's V = **0.2548** and division-by-any-zero Cramér's V = **0.3292**. Haberman adjusted standardized residuals (`std_res_any_zero`, `std_res_zero_HE`, `std_res_zero_AGL` in `division_zero_summary.csv`) are descriptive flags. Because many division-by-outcome cells are inspected, |z| thresholds should not be interpreted as multiplicity-adjusted discoveries; follow-up inference would require a prespecified correction or validation design.
- **Regions & Assessment Languages:** Regional and language distributions are documented in `region_zero_summary.csv` and `language_zero_summary.csv`, explicitly separating $P(\text{Cluster} \mid \text{Language})$ from $P(\text{Language} \mid \text{Cluster})$ to prevent base-rate confusion across major vs. minority mother-tongue languages.

### 6. What does the diagnostic establish, and what remains unproven?

- **What is established:** The outputs document the distribution of individual zeros, joint zero masks, zero counts, and administrative descriptors across the fixed primary assignments. The CSV tables provide the corresponding counts, percentages, chi-square statistics, Cramér's V values, p-values, and exploratory division-level residuals.
- **What remains unproven (critical methodological boundary):** Association alone **does not prove** that the GBM zero-replacement imputation values or CLR log-ratio boundary distortion artificially generated these clusters. Genuine educational differences (e.g., small remote schools truly having zero At Grade Level readers, or specific cohorts lacking High Emerging learners) could co-occur with small cohort sizes. Establishing whether the cluster geometry is robust or sensitive to zero-replacement imputation requires **subsequent perturbation and replacement-sensitivity experiments** (e.g., varying multiplicative/Bayesian-multiplicative replacement parameters $\delta$, testing alternative simplex geometries, and evaluating cluster assignment stability across zero-modified vs. zero-free strata).