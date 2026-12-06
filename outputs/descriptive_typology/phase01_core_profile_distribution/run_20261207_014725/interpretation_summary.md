# Phase 01: Core Five-Band Descriptive Profiling and Distribution Overlap

## 1. Analytical Scope and Framing
- **Study:** Early Grade Literacy Profiling and Intervention Prioritization in the Philippines (DepEd CRLA 2025–2026).
- **Authoritative Partition:** Hellinger-transformed K-Means (`k = 2`), ordered by ascending mean *At Grade Level* share for presentation consistency (`Cluster 1` < `Cluster 2`).
- **Typological Interpretation Guardrail:** Cluster labels represent empirical regions of a continuous five-band simplex rather than discrete latent school populations, quality rankings, or causal measures of school or instructional effectiveness.

## 2. Cohort Validation Summary
- **Retained analytical cohort:** 5,841 schools and 645,545 test takers.
- **Cluster 1:** 2,717 schools (46.52% of schools) and 269,559 test takers (41.76% of learners).
- **Cluster 2:** 3,124 schools (53.48% of schools) and 375,986 test takers (58.24% of learners).
- **Raw rows excluded prior to authoritative assignment:** 280 rows (no assignment rows were excluded).
- **Maximum simplex composition sum deviation:** `4.44e-16`.

## 3. School-Weighted Mean vs. Learner-Weighted Pooled Composition (Percentage Points)
School-weighted means give equal weight ($1/N_c$) to every school, whereas learner-weighted shares pool all test takers ($\sum x_{ij} / \sum n_i$) within each cluster:

| Proficiency Band | C1 School Mean (pp) | C1 Learner Pooled (pp) | C1 Δ (L−S) | C2 School Mean (pp) | C2 Learner Pooled (pp) | C2 Δ (L−S) |
|---|---:|---:|---:|---:|---:|---:|
| Low Emerging | 38.08 | 37.36 | -0.72 | 24.41 | 25.34 | +0.93 |
| High Emerging | 14.06 | 13.76 | -0.30 | 6.51 | 7.44 | +0.93 |
| Developing | 16.43 | 15.21 | -1.22 | 11.21 | 11.34 | +0.13 |
| Transitioning | 26.08 | 26.75 | +0.67 | 35.53 | 33.90 | -1.63 |
| At Grade Level | 5.35 | 6.92 | +1.57 | 22.33 | 21.97 | -0.36 |

## 4. Hellinger-Centroid-Derived Representative Compositions (Percentage Points)
Computed via normalized squared mean Hellinger coordinates ($\tilde{p}_{cj} = \bar{h}_{cj}^2 / \sum_m \bar{h}_{cm}^2$). Because square-root transformation dampens right-tail skewness relative to arithmetic averaging, $\tilde{p}_{cj}$ lies between the school-weighted arithmetic mean and the marginal median:

| Proficiency Band | C1 Hellinger-Derived (pp) | C1 School Mean (pp) | C1 Median (pp) | C2 Hellinger-Derived (pp) | C2 School Mean (pp) | C2 Median (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Low Emerging | 40.54 | 38.08 | 36.44 | 24.57 | 24.41 | 23.58 |
| High Emerging | 12.77 | 14.06 | 12.77 | 4.35 | 6.51 | 4.60 |
| Developing | 16.19 | 16.43 | 14.95 | 9.98 | 11.21 | 9.84 |
| Transitioning | 26.68 | 26.08 | 25.21 | 37.99 | 35.53 | 34.25 |
| At Grade Level | 3.82 | 5.35 | 4.40 | 23.11 | 22.33 | 20.12 |

## 5. Distribution Contrasts and Between-Cluster Overlap
**Sign Convention:** All contrasts are computed as **Cluster 2 minus Cluster 1** (positive values indicate higher shares in Cluster 2; negative values indicate higher shares in Cluster 1). Hypothesis-test p-values are omitted because cluster assignments were derived from these five variables.

| Proficiency Band | Δ Median (C2−C1, pp) | Δ Mean (C2−C1, pp) | Rank-Biserial $r_{rb}$ | Prob. Superiority $P(C2>C1)$ | C1 IQR (pp) | C2 IQR (pp) | Overlap Coeff (OVL) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Low Emerging | -12.86 | -13.66 | -0.484 | 0.258 | 20.98 | 17.55 | 0.643 |
| High Emerging | -8.17 | -7.55 | -0.457 | 0.271 | 14.10 | 10.48 | 0.661 |
| Developing | -5.12 | -5.21 | -0.313 | 0.343 | 12.99 | 11.12 | 0.770 |
| Transitioning | +9.04 | +9.45 | +0.381 | 0.691 | 16.77 | 17.60 | 0.721 |
| At Grade Level | +15.73 | +16.99 | +0.865 | 0.933 | 8.83 | 13.85 | 0.293 |

### Key Structural Observations
- **Largest distributional separation:** **At Grade Level** and **Low Emerging** exhibit the largest absolute rank-biserial effect sizes and median shifts between Cluster 1 and Cluster 2.
- **Substantial distributional overlap:** **Developing** and **Transitioning** retain substantial empirical overlap (`OVL`) across the two clusters, demonstrating that intermediate proficiency shares are widely shared across both groups rather than cleanly partitioned.
- **Zero-count prevalence:** Zero-count school shares vary substantially across bands and clusters (detailed in `tables/cluster_profile_summary.csv`), reflecting both compositional concentration and school-size discretization.

## 6. Reconciliation with Prior Reference Tables
- `cluster_profiles_median.csv`: 10 metrics compared, 0 discrepancies (>0.01), max absolute difference = `0.000000` (detected scale: `percentage_points_[0,100]`).
- `cluster_profiles_arithmetic.csv`: 20 metrics compared, 10 discrepancies (>0.01), max absolute difference = `1.627910` (detected scale: `percentage_points_[0,100]`).
- `cluster_profile_dispersion.csv`: 30 metrics compared, 0 discrepancies (>0.01), max absolute difference = `0.000000` (detected scale: `percentage_points_[0,100]`).
