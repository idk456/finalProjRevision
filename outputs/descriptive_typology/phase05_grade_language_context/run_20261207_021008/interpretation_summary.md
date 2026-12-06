# Phase 05: Grade-Language Assessment and Regional Context Summary

## 1. Cohort & Aggregation Identity Audit (Task 1)
- **Matched authoritative cohort:** 5841 schools (Cluster 1: 2717 schools, 269559 learners; Cluster 2: 3124 schools, 375986 learners).
- **Exact primary aggregation identity matches** (`G1 MT + G2 Fil + G3 Eng == school_*_total` and sum of primary block totals `== n_test_takers`): **5841 / 5841** schools (100.0000%), with **0** mismatches and **0** incomplete/NA records.

## 2. Assessment-Block Profiles & Primary vs. Supplementary Context (Tasks 2 & 3)
| Block | Category | C1 Valid Schools (n) | C2 Valid Schools (n) | C1 Mean AGL (%) | C2 Mean AGL (%) | Diff C2-C1 AGL (pp) | Hellinger Dist. | Directional Pattern |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Grade 1 Mother Tongue | Primary Aggregation | 2,713 | 3,114 | 1.17% | 8.74% | +7.57 | 0.2105 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |
| Grade 2 Filipino | Primary Aggregation | 2,714 | 3,123 | 5.41% | 24.94% | +19.53 | 0.2655 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |
| Grade 3 English | Primary Aggregation | 2,635 | 3,062 | 9.42% | 31.44% | +22.02 | 0.2348 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |
| Grade 2 Mother Tongue | Supplementary | 2,704 | 3,097 | 6.22% | 24.91% | +18.68 | 0.2521 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |
| Grade 3 Mother Tongue | Supplementary | 2,633 | 3,048 | 13.60% | 33.16% | +19.56 | 0.1995 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |
| Grade 3 Filipino | Supplementary | 2,701 | 3,108 | 10.77% | 30.57% | +19.79 | 0.2088 | Consistent (Cluster 2 higher AGL & lower Low Emerging) |

### Primary Block Denominator Weights in `n_test_takers`
- **Grade 1 Mother Tongue**: 199,187 learners (30.86% of cohort `n_test_takers`; mean school share = 31.19%).
- **Grade 2 Filipino**: 219,294 learners (33.97% of cohort `n_test_takers`; mean school share = 34.23%).
- **Grade 3 English**: 227,064 learners (35.17% of cohort `n_test_takers`; mean school share = 34.58%).

## 3. Regional Descriptive Context Across the Five Selected Regions (Task 4)
| Region | Total Schools | C1 Schools | C2 Schools | P(Region \| C1) | P(Region \| C2) | P(C1 \| Region) | P(C2 \| Region) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAR | 663 | 292 | 371 | 10.75% | 11.88% | 44.04% | 55.96% |
| Region I | 1,104 | 519 | 585 | 19.10% | 18.73% | 47.01% | 52.99% |
| Region III | 1,378 | 517 | 861 | 19.03% | 27.56% | 37.52% | 62.48% |
| Region VIII | 1,899 | 1,019 | 880 | 37.50% | 28.17% | 53.66% | 46.34% |
| Region IX | 797 | 370 | 427 | 13.62% | 13.67% | 46.42% | 53.58% |

## 4. Methodological Scope and Interpretation Limitations
1. **No independent confirmation from primary blocks:** Grade 1 Mother Tongue, Grade 2 Filipino, and Grade 3 English are mathematical components of the school-wide proficiency vectors used to generate the k=2 Hellinger clusters; consistency with school-wide profiles reflects part-whole construction rather than independent confirmation.
2. **No external validation from supplementary blocks:** Grade 2 Mother Tongue, Grade 3 Mother Tongue, and Grade 3 Filipino are recorded in the same school-level dataset and serve only as supplementary descriptive context, not external validation.
3. **Cross-sectional multi-grade aggregation (no longitudinal growth inference):** Different grade-language blocks represent distinct learner cohorts and language domains assessed cross-sectionally; differences across Grade 1, Grade 2, and Grade 3 blocks do not measure individual learner reading progression.
4. **Non-causal regional and typological framing:** Regional distributions describe where Cluster 1 and Cluster 2 schools are located across the five selected regions (CAR, Region I, Region III, Region VIII, Region IX) without ranking regions, identifying 'best' or 'worst' regions, or implying causal regional effects.
5. **Geographic scope boundary:** Results apply strictly to the 5,841-school analytical cohort in the five selected regions and must not be generalized to all Philippine public schools.
