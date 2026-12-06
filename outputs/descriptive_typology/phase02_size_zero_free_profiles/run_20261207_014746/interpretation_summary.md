# Phase 02 Descriptive Sensitivity Summary: School-Size-Stratified and Zero-Free Cluster Profiling

## 1. Cohort & Quartile Validation
- **Authoritative Matched Cohort:** 5,841 schools and 645,545 learners.
- **Cluster 1 (lower At Grade Level share):** 2,717 schools (269,559 learners); mean At Grade Level = 5.35%.
- **Cluster 2 (higher At Grade Level share):** 3,124 schools (375,986 learners); mean At Grade Level = 22.33%.
- **Zero-Free Cohort (strictly positive counts in all 5 bands):** 3,747 schools (64.15% of cohort); zero-containing schools = 2,094.
- **Applied Experiment 04 School-Size Quartiles:** Q1 `[12, 36]`, Q2 `(36, 63]`, Q3 `(63, 128]`, Q4 `(128, 2333]`.

## 2. School-Size Quartile Composition & Zero Prevalence
| Quartile | Interval | Schools | C1 Share (%) | C2 Share (%) | Any-Zero Prevalence (%) | Zero-Free Prevalence (%) |
|---|---|---:|---:|---:|---:|---:|
| Q1 | `[12, 36]` | 1,500 | 49.1% | 50.9% | 69.2% | 30.8% |
| Q2 | `(36, 63]` | 1,450 | 47.9% | 52.1% | 39.4% | 60.6% |
| Q3 | `(63, 128]` | 1,433 | 46.6% | 53.4% | 25.1% | 74.9% |
| Q4 | `(128, 2333]` | 1,458 | 42.4% | 57.6% | 8.5% | 91.5% |

## 3. Directional Consistency Across All Six Strata (Cluster 1 − Cluster 2)
- **Bands with identical mean contrast direction across Full Cohort, Q1–Q4, and Zero-Free Cohort (5/5):** Low Emerging, High Emerging, Developing, Transitioning, At Grade Level.
- **Bands whose sign flips in at least one stratum (0/5):** None.

| Proficiency Band | Full Diff (pp) | Q1 Diff (pp) | Q2 Diff (pp) | Q3 Diff (pp) | Q4 Diff (pp) | Zero-Free Diff (pp) | All 6 Strata Same Sign? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Low Emerging | +13.66 | +19.00 | +12.38 | +11.72 | +11.44 | +10.99 | Yes |
| High Emerging | +7.55 | +9.09 | +8.06 | +7.16 | +5.97 | +5.88 | Yes |
| Developing | +5.21 | +6.80 | +5.68 | +4.97 | +3.08 | +3.70 | Yes |
| Transitioning | -9.45 | -14.42 | -9.66 | -7.88 | -5.87 | -6.90 | Yes |
| At Grade Level | -16.99 | -20.46 | -16.46 | -15.97 | -14.62 | -13.68 | Yes |

## 4. Compositional Separation & Zero-Free Selection Shift
- **Hellinger Distance Between Cluster Mean Profiles:** Full Cohort = 0.2236; Q1 (12–36) = 0.2937; Q2 (37–63) = 0.2236; Q3 (64–128) = 0.2046; Q4 (129–2333) = 0.1755; Zero-Free Cohort = 0.1706.
- **Zero-Free Size Selection (Cluster 1):** Mean `n_test_takers` increases from 99.2 (Full) to 128.2 (Zero-Free; median 60.0 → 83.0).
- **Zero-Free Size Selection (Cluster 2):** Mean `n_test_takers` increases from 120.4 (Full) to 158.4 (Zero-Free; median 65.0 → 95.0).

## 5. Methodological & Interpretive Guardrails
1. **Descriptive Typology Only:** These summaries characterize existing Hellinger K-Means (`k=2`) partitions without refitting or altering labels; they do not establish causal effects of school size on literacy outcomes.
2. **Zero-Free Selection Bias:** Conditioning on strictly positive counts across all five bands systematically excludes smaller schools (where integer counts of zero occur more frequently even under identical underlying proficiency rates). Consequently, the zero-free cohort (`N = 3,747`) is not representative of the full school population (`N = 5,841`).
3. **Diagnostic Sensitivity, Not Causal Proof:** Persistence of cluster contrasts within school-size strata and among zero-free schools shows that the two profiles remain descriptively distinguishable under stratification, not that zero-inflation or school size had zero influence on the original Hellinger K-Means partition.
