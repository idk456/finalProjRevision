# Phase 04 Diagnostic Summary: AGL-Zero Sensitivity and Ward Cluster Overlap

## Scope and Diagnostic Framing
- This analysis is a targeted boundary-sensitivity diagnostic of the authoritative two-cluster Hellinger K-Means partition (`N = 5,841` schools; Cluster 1 = `2,717`, Cluster 2 = `3,124`).
- Cluster labels (`Cluster 1` and `Cluster 2`) are descriptive presentation labels, not public quality rankings.
- No new k-selection was conducted and the authoritative K-Means partition was not refit.

## 1. Cohort Validation and Ward k=2 Reproduction
- **Authoritative cohort verified:** `5,841` schools (`645,545` total learners), exact 1-to-1 join on `school_id`, with all five proficiency count columns summing to `n_test_takers`.
- **Ward k=2 reproduction verified:** cluster sizes = `5,052` and `789`; Ward vs. K-Means ARI = `0.1131` (NMI = `0.2129`).
- **Smaller Ward cluster AGL summary:** mean AGL = `0.3452%`, median AGL = `0.0000%`.

## 2. Research Question Findings

### RQ1: Do schools with zero At Grade Level counts concentrate in Cluster 1?
- **Yes.** Across the `822` schools with exact `school_at_grade_level_total == 0`, `806` (`98.05%`) fall in K-Means Cluster 1 and `16` (`1.95%`) fall in K-Means Cluster 2.
- Within Cluster 1, `806` of `2,717` schools (`29.67%`) have zero AGL learners, compared with `16` of `3,124` schools (`0.51%`) in Cluster 2 (descriptive Cramér's V = `0.4182`; descriptive only because both variables derive from the same proficiency compositions).

### RQ2: How much overlap exists between the smaller Ward cluster and AGL-zero schools?
- The smaller Ward cluster (`n = 789`) and the overall AGL-zero subset (`n = 822`) are **not** identical sets:
  - Schools in smaller Ward cluster with `AGL == 0`: `719` (`91.13%` of the smaller Ward cluster).
  - Schools in smaller Ward cluster with `AGL > 0`: `70` (`8.87%` of the smaller Ward cluster).
  - Jaccard similarity between smaller Ward cluster and all AGL-zero schools: `0.8061`.
  - Three-way intersection (`Smaller Ward Cluster ∩ K-Means Cluster 1 ∩ AGL == 0`): `719` schools (Jaccard vs. Cluster 1 AGL-zero = `0.8208`).
  - K-Means membership of the `789` smaller Ward schools: `789` (`100.00%`) in Cluster 1 and `0` (`0.00%`) in Cluster 2.

### RQ3: Does removing AGL-zero schools materially change K-Means Cluster 1's descriptive profile?
- Excluding the `806` AGL-zero schools (`29.67%` of Cluster 1 schools; `13.17%` of Cluster 1 learners) leaves `1,911` positive-AGL schools in Cluster 1:

| Proficiency Band | C1 Orig Mean (%) | C1 (AGL>0) Mean (%) | C2 Ref Mean (%) | Shift (C1 AGL>0 - C1 Orig) | Shift as % of C1–C2 Gap |
|---|---:|---:|---:|---:|---:|
| Low Emerging | 38.08% | 36.18% | 24.41% | -1.90 pp | 13.9% |
| High Emerging | 14.06% | 14.42% | 6.51% | +0.35 pp | -4.7% |
| Developing | 16.43% | 15.77% | 11.21% | -0.66 pp | 12.6% |
| Transitioning | 26.08% | 26.03% | 35.53% | -0.05 pp | -0.5% |
| At Grade Level | 5.35% | 7.60% | 22.33% | +2.25 pp | 13.3% |

### RQ4: Boundary subset vs. distinct structural grouping
- Rather than extracting the exact AGL-zero boundary set, Ward linkage (`n = 789`) isolates a compact subset characterized by very low AGL and a distinct lower-band profile that cuts across both K-Means clusters (`ARI = 0.1131`).

## Explicit Interpretation Restrictions
1. **Do not treat the smaller Ward cluster as a superior typology.**
2. **Do not describe every school in the smaller Ward cluster as AGL-zero** (`70` schools have positive AGL counts).
3. **Do not claim that low Ward-vs-K-Means ARI invalidates the Hellinger K-Means partition.**
4. **Do not claim that excluding AGL-zero schools validates the entire Hellinger solution.**
5. **Treat school IDs strictly as administrative identifiers, never as public rankings.**
