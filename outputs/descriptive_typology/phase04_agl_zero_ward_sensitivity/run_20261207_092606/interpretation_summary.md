# Phase 04 Diagnostic Summary: AGL-Zero Sensitivity and Ward Cluster Overlap

## Scope and Diagnostic Framing
- This analysis is a **boundary-subset and profile-sensitivity diagnostic** of the authoritative two-cluster Hellinger K-Means partition (`N = 5,841` schools; `645,545` learners; Cluster 1 = `2,717`, Cluster 2 = `3,124`).
- Cluster labels (`Cluster 1` and `Cluster 2`) are descriptive presentation labels, not public quality rankings.
- No new k-selection was conducted and the authoritative K-Means partition was not refit.

## 1. Cohort Validation and Ward k=2 Reproduction
- **Authoritative cohort verified:** `5,841` schools (`645,545` total learners), exact 1-to-1 join on `school_id`, with all five proficiency count columns summing to `n_test_takers`.
- **Ward k=2 reproduction verified:** cluster sizes = `5,052` and `789`; Ward vs. K-Means ARI = `0.113126` (NMI = `0.212892`).
- **Smaller Ward cluster AGL summary:** mean AGL = `0.3452%`, median AGL = `0.0000%`.
- **Automated nesting assertions passed:** `True` (`9/9` checks verified).

## 2. Research Question Findings

### RQ1: Do schools with zero At Grade Level counts concentrate in Cluster 1?
- **Yes.** Across the `822` schools with exact `school_at_grade_level_total == 0`, `806` (`98.05%`) fall in K-Means Cluster 1 and `16` (`1.95%`) fall in K-Means Cluster 2.
- Within Cluster 1, `806` of `2,717` schools (`29.67%`) have zero AGL learners, compared with `16` of `3,124` schools (`0.51%`) in Cluster 2 (descriptive Cramér's V = `0.4182`; descriptive only because both variables derive from the same proficiency compositions).

### RQ2: How much overlap exists between the smaller Ward cluster, K-Means clusters, and AGL-zero schools?
- **Complete nesting inside Cluster 1:** All `789` of the `789` smaller-Ward schools (`100.00%`) belong to Hellinger K-Means Cluster 1, and `0` (`0.00%`) belong to Cluster 2.
- **Composition by AGL-zero status:** Within the `789` smaller-Ward schools:
  - Schools with exact `AGL == 0`: `719` (`91.13%` of the smaller Ward cluster; capturing `719` of the `822` cohort-wide AGL-zero schools).
  - Schools with positive AGL counts (`AGL > 0`): `70` (`8.87%` of the smaller Ward cluster).
- **Set similarity and three-way intersection:**
  - Jaccard similarity between smaller Ward cluster and all AGL-zero schools: `0.806054`.
  - Three-way intersection (`Smaller Ward Cluster ∩ K-Means Cluster 1 ∩ AGL == 0`): `719` schools (Jaccard vs. Cluster 1 AGL-zero = `0.820776`).

### RQ3: Does removing AGL-zero schools materially change K-Means Cluster 1's descriptive profile?
- Excluding the `806` AGL-zero schools (`29.67%` of Cluster 1 schools; `13.17%` of Cluster 1 learners) leaves `1,911` positive-AGL schools in Cluster 1. Across all five proficiency bands, the descriptive profile of those `1,911` positive-AGL schools remains distinct from Cluster 2:

| Proficiency Band | C1 Orig Mean (%) | C1 (AGL>0) Mean (%) | C2 Ref Mean (%) | Shift (C1 AGL>0 - C1 Orig) | Shift as % of C1–C2 Gap |
|---|---:|---:|---:|---:|---:|
| Low Emerging | 38.08% | 36.18% | 24.41% | -1.90 pp | 13.9% |
| High Emerging | 14.06% | 14.42% | 6.51% | +0.35 pp | -4.7% |
| Developing | 16.43% | 15.77% | 11.21% | -0.66 pp | 12.6% |
| Transitioning | 26.08% | 26.03% | 35.53% | -0.05 pp | -0.5% |
| At Grade Level | 5.35% | 7.60% | 22.33% | +2.25 pp | 13.3% |

### RQ4: Boundary subset vs. nested structural grouping
- The smaller Ward cluster is entirely nested within Hellinger K-Means Cluster 1. It captures a concentrated low-AGL subset, including 719 schools with zero AGL learners and 70 schools with positive AGL counts. It is not an alternative partition cutting across both Hellinger clusters.
- The modest global agreement (`ARI = 0.113126`, `NMI = 0.212892`) reflects granularity and size asymmetry (`789` vs. `2,717` schools), not cross-cutting cluster assignments.

## Explicit Interpretation Restrictions
1. **Do not describe the smaller Ward cluster as a separate school-quality type** or superior typology.
2. **Do not claim that Ward clustering validates Hellinger K-Means** (nor that low ARI invalidates it).
3. **Do not claim that every smaller-Ward school has AGL zero** (`70` smaller-Ward schools have positive AGL counts).
4. **Do not state that the smaller Ward cluster crosses both Hellinger clusters** (`789/789` are nested inside Cluster 1).
5. **Do not claim that removing AGL-zero schools independently validates the entire partition** (this is a descriptive boundary-subset and profile-sensitivity diagnostic).
6. **Treat school IDs strictly as administrative identifiers, never as public rankings.**
