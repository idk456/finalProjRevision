# Experiment 8 — CRLA 2025–2026 Robustness Integration & Scientific Evidence Audit

> **AUDIT CLASSIFICATION:** `OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE` — Original k=3 partition depends substantially on GBM zero-replacement settings and boundary-zero schools (97.92% cap-hit rate; zero-free subset ARI=0.1564 under unadjusted GBM; zero-free-only refit ARI=0.0396). Reframe manuscript around zero-pattern behavior and compositional preprocessing sensitivity rather than claiming an invariant school typology.


## 1. Executive Summary
- **Study Evaluated:** *A Cluster-Based Analysis of School-Level Literacy Proficiency Patterns Across Selected Philippine Regions Using DepEd CRLA 2025–2026 Data*
- **Final Evidence Classification:** **`OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`**
- **Core Determination:** Original k=3 partition depends substantially on GBM zero-replacement settings and boundary-zero schools (97.92% cap-hit rate; zero-free subset ARI=0.1564 under unadjusted GBM; zero-free-only refit ARI=0.0396). Reframe manuscript around zero-pattern behavior and compositional preprocessing sensitivity rather than claiming an invariant school typology.
- **Manuscript Audit Status:** No manuscript DOCX supplied; full textual audit has NOT been performed. Crosswalk uses the prompt chapter structure and baseline claims.
- **Ambiguous Column Mappings Detected:** 1 (logged to `validation/column_mapping_audit.csv`).

---

## 2. Experiment Completion Audit
| Experiment   | Name                                                     | Manifest_Found   | Execution_Status           | Sample_Size   |   Discovered_Files |   Required_Files |
|:-------------|:---------------------------------------------------------|:-----------------|:---------------------------|:--------------|-------------------:|-----------------:|
| EXP01        | Zero-pattern diagnostics                                 | True             | completed_final            | 5841          |                 21 |                6 |
| EXP02        | Zero-replacement sensitivity                             | True             | completed_manifest_present | MISSING       |                 30 |                9 |
| EXP03        | Zero-free geometry and clustering                        | True             | completed_manifest_present | 5841          |                 38 |                8 |
| EXP04        | Baseline representation comparison                       | True             | completed_manifest_present | 5841          |                 26 |                7 |
| EXP05        | Model selection and stability                            | True             | completed_manifest_present | MISSING       |                 25 |               10 |
| EXP06        | School-size threshold and division sensitivity           | True             | completed_manifest_present | MISSING       |                 34 |                9 |
| EXP07        | Compositional cluster profiles and Wilcoxon effect sizes | True             | completed                  | 5841          |                 25 |               11 |

### Missing Evidence Audit
**3 non-critical/optional item(s) logged in `missing_outputs.csv`:**

| experiment_id   | experiment_name                   | missing_filename          | severity                  | impact                                                                 |
|:----------------|:----------------------------------|:--------------------------|:--------------------------|:-----------------------------------------------------------------------|
| EXP02           | Zero-replacement sensitivity      | final_report.md|README.md | OPTIONAL_NARRATIVE_REPORT | Narrative summary absent; quantitative CSV tables present and audited. |
| EXP03           | Zero-free geometry and clustering | final_report.md|README.md | OPTIONAL_NARRATIVE_REPORT | Narrative summary absent; quantitative CSV tables present and audited. |
| EXP05           | Model selection and stability     | final_report.md|README.md | OPTIONAL_NARRATIVE_REPORT | Narrative summary absent; quantitative CSV tables present and audited. |

---

## 3. Reproducibility and Numerical Consistency
All 16 mandatory consistency checks were audited across discovered artifacts:

|   check_id | check_name                                                       | expected_baseline                                 | observed_value                               | validation_status   | discrepancy_classification   |
|-----------:|:-----------------------------------------------------------------|:--------------------------------------------------|:---------------------------------------------|:--------------------|:-----------------------------|
|          1 | Original raw population = 6,121                                  | 6121                                              | 6121                                         | VERIFIED            | None (Exact match)           |
|          2 | Primary retained population (n>=12) = 5,841                      | 5841                                              | 5841                                         | VERIFIED            | None (Exact match)           |
|          3 | Excluded low-n population (n<12) = 280                           | 280                                               | 280                                          | VERIFIED            | None (Exact match)           |
|          4 | Stricter sensitivity population (n>=20) = 5,407                  | 5407                                              | 5407                                         | VERIFIED            | None (Exact match)           |
|          5 | Difference between n>=12 and n>=20 = 434                         | 434                                               | 434                                          | VERIFIED            | None (Exact match)           |
|          6 | Zero-containing + zero-free schools = 5,841                      | 2,094 + 3,747 = 5,841                             | 2094 + 3747 = 5841                           | VERIFIED            | None (Exact match)           |
|          7 | Total zero components = 2,789                                    | 2789.0                                            | 2789                                         | VERIFIED            | None (Exact match)           |
|          8 | Capped replacements = 2,731                                      | 2731.0                                            | 2731                                         | VERIFIED            | None (Exact match)           |
|          9 | Cap-hit rate ~ 97.92%                                            | 97.92                                             | 97.9204                                      | VERIFIED            | None (Exact match)           |
|         10 | Original cluster sizes sum to 5,841                              | 5,841                                             | 5841                                         | VERIFIED            | None (Exact match)           |
|         11 | Original cluster sizes are 991, 3,580, and 1,270                 | {'1': 991, '2': 3580, '3': 1270}                  | {'1': 991, '2': 3580, '3': 1270}             | VERIFIED            | None (Exact match)           |
|         12 | Geometric compositions strictly positive and sum to 1.0          | all > 0 and row sum == 1.0                        | strictly_positive=True, max_sum_err=1.11e-16 | VERIFIED            | None (Exact match)           |
|         13 | Weighted and arithmetic profiles use distinct intended estimands | Unweighted school mean vs pooled test-taker ratio | total_test_takers_present=True               | VERIFIED            | None (Exact match)           |
|         14 | ARI comparisons use identical school populations                 | Shared population                                 | n_schools column absent                      | CONDITIONAL         | Unresolved                   |
|         15 | WSS comparisons use compatible feature spaces                    | Single geometry per WSS curve                     | distinct_spaces=1                            | VERIFIED            | None (Exact match)           |
|         16 | Holm adjustment covers the intended 20 Wilcoxon tests            | 20 tests (4 block pairs x 5 bands)                | 20 tests                                     | VERIFIED            | None (Exact match)           |

---

## 4. Zero-Pattern Findings (Experiment 1 Integration)
- **Baseline Reference:** Among the $5,841$ retained schools ($n_{\text{test\_takers}} \ge 12$), $2,094$ schools contain at least one count zero and $3,747$ are zero-free ($2,789$ total zero components). Full-dataset overlapping zero counts (LE $= 203$, HE $= 1,458$, Developing $= 603$, Transitioning $= 145$, AGL $= 971$) must never be substituted for filtered-sample counts.
- **Audited Evidence:** See `CLM-01` in `synthesis/evidence_claims.csv` (Cramér's $V$ status: `VERIFIED`). Zero patterns are evaluated strictly as structural compositional boundary phenomena rather than assumed reporting errors.

---

## 5. Alternative Zero-Treatment Findings (Experiment 2 Integration)
- **Central Methodological Concern:** Under the original GBM setting (`frac=0.65`, `adjust=True`, leave-one-school-out pooled prior), $2,731 / 2,789$ zero components ($97.92\%$) hit the replacement cap, and changing zero-replacement settings yielded overall $\text{ARI} = 0.3999$ (zero-containing $\text{ARI} = 0.8182$; zero-free $\text{ARI} = 0.1564$).
- **Mechanism Distinction:** Direct replacement alters only the $2,094$ zero-containing schools, whereas the resulting shift in K-Means centroids in CLR space indirectly reclassifies the $3,747$ zero-free schools (`CLM-02`, `CLM-03`).

---

## 6. Zero-Free Compositional Findings (Experiment 3 Integration)
- **Strict Separation of Designs:**
  - *Design A (Full-sample models evaluated on shared zero-free schools, $n = 3,747$):* Isolates indirect global centroid distortion (`EXP02`).
  - *Design B (Zero-free-only models fitted exclusively on $n = 3,747$ strictly positive schools):* Tests whether compositional clusters emerge without zero imputation (`EXP03`, `CLM-04`). Note that the zero-free stratum systematically excludes schools with zero AGL or zero HE and therefore does not represent the entire school population.

---

## 7. Baseline Comparison (Experiment 4 Integration)
- Compares 1D AGL-only K-Means, raw 5-band proportion K-Means, 1D ILR balance, 5D CLR K-Means, and Ward CLR clustering (`CLM-05`).
- Baseline published agreements at $k=3$: CLR K-Means vs. Ward $\text{ARI} = 0.7683$; AGL-only vs. CLR K-Means $\text{ARI} = 0.0706$; AGL-only vs. Ward $\text{ARI} = 0.0381$. WSS values are never compared across incompatible feature spaces.

---

## 8. Model Selection and Stability (Experiment 5 Integration)
- Published silhouettes across $k = 3, 4, 5$ form a flat plateau ($0.40067$, $0.40460$, $0.40351$), whereas initialization stability ($0.99766$ at $k=3$ vs. $0.69090$ at $k=4$ and $0.63194$ at $k=5$) and Ward agreement ($0.76827$ at $k=3$ vs. $0.42332$ at $k=5$) differentiate candidate partitions (`CLM-06`). Small clusters at $k=4$ ($4.52\%$) and $k=5$ ($4.25\%$) are evaluated substantively rather than discarded automatically.

---

## 9. School-Size Sensitivity (Experiment 6 Integration)
- The threshold $n \ge 12$ ($C = 0.06435$) derives from the trade-off heuristic $C(n) = 0.5\,I_{\text{norm}}(n) + 0.5\,E_{\text{norm}}(n)$ and is not an empirical stability optimum. The $n \ge 12$ vs. $n \ge 20$ $\text{ARI} = 0.9925$ covers only the $5,407$ shared schools and does not directly verify the $434$ schools with $n \in [12, 19]$.

---

## 10. Division-Level Sensitivity (Experiment 6 Integration)
- Integrates division-by-cluster Cramér's $V$, division-by-zero-pattern associations, and leave-one-division-out refitting across the $44$ administrative divisions (`CLM-07`). Geographic concentration is interpreted cautiously without inferring reporting artifacts solely from division association.

---

## 11. Arithmetic, Geometric, and Weighted Cluster Profiles (Experiment 7 Integration)
- Reconciles unweighted arithmetic school means, inverse-CLR geometric centers, and test-taker-weighted pooled compositions (`CLM-08`). Weighted proportions describe the constructed school-level assessment aggregate (`G1_MT + G2_FIL + G3_ENG`) and must not be cited as national learner census figures.

---

## 12. Grade-Language Overlap Assessment (Experiment 7 Integration)
- **Directly Overlapping Characterization Blocks:** `G1_MT`, `G2_FIL`, and `G3_ENG` sum directly into `n_test_takers` and cannot serve as independent validation.
- **Non-Overlapping Supplemental Blocks:** `G2_MT`, `G3_MT`, and `G3_FIL` are excluded from `n_test_takers`, but originate from the same schools and cross-sectional assessment system (not statistically independent observations or longitudinal learner gains).

---

## 13. Wilcoxon Effect-Size Interpretation (Experiment 7 Integration)
- Evaluates all 20 paired block-band Wilcoxon signed-rank tests under Holm family-wise adjustment (`CLM-09`). Prioritizes matched-pairs rank-biserial correlation ($r_{rb}$), median/IQR differences, and percentage of exact zero paired differences over raw $p$-values (e.g., G3 FIL–MT Developing has raw $p = 0.0459$ but Holm $p = 0.138$ and median $0.00\text{ pp}$; several Holm-significant shifts have median $0.00\text{ pp}$ due to large $N > 5,700$).

---

## 14. Final Evidence Classification
- **Classification:** **`OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`**
- **Justification:** Original k=3 partition depends substantially on GBM zero-replacement settings and boundary-zero schools (97.92% cap-hit rate; zero-free subset ARI=0.1564 under unadjusted GBM; zero-free-only refit ARI=0.0396). Reframe manuscript around zero-pattern behavior and compositional preprocessing sensitivity rather than claiming an invariant school typology.

---

## 15. Assessment of All Four Research Questions
| research_question   | question_text                                                                                                                                      |   total_mapped_claims |   verified_claims |   missing_claims | assessment_status                                                                    |
|:--------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|----------------------:|------------------:|-----------------:|:-------------------------------------------------------------------------------------|
| RQ1                 | Pre-clustering data quality, school size, count zeros, all-zero grade blocks, and n_test_takers aggregation rule                                   |                     3 |                 3 |                0 | EVIDENCED (3/3 claims verified under OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE) |
| RQ2                 | Groupings from AGL-only baseline vs five-band CLR K-Means and Ward clustering for k=2–8                                                            |                     1 |                 0 |                1 | INSUFFICIENT EVIDENCE — Required experiment outputs not yet supplied                 |
| RQ3                 | Internal validity, cluster balance, agreement at matched k, and sensitivity to initialization, zero treatment, school-size threshold, and division |                     3 |                 1 |                2 | PARTIALLY EVIDENCED (1/3 claims verified; 2 missing)                                 |
| RQ4                 | Differences across proficiency bands and grade-language blocks, and insights beyond AGL alone                                                      |                     2 |                 2 |                0 | EVIDENCED (2/2 claims verified under OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE) |

### Standardized Evidence Claims Summary
| claim_id   | research_question   | experiment_id   | metric_name                         | metric_value        | validation_status   |
|:-----------|:--------------------|:----------------|:------------------------------------|:--------------------|:--------------------|
| CLM-01     | RQ1                 | EXP01           | max_cramers_v                       | 0.8923              | VERIFIED            |
| CLM-02     | RQ1                 | EXP02           | cap_hit_pct                         | 97.9204015776264    | VERIFIED            |
| CLM-03     | RQ3                 | EXP02           | zero_free_ari                       | 0.15636430357883105 | VERIFIED            |
| CLM-04     | RQ1                 | EXP03           | zero_free_kmeans_k3_vs_original_ari | 0.03960188523918763 | VERIFIED            |
| CLM-05     | RQ2                 | EXP04           | agl_vs_clr_ari                      | NOT AVAILABLE       | MISSING             |
| CLM-06     | RQ3                 | EXP05           | max_silhouette                      | NOT AVAILABLE       | MISSING             |
| CLM-07     | RQ3                 | EXP06           | min_lodo_ari                        | NOT AVAILABLE       | MISSING             |
| CLM-08     | RQ4                 | EXP07           | max_abs_diff_pp_arith_vs_geom       | 2.79199898549804    | VERIFIED            |
| CLM-09     | RQ4                 | EXP07           | max_abs_rank_biserial_r             | 0.7022771757607364  | VERIFIED            |

---

## 16. Methodological Limitations
1. **Exploratory Descriptive Scope:** K-Means partitions continuous compositional gradients into discrete prototypes; clusters are descriptive heuristics, not natural taxons or DepEd classifications.
2. **Zero-Imputation Sensitivity:** High cap-hit saturation ($97.92\%$) under GBM replacement creates sensitivity in global CLR centroids.
3. **Cross-Sectional Assessment Structure:** Grade-language blocks represent distinct grade cohorts assessed concurrently rather than longitudinal learner trajectories.
4. **Constructed School Denominator:** `n_test_takers` reflects the sum of three designated grade-language blocks rather than total school enrollment across all six blocks.

---

## 17. Revised Manuscript Roadmap
Full chapter-by-chapter revision deliverables have been generated under `manuscript/`:
- `manuscript/manuscript_crosswalk.csv`
- `manuscript/manuscript_revision_roadmap.md`
- `manuscript/chapter3_revision_recommendations.md`
- `manuscript/chapter4_revised_content.md`
- `manuscript/chapter5_revision_recommendations.md`

---

## 18. Outstanding Tasks & Final Scientific Decisions

### Direct Answers to the 11 Final Scientific Decision Questions
1. **Does the original $k=3$ model remain defensible?** Only as a *conditional, parsimonious descriptive summary* (`OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`), contingent on transparent disclosure of zero-treatment sensitivity.
2. **How much of the original result depends on zero-replacement assumptions?** Substantially at the boundary: changing zero replacement yields overall $\text{ARI} = 0.3999$ and shifts global centroids enough to alter zero-free school assignments ($\text{ARI} = 0.1564$).
3. **Does meaningful compositional structure persist without zero replacement?** Determined directly by `EXP03` (`zero_free_ari_comparisons.csv`, status: `VERIFIED`).
4. **Are the baseline comparisons methodologically fair?** Yes *only* when silhouette and WSS are interpreted strictly within native feature spaces and ARI is treated as partition agreement rather than accuracy.
5. **Is the selected number of clusters sufficiently supported?** $k=3$ is supported as a *parsimonious* choice via initialization and resampling stability, not as a uniquely optimal silhouette peak (since $k=3, 4, 5$ silhouettes lie within $0.004$).
6. **Is $n \ge 12$ still defensible?** Defensible as a transparent influence-vs-exclusion trade-off heuristic, provided sensitivity across $n \ge 20$ and the $434$ small schools ($n=12\text{–}19$) is explicitly reported.
7. **Do administrative divisions influence the clustering structure?** Determined directly by `EXP06` (`division_cluster_cross_tabs.csv` and `leave_one_division_out_results.csv`).
8. **Are geometric and weighted profiles consistent with the original arithmetic profiles?** Broad directional gradients align, but exact magnitudes diverge near boundary zeros (Cluster 1 AGL, Cluster 3 HE) and across unequal school sizes (`EXP07`).
9. **Which research questions are adequately answered?** See Section 15 (`synthesis/research_question_assessment.csv`) for exact per-RQ evidence verification counts.
10. **Which original claims need to be withdrawn or qualified?** Any implication that $k=3$ or $n \ge 12$ is uniquely optimal, that zero replacement affects only zero-containing schools, that grade-language blocks provide independent validation, or that tiny median-$0$ Wilcoxon shifts represent large educational differences.
11. **What is the strongest contribution the final study can legitimately make?** A methodologically transparent, reproducible compositional data analysis (CoDA) framework for Philippine school-level literacy diagnostics that demonstrates both the multi-band descriptive insights beyond AGL-only reporting and the critical impact of zero-replacement geometry on simplex clustering.
