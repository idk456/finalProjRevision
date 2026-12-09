# Experiment 09 — Zero-Free DMM Sensitivity Analysis and Assignment Stability

**Run Directory:** `outputs\crla_clustering_results\dirichlet_multinomial_mixture_zero_free\zero_free_sensitivity_20261209_131111`  
**Generated:** 2026-12-09 13:27:15  
**Outcome Classification:** **Outcome D — More components improve fit, but classification remains uncertain**

---

## 1. Research Question

This descriptive methodological sensitivity analysis investigates whether the latent proficiency distributions identified by a finite Dirichlet-Multinomial Mixture (DMM) model on the Philippine Department of Education's Comprehensive Rapid Literacy Assessment (CRLA) 2025–2026 dataset persist when schools containing zero counts in any of the five proficiency categories are excluded.

Three distinct sub-questions are evaluated without conflation:
1. **Existence:** Can a DMM model identify stable, distinguishable component distributions among the $N = 3,747$ zero-free schools?
2. **Persistence:** Do the resulting school assignments agree with those produced by the original full-cohort DMM model when evaluated on the exact same $N = 3,747$ zero-free schools?
3. **Interpretability:** Are the resulting component distributions sufficiently distinct and well-separated to justify describing them as discrete school proficiency profiles?

---

## 2. Cohort Construction

Starting from `data\CRLA_2025_2026.csv` ($N = 6,121$ schools), we applied the pre-established minimum denominator threshold $n_{\text{test\_takers}} \ge 12$, yielding $N = 5,841$ eligible schools. Schools were then partitioned into:
* **Zero-bearing cohort ($N = 2,094$, 35.85% of eligible):** Schools with $x_{ij} = 0$ in at least one proficiency band.
* **Zero-free cohort ($N = 3,747$, 64.15% of eligible):** Schools satisfying $x_{ij} > 0$ for all $j \in \{1, 2, 3, 4, 5\}$.

The resulting zero-free dataset was validated and saved to `data\CRLA_2025_2026_zero_free_n12.csv` without altering `data\CRLA_2025_2026.csv`.

---

## 3. Data Validation Results

All pre-modeling integrity checks passed:
* Unique `school_id` across all records and zero missing values in required columns.
* Nonnegative integer counts in all five proficiency bands summing exactly to `n_test_takers` for every school.
* Exact reproduction of verified cohort sizes and category-level zero diagnostics across the $N = 5,841$ eligible schools (2,789 zero cells out of 29,205 total cells, or 9.55%):

| category_label                                |   school_count |   percentage_of_eligible |   zero_cell_count |   zero_cell_percentage | matches_verified   |
|:----------------------------------------------|---------------:|-------------------------:|------------------:|-----------------------:|:-------------------|
| Entire dataset                                |           6121 |                 104.794  |              3380 |                11.0439 | True               |
| Eligible schools (n >= 12)                    |           5841 |                 100      |              2789 |                 9.5497 | True               |
| Eligible schools with >= 1 zero count         |           2094 |                  35.85   |              2789 |                26.638  | True               |
| Eligible zero-free schools (all 5 counts > 0) |           3747 |                  64.15   |                 0 |                 0      | True               |
| Low Emerging                                  |            122 |                   2.0887 |               122 |                 2.0887 | True               |
| High Emerging                                 |           1274 |                  21.8113 |              1274 |                21.8113 | True               |
| Developing                                    |            479 |                   8.2007 |               479 |                 8.2007 | True               |
| Transitioning                                 |             92 |                   1.5751 |                92 |                 1.5751 | True               |
| At Grade Level                                |            822 |                  14.0729 |               822 |                14.0729 | True               |

---

## 4. DMM Methodology & Implementation Disclosures

Each school's unmodified integer count vector $\mathbf{x}_i = (x_{i1}, \dots, x_{i5})$ with total $n_i = \sum_{j=1}^5 x_{ij}$ is modeled directly using a $G$-component finite mixture of Dirichlet-Multinomial distributions:

$$P(\mathbf{x}_i \mid n_i, \Theta) = \sum_{g=1}^G \pi_g \frac{n_i!}{\prod_{j=1}^5 x_{ij}!} \frac{\Gamma(\alpha_{g0})}{\Gamma(\alpha_{g0} + n_i)} \prod_{j=1}^5 \frac{\Gamma(\alpha_{gj} + x_{ij})}{\Gamma(\alpha_{gj})}, \quad \alpha_{g0} = \sum_{j=1}^5 \alpha_{gj}$$

* **Direct Count Modeling:** No CLR transformation, Hellinger transformation, pseudocount replacement, or Bayesian zero replacement was applied. Zero-bearing schools are excluded strictly as a methodological sensitivity test.
* **Numerical Implementation:** Log-likelihoods use `scipy.special.gammaln` with precomputed multinomial constants and `scipy.special.logsumexp` in the E-step. The M-step maximizes the expected complete-data log-likelihood via Minka's Minorize-Maximize (MM) digamma fixed-point iterations (with L-BFGS-B fallback in log-concentration space).
* **Hyperparameters:** $G \in \{1, 2, 3, 4, 5\}$, 30 deterministic initializations per $G$, 5-fold cross-validation with 10 initializations per fold, maximum 350 EM iterations, tolerance `1e-06`, seed `42`.
* **Implementation Equivalence Disclosure:** Because the source code of `01_dirichlet_multinomial_mixture.py` was not inspected, exact software-level equivalence cannot be claimed for internal optimizer mechanics (Minka MM updates vs. alternative numerical optimizers), initialization heuristics, or CV fold stratification. All statistical equations and hyperparameters match the documented specification.

---

## 5. Model-Selection Findings

Model selection across $G \in \{1, 2, 3, 4, 5\}$ on the $N = 3,747$ zero-free schools yielded:
* **Best BIC (lower is better):** $G = 5$
* **Best ICL (lower is better):** $G = 1$
* **Best 5-Fold Cross-Validation Held-Out Log-Likelihood:** $G = 5$
* **Selected Zero-Free Model ($G^*$):** $G^* = 1$ (Best BIC at G=5, best ICL at G=1, best 5-fold CV at G=5. ICL selects G=1 (mean max posterior=1.0000, mean pairwise init ARI=1.0000).)

|   G |   n_params |   log_likelihood |    bic |    icl |   mean_heldout_ll |   mean_max_posterior |   mean_entropy |   mean_pairwise_ari |   convergence_rate |
|----:|-----------:|-----------------:|-------:|-------:|------------------:|---------------------:|---------------:|--------------------:|-------------------:|
|   1 |          5 |         -52265.8 | 104573 | 104573 |          -10454.6 |             1        |       0        |            1        |             1      |
|   2 |         11 |         -52137.3 | 104365 | 108133 |          -10430.4 |             0.751111 |       0.502741 |            0.976011 |             0.1667 |
|   3 |         17 |         -52073.3 | 104286 | 109242 |          -10421.7 |             0.711475 |       0.661314 |            0.871294 |             0      |
|   4 |         23 |         -52023.5 | 104236 | 110489 |          -10412.6 |             0.644936 |       0.834385 |            0.603896 |             0      |
|   5 |         29 |         -51991.6 | 104222 | 111040 |          -10406.7 |             0.632411 |       0.909811 |            0.621422 |             0      |

---

## 6. Initialization and Convergence Diagnostics

Across 30 full-data initializations per $G$:
* Convergence rates and pairwise Adjusted Rand Index (ARI) across repeated initializations are recorded in `initialization_stability.csv`.
* For $G = 3$ (the pre-specified reference partition), mean pairwise initialization ARI is **0.8713** with convergence rate **0.0%**.
* For $G^* = 1$, mean pairwise initialization ARI is **1.0000** with convergence rate **100.0%**.

---

## 7. Posterior Certainty

* At $G = 3$, the mean maximum posterior assignment probability is **0.7115** and mean per-school assignment entropy is **0.6613** nats (where $\ln(3) \approx 1.0986$ nats represents uniform uncertainty).
* At $G^* = 1$, the mean maximum posterior assignment probability is **1.0000** and mean assignment entropy is **0.0000** nats.

---

## 8. Component Profiles

Component expected proficiency proportions ($\mu_{gj} = \alpha_{gj} / \alpha_{g0}$), total concentration parameters ($\alpha_{g0}$), mixing weights ($\pi_g$), and hard-assigned school counts are exported in `component_profiles.csv` and visualized in `plots/component_profiles.png`. Component labels (`C1`, `C2`, ...) are ordered by descending mixing proportion $\pi_g$ and are not assigned normative educational labels unless empirically warranted by distinct profile separation.

---

## 9. ARI, NMI, and Component Profile Comparisons

### Comparison A — Primary Pre-Specified Reference ($G = 3$ on $N = 3,747$ Matched Zero-Free Schools)
* **Adjusted Rand Index (ARI):** **0.0087**
* **Normalized Mutual Information (NMI):** **0.0842**
* **Original $G=3$ sizes (restricted to zero-free cohort):** `{'C1': 146, 'C2': 3462, 'C3': 139}`
* **Zero-Free Refit $G=3$ sizes:** `{'C1': 2079, 'C2': 1148, 'C3': 520}`

*(Note: ARI is permutation-invariant and measures partition agreement on the matched zero-free schools; it does not establish educational validity or causal structure.)*

### Comparison B — Selected Zero-Free Model ($G^* = 1$) vs. Original Reference ($G = 3$)
* **ARI ($G^* = 1$ vs. Original $G = 3$):** **0.0000**
* **NMI ($G^* = 1$ vs. Original $G = 3$):** **0.0000**

### Comparison C — Hungarian Alignment of $G = 3$ Component Distributions
Optimal 1-to-1 component matching via the Hungarian algorithm on Jensen-Shannon distance (mean aligned JSD = **0.1239**):

| Original_G3   | ZeroFree_G3   |      JSD |   L1_Dist |   Max_Diff | Assessment                           | Orig_Profile (LE/HE/Dev/Tr/AGL)   | ZF_Profile (LE/HE/Dev/Tr/AGL)   |
|:--------------|:--------------|---------:|----------:|-----------:|:-------------------------------------|:----------------------------------|:--------------------------------|
| C1            | C2            | 0.132398 |  0.300188 |   0.109665 | Substantially different distribution | 0.505/0.138/0.149/0.177/0.032     | 0.395/0.111/0.136/0.258/0.101   |
| C2            | C3            | 0.108331 |  0.242126 |   0.075574 | Moderately shifted distribution      | 0.293/0.112/0.132/0.309/0.154     | 0.240/0.187/0.177/0.303/0.092   |
| C3            | C1            | 0.131012 |  0.259413 |   0.129707 | Substantially different distribution | 0.220/0.041/0.086/0.325/0.327     | 0.245/0.101/0.130/0.328/0.198   |

---

## 10. Population Selection Effects

Excluding $N = 2,094$ zero-bearing schools (35.85% of eligible schools) induces substantial sample selection:
* **School Size (`n_test_takers`):** Zero-free schools have substantially larger test-taker denominators (median = **89.0**, mean = **144.1**) than zero-bearing schools (median = **37.0**, mean = **50.4**; Mann-Whitney $U = 6214611.5$, $p = 6.435e-301$). Smaller schools have higher binomial sampling probability of hitting zero counts in low-prevalence proficiency bands.
* **Regional Composition:** Zero-free vs. zero-bearing representation differs significantly across regions ($\chi^2 = 371.86$, $\text{dof} = 4$, $p = 3.341e-79$).
* **Proficiency Composition:** Aggregate pooled shares differ between zero-free (`{'Low Emerging': 0.297167, 'High Emerging': 0.1094, 'Developing': 0.130423, 'Transitioning': 0.30545, 'At Grade Level': 0.15756}`) and zero-bearing (`{'Low Emerging': 0.336607, 'High Emerging': 0.056646, 'Developing': 0.125352, 'Transitioning': 0.328132, 'At Grade Level': 0.153263}`) schools (see `population_selection_comparison.csv`).

**Generalizability Restriction:** Findings from this zero-free DMM analysis apply strictly to the $N = 3,747$ zero-free subset and **must not** be generalized automatically to all $N = 5,841$ eligible CRLA schools.

---

## 11. Limitations

1. **Selection Bias on School Size:** Conditioning on $x_{ij} > 0$ for all five categories systematically filters out smaller schools where rare categories (such as *Transitioning* or *Low Emerging*) naturally observe zero counts due to small $n_i$.
2. **Descriptive Scope:** This experiment assesses statistical partition sensitivity and cannot identify causal drivers of literacy outcomes.
3. **Unverified Original Code Internals:** Minor numerical differences from `01_dirichlet_multinomial_mixture.py` may arise from optimizer step rules or random initialization details, though all models use identical likelihood equations and hyperparameters.

---

## 12. Overall Interpretation

**Classification:** **Outcome D — More components improve fit, but classification remains uncertain**

BIC favors G=5, whereas ICL favors G=1 due to substantial assignment entropy (at G=5, mean max posterior=0.6324, mean pairwise init ARI=0.6214). Additional components improve statistical likelihood fit without providing well-separated, high-certainty discrete school typologies.
