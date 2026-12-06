# Chapter 3 Revision Recommendations (Methodology)

## 3.3.1 Inclusion Rule and Zero Handling
- State explicitly that the cost function $C(n) = 0.5\,I_{\text{norm}}(n) + 0.5\,E_{\text{norm}}(n)$ with $I(n) = 1/n$ and $E(n) = N_{\text{excluded}}(n)/6,121$ is a **prior trade-off heuristic** balancing small-denominator variance against sample retention, not an empirical stability optimum.
- Specify the exact school-wide aggregation identity:
  $$n_{\text{test\_takers}} = n_{\text{G1\_MT}} + n_{\text{G2\_FIL}} + n_{\text{G3\_ENG}}$$
- Document the Bayesian-multiplicative GBM zero-replacement parameters (`frac=0.65`, `adjust=True`, leave-one-school-out pooled reference prior) and the sensitivity protocols evaluating alternative cap fractions, prior strengths, fixed pseudocounts, and the strictly positive zero-free stratum ($n = 3,747$).

## 3.5 Evaluation and Validation
- Clarify that Within-Cluster Sum of Squares (WSS) is evaluated strictly within each representation's native geometry and is **never compared directly across different dimensionalities or metric tensors** (1D AGL vs. 1D ILR vs. 5D raw proportions vs. 5D CLR).
- Define Adjusted Rand Index (ARI) strictly as **partition agreement** on identical school sets, not classification accuracy.

## 3.6 Post-Clustering Characterization
- Distinguish the three compositional summary estimands:
  1. **Unweighted Arithmetic School Mean:** Equal weight per school organizational unit.
  2. **Geometric Compositional Center:** Inverse CLR of cluster-mean CLR coordinates (native K-Means centroid).
  3. **Test-Taker-Weighted Composition:** Pooled count ratio across the constructed school-level assessment population (not a national learner census).
- Classify `G1_MT`, `G2_FIL`, and `G3_ENG` as **directly overlapping characterization blocks**, and `G2_MT`, `G3_MT`, and `G3_FIL` as **non-overlapping supplemental cross-sectional cohorts** (not statistically independent validation data).
- Specify matched-pairs rank-biserial correlation ($r_{rb}$) and Hodges-Lehmann pseudomedians alongside Holm-adjusted $p$-values for the 20 Wilcoxon signed-rank tests.
