# Methodological Documentation: Zero-Preserving Hellinger K-Means for DepEd CRLA 2025–2026 Data

## 1. Why the Pipeline Uses Hellinger Transformation
The DepEd CRLA 2025–2026 school-level dataset comprises 6,121 schools across five selected Philippine regions (CAR, Region I, Region III, Region VIII, Region IX), of which 5,841 meet the primary inclusion criterion ($n_{\text{test takers}} \ge 12$). Among these 5,841 schools, 2,094 (35.85%) contain at least one observed zero count across the five proficiency bands (Low Emerging, High Emerging, Developing, Transitioning, At Grade Level), totaling 2,789 zero components.

In the prior Bayesian-multiplicative Geometric Bayesian-Multiplicative (GBM) + Centered Log-Ratio (CLR) pipeline, 97.92% of zero replacements hit the column-minimum cap, and clustering assignments varied substantially with the zero-replacement hyperparameter choice (`OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`). Hellinger-transformed K-Means directly addresses this bottleneck by operating in a well-defined Euclidean geometry on the positive orthant of the unit hypersphere without replacing observed zeros.

## 2. Mathematical Relationship Between Square-Root Proportions and Hellinger Distance
For school $i$ with integer count vector $\mathbf{x}_i = (x_{i1}, \dots, x_{i5})$ and total $n_i = \sum_{j=1}^5 x_{ij} \ge 12$, the observed proficiency proportion vector is:
$$p_{ij} = \frac{x_{ij}}{n_i}, \qquad \sum_{j=1}^5 p_{ij} = 1, \quad p_{ij} \ge 0.$$

Applying the elementwise square-root transformation yields the Hellinger coordinate vector $\mathbf{h}_i = (h_{i1}, \dots, h_{i5})$ where $h_{ij} = \sqrt{p_{ij}}$ and $\|\mathbf{h}_i\|_2 = 1$. The Euclidean distance between two transformed schools $\mathbf{h}_i$ and $\mathbf{h}_l$ is:
$$\|\mathbf{h}_i - \mathbf{h}_l\|_2 = \sqrt{\sum_{j=1}^5 (\sqrt{p_{ij}} - \sqrt{p_{lj}})^2} = \sqrt{2} \, d_H(\mathbf{p}_i, \mathbf{p}_l),$$
where $d_H(\mathbf{p}_i, \mathbf{p}_l) = \frac{1}{\sqrt{2}} \sqrt{\sum_{j=1}^5 (\sqrt{p_{ij}} - \sqrt{p_{lj}})^2} \in [0, 1]$ is the Hellinger distance. Because $\sqrt{2}$ is a strictly positive constant scalar, minimizing Euclidean within-cluster sum of squares (WSS) on $H = \sqrt{P}$ is mathematically identical to minimizing squared Hellinger distance WSS, and all relative pairwise distances and silhouette coefficients are invariant to this constant factor.

## 3. Why Zero Replacement Is Unnecessary
Unlike log-ratio transformations ($\log p_{ij}$), which diverge to $-\infty$ when $p_{ij} = 0$, the square-root function $\sqrt{0} = 0$ is continuous, finite, and well-behaved on the boundary of the simplex. Observed zeros remain exact zeros in $H$ without requiring GBM imputation, additive pseudocounts, multiplicative smoothing, or arbitrary $\epsilon$ offsets.

## 4. Contrast with CLR / Aitchison Geometry
- **Geometry:** CLR maps the open simplex $\Delta^5$ onto a 4-dimensional hyperplane in $\mathbb{R}^5$ defined by $\sum_{j=1}^5 z_{ij} = 0$ (Aitchison geometry), which requires strictly positive components ($p_{ij} > 0$). Hellinger transformation maps the closed simplex $\overline{\Delta}^5$ onto the non-negative orthant of the unit sphere $S^4_+ = \{\mathbf{h} \in \mathbb{R}^5_{\ge 0} : \sum_{j=1}^5 h_{ij}^2 = 1\}$.
- **Incomparability of WSS:** Because CLR distances and Hellinger distances measure fundamentally different metrics on different manifolds, WSS values from Hellinger K-Means must never be numerically compared against historical CLR WSS values.

## 5. Applying Euclidean K-Means to Square-Root Proportions
Ordinary Lloyd K-Means (`init="k-means++"`, `n_init=50`, `max_iter=500`, `random_state=42`) partitions $H$ by minimizing $\sum_{c=1}^k \sum_{i \in C_c} \|\mathbf{h}_i - \boldsymbol{\mu}_c\|_2^2$. Note that arithmetic centroids $\boldsymbol{\mu}_c = \frac{1}{|C_c|} \sum_{i \in C_c} \mathbf{h}_i$ reside in Hellinger coordinate space (with $\|\boldsymbol{\mu}_c\|_2 \le 1$) and are never interpreted or squared as school-level percentage profiles.

## 6. Candidate $k$ Selection Strategy ($k = 2\dots8$)
Candidate partitions across $k \in \{2, 3, 4, 5, 6, 7, 8\}$ are evaluated jointly using:
1. Within-Cluster Sum of Squares (WSS) in Hellinger space (alongside the $k=1$ total sum of squares baseline).
2. Exact full-sample Euclidean silhouette score in Hellinger space ($n = 5,841$).
3. Calinski-Harabasz and Davies-Bouldin indices in Hellinger space.
4. Cluster size balance (smallest and largest cluster counts and percentages) and convergence diagnostics.

No value of $k$ (including the historical $k=3$) is pre-selected automatically.

## 7. Stability Evaluation
- **Repeated Initialization Stability:** K-Means is refit across 30 independent random seeds (each using `n_init=50`), comparing each resulting partition against the primary `seed=42` partition via Adjusted Rand Index (ARI) and tracking how often the reference inertia is achieved.
- **Subsampling Stability:** Across 30 repetitions, 80% of schools are drawn without replacement, K-Means is refit from scratch, and ARI is calculated against the full-sample reference partition restricted to the exact same `school_id`s.

## 8. Zero-Pattern and School-Size Confounding Diagnostics
To verify that Hellinger clusters capture substantive proficiency patterns rather than merely partitioning schools by zero indicators or small-sample noise:
- Cluster-by-zero-status contingency tables, per-band zero rates, exact 5-character bitmasks (`LE, HE, D, T, AGL`), and Cramér's $V$ statistics are computed for every $k$.
- School-size distributions across categories (`<12`, `12-19`, `20-49`, `50-99`, `100+`), Cramér's $V$ against size categories, and within-size-stratum cluster-vs-zero Cramér's $V$ are evaluated.
- Supplementary analyses independently cluster the 3,747 zero-free schools and test sensitivity at the stricter $n \ge 20$ threshold (5,407 schools).

## 9. Cluster Profiling and Medoids
Descriptive cluster profiles (`cluster_profiles_arithmetic.csv`, `cluster_profiles_median.csv`, `cluster_profile_dispersion.csv`) are computed strictly on the **original untransformed proficiency percentages** ($100 \times p_{ij}$), treating each school with equal weight. Representative schools (`cluster_medoids.csv`) are identified as the observed schools within each cluster that minimize mean Hellinger distance to all other members of that cluster.

## 10. Limitations and Explicit Interpretive Cautions
1. **Unequal School Denominators:** School-level proportions weight a 12-learner school equally with a 500-learner school; small denominators exhibit higher discrete binomial/multinomial sampling granularity.
2. **Sampling vs. Structural Zeros:** Preserving an observed zero in Hellinger space prevents artificial imputation bias, but does not establish whether a zero count reflects structural absence or small-sample fluctuation.
3. **Sample-Size Uncertainty Remains:** Hellinger transformation does not stabilize variance across heterogeneous test-taker counts.
4. **Separation $\neq$ Educational Quality:** Geometric cluster separation or high silhouette values do not measure instructional effectiveness or school quality.
5. **Partitioning Behavior of K-Means:** K-Means always produces $k$ clusters even when the underlying distribution is continuous without discrete natural boundaries.
6. **Exploratory Typology Only:** Cluster assignments are exploratory descriptive summaries and must not be treated as official DepEd school classifications or performance rankings.

---
*Dataset SHA-256:* `4a13a1caab0afbbc92f06ca92b2137369f40d2582bc78dfbe0c8455840867840`
