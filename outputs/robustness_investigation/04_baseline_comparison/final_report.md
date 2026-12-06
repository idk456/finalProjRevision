# Final Report — Experiment 4: Fair Baseline Comparisons

Generated (UTC): 2026-12-06T04:43:32.320632+00:00
Eligible population: **n = 5,841 schools** (`n_test_takers >= 12`, out of 6,121 total schools in `data/CRLA_2025_2026.csv`).
All clustering models used identical K-Means settings (`init="k-means++"`, `n_init=20`, `max_iter=300`, `random_state=42`, `algorithm="lloyd"`) or deterministic Ward linkage on the exact same ID-aligned `school_id` index.
Validation checks passed: **48 / 48**.

---

## 1. Reference Reproduction Check

- Saved primary labels (`run_20261205_185110/final/cluster_assignments.csv`) vs. reproduced 5-D GBM-CLR K-Means ($k = 3$): **ARI = 1.000000**, exact presentation-label match = `True`.
- Cluster sizes verified: **C1 = 991 (16.97%)**, **C2 = 3,580 (61.29%)**, **C3 = 1,270 (21.74%)**.

---

## 2. Consolidated Model Metrics at k = 3

> **Important:** `native_silhouette` and `native_wss` are computed in each model's own native feature space and are **not directly comparable across spaces**. `common_clr_silhouette` evaluates every partition inside the shared 5-D GBM-CLR reference space.

```text
                    model  feature_dimensionality  native_silhouette   native_wss  native_calinski_harabasz  native_davies_bouldin  common_clr_silhouette  ari_vs_primary_k3  matched_agreement_vs_primary_k3  cluster_sizes  smallest_cluster_pct
          AGL-only KMeans                       1           0.579155    18.315850              12476.994098               0.562619               0.087818           0.070585                         0.505564  2998|2213|630             10.785824
     Raw five-band KMeans                       5           0.231216   289.851460               1956.076239               1.437287               0.048029           0.019685                         0.445472 2148|2298|1395             23.882897
    1D ILR balance KMeans                       1           0.556314  2394.120400              17058.386826               0.537043               0.212667           0.400775                         0.756891  912|2777|2152             15.613765
Primary 5D GBM-CLR KMeans                       5           0.400673 20323.702484               3096.817664               1.029574               0.400673           1.000000                         1.000000  991|3580|1270             16.966273
          Ward 5D GBM-CLR                       5           0.405736 21539.782257               2757.180332               0.994079               0.405736           0.768265                         0.926211  815|4007|1019             13.953090
```

Full results across $k \in \{2, 3, 4, 5\}$ are recorded in `consolidated_metrics.csv` and per-model CSV files.

---

## 3. Pairwise ARI Matrix at k = 3

```text
                           AGL-only KMeans  Raw five-band KMeans  1D ILR balance KMeans  Primary 5D GBM-CLR KMeans  Ward 5D GBM-CLR
AGL-only KMeans                     1.0000                0.1956                 0.2529                     0.0706           0.0381
Raw five-band KMeans                0.1956                1.0000                 0.1604                     0.0197           0.0087
1D ILR balance KMeans               0.2529                0.1604                 1.0000                     0.4008           0.3422
Primary 5D GBM-CLR KMeans           0.0706                0.0197                 0.4008                     1.0000           0.7683
Ward 5D GBM-CLR                     0.0381                0.0087                 0.3422                     0.7683           1.0000
```

---

## 4. Answers to Scientific Questions

### Q1. How different are the AGL-only and five-band partitions?
They are **substantially different**. At $k = 3$, AGL-only K-Means shares an ARI of only **0.0706** with the primary 5-D GBM-CLR K-Means partition (optimal matched agreement = **50.56%**). Across all $k \in \{2,3,4,5\}$, ARI vs. the primary $k=3$ partition remains low (`0.0293` to `0.1172`). AGL-only achieves a high 1-D native silhouette (**0.5792**), which simply reflects clean 1-D interval slicing along a single scalar variable, whereas in the 5-D CLR space its silhouette is **0.0878** (compared with **0.4007** for the primary 5-D CLR partition).

### Q2. Does raw five-band K-Means produce a materially different partition from CLR K-Means?
**Yes.** Raw five-band Euclidean K-Means ($k = 3$) yields an ARI of **0.0197** against the primary 5-D GBM-CLR K-Means partition (matched agreement = **44.55%**; cluster sizes `2148|2298|1395`). In fact, raw five-band K-Means aligns much more closely with AGL-only K-Means (ARI = **0.1956**) than with CLR K-Means, because raw Euclidean distances are dominated by high-variance, high-magnitude proportions (`LE`, `T`, `AGL`) and treat small near-zero differences (e.g., `0%` vs `0.5%` in `HE` or `AGL`) as negligible rather than relative ratio contrasts.

### Q3. Does the one-dimensional ILR balance recover distinctions similar to the five-dimensional CLR model?
**Partially, but only to a moderate degree—and substantially less than full 5-D CLR.** At $k = 3$, 1-D ILR balance K-Means ($b_{\mathrm{AGL}}$) produces an ARI of **0.4008** against the primary 5-D CLR K-Means partition (matched agreement = **75.69%**; common 5-D CLR silhouette = **0.2127**). Why? Notice that $b_{\mathrm{AGL}}$ is sensitive to `AGL = 0` (which pushes $b_{\mathrm{AGL}}$ strongly negative, similar to C1), so it separates the `AGL`-poor tail much better than AGL-only (ARI between AGL-only and 1-D ILR is only **0.2529**). However, because $b_{\mathrm{AGL}}$ collapses `LE`, `HE`, `D`, and `T` into a single geometric mean in the denominator, it cannot distinguish schools that have high `AGL` *with* substantial `HE` (C2) from schools that have high `AGL` *with near-zero `HE`* (C3). Furthermore, because $b_{\mathrm{AGL}}$ relies on GBM-adjusted positive compositions (`frac=0.65`, `adjust=True`), it is not independent of the primary zero-replacement procedure.

### Q4. Can schools with similar AGL percentages have different distributions across the other four bands?
**Yes—substantially.** Within the same narrow AGL strata or within the same AGL-only cluster, schools separate into distinct primary CLR profiles based on the remaining four bands (`LE`, `HE`, `D`, `T`):
- Among schools in the **(10%, 20%] AGL** stratum (`similar_agl_strata_by_primary_cluster.csv`):
  - Primary Cluster 2 (n=1321, 78.2% of stratum): mean LE=28.50%, HE=12.27%, D=13.58%, T=31.04%, AGL=14.61%
  - Primary Cluster 3 (n=368, 21.8% of stratum): mean LE=33.02%, HE=0.23%, D=12.61%, T=38.76%, AGL=15.38%
- Within **AGL-only Cluster 2** (intermediate AGL; `agl_k3_split_by_primary_cluster.csv`):
  - Primary C2 (n=1626, 73.5% of AGL-only C2): mean LE=26.48%, HE=11.62%, D=12.59%, T=29.90%, AGL=19.42%
  - Primary C3 (n=587, 26.5% of AGL-only C2): mean LE=29.89%, HE=0.26%, D=11.53%, T=37.77%, AGL=20.55%
  Notice that in AGL-only Cluster 2, Primary C2 (`HE = 11.62%`, `T = 29.90%`) and Primary C3 (`HE = 0.26%`, `T = 37.77%`) have very close `AGL` means (`19.42%` vs `20.55%`), yet sharply different `HE` and `T` compositions.

### Q5. What additional descriptive distinctions does five-band clustering represent?
Compared with 1-D `AGL` and 1-D ILR balance, 5-D CLR clustering preserves the multivariate relative ratios among the four non-AGL bands. Specifically:
1. It separates **C1** (`AGL` mean `0.28%`, 82.64% with `AGL = 0`, elevated `LE` `41.46%`) from **C2** (`AGL` `15.36%`, mixed across all five bands, 94.50% zero-free) and **C3** (`AGL` `22.85%`, `T` `36.55%`, `HE` `0.21%`, 84.49% with `HE = 0`).
2. Ward hierarchical clustering on the exact same 5-D CLR coordinates achieves an ARI of **0.7683** (matched agreement **92.62%**, common CLR silhouette **0.4057**) against primary K-Means at $k = 3$—far higher than AGL-only (`0.0706`), raw 5-band (`0.0197`), or 1-D ILR (`0.4008`). This indicates that the distinction between the primary partition and the baselines is driven primarily by the **5-D GBM-adjusted CLR geometry** rather than K-Means specifically.

### Q6. What cannot be established without external ground-truth school-profile labels?
Without external validation data (e.g., independent reading assessments, longitudinal CRLA outcomes, or validated school-level contextual indicators):
- We **cannot** establish which geometry (5-D CLR, 5-D raw Euclidean, 1-D ILR, or 1-D AGL) is educationally "correct" or most predictive.
- Higher common-space silhouette in CLR space only reflects geometric cohesion under the CLR metric itself—not external validity.
- We **cannot** determine whether `HE = 0` or `AGL = 0` cells driving CLR separation reflect structural educational differences or cohort-size sampling zeros.
- Therefore, no baseline comparison here justifies using these clusters to rank schools or target interventions.
