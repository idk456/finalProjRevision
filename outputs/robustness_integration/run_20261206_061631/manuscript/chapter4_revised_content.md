# Chapter 4 Revised Content & Audit Integration Guide

**Evidence Audit Status:** `OUTCOME C — ZERO-TREATMENT-DOMINATED STRUCTURE`

## 4.2 Finding Optimal N (Revised Framing)
- Retain the transparent derivation of $n \ge 12$ ($5,841$ retained schools, $95.43\%$; $280$ excluded), while noting that the $n \ge 12$ vs. $n \ge 20$ comparison ($\text{ARI} = 0.9925$) evaluates agreement solely on the $5,407$ shared schools and does not directly verify assignment stability for the $434$ small schools with $n \in [12, 19]$. Integrate `threshold_cluster_sensitivity.csv` from Experiment 6.

## 4.3 Treatment of Zero Values (Revised Framing)
- Report the exact zero diagnostics among the $5,841$ retained schools: $2,094$ zero-containing schools, $3,747$ zero-free schools, and $2,789$ zero components ($2,731$ reaching the replacement cap, $97.92\%$).
- Explicitly interpret the zero-replacement sensitivity divergence (overall $\text{ARI} = 0.3999$; zero-containing $\text{ARI} = 0.8182$; zero-free $\text{ARI} = 0.1564$): altering replacement values shifts global K-Means centroids in CLR space, reclassifying schools that contained no zeros. Integrate `EXP02` and `EXP03` tables before claiming compositional invariance.

## 4.4 Clustering Model Evaluation and Final Model Selection (Revised Framing)
- Present $k = 3$ ($\text{silhouette} = 0.40067$), $k = 4$ ($0.40460$), and $k = 5$ ($0.40351$) as a near-flat silhouette plateau. Justify $k = 3$ based on superior initialization stability ($\text{ARI} = 0.99766$ vs. $0.69090$ at $k=4$), resampling stability ($0.97835$), and Ward agreement ($0.76827$), rather than dismissing $k=4$ or $k=5$ purely due to small cluster proportions ($4.52\%$ and $4.25\%$).

## 4.5 Characterization (Revised Framing)
- **4.5.1 School-Wide Profiles:** Report arithmetic means, geometric CLR centers, and test-taker-weighted compositions from `EXP07` (`profile_comparison.csv`).
- **4.5.2 Grade-Language Characterization & Wilcoxon Effect Sizes:** Explicitly group `G1_MT`, `G2_FIL`, and `G3_ENG` as overlapping inputs and `G2_MT`, `G3_MT`, and `G3_FIL` as non-overlapping supplemental cohorts. Interpret all 20 Wilcoxon tests using rank-biserial $r_{rb}$, median/IQR shifts, and percentage of zero differences so statistically significant but practically negligible differences (e.g., median $= 0.00\text{ pp}$) are accurately contextualized.
