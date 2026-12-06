# Experiment 6 - School size, sample threshold and division-level sensitivity

Run: `python run_experiment_06.py` (add `--quick` for a smoke test, `--force` to overwrite this experiment's own outputs).
Imports the project's own GBM / closure / CLR code from `scripts/crla_clustering_revised_v2.py`; nothing in the repository
outside this directory is modified, and nothing is committed.

## Three kinds of sensitivity (kept separate throughout)
| Kind | What changes | Where |
|---|---|---|
| Sample selection | which schools are eligible | E (`fixed_prior` columns), G (`ari_fixed_prior_*`) |
| Zero-prior | the pooled leave-one-school-out GBM prior is rebuilt from a different reference | E and G (`rebuilt` minus `fixed`) |
| Clustering | K-Means refit | all refits |

Experiment D is **sensitivity to cost weights only**, not clustering stability. n = 12 is a marginal-efficiency
heuristic, not a demonstrated stability threshold.

## Definitions
* Zero = any of the five school-wide band counts equals 0. Zero patterns are written e.g. `HE+AGL`.
* Size categories: <12, 12-19, 20-49, 50-99, 100+ (integer `n_test_takers`).
* Original cluster labels are read from the saved assignment file and matched on `school_id`; the script reproduces the
  primary model and checks it agrees exactly.
* `size_zero_summary.csv` includes a homogeneous-multinomial benchmark (`null_expected_pct_any_zero...`): the any-zero rate
  expected if every school drew learners from the pooled band shares. Zeros fall mechanically with n, so a size gradient alone
  is not evidence of reporting problems.
* Denominators are stated in each file (`denominator*` columns). Percent-of-original uses 6,121.
* Sparse tables: Cramer's V is reported with a bias-corrected version; `asymptotic_ok_cochran` flags whether the chi-square
  approximation is suitable, and `p_monte_carlo` is a permutation p-value that does not rely on it.
* Leave-one-division-out: the omitted division is not predicted. `ari_rebuilt_prior_*` rebuilds the prior from remaining
  schools; `ari_fixed_prior_*` refits on the original matrix. Random same-size removals and a seed-noise floor give scale.

## Files
CSV (required): `school_size_summary.csv`, `size_cluster_cross_tabs.csv`, `size_zero_summary.csv`, `school_size_zero_patterns.csv`, `small_school_12_19_summary.csv`, `threshold_cost_sensitivity.csv`, `threshold_cluster_sensitivity.csv`, `division_cluster_cross_tabs.csv`, `division_zero_summary.csv`, `division_zero_pattern_summary.csv`, `leave_one_division_out_results.csv`, `division_stability_summary.csv`.
Extra: `size_zero_logistic.csv`, `size_association_stats.csv`, `division_association_stats.csv`, `threshold_cost_curves.csv`,
`threshold_cost_alpha_sweep.csv`, `threshold_prior_documentation.csv`, `threshold_assignment_crosstabs.csv`,
`threshold_pairwise_ari.csv`, `validation_checks.csv`. Figures in `figures/` (fig1-fig9). `experiment_manifest.json` records
data hash, commit, git status before/after, settings and validation.
`final_report.md` is generated from the results; review its interpretive sentences before citing.
