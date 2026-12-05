"""CRLA 2025-2026 data validation.

Checks
------
1. Completeness, numeric validity, identifiers, and duplicate records.
2. Internal proficiency-band totals for all six grade-language groups.
3. School-wide aggregation using G1 Mother Tongue + G2 Filipino + G3 English.
4. School-wide percentage sums and agreement with count-derived proportions.
5. Zero-component prevalence for subsequent compositional-data preparation.
6. Cross-language total and proficiency-share comparisons.

Usage
-----
python crla_data_validation_revised.py [path/to/CRLA_2025_2026.csv]

Optional output directory
------------------------
python crla_data_validation_revised.py path/to/data.csv --out-dir validation_results

Notes
-----
The selected school-wide aggregation was observed to reconcile exactly in the
supplied extract. Confirm this reporting convention against the dataset
codebook/documentation before treating it as an official definition.

Cross-language differences and non-selected assessment-group totals greater
than n_test_takers are reported as review diagnostics, not automatically as
confirmed data errors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ============================================================================
# CONFIGURATION
# ============================================================================

BANDS = [
    "low_emerging",
    "high_emerging",
    "developing",
    "transitioning",
    "at_grade_level",
]

GROUPS = {
    "g1_mt": "Grade 1 Mother Tongue",
    "g2_mt": "Grade 2 Mother Tongue",
    "g2_fil": "Grade 2 Filipino",
    "g3_mt": "Grade 3 Mother Tongue",
    "g3_fil": "Grade 3 Filipino",
    "g3_eng": "Grade 3 English",
}

# This is the grade-specific combination that reconciled with the supplied
# school-wide totals and band counts for all 6,121 schools in the audited file.
# Verify the definition against the official data dictionary when available.
SCHOOLWIDE_COMPOSITION = ["g1_mt", "g2_fil", "g3_eng"]

SCHOOL_TOTALS = [f"school_{band}_total" for band in BANDS]
SCHOOL_PCTS = [f"school_{band}_percent" for band in BANDS]
ID_COLS = ["school_id", "region", "division", "language"]

# The supplied CSV stores school-wide percentages as proportions from 0 to 1.
# Keep this explicit rather than relying on a heuristic that could misclassify
# an all-zero or otherwise unusual file.
PERCENT_SCALE = 1.0
PERCENT_TOLERANCE = 1e-6


# ============================================================================
# ARGUMENTS AND INPUT
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CRLA 2025-2026 data.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="../data/CRLA_2025_2026.csv",
        help="Path to the CRLA CSV (default: ../data/CRLA_2025_2026.csv).",
    )
    parser.add_argument(
        "--out-dir",
        default="validation_results",
        help="Directory for generated CSV reports (default: validation_results).",
    )
    return parser.parse_args()


ARGS = parse_args()
DATA_PATH = Path(ARGS.csv_path)
OUT_DIR = Path(ARGS.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise SystemExit(f"Dataset not found: {DATA_PATH.resolve()}")

raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig", dtype=str)
df = raw.copy()

COUNT_COLS = (
    ["n_test_takers"]
    + SCHOOL_TOTALS
    + [f"{group}_{band}" for group in GROUPS for band in BANDS]
    + [f"{group}_total" for group in GROUPS]
)
NUMERIC_COLS = COUNT_COLS + SCHOOL_PCTS
REQUIRED_COLS = ID_COLS + NUMERIC_COLS

missing_columns = [column for column in REQUIRED_COLS if column not in raw.columns]
if missing_columns:
    raise SystemExit(f"Missing required columns: {missing_columns}")

# Preserve the raw strings for distinguishing blank cells from nonnumeric text.
for column in NUMERIC_COLS:
    df[column] = pd.to_numeric(raw[column].str.strip(), errors="coerce")

print(f"Loaded {len(df):,} rows x {df.shape[1]:,} columns from {DATA_PATH.resolve()}")
print(f"Output directory: {OUT_DIR.resolve()}")


# ============================================================================
# SHARED HELPERS
# ============================================================================

SUMMARY_ROWS: list[dict] = []


def save(frame: pd.DataFrame, filename: str) -> None:
    """Save a DataFrame in the validation output directory."""
    frame.to_csv(OUT_DIR / filename, index=False)


def record(
    check: str,
    item: str,
    flagged: int,
    checked: int,
    note: str = "",
    unit: str = "schools",
) -> None:
    """Append a consistently structured result to the summary table."""
    SUMMARY_ROWS.append(
        {
            "check": check,
            "item": item,
            "flagged": int(flagged),
            "checked": int(checked),
            "unit": unit,
            "note": note,
        }
    )


def row_any(frame: pd.DataFrame) -> pd.Series:
    """Return whether any condition is true within each row."""
    if frame.shape[1] == 0:
        return pd.Series(False, index=df.index)
    return frame.fillna(False).astype(bool).any(axis=1)


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Return Holm-adjusted p-values, preserving the original index.

    NaN p-values remain NaN. This avoids adding a statsmodels dependency.
    """
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().astype(float)
    if valid.empty:
        return adjusted

    order = np.argsort(valid.to_numpy())
    sorted_p = valid.to_numpy()[order]
    m = len(sorted_p)
    multipliers = m - np.arange(m)
    sorted_adjusted = np.maximum.accumulate(multipliers * sorted_p)
    sorted_adjusted = np.clip(sorted_adjusted, 0.0, 1.0)

    restored = np.empty(m, dtype=float)
    restored[order] = sorted_adjusted
    adjusted.loc[valid.index] = restored
    return adjusted


# ============================================================================
# CHECK 1: COMPLETENESS, NUMERIC VALIDITY, IDENTIFIERS, AND DUPLICATES
# ============================================================================

def check_records() -> pd.DataFrame:
    check_name = "1_records"
    flags = pd.DataFrame(index=df.index)

    # Blank and nonnumeric numeric cells are distinct conditions.
    blank_numeric = raw[NUMERIC_COLS].isna() | raw[NUMERIC_COLS].apply(
        lambda column: column.str.strip().eq("")
    )
    nonnumeric_numeric = df[NUMERIC_COLS].isna() & ~blank_numeric

    numeric_values = df[NUMERIC_COLS].to_numpy(dtype=float)
    finite_numeric = pd.DataFrame(
        np.isfinite(numeric_values),
        index=df.index,
        columns=NUMERIC_COLS,
    )
    nonfinite_numeric = df[NUMERIC_COLS].notna() & ~finite_numeric

    record(
        check_name,
        "blank numeric cells",
        int(blank_numeric.to_numpy().sum()),
        int(blank_numeric.size),
        unit="cells",
    )
    record(
        check_name,
        "nonnumeric numeric cells",
        int(nonnumeric_numeric.to_numpy().sum()),
        int(nonnumeric_numeric.size),
        unit="cells",
    )
    record(
        check_name,
        "infinite numeric cells",
        int(nonfinite_numeric.to_numpy().sum()),
        int(nonfinite_numeric.size),
        unit="cells",
    )

    # Keep both per-column summary records and row-level flags for missing IDs.
    blank_id = pd.DataFrame(index=df.index)
    for column in ID_COLS:
        blank_id[column] = raw[column].isna() | raw[column].str.strip().eq("")
        record(
            check_name,
            f"blank {column}",
            int(blank_id[column].sum()),
            len(df),
        )
        flags[f"blank_{column}"] = blank_id[column]

    flags["blank_numeric_cell"] = blank_numeric.any(axis=1)
    flags["nonnumeric_numeric_cell"] = nonnumeric_numeric.any(axis=1)
    flags["nonfinite_numeric_value"] = nonfinite_numeric.any(axis=1)

    # Count-specific validity checks (percentages are not required to be integers).
    counts = df[COUNT_COLS]
    finite_counts = finite_numeric[COUNT_COLS]
    negative_counts = finite_counts & counts.lt(0)
    noninteger_counts = finite_counts & counts.mod(1).ne(0)

    flags["negative_count_value"] = negative_counts.any(axis=1)
    flags["noninteger_count_value"] = noninteger_counts.any(axis=1)
    flags["n_test_takers_not_positive"] = (
        df["n_test_takers"].notna() & df["n_test_takers"].le(0)
    )

    record(
        check_name,
        "negative count cells",
        int(negative_counts.to_numpy().sum()),
        int(finite_counts.to_numpy().sum()),
        unit="cells",
    )
    record(
        check_name,
        "noninteger count cells",
        int(noninteger_counts.to_numpy().sum()),
        int(finite_counts.to_numpy().sum()),
        unit="cells",
    )
    record(
        check_name,
        "n_test_takers not positive",
        int(flags["n_test_takers_not_positive"].sum()),
        int(df["n_test_takers"].notna().sum()),
    )

    # Under the selected aggregation, each selected component is part of the
    # school-wide total and therefore cannot exceed n_test_takers (given valid,
    # nonnegative counts). Other assessment groups are diagnostic only.
    selected_groups = list(SCHOOLWIDE_COMPOSITION)
    nonselected_groups = [g for g in GROUPS if g not in selected_groups]

    selected_exceeds = pd.DataFrame(
        {
            group: df[f"{group}_total"].gt(df["n_test_takers"])
            & df[f"{group}_total"].notna()
            & df["n_test_takers"].notna()
            for group in selected_groups
        },
        index=df.index,
    )
    nonselected_exceeds = pd.DataFrame(
        {
            group: df[f"{group}_total"].gt(df["n_test_takers"])
            & df[f"{group}_total"].notna()
            & df["n_test_takers"].notna()
            for group in nonselected_groups
        },
        index=df.index,
    )

    flags["selected_group_total_exceeds_n"] = row_any(selected_exceeds)
    flags["nonselected_group_total_exceeds_n_review"] = row_any(nonselected_exceeds)

    for group in selected_groups:
        record(
            check_name,
            f"{GROUPS[group]} total exceeds n_test_takers",
            int(selected_exceeds[group].sum()),
            int((df[f"{group}_total"].notna() & df["n_test_takers"].notna()).sum()),
        )
    for group in nonselected_groups:
        record(
            check_name,
            f"{GROUPS[group]} total exceeds n_test_takers (review)",
            int(nonselected_exceeds[group].sum()),
            int((df[f"{group}_total"].notna() & df["n_test_takers"].notna()).sum()),
            "Diagnostic only; not part of the selected school-wide aggregation.",
        )

    # School-wide band counts are components of n_test_takers.
    schoolband_exceeds = (
        df[SCHOOL_TOTALS].gt(df["n_test_takers"], axis=0)
        & df[SCHOOL_TOTALS].notna()
        & df["n_test_takers"].notna().to_numpy()[:, None]
    )
    flags["schoolwide_band_total_exceeds_n"] = schoolband_exceeds.any(axis=1)

    # A zero group total with positive band counts is internally contradictory.
    zero_total_positive_bands = pd.DataFrame(index=df.index)
    for group in GROUPS:
        band_sum = df[[f"{group}_{band}" for band in BANDS]].sum(
            axis=1, min_count=len(BANDS)
        )
        zero_total_positive_bands[group] = (
            df[f"{group}_total"].eq(0) & band_sum.gt(0)
        )
    flags["zero_group_total_with_positive_bands"] = row_any(
        zero_total_positive_bands
    )

    # Duplicate checks: count nonblank school IDs only, so blank IDs do not
    # masquerade as duplicate identifiers.
    nonblank_id = ~blank_id["school_id"]
    duplicate_id = pd.Series(False, index=df.index)
    duplicate_id.loc[nonblank_id] = df.loc[nonblank_id, "school_id"].duplicated(
        keep=False
    )
    duplicate_full_rows = df.duplicated(keep=False)
    duplicate_content = df.drop(columns=["school_id"]).duplicated(keep=False)

    flags["duplicate_school_id"] = duplicate_id
    flags["fully_duplicated_row"] = duplicate_full_rows
    flags["duplicate_content_different_school_id_review"] = duplicate_content

    record(check_name, "duplicate school_id (all copies)", int(duplicate_id.sum()), len(df))
    record(check_name, "fully duplicated rows (all copies)", int(duplicate_full_rows.sum()), len(df))
    record(
        check_name,
        "identical content under different school_id (review)",
        int(duplicate_content.sum()),
        len(df),
        "Potentially legitimate; review rather than automatically delete.",
    )

    # Zero totals in individual assessment groups are informational, not errors.
    for group, label in GROUPS.items():
        zero_total = df[f"{group}_total"].eq(0)
        record(
            check_name,
            f"{label}: zero total (informational)",
            int(zero_total.sum()),
            int(df[f"{group}_total"].notna().sum()),
            "May be legitimate where a school has no learners in that grade/language group.",
        )

    flags["any_flag_or_review"] = flags.any(axis=1)
    flags["school_id"] = df["school_id"]
    flags["region"] = df["region"]
    flags["division"] = df["division"]
    flags["language"] = df["language"]

    ordered = ["school_id", "region", "division", "language"] + [
        column for column in flags.columns
        if column not in {"school_id", "region", "division", "language"}
    ]
    flags = flags[ordered]
    save(flags.loc[flags["any_flag_or_review"]], "1_flagged_or_review_records.csv")
    save(flags, "1_all_record_flags.csv")

    # Detailed non-selected-group review file, with one row per flagged school.
    review = pd.concat(
        [df[ID_COLS], nonselected_exceeds.add_prefix("exceeds_n_")], axis=1
    )
    review["any_nonselected_group_exceeds_n"] = row_any(nonselected_exceeds)
    save(
        review.loc[review["any_nonselected_group_exceeds_n"]],
        "1_nonselected_group_exceeds_n_review.csv",
    )

    return flags


# ============================================================================
# CHECK 2: INTERNAL PROFICIENCY-BAND TOTALS
# ============================================================================

def check_internal_band_totals() -> pd.DataFrame:
    check_name = "2_internal_band_totals"
    details = pd.DataFrame({"school_id": df["school_id"]})
    mismatch_matrix = pd.DataFrame(index=df.index)
    incomplete_matrix = pd.DataFrame(index=df.index)

    for group, label in GROUPS.items():
        band_columns = [f"{group}_{band}" for band in BANDS]
        band_sum = df[band_columns].sum(axis=1, min_count=len(BANDS))
        group_total = df[f"{group}_total"]
        checkable = band_sum.notna() & group_total.notna()
        difference = band_sum - group_total
        mismatch = checkable & difference.ne(0)

        details[f"{group}_band_sum"] = band_sum
        details[f"{group}_total"] = group_total
        details[f"{group}_difference"] = difference
        details[f"{group}_checked"] = checkable
        details[f"{group}_mismatch"] = mismatch
        mismatch_matrix[group] = mismatch
        incomplete_matrix[group] = ~checkable

        record(
            check_name,
            label,
            int(mismatch.sum()),
            int(checkable.sum()),
            f"Maximum absolute difference: {difference.abs().max():g}",
        )
        record(
            check_name,
            f"{label}: incomplete comparison",
            int((~checkable).sum()),
            len(df),
        )

    details["any_band_mismatch"] = row_any(mismatch_matrix)
    details["any_incomplete_group_comparison"] = row_any(incomplete_matrix)

    save(
        details.loc[details["any_band_mismatch"]],
        "2_internal_band_mismatches.csv",
    )
    save(
        details.loc[details["any_incomplete_group_comparison"]],
        "2_internal_band_incomplete.csv",
    )
    return details


# ============================================================================
# CHECK 3: SCHOOL-WIDE AGGREGATION AND BAND COUNTS
# ============================================================================

def check_schoolwide_counts() -> pd.DataFrame:
    check_name = "3_schoolwide_counts"
    parts = list(SCHOOLWIDE_COMPOSITION)
    detail = pd.DataFrame({"school_id": df["school_id"]})

    # (a) Verify that the five reported school-wide counts sum to n_test_takers.
    school_band_sum = df[SCHOOL_TOTALS].sum(axis=1, min_count=len(SCHOOL_TOTALS))
    n_valid = school_band_sum.notna() & df["n_test_takers"].notna()
    n_difference = school_band_sum - df["n_test_takers"]
    n_mismatch = n_valid & n_difference.ne(0)

    detail["school_band_sum"] = school_band_sum
    detail["n_test_takers"] = df["n_test_takers"]
    detail["school_band_sum_minus_n"] = n_difference
    detail["school_band_sum_checked"] = n_valid
    detail["school_band_sum_mismatch"] = n_mismatch

    record(
        check_name,
        "sum of five school-wide band counts == n_test_takers",
        int(n_mismatch.sum()),
        int(n_valid.sum()),
    )
    record(
        check_name,
        "school-wide band sum comparison incomplete",
        int((~n_valid).sum()),
        len(df),
    )

    # (b) Compare candidate grade-language definitions. All mismatch rates use
    # only rows where BOTH sides of the comparison are available.
    candidates = {
        "G1 MT + G2 FIL + G3 ENG": ["g1_mt", "g2_fil", "g3_eng"],
        "G1 MT + G2 MT + G3 MT": ["g1_mt", "g2_mt", "g3_mt"],
        "G1 MT + G2 FIL + G3 FIL": ["g1_mt", "g2_fil", "g3_fil"],
        "Sum of all six groups (diagnostic only)": list(GROUPS),
    }

    candidate_rows = []
    for label, candidate_parts in candidates.items():
        total_columns = [f"{part}_total" for part in candidate_parts]
        candidate_sum = df[total_columns].sum(
            axis=1, min_count=len(candidate_parts)
        )
        candidate_checkable = candidate_sum.notna() & df["n_test_takers"].notna()
        candidate_mismatch = (
            candidate_checkable & candidate_sum.ne(df["n_test_takers"])
        )

        band_mismatch_matrix = pd.DataFrame(index=df.index)
        band_incomplete_matrix = pd.DataFrame(index=df.index)
        for band in BANDS:
            columns = [f"{part}_{band}" for part in candidate_parts]
            candidate_band_sum = df[columns].sum(
                axis=1, min_count=len(candidate_parts)
            )
            school_band = df[f"school_{band}_total"]
            valid = candidate_band_sum.notna() & school_band.notna()
            band_mismatch_matrix[band] = (
                valid & candidate_band_sum.ne(school_band)
            )
            band_incomplete_matrix[band] = ~valid

        candidate_rows.append(
            {
                "definition": label,
                "schools_checked_for_n": int(candidate_checkable.sum()),
                "n_test_takers_mismatches": int(candidate_mismatch.sum()),
                "n_test_takers_match_rate": (
                    float(1 - candidate_mismatch.sum() / candidate_checkable.sum())
                    if candidate_checkable.sum() else np.nan
                ),
                "schools_checked_for_all_bands": int(
                    (~band_incomplete_matrix.any(axis=1)).sum()
                ),
                "schools_with_any_band_mismatch": int(
                    band_mismatch_matrix.any(axis=1).sum()
                ),
                "note": (
                    "Observed school-wide aggregation; confirm against codebook."
                    if candidate_parts == SCHOOLWIDE_COMPOSITION
                    else "Alternative diagnostic; not assumed to be the official definition."
                ),
            }
        )

    candidate_results = pd.DataFrame(candidate_rows)
    save(candidate_results, "3_candidate_aggregation_definitions.csv")
    print("\nCandidate school-wide aggregation definitions:")
    print(candidate_results.to_string(index=False))

    # (c) Verify the selected aggregation band by band.
    selected_band_mismatches = pd.DataFrame(index=df.index)
    selected_band_incomplete = pd.DataFrame(index=df.index)

    for band in BANDS:
        component_columns = [f"{part}_{band}" for part in parts]
        component_sum = df[component_columns].sum(
            axis=1, min_count=len(parts)
        )
        school_total = df[f"school_{band}_total"]
        checked = component_sum.notna() & school_total.notna()
        difference = component_sum - school_total
        mismatch = checked & difference.ne(0)

        detail[f"{band}_selected_sum"] = component_sum
        detail[f"{band}_schoolwide_total"] = school_total
        detail[f"{band}_difference"] = difference
        detail[f"{band}_checked"] = checked
        detail[f"{band}_mismatch"] = mismatch

        selected_band_mismatches[band] = mismatch
        selected_band_incomplete[band] = ~checked

        record(
            check_name,
            f"{band}: school-wide count == selected grade-language sum",
            int(mismatch.sum()),
            int(checked.sum()),
        )
        record(
            check_name,
            f"{band}: school-wide comparison incomplete",
            int((~checked).sum()),
            len(df),
        )

    selected_total = df[[f"{part}_total" for part in parts]].sum(
        axis=1, min_count=len(parts)
    )
    selected_total_checked = selected_total.notna() & df["n_test_takers"].notna()
    selected_total_difference = selected_total - df["n_test_takers"]
    selected_total_mismatch = (
        selected_total_checked & selected_total_difference.ne(0)
    )

    detail["selected_aggregation_total"] = selected_total
    detail["selected_total_difference"] = selected_total_difference
    detail["selected_total_checked"] = selected_total_checked
    detail["selected_total_mismatch"] = selected_total_mismatch

    record(
        check_name,
        f"n_test_takers == {' + '.join(parts)}",
        int(selected_total_mismatch.sum()),
        int(selected_total_checked.sum()),
        "Observed identity in this extract; verify official definition in the codebook.",
    )
    record(
        check_name,
        "selected total comparison incomplete",
        int((~selected_total_checked).sum()),
        len(df),
    )

    detail["any_selected_band_mismatch"] = row_any(selected_band_mismatches)
    detail["any_selected_band_incomplete"] = row_any(selected_band_incomplete)
    detail["any_schoolwide_mismatch"] = (
        detail["any_selected_band_mismatch"]
        | detail["selected_total_mismatch"]
        | detail["school_band_sum_mismatch"]
    )

    save(
        detail.loc[detail["any_schoolwide_mismatch"]],
        "3_schoolwide_count_mismatches.csv",
    )
    save(
        detail.loc[
            detail["any_selected_band_incomplete"]
            | ~detail["selected_total_checked"]
            | ~detail["school_band_sum_checked"]
        ],
        "3_schoolwide_count_incomplete.csv",
    )
    return detail


# ============================================================================
# CHECK 4: SCHOOL-WIDE PERCENTAGE DISTRIBUTIONS AND ZERO PREVALENCE
# ============================================================================

def check_percentages() -> pd.DataFrame:
    check_name = "4_percentages"
    pct = df[SCHOOL_PCTS]
    scale = PERCENT_SCALE
    tolerance = PERCENT_TOLERANCE

    # Range and completeness checks.
    pct_finite_values = pd.DataFrame(
        np.isfinite(pct.to_numpy(dtype=float)),
        index=pct.index,
        columns=pct.columns,
    )
    pct_nonfinite = pct.notna() & ~pct_finite_values
    pct_out_of_range = (
        pct_finite_values & (pct.lt(0) | pct.gt(scale + tolerance))
    )
    pct_complete = pct.notna().all(axis=1) & pct_finite_values.all(axis=1)

    record(
        check_name,
        f"percentage values outside [0, {scale:g}]",
        int(pct_out_of_range.any(axis=1).sum()),
        len(df),
    )
    record(
        check_name,
        "schools with incomplete percentage components",
        int((~pct_complete).sum()),
        len(df),
    )
    record(
        check_name,
        "schools with non-finite percentage components",
        int(pct_nonfinite.any(axis=1).sum()),
        len(df),
    )

    # (a) The five components should sum to 1.0 (the file stores proportions).
    row_sum = pct.sum(axis=1, min_count=len(SCHOOL_PCTS))
    row_sum_checked = pct_complete & row_sum.notna()
    bad_sum = row_sum_checked & ~np.isclose(
        row_sum, scale, atol=tolerance, rtol=0
    )

    record(
        check_name,
        f"five school-wide proportions sum to {scale:g}",
        int(bad_sum.sum()),
        int(row_sum_checked.sum()),
        f"min={row_sum.min():.12g}; max={row_sum.max():.12g}; tolerance={tolerance:g}",
    )

    # (b) Recompute each percentage from the reported school-wide counts.
    denominator = df["n_test_takers"].where(df["n_test_takers"] > 0)
    derived = df[SCHOOL_TOTALS].div(denominator, axis=0) * scale
    derived.columns = SCHOOL_PCTS
    difference = (pct - derived).abs()
    derived_checked = pct_complete & derived.notna().all(axis=1)
    bad_derived = derived_checked & difference.max(axis=1).gt(tolerance)

    record(
        check_name,
        "reported proportions == school-wide counts / n_test_takers",
        int(bad_derived.sum()),
        int(derived_checked.sum()),
        f"maximum absolute component difference={difference.max().max():.12g}",
    )
    record(
        check_name,
        "percentage-from-count comparison incomplete",
        int((~derived_checked).sum()),
        len(df),
    )

    # (c) Rows with all-zero percentages are a separate diagnostic.
    all_zero = pct_complete & pct.eq(0).all(axis=1)
    record(
        check_name,
        "rows with all five percentages equal to zero",
        int(all_zero.sum()),
        int(pct_complete.sum()),
    )

    # (d) Zero prevalence by band, including explicit denominators.
    zero_rows = []
    for column in SCHOOL_PCTS:
        valid = pct[column].notna() & pct_finite_values[column]
        zero_count = int((valid & pct[column].eq(0)).sum())
        valid_count = int(valid.sum())
        zero_rows.append(
            {
                "band": column.replace("school_", "").replace("_percent", ""),
                "zero_schools": zero_count,
                "schools_with_valid_value": valid_count,
                "share_zero_pct": (
                    100 * zero_count / valid_count if valid_count else np.nan
                ),
            }
        )
    zero_summary = pd.DataFrame(zero_rows)
    save(zero_summary, "4_zero_share_by_band.csv")
    print("\nZero prevalence by school-wide proficiency band:")
    print(zero_summary.to_string(index=False))

    any_zero = pct_complete & pct.eq(0).any(axis=1)
    record(
        check_name,
        "schools with at least one zero-valued school-wide band",
        int(any_zero.sum()),
        int(pct_complete.sum()),
        "Zero components are retained for compositional zero-treatment decisions.",
    )

    # Detailed row-level percentage diagnostics.
    percentage_detail = pd.DataFrame({"school_id": df["school_id"]})
    percentage_detail["row_sum"] = row_sum
    percentage_detail["row_sum_difference"] = row_sum - scale
    percentage_detail["row_sum_mismatch"] = bad_sum
    percentage_detail["derived_percentage_mismatch"] = bad_derived
    percentage_detail["incomplete_percentage_components"] = ~pct_complete
    percentage_detail["any_zero_component"] = any_zero
    for column in SCHOOL_PCTS:
        percentage_detail[column] = pct[column]
        percentage_detail[f"derived_{column}"] = derived[column]
        percentage_detail[f"abs_diff_{column}"] = difference[column]

    percentage_detail["any_percentage_problem"] = (
        pct_out_of_range.any(axis=1)
        | pct_nonfinite.any(axis=1)
        | bad_sum
        | bad_derived
        | ~pct_complete
    )
    save(
        percentage_detail.loc[percentage_detail["any_percentage_problem"]],
        "4_percentage_problems.csv",
    )
    return percentage_detail


# ============================================================================
# CHECK 5: CROSS-LANGUAGE TOTAL AND DISTRIBUTION COMPARISONS
# ============================================================================

def check_cross_language() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    check_name = "5_cross_language"
    pairs = [
        ("g2_mt", "g2_fil"),
        ("g3_mt", "g3_fil"),
        ("g3_mt", "g3_eng"),
        ("g3_fil", "g3_eng"),
    ]

    # (a) Compare same-grade totals. Differences are descriptive diagnostics;
    # they are not automatically errors without evidence that populations
    # should be identical across language assessments.
    total_rows = []
    for first, second in pairs:
        first_total = df[f"{first}_total"]
        second_total = df[f"{second}_total"]
        checked = first_total.notna() & second_total.notna()
        difference = second_total - first_total
        different = checked & difference.ne(0)

        total_rows.append(
            {
                "comparison": f"{GROUPS[second]} - {GROUPS[first]}",
                "schools_checked": int(checked.sum()),
                "schools_with_different_totals": int(different.sum()),
                "pct_with_different_totals": (
                    round(100 * different.sum() / checked.sum(), 2)
                    if checked.sum() else np.nan
                ),
                "second_group_larger": int((checked & difference.gt(0)).sum()),
                "second_group_smaller": int((checked & difference.lt(0)).sum()),
                "mean_absolute_difference_all_checked": round(
                    difference[checked].abs().mean(), 2
                ),
                "mean_absolute_difference_when_different": round(
                    difference[different].abs().mean(), 2
                ) if different.any() else 0.0,
                "maximum_absolute_difference": (
                    difference[checked].abs().max() if checked.any() else np.nan
                ),
            }
        )
        record(
            check_name,
            f"{GROUPS[second]} vs {GROUPS[first]} total differs",
            int(different.sum()),
            int(checked.sum()),
            "Descriptive difference; not automatically an error.",
        )

    totals_comparison = pd.DataFrame(total_rows)
    save(totals_comparison, "5_language_total_differences.csv")
    print("\nSame-grade language-specific total comparisons:")
    print(totals_comparison.to_string(index=False))

    # (b) Compare within-school proficiency shares only where both assessment
    # groups have positive totals. Schools are the paired unit of analysis.
    distribution_rows = []
    for first, second in pairs:
        both_positive = (
            df[f"{first}_total"].gt(0)
            & df[f"{second}_total"].gt(0)
        )

        pair_deltas: dict[str, pd.Series] = {}
        for band in BANDS:
            first_share = (
                df[f"{first}_{band}"]
                / df[f"{first}_total"].where(df[f"{first}_total"] > 0)
            )
            second_share = (
                df[f"{second}_{band}"]
                / df[f"{second}_total"].where(df[f"{second}_total"] > 0)
            )
            valid = (
                both_positive
                & first_share.notna()
                & second_share.notna()
                & np.isfinite(first_share)
                & np.isfinite(second_share)
            )
            delta = (second_share - first_share).loc[valid]
            pair_deltas[band] = delta

            nonzero = delta.loc[delta.ne(0)]
            p_value = np.nan
            if len(nonzero) > 10:
                try:
                    p_value = float(
                        wilcoxon(
                            delta,
                            zero_method="wilcox",
                            alternative="two-sided",
                            method="auto",
                        ).pvalue
                    )
                except ValueError:
                    p_value = np.nan

            distribution_rows.append(
                {
                    "comparison": f"{GROUPS[second]} vs {GROUPS[first]}",
                    "first_group": first,
                    "second_group": second,
                    "band": band,
                    "schools_paired": int(valid.sum()),
                    "schools_with_nonzero_difference": int(len(nonzero)),
                    "mean_first_share_pct": (
                        round(first_share.loc[valid].mean() * 100, 2)
                        if valid.any() else np.nan
                    ),
                    "mean_second_share_pct": (
                        round(second_share.loc[valid].mean() * 100, 2)
                        if valid.any() else np.nan
                    ),
                    "mean_difference_percentage_points": (
                        round(delta.mean() * 100, 2) if len(delta) else np.nan
                    ),
                    "median_difference_percentage_points": (
                        round(delta.median() * 100, 2) if len(delta) else np.nan
                    ),
                    "wilcoxon_p_raw": p_value,
                }
            )

    distribution_comparison = pd.DataFrame(distribution_rows)
    distribution_comparison["wilcoxon_p_holm"] = holm_adjust(
        distribution_comparison["wilcoxon_p_raw"]
    )
    distribution_comparison["significant_holm_0_05"] = (
        distribution_comparison["wilcoxon_p_holm"].lt(0.05)
    )

    save(
        distribution_comparison,
        "5_language_distribution_differences.csv",
    )
    print("\nPaired school-level proficiency-share differences:")
    print(
        distribution_comparison[
            [
                "comparison",
                "band",
                "schools_paired",
                "mean_difference_percentage_points",
                "median_difference_percentage_points",
                "wilcoxon_p_raw",
                "wilcoxon_p_holm",
            ]
        ].to_string(index=False)
    )

    # (c) Grade 3 At Grade Level share by the school's declared language.
    # Report a separate valid-school denominator for each assessment language;
    # do not use the total group size as the denominator for all three means.
    grade3 = df[[
        "school_id", "language",
        "g3_mt_at_grade_level", "g3_mt_total",
        "g3_fil_at_grade_level", "g3_fil_total",
        "g3_eng_at_grade_level", "g3_eng_total",
    ]].copy()

    grade3["mt_agl"] = grade3["g3_mt_at_grade_level"] / grade3["g3_mt_total"].where(
        grade3["g3_mt_total"] > 0
    )
    grade3["fil_agl"] = grade3["g3_fil_at_grade_level"] / grade3["g3_fil_total"].where(
        grade3["g3_fil_total"] > 0
    )
    grade3["eng_agl"] = grade3["g3_eng_at_grade_level"] / grade3["g3_eng_total"].where(
        grade3["g3_eng_total"] > 0
    )

    language_rows = []
    for language, group_frame in grade3.groupby("language", dropna=False):
        row = {
            "language": language,
            "total_schools": len(group_frame),
        }
        for metric, label in [
            ("mt_agl", "g3_mt"),
            ("fil_agl", "g3_fil"),
            ("eng_agl", "g3_eng"),
        ]:
            valid_values = group_frame[metric].dropna()
            row[f"{label}_schools_with_positive_total"] = int(valid_values.count())
            row[f"{label}_mean_at_grade_level_pct"] = (
                round(valid_values.mean() * 100, 2)
                if not valid_values.empty else np.nan
            )
        language_rows.append(row)

    grade3_by_language = pd.DataFrame(language_rows).sort_values(
        "total_schools", ascending=False
    )
    save(grade3_by_language, "5_grade3_at_grade_level_by_language.csv")
    print("\nGrade 3 mean At Grade Level share by declared school language:")
    print(grade3_by_language.to_string(index=False))

    return totals_comparison, distribution_comparison, grade3_by_language


# ============================================================================
# RUN ALL CHECKS AND WRITE SUMMARY
# ============================================================================

def main() -> None:
    print("\n" + "=" * 76)
    print("CRLA 2025-2026 DATA VALIDATION")
    print("=" * 76)

    record_flags = check_records()
    internal_results = check_internal_band_totals()
    schoolwide_results = check_schoolwide_counts()
    percentage_results = check_percentages()
    cross_language_results = check_cross_language()

    summary = pd.DataFrame(SUMMARY_ROWS)
    save(summary, "validation_summary.csv")

    print("\n" + "=" * 76)
    print("VALIDATION SUMMARY")
    print("=" * 76)
    print(summary.to_string(index=False, max_colwidth=72))

    print("\nOverall row-level review flags:")
    flag_columns = [
        column for column in record_flags.columns
        if column not in {
            "school_id", "region", "division", "language", "any_flag_or_review"
        }
    ]
    print(
        record_flags[flag_columns]
        .sum()
        .loc[lambda series: series.gt(0)]
        .to_string()
    )

    print("\nKey reconciliation totals:")
    print(
        "Selected aggregation mismatches:",
        int(schoolwide_results["selected_total_mismatch"].sum()),
    )
    print(
        "Schools with any selected school-wide band mismatch:",
        int(schoolwide_results["any_selected_band_mismatch"].sum()),
    )
    print(
        "Internal band-sum mismatches:",
        int(internal_results["any_band_mismatch"].sum()),
    )
    print(
        "Schools with at least one zero-valued school-wide component:",
        int(percentage_results["any_zero_component"].sum()),
    )

    print("\nCross-language analysis completed.")
    print("Results saved to:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
