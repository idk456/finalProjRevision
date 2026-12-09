#!/usr/bin/env python3
"""Create a presentation-ready synthesis figure from the CRLA project outputs.

Run from the repository root:
    python scripts/visualization/create_final_synthesis_figure.py

The script reads existing experiment CSV/JSON outputs only. It does not refit
models or recompute statistical results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


# ---------------------------------------------------------------------------
# Default paths match the checked-in finalProjRevision repository.
# They can be overridden from the command line if you choose different runs.
# ---------------------------------------------------------------------------
DEFAULT_HELLINGER_DIR = Path(
    "outputs/crla_clustering_results/hellinger_kmeans/run_20261206_180448"
)
DEFAULT_DMM_FULL_DIR = Path(
    "outputs/crla_clustering_results/dirichlet_multinomial_mixture/run_20261207_203459"
)
DEFAULT_DMM_ZERO_FREE_DIR = Path(
    "outputs/crla_clustering_results/dirichlet_multinomial_mixture/run_20261209_134210_zero_free"
)

# Muted palette designed to sit comfortably on a light presentation template.
BG = "#F6F4EF"
PANEL = "#FFFDF8"
INK = "#25282B"
MUTED = "#676B70"
GRID = "#E4E0D7"
BLUE = "#476D8C"
BLUE_LIGHT = "#9DB7C9"
AMBER = "#C58A38"
AMBER_LIGHT = "#E6C99B"
GREEN = "#688777"
RED = "#A65D50"


def load_csv(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required output not found: {path}\n"
            "Check that you are running this script from the repository root "
            "and that the referenced experiment runs are present."
        )
    df = pd.read_csv(path)
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required column(s): {', '.join(sorted(missing))}\n"
            f"Columns found: {', '.join(df.columns)}"
        )
    return df


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required run summary not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def panel_style(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(1.0)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=13)
    if subtitle:
        ax.text(
            0.0, 1.015, subtitle, transform=ax.transAxes,
            fontsize=9.5, color=MUTED, va="bottom", ha="left"
        )


def read_inputs(repo_root: Path, hellinger_dir: Path, dmm_full_dir: Path,
                dmm_zero_free_dir: Path) -> dict[str, Any]:
    h_tables = hellinger_dir / "tables"
    h_visuals = hellinger_dir / "visualizations"

    h_k = load_csv(
        h_tables / "k_selection_metrics.csv",
        {"k", "silhouette_exact_hellinger"},
    ).sort_values("k")
    h_seed = load_csv(
        h_tables / "initialization_stability_summary.csv",
        {"k", "mean_ari"},
    )
    h_resample = load_csv(
        h_tables / "resampling_stability_summary.csv",
        {"k", "mean_ari"},
    )

    def read_dmm(run_dir: Path) -> dict[str, Any]:
        model = load_csv(
            run_dir / "model_selection.csv",
            {"G", "n_schools", "BIC", "ICL", "n_converged_runs", "avg_max_posterior_prob"},
        ).sort_values("G")
        summary = load_json(run_dir / "run_summary.json")
        config = summary.get("configuration", {})
        decision = summary.get("decision_framework", {})
        n_starts = int(config.get("n_init_full", 30))
        if n_starts <= 0:
            raise ValueError(f"Invalid n_init_full in {run_dir / 'run_summary.json'}")
        return {
            "model": model,
            "summary": summary,
            "n_starts": n_starts,
            "best_bic_g": int(model.loc[model["BIC"].idxmin(), "G"]),
            "best_icl_g": int(model.loc[model["ICL"].idxmin(), "G"]),
            "best_cv_g": decision.get("best_cv_G"),
            "n_schools": int(model["n_schools"].iloc[0]),
        }

    dmm_full = read_dmm(dmm_full_dir)
    dmm_zero = read_dmm(dmm_zero_free_dir)

    # The Hellinger run files in the repository contain the exact full-sample
    # silhouette and both stability summaries used here.
    if h_k.empty:
        raise ValueError("Hellinger k_selection_metrics.csv is empty.")
    best_h_row = h_k.loc[h_k["silhouette_exact_hellinger"].idxmax()]
    best_k = int(best_h_row["k"])
    seed_row = h_seed.loc[h_seed["k"] == best_k]
    resample_row = h_resample.loc[h_resample["k"] == best_k]
    if seed_row.empty or resample_row.empty:
        raise ValueError(f"Stability summaries do not contain the selected Hellinger k={best_k}.")

    full_n = dmm_full["n_schools"]
    zero_n = dmm_zero["n_schools"]
    removed_n = full_n - zero_n
    removed_pct = (removed_n / full_n * 100.0) if full_n else np.nan

    return {
        "h_k": h_k,
        "h_best_k": best_k,
        "h_best_silhouette": float(best_h_row["silhouette_exact_hellinger"]),
        "h_seed_ari": float(seed_row.iloc[0]["mean_ari"]),
        "h_resample_ari": float(resample_row.iloc[0]["mean_ari"]),
        "dmm_full": dmm_full,
        "dmm_zero": dmm_zero,
        "removed_n": removed_n,
        "removed_pct": removed_pct,
    }


def build_metrics_table(data: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "analysis": "Hellinger K-Means",
            "cohort": "All n>=12 eligible schools",
            "n_schools": int(data["dmm_full"]["n_schools"]),
            "best_k_or_g": data["h_best_k"],
            "best_silhouette": data["h_best_silhouette"],
            "seed_mean_ari": data["h_seed_ari"],
            "resampling_mean_ari": data["h_resample_ari"],
            "bic_min_g": np.nan,
            "icl_min_g": np.nan,
            "cv_best_g": np.nan,
        }
    ]
    for label, key in [("Full eligible cohort", "dmm_full"), ("Zero-free sensitivity cohort", "dmm_zero")]:
        d = data[key]
        rows.append({
            "analysis": "Dirichlet-multinomial mixture",
            "cohort": label,
            "n_schools": d["n_schools"],
            "best_k_or_g": np.nan,
            "best_silhouette": np.nan,
            "seed_mean_ari": np.nan,
            "resampling_mean_ari": np.nan,
            "bic_min_g": d["best_bic_g"],
            "icl_min_g": d["best_icl_g"],
            "cv_best_g": d["best_cv_g"],
        })
    return pd.DataFrame(rows)


def make_figure(data: dict[str, Any], output_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.titlecolor": INK,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
    })

    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    gs = fig.add_gridspec(
        2, 2,
        left=0.055, right=0.955, top=0.81, bottom=0.16,
        wspace=0.23, hspace=0.45,
        height_ratios=[1.0, 1.0],
    )
    ax_h = fig.add_subplot(gs[0, 0])
    ax_select = fig.add_subplot(gs[0, 1])
    ax_conv = fig.add_subplot(gs[1, 0])
    ax_takeaway = fig.add_subplot(gs[1, 1])

    # Main title and subtitle.
    fig.text(0.055, 0.945, "What Did the Experiments Establish?",
             fontsize=27, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.056, 0.892,
             "The evidence supports a stable coarse partition—not definitive, clearly separated school types.",
             fontsize=13.2, color=MUTED, ha="left", va="top")

    # ------------------------------------------------------------------
    # Panel 1: Hellinger silhouette and stability.
    # ------------------------------------------------------------------
    panel_style(
        ax_h,
        "1  Hellinger K-Means",
        "A stable result can still have weak separation.",
    )
    h_k = data["h_k"]
    x = h_k["k"].astype(int).to_numpy()
    y = h_k["silhouette_exact_hellinger"].astype(float).to_numpy()
    ax_h.plot(x, y, color=BLUE, linewidth=2.6, marker="o", markersize=6.5, zorder=3)
    ax_h.fill_between(x, 0, y, color=BLUE_LIGHT, alpha=0.15, zorder=1)
    ax_h.scatter(
        [data["h_best_k"]], [data["h_best_silhouette"]],
        s=135, color=AMBER, edgecolor=PANEL, linewidth=1.5, zorder=5,
    )
    ax_h.annotate(
        f"Best: K={data['h_best_k']}  |  {data['h_best_silhouette']:.3f}",
        xy=(data["h_best_k"], data["h_best_silhouette"]),
        xytext=(12, 13), textcoords="offset points",
        fontsize=9.5, color=INK, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": AMBER, "lw": 1.2},
    )
    ax_h.set_xlabel("Number of clusters (K)", fontsize=9.5, labelpad=5)
    ax_h.set_ylabel("Mean silhouette score", fontsize=9.5, labelpad=6)
    ax_h.set_xticks(x)
    ax_h.set_ylim(0, max(0.25, float(np.nanmax(y)) * 1.18))
    ax_h.grid(axis="y", color=GRID, linewidth=0.8)
    ax_h.set_axisbelow(True)
    ax_h.text(
        0.02, 0.08,
        f"Seed ARI: {data['h_seed_ari']:.3f}     80% resample ARI: {data['h_resample_ari']:.3f}",
        transform=ax_h.transAxes, fontsize=9.2, color=MUTED,
        ha="left", va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": GRID},
    )

    # ------------------------------------------------------------------
    # Panel 2: DMM model-selection disagreement across the two cohorts.
    # ------------------------------------------------------------------
    ax_select.set_facecolor(PANEL)
    for spine in ax_select.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(1.0)
    ax_select.set_xticks([])
    ax_select.set_yticks([])
    ax_select.set_xlim(0, 1)
    ax_select.set_ylim(0, 1)
    ax_select.text(0.0, 1.015, "2  Dirichlet–Multinomial Mixture",
                   transform=ax_select.transAxes, fontsize=15, fontweight="bold",
                   color=INK, ha="left", va="bottom")
    ax_select.text(0.0, 0.925, "The model-selection criteria disagree in both cohorts.",
                   transform=ax_select.transAxes, fontsize=9.5, color=MUTED,
                   ha="left", va="bottom")

    header_y = 0.76
    col_x = [0.04, 0.48, 0.68, 0.86]
    headers = ["COHORT", "SCHOOLS", "BIC MIN", "ICL MIN"]
    for cx, label in zip(col_x, headers):
        ax_select.text(cx, header_y, label, fontsize=8.2, color=MUTED,
                       fontweight="bold", ha="left", va="center")
    ax_select.plot([0.035, 0.965], [0.70, 0.70], color=GRID, lw=1.0)

    cohorts = [
        ("Full eligible", data["dmm_full"]),
        ("Zero-free", data["dmm_zero"]),
    ]
    for i, (label, d) in enumerate(cohorts):
        yy = 0.58 - i * 0.22
        ax_select.text(col_x[0], yy, label, fontsize=10.2, color=INK,
                       fontweight="bold", ha="left", va="center")
        ax_select.text(col_x[1], yy, f"{d['n_schools']:,}", fontsize=10.2,
                       color=INK, ha="left", va="center")
        ax_select.text(col_x[2], yy, f"G={d['best_bic_g']}", fontsize=11,
                       color=BLUE, fontweight="bold", ha="left", va="center")
        ax_select.text(col_x[3], yy, f"G={d['best_icl_g']}", fontsize=11,
                       color=AMBER, fontweight="bold", ha="left", va="center")

    cv_full = data["dmm_full"]["best_cv_g"]
    cv_zero = data["dmm_zero"]["best_cv_g"]
    ax_select.text(
        0.04, 0.17,
        f"5-fold CV minimum: G={cv_full} (full) and G={cv_zero} (zero-free).",
        fontsize=9.0, color=MUTED, ha="left", va="center",
    )
    ax_select.text(
        0.04, 0.08,
        "Same BIC–ICL disagreement after excluding schools with any zero band.",
        fontsize=9.0, color=INK, fontweight="bold", ha="left", va="center",
        wrap=True,
    )

    # ------------------------------------------------------------------
    # Panel 3: DMM converged initializations (out of 30) for each G.
    # ------------------------------------------------------------------
    panel_style(
        ax_conv,
        "3  DMM optimization check",
        "Converged full-data initializations (out of 30); G=5 converged in neither cohort.",
    )
    full = data["dmm_full"]["model"].sort_values("G")
    zero = data["dmm_zero"]["model"].sort_values("G")
    g_values = full["G"].astype(int).to_numpy()
    full_rate = full["n_converged_runs"].to_numpy(dtype=float) / data["dmm_full"]["n_starts"]
    zero_rate = zero["n_converged_runs"].to_numpy(dtype=float) / data["dmm_zero"]["n_starts"]
    width = 0.34
    positions = np.arange(len(g_values))
    bars1 = ax_conv.bar(positions - width / 2, full_rate, width,
                        color=BLUE, label="Full eligible", zorder=3)
    bars2 = ax_conv.bar(positions + width / 2, zero_rate, width,
                        color=AMBER, label="Zero-free", zorder=3)
    ax_conv.set_xticks(positions, [f"G={g}" for g in g_values])
    ax_conv.set_ylim(0, 1.16)
    ax_conv.set_yticks(np.linspace(0, 1.0, 6))
    ax_conv.set_ylabel("Converged starts", fontsize=9.5)
    ax_conv.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_conv.grid(axis="y", color=GRID, linewidth=0.8)
    ax_conv.set_axisbelow(True)
    ax_conv.legend(frameon=False, fontsize=8.8, ncol=2, loc="upper right")

    for bars, counts, denom in [
        (bars1, full["n_converged_runs"].to_numpy(), data["dmm_full"]["n_starts"]),
        (bars2, zero["n_converged_runs"].to_numpy(), data["dmm_zero"]["n_starts"]),
    ]:
        for bar, count in zip(bars, counts):
            ax_conv.text(
                bar.get_x() + bar.get_width() / 2,
                max(bar.get_height(), 0.015) + 0.035,
                f"{int(count)}/{int(denom)}",
                ha="center", va="bottom", fontsize=8.0, color=INK,
            )

    # ------------------------------------------------------------------
    # Panel 4: plain-language interpretation for an Intro to Data Science.
    # ------------------------------------------------------------------
    ax_takeaway.set_facecolor(PANEL)
    for spine in ax_takeaway.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(1.0)
    ax_takeaway.set_xticks([])
    ax_takeaway.set_yticks([])
    ax_takeaway.set_xlim(0, 1)
    ax_takeaway.set_ylim(0, 1)
    ax_takeaway.text(0.0, 1.015, "4  Interpretation",
                     transform=ax_takeaway.transAxes, fontsize=15,
                     fontweight="bold", color=INK, ha="left", va="bottom")

    bullets = [
        ("Hellinger", "The K=2 partition is consistent across starts and resamples, but the silhouette score indicates weak separation."),
        ("DMM", "BIC and cross-validation favor more components, while ICL favors one. The higher-G fits also have convergence limitations."),
        ("Sensitivity", f"The zero-free run excludes {data['removed_n']:,} schools ({data['removed_pct']:.1f}% of the eligible cohort), yet the BIC–ICL disagreement remains."),
    ]
    y0 = 0.79
    for i, (label, body) in enumerate(bullets):
        yy = y0 - i * 0.22
        ax_takeaway.text(0.045, yy, label.upper(), fontsize=8.3,
                         color=BLUE if i == 0 else (AMBER if i == 1 else GREEN),
                         fontweight="bold", ha="left", va="top")
        ax_takeaway.text(0.045, yy - 0.045, body, fontsize=9.0,
                         color=INK, ha="left", va="top", wrap=True,
                         linespacing=1.35)

    # Bottom conclusion band.
    conclusion = (
        "TAKEAWAY   These experiments do not justify treating the fitted partitions as "
        "definitive, clearly separated school-level literacy typologies."
    )
    fig.text(
        0.055, 0.075, conclusion,
        fontsize=12.3, fontweight="bold", color=INK,
        ha="left", va="center",
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#EBE7DD", "edgecolor": "#D9D2C5"},
    )
    fig.text(
        0.055, 0.025,
        "Source: finalProjRevision experiment outputs. Hellinger silhouette/stability and DMM model-selection/convergence tables; no model was refit for this figure.",
        fontsize=7.8, color=MUTED, ha="left", va="bottom",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "final_synthesis_slide.png"
    svg_path = output_dir / "final_synthesis_slide.svg"
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a final CRLA presentation synthesis figure from saved experiment outputs."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(),
                        help="Project root (default: current working directory).")
    parser.add_argument("--hellinger-dir", type=Path, default=DEFAULT_HELLINGER_DIR,
                        help="Hellinger run directory containing tables/.")
    parser.add_argument("--dmm-full-dir", type=Path, default=DEFAULT_DMM_FULL_DIR,
                        help="Full eligible-cohort DMM run directory.")
    parser.add_argument("--dmm-zero-free-dir", type=Path, default=DEFAULT_DMM_ZERO_FREE_DIR,
                        help="Zero-free DMM run directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/presentation_figures"),
                        help="Output directory (default: outputs/presentation_figures).")
    args = parser.parse_args()

    root = args.repo_root.resolve()
    def rooted(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    hellinger_dir = rooted(args.hellinger_dir)
    dmm_full_dir = rooted(args.dmm_full_dir)
    dmm_zero_free_dir = rooted(args.dmm_zero_free_dir)
    output_dir = rooted(args.output_dir)

    try:
        data = read_inputs(root, hellinger_dir, dmm_full_dir, dmm_zero_free_dir)
        make_figure(data, output_dir)
        metrics_path = output_dir / "final_synthesis_metrics.csv"
        build_metrics_table(data).to_csv(metrics_path, index=False)
        print(f"Saved: {metrics_path}")
        print("\nKey values used:")
        print(f"  Hellinger best silhouette: {data['h_best_silhouette']:.6f} at K={data['h_best_k']}")
        print(f"  Hellinger seed ARI:         {data['h_seed_ari']:.6f}")
        print(f"  Hellinger resample ARI:     {data['h_resample_ari']:.6f}")
        print(f"  DMM BIC minima:             G={data['dmm_full']['best_bic_g']} / G={data['dmm_zero']['best_bic_g']}")
        print(f"  DMM ICL minima:             G={data['dmm_full']['best_icl_g']} / G={data['dmm_zero']['best_icl_g']}")
        print(f"  Zero-free sensitivity:      removed {data['removed_n']:,} ({data['removed_pct']:.2f}%) schools")
        return 0
    except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
