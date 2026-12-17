"""
Plotting utilities for the pivot index analysis.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analysis import compute_pi_own_slope

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def configure_plot_style() -> None:
    """Applies consistent publication-ready matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "pdf.fonttype": 42,
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
        }
    )


def format_p(p_value: float) -> str:
    """Formats p-values cleanly for plot annotations."""
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def plot_retention_curve(retention: pd.DataFrame, k_closest: int, fig_dir: Path) -> None:
    """Plots paper and PI retention across minimum prior-paper thresholds."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(retention.index, retention["share of papers"] * 100, "-o", color=BLUE, label="decided papers")
    ax.plot(retention.index, retention["share of PIs"] * 100, "-o", color=ORANGE, label="PIs")
    ax.axvline(k_closest, color=MUTED, linestyle="--", linewidth=1)
    ax.annotate(
        f"K = {k_closest}: {retention.loc[k_closest, 'share of papers']:.0%} of papers",
        (k_closest, 95),
        xytext=(6, 0),
        textcoords="offset points",
        color=TEXT,
    )
    ax.set(
        xticks=list(retention.index),
        ylim=(0, 105),
        xlabel="Minimum prior ICLR papers",
        ylabel="Kept (%)",
        title="What each minimum keeps",
    )
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_retention.png", bbox_inches="tight")
    plt.show()


def plot_pivot_distribution(decided: pd.DataFrame, k_closest: int, fig_dir: Path) -> None:
    """Plots side-by-side histograms of `pivot_all` and `pivot`."""
    panels = [
        ("pivot_all", "(a) Mean of all prior papers"),
        ("pivot", f"(b) Mean of the {k_closest} most similar prior papers"),
    ]
    low = decided[["pivot_all", "pivot"]].min().min()
    high = decided[["pivot_all", "pivot"]].max().max()
    bins = np.linspace(np.floor(low * 20) / 20, np.ceil(high * 20) / 20, 41)

    fig, axs = plt.subplots(1, 2, figsize=(7, 3), sharex=True, sharey=True)
    for ax, (column, title) in zip(axs, panels):
        values = decided[column]
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
        median = values.median()
        ax.axvline(median, color=TEXT, linewidth=1, linestyle="--")
        ax.annotate(
            f"median {median:.2f}",
            (median, 1.02),
            xycoords=("data", "axes fraction"),
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )
        ax.set_title(title, loc="left", fontsize=10, pad=16)
        ax.set_axisbelow(True)
        ax.set_xlabel("Pivot index (1 − cosine similarity)")
        ax.grid(axis="x", visible=False)

    axs[0].set_ylabel("Papers")
    fig.text(
        0.99,
        -0.02,
        f"{len(decided):,} decided papers, PIs with at least {k_closest} prior ICLR papers",
        ha="right",
        fontsize=7.5,
        color=MUTED,
    )
    plt.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(fig_dir / f"pivot_distribution.{extension}", bbox_inches="tight")
    plt.show()


def plot_between_within(between: pd.DataFrame, within: pd.DataFrame, fig_dir: Path) -> None:
    """Plots acceptance rates across pivot quintiles both pooled and within PI."""
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    panels = [
        (axs[0], between, "Pivot index", "Across all papers"),
        (axs[1], within, "Pivot relative to the PI's own average", "Within PI"),
    ]
    for ax, table, xlabel, title in panels:
        ax.fill_between(table["x"], table["low"] * 100, table["high"] * 100, color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(
            table["x"],
            table["mean"] * 100,
            "-o",
            color=BLUE,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
        )
        ax.set(xlabel=xlabel, title=title)
    axs[0].set_ylabel("Papers accepted (%)")
    fig.suptitle("Share of papers accepted, by pivot quintile", x=0.06, ha="left", fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_between_within.png", bbox_inches="tight")
    plt.show()


def plot_coefficients(
    table: pd.DataFrame,
    title: str,
    xlabel: str,
    filename: str,
    fig_dir: Path,
    scale: float = 100,
) -> None:
    """Plots horizontal coefficient estimates and 95% CIs for a model comparison table."""
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(table) + 1.2))
    positions = np.arange(len(table))[::-1]

    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(positions, table["ci_low"] * scale, table["ci_high"] * scale, color=BLUE, linewidth=2)
    ax.plot(
        table["coefficient"] * scale,
        positions,
        "o",
        color=BLUE,
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
    )

    row_labels = [f"{name}\n({format_p(p_value)})" for name, p_value in zip(table.index, table["p_value"])]
    left = min(table["ci_low"].min() * scale, 0)
    right = max(table["ci_high"].max() * scale, 0)
    ax.set_xlim(left - 0.08 * (right - left), right + 0.08 * (right - left))

    ax.set_yticks(positions, row_labels)
    ax.set(xlabel=xlabel, title=title)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    fig.savefig(fig_dir / filename, bbox_inches="tight")
    plt.show()


def plot_tier_interaction(tier_results: dict, tiers: Sequence[str], fig_dir: Path) -> None:
    """Plots pivot slopes by prior-paper tier for acceptance and reviewer score."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    panels = [
        ("Acceptance", 100, "Change in acceptance probability (pp)\nper 1 SD more pivot"),
        ("Score", 1, "Change in mean reviewer score (points)\nper 1 SD more pivot"),
    ]
    positions = np.arange(len(tiers))[::-1]
    for ax, (name, scale, xlabel) in zip(axs, panels):
        _, table, joint_p = tier_results[name]
        slopes = table.loc[list(tiers)]
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.hlines(positions, slopes["ci_low"] * scale, slopes["ci_high"] * scale, color=BLUE, linewidth=2)
        ax.plot(
            slopes["coefficient"] * scale,
            positions,
            "o",
            color=BLUE,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
        )
        ax.set_yticks(positions, [f"{tier}\n({format_p(p)})" for tier, p in zip(tiers, slopes["p_value"])])
        ax.set(xlabel=xlabel, title=f"{name}: all tiers equal? p = {joint_p:.3f}")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(axis="y", visible=False)
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_by_tier.png", bbox_inches="tight")
    plt.show()


def plot_continuous_history_slope(
    plotted: pd.DataFrame,
    show_ticks: Sequence[int],
    interaction_p: float,
    fig_dir: Path,
) -> None:
    """Plots the continuous pivot slope as a function of log prior papers."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.fill_between(plotted.index, plotted["ci_low"], plotted["ci_high"], color=BLUE, alpha=0.15, linewidth=0)
    ax.plot(plotted.index, plotted["slope"], color=BLUE)
    ax.set(
        xscale="log",
        xlabel="Prior ICLR papers of the PI (log scale)",
        ylabel="Change in acceptance probability (pp)\nper 1 SD more pivot",
        title=f"The pivot penalty fades as ICLR history grows ({format_p(interaction_p)})",
    )
    ticks = [t for t in show_ticks if t <= plotted.index.max()]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_by_history.png", bbox_inches="tight")
    plt.show()


def _plot_pi_papers_panel(ax, group: pd.DataFrame, beta: float, title: str) -> None:
    """Draws one PI's accepted/rejected papers against pivot with PI and tier slopes."""
    jitter = np.random.default_rng(0).uniform(-0.04, 0.04, len(group))
    accepted = group["accepted"] == 1
    ax.scatter(group.loc[accepted, "pivot_z"], 1 + jitter[accepted], s=40, color=BLUE, label="accepted")
    ax.scatter(
        group.loc[~accepted, "pivot_z"],
        jitter[~accepted],
        s=40,
        facecolor="white",
        edgecolor=ORANGE,
        linewidth=1.5,
        label="rejected",
    )
    x = np.linspace(group["pivot_z"].min(), group["pivot_z"].max(), 2)
    x_mean, y_mean = group["pivot_z"].mean(), group["accepted"].mean()
    ax.plot(x, y_mean + compute_pi_own_slope(group) * (x - x_mean), color=BLUE, label="this PI's slope")
    ax.plot(x, y_mean + beta * (x - x_mean), color=MUTED, linestyle="--", label="tier coefficient")
    ax.set(title=title, ylim=(-0.15, 1.15), yticks=[0, 1], yticklabels=["rejected", "accepted"])
    ax.grid(axis="y", visible=False)


def plot_one_pi_by_year(
    pi_df: pd.DataFrame,
    tier_names: dict,
    tier_beta: pd.Series,
    fig_dir: Path,
) -> None:
    """Plots a single example PI's decided papers year by year."""
    years = sorted(pi_df["year"].unique())
    fig, axs = plt.subplots(1, len(years), figsize=(3.2 * len(years), 3.2), sharey=True, sharex=True)
    for ax, (year, group) in zip(axs, pi_df.groupby("year")):
        tier = group["prior_tier"].iloc[0]
        _plot_pi_papers_panel(
            ax,
            group,
            tier_beta[tier],
            f"{year}: {tier_names[tier]} tier ({group['n_prior'].iloc[0]} prior)\n"
            f"slope {compute_pi_own_slope(group) * 100:+.0f} pp, tier {tier_beta[tier] * 100:+.1f} pp",
        )
        ax.set_xlabel("Pivot (SD)")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"{pi_df['pi_name'].iloc[0]}: every decided paper as last author", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_one_pi_by_year.png", bbox_inches="tight")
    plt.show()


def plot_three_pis_short_vs_long(
    decided: pd.DataFrame,
    examples: pd.Index,
    tiers: Sequence[str],
    tier_names: dict,
    tier_beta: pd.Series,
    fig_dir: Path,
) -> None:
    """Plots three example PIs in their Short-tier and Long-tier years."""
    low, high = tiers[0], tiers[-1]
    fig, axs = plt.subplots(len(examples), 2, figsize=(9, 9), sharex=True, sharey=True)
    for row, pi_id in enumerate(examples):
        pi_df = decided[decided["pi_id"] == pi_id]
        for col, tier in enumerate([low, high]):
            group = pi_df[pi_df["prior_tier"] == tier]
            years = "–".join(str(y) for y in sorted({group["year"].min(), group["year"].max()}))
            _plot_pi_papers_panel(
                axs[row, col],
                group,
                tier_beta[tier],
                f"{pi_df['pi_name'].iloc[0]}\n{tier_names[tier]} tier, {years}: {len(group)} papers, "
                f"slope {compute_pi_own_slope(group) * 100:+.0f} pp",
            )
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    for ax in axs[-1]:
        ax.set_xlabel("Pivot (SD)")
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_three_pis.png", bbox_inches="tight")
    plt.show()


def plot_gap_by_tier(
    gap_table: pd.DataFrame,
    slopes: pd.DataFrame,
    tiers: Sequence[str],
    tier_names: dict,
    steeper_low: int,
    fig_dir: Path,
) -> None:
    """Plots within-PI accepted-minus-rejected pivot gap and Short-vs-Long PI slopes."""
    low, high = tiers[0], tiers[-1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    positions = np.arange(len(gap_table))

    axs[0].errorbar(
        gap_table["mean"],
        positions[::-1],
        xerr=1.96 * gap_table["sem"],
        fmt="o",
        color=BLUE,
        markersize=8,
        capsize=0,
        linewidth=2,
    )
    axs[0].axvline(0, color=MUTED, linewidth=1)
    axs[0].set_yticks(positions[::-1], [f"{tier}\n{n} PIs" for tier, n in zip(gap_table.index, gap_table["size"])])
    axs[0].set(
        xlabel="Pivot of accepted minus rejected papers,\nsame PI and tier (SD)",
        title="Accepted minus rejected pivot, by tier",
    )
    axs[0].grid(axis="y", visible=False)

    for _, (low_val, high_val) in slopes[[low, high]].iterrows():
        axs[1].plot(
            [0, 1],
            [low_val * 100, high_val * 100],
            color=BLUE if low_val < high_val else ORANGE,
            alpha=0.5,
            marker="o",
            markersize=4,
        )
    axs[1].axhline(0, color=MUTED, linewidth=1)
    axs[1].set_xticks([0, 1], [f"{tier_names[low]} tier", f"{tier_names[high]} tier"])
    axs[1].set(
        xlim=(-0.3, 1.3),
        ylabel="PI's own slope (pp per SD)",
        title=f"Same PI: slope rises in {steeper_low} of {len(slopes)} PIs",
    )
    axs[1].grid(axis="x", visible=False)
    plt.tight_layout()
    fig.savefig(fig_dir / "pivot_gap_by_tier.png", bbox_inches="tight")
    plt.show()


def plot_prediction_auc(auc_table: pd.DataFrame, fig_dir: Path) -> None:
    """Plots out-of-sample AUC bars for predicting 2025 acceptance decisions."""
    fig, ax = plt.subplots(figsize=(6, 3))
    positions = np.arange(len(auc_table))[::-1]
    ax.barh(positions, auc_table["AUC"] - 0.5, left=0.5, height=0.6, color=BLUE)
    for position, auc in zip(positions, auc_table["AUC"]):
        ax.annotate(
            f"{auc:.3f}",
            (auc, position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_yticks(positions, auc_table.index)
    ax.set(
        xlim=(0.5, 0.58),
        xlabel="AUC on 2025 decisions (0.5 = guessing)",
        title="None of the measures predicts decisions well",
    )
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    fig.savefig(fig_dir / "prediction_auc.png", bbox_inches="tight")
    plt.show()
