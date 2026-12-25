"""Publication-style figures for the budget-allocation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import POLICY_LABELS

__all__ = ["plot_allocation_diagnostics", "plot_benchmark_curves"]

COLORS = {
    "swing": "#2563eb",
    "entropy": "#d97706",
    "margin": "#0d9488",
    "random": "#9ca3af",
    "uniform": "#475569",
    "adaptive": "#7c3aed",
}
STYLES = {
    "swing": "-",
    "entropy": "--",
    "margin": "-.",
    "random": ":",
}
MARKERS = {"entropy": "s", "margin": "^", "swing": "o"}
SHORT_NAMES = {"gsm8k": "GSM8K-50", "procedural_math_v1": "ProceduralMath-60"}


def _base_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_benchmark_curves(
    summary: dict[str, Any],
    output_path: str | Path,
    *,
    dpi: int = 200,
) -> Path:
    """Plot accuracy against total generated tokens for every benchmark."""
    _base_style()
    benchmarks = list(summary["benchmarks"].items())
    if not benchmarks:
        raise ValueError("summary has no benchmarks to plot")
    fig, axes = plt.subplots(
        1,
        len(benchmarks),
        figsize=(6.4 * len(benchmarks), 4.7),
        squeeze=False,
    )
    axes_flat = axes[0]
    legend_handles: dict[str, Any] = {}

    for panel_index, (ax, (benchmark, result)) in enumerate(zip(axes_flat, benchmarks)):
        uniform = result["uniform"]
        x_uniform = np.asarray([point["tokens"] for point in uniform]) / 1000.0
        y_uniform = np.asarray([point["accuracy"] for point in uniform]) * 100.0
        (uniform_line,) = ax.plot(
            x_uniform,
            y_uniform,
            color=COLORS["uniform"],
            linestyle="--",
            marker="o",
            markersize=4.2,
            linewidth=1.6,
            label="Uniform self-consistency (N=1..K)",
            zorder=2,
        )
        legend_handles["uniform"] = uniform_line
        single_scatter = ax.scatter(
            x_uniform[0],
            y_uniform[0],
            marker="*",
            s=130,
            color="#111827",
            zorder=6,
            label="Single sample (N=1)",
        )
        legend_handles["single"] = single_scatter

        adaptive = result["adaptive"]
        adaptive_scatter = ax.scatter(
            np.asarray([point["tokens"] for point in adaptive]) / 1000.0,
            np.asarray([point["accuracy"] for point in adaptive]) * 100.0,
            marker="X",
            s=34,
            color=COLORS["adaptive"],
            alpha=0.85,
            zorder=4,
            label="Adaptive consensus (per problem)",
        )
        legend_handles["adaptive"] = adaptive_scatter

        # Plot ablations first so the primary curve sits on top.
        for policy in ("random", "margin", "entropy", "swing"):
            points = result["budget"][policy]
            x = np.asarray([point["tokens"] for point in points]) / 1000.0
            y = np.asarray([point["accuracy"] for point in points]) * 100.0
            if policy == "random":
                (line,) = ax.plot(
                    x,
                    y,
                    color=COLORS[policy],
                    linestyle=STYLES[policy],
                    linewidth=1.5,
                    marker=".",
                    markersize=4,
                    label="Budgeted random",
                    zorder=1,
                )
            else:
                if policy == "swing":
                    ci_low = np.asarray([point["ci_low"] for point in points]) * 100.0
                    ci_high = np.asarray([point["ci_high"] for point in points]) * 100.0
                    ax.fill_between(
                        x,
                        ci_low,
                        ci_high,
                        color=COLORS[policy],
                        alpha=0.14,
                        linewidth=0,
                        zorder=1,
                    )
                (line,) = ax.plot(
                    x,
                    y,
                    color=COLORS[policy],
                    linestyle=STYLES[policy],
                    marker=MARKERS[policy],
                    markersize=3.6 if policy != "swing" else 4.4,
                    linewidth=2.4 if policy == "swing" else 1.7,
                    label=POLICY_LABELS[policy],
                    zorder=5 if policy == "swing" else 3,
                )
            legend_handles[policy] = line

        letter = "abcdefghijklmnopqrstuvwxyz"[panel_index]
        ax.set_title(f"({letter}) {result['display_name']}  |  n = {result['n_problems']}")
        ax.set_xlabel("Total generated tokens (thousands)")
        if panel_index == 0:
            ax.set_ylabel("Exact-match accuracy (%)")
        ax.grid(axis="both", color="#e5e7eb", linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)

        all_y = np.concatenate(
            [
                y_uniform,
                np.asarray([point["accuracy"] for point in adaptive]) * 100.0,
                np.asarray([point["accuracy"] for point in result["budget"]["swing"]]) * 100.0,
            ]
        )
        y_top = min(100.0, max(10.0, float(all_y.max()) + 8.0))
        ax.set_ylim(0.0, y_top)
        all_x = np.concatenate(
            [x_uniform, np.asarray([point["tokens"] for point in result["budget"]["swing"]]) / 1000.0]
        )
        ax.set_xlim(0.0, float(all_x.max()) * 1.04)

    order = ["uniform", "single", "adaptive", "random", "margin", "entropy", "swing"]
    keys = [key for key in order if key in legend_handles]
    fig.legend(
        [legend_handles[key] for key in keys],
        [POLICY_LABELS[key] for key in keys],
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=1.4,
        handlelength=2.4,
    )
    fig.tight_layout(rect=(0.0, 0.135, 1.0, 1.0), w_pad=2.2)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_allocation_diagnostics(
    summary: dict[str, Any],
    output_path: str | Path,
    *,
    dpi: int = 200,
) -> Path:
    """Plot where extra samples go and how accuracy changes by initial agreement."""
    _base_style()
    benchmarks = [
        (name, result)
        for name, result in summary["benchmarks"].items()
        if result.get("allocation") is not None
    ]
    if not benchmarks:
        raise ValueError("summary has no allocation diagnostics to plot")

    groups = ["unanimous", "contested"]
    group_labels = ["First two agree", "First two disagree"]
    group_colors = ["#94a3b8", "#2563eb"]

    rows = len(benchmarks)
    fig, axes = plt.subplots(rows, 2, figsize=(11.2, 3.8 * rows), squeeze=False)
    positions = np.arange(len(groups))
    width = 0.36

    for row_index, (benchmark, result) in enumerate(benchmarks):
        allocation = result["allocation"]
        short_name = SHORT_NAMES.get(benchmark, result["display_name"])
        ax_share = axes[row_index, 0]
        ax_accuracy = axes[row_index, 1]

        problem_share = [allocation["problem_share"].get(group) or 0.0 for group in groups]
        extra_share = [allocation["extra_sample_share"].get(group) or 0.0 for group in groups]

        bars_problem = ax_share.bar(
            positions - width / 2,
            problem_share,
            width,
            color="#cbd5e1",
            edgecolor="#64748b",
            linewidth=0.7,
            label="Share of test problems",
        )
        bars_extra = ax_share.bar(
            positions + width / 2,
            extra_share,
            width,
            color=[group_colors[0], group_colors[1]],
            edgecolor="#1f2937",
            linewidth=0.6,
            label="Share of extra samples",
        )
        for bars in (bars_problem, bars_extra):
            for bar in bars:
                height = bar.get_height()
                ax_share.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.02,
                    f"{height * 100:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax_share.set_xticks(positions, group_labels)
        ax_share.set_ylim(0.0, 1.12)
        ax_share.set_ylabel("Share of test set / extra samples")
        policy_label = POLICY_LABELS.get(allocation["policy"], allocation["policy"])
        letter = "abcdefghijklmnopqrstuvwxyz"[2 * row_index]
        ax_share.set_title(
            f"({letter}) {short_name}: extra samples at 50% budget"
        )
        ax_share.set_xlabel(f"Allocation policy: {policy_label}", fontsize=8.5, color="#4b5563")
        ax_share.grid(axis="y", color="#e5e7eb", linewidth=0.7)
        ax_share.set_axisbelow(True)
        ax_share.legend(loc="upper right", frameon=False, fontsize=8.5)

        base = [100.0 * (allocation["base_accuracy"].get(group) or 0.0) for group in groups]
        half = [100.0 * (allocation["half_budget_accuracy"].get(group) or 0.0) for group in groups]
        bars_base = ax_accuracy.bar(
            positions - width / 2,
            base,
            width,
            color="#cbd5e1",
            edgecolor="#64748b",
            linewidth=0.7,
            label="Two-sample prior",
        )
        bars_half = ax_accuracy.bar(
            positions + width / 2,
            half,
            width,
            color=[group_colors[0], group_colors[1]],
            edgecolor="#1f2937",
            linewidth=0.6,
            label="After budget allocation",
        )
        for group, bars, values in (("base", bars_base, base), ("half", bars_half, half)):
            del group
            for bar, value in zip(bars, values):
                ax_accuracy.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 1.5,
                    f"{value:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax_accuracy.set_xticks(positions, group_labels)
        ax_accuracy.set_ylim(0.0, min(112.0, max(20.0, max(base + half) + 14.0)))
        ax_accuracy.set_ylabel("Exact-match accuracy (%)")
        letter = "abcdefghijklmnopqrstuvwxyz"[2 * row_index + 1]
        ax_accuracy.set_title(
            f"({letter}) {short_name}: accuracy by initial agreement"
        )
        ax_accuracy.grid(axis="y", color="#e5e7eb", linewidth=0.7)
        ax_accuracy.set_axisbelow(True)
        ax_accuracy.legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.tight_layout(h_pad=1.8, w_pad=2.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path
