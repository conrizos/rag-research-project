"""
ECE Lecture RAG — Chunking Strategy Visualization Suite
======================================================
Generates publication-quality charts illustrating the chunking benchmark metrics:
  1. Chart 1: Grouped Bar Chart (Recall@1, Recall@3, Recall@5, MRR)
  2. Chart 2: Difficulty × Strategy Heatmap (Recall@3)
  3. Chart 3: Category × Strategy Performance Heatmap
  4. Chart 4: Efficiency Frontier (Index Size vs Recall@3 & MRR)
  5. Dashboard: 2x2 Unified Summary Dashboard
"""

import json
import os
import sys
import tempfile
from pathlib import Path

# Silence writable directory warning on Windows
os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "mpl_cache")

import matplotlib.pyplot as plt
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

RESULTS_PATH = Path("evaluation/results/chunking_benchmark_results.json")
PLOTS_DIR = Path("docs/research/figures")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Set global matplotlib style
plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica"],
    "font.family": "sans-serif",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 1.0,
    "grid.color": "#E5E5E5",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.autolayout": False,
})

STRATEGY_LABELS = {
    "oop_500_100": "500 / 100\n(Sub-slide)",
    "oop_1000_200": "1000 / 200\n(1-Slide Baseline)",
    "oop_1500_300": "1500 / 300\n(Continuous - Best)",
    "oop_2000_400": "2000 / 400\n(Continuous Stream)",
}

SHORT_LABELS = [
    "500 / 100",
    "1000 / 200\n(Baseline)",
    "1500 / 300\n(Best: 86.0%)",
    "2000 / 400",
]

CHUNK_COUNTS = {
    "oop_500_100": 420,
    "oop_1000_200": 360,
    "oop_1500_300": 87,
    "oop_2000_400": 65,
}


def load_data():
    with open(RESULTS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {item["strategy_id"]: item for item in data}


def plot_chart1_grouped_bars(data, output_path):
    """Chart 1: Grouped Bar Chart of Core Retrieval Metrics."""
    strategies = ["oop_500_100", "oop_1000_200", "oop_1500_300", "oop_2000_400"]
    x = np.arange(len(strategies))
    width = 0.22

    r1 = [data[s]["recall@1"] * 100 for s in strategies]
    r3 = [data[s]["recall@3"] * 100 for s in strategies]
    mrr = [data[s]["mrr"] * 100 for s in strategies]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)

    color_r1 = "#4A90E2"  # Muted Blue
    color_r3 = "#2A9D8F"  # Emerald Teal
    color_mrr = "#F4A261"  # Warm Amber

    rects1 = ax.bar(x - width, r1, width, label="Recall@1 (Top-1 Hit %)", color=color_r1, edgecolor="#333333", linewidth=0.6, zorder=3)
    rects2 = ax.bar(x, r3, width, label="Recall@3 (Top-3 Hit %)", color=color_r3, edgecolor="#333333", linewidth=0.6, zorder=3)
    rects3 = ax.bar(x + width, mrr, width, label="MRR (Mean Reciprocal Rank × 100)", color=color_mrr, edgecolor="#333333", linewidth=0.6, zorder=3)

    # Add direct percentage labels on top of bars
    def autolabel(rects, is_mrr=False):
        for rect in rects:
            h = rect.get_height()
            txt = f"{h/100:.3f}" if is_mrr else f"{h:.1f}%"
            ax.annotate(
                txt,
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold" if (h > 80 or (is_mrr and h > 75)) else "normal",
                color="#1E293B",
            )

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3, is_mrr=True)

    # Highlight winner annotation
    ax.annotate(
        "Performance Peak [WINNER]\n86.0% Recall@3 | 0.812 MRR",
        xy=(2, 86.0),
        xytext=(2, 97.0),
        arrowprops=dict(facecolor="#2A9D8F", shrink=0.08, width=1.8, headwidth=7),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#155724",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor="#2A9D8F", alpha=0.9),
        zorder=5,
    )

    # Semantic Dilution Callout
    ax.annotate(
        "Semantic Dilution Drop\n(-16.0% Recall@3)",
        xy=(3, 70.0),
        xytext=(3, 85.0),
        arrowprops=dict(facecolor="#E63946", shrink=0.08, width=1.8, headwidth=7),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#721C24",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFEBEE", edgecolor="#E63946", alpha=0.9),
        zorder=5,
    )

    ax.set_title("Retrieval Performance across Chunking Configurations (50 Queries)", fontsize=14, fontweight="bold", pad=16)
    ax.set_xlabel("Chunking Strategy (Characters / Overlap)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS, fontsize=10)
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.xaxis.grid(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=9.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✓ Saved Chart 1 to {output_path}")


def plot_chart2_difficulty_heatmap(data, output_path):
    """Chart 2: Difficulty × Strategy Heatmap (Recall@3)."""
    strategies = ["oop_500_100", "oop_1000_200", "oop_1500_300", "oop_2000_400"]
    difficulties = ["Easy", "Medium", "Hard"]

    matrix = np.zeros((len(difficulties), len(strategies)))
    for j, s in enumerate(strategies):
        for i, d in enumerate(difficulties):
            matrix[i, j] = data[s]["difficulty_breakdown"][d]["recall@3"] * 100

    fig, ax = plt.subplots(figsize=(9.2, 5.5), dpi=300)

    # Colormap: coolwarm / YlGnBu
    cmap = plt.cm.YlGnBu
    im = ax.imshow(matrix, cmap=cmap, vmin=55, vmax=98, aspect="auto")

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.ax.set_ylabel("Recall@3 (%)", rotation=-90, va="bottom", fontsize=10, fontweight="bold")

    # Ticks & labels
    ax.set_xticks(np.arange(len(strategies)))
    ax.set_yticks(np.arange(len(difficulties)))
    ax.set_xticklabels(SHORT_LABELS, fontsize=10.5, fontweight="bold")
    ax.set_yticklabels(
        [f"Easy\n(n=13)", f"Medium\n(n=22)", f"Hard\n(n=15)"],
        fontsize=10.5,
        fontweight="bold"
    )

    # Loop over data dimensions and create text annotations
    for i in range(len(difficulties)):
        for j in range(len(strategies)):
            val = matrix[i, j]
            color = "white" if val > 80 else "#1E293B"
            is_peak = (i == 2 and j == 2)  # Hard + 1500
            prefix = "[BEST] " if is_peak else ""
            txt = ax.text(
                j, i, f"{prefix}{val:.1f}%",
                ha="center", va="center",
                color=color,
                fontsize=11.5,
                fontweight="bold" if is_peak else "semibold"
            )
            if is_peak:
                # Add highlighting box around peak
                rect = plt.Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, edgecolor="#E63946", linewidth=2.5)
                ax.add_patch(rect)

    ax.set_title("Recall@3 by Question Difficulty across Chunking Strategies", fontsize=13.5, fontweight="bold", pad=15)
    ax.set_xlabel("Strategy Configuration", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Question Difficulty Tier", fontsize=11, fontweight="bold", labelpad=10)

    # Explanation callout
    fig.text(
        0.5, 0.015,
        "Key Insight: 1500 / 300 achieves 93.3% on Hard questions (vs 66.7% for Baseline) by merging class declarations with implementation slides.",
        ha="center", fontsize=8.8, style="italic", color="#475569"
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✓ Saved Chart 2 to {output_path}")


def plot_chart3_category_heatmap(data, output_path):
    """Chart 3: Category Breakdown Heatmap (Recall@3)."""
    strategies = ["oop_500_100", "oop_1000_200", "oop_1500_300", "oop_2000_400"]
    categories = [
        "Code / Syntax",
        "Conceptual",
        "Definition",
        "Multi-concept",
        "Comparison",
        "Application",
    ]

    matrix = np.zeros((len(categories), len(strategies)))
    for j, s in enumerate(strategies):
        for i, c in enumerate(categories):
            matrix[i, j] = data[s]["category_breakdown"].get(c, {}).get("recall@3", 0.0) * 100

    fig, ax = plt.subplots(figsize=(9.8, 6.2), dpi=300)
    im = ax.imshow(matrix, cmap=plt.cm.Blues, vmin=50, vmax=100, aspect="auto")

    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.ax.set_ylabel("Recall@3 (%)", rotation=-90, va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(len(strategies)))
    ax.set_yticks(np.arange(len(categories)))
    ax.set_xticklabels(SHORT_LABELS, fontsize=10, fontweight="bold")
    ax.set_yticklabels(
        [
            f"Code / Syntax (n=14)",
            f"Conceptual (n=16)",
            f"Definition (n=9)",
            f"Multi-concept (n=6)",
            f"Comparison (n=2)",
            f"Application (n=2)",
        ],
        fontsize=10,
        fontweight="bold"
    )

    for i in range(len(categories)):
        for j in range(len(strategies)):
            val = matrix[i, j]
            color = "white" if val > 80 else "#1E293B"
            ax.text(
                j, i, f"{val:.1f}%",
                ha="center", va="center",
                color=color,
                fontsize=10.5,
                fontweight="bold" if val >= 90 else "normal"
            )

    ax.set_title("Recall@3 Breakdown by Question Category", fontsize=13.5, fontweight="bold", pad=15)
    ax.set_xlabel("Strategy Configuration", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Category", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✓ Saved Chart 3 to {output_path}")


def plot_chart4_efficiency_frontier(data, output_path):
    """Chart 4: Index Efficiency Frontier (Chunk Count vs Recall@3 & MRR)."""
    strategies = ["oop_500_100", "oop_1000_200", "oop_1500_300", "oop_2000_400"]
    labels = ["500 / 100", "1000 / 200 (Baseline)", "1500 / 300 (Winner ⭐)", "2000 / 400"]
    
    counts = [CHUNK_COUNTS[s] for s in strategies]
    r3 = [data[s]["recall@3"] * 100 for s in strategies]
    mrr = [data[s]["mrr"] * 100 for s in strategies]

    fig, ax1 = plt.subplots(figsize=(9.6, 5.8), dpi=300)

    color_r3 = "#2A9D8F"
    color_mrr = "#E76F51"

    # Plot lines with markers
    l1 = ax1.plot(counts, r3, marker="o", markersize=9, color=color_r3, linewidth=2.5, label="Recall@3 (%)", zorder=3)
    l2 = ax1.plot(counts, mrr, marker="s", markersize=9, color=color_mrr, linewidth=2.5, linestyle="--", label="MRR × 100", zorder=3)

    # Invert x-axis so moving right = smaller/more efficient database index
    ax1.set_xlabel("Database Chunk Count (Total Chunks across 10 Lectures)", fontsize=11, fontweight="bold", labelpad=10)
    ax1.set_ylabel("Retrieval Score (%)", fontsize=11, fontweight="bold", color="#1E293B")
    ax1.set_ylim(60, 95)

    # Add point annotations
    for idx, (c, r, m, lbl) in enumerate(zip(counts, r3, mrr, labels)):
        offset_y = 2.5 if idx != 2 else 3.5
        ax1.annotate(
            f"{lbl}\n({c} chunks | R@3: {r:.1f}%)",
            xy=(c, r),
            xytext=(c, r + offset_y),
            ha="center",
            fontsize=8.5,
            fontweight="bold" if "Winner" in lbl else "normal",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CCCCCC", alpha=0.9),
            zorder=4
        )

    # Highlight optimal Pareto sweet spot
    ax1.scatter([87], [86.0], s=250, facecolors="none", edgecolors="#2A9D8F", linewidth=2.5, zorder=5)

    ax1.set_title("Efficiency Frontier: Index Footprint vs Retrieval Quality", fontsize=13.5, fontweight="bold", pad=15)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#DDDDDD", fontsize=10)

    # Reverse x axis so smaller index is on the right
    ax1.invert_xaxis()

    fig.text(
        0.5, 0.015,
        "Observation: 1500 / 300 delivers highest recall while reducing database chunk count by 75% (87 vs 360 chunks).",
        ha="center", fontsize=8.8, style="italic", color="#475569"
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✓ Saved Chart 4 to {output_path}")


def plot_unified_dashboard(data, output_path):
    """Unified 2x2 Publication-Grade Dashboard."""
    strategies = ["oop_500_100", "oop_1000_200", "oop_1500_300", "oop_2000_400"]
    x = np.arange(len(strategies))

    fig = plt.figure(figsize=(16, 12), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    # --- PANEL 1: Grouped Bars ---
    ax1 = fig.add_subplot(gs[0, 0])
    width = 0.22
    r1 = [data[s]["recall@1"] * 100 for s in strategies]
    r3 = [data[s]["recall@3"] * 100 for s in strategies]
    mrr = [data[s]["mrr"] * 100 for s in strategies]

    ax1.bar(x - width, r1, width, label="Recall@1", color="#4A90E2", edgecolor="#333", linewidth=0.5, zorder=3)
    ax1.bar(x, r3, width, label="Recall@3", color="#2A9D8F", edgecolor="#333", linewidth=0.5, zorder=3)
    ax1.bar(x + width, mrr, width, label="MRR × 100", color="#F4A261", edgecolor="#333", linewidth=0.5, zorder=3)

    for i in range(len(strategies)):
        ax1.text(x[i] - width, r1[i] + 1.2, f"{r1[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")
        ax1.text(x[i], r3[i] + 1.2, f"{r3[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")
        ax1.text(x[i] + width, mrr[i] + 1.2, f"{mrr[i]:.0f}%", ha="center", fontsize=8, fontweight="bold")

    ax1.set_title("A. Core Retrieval Metrics (50 Queries)", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(SHORT_LABELS, fontsize=8.5)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="upper left")

    # --- PANEL 2: Difficulty Heatmap ---
    ax2 = fig.add_subplot(gs[0, 1])
    diffs = ["Easy", "Medium", "Hard"]
    diff_matrix = np.zeros((len(diffs), len(strategies)))
    for j, s in enumerate(strategies):
        for i, d in enumerate(diffs):
            diff_matrix[i, j] = data[s]["difficulty_breakdown"][d]["recall@3"] * 100

    im2 = ax2.imshow(diff_matrix, cmap=plt.cm.YlGnBu, vmin=55, vmax=98, aspect="auto")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.03)
    cbar2.ax.set_ylabel("Recall@3 (%)", fontsize=9)

    ax2.set_xticks(x)
    ax2.set_yticks(np.arange(len(diffs)))
    ax2.set_xticklabels(SHORT_LABELS, fontsize=8.5)
    ax2.set_yticklabels(diffs, fontsize=9, fontweight="bold")
    ax2.set_title("B. Recall@3 by Question Difficulty", fontsize=12, fontweight="bold")

    for i in range(len(diffs)):
        for j in range(len(strategies)):
            val = diff_matrix[i, j]
            col = "white" if val > 80 else "black"
            ax2.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontsize=9.5, fontweight="bold")

    # --- PANEL 3: Category Heatmap ---
    ax3 = fig.add_subplot(gs[1, 0])
    cats = ["Code / Syntax", "Conceptual", "Definition", "Multi-concept"]
    cat_matrix = np.zeros((len(cats), len(strategies)))
    for j, s in enumerate(strategies):
        for i, c in enumerate(cats):
            cat_matrix[i, j] = data[s]["category_breakdown"][c]["recall@3"] * 100

    im3 = ax3.imshow(cat_matrix, cmap=plt.cm.Blues, vmin=55, vmax=100, aspect="auto")
    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.04, pad=0.03)
    cbar3.ax.set_ylabel("Recall@3 (%)", fontsize=9)

    ax3.set_xticks(x)
    ax3.set_yticks(np.arange(len(cats)))
    ax3.set_xticklabels(SHORT_LABELS, fontsize=8.5)
    ax3.set_yticklabels(cats, fontsize=9, fontweight="bold")
    ax3.set_title("C. Recall@3 by Question Category", fontsize=12, fontweight="bold")

    for i in range(len(cats)):
        for j in range(len(strategies)):
            val = cat_matrix[i, j]
            col = "white" if val > 80 else "black"
            ax3.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontsize=9.5, fontweight="bold")

    # --- PANEL 4: Efficiency Frontier ---
    ax4 = fig.add_subplot(gs[1, 1])
    counts = [CHUNK_COUNTS[s] for s in strategies]
    r3_vals = [data[s]["recall@3"] * 100 for s in strategies]
    mrr_vals = [data[s]["mrr"] * 100 for s in strategies]

    ax4.plot(counts, r3_vals, marker="o", markersize=8, color="#2A9D8F", linewidth=2.2, label="Recall@3 (%)", zorder=3)
    ax4.plot(counts, mrr_vals, marker="s", markersize=8, color="#E76F51", linewidth=2.2, linestyle="--", label="MRR × 100", zorder=3)

    for c, r, lbl in zip(counts, r3_vals, ["500", "1000", "1500 (Best)", "2000"]):
        ax4.annotate(
            f"{lbl} ({c} chunks)",
            xy=(c, r),
            xytext=(c, r + 2.5),
            ha="center",
            fontsize=8,
            fontweight="bold" if "Best" in lbl else "normal",
        )

    ax4.set_title("D. Index Efficiency (Total Chunks vs Score)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Total Chunks in Supabase (10 Lectures)", fontsize=9.5, fontweight="bold")
    ax4.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    ax4.set_ylim(60, 95)
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(fontsize=8.5, loc="lower left")
    ax4.invert_xaxis()

    fig.suptitle(
        "ECE Lecture RAG — Chunking Strategy Benchmark Summary Dashboard",
        fontsize=16,
        fontweight="bold",
        y=0.98
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved Unified Dashboard to {output_path}")


def main():
    print("Loading benchmark results...")
    data = load_data()

    print("Generating charts...")
    plot_chart1_grouped_bars(data, PLOTS_DIR / "chart1_retrieval_metrics_by_chunk_size.png")
    plot_chart2_difficulty_heatmap(data, PLOTS_DIR / "chart2_difficulty_heatmap.png")
    plot_chart3_category_heatmap(data, PLOTS_DIR / "chart3_category_heatmap.png")
    plot_chart4_efficiency_frontier(data, PLOTS_DIR / "chart4_efficiency_frontier.png")
    plot_unified_dashboard(data, PLOTS_DIR / "benchmark_summary_dashboard.png")

    print("\nAll 5 visual charts successfully generated in:")
    print(f"  {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
