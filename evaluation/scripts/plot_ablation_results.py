"""
Generate publication-quality evaluation plots for the ECE Vector Pipeline Retrieval Ablation Study.
Plots are saved to docs/research/figures/
"""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "retrieval_ablation_results.json"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "research" / "figures"


def load_data():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def plot_chunking_comparison(data):
    """Plot 1: Chunking Strategy Comparison under Dense Vector Retrieval."""
    target_modes = [d for d in data if d["mode"] == "dense"]
    
    # Sort order: 1500_300, markdown_headers, slide_level
    order = ["oop_1500_300", "oop_markdown_headers", "oop_slide_level"]
    labels = ["Fixed Sliding\n(1500 / 300)", "Hierarchical Markdown\n(pyMuPDF4LLM)", "Slide-by-Slide\n(1 Slide = 1 Chunk)"]
    
    r1 = []
    r3 = []
    r5 = []
    mrr = []
    
    for subj in order:
        entry = next((d for d in target_modes if d["subject_id"] == subj), None)
        if entry:
            r1.append(entry["recall_at_1"] * 100)
            r3.append(entry["recall_at_3"] * 100)
            r5.append(entry["recall_at_5"] * 100)
            mrr.append(entry["mrr"] * 100)
        else:
            r1.append(0); r3.append(0); r5.append(0); mrr.append(0)

    x = np.arange(len(labels))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    rects1 = ax.bar(x - 1.5 * width, r1, width, label='Recall@1', color='#3b82f6', edgecolor='#1d4ed8')
    rects2 = ax.bar(x - 0.5 * width, r3, width, label='Recall@3', color='#10b981', edgecolor='#047857')
    rects3 = ax.bar(x + 0.5 * width, r5, width, label='Recall@5', color='#f59e0b', edgecolor='#b45309')
    rects4 = ax.bar(x + 1.5 * width, mrr, width, label='MRR', color='#8b5cf6', edgecolor='#6d28d9')

    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Impact of Chunking Strategy on Retrieval Performance (Dense Vector Search)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight='semibold')
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=11)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Attach value labels
    for rects in [rects1, rects2, rects3, rects4]:
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}%',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "1_chunking_comparison.png", dpi=300)
    plt.close()
    print("Saved: 1_chunking_comparison.png")


def plot_retrieval_modes(data):
    """Plot 2: Retrieval Mode Comparison on Slide-Level Chunks."""
    slide_data = [d for d in data if d["subject_id"] == "oop_slide_level"]
    mode_order = ["dense", "sparse", "hybrid", "hybrid_rerank"]
    mode_labels = ["Dense Vector\n(Gemini 1536d)", "Sparse Lexical\n(BM25Okapi)", "Hybrid Fusion\n(Weighted RRF)", "Cross-Encoder\n(FlashRank)"]
    
    r1 = []
    r3 = []
    r5 = []
    text_r3 = []
    
    for mode in mode_order:
        entry = next((d for d in slide_data if d["mode"] == mode), None)
        if entry:
            r1.append(entry["recall_at_1"] * 100)
            r3.append(entry["recall_at_3"] * 100)
            r5.append(entry["recall_at_5"] * 100)
            text_r3.append(entry.get("text_sufficient_r3", 0) * 100)
        else:
            r1.append(0); r3.append(0); r5.append(0); text_r3.append(0)

    x = np.arange(len(mode_labels))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    rects1 = ax.bar(x - 1.5 * width, r1, width, label='Overall Recall@1', color='#6366f1', edgecolor='#4338ca')
    rects2 = ax.bar(x - 0.5 * width, r3, width, label='Overall Recall@3', color='#0ea5e9', edgecolor='#0284c7')
    rects3 = ax.bar(x + 0.5 * width, text_r3, width, label='Text-Sufficient Recall@3', color='#10b981', edgecolor='#047857')
    rects4 = ax.bar(x + 1.5 * width, r5, width, label='Overall Recall@5', color='#f97316', edgecolor='#c2410c')

    ax.set_ylabel('Recall (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Ablation of Retrieval Paradigms on Slide-by-Slide Corpus (50 Questions)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=11, fontweight='semibold')
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=10, loc='upper right')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    for rects in [rects1, rects2, rects3, rects4]:
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}%',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "2_retrieval_modes_comparison.png", dpi=300)
    plt.close()
    print("Saved: 2_retrieval_modes_comparison.png")


def plot_category_breakdown(data):
    """Plot 3: Category Breakdown on Slide-Level Dense Retrieval."""
    slide_dense = next((d for d in data if d["subject_id"] == "oop_slide_level" and d["mode"] == "dense"), None)
    if not slide_dense:
        return
    
    cats = slide_dense.get("category_breakdown", {})
    categories = list(cats.keys())
    
    # Sort by Recall@3 rate descending
    categories.sort(key=lambda c: cats[c]["r3_rate"], reverse=True)
    
    r1_rates = [cats[c]["r1_rate"] * 100 for c in categories]
    r3_rates = [cats[c]["r3_rate"] * 100 for c in categories]
    counts = [cats[c]["count"] for c in categories]
    
    cat_display = [f"{c}\n(N={cnt})" for c, cnt in zip(categories, counts)]
    
    y = np.arange(len(categories))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    
    bars2 = ax.barh(y - height/2, r3_rates, height, label='Recall@3 (%)', color='#10b981', edgecolor='#047857')
    bars1 = ax.barh(y + height/2, r1_rates, height, label='Recall@1 (%)', color='#3b82f6', edgecolor='#1d4ed8')

    ax.set_xlabel('Retrieval Accuracy (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Dense Vector Retrieval Accuracy Across Question Categories (Slide-Level)', fontsize=13, fontweight='bold', pad=15)
    ax.set_yticks(y)
    ax.set_yticklabels(cat_display, fontsize=10, fontweight='semibold')
    ax.invert_yaxis()  # Highest on top
    ax.set_xlim(0, 110)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=11, loc='lower right')
    ax.grid(axis='x', linestyle='--', alpha=0.7)

    # Attach labels to bars
    for bars in [bars1, bars2]:
        for bar in bars:
            width = bar.get_width()
            ax.annotate(f'{width:.1f}%',
                        xy=(width, bar.get_y() + bar.get_height() / 2),
                        xytext=(5, 0),
                        textcoords="offset points",
                        ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "3_category_breakdown.png", dpi=300)
    plt.close()
    print("Saved: 3_category_breakdown.png")


def plot_latency_recall_frontier(data):
    """Plot 4: Latency vs Recall@3 Pareto Trade-Off."""
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    
    markers = {"dense": "o", "sparse": "^", "hybrid": "s", "hybrid_rerank": "D"}
    colors = {"oop_1500_300": "#ef4444", "oop_markdown_headers": "#f59e0b", "oop_slide_level": "#10b981"}
    labels = {
        "oop_1500_300": "Fixed 1500/300",
        "oop_markdown_headers": "Hierarchical Markdown",
        "oop_slide_level": "Slide-by-Slide"
    }

    for d in data:
        subj = d["subject_id"]
        mode = d["mode"]
        lat = d["avg_latency_ms"]
        r3 = d["recall_at_3"] * 100
        
        c = colors.get(subj, "#6b7280")
        m = markers.get(mode, "o")
        
        size = 140 if subj == "oop_slide_level" else 90
        ax.scatter(lat, r3, color=c, marker=m, s=size, edgecolors='#1e293b', linewidths=1.2, zorder=4)
        
        # Annotate notable points
        if subj == "oop_slide_level":
            txt = f"{mode}\n({lat:.1f}ms, {r3:.0f}%)"
            offset = (10, -5) if mode == "hybrid" else (10, 5)
            if mode == "hybrid_rerank":
                offset = (-85, -20)
            ax.annotate(txt, xy=(lat, r3), xytext=offset, textcoords="offset points",
                        fontsize=9, fontweight='bold', color='#0f172a',
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#10b981", alpha=0.85))

    ax.set_xscale('log')
    ax.set_xlabel('Average Query Latency (ms) — Log Scale', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Recall@3 (%)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Efficiency Frontier: Latency vs Recall@3 Across 12 Pipeline Configurations', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim(10, 95)
    ax.set_xlim(2, 8000)
    ax.grid(True, which="both", ls="--", alpha=0.6)

    # Custom legend for Chunking
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Slide-by-Slide (Proposed Baseline)', markerfacecolor='#10b981', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Fixed Sliding (1500/300)', markerfacecolor='#ef4444', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Hierarchical Markdown', markerfacecolor='#f59e0b', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Dense Vector', markerfacecolor='#6b7280', markersize=8),
        Line2D([0], [0], marker='^', color='w', label='Sparse BM25', markerfacecolor='#6b7280', markersize=8),
        Line2D([0], [0], marker='s', color='w', label='Hybrid RRF', markerfacecolor='#6b7280', markersize=8),
        Line2D([0], [0], marker='D', color='w', label='Cross-Encoder Rerank', markerfacecolor='#6b7280', markersize=8),
    ]
    ax.legend(handles=legend_elements, loc='lower left', frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "4_latency_recall_frontier.png", dpi=300)
    plt.close()
    print("Saved: 4_latency_recall_frontier.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    print(f"Loaded {len(data)} benchmark records.")
    plot_chunking_comparison(data)
    plot_retrieval_modes(data)
    plot_category_breakdown(data)
    plot_latency_recall_frontier(data)
    print("All plots generated successfully!")


if __name__ == "__main__":
    main()
