# ECE Lecture RAG: Chunking Strategy Benchmark Report

**Date:** 2026-11-21 11:33:52
**Embedding Model:** Google Gemini (`gemini-embedding-2`, 1536-dimensional)
**Evaluation Dataset:** 50 Curated Questions & Verbatim Evidence Anchors

---

## 1. Executive Summary & Recommendation

This is the earlier chunking-only experiment. Its `oop_1500_300` result is retained as a historical finding; the later 12-configuration ablation report evaluates the final slide-level baseline and should be read for the current system recommendation.

> [!IMPORTANT]
> **Winning Strategy: `oop_1500_300`**  
> - **Recall@3:** 86.0% (Questions where relevant chunk appears in top-3)  
> - **MRR:** 0.8117  
> - **Recall@1:** 76.0% (Direct top-1 hit rate)  
> - **Top-1 Cosine Similarity:** 0.6904

---

## 2. Comparative Performance Matrix

| Chunking Strategy | Chunk Size / Overlap | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Sim (Top 1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `oop_500_100` | 500 chars / 100 overlap (Sub-slide) | 66.0% | **80.0%** | 84.0% | **0.7267** | 0.7287 |
| `oop_1000_200` | 1000 chars / 200 overlap (1-Slide Baseline) | 64.0% | **82.0%** | 86.0% | **0.7267** | 0.7280 |
| `oop_1500_300` ⭐ | 1500 chars / 300 overlap (Continuous cross-page) | 76.0% | **86.0%** | 88.0% | **0.8117** | 0.6904 |
| `oop_2000_400` | 2000 chars / 400 overlap (Continuous cross-page) | 58.0% | **70.0%** | 70.0% | **0.6367** | 0.6812 |

---

## 3. Breakdown by Question Category (Recall@3)

| Strategy | Application | Code / Syntax | Comparison | Conceptual | Conceptual / Logic | Definition | Multi-concept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oop_500_100` | 100.0% | 78.6% | 100.0% | 68.8% | 100.0% | 100.0% | 66.7% |
| `oop_1000_200` | 100.0% | 78.6% | 100.0% | 75.0% | 100.0% | 100.0% | 66.7% |
| `oop_1500_300` | 100.0% | 92.9% | 100.0% | 75.0% | 0.0% | 88.9% | 100.0% |
| `oop_2000_400` | 100.0% | 78.6% | 100.0% | 62.5% | 0.0% | 55.6% | 83.3% |

---

## 4. Breakdown by Difficulty (Recall@3)

| Strategy | Easy | Medium | Hard |
| :--- | :---: | :---: | :---: |
| `oop_500_100` | 84.6% | 90.9% | 60.0% |
| `oop_1000_200` | 84.6% | 90.9% | 66.7% |
| `oop_1500_300` | 76.9% | 86.4% | 93.3% |
| `oop_2000_400` | 69.2% | 68.2% | 73.3% |

---

## 5. Architectural Recommendations for RAG Baseline

1. **Context Window vs Retrieval Granularity:**
   - Larger chunks (1500-2000 chars) preserve full code blocks and complex inheritance explanations without truncation.
   - Smaller chunks (500 chars) yield higher pinpoint similarity for definitions but suffer from severed syntax and missing context.
2. **Optimal Baseline Configuration:**
   - Adopt **`oop_1500_300`** as the default RAG knowledge store for text-based retrieval before proceeding to multimodal experiments.
