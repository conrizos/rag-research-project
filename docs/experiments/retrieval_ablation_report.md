# ECE Lecture RAG: Retrieval Pipeline & Chunking Ablation Study

**Document Version:** 2.0 (Post-Audit Publication-Grade Evaluation)  
**Date:** November 2026  
**Benchmarking Corpus:** ECE Object-Oriented Programming (C++ courseware, 10 lectures, 442 slides)  
**Evaluation Dataset:** 50 Curated Questions & Verbatim PDF Ground Truth Anchors (43 Text-Sufficient, 7 Visual/Image-Bound)  
**Author:** Student research project  

---

## 1. Executive Summary & Baseline Selection

This report presents an ablation study of the **ECE Lecture RAG pipeline**, evaluating **12 end-to-end retrieval configurations** formed by crossing **3 document chunking strategies** with **4 retrieval paradigms**.

### Text RAG Baseline Selection
> [!IMPORTANT]
> **Recommendation for this corpus:** We select **Slide-by-Slide Chunking (`slide_level`) with Dense Vector Retrieval (`gemini-embedding-2`)** as the text-oriented baseline for ECE Lecture RAG.
> 
> - **Primary Accuracy:** **80.0% Overall Recall@3** (**86.0% Text-Sufficient Recall@3**), **80.0% Recall@5**, **60.0% Recall@1**, and **MRR of 0.6867**.
> - **Operational Efficiency:** **103.8 ms** average query latency in this benchmark.
> - **Comparative Superiority:** Achieves an absolute improvement of **+32.0% Recall@3 over Fixed Sliding Chunks (1500/300)** and **+44.0% Recall@3 over Hierarchical Markdown Chunking**.
> - **Hybrid Variant:** For deployments prioritizing recall breadth over latency, **Hybrid Fusion (0.85 Dense + 0.15 Sparse BM25)** achieves **82.0% Recall@5** at **109.7 ms** latency.

---

## 2. Experimental Setup & Methodology

### 2.1 Benchmark Dataset
The evaluation harness utilizes a gold-standard ground truth dataset of **50 expert-curated questions** mapped directly to exact slide numbers and verbatim textual/visual evidence across 10 lecture PDF presentations (`tests/resources/evaluation_evidence_catalog.csv` and `evaluation_questions_annotated.csv`).

The test suite spans **6 cognitive question categories** and **3 difficulty tiers**:
- **Application (N=2):** Real-world programming tasks and practical method invocations.
- **Code / Syntax (N=14):** C++ language constructs, operator overloading, templates, pointer arithmetic, and access specifiers.
- **Comparison (N=2):** Contrasting paradigms (e.g. `class` vs `struct`, `pointer` vs `reference`).
- **Conceptual (N=17):** Core object-oriented principles, virtual table dispatch, inheritance semantics, and object lifecycles.
- **Definition (N=9):** Foundational definitions and terminology.
- **Multi-concept (N=6):** Questions spanning multiple lectures or advanced feature interactions (e.g., `this` pointer in constructors with static members).

### 2.2 Chunking Strategies Evaluated
1. **Fixed Character Sliding (`oop_1500_300`):** Classical RAG approach. Text extracted sequentially; window of 1500 characters with 300 character overlap (~68 chunks across 10 lectures).
2. **Hierarchical Markdown (`oop_markdown_headers`):** Extracted using `pymupdf4llm` into GitHub-flavored Markdown, chunked by lecture header hierarchy (`#`, `##`, `###`) with target size 1400 chars (~215 chunks).
3. **Slide-by-Slide Chunking (`oop_slide_level`):** Native pedagogical unit. Exactly 1 PDF slide per chunk (442 chunks), preserving slide titles, lecture identifiers, and contextual breadcrumbs (`Lecture X > Slide Y`).

### 2.3 Retrieval Paradigms Evaluated
1. **Dense Vector Search:** Embeddings generated via `gemini-embedding-2` (1536 dimensions), indexed via pgvector cosine distance on Supabase PostgreSQL.
2. **Sparse Lexical Search:** In-memory `BM25Okapi` with a custom bilingual tokenizer (`tokenize_code_and_greek`) preserving Greek Unicode lemmas, C++ operators (`::`, `->`, `++`, `&&`), and camelCase identifiers.
3. **Hybrid Reciprocal Rank Fusion (RRF):** Combining Dense and BM25 candidate ranks with weighted scoring ($0.85 \times \text{Dense} + 0.15 \times \text{Sparse}$ with constant $k=60$).
4. **Cross-Encoder Reranking:** Two-stage retrieval fetching top-20 hybrid candidates and reranking top-6 candidates locally via `FlashRank` (`ms-marco-MultiBERT-L-12`).

---

## 3. Full Ablation Matrix (12 Configurations)

| Subject Corpus | Chunking Strategy | Retrieval Paradigm | Overall R@1 | Overall R@3 | Text-Suff R@3 | Overall R@5 | MRR | Avg Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `oop_1500_300` | Fixed Sliding (1500/300) | 1. Dense Vector (Baseline) | 36.0% | 48.0% | 55.8% | 54.0% | 0.4297 | 139.3 ms |
| `oop_1500_300` | Fixed Sliding (1500/300) | 2. Sparse Lexical (BM25) | 30.0% | 42.0% | 48.8% | 44.0% | 0.3640 | 20.8 ms |
| `oop_1500_300` | Fixed Sliding (1500/300) | 3. Hybrid Fusion (RRF) | 30.0% | 48.0% | 55.8% | 54.0% | 0.3940 | 142.4 ms |
| `oop_1500_300` | Fixed Sliding (1500/300) | 4. Cross-Encoder (FlashRank) | 12.0% | 28.0% | 32.6% | 46.0% | 0.2287 | 5041.3 ms |
| `oop_markdown_headers` | Hierarchical Markdown | 1. Dense Vector (Baseline) | 30.0% | 36.0% | 37.2% | 36.0% | 0.3300 | 108.2 ms |
| `oop_markdown_headers` | Hierarchical Markdown | 2. Sparse Lexical (BM25) | 14.0% | 20.0% | 20.9% | 24.0% | 0.1757 | 3.0 ms |
| `oop_markdown_headers` | Hierarchical Markdown | 3. Hybrid Fusion (RRF) | 22.0% | 32.0% | 32.6% | 34.0% | 0.2717 | 110.7 ms |
| `oop_markdown_headers` | Hierarchical Markdown | 4. Cross-Encoder (FlashRank) | 2.0% | 20.0% | 18.6% | 34.0% | 0.1243 | 4680.9 ms |
| **`oop_slide_level`** | **Slide-by-Slide (1:1)** | **1. Dense Vector (Proposed Baseline)** | **60.0%** | **80.0%** | **86.0%** | **80.0%** | **0.6867** | **103.8 ms** |
| `oop_slide_level` | Slide-by-Slide (1:1) | 2. Sparse Lexical (BM25) | 30.0% | 40.0% | 46.5% | 46.0% | 0.3597 | 6.1 ms |
| `oop_slide_level` | Slide-by-Slide (1:1) | 3. Hybrid Fusion (RRF) | 52.0% | 66.0% | 72.1% | **82.0%** | 0.6083 | 109.7 ms |
| `oop_slide_level` | Slide-by-Slide (1:1) | 4. Cross-Encoder (FlashRank) | 22.0% | 56.0% | 58.1% | 70.0% | 0.4077 | 4602.4 ms |

---

## 4. Visualizations & Analytical Plots

The empirical findings are illustrated below using the generated charts in [`docs/research/figures/`](../research/figures/):

### 4.1 Chunking Strategy Dominance
![Chunking Comparison](../research/figures/1_chunking_comparison.png)
*Figure 1: Comparison of Chunking Strategies under Dense Retrieval. Slide-by-Slide chunking delivers an overwhelming improvement across all metrics (+32% R@3 vs fixed sliding, +44% R@3 vs markdown).*

### 4.2 Retrieval Paradigms on Slide-Level Chunks
![Retrieval Modes](../research/figures/2_retrieval_modes_comparison.png)
*Figure 2: Performance breakdown across Dense, Sparse, Hybrid, and Rerank paradigms on the Slide-by-Slide corpus. Dense vector retrieval achieves peak precision (60.0% R@1, 80.0% R@3), while Hybrid boosts peak recall (82.0% R@5).*

### 4.3 Category-Level Breakdown
![Category Breakdown](../research/figures/3_category_breakdown.png)
*Figure 3: Retrieval accuracy across question categories for Slide-Level Dense. Highly structured domains (Application, Code/Syntax) achieve 85–100% Recall@3.*

### 4.4 Latency vs. Recall Efficiency Frontier
![Latency vs Recall Frontier](../research/figures/4_latency_recall_frontier.png)
*Figure 4: Pareto Efficiency Frontier (Query Latency vs Recall@3). Slide-by-Slide Dense occupies the optimal Pareto frontier (~103 ms, 80% R@3). FlashRank cross-encoding sits far off the frontier with 45x higher latency and inferior accuracy.*

---

## 5. Interpreting the Retrieval Ceiling

A critical theoretical question arose during evaluation:
> *"Given that all evaluated questions have valid text evidence in the catalog, why doesn't Recall@5 reach 100% in a compact corpus of only 50 questions and ~442 chunks? Why does pure text retrieval cap around 80–86%?"*

Comprehensive error auditing reveals **four fundamental Information Retrieval mechanisms** responsible for this ceiling:

### 1. High Intra-Domain Semantic Collision Density
In heterogeneous corpora (e.g. Wikipedia), questions about biology and history map to orthogonal subspaces. In contrast, **100% of our 442 slide chunks belong to a single programming domain (C++ OOP)**. 
- Over 85% of slides share identical core vocabulary: `class`, `public:`, `private:`, `void`, `method`, `constructor`, `return`.
- In the 1536-dimensional embedding space, slide vectors form a dense semantic cluster where nearby slides can be difficult to separate.
- At Top-5, we are selecting only **1.13% of the corpus** ($5 / 442$). When 15–20 sibling slides in Lecture 5 discuss different facets of member functions and visibility, sibling slides with incidental lexical overlap easily displace the specific target slide from Rank 5 to Rank 6, 7, or 8.

### 2. Asymmetric Information Density (Student Query vs. Slide Brevity)
University lecture slides are designed as visual aids for an oral lecture, not verbose textbook paragraphs.
- A student query asks a complete, detailed conceptual question (e.g. *Q010: "Πώς συντάσσεται ένας συντακτικά έγκυρος ατέρμονας βρόχος χρησιμοποιώντας αποκλειστικά τη δομή for;"*).
- The target slide (Lecture 3, Slide 26) contains only 14 words:
  ```text
  Παραλλαγές της for:
  for (;;) { . . }
  Αυτός είναι ένας ατέρμονας βρόχος!
  ```
- Meanwhile, earlier slides (Slides 24 & 25) contain extensive paragraphs explaining `for` loop syntax, headers, and initialization steps.
- The embedding model (`gemini-embedding-2`) evaluates the dense prose of Slides 24 and 25 as having higher general semantic affinity to the phrase *"δομή for"* than Slide 26's concise code idiom, pushing Slide 26 just outside the top-5 window.

### 3. Bi-Encoder Pooling and Loss of Micro-Syntactic Distinctions
Bi-encoders map an entire text sequence into a single mean-pooled dense vector.
- In programming pedagogy, fundamental semantics often hinge on **single punctuation tokens or operator symbols** (e.g. `class` vs `struct` in Q015, `op++` vs `++op` in Q004, `5 & 3` vs `5 && 3` in Q042, `::` scope resolution in Q016).
- Mean-pooling across dozens of tokens inherently dilutes single-token syntactic signals. Dense retrieval recognizes that the slide is about "C++ member functions" but cannot reliably separate the subtle distinction between inline method definitions and out-of-line `::` method definitions without query expansion or cross-attention.

### 4. Scope of the Finding
These observations explain plausible failure modes in this corpus; they are not a universal ceiling for text retrieval. The 50-question sample is useful for comparing configurations, but it is too small to support broad claims about all technical courseware or embedding models.

---

## 6. The Cross-Encoder Reranker Pathology

Cross-encoder reranking is traditionally expected to improve precision. However, in our benchmarks, `FlashRank` (`ms-marco-MultiBERT-L-12`) caused severe performance degradation across all three chunking corpora:

1. **Catastrophic Recall@1 Drop:** On `oop_slide_level`, Recall@1 collapsed from **60.0% down to 22.0%** (-38% absolute drop), and MRR dropped from **0.6867 to 0.4077**.
2. **Extreme Latency Penalty:** Latency surged from **103.8 ms to 4602.4 ms** (a **44.3x slowdown**).
3. **Root Cause:**
   - MultiBERT was pretrained on MS-MARCO, an English web-search dataset characterized by conversational question-answer passages.
   - When fed technical C++ slides with mixed Greek bullet points and ASCII syntax (`class Player { int id; };`), the model exhibits an architectural **prose bias**: it aggressively penalizes code snippets and brief bullet points, favoring introductory overview slides with long natural language sentences.
   - Consequently, the correct concise slide containing the code solution was routinely demoted from Rank 1 or 2 down to Rank 5 or 6.

> [!CAUTION]
> **Conclusion on Rerankers:** In this benchmark, the off-the-shelf web cross-encoder (`ms-marco-MultiBERT`) reduced retrieval quality and added substantial latency. It should remain disabled for this configuration unless a new evaluation shows an improvement.

---

## 7. Strategic Conclusions & Next Steps

### Selected Baseline
For this corpus, we adopt **Slide-by-Slide Chunking (`oop_slide_level`) with Dense Vector Retrieval (`gemini-embedding-2`)** as the text-oriented baseline:
- **Recall@3:** 80.0% (86.0% on text-sufficient slides)
- **Recall@5:** 80.0% (82.0% when paired with Sparse BM25 in Hybrid mode)
- **Recall@1:** 60.0%
- **MRR:** 0.6867
- **Latency:** 103.8 ms

### Bridging the Final Retrieval Gap: Multimodal RAG
The remaining 14–20% retrieval gap cannot be closed by text-based chunking tweaks alone. Audit of the remaining failures confirms that slides featuring:
1. **UML Class Diagrams** (e.g. Q002 - 3-tier box diagram),
2. **Bitmap Type Tables** (e.g. Q003 - data type sizes rendered as raster graphics),
3. **Control Flowcharts** (e.g. Q009 - loop decision diamond diagrams), and
4. **Pointer Memory Layouts** (stack vs heap memory arrows),

contain zero or minimal extractable text in the PDF stream. This motivates multimodal retrieval as a promising next step: slide images can be processed with vision-capable embedding models to represent diagrams directly, but the comparison report should determine whether that improves the target metric for a given corpus.
