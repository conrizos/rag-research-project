# Controlled Evaluation: Text-Only vs Image-Only vs Hybrid (RRF) RAG

**Date:** 2026-12-06 18:51:10 | **Dataset:** 120 Questions across 4 ECE Subjects

## 1. Overall Comparison

| Condition | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Avg Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text-only | 79.2% | 90.8% | 93.3% | 95.0% | 0.8520 | 112.8 ms | 178.3 ms |
| Image-only | 74.2% | 91.7% | 95.0% | 97.5% | 0.8284 | 98.4 ms | 187.5 ms |
| Hybrid (RRF) | 78.3% | 92.5% | 94.2% | 97.5% | 0.8545 | 211.6 ms | 387.6 ms |

## 2. Modality-Specific Results (Text-Sufficient vs Image-Required)

| Modality | Condition | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | Δ Hit@3 vs Text (pp) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_sufficient` (n=68) | Text-only | 80.9% | 92.7% | 94.1% | 97.1% | 0.8695 | — |
| `text_sufficient` (n=68) | Image-only | 72.1% | 89.7% | 94.1% | 95.6% | 0.8051 | -2.9 pp |
| `text_sufficient` (n=68) | Hybrid (RRF) | 80.9% | 92.7% | 94.1% | 98.5% | 0.8704 | +0.0 pp |
| `image_required` (n=52) | Text-only | 76.9% | 88.5% | 92.3% | 92.3% | 0.8292 | — |
| `image_required` (n=52) | Image-only | 76.9% | 94.2% | 96.2% | 100.0% | 0.8588 | +5.8 pp |
| `image_required` (n=52) | Hybrid (RRF) | 75.0% | 92.3% | 94.2% | 96.2% | 0.8339 | +3.8 pp |

## 3. Subject Breakdown (Hit Rate@3 & MRR)

| Subject | Text-only R@3 | Image-only R@3 | Hybrid R@3 | Text MRR | Image MRR | Hybrid MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `oop` | 76.7% | 83.3% | 80.0% | 0.6676 | 0.6997 | 0.7079 |
| `digital_design` | 96.7% | 93.3% | 96.7% | 0.9567 | 0.9267 | 0.9278 |
| `electronics` | 90.0% | 90.0% | 93.3% | 0.8617 | 0.7261 | 0.8159 |
| `emf1` | 100.0% | 100.0% | 100.0% | 0.9222 | 0.9611 | 0.9667 |

## 4. Visual & Evidence Category Breakdown (Hit Rate@3)

| Evidence Type | n | Text-only R@3 | Image-only R@3 | Hybrid R@3 | Δ Image vs Text |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Definition` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `bullet_points` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `circuit diagram` | 4 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `circuit diagram and truth table` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `circuit schematic and equations` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `circuit schematic and mathematical equations` | 1 | 0.0% | 100.0% | 100.0% | +100.0 pp |
| `circuit_diagram` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `code` | 14 | 85.7% | 100.0% | 85.7% | +14.3 pp |
| `definition` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram` | 21 | 95.2% | 100.0% | 100.0% | +4.8 pp |
| `diagram and equations` | 9 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram and mathematical derivation` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram and text` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram and truth table` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram_and_derivation` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `diagram_and_equation` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `equation` | 2 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `equation and definition` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `equation and diagram analysis` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `equation_and_text` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `formula_and_text` | 1 | 100.0% | 0.0% | 100.0% | -100.0 pp |
| `formula_derivation` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `problem_solving` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `table` | 7 | 71.4% | 71.4% | 71.4% | +0.0 pp |
| `table and algorithmic steps` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `text` | 25 | 84.0% | 80.0% | 88.0% | -4.0 pp |
| `text_and_formula` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `text_sufficient` | 5 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual` | 4 | 75.0% | 75.0% | 75.0% | +0.0 pp |
| `textual and list` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual and mathematical formulas` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual summary` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual_and_formulaic` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual_definition` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual_definition_and_example` | 1 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual_equations` | 2 | 100.0% | 100.0% | 100.0% | +0.0 pp |
| `textual_explanation` | 1 | 100.0% | 0.0% | 0.0% | -100.0 pp |

## 5. Statistical Significance (McNemar's Test)

| Comparison | Cutoff | B Wins (Miss→Hit) | A Wins (Hit→Miss) | χ² | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Image-only vs Text-only (@3) | @3 | 6 | 5 | 0.0 | 1.0 |
| Hybrid vs Text-only (@3) | @3 | 4 | 2 | 0.1667 | 0.683091 |
| Image-only vs Text-only (@5) | @5 | 4 | 2 | 0.1667 | 0.683091 |
| Hybrid vs Text-only (@5) | @5 | 2 | 1 | 0.0 | 1.0 |

## 6. Answer-Quality Comparison (Stratified Sample, n=24)

| Condition | Groundedness | Relevance | Citation Precision | Overall Score |
| :--- | :---: | :---: | :---: | :---: |
| Text-only | 100.0% | 100.0% | 96.7% | 100.0% |
| Image-only | 100.0% | 98.8% | 96.7% | 99.7% |
| Hybrid (RRF) | 100.0% | 100.0% | 96.7% | 100.0% |
