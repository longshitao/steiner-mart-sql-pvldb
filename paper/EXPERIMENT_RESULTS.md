# SteinerMart Experimental Results Ledger (Auto-Generated)

- **Generated At (UTC)**: `2026-11-27T11:19:27.611617+00:00`
- **Reproduction Commands**:
  1. Operator Ablations (Tables 1, 2B, 3A): `python benchmarks/run_operator_ablations.py`
  2. Track A E2E & Cross-Backbone (Tables 2A, 3B): `python benchmarks/run_e2e_ablation_matrix.py --suite core --resume`
  3. Track B Synthetic Benchmark (Table 4): `python benchmarks/bird_mart_aug/run_bird_mart_eval.py --concurrency 6 --resume`
  4. LaTeX & Markdown Table Exporter: `python benchmarks/export_paper_tables.py`
- **Operator Ablation Execution Time**: `59.95s`

---

## 1. Table 1: Directed Weighted MultiDiGraph Steiner Closure Ablation

### 1.1 Pairwise Closure Distribution (Noodle Slice: 31 Tables, 465 Pairs)

| Slice | Ablation Arm | Unique | Ambiguous | Disconnected | Stranger-Mart Wormhole Detours |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Noodle (31 tables, 465 pairs) | `Unweighted Undirected Graph` | 126 | 65 | 274 | **47** |
| Noodle (31 tables, 465 pairs) | `SteinerMart w/o Dir & Wormhole Weights` | 110 | 14 | 341 | **1** |
| Noodle (31 tables, 465 pairs) | `SteinerMart (Full Directed Weighted MultiDiGraph)` | 111 | 13 | 341 | **0** |

### 1.2 17 Core Multi-Table Business Seed Combinations (5-Arm Ablation)

| Ablation Arm | Unique Optimal Tree (%) | Cyclic Triangles | Wormhole Detours | Role Mismatch (%) | Fan-Out Recall (%) | Driving Table Acc (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Unweighted Undirected Graph (Graph-Link Baseline)** | 5/17 (29.4%) | 5 | 4 | 6/6 (100.0%) | 0/7 (0.0%) | 7/17 (41.2%) |
| **2. SteinerMart w/o Dir & Wormhole Weights (no_dir_weights)** | 15/17 (88.2%) | 0 | 2 | 1/6 (16.7%) | 0/7 (0.0%) | 7/17 (41.2%) |
| **3. SteinerMart w/o Role Conditioning (no_role_tag)** | 13/17 (76.5%) | 0 | 0 | 4/6 (66.7%) | 7/7 (100.0%) | 17/17 (100.0%) |
| **4. SteinerMart w/o Algebraic Fan-Out Detector (no_fanout_warn)** | 17/17 (100.0%) | 0 | 0 | 0/6 (0.0%) | 0/7 (0.0%) | 17/17 (100.0%) |
| **5. SteinerMart (Full Directed Weighted MultiDiGraph)** | 17/17 (100.0%) | 0 | 0 | 0/6 (0.0%) | 7/7 (100.0%) | 17/17 (100.0%) |

---

## 2. Table 2B: Dual-View Negation-Stripped Disjoint BM25F + Vector Retrieval Ablation

| Retrieval Arm | SBIZ 37 Top-2 REC (%) | Spoken Synonym Recall@3 (%) | Negation Rank Inversions (↓) | Negation Clean Hit (%) |
| :--- | ---: | ---: | ---: | ---: |
| **1. Pure Flat BM25 (Raw Comment, 1:1:1)** | 29/37 (78.4%) | 5/20 (25.0%) | 9/16 (56.3%) | 31.3% |
| **2. Pure Dense Vector (Raw Comment, bge-small-zh-v1.5)** | 34/37 (91.9%) | 14/20 (70.0%) | 4/16 (25.0%) | 68.8% |
| **3. Raw Hybrid (BM25 + Vector w/o Negation Strip)** | 35/37 (94.6%) | 11/20 (55.0%) | 5/16 (31.3%) | 68.8% |
| **4. Pure Disjoint 3-Tier BM25F (5:2:1, w/o Vector)** | 34/37 (91.9%) | 9/20 (45.0%) | 0/16 (0.0%) | 68.8% |
| **5. SteinerMart Dual-View Hybrid (5:2:1 BM25F + Neg-Stripped Vector)** | 35/37 (94.6%) | 16/20 (80.0%) | 0/16 (0.0%) | 81.3% |

---

## 3. Table 3A: Compile-Time ORM Internalization Token & Pre-Execution Gates Ledger

| Stage | NLD+Pol | S2 | SBIZ | S3+PDMAP | S4 | S5 | S7 Map | Total Persistent Tokens (Reduction) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 0: Baseline Full-DDL + Inline Product Map (S3 + PDMAP)** | 1,954 | 219 | 1,220 | 17,800 | 859 | 2,183 | 0 | **24,235 (-0.0%)** |
| **Stage 1: Compile-Time S7 Catalog Replaces S3 DDL (Keep PDMAP + Full S7)** | 1,954 | 219 | 1,220 | 1,159 | 859 | 2,183 | 2,730 | **10,324 (-57.4%)** |
| **Stage 2: On-Demand PDMAP + Closure-Pruned S7 Tables (Drop Rels)** | 1,954 | 219 | 1,220 | 0 | 859 | 2,183 | 1,616 | **8,051 (-66.8%)** |
| **Stage 3: Production SteinerMart Slim Stack (SOP-Only S7 + Dual Gates)** | 1,954 | 219 | 1,220 | 0 | 859 | 2,183 | 451 | **6,886 (-71.6%)** |

### Pre-Execution Deterministic Gates Verification
- **`TABLE_GATE` Hallucination Interception**: `10/10 (100.0%)`
- **`JOIN_GATE` Physical Join Enforcement**: `10/10 (100.0%)`
- **`Grain Gate` Hierarchical L0–L5 Interception**: `10/10 (100.0%)`

---

## 4. Table 2A: End-to-End Controlled Ablation on Track A (`qwen3.7-max`, LiteLLM alias `qwen-max`)

| Configuration / Ablation Arm | Task Accuracy (TA %) | Valid SQL Rate (VSR %) | Avg SQL Revisions | Gate/Rule Violations (↓) | Avg Latency (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full SteinerMart** | 11/12 (91.7%) | 12/12 (100.0%) | 0.08 | 0/12 (0.0%) | 19.6s |
| **w/o Tier-3 Composite Decorator ($\Phi_{\text{Tier-3}}$)** | 10/12 (83.3%) | 12/12 (100.0%) | 0.42 | 0/12 (0.0%) | 17.7s |
| **w/o Hierarchical Grain Gate** | 11/12 (91.7%) | 12/12 (100.0%) | 0.33 | 0/12 (0.0%) | 19.0s |
| **w/o Directed & Wormhole Graph Weights** | 12/12 (100.0%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 15.5s |
| **w/o Role Tag Conditioning** | 12/12 (100.0%) | 12/12 (100.0%) | 0.17 | 0/12 (0.0%) | 16.8s |
| **w/o Negation Strip & 5:2:1 BM25F** | 12/12 (100.0%) | 12/12 (100.0%) | 0.17 | 0/12 (0.0%) | 21.7s |
| **w/o Pre-Execution Gates (TABLE_GATE + JOIN_GATE)** | 11/12 (91.7%) | 12/12 (100.0%) | 0.08 | 0/12 (0.0%) | 17.7s |
| **w/o Cascaded Preprocess (Static Skills Only)** | 5/12 (41.7%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 17.9s |
| **w/o Preprocess & Directed Graph Weights (Unweighted Graph)** | 7/12 (58.3%) | 12/12 (100.0%) | 0.17 | 0/12 (0.0%) | 15.3s |
| **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 6/12 (50.0%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 14.3s |

---

## 5. Table 3B: Cross-Backbone Generalization on Track A

> **Model Identification Note (LiteLLM Gateway & `.env` Alias Mapping)**: `AGENT_LINEAR_MODEL=qwen-max` $\to$ `qwen3.7-max`, `AGENT_ORCHESTRATION_MODEL=qwen-plus` $\to$ `qwen3.7-plus`, `AGENT_MODEL=qwen-chat` $\to$ `qwen3.7-flash` (DashScope), `AGENT_DEEPSEEK_MODEL=deepseek-flash` $\to$ `DeepSeek-V4.1-Flash` (`api.deepseek.com/v1`, model ID `deepseek-flash`, non-thinking mode), `AGENT_GEMINI_MODEL=gemini-3.8-flash` $\to$ `Gemini 3.8 Flash` (`models/gemini-3.8-flash`, default thinking), and `gemini-3.8-flash-nothink` $\to$ `Gemini 3.8 Flash` (`models/gemini-3.8-flash`, `reasoning_effort=low`). Note that the brief renderer inside `generate_brief_tool` uses `AGENT_BRIEFING_MODEL=qwen-chat` (`qwen3.7-flash`).

| Backbone Model (Underlying / Alias) | Configuration | Task Accuracy (TA %) | Valid SQL Rate (VSR %) | Avg SQL Revisions | Gate/Rule Violations | Avg Latency (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `qwen3.7-max (alias: qwen-max)` | **Full SteinerMart** | 11/12 (91.7%) | 12/12 (100.0%) | 0.08 | 0/12 (0.0%) | 19.6s |
| `qwen3.7-max (alias: qwen-max)` | **w/o Cascaded Preprocess (Static Skills Only)** | 5/12 (41.7%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 17.9s |
| `qwen3.7-max (alias: qwen-max)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 6/12 (50.0%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 14.3s |
| `qwen3.7-plus (alias: qwen-plus)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 7/12 (58.3%) | 12/12 (100.0%) | 0.08 | 0/12 (0.0%) | 43.9s |
| `qwen3.7-plus (alias: qwen-plus)` | **Full SteinerMart** | 12/12 (100.0%) | 12/12 (100.0%) | 0.00 | 0/12 (0.0%) | 31.8s |
| `qwen3.7-flash (alias: qwen-chat)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 4/12 (33.3%) | 12/12 (100.0%) | 0.92 | 0/12 (0.0%) | 13.3s |
| `qwen3.7-flash (alias: qwen-chat)` | **Full SteinerMart** | 10/12 (83.3%) | 11/12 (91.7%) | 0.42 | 0/12 (0.0%) | 11.8s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 6/12 (50.0%) | 12/12 (100.0%) | 0.58 | 0/12 (0.0%) | 9.4s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **Full SteinerMart** | 12/12 (100.0%) | 12/12 (100.0%) | 0.25 | 0/12 (0.0%) | 8.2s |
| `Gemini 3.8 Flash (id: models/gemini-3.8-flash, alias: gemini-3.8-flash, default thinking)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 9/12 (75.0%) | 12/12 (100.0%) | 1.58 | 0/12 (0.0%) | 53.1s |
| `Gemini 3.8 Flash (id: models/gemini-3.8-flash, alias: gemini-3.8-flash, default thinking)` | **Full SteinerMart** | 11/12 (91.7%) | 12/12 (100.0%) | 0.17 | 0/12 (0.0%) | 30.9s |
| `Gemini 3.8 Flash (id: models/gemini-3.8-flash, alias: gemini-3.8-flash-nothink, reasoning_effort=low)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 8/12 (66.7%) | 12/12 (100.0%) | 0.83 | 0/12 (0.0%) | 28.8s |
| `Gemini 3.8 Flash (id: models/gemini-3.8-flash, alias: gemini-3.8-flash-nothink, reasoning_effort=low)` | **Full SteinerMart** | 11/12 (91.7%) | 12/12 (100.0%) | 0.17 | 0/12 (0.0%) | 26.7s |

### 5.1 Full 64-Case Enterprise Anchor (`M1–M64`, `qwen3.7-max`)

| Configuration | Suite | Task Accuracy (%) | SQL-Issuing VSR (Unified VSR) | Avg SQL Revisions (ex-`m38`) | Gate/Rule Violations | Avg Latency (ex-`m38`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Bare Baseline (Full DDL, No Pillars)** | `M1–M64` (64 cases) | 46/64 (71.9%) | 62/62 = 100.0% (62/64 = 96.9%) | 0.34 (16/63 = 0.25) | 2/64 (3.1%) | 15.6s (15.4s) |
| **Full SteinerMart** | `M1–M64` (64 cases) | **64/64 (100.0%)** | **60/60 = 100.0% (62/64 = 96.9%)** | 0.19 (10/63 = 0.16) | **0/64 (0.0%)** | 14.7s (14.6s) |

#### 5.1b 1-Shot (0-Rewrite) Accuracy, Max Rewrites, and 30s SLA Breakdown (`M1–M64` vs. Deep-Water `M30–M64`)

| Slice | Configuration | TA (%) | 1-Shot TA (0-Rewrite %) | SLA-TA@30s (%) | Avg / Max Rev. | Avg / P90 Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `M1–M64` (All 64) | Bare Baseline | 46/64 (71.9%) | 41/64 (64.1%) | 44/64 (68.8%) | 0.34 / 6 | 15.6s / 20.6s |
| `M1–M64` (All 64) | **Full SteinerMart** | **64/64 (100.0%)** | **56/64 (87.5%)** | **60/64 (93.8%)** | **0.19 / 2** | 14.7s / 24.5s |
| `M30–M64` (Deep-Water 35) | Bare Baseline | 26/35 (74.3%) | 25/35 (71.4%) | 25/35 (71.4%) | 0.34 / 6 | 15.0s / 22.8s |
| `M30–M64` (Deep-Water 35) | **Full SteinerMart** | **35/35 (100.0%)** | **32/35 (91.4%)** | **33/35 (94.3%)** | **0.14 / 2** | 14.6s / 24.8s |

### 5.2 De-Ceiling Lightweight Flash Ablation on 12 Deep-Water `M30–M64` Complex Cases (`e2e_deepwater_ablation.json`)

| Backbone | Ablation Arm | TA (%) | 1-Shot TA (%) | SLA-TA@30s (%) | VSR (%) | Avg / Max Rev. | Gate Viol. | Avg / P90 Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.7-flash (alias: qwen-chat)` | **Full SteinerMart** | 10/12 (83.3%) | 9/12 (75.0%) | 9/12 (75.0%) | 100.0% | 0.25 / 2 | 0/12 | 15.7s / 27.4s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Tier-3 Composite Decorator ($\Phi_{\text{Tier-3}}$)** | 5/12 (41.7%) | 2/12 (16.7%) | 5/12 (41.7%) | 91.7% | 0.50 / 1 | 0/12 | 18.6s / 20.3s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Cascaded Preprocess (Static Skills Only)** | 4/12 (33.3%) | 1/12 (8.3%) | 4/12 (33.3%) | 91.7% | 0.75 / 3 | 0/12 | 16.2s / 26.7s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Directed & Wormhole Graph Weights** | 9/12 (75.0%) | 5/12 (41.7%) | 9/12 (75.0%) | 100.0% | 0.75 / 4 | 0/12 | 14.5s / 20.6s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Role Tag Conditioning** | 10/12 (83.3%) | 6/12 (50.0%) | 10/12 (83.3%) | 91.7% | 0.42 / 2 | 0/12 | 12.7s / 19.7s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Negation Strip & 5:2:1 BM25F** | 9/12 (75.0%) | 8/12 (66.7%) | 9/12 (75.0%) | 100.0% | 0.50 / 2 | 0/12 | 14.2s / 22.3s |
| `qwen3.7-flash (alias: qwen-chat)` | **w/o Pre-Execution Gates (TABLE_GATE + JOIN_GATE)** | 9/12 (75.0%) | 7/12 (58.3%) | 8/12 (66.7%) | 91.7% | 0.33 / 1 | 0/12 | 13.8s / 19.6s |
| `qwen3.7-flash (alias: qwen-chat)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 6/12 (50.0%) | 4/12 (33.3%) | 6/12 (50.0%) | 91.7% | 0.42 / 2 | 0/12 | 15.0s / 21.8s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **Full SteinerMart** | 11/12 (91.7%) | 10/12 (83.3%) | 11/12 (91.7%) | 100.0% | 0.17 / 1 | 0/12 | 8.3s / 10.0s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Tier-3 Composite Decorator ($\Phi_{\text{Tier-3}}$)** | 6/12 (50.0%) | 4/12 (33.3%) | 6/12 (50.0%) | 100.0% | 0.33 / 1 | 0/12 | 8.7s / 11.0s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Cascaded Preprocess (Static Skills Only)** | 6/12 (50.0%) | 5/12 (41.7%) | 6/12 (50.0%) | 100.0% | 0.42 / 2 | 0/12 | 8.4s / 10.3s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Directed & Wormhole Graph Weights** | 12/12 (100.0%) | 11/12 (91.7%) | 12/12 (100.0%) | 100.0% | 0.08 / 1 | 0/12 | 8.1s / 9.2s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Role Tag Conditioning** | 11/12 (91.7%) | 9/12 (75.0%) | 11/12 (91.7%) | 100.0% | 0.17 / 1 | 0/12 | 8.8s / 10.2s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Negation Strip & 5:2:1 BM25F** | 8/12 (66.7%) | 6/12 (50.0%) | 8/12 (66.7%) | 100.0% | 0.17 / 1 | 0/12 | 9.6s / 11.7s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **w/o Pre-Execution Gates (TABLE_GATE + JOIN_GATE)** | 11/12 (91.7%) | 10/12 (83.3%) | 11/12 (91.7%) | 100.0% | 0.25 / 2 | 0/12 | 9.3s / 12.0s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | **Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)** | 8/12 (66.7%) | 6/12 (50.0%) | 8/12 (66.7%) | 100.0% | 0.50 / 3 | 0/12 | 13.1s / 19.5s |

---

## 6. Table 4: Track B Synthetic `BIRD-HybridMart` Augmentation & SOTA Comparison (`qwen3.7-max (alias: qwen-max)`)

- **Rule-Extractor & Query Lexical Profile (`compute_query_lexical_profile`)**: Gold seeds recovered on `60/60` queries; `9` fixed search strings across Groups A–D; `27/60` questions name physical tables (`A: 0, B: 0, C: 9, D: 9, E: 9`); `36/60` questions name physical columns (`A: 11, B: 9, C: 12, D: 3, E: 1`).

### 6.1 Overall Operator & End-to-End SQL Performance (60 Queries across 3 Domains)

| Baseline / System | Top-1 Col Hit (%) | Negation Inversion (↓) | Join Closure EM (%) | Fan-Out Recall (%) | Valid SQL (VSR %) | Execution Accuracy (EX %) | Trap Incidence (↓) | Avg Prompt Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1: Full-DDL Prompting (No Graph, No Gates)** | — (No Retriever) | — | — (No Graph) | — | 60/60 (100.0%) | **49/60 (81.7%)** | 6/60 (10.0%) | 1494 |
| **B2: Unweighted Graph + Flat Raw BM25** | 49/60 (81.7%) | 11/12 (91.7%) | 12/60 (20.0%) | 0/12 (0.0%) | 60/60 (100.0%) | **48/60 (80.0%)** | 5/60 (8.3%) | 500 |
| **B3: B2 + Exec-Error Self-Correction (2 Rounds)** | 49/60 (81.7%) | 11/12 (91.7%) | 12/60 (20.0%) | 0/12 (0.0%) | 60/60 (100.0%) | **48/60 (80.0%)** | 6/60 (10.0%) | 500 |
| **B2g: B2 + Pre-Exec Gates (2-Round Retry)** | 49/60 (81.7%) | 11/12 (91.7%) | 12/60 (20.0%) | 0/12 (0.0%) | 60/60 (100.0%) | **41/60 (68.3%)** | 13/60 (21.7%) | 500 |
| **B4: Directed Closure (No Role-Wt/Gates) + Flat Raw BM25** | 49/60 (81.7%) | 11/12 (91.7%) | 52/60 (86.7%) | 12/12 (100.0%) | 60/60 (100.0%) | **48/60 (80.0%)** | 2/60 (3.3%) | 461 |
| **B4g: B4 + Pre-Exec Gates (2-Round Retry)** | 49/60 (81.7%) | 11/12 (91.7%) | 52/60 (86.7%) | 12/12 (100.0%) | 60/60 (100.0%) | **53/60 (88.3%)** | 0/60 (0.0%) | 460 |
| **B5: SteinerMart (Full + Pre-Execution Gates)** | 60/60 (100.0%) | 0/12 (0.0%) | 60/60 (100.0%) | 12/12 (100.0%) | 60/60 (100.0%) | **59/60 (98.3%)** | 0/60 (0.0%) | 452 |

### 6.2 Per-Perturbation Group Execution Accuracy Breakdown (12 Queries per Group)

| Baseline | Group A: Dual-Role Triangle | Group B: Wormhole Marts | Group C: Cross-Grain Fan-Out | Group D: Zero-Entity Left-Join | Group E: Negative Comments |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B1** | 12/12 (100.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 7/12 (58.3%) | 12/12 (100.0%) |
| **B2** | 11/12 (91.7%) | 12/12 (100.0%) | 7/12 (58.3%) | 6/12 (50.0%) | 12/12 (100.0%) |
| **B3** | 11/12 (91.7%) | 12/12 (100.0%) | 7/12 (58.3%) | 6/12 (50.0%) | 12/12 (100.0%) |
| **B2g** | 4/12 (33.3%) | 12/12 (100.0%) | 7/12 (58.3%) | 6/12 (50.0%) | 12/12 (100.0%) |
| **B4** | 8/12 (66.7%) | 12/12 (100.0%) | 10/12 (83.3%) | 6/12 (50.0%) | 12/12 (100.0%) |
| **B4g** | 6/12 (50.0%) | 12/12 (100.0%) | 12/12 (100.0%) | 11/12 (91.7%) | 12/12 (100.0%) |
| **B5** | 12/12 (100.0%) | 12/12 (100.0%) | 12/12 (100.0%) | 11/12 (91.7%) | 12/12 (100.0%) |

### 6.3 Open-Seed Identifier-Free `BIRD-HybridMart-NL` (`--seed-mode open_retrieval`, `bird_hybrid_mart_open_nl.json`)

- **Identifier-Free Verification (`question_nl`)**: `0/60` questions name physical tables; `0/60` questions name physical columns; zero calls to `infer_seeds_from_question` or `extract_retrieval_query_from_question`.

| Baseline / System | Seed EM (%) | Seed Recall (%) | Top-1 Col Hit (%) | Negation Inversion (↓) | Open-Seed JC-EM (%) | Fan-Out Recall (%) | Valid SQL (VSR %) | Execution Accuracy (EX %) | Trap Incidence (↓) | Avg Prompt Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1: Full-DDL Prompting (No Graph, No Gates)** | — | — | — | — | — | — | 60/60 (100.0%) | **50/60 (83.3%)** | 5/60 (8.3%) | 1497 |
| **B2: Unweighted Graph + Flat Raw BM25** | 40/60 (66.7%) | 88.9% | 33/60 (55.0%) | 7/12 (58.3%) | 11/60 (18.3%) | 0/12 (0.0%) | 60/60 (100.0%) | **43/60 (71.7%)** | 9/60 (15.0%) | 446 |
| **B3: B2 + Exec-Error Self-Correction (2 Rounds)** | 40/60 (66.7%) | 88.9% | 33/60 (55.0%) | 7/12 (58.3%) | 11/60 (18.3%) | 0/12 (0.0%) | 60/60 (100.0%) | **42/60 (70.0%)** | 9/60 (15.0%) | 446 |
| **B2g: B2 + Pre-Exec Gates (2-Round Retry)** | 40/60 (66.7%) | 88.9% | 33/60 (55.0%) | 7/12 (58.3%) | 11/60 (18.3%) | 0/12 (0.0%) | 60/60 (100.0%) | **42/60 (70.0%)** | 10/60 (16.7%) | 446 |
| **B4: Directed Closure (No Role-Wt/Gates) + Flat Raw BM25** | 40/60 (66.7%) | 88.9% | 33/60 (55.0%) | 7/12 (58.3%) | 38/60 (63.3%) | 12/12 (100.0%) | 60/60 (100.0%) | **49/60 (81.7%)** | 2/60 (3.3%) | 436 |
| **B4g: B4 + Pre-Exec Gates (2-Round Retry)** | 40/60 (66.7%) | 88.9% | 33/60 (55.0%) | 7/12 (58.3%) | 38/60 (63.3%) | 12/12 (100.0%) | 59/60 (98.3%) | **51/60 (85.0%)** | 1/60 (1.7%) | 436 |
| **B5: SteinerMart (Full + Pre-Execution Gates)** | 36/60 (60.0%) | 86.7% | 35/60 (58.3%) | 0/12 (0.0%) | 41/60 (68.3%) | 12/12 (100.0%) | 59/60 (98.3%) | **52/60 (86.7%)** | 0/60 (0.0%) | 427 |

- **Open-Seed `B2 -> B5`**: `43/60` $\to$ **`52/60`**, `+12/-3`, two-sided exact McNemar **`p = 0.03516`**.
- **Open-Seed `B3 -> B5`**: `42/60` $\to$ **`52/60`**, `+13/-3`, two-sided exact McNemar **`p = 0.02127`**.
- **Open-Seed `B2g -> B5`**: `42/60` $\to$ **`52/60`**, `+12/-2`, two-sided exact McNemar **`p = 0.01294`**.

---

## 7. Deterministic Four-Pillar Operator Latency Profile (50 Warm Iterations)

- **Schema Multigraph**: `31` tables, `29` relationships (`58` directed edges)
- **Pillar 1 (`intent_preprocess`)**: `54.4 ms`
- **Pillar 2 (`search_table_schema`, Dual-View BM25F + Vector)**: `96.68 ms`
- **Pillar 3 (`resolve_join_closure`, In-Memory `MultiDiGraph`)**: `2.91 ms` (`36.72 ms` with cold DuckDB `S7` load)
- **Pillar 4 (`check_table_gate` + `check_join_gate`)**: `0.015 ms`
- **Total Warm Pipeline Overhead**: **`154.0 ms`** (`187.81 ms` cold)

---

## 8. Table 5: Frozen-Engine Blind Held-Out Enterprise Split (`H1–H24`) & Dual-Backbone 2×2 Factorial Attribution

- **Freeze Anchor**: `heldout-freeze` (`71f00590`, `freeze_diff_clean=True`)
- **Entity Non-Overlap vs. `M1–M64`**: Unseen people `['沈磊', '许轩', '赵永明']`; unseen `atlas_l3` `['中国地方特色', '乌冬面', '壹系列', '大麦野系列', '花色挂面', '麦香农庄']` (`6/6`); unseen `channel_l2` `['一二超', '批发', '批发兼零售', '连锁便利']` (`4/4`); unseen homonym stores `['华商丰铭超市', '华商瑞悦超市']`.

| Backbone | Experimental Arm | Runs | SQL-EX (% Mean ± SD) | 1-Shot SQL-EX | SLA-EX@30s | TA (% Mean ± SD) | Gate Viol. | Avg / Max Rev. | Avg / P90 Latency |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.7-max (alias: qwen-max)` | Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates) | 3 | **66.7% ± 0.0%** (`[16, 16, 16]`) | 56.9% | 66.7% | 54.2% ± 4.2% | 2.3 (3,2,2) | 0.21 / 2 | 17.6s / 21.9s |
| `qwen3.7-max (alias: qwen-max)` | w/o Cascaded Preprocess (Static Skills Only) | 3 | **65.3% ± 2.4%** (`[16, 16, 15]`) | 57.0% | 63.9% | 59.7% ± 4.8% | 0.0 (0,0,0) | 0.35 / 3 | 18.9s / 26.1s |
| `qwen3.7-max (alias: qwen-max)` | Pillar 1 Only (Cascaded Grounding w/o Directed Closure, Dual-View BM25F, or Gates) | 3 | **86.1% ± 2.4%** (`[20, 21, 21]`) | 75.0% | 77.8% | 70.9% ± 7.2% | 1.7 (2,3,0) | 0.12 / 2 | 18.2s / 25.5s |
| `qwen3.7-max (alias: qwen-max)` | Full SteinerMart | 3 | **86.1% ± 2.4%** (`[20, 21, 21]`) | 70.8% | 79.2% | 79.2% ± 4.2% | 0.0 (0,0,0) | 0.26 / 2 | 19.4s / 27.8s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates) | 1 | **62.5% ± 0.0%** (`[15]`) | 54.2% | 62.5% | 62.5% ± 0.0% | 1/24 | 0.29 / 3 | 10.9s / 13.2s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | Full SteinerMart | 1 | **79.2% ± 0.0%** (`[19]`) | 62.5% | 79.2% | 79.2% ± 0.0% | 0/24 | 0.29 / 1 | 10.7s / 14.1s |
| `qwen3.7-flash (alias: qwen-chat)` | Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates) | 1 | **62.5% ± 0.0%** (`[15]`) | 50.0% | 54.2% | 45.8% ± 0.0% | 2/24 | 0.17 / 1 | 20.0s / 28.1s |
| `qwen3.7-flash (alias: qwen-chat)` | Full SteinerMart | 1 | **66.7% ± 0.0%** (`[16]`) | 54.2% | 58.3% | 58.3% ± 0.0% | 0/24 | 0.46 / 4 | 17.8s / 26.8s |
| `qwen3.7-flash (alias: qwen-chat)` | w/o Cascaded Preprocess (Static Skills Only) | 1 | **75.0% ± 0.0%** (`[18]`) | 58.3% | 75.0% | 66.7% ± 0.0% | 0/24 | 0.46 / 3 | 11.8s / 16.0s |
| `qwen3.7-flash (alias: qwen-chat)` | Pillar 1 Only (Cascaded Grounding w/o Directed Closure, Dual-View BM25F, or Gates) | 1 | **70.8% ± 0.0%** (`[17]`) | 66.7% | 70.8% | 58.3% ± 0.0% | 2/24 | 0.08 / 1 | 10.6s / 21.5s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | w/o Cascaded Preprocess (Static Skills Only) | 1 | **58.3% ± 0.0%** (`[14]`) | 45.8% | 58.3% | 62.5% ± 0.0% | 0/24 | 0.42 / 2 | 6.6s / 8.6s |
| `DeepSeek-V4.1-Flash (id: deepseek-flash, alias: deepseek-flash)` | Pillar 1 Only (Cascaded Grounding w/o Directed Closure, Dual-View BM25F, or Gates) | 1 | **83.3% ± 0.0%** (`[20]`) | 79.2% | 83.3% | 70.8% ± 0.0% | 3/24 | 0.08 / 1 | 6.2s / 8.4s |

### 8.1 Paired Exact Two-Sided McNemar Contrasts (`SQL-EX` & `TA`)

- **Unmasked Pillars 2–4 (`Bare H0 -> Pillars 2–4 Only H1`, 3-Run Majority `SQL-EX`)**: `16/24 (66.7%, 95% CI [46.7%, 82.0%])` $\to$ **`16/24 (66.7%, 95% CI [46.7%, 82.0%])`**, `+0/-0` (`+[]` / `-[]`), two-sided exact McNemar **`p = 1`**.
- **Unmasked Pillars 2–4 (`Bare H0 -> Pillars 2–4 Only H1`, 3-Run Majority `TA`)**: `13/24 (54.2%, 95% CI [35.1%, 72.1%])` $\to$ **`15/24 (62.5%, 95% CI [42.7%, 78.8%])`**, `+2/-0` (`+['h5', 'h9']` / `-[]`), two-sided exact McNemar **`p = 0.5`**.
- **Pillars 2–4 atop Pillar 1 (`Pillar 1 Only H2 -> Full H3`, 3-Run Majority `SQL-EX`)**: `21/24 (87.5%, 95% CI [69.0%, 95.7%])` $\to$ **`21/24 (87.5%, 95% CI [69.0%, 95.7%])`**, `+0/-0` (`+[]` / `-[]`), two-sided exact McNemar **`p = 1`**.
- **Pillars 2–4 atop Pillar 1 (`Pillar 1 Only H2 -> Full H3`, 3-Run Majority `TA`)**: `17/24 (70.8%, 95% CI [50.8%, 85.1%])` $\to$ **`19/24 (79.2%, 95% CI [59.5%, 90.8%])`**, `+2/-0` (`+['h4', 'h22']` / `-[]`), two-sided exact McNemar **`p = 0.5`**.
- **Pillar 1 Out-of-Sample Gain (`Pillars 2–4 Only H1 -> Full H3`, 3-Run Majority `SQL-EX`)**: `16/24 (66.7%, 95% CI [46.7%, 82.0%])` $\to$ **`21/24 (87.5%, 95% CI [69.0%, 95.7%])`**, `+5/-0` (`+['h4', 'h10', 'h19', 'h20', 'h23']` / `-[]`), two-sided exact McNemar **`p = 0.0625`**.
- **Overall Four-Pillar Out-of-Sample Gain (`Bare H0 -> Full H3`, 3-Run Majority `SQL-EX`)**: `16/24 (66.7%, 95% CI [46.7%, 82.0%])` $\to$ **`21/24 (87.5%, 95% CI [69.0%, 95.7%])`**, `+5/-0` (`+['h4', 'h10', 'h19', 'h20', 'h23']` / `-[]`), two-sided exact McNemar **`p = 0.0625`**.
- **Overall Four-Pillar Out-of-Sample Gain (`Bare H0 -> Full H3`, 3-Run Majority `TA`)**: `13/24 (54.2%, 95% CI [35.1%, 72.1%])` $\to$ **`19/24 (79.2%, 95% CI [59.5%, 90.8%])`**, `+6/-0` (`+['h4', 'h9', 'h10', 'h19', 'h20', 'h23']` / `-[]`), two-sided exact McNemar **`p = 0.03125`**.
- **DeepSeek-V4.1-Flash Out-of-Sample Gain (`Bare -> Full`, `SQL-EX` = `TA`)**: `15/24 (62.5%, 95% CI [42.7%, 78.8%])` $\to$ **`19/24 (79.2%, 95% CI [59.5%, 90.8%])`**, `+4/-0` (`+['h4', 'h19', 'h20', 'h23']` / `-[]`), two-sided exact McNemar **`p = 0.125`**.
- **qwen3.7-flash Out-of-Sample Gain (`Bare -> Full`, `TA`)**: `11/24 (45.8%, 95% CI [27.9%, 64.9%])` $\to$ **`14/24 (58.3%, 95% CI [38.8%, 75.5%])`**, `+7/-4` (`+['h4', 'h5', 'h7', 'h13', 'h16', 'h19', 'h20']` / `-['h3', 'h12', 'h18', 'h22']`), two-sided exact McNemar **`p = 0.5488`**.

---

## 9. Table 6: Head-to-Head Evaluation Against Pinned SOTA Pipelines (`DeepSeek-V4.1-Flash`, `T=0.0`, 60s Circuit Breaker)

### 9.1 Public English Benchmarks (`BIRD Dev` Official Set-EX & `Spider 2.0-Lite` Official DataFrame EX, Zero Domain Lexicon)

| Panel | System | N | Orig. EX (%) | Hyb. EX (%) | Hyb. 1-Shot (%) | Hyb. SLA@30s (%) | Hyb. VSR (%) | Avg Rev. | Avg Latency (s) | Mart Traps | Avg API Tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BIRD 11-DB Full | DAIL-SQL (5-shot) | 1532 | 40.47% | **38.45%** | 38.45% | 38.45% | 95.4% | 0.00 | 1.59s | 8 | 2,440 |
| BIRD 11-DB Full | **SteinerMart (Ours)** | 1532 | 58.55% | **58.36%** | 54.05% | 58.29% | 99.3% | 0.31 | 7.16s | 1 | 40,393 |
| BIRD 3-DB Core | DAIL-SQL (5-shot) | 409 | 34.96% | **34.47%** | 34.47% | 34.47% | 94.6% | 0.00 | 1.85s | 0 | 3,616 |
| BIRD 3-DB Core | DIN-SQL | 409 | 54.52% | **54.28%** | 52.57% | 54.28% | 98.8% | 0.07 | 5.71s | 0 | 41,581 |
| BIRD 3-DB Core | MAC-SQL | 409 | 57.46% | **57.70%** | 54.52% | 57.70% | 99.5% | 0.12 | 2.86s | 2 | 11,088 |
| BIRD 3-DB Core | CHESS (Pinned IR+SS+CG) | 409 | 58.68% | **59.41%** | 57.95% | 59.17% | 100.0% | 0.04 | 7.14s | 1 | 25,431 |
| BIRD 3-DB Core | **SteinerMart (Ours)** | 409 | 58.92% | **57.95%** | 55.01% | 57.95% | 100.0% | 0.20 | 6.70s | 0 | 38,661 |
| Spider 2.0-Lite | DAIL-SQL (0-shot) | 135 | 29.63% | **33.33%** | 33.33% | 33.33% | 80.7% | 0.00 | 2.80s | 0 | 3,099 |
| Spider 2.0-Lite | DIN-SQL | 135 | 31.11% | **30.37%** | 25.19% | 30.37% | 84.4% | 0.30 | 10.73s | 0 | 34,963 |
| Spider 2.0-Lite | MAC-SQL | 135 | 34.81% | **35.56%** | 28.89% | 34.81% | 95.6% | 0.33 | 11.04s | 0 | 13,103 |
| Spider 2.0-Lite | CHESS (Pinned IR+SS+CG) | 135 | 40.00% | **35.56%** | 30.37% | 34.81% | 92.6% | 0.20 | 11.82s | 0 | 22,691 |
| Spider 2.0-Lite | **SteinerMart (Ours)** | 135 | 42.96% | **40.74%** | 20.74% | 40.00% | 94.1% | 1.58 | 13.03s | 1 | 63,129 |

### 9.2 Chinese Enterprise Hybrid Warehouse (`mart_slice_mp`, 31 Tables, 524 Columns: `M1–M64` & Blind Held-Out `H1–H24`)

| Suite | System | SQL-Only EX (%) | All-Scenario EX (%) | 1-Shot (%) | SLA@30s (%) | VSR (%) | Avg Rev. | Avg Latency (s) | Uncached / Unique Episode Tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1–M64` (60 SQL / 64 All) | DAIL-SQL (0-shot) | 41/60 (68.33%) | **41/64 (64.06%)** | 64.06% | 64.06% | 93.8% | 0.00 | 2.53s | 19,511 |
| `M1–M64` (60 SQL / 64 All) | DIN-SQL | 37/60 (61.67%) | **37/64 (57.81%)** | 29.69% | 57.81% | 92.2% | 0.55 | 8.83s | 235,169 |
| `M1–M64` (60 SQL / 64 All) | MAC-SQL | 34/60 (56.67%) | **34/64 (53.12%)** | 45.31% | 53.12% | 95.3% | 0.48 | 12.96s | 53,176 |
| `M1–M64` (60 SQL / 64 All) | CHESS (Pinned IR+SS+CG + CJK) | 35/60 (58.33%) | **35/64 (54.69%)** | 48.44% | 54.69% | 100.0% | 0.11 | 11.81s | 71,148 |
| `M1–M64` (60 SQL / 64 All) | **SteinerMart (Ours)** | 52/60 (86.67%) | **56/64 (87.50%)** | 75.00% | 79.69% | 98.4% | 0.20 | 18.24s | 82,261 (18,156 unique) |
| `H1–H24` Blind (22 SQL / 24 All) | DAIL-SQL (0-shot) | 14/22 (63.64%) | **14/24 (58.33%)** | 58.33% | 58.33% | 91.7% | 0.00 | 2.04s | 19,387 |
| `H1–H24` Blind (22 SQL / 24 All) | DIN-SQL | 15/22 (68.18%) | **15/24 (62.50%)** | 45.83% | 62.50% | 91.7% | 0.42 | 8.44s | 235,341 |
| `H1–H24` Blind (22 SQL / 24 All) | MAC-SQL | 18/22 (81.82%) | **18/24 (75.00%)** | 75.00% | 75.00% | 100.0% | 0.29 | 12.39s | 48,770 |
| `H1–H24` Blind (22 SQL / 24 All) | CHESS (Pinned IR+SS+CG + CJK) | 16/22 (72.73%) | **16/24 (66.67%)** | 66.67% | 66.67% | 100.0% | 0.00 | 10.57s | 64,626 |
| `H1–H24` Blind (22 SQL / 24 All) | **SteinerMart (Ours)** | 17/22 (77.27%) | **19/24 (79.17%)** | 62.50% | 79.17% | 100.0% | 0.29 | 10.70s | 85,630 (17,994 unique) |
