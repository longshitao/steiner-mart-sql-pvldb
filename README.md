# SteinerMart: Role-Weighted Directed Steiner Closure and Cascaded Deterministic Intent Grounding for Text-to-SQL over Hybrid Fact-and-Mart Warehouses

**SteinerMart** is a training-free, deterministic Text-to-SQL architecture designed for **Hybrid Fact-and-Mart Enterprise Data Warehouses**, where normalized transactional fact and dimension tables ($\mathcal{V}_{\text{fact}}, \mathcal{V}_{\text{dim}}$) coexist with dozens of pre-aggregated materialized summary marts ($\mathcal{V}_{\text{mart}}$, e.g., `metric_*`) and defensive negative column comments.

Unlike academic benchmarks built over clean third-normal-form (3NF) schemas or aided by human-annotated per-query `evidence` strings, production analytical warehouses exhibit three coupled failure modes that cause silent accuracy collapse (`VSR = 100%`, zero SQL syntax errors, yet corrupted query results):
1. **Topological Ambiguity in Hybrid Schemas**: Co-locating base tables and materialized summary marts creates dual-role cyclic triangles, unintended 2-hop summary-mart bypasses (*topological wormhole detours*), and cross-grain $1:N$ / two-arm Chasm fan-out traps.
2. **Negative-Instruction Retrieval Pollution**: Defensive column comments (e.g., *"Promotional loyalty points; do NOT use as sales revenue / 奖励积分；勿当销售额"*) cause rank inversion in both standard BM25 and dense bi-encoder retrievers (*dense negation blindness*).
3. **Absence of Human Oracle Evidence vs. Static Prompt Bloat**: Replacing per-query human hints by dumping full enterprise dictionaries and full-schema DDLs into a static prompt inflates token cost while failing to resolve instance-level homonyms and product hierarchy granularity.

---

## Architectural Pillars

1. **Pillar 1 — Cascaded Deterministic Intent Grounding ($\Phi_{\text{Tier-3}} \circ \Phi_{\text{Tier-2}}$) vs. Frozen Meta-Skills ($\mathcal{K}_{\text{skill}}$)**  
   (`app/services/orm_intent/preprocess.py`, `app/services/orm_intent/morning_board_intent.py`)  
   Decomposes pre-generation context into frozen $O(1)$-token relational meta-skills ($\mathcal{K}_{\text{skill}}$) and $O(|q|)$-token query-conditioned deterministic grounding synthesized directly from the DuckDB slice (`intent_lexicon`, L0–L5 product catalog, homonymous entity disambiguation, and composite multi-turn state guards).

2. **Pillar 2 — Dual-View Negation-Stripped Disjoint BM25F (`5:2:1`) & Hybrid Retrieval**  
   (`app/services/orm_schema/negation_strip.py`, `app/services/orm_schema/search_table_schema.py`)  
   Maintains a **Dual-View** metadata representation: defensive negative clauses remain intact in the LLM DDL view while a regular-grammar operator $\Psi_{\neg}$ (`_drop_negated_for_fts`) strips prohibitive clauses prior to indexing into three pairwise-disjoint lexical buckets (`ident_text : syn_text : comment_text = 5.0 : 2.0 : 1.0`, **Proposition 4** exact lexical zeroing) and `bge-small-zh-v1.5` dense vectors.

3. **Pillar 3 — Permutation-Invariant Query-Conditioned Directed Weighted `MultiDiGraph` Steiner Closure**  
   (`app/services/orm_schema/schema_graph.py`, `app/services/orm_schema/resolve_join_closure.py`)  
   Models the hybrid warehouse as an attributed `nx.MultiDiGraph` with asymmetric directional edge weights ($w_{\text{fwd}}=1.0, w_{\text{rev}}=2.0$), symmetric pairwise closure $w_H(\{u,v\}) = \min(C^*(u\to v), C^*(v\to u))$ (**Proposition 1** seed-order permutation invariance), and **Bounded-Hop Penalty Calibration** for $|S| \ge 3$ ($\lambda_{\text{sum}} > B(L_{\max}) - 2w_{\text{fwd}} = 4.0$ and $\lambda_{\text{role}} > B(L_{\max}) - w_{\text{fwd}} = 5.0$, where $B(k) = \lceil k/2 \rceil w_{\text{fwd}} + \lfloor k/2 \rfloor w_{\text{rev}}$) ensuring **Stranger-Mart Immunity**, **Role-Conflict Exclusion**, and **Role Consistency** on dual-attribution triangles (**Proposition 2**; unrequested wormhole edges excluded via **Corollary 1**), paired with bag-join multiplicity formulas via reverse-edge count $\Delta_{\text{fanout}}(T) = \sum_{e \in E_T} w_{\text{dir}}(e) - |E_T|$ (**Proposition 3**).

4. **Pillar 4 — Compile-Time ORM Internalization & Pre-Execution Gates**  
   (`app/services/orm_schema/render_schema_catalog.py`, `app/services/orm_schema/table_gate.py`)  
   Compiles SQLAlchemy 2.0 declarative models into a self-contained DuckDB analytical slice at build time and enforces `TABLE_GATE`, `JOIN_GATE`, and `GRAIN_GATE` prior to SQL execution, cutting persistent system prompt overhead by **71.6%** (`24,235` $\to$ `6,886` Qwen2.5 BPE tokens; `-97.5%` on schema/map sections) with zero hallucinated tables or unverified joins.

---

## Repository Structure

```text
steiner-mart-sql/
├── app/
│   ├── core/                       # Stdlib Config, AsyncOpenAI Pool & Native Tool-Calling Runtime (Zero Agent Framework Deps)
│   └── services/
│       ├── orm_schema/             # Directed Steiner Closure, Dual-View 3-Tier BM25F, Pre-Execution Gates & Ablation Config
│       ├── orm_intent/             # Cascaded Tier-2/Tier-3 Intent Grounding, Hierarchical Grain Gate & Term Notice
│       ├── mart/                   # Golden Case Store & Hierarchical Product Map Lookup
│       ├── linear_analysis/        # Read-only DuckDB URL Cache (duckdb_url.py)
│       ├── briefing_card/          # Read-only DuckDB Dataset Opener (open_dataset.py)
│       └── result_briefing_agent.py# Result Briefing Sub-Agent
├── benchmarks/
│   ├── run_operator_ablations.py   # Deterministic Operator Ablations (Tables 1, 2B, 3A)
│   ├── run_e2e_ablation_matrix.py  # Track A Controlled 10-Arm E2E Ablation, Cross-Backbone & Held-Out Suite (Tables 2A, 3B, 5)
│   ├── run_enterprise_sota_eval.py # Enterprise SOTA Head-to-Head (DAIL-SQL, DIN-SQL, MAC-SQL, CHESS+CJK vs. SteinerMart; Table 6D-E)
│   ├── external_baselines/         # Pinned Open-Source Baseline Adapters (DAIL-SQL, DIN-SQL, MAC-SQL, CHESS IR+SS+CG)
│   ├── export_paper_tables.py      # Automated JSON -> Booktabs LaTeX & Markdown Table Exporter (Tables 1-6)
│   ├── export_paper_figures.py     # Automated JSON -> IEEE Vector PDF Figure Exporter (Figure 3)
│   ├── results/                    # Recorded Structured JSON Evaluation Logs (Zero Manual Edits)
│   └── bird_mart_aug/              # Track B BIRD-HybridMart (60q) + Real BIRD Dev (1,532q) & Spider 2.0-Lite (135q) Pipelines (Tables 4, 6A-C)
├── tests/
│   ├── orm_mart/                   # Enterprise Noodle Warehouse Slice (mart_slice_mp.duckdb), M1-M64 & Blind H1-H24 Scenarios & Harness
│   ├── orm_code_graph/             # Shared Harness Primitives & Unweighted Graph Baseline (resolve_join_closure.py)
│   ├── test_steinermart_theorems.py# Property-Based & Tightness Counterexample Tests for Propositions 1-4
│   ├── test_bird_hybrid_mart.py    # Synthetic BIRD-HybridMart Schema, Gold SQL & Trap Tests
│   └── test_ablation_config.py     # Non-Intrusive Runtime Ablation Context Tests
├── paper/
│   ├── paper_main_pvldb.tex        # Official PVLDB Vol. 20 (acmart.cls + pvldb.sty) Manuscript
│   ├── paper_main_pvldb.pdf        # Compiled PVLDB Manuscript PDF (12 pages main text + references)
│   ├── paper_main_IEEEtran.tex     # IEEE Conference (IEEEtran.cls, ICDE) Manuscript
│   ├── paper_main_IEEEtran.pdf     # Compiled IEEEtran Manuscript PDF (12 pages main text + references)
│   ├── references.bib              # Verified BibTeX Bibliography
│   ├── EXPERIMENT_RESULTS.md       # Auto-Generated Empirical Ledger & Reproduction Commands
│   ├── figures/                    # TikZ & Matplotlib Vector Figures (fig1, fig2, fig3)
│   └── tables/                     # Auto-Generated Booktabs LaTeX Tables (table1..table6.tex)
├── Dockerfile                      # Air-Gapped Reproducible Artifact Image (Python 3.11 + DuckDB FTS + bge-small-zh)
├── pyproject.toml                  # Tiered PEP 621 Dependencies (6 Core Packages + Optional Extras)
└── scripts/
    └── reproduce_all.sh            # One-Click Artifact Evaluation & Paper Reproduction Script
```

---

## Paper Artifact & Table Reproduction Index

All empirical numbers reported in [`paper/paper_main_pvldb.tex`](paper/paper_main_pvldb.tex) and [`paper/EXPERIMENT_RESULTS.md`](paper/EXPERIMENT_RESULTS.md) are generated deterministically from DuckDB and recorded LLM execution traces without manual editing.

| Paper Component | Target Scope | Evaluation / Verification Script | Output Artifact & LaTeX Table |
| :--- | :--- | :--- | :--- |
| **Propositions 1–4** | Seed-Order Permutation Invariance, Bounded-Hop Penalty Calibration (+ Tightness Counterexamples), Bag-Join Multiplicity Inflation, Flat-BM25 Inversion Criterion & Dual-View Lexical Zeroing | `pytest tests/test_steinermart_theorems.py` | 4 property tests over all 17 enterprise seed sets ($|S|!$ permutations), 12 `BIRD-HybridMart` fan-out queries & 463 cards (`100%` pass) |
| **Table 1** | Track A Join Closure Ablation (`31` tables, $\binom{31}{2}=465$ pairs + `17` multi-table business seeds, 5 graph arms) | `benchmarks/run_operator_ablations.py` | `benchmarks/results/operator_ablations.json` $\to$ [`paper/tables/table1_join_closure.tex`](paper/tables/table1_join_closure.tex) |
| **Table 2A** | Track A 10-Arm End-to-End Controlled Ablation, `1-Shot` & `SLA@30s` (`12` core scenarios on `qwen3.7-max`) + Deep-Water `M30–M64` Flash De-Ceiling Ablation | `benchmarks/run_e2e_ablation_matrix.py --suite core` / `--suite deepwater` | `benchmarks/results/e2e_ablation_matrix.json`, `e2e_deepwater_ablation.json` $\to$ [`paper/tables/table2a_e2e_ablation.tex`](paper/tables/table2a_e2e_ablation.tex) |
| **Table 2B** | Track A Dual-View Hybrid Retrieval Ablation (`463` schema cards: `37` SBIZ intents, `20` synonyms, `16` negation traps) | `benchmarks/run_operator_ablations.py` | `benchmarks/results/operator_ablations.json` $\to$ [`paper/tables/table2b_retrieval_ablation.tex`](paper/tables/table2b_retrieval_ablation.tex) |
| **Table 3A** | Compile-Time ORM Internalization Token Ledger (`24,235` $\to$ `6,886` Qwen2.5 BPE tokens, `-71.6%`) & Pre-Execution Gates (`100%`) | `benchmarks/run_operator_ablations.py` | `benchmarks/results/operator_ablations.json` $\to$ [`paper/tables/table3a_prompt_gate_ledger.tex`](paper/tables/table3a_prompt_gate_ledger.tex) |
| **Table 3B** | Cross-Backbone Generalization & `SLA@30s` (`qwen3.7-max`, `qwen3.7-plus`, `qwen3.7-flash`, `DeepSeek-V4.1-Flash`, `Gemini 3.8 Flash` thinking vs. `nothink`) + Full `M1–M64` Anchor | `benchmarks/run_e2e_ablation_matrix.py --models cross` | `benchmarks/results/e2e_ablation_matrix.json`, `e2e_full64_bare.json`, `e2e_full64_full.json` $\to$ [`paper/tables/table3b_cross_backbone.tex`](paper/tables/table3b_cross_backbone.tex) |
| **Table 4** | Track B `BIRD-HybridMart` Controlled Post-Seed (Panel A) & Identifier-Free Open-Seed `BIRD-HybridMart-NL` (Panel B) (`60` queries, 7 Arms: `B1`–`B5`, `B2g`, `B4g`) | `benchmarks/bird_mart_aug/run_bird_mart_eval.py` (`--seed-mode oracle_rule` / `open_retrieval`) | `benchmarks/results/bird_hybrid_mart_eval.json`, `bird_hybrid_mart_open_nl.json` $\to$ [`paper/tables/table4_bird_hybrid_mart.tex`](paper/tables/table4_bird_hybrid_mart.tex) |
| **Table 5** | Blind Held-Out Enterprise Suite (`H1–H24`, engine frozen at tag `heldout-freeze`): Dual-Backbone $2\times 2$ Factorial (`qwen3.7-max` 3 passes, `qwen3.7-flash`, `DeepSeek-V4.1-Flash`) | `benchmarks/run_e2e_ablation_matrix.py --suite heldout` | `benchmarks/results/e2e_heldout.json` $\to$ [`paper/tables/table5_heldout_factorial.tex`](paper/tables/table5_heldout_factorial.tex) |
| **Table 6** | Unified 5-Panel External & Enterprise SOTA Matrix (`deepseek-flash`, `T=0.0`, `60s` circuit breaker): Full BIRD Dev (`1,532q`), Core 3-DB BIRD (`409q`), Spider 2.0-Lite Local (`135q`), Enterprise `M1–M64` & Blind `H1–H24` across `DAIL-SQL`, `DIN-SQL`, `MAC-SQL`, `CHESS`, and `SteinerMart` | `benchmarks/bird_mart_aug/run_batch1.py`, `run_batch2.py`, `run_batch3.py`, `benchmarks/run_enterprise_sota_eval.py` | `benchmarks/results/batch3_full_external_matrix.json`, `enterprise_sota_baselines.json`, `e2e_full64_deepseek_flash.json` $\to$ [`paper/tables/table6_external_sota.tex`](paper/tables/table6_external_sota.tex) |

### LiteLLM Gateway & `.env` Model Alias Mapping

All backbone model aliases used by the harness and benchmark runners are configurable in `.env` (see [`.env.example`](.env.example) and [`app/core/config.py`](app/core/config.py)) and map deterministically on the LiteLLM proxy to fixed upstream model versions:

| `.env` Configuration Key | Default LiteLLM Alias | Upstream Provider & Endpoint | Exact Upstream Model ID & Version |
| :--- | :--- | :--- | :--- |
| `AGENT_LINEAR_MODEL` / `MART_AGENT_MODEL` | `qwen-max` | Alibaba DashScope (`openai/qwen3.7-max`) | **`qwen3.7-max`** (`enable_thinking=false`) |
| `AGENT_ORCHESTRATION_MODEL` | `qwen-plus` | Alibaba DashScope (`openai/qwen3.7-plus`) | **`qwen3.7-plus`** (`enable_thinking=false`) |
| `AGENT_MODEL` / `AGENT_BRIEFING_MODEL` | `qwen-chat` | Alibaba DashScope (`openai/qwen3.7-flash`) | **`qwen3.7-flash`** (`enable_thinking=false`) |
| `AGENT_DEEPSEEK_MODEL` | `deepseek-flash` | DeepSeek Official API (`https://api.deepseek.com/v1`) | **`DeepSeek-V4.1-Flash`** (API ID: `deepseek-flash`, `thinking=disabled`) |
| `AGENT_GEMINI_MODEL` | `gemini-3.8-flash` / `gemini-3.8-flash-nothink` | Google AI Studio (`generativelanguage.googleapis.com`) | **`Gemini 3.8 Flash`** (`models/gemini-3.8-flash`, default thinking & `reasoning_effort=low`) |
| `CROSS_BACKBONE_MODELS` | `qwen-max,qwen-plus,qwen-chat,deepseek-flash,gemini-3.8-flash,gemini-3.8-flash-nothink` | Unified LiteLLM Proxy (`http://localhost:4000/v1`) | All 6 model aliases across 3 families (`--models cross`) |

---

## Quick Start & Step-by-Step Reproduction Guide

SteinerMart supports **two equivalent zero-bloat execution modes**:
- **Mode 1 — Docker Image (Fastest, One-Command Air-Gapped Artifact)**
- **Mode 2 — Local Python 3.11 (`conda` / `venv`) Environment**

---

### Mode 1: Run via Docker Image (Recommended for Artifact Evaluation)

The repository provides an air-gapped Python 3.11 Docker image (`~266 MB` compressed; built from [`Dockerfile`](Dockerfile) with [`.dockerignore`](.dockerignore) excluding `.env`, `.git`, and private packaging scripts) where DuckDB `fts` and `BAAI/bge-small-zh-v1.5` are pre-warmed inside the image for **100% offline reproduction**.

#### Step 1: Obtain the Docker Image (Choose Any Option)

- **Option A — Pull Pre-Built Image from GitHub Container Registry (GHCR)**:
  ```bash
  docker pull ghcr.io/longshitao/steiner-mart-sql-pvldb:latest
  docker tag ghcr.io/longshitao/steiner-mart-sql-pvldb:latest steiner-mart-sql:latest
  ```
- **Option B — Load Offline Image Archive (`steiner-mart-sql-image.tar.gz`) from [GitHub Releases](https://github.com/longshitao/steiner-mart-sql-pvldb/releases)**:
  ```bash
  docker load < steiner-mart-sql-image.tar.gz
  ```
- **Option C — Build Locally from `Dockerfile`**:
  ```bash
  # Optional: pass --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
  docker build -t steiner-mart-sql:latest .
  ```

#### Step 2: Run Offline & Live Benchmarks in Docker

```bash
# 1) One-command 100% offline reproduction (--network=none):
#    Runs FTS check, --self-check, 97 tests (Theorems 1-2 & Propositions 1-2), Tables 1/2B/3A, BIRD-HybridMart 60q, LaTeX tables & Fig. 3
docker run --rm --network=none steiner-mart-sql:latest

# 2) Export regenerated tables/figures directly to your host ./paper directory:
docker run --rm --network=none -v "$(pwd)/paper:/app/paper" steiner-mart-sql:latest

# 3) Run live LLM benchmarks (Tables 2A, 3B, 4) using host LiteLLM or external OpenAI-compatible API:
docker run --rm --network=host --env-file .env steiner-mart-sql:latest \
  bash scripts/reproduce_all.sh --with-llm

# 4) Run targeted enterprise scenarios (e.g., m1, m34) inside the container:
docker run --rm --network=host --env-file .env steiner-mart-sql:latest \
  python -m tests.orm_mart.harness.run_mart_agent \
    --db tests/orm_mart/mart_slice_mp.duckdb --cases m1,m34
```

---

### Mode 2: Run in a Local Clean Python 3.11 Environment (`steiner`)

SteinerMart has **zero external agent-framework dependencies** (no LangChain, LlamaIndex, Microsoft Agent Framework, FastAPI, Pydantic, or SQLAlchemy at runtime). Only **6 lightweight core packages** (`duckdb`, `networkx`, `PyYAML`, `jieba`, `tokenizers`, `pytest`) are required for the deterministic engine, Theorems 1–2 & Propositions 1–2, unified offline BPE token counting, and `BIRD-HybridMart` offline build; optional extras add dense vector retrieval (`fastembed`), vector plots (`matplotlib`), and OpenAI-compatible LLM calls (`openai`).

```bash
# Option A: Conda / Mamba (recommended, Python 3.11)
conda create -n steiner python=3.11 -y
conda activate steiner

# Option B: Standard Python venv
# python3.11 -m venv .venv && source .venv/bin/activate

# Install minimal core only (deterministic engine + 97 tests + BIRD-HybridMart build):
pip install -e .

# Or install all optional extras (adds fastembed for Table 2B, matplotlib for Fig. 3, openai for LLM runs):
pip install -e ".[all]"
# Equivalent via requirements.txt:
# pip install -r requirements.txt
```

**First-time DuckDB FTS Extension Bootstrap (required once per DuckDB version):**
```bash
python -c "import duckdb; c = duckdb.connect(':memory:'); c.execute('INSTALL fts'); c.execute('LOAD fts'); print('DuckDB', duckdb.__version__, 'FTS ready')"
```
*(Note: `scripts/reproduce_all.sh` runs this bootstrap check automatically.)*

---

### 2. One-Click Offline Verification & Deterministic Tables (`< 90s`, No API Key Required)

Runs the DuckDB FTS check, harness `--self-check`, all **97** selected unit & formal property tests (95 pass and 2 skip offline; **Theorems 1–2 & Propositions 1–2**), deterministic operator ablations (**Tables 1, 2B, 3A**), synthetic **BIRD-HybridMart** DuckDB build (`60` queries across 3 domains), and regenerates all LaTeX tables, Figure 3, and `paper/paper_main_pvldb.pdf`:

```bash
bash scripts/reproduce_all.sh
```

To run individual offline components directly:
```bash
# 1) Tooling & DuckDB slice self-check
python -m tests.orm_mart.harness.run_mart_agent --self-check

# 2) Core unit tests & Theorems 1-2 / Propositions 1-2 property/counterexample verification
python -m pytest \
  tests/test_steinermart_theorems.py \
  tests/test_bird_hybrid_mart.py \
  tests/test_ablation_config.py \
  tests/orm_mart/test_mart_harness.py \
  tests/orm_mart/test_sql_outer_from.py \
  tests/orm_mart/test_term_notice.py \
  tests/orm_mart/test_nl2sql_step6.py \
  tests/orm_mart/test_mart_mp_cases.py \
  -k "not llm and not agent_m and not agent_s" -q

# 3) Deterministic operator ablations (Tables 1, 2B, 3A + CPU latency profile)
python benchmarks/run_operator_ablations.py

# 4) Build & verify synthetic BIRD-HybridMart benchmark (60 verified queries)
python benchmarks/bird_mart_aug/build_bird_hybrid_db.py
python benchmarks/bird_mart_aug/augment_bird_mart.py --demo

# 5) Export Booktabs LaTeX tables & Figure 3 vector PDF from recorded JSON logs
python benchmarks/export_paper_tables.py
python benchmarks/export_paper_figures.py
```

---

### 3. Configuring LiteLLM Proxy or an OpenAI-Compatible Endpoint (`.env`)

> **Important (Docker Image & Offline Mode)**:
> - **Offline verification (`bash scripts/reproduce_all.sh` / `docker run --rm --network=none steiner-mart-sql:latest`) requires NO `.env`, NO API key, and NO LiteLLM.**
> - **The Docker image intentionally does NOT bundle `.env`** (excluded via [`.dockerignore`](.dockerignore) so no credentials are ever baked into the image; only [`.env.example`](.env.example) is included as a template).
> - To run **live LLM benchmarks** (`--with-llm`: Tables 2A, 3B, 4) or interactive Agent Harness runs, create a local `.env` on your host and inject it into Docker via `--env-file .env` (or `-e AGENT_BASE_URL=... -e AGENT_API_KEY=...`).

SteinerMart communicates strictly via the standard **OpenAI Chat Completions API** (`/v1/chat/completions`). Reviewers can choose either **Option A (LiteLLM Proxy)** to reproduce all 5 models (6 reasoning configurations) in Table 3B behind unified aliases, or **Option B (Direct OpenAI-Compatible API)** without LiteLLM.

#### Option A: Using LiteLLM Proxy (Recommended for Full Table 2A / 3B / 4 Reproduction)

1. **Create a minimal `litellm_config.yaml`** mapping the 6 benchmark aliases to your upstream providers (e.g., DashScope / DeepSeek / Google AI Studio):
```yaml
model_list:
  - model_name: qwen-max
    litellm_params:
      model: openai/qwen3.7-max          # or qwen-max / gpt-4o
      api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
      api_key: os.environ/DASHSCOPE_API_KEY
  - model_name: qwen-plus
    litellm_params:
      model: openai/qwen3.7-plus
      api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
      api_key: os.environ/DASHSCOPE_API_KEY
  - model_name: qwen-chat
    litellm_params:
      model: openai/qwen3.7-flash
      api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
      api_key: os.environ/DASHSCOPE_API_KEY
  - model_name: deepseek-flash
    litellm_params:
      model: openai/deepseek-chat
      api_base: https://api.deepseek.com/v1
      api_key: os.environ/DEEPSEEK_API_KEY

general_settings:
  master_key: sk-litellm-master-key
```

2. **Start the LiteLLM Proxy on port `4000`**:
```bash
docker run -d --name litellm-proxy -p 4000:4000 \
  -e DASHSCOPE_API_KEY="sk-your-dashscope-key" \
  -e DEEPSEEK_API_KEY="sk-your-deepseek-key" \
  -v "$(pwd)/litellm_config.yaml:/app/config.yaml:ro" \
  ghcr.io/berriai/litellm:main-latest --config /app/config.yaml --port 4000
```

3. **Create `.env` from `.env.example`**:
```bash
cp .env.example .env
```
Sample `.env` for local LiteLLM Proxy:
```ini
# OpenAI-compatible gateway (LiteLLM Proxy)
AGENT_BASE_URL=http://localhost:4000/v1
AGENT_API_KEY=sk-litellm-master-key
LITELLM_PROXY_BASE_URL=http://localhost:4000/v1
LITELLM_PROXY_API_KEY=sk-litellm-master-key

# Default model aliases exposed by litellm_config.yaml
AGENT_MODEL=qwen-max
AGENT_BRIEFING_MODEL=qwen-chat
AGENT_LINEAR_MODEL=qwen-max
LITELLM_DEFAULT_MODEL=qwen-max

BRIEFING_TIMEOUT_SECONDS=45
```

4. **Passing `.env` to the SteinerMart Docker container**:
   - **Linux / WSL2** (host LiteLLM reachable via `--network=host` at `http://localhost:4000/v1`):
     ```bash
     docker run --rm --network=host --env-file .env steiner-mart-sql:latest \
       bash scripts/reproduce_all.sh --with-llm
     ```
   - **macOS / Windows Docker Desktop** (replace `localhost` with `host.docker.internal` in `.env`, or override with `-e`):
     ```bash
     docker run --rm --env-file .env \
       -e AGENT_BASE_URL=http://host.docker.internal:4000/v1 \
       -e LITELLM_PROXY_BASE_URL=http://host.docker.internal:4000/v1 \
       steiner-mart-sql:latest bash scripts/reproduce_all.sh --with-llm
     ```

#### Option B: Direct OpenAI-Compatible Endpoint (Without LiteLLM)

If you prefer calling a single provider directly (e.g., DashScope, DeepSeek, OpenAI, or OpenRouter) without running LiteLLM, set `.env` to that provider's base URL and real model ID:
```ini
AGENT_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
AGENT_API_KEY=sk-your-provider-api-key
LITELLM_PROXY_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LITELLM_PROXY_API_KEY=sk-your-provider-api-key

AGENT_MODEL=qwen-max
AGENT_BRIEFING_MODEL=qwen-turbo
AGENT_LINEAR_MODEL=qwen-max
LITELLM_DEFAULT_MODEL=qwen-max
```
Then pass `--model <provider-model-id>` (for `run_bird_mart_eval.py` / `run_mart_agent.py`) or `--models <provider-model-id>` (for `run_e2e_ablation_matrix.py`).

#### Verify Connectivity & Available Models
```bash
# Local Python env:
python benchmarks/run_e2e_ablation_matrix.py --list-models

# Or inside Docker:
docker run --rm --network=host --env-file .env steiner-mart-sql:latest \
  python benchmarks/run_e2e_ablation_matrix.py --list-models
```

---

### 4. Running Live LLM Benchmarks & Targeted Agent Scenarios

#### A. One-Click Full Reproduction (Offline + Live LLM Tables 2A, 3B, 4)
```bash
bash scripts/reproduce_all.sh --with-llm
```

#### B. Run Individual Live LLM Paper Tables
```bash
# Table 4: Synthetic BIRD-HybridMart (60 queries x 7 arms: B1-B5, B2g, B4g)
python benchmarks/bird_mart_aug/run_bird_mart_eval.py --concurrency 6

# Table 2A: Track A 10-arm controlled E2E ablation (12 diagnostic scenarios on qwen-max)
python benchmarks/run_e2e_ablation_matrix.py \
  --suite core --models qwen-max \
  --arms full,no_tier3_preprocess,no_grain_gate,no_preprocess,no_dir_weights,no_role_tag,no_neg_strip_flat_bm25,no_pre_gates,no_preprocess_no_graph_weights,bare_baseline \
  --concurrency 4 --retry-transient 2 --resume

# Table 3B: Cross-backbone generalization (qwen-plus, qwen-chat, deepseek-flash, gemini-3.8-flash, gemini-3.8-flash-nothink)
python benchmarks/run_e2e_ablation_matrix.py \
  --suite core --models qwen-plus,qwen-chat,deepseek-flash,gemini-3.8-flash,gemini-3.8-flash-nothink \
  --arms bare_baseline,full \
  --concurrency 4 --retry-transient 2 --resume

# Optional: Write fresh verification runs to a separate path without overwriting recorded paper JSONs
# Add: --out /tmp/steiner_verify/e2e_ablation_matrix.json
```

#### C. Run Targeted Enterprise Scenarios (`M1–M64`) & Ablation Flags
```bash
# Default full SteinerMart on selected enterprise scenarios
python -m tests.orm_mart.harness.run_mart_agent \
  --db tests/orm_mart/mart_slice_mp.duckdb \
  --cases m1,m34,m41,m50

# Example: Run with controlled ablation flags (non-destructive runtime context)
python -m tests.orm_mart.harness.run_mart_agent \
  --db tests/orm_mart/mart_slice_mp.duckdb \
  --cases m34 \
  --ablation no_dir_weights,no_pre_gates
```

---

### 5. Troubleshooting Tips
- **Local LiteLLM Proxy & System HTTP Proxy**: `run_mart_agent.py` automatically appends `127.0.0.1,localhost,::1` to `NO_PROXY` so local gateway traffic bypasses corporate HTTP proxies.
- **DuckDB Version Compatibility**: Verified on both DuckDB `1.5.x` and `2.0.x`. Because DuckDB caches extensions per minor/major version, always run `INSTALL fts; LOAD fts;` once after upgrading DuckDB.
- **Optional HTTP/2**: `app/core/openai_client.py` automatically enables HTTP/2 if `h2` is installed and falls back cleanly to HTTP/1.1 otherwise.
- **Compiling the Manuscript**: `cd paper && tectonic paper_main_pvldb.tex` builds `paper/paper_main_pvldb.pdf` (PVLDB Vol. 20).
