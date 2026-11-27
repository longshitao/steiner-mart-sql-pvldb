# ==============================================================================
# SteinerMart -- Reproducible Artifact Evaluation Image (Python 3.11)
# ==============================================================================
# Build:
#   docker build -t steiner-mart-sql:latest .
#
# Run (100% offline deterministic reproduction: 97 tests [95 pass, 2 skip offline], Theorems 1-2 & Propositions 1-2, Tables 1/2B/3A, BIRD-HybridMart):
#   docker run --rm --network=none steiner-mart-sql:latest
#
# Run (with live LLM API via host LiteLLM or .env):
#   docker run --rm --network=host --env-file .env steiner-mart-sql:latest bash scripts/reproduce_all.sh --with-llm
# ==============================================================================

FROM python:3.11-slim

ARG PIP_INDEX_URL=""
ARG PREWARM_FASTEMBED=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    PYTHON_BIN=/usr/local/bin/python

WORKDIR /app

# Minimal OS runtime library for onnxruntime (fastembed)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 1) Install Python dependencies first for clean Docker layer caching
COPY requirements.txt pyproject.toml ./
RUN if [ -n "${PIP_INDEX_URL}" ]; then \
      pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r requirements.txt; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

# 2) Pre-warm DuckDB FTS extension (bundled into image for offline runs)
RUN python -c "import duckdb; c = duckdb.connect(':memory:'); c.execute('INSTALL fts'); c.execute('LOAD fts'); print('DuckDB', duckdb.__version__, 'FTS pre-warmed')"

# 3) Optionally pre-warm BAAI/bge-small-zh-v1.5 for offline Table 2B dense retrieval
RUN if [ "${PREWARM_FASTEMBED}" = "1" ]; then \
      mkdir -p "${FASTEMBED_CACHE_PATH}" && \
      python -c "from fastembed import TextEmbedding; m = TextEmbedding(model_name='BAAI/bge-small-zh-v1.5'); list(m.embed(['warmup'])); print('FastEmbed bge-small-zh-v1.5 pre-warmed')"; \
    fi

# 4) Copy repository source, DuckDB slices, benchmarks, tests, and paper sources
COPY README.md .env.example ./
COPY app/ ./app/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY paper/ ./paper/

RUN pip install --no-cache-dir --no-deps -e . \
    && chmod +x scripts/reproduce_all.sh

# Default entrypoint executes full deterministic artifact verification
CMD ["bash", "scripts/reproduce_all.sh"]
