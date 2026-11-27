#!/usr/bin/env bash
# ==============================================================================
# SteinerMart -- One-Click Artifact Evaluation & Paper Table/Figure Reproduction
# ==============================================================================
# Usage:
#   bash scripts/reproduce_all.sh              # Deterministic offline suite (no API key needed)
#   bash scripts/reproduce_all.sh --with-llm   # Full suite including live LLM E2E runs (requires .env / LiteLLM)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
  elif [[ -x "${HOME}/miniforge3/envs/steiner/bin/python" ]]; then
    PYTHON_BIN="${HOME}/miniforge3/envs/steiner/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

WITH_LLM=0
for arg in "$@"; do
  case "${arg}" in
    --with-llm)
      WITH_LLM=1
      ;;
    -h|--help)
      echo "Usage: bash scripts/reproduce_all.sh [--with-llm]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: ${arg}" >&2
      exit 1
      ;;
  esac
done

echo "======================================================================"
echo " SteinerMart Artifact Reproduction Pipeline"
echo " Repo Root  : ${REPO_ROOT}"
echo " Python Bin : ${PYTHON_BIN}"
echo " Live LLM   : ${WITH_LLM}"
echo " Timestamp  : $(date -Iseconds)"
echo "======================================================================"

echo ""
echo "[0/6] Ensuring DuckDB FTS extension is installed for current DuckDB version..."
"${PYTHON_BIN}" -c "import duckdb; c=duckdb.connect(':memory:');
try:
    c.execute('LOAD fts')
except Exception:
    c.execute('INSTALL fts'); c.execute('LOAD fts')
print('[OK] DuckDB', duckdb.__version__, 'FTS ready')"

echo ""
echo "[1/6] Harness & DuckDB Tooling Self-Check..."
"${PYTHON_BIN}" -m tests.orm_mart.harness.run_mart_agent --self-check

echo ""
echo "[2/6] Running Core Unit Tests & Propositions 1-4 Property Verification (pytest)..."
"${PYTHON_BIN}" -m pytest \
  tests/test_steinermart_theorems.py \
  tests/test_bird_hybrid_mart.py \
  tests/test_heldout_suite.py \
  tests/test_ablation_config.py \
  tests/orm_mart/test_mart_harness.py \
  tests/orm_mart/test_sql_outer_from.py \
  tests/orm_mart/test_term_notice.py \
  tests/orm_mart/test_nl2sql_step6.py \
  tests/orm_mart/test_mart_mp_cases.py \
  -k "not llm and not agent_m and not agent_s" -q

echo ""
echo "[3/6] Reproducing Deterministic Operator Ablations (Tables 1, 2B, 3A)..."
"${PYTHON_BIN}" benchmarks/run_operator_ablations.py

echo ""
echo "[4/6] Building & Verifying Synthetic Hybrid Warehouse Benchmark (BIRD-HybridMart)..."
"${PYTHON_BIN}" benchmarks/bird_mart_aug/build_bird_hybrid_db.py
"${PYTHON_BIN}" benchmarks/bird_mart_aug/augment_bird_mart.py --demo >/dev/null
echo "[OK] BIRD-HybridMart DuckDB & 4-trap structural demo verified."

if [[ "${WITH_LLM}" -eq 1 ]]; then
  echo ""
  echo "[5/6] Running Live LLM Evaluations (Tables 2A, 3B, 4)..."
  "${PYTHON_BIN}" benchmarks/bird_mart_aug/run_bird_mart_eval.py --concurrency 6
  "${PYTHON_BIN}" benchmarks/run_e2e_ablation_matrix.py \
    --suite core \
    --models qwen-max \
    --arms full,no_tier3_preprocess,no_grain_gate,no_preprocess,no_dir_weights,no_role_tag,no_neg_strip_flat_bm25,no_pre_gates,no_preprocess_no_graph_weights,bare_baseline \
    --concurrency 4 --retry-transient 2 --resume
  "${PYTHON_BIN}" benchmarks/run_e2e_ablation_matrix.py \
    --suite core \
    --models "${CROSS_BACKBONE_MODELS:-qwen-plus,qwen-chat,deepseek-flash,gemini-3.8-flash,gemini-3.8-flash-nothink}" \
    --arms bare_baseline,full \
    --concurrency 4 --retry-transient 2 --resume
else
  echo ""
  echo "[5/6] Skipping live LLM calls (pass --with-llm to re-run LLM API benchmarks)."
  echo "      Verifying presence of recorded LLM evaluation artifacts..."
  for f in \
    benchmarks/results/operator_ablations.json \
    benchmarks/results/e2e_ablation_matrix.json \
    benchmarks/results/e2e_full64_bare.json \
    benchmarks/results/e2e_full64_full.json \
    benchmarks/results/e2e_heldout.json \
    benchmarks/results/e2e_deepwater_ablation.json \
    benchmarks/results/bird_hybrid_mart_eval.json \
    benchmarks/results/bird_hybrid_mart_open_nl.json; do
    if [[ ! -f "${f}" ]]; then
      echo "[ERROR] Missing recorded result file: ${f}" >&2
      exit 1
    fi
  done
  echo "[OK] Recorded JSON artifacts verified."
fi

echo ""
echo "[6/6] Exporting Booktabs LaTeX Tables, Vector Figures & Ledger..."
"${PYTHON_BIN}" benchmarks/export_paper_tables.py
"${PYTHON_BIN}" benchmarks/export_paper_figures.py

TECTONIC_BIN="${TECTONIC_BIN:-$(command -v tectonic 2>/dev/null || echo "${HOME}/miniforge3/envs/tex/bin/tectonic")}"
if [[ -x "${TECTONIC_BIN}" ]]; then
  echo ""
  for tex_file in paper_main_pvldb.tex paper_main_IEEEtran.tex; do
    if [[ -f "paper/${tex_file}" ]]; then
      echo "[Optional] Compiling LaTeX Manuscript via tectonic (paper/${tex_file})..."
      (cd paper && "${TECTONIC_BIN}" "${tex_file}" >/dev/null)
      echo "[OK] Compiled paper/${tex_file%.tex}.pdf"
    fi
  done
elif command -v pdflatex >/dev/null 2>&1; then
  echo ""
  if [[ -f "paper/paper_main_pvldb.tex" ]] && command -v bibtex >/dev/null 2>&1; then
    echo "[Optional] Compiling PVLDB LaTeX Manuscript via pdflatex+bibtex (paper/paper_main_pvldb.tex)..."
    (cd paper && pdflatex -interaction=nonstopmode -halt-on-error paper_main_pvldb.tex >/dev/null && bibtex paper_main_pvldb >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper_main_pvldb.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper_main_pvldb.tex >/dev/null)
    echo "[OK] Compiled paper/paper_main_pvldb.pdf"
  fi
  if [[ -f "paper/paper_main_IEEEtran.tex" ]]; then
    echo "[Optional] Compiling IEEEtran LaTeX Manuscript via pdflatex (paper/paper_main_IEEEtran.tex)..."
    (cd paper && pdflatex -interaction=nonstopmode -halt-on-error paper_main_IEEEtran.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper_main_IEEEtran.tex >/dev/null)
    echo "[OK] Compiled paper/paper_main_IEEEtran.pdf"
  fi
fi

echo ""
echo "======================================================================"
echo " [SUCCESS] All SteinerMart artifacts, theorems, figures, and tables verified!"
echo "   - Markdown Ledger : paper/EXPERIMENT_RESULTS.md"
echo "   - LaTeX Tables    : paper/tables/table*.tex"
echo "   - Vector Figures  : paper/figures/*"
if [[ -f "paper/paper_main_pvldb.pdf" ]]; then
  echo "   - Manuscript      : paper/paper_main_pvldb.pdf"
fi
echo "======================================================================"
