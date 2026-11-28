"""Unit tests for Batch 3 (`CHESS` + `Spider 2.0-Lite` + 32-way executor + 60s circuit breaker)."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.bird_mart_aug.run_batch3 import (
    CHESS_DB_IDS,
    DEFAULT_CONCURRENCY,
    QUESTION_TIMEOUT_S,
    SPIDER2_SYSTEMS,
    build_batch3_timeout_record,
    compare_spider2_multi_pandas_table,
    compare_spider2_pandas_table,
    configure_loop_executor,
    make_thread_pool_size,
    render_table6_latex,
    score_spider2_sqlite,
)
from benchmarks.external_baselines.chess.adapter import (
    UPSTREAM_DIR as CHESS_UPSTREAM,
    load_pin as load_chess_pin,
    load_templates as load_chess_templates,
    run_question_detailed as chess_run_detailed,
)


def test_batch3_defaults_32_concurrency_64_worker_pool_and_60s_timeout() -> None:
    assert DEFAULT_CONCURRENCY == 32
    assert QUESTION_TIMEOUT_S == 60.0
    assert make_thread_pool_size(32) == 64
    assert make_thread_pool_size(16) == 64
    assert CHESS_DB_IDS == ("financial", "formula_1", "european_football_2")
    assert SPIDER2_SYSTEMS == ("steinermart", "dail_sql", "din_sql", "mac_sql", "chess")

    async def _check_pool() -> int:
        pool = configure_loop_executor(32)
        try:
            return int(pool._max_workers)
        finally:
            pool.shutdown(wait=False)

    assert asyncio.run(_check_pool()) == 64


def test_batch3_timeout_record_marks_question_failed_with_full_telemetry() -> None:
    rec = build_batch3_timeout_record(
        {
            "key": "hybrid|chess|financial:99",
            "stage": "full",
            "setting": "hybrid",
            "slice": "trap",
            "system": "chess",
            "qid": "financial:99",
            "db_id": "financial",
            "gold_sql": "SELECT account_id FROM account JOIN loan ON account.account_id = loan.account_id",
            "metric_names": ["metric_loan_account_id_district_id_summary"],
            "has_gold": True,
        },
        arm="chess",
        timeout_s=60.0,
    )
    assert rec["status"] == "scored"
    assert rec["ex_match"] is False
    assert rec["valid_sql"] is False
    assert rec["sla30_ok"] is False
    assert rec["oneshot_ok"] is False
    assert rec["question_s"] == 60.0
    assert rec["error"] == "question_timeout_60s"


def test_chess_pin_and_deterministic_pipeline_stages(tmp_path: Path) -> None:
    pin = load_chess_pin()
    assert pin["commit"] == "3d6e835f858d26885d21d4bc0215aeecf855efbe"
    assert pin["setting"] == "CHESS_IR_SS_CG"
    assert pin["sampling_count"] == 1
    assert pin["temperature"] == 0.0

    if not CHESS_UPSTREAM.is_dir():
        pytest.skip("CHESS upstream checkout not present")
    templates = load_chess_templates(CHESS_UPSTREAM)
    assert set(templates) == {
        "extract_keywords",
        "select_tables",
        "select_columns",
        "generate_candidate_one",
        "revise_one",
    }

    db = tmp_path / "toy_chess.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE account (account_id INTEGER PRIMARY KEY, status TEXT)")
    con.executemany("INSERT INTO account VALUES (?, ?)", [(1, "active"), (2, "closed")])
    con.commit()
    con.close()

    calls: list[str] = []

    def fake_model(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return '["active", "account"]'
        if len(calls) == 2:
            return '```json\n{"chain_of_thought_reasoning": "need account", "table_names": ["account"]}\n```'
        if len(calls) == 3:
            return '```json\n{"chain_of_thought_reasoning": "cols", "account": ["account_id", "status"]}\n```'
        if len(calls) == 4:
            # Deliberately return empty-set SQL to trigger CHESS `revise_one`
            return "<FINAL_ANSWER>SELECT account_id FROM account WHERE status = 'ACTIVE_WRONG'</FINAL_ANSWER>"
        return "<FINAL_ANSWER>SELECT COUNT(*) FROM account WHERE status = 'active'</FINAL_ANSWER>"

    out = chess_run_detailed(
        CHESS_UPSTREAM,
        sqlite_path=db,
        question="How many active accounts exist?",
        evidence="",
        call_model=fake_model,
    )
    assert out["calls"] == 5
    assert out["sql"] == "SELECT COUNT(*) FROM account WHERE status = 'active'"
    assert out["sql_versions"] == 2
    assert out["sql_rewrites"] == 1
    assert out["linked_tables"] == ["account"]


def test_spider2_dataframe_scorer_matches_official_semantics(tmp_path: Path) -> None:
    gold_dir = tmp_path / "exec_result"
    gold_dir.mkdir()
    (gold_dir / "local001.csv").write_text("region,revenue\nWest,123.456\nEast,200.0\n", encoding="utf-8")

    db = tmp_path / "sales.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (region TEXT, rev REAL)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [("East", 200.004), ("West", 123.451)])
    con.commit()
    con.close()

    # Extra non-gold column + unordered rows with ignore_order=True + float tolerance 1e-2
    ok = score_spider2_sqlite(
        db,
        "SELECT region, rev, 1 AS extra_col FROM t",
        instance_id="local001",
        gold_result_dir=gold_dir,
        condition_cols=[1],
        ignore_order=True,
    )
    assert ok["valid_sql"] is True
    assert ok["ex_match"] is True

    # Multi-gold support (`local010_a.csv`, `local010_b.csv`)
    pred_df = pd.DataFrame({"val": [42.0]})
    g_a = pd.DataFrame({"val": [10.0]})
    g_b = pd.DataFrame({"val": [42.005]})
    assert compare_spider2_pandas_table(pred_df, g_a) == 0
    assert compare_spider2_multi_pandas_table(pred_df, [g_a, g_b]) == 1


def test_render_table6_latex_outputs_valid_booktabs() -> None:
    tex = render_table6_latex({"bird_11db": {}, "bird_3db": {}, "spider2_lite": {}})
    assert "\\begin{table*}" in tex
    assert "Panel A: Full BIRD Dev" in tex
    assert "Panel B: Core Multi-Fact BIRD Dev" in tex
    assert "Panel C: Spider 2.0-Lite Local SQLite Subset" in tex
    assert "DAIL-SQL (5-shot)" in tex
    assert "DAIL-SQL (0-shot)" in tex
    assert "CHESS (Pinned $\\text{IR+SS+CG}$)" in tex
