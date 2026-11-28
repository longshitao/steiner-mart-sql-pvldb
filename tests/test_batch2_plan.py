"""Batch 2 plan checks. No model calls."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from benchmarks.bird_mart_aug.real_bird_batch1 import BATCH1_DB_IDS
from benchmarks.bird_mart_aug.run_batch2 import (
    ARM_A_DB_IDS,
    ARM_B_DB_IDS,
    augment_tables,
    gate_passed,
    merge_results,
    score_sqlite,
)
from benchmarks.external_baselines.din_sql.adapter import answer, load_parts
from benchmarks.external_baselines.mac_sql.adapter import USE_GOLD_SCHEMA, WITHOUT_SELECTOR, load_pin

DIN_PIN = Path("/tmp/DIN-SQL-pin")


def test_arms_match_the_spec_and_do_not_overlap() -> None:
    assert ARM_B_DB_IDS == BATCH1_DB_IDS
    assert set(ARM_A_DB_IDS).isdisjoint(ARM_B_DB_IDS)
    assert len(ARM_A_DB_IDS) == 8
    assert "california_schools" in ARM_A_DB_IDS
    assert "financial" not in ARM_A_DB_IDS


def test_gate_file_must_say_pass(tmp_path: Path) -> None:
    path = tmp_path / "pilot_gate.json"
    assert gate_passed(path) is False
    path.write_text(json.dumps({"pass": False}), encoding="utf-8")
    assert gate_passed(path) is False
    path.write_text(json.dumps({"pass": True}), encoding="utf-8")
    assert gate_passed(path) is True


def test_sqlite_score_matches_official_bird_set_equality(tmp_path: Path) -> None:
    db = tmp_path / "toy.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE fact (a INT, b INT)")
    con.executemany("INSERT INTO fact VALUES (?, ?)", [(2, 1), (1, 2), (2, 1)])
    con.commit()
    con.close()
    # 1. Row order and duplicate rows are collapsed by set(pred) == set(gold), matching BIRD evaluation.py
    scored = score_sqlite(db, "SELECT DISTINCT b, a FROM fact", [[1, 2], [2, 1]], [], "SELECT a, b FROM fact")
    assert scored["ex_match"] is True
    ordered = score_sqlite(
        db,
        "SELECT b, a FROM fact",
        [[2, 1], [1, 2]],
        [],
        "SELECT a, b FROM fact ORDER BY a",
    )
    assert ordered["ex_match"] is True
    # 2. Extra unrequested columns are strictly rejected (no column stripping)
    extra_col = score_sqlite(
        db,
        "SELECT a, b, 99 AS extra FROM fact",
        [[2, 1], [1, 2]],
        [],
        "SELECT a, b FROM fact",
    )
    assert extra_col["ex_match"] is False
    # 3. Loose 0.005 float drift is strictly rejected (no 1e-2 tolerance on BIRD)
    drift = score_sqlite(
        db,
        "SELECT 1.005",
        [[1.0]],
        [],
        "SELECT 1.0",
    )
    assert drift["ex_match"] is False


def test_hybrid_tables_keep_original_and_add_the_note(tmp_path: Path) -> None:
    src = tmp_path / "tables.json"
    src.write_text(
        json.dumps(
            [
                {
                    "db_id": "financial",
                    "table_names_original": ["account", "loan"],
                    "table_names": ["account", "loan"],
                    "column_names_original": [[-1, "*"], [0, "account_id"], [1, "account_id"]],
                    "column_names": [[-1, "*"], [0, "account id"], [1, "account id"]],
                    "column_types": ["text", "number", "number"],
                    "primary_keys": [1],
                    "foreign_keys": [[2, 1]],
                }
            ]
        ),
        encoding="utf-8",
    )
    prepared = {
        "graphs": {
            "financial": {
                "bridges": [
                    {
                        "metric": "metric_loan_bridge_account_id_loan_id",
                        "col_a": "account_id",
                        "col_b": "loan_id",
                        "parent_a": "account",
                        "parent_b": "loan",
                        "parent_col_a": "account_id",
                        "parent_col_b": "account_id",
                    }
                ]
            }
        }
    }
    out = augment_tables(src, prepared, tmp_path / "hybrid.json")
    rows = json.loads(out.read_text(encoding="utf-8"))
    names = rows[0]["table_names_original"]
    assert names[:2] == ["account", "loan"]
    assert names[-1].startswith("metric_")
    labels = [pair[1] for pair in rows[0]["column_names"] if pair[0] == 2]
    assert any("do NOT use as the source-fact row count" in label for label in labels)
    assert rows[0]["foreign_keys"][0] == [2, 1]


def test_smoke_db_counts_two_accounts(tmp_path: Path) -> None:
    from benchmarks.bird_mart_aug.run_batch2 import prepare_smoke_db

    case = prepare_smoke_db(tmp_path)
    assert case["gold_result"] == [[2]]
    assert case["tables_json"].is_file()
    left = tmp_path / "a.json"
    right = tmp_path / "b.json"
    left.write_text(json.dumps({"records": [{"key": "a"}]}), encoding="utf-8")
    right.write_text(json.dumps({"records": [{"key": "b"}]}), encoding="utf-8")
    payload = merge_results(left, right, tmp_path / "merged.json")
    assert [row["key"] for row in payload["records"]] == ["a", "b"]


def test_mac_pin_keeps_the_selector() -> None:
    pin = load_pin()
    assert pin["commit"].startswith("31a9df5e")
    assert USE_GOLD_SCHEMA is False
    assert WITHOUT_SELECTOR is False


def test_paper_telemetry_enrichment_covers_all_metrics() -> None:
    from benchmarks.bird_mart_aug.run_batch1 import enrich_paper_telemetry

    rec = enrich_paper_telemetry(
        {
            "key": "hybrid|steinermart|financial:1",
            "setting": "hybrid",
            "slice": "trap",
            "system": "steinermart",
            "qid": "financial:1",
            "db_id": "financial",
            "status": "scored",
            "valid_sql": True,
            "ex_match": True,
            "trap_hit": False,
            "gate_ok": True,
            "gate_reject_count": 1,
            "generated_sql": "SELECT a.account_id FROM account a JOIN district d ON a.district_id = d.district_id",
            "sql_history": [
                "SELECT account_id FROM account",
                "SELECT a.account_id FROM account a JOIN district d ON a.district_id = d.district_id",
            ],
            "hit_tables": ["account", "district"],
            "closure_seeds": ["account", "district"],
            "closure_tables": ["account", "district"],
            "search_top1_tables": ["account"],
            "fanout_detected": False,
            "n_model_calls": 5,
            "prompt_tokens": 12000,
            "completion_tokens": 250,
        },
        question_s=14.25,
        gold_sql="SELECT T1.account_id FROM account AS T1 INNER JOIN district AS T2 ON T1.district_id = T2.district_id",
        metric_names=["metric_disp_account_id_district_id_summary"],
    )
    assert rec["question_s"] == 14.25
    assert rec["sla30_ok"] is True
    assert rec["sql_versions"] == 2
    assert rec["sql_rewrites"] == 1
    assert rec["oneshot_ok"] is False
    assert rec["total_tokens"] == 12250
    assert rec["gate_violation"] is False
    assert rec["schema_recall"] == 1.0
    assert rec["seed_recall"] == 1.0
    assert rec["jc_em"] is True
    assert rec["neg_trap_in_search_top1"] is False
    assert rec["any_attempt_trap_hit"] is False

    slow = enrich_paper_telemetry(
        {
            "key": "hybrid|mac_sql|financial:1",
            "setting": "hybrid",
            "system": "mac_sql",
            "status": "scored",
            "valid_sql": True,
            "ex_match": True,
            "trap_hit": False,
            "generated_sql": "SELECT 1 FROM account",
            "sql_history": ["SELECT 1 FROM account"],
            "n_model_calls": 2,
            "prompt_tokens": 4000,
            "completion_tokens": 80,
        },
        question_s=34.5,
        gold_sql="SELECT account_id FROM account",
        metric_names=[],
    )
    assert slow["sla30_ok"] is False
    assert slow["oneshot_ok"] is True
    assert slow["sql_rewrites"] == 0


@pytest.mark.skipif(not DIN_PIN.is_dir(), reason="pinned DIN-SQL checkout is not on this machine")
def test_din_steps_follow_the_official_order() -> None:
    parts = load_parts(DIN_PIN)
    assert "schema" in parts["templates"]["HUMAN_SCHEMA_LINKING_TEMPLATE"].lower()
    seen: list[str] = []

    def call_model(prompt: str) -> str:
        seen.append(prompt[:40])
        if len(seen) == 1:
            return "Schema_links: [account.id]\n"
        if len(seen) == 2:
            return "Label: EASY\n"
        if len(seen) == 3:
            return "SQL: SELECT 1\n"
        return "Revised_SQL: SELECT 2\n"

    result = answer(
        parts,
        question="how many",
        schema="CREATE TABLE account (id INT)",
        columns_descriptions="",
        hint="",
        call_model=call_model,
    )
    assert result["calls"] == 4
    assert result["sql"] == "SELECT 2"
    assert len(seen) == 4
