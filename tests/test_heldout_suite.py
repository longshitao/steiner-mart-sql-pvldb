"""Offline verification tests for Phase 5 Held-Out Suite (H1-H24) and Frozen-Engine Guard."""
from __future__ import annotations

import duckdb

from benchmarks.run_e2e_ablation_matrix import verify_heldout_freeze
from tests.orm_mart.harness.scenarios_mp import MP_DB
from tests.orm_mart.harness.scenarios_mp_heldout import (
    HELDOUT_24_IDS,
    build_heldout_specs,
    compute_heldout_overlap_profile,
    evaluate_heldout_sql_ex,
)


def test_heldout_freeze_guard_is_clean() -> None:
    info = verify_heldout_freeze()
    assert info["freeze_tag"] == "heldout-freeze"
    assert info["freeze_diff_clean"] is True
    assert len(info["freeze_commit_sha"]) == 40


def test_heldout_24_specs_and_gold_sqls_execute() -> None:
    specs = build_heldout_specs(MP_DB)
    assert [s["id"] for s in specs] == list(HELDOUT_24_IDS)

    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        for s in specs:
            if s.get("expect_no_duckdb"):
                assert s["gold_sql"] is None
                # Verify abstention SQL-EX rejects DuckDB calls and accepts clean abstention
                ok_bad, _ = evaluate_heldout_sql_ex(
                    s,
                    {"tool_log": [{"tool": "query_duckdb_tool", "args": {"sql": "SELECT 1"}}], "texts": ["不在"]},
                    MP_DB,
                )
                assert not ok_bad
                ok_good, _ = evaluate_heldout_sql_ex(
                    s,
                    {
                        "tool_log": [
                            {
                                "tool": "intent_preprocess_tool",
                                "ack": {"ok": True, "intent_clear": bool(s.get("expect_intent_clear", True))},
                            }
                        ],
                        "texts": [s["expect_text_any"][0]],
                    },
                    MP_DB,
                )
                assert ok_good
            else:
                assert s["gold_sql"] is not None
                rows = con.execute(s["gold_sql"]).fetchall()
                assert len(rows) >= 1
                # Gold SQL itself must pass SQL-EX
                fake_res = {
                    "tool_log": [
                        {
                            "tool": "query_duckdb_tool",
                            "args": {"sql": s["gold_sql"]},
                            "ack": {"ok": True, "stage": "execute", "row_count": len(rows)},
                        }
                    ],
                    "texts": ["ok"],
                }
                ok_gold, reason = evaluate_heldout_sql_ex(s, fake_res, MP_DB)
                assert ok_gold, f"{s['id']} gold_sql failed SQL-EX: {reason}"
    finally:
        con.close()


def test_heldout_overlap_profile_strata() -> None:
    prof = compute_heldout_overlap_profile(MP_DB)
    assert prof["n_heldout_cases"] == 24
    assert prof["n_abstention_cases"] == 2
    assert prof["n_sql_cases"] == 22
    assert prof["strata_counts"] == {
        "H-A_role_and_left_join": 6,
        "H-B_wormhole_and_fanout": 6,
        "H-C_negation_and_synonym": 6,
        "H-D_grounding_and_abstention": 6,
    }
    assert len(prof["people_unseen_in_m1_m64"]) >= 3
    assert len(prof["l3_unseen_in_m1_m64"]) >= 5
    assert len(prof["channels_unseen_in_m1_m64"]) >= 3
    assert len(prof["stores_unseen_in_m1_m64"]) >= 2
