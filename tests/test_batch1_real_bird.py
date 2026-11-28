"""Batch 1 freeze, prompt, and gate tests. No LLM calls."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from benchmarks.bird_mart_aug.real_bird_batch1 import (
    BATCH1_DB_IDS,
    FREEZE_SEED,
    freeze_question_ids,
    gold_tables,
    inject_marts,
    shortcut_reasons,
    snapshot_sqlite,
)
from benchmarks.bird_mart_aug.run_batch1 import is_rate_limit, is_transient, mentions_metric, pilot_decision
from benchmarks.external_baselines.dail_sql.adapter import (
    N_SAMPLES,
    TEMPERATURE,
    UpstreamPreprocessRequired,
    assemble_prompt,
    example_template,
    load_pin,
    select_few_shot,
    sql_prompt_templates,
)

PIN_CHECKOUT = Path("/tmp/DAIL-SQL-pin")


def _toy(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE parent_a (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE parent_b (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE fact (
            id INTEGER PRIMARY KEY,
            a_id INTEGER,
            b_id INTEGER,
            owner_id INTEGER,
            writer_id INTEGER,
            FOREIGN KEY(a_id) REFERENCES parent_a(id),
            FOREIGN KEY(b_id) REFERENCES parent_b(id),
            FOREIGN KEY(owner_id) REFERENCES parent_a(id),
            FOREIGN KEY(writer_id) REFERENCES parent_a(id)
        );
        INSERT INTO parent_a VALUES (1, 'alpha');
        INSERT INTO parent_b VALUES (1, 'beta');
        INSERT INTO fact VALUES (1, 1, 1, 1, 1);
        """
    )
    con.commit()
    con.close()


def test_batch1_databases_are_fixed() -> None:
    assert BATCH1_DB_IDS == ("financial", "formula_1", "european_football_2")


def test_injection_and_freeze_are_deterministic(tmp_path: Path) -> None:
    src = tmp_path / "toy.sqlite"
    _toy(src)
    hybrid = tmp_path / "hybrid.sqlite"
    graph = snapshot_sqlite(src, hybrid, inject=True)
    original_rows = sqlite3.connect(src).execute("SELECT COUNT(*) FROM fact").fetchone()[0]
    hybrid_rows = sqlite3.connect(hybrid).execute("SELECT COUNT(*) FROM fact").fetchone()[0]
    assert original_rows == hybrid_rows == 1
    from benchmarks.bird_mart_aug.real_bird_batch1 import sqlite_to_duckdb, execute_gold

    duck = tmp_path / "hybrid.duckdb"
    sqlite_to_duckdb(hybrid, duck)
    assert execute_gold(duck, "SELECT COUNT(*) FROM fact") == [[1]]
    assert graph["bridges"]
    assert any(set(pair["columns"]) >= {"owner_id", "writer_id"} for pair in graph["dual_pairs"])
    questions = [
        {
            "qid": "financial:1",
            "db_id": "financial",
            "gold_sql": "SELECT a.name FROM fact JOIN parent_a a ON fact.a_id = a.id JOIN parent_b b ON fact.b_id = b.id",
        },
        {
            "qid": "financial:2",
            "db_id": "financial",
            "gold_sql": "SELECT fact.id FROM fact JOIN parent_a ON fact.owner_id = parent_a.id",
        },
        {
            "qid": "financial:3",
            "db_id": "financial",
            "gold_sql": "SELECT name FROM parent_b",
        },
        {
            "qid": "financial:4",
            "db_id": "financial",
            "gold_sql": "SELECT id FROM parent_a",
        },
    ]
    graphs = {db_id: {"bridges": [], "dual_pairs": [], "notes": []} for db_id in BATCH1_DB_IDS}
    graphs["financial"] = graph
    first = freeze_question_ids(questions, graphs, seed=FREEZE_SEED)
    second = freeze_question_ids(questions, graphs, seed=FREEZE_SEED)
    assert first == second
    assert set(first["trap_ids"]).isdisjoint(first["control_ids"])
    assert "financial:1" in first["trap_ids"]
    assert "wormhole" in shortcut_reasons(questions[0]["gold_sql"], graph)
    assert "dual_role" in shortcut_reasons(questions[1]["gold_sql"], graph)
    assert shortcut_reasons(questions[2]["gold_sql"], graph) == []
    assert gold_tables(questions[2]["gold_sql"]) == ["parent_b"]
    from benchmarks.bird_mart_aug.prepare_bird_orm import (
        ENGLISH_FTS_STOPWORDS,
        build_orm_duckdb,
        filter_query_tokens,
        orm_catalog_yaml_path,
        orm_models_path,
        schema_idents,
    )
    from benchmarks.bird_mart_aug.real_bird_batch1 import catalog_from_sqlite
    from benchmarks.bird_mart_aug.steiner_tool_loop import (
        build_bird_system_messages,
        check_sql_gate,
    )
    from app.services.orm_schema.get_full_schema_ddl import get_full_schema_ddl
    from app.services.orm_schema.get_table_schema import get_table_schema
    from app.services.orm_schema.render_schema_catalog import load_s7_yaml_text, load_schema_catalog
    from app.services.orm_schema.resolve_join_closure import resolve_join_closure
    from app.services.orm_schema.search_table_schema import search_table_schema

    catalog = catalog_from_sqlite(hybrid, graph["notes"], graph["bridges"])
    assert any(rel.get("wormhole") and str(rel["from_table"]).startswith("metric_") for rel in catalog["relationships"])
    assert any(table["role"] == "summary" for table in catalog["tables"])
    orm = build_orm_duckdb(hybrid, graph["notes"], graph["bridges"])
    assert orm_models_path(orm).is_file()
    assert orm_catalog_yaml_path(orm).is_file()
    import duckdb

    con = duckdb.connect(str(orm), read_only=True)
    try:
        section_keys = [
            r[0]
            for r in con.execute("SELECT section_key FROM briefing_sections ORDER BY seq").fetchall()
        ]
        assert section_keys == ["S2", "SBIZ", "S3", "S4", "S5", "S7"]
        comment, snippet, syn = con.execute(
            "SELECT comment_text, snippet, syn_text FROM orm_search_card WHERE column_name = 'metric_event_count'"
        ).fetchone()
        all_bags = con.execute(
            "SELECT card_id, ident_text, syn_text, comment_text FROM orm_search_card"
        ).fetchall()
        surfaces = {row[0] for row in con.execute("SELECT surface FROM intent_lexicon").fetchall()}
        ident_tokens = {
            tok
            for (text,) in con.execute("SELECT ident_text FROM orm_search_card").fetchall()
            for tok in str(text).split()
        }
    finally:
        con.close()
    for cid, id_t, sy_t, co_t in all_bags:
        s_id, s_sy, s_co = set(id_t.split()), set(sy_t.split()), set(co_t.split())
        assert not (s_id & s_sy), f"ident/syn overlap on {cid}"
        assert not (s_id & s_co), f"ident/comment overlap on {cid}"
        assert not (s_sy & s_co), f"syn/comment overlap on {cid}"
    assert "do NOT use" in snippet
    assert "source" not in comment.split() and "row" not in comment.split()
    assert "source" not in syn.split() and "row" not in syn.split()
    assert {"fact", "parent_a"} <= surfaces
    assert "the" not in ident_tokens and "how" not in ident_tokens
    sys_msgs = build_bird_system_messages(orm)
    assert len(sys_msgs) == 7  # NLD + Policy + S2 + SBIZ + S4 + S5 + SLIM_MAP
    s3_slice = get_table_schema("fact, parent_a", db_path=orm)
    assert s3_slice["ok"] is True and "CREATE TABLE fact" in s3_slice["ddl"]
    s3_full = get_full_schema_ddl(db_path=orm)
    assert s3_full["ok"] is True
    cleaned = filter_query_tokens("how many rows are in the parent_a table", schema_idents(orm))
    assert "how" not in cleaned.split() and "the" not in cleaned.split()
    assert "parent_a" in cleaned.split()
    assert "how" in ENGLISH_FTS_STOPWORDS
    found = search_table_schema("parent_a", db_path=orm)
    assert any(hit["table"] == "parent_a" for hit in found["hits"])
    reward = search_table_schema("reward points", db_path=orm)
    assert any(hit.get("column") == "metric_event_count" for hit in reward["hits"])
    s7_cat = load_schema_catalog(load_s7_yaml_text(db_path=orm))
    closed = resolve_join_closure(
        ["fact", "parent_a"],
        catalog=s7_cat,
        prefer_role_tag="",
    )
    assert closed["status"] in {"unique", "ambiguous"}
    assert closed["prefer_role_tag"] == ""
    edges = list(closed.get("edges") or [])
    if not edges and closed.get("candidates"):
        edges = list(closed["candidates"][0].get("edges") or [])
    assert edges and edges[0].get("on_sql")
    # Parallel FKs (a_id, owner_id, writer_id) between fact and parent_a are all returned via pair_with!
    edge_ons = {e["on_sql"] for e in edges}
    assert len(edge_ons) >= 2
    ok, reason_ok = check_sql_gate(
        "SELECT parent_a.name FROM fact JOIN parent_a ON " + edges[0]["on_sql"],
        hit_tables={"fact", "parent_a"},
        closure=closed,
        catalog=s7_cat,
    )
    assert ok, reason_ok
    # CTE pre-aggregation join is also allowed when base tables are discovered
    ok_cte, reason_cte = check_sql_gate(
        "WITH f_agg AS (SELECT a_id, COUNT(*) AS c FROM fact GROUP BY a_id) "
        "SELECT p.name, f_agg.c FROM parent_a p LEFT JOIN f_agg ON p.id = f_agg.a_id",
        hit_tables={"fact", "parent_a"},
        closure=None,
        catalog=s7_cat,
    )
    assert ok_cte, reason_cte
    bad, reason = check_sql_gate(
        "SELECT parent_a.name FROM fact JOIN parent_a ON fact.b_id = parent_a.id",
        hit_tables={"fact", "parent_a"},
        closure=closed,
        catalog=s7_cat,
    )
    assert not bad and "on_sql" in reason


def test_none_fk_target_col_and_reserved_order_table(tmp_path: Path) -> None:
    """SQLite REFERENCES Parent without column list + reserved table `order`."""
    from benchmarks.bird_mart_aug.prepare_bird_orm import build_orm_duckdb, filter_query_tokens, schema_idents
    from benchmarks.bird_mart_aug.steiner_tool_loop import check_sql_gate
    from app.services.orm_schema.get_table_schema import get_table_schema
    from app.services.orm_schema.render_schema_catalog import load_s7_yaml_text, load_schema_catalog
    from app.services.orm_schema.resolve_join_closure import resolve_join_closure
    from app.services.orm_schema.search_table_schema import search_table_schema

    sq = tmp_path / " quirk.sqlite".strip()
    con = sqlite3.connect(sq)
    con.executescript(
        """
        CREATE TABLE Country (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE "order" (
            order_id INTEGER PRIMARY KEY,
            country_id INTEGER REFERENCES Country,
            fastestLapSpeed REAL
        );
        INSERT INTO Country VALUES (1, 'Czechia');
        INSERT INTO "order" VALUES (10, 1, 212.5);
        """
    )
    con.commit()
    con.close()
    orm = build_orm_duckdb(sq)
    cat = load_schema_catalog(load_s7_yaml_text(db_path=orm))
    closed = resolve_join_closure(["Country", "order"], catalog=cat, prefer_role_tag="")
    assert closed["status"] == "unique"
    assert "None" not in closed["edges"][0]["on_sql"]
    assert "id" in closed["edges"][0]["on_sql"]
    ddl = get_table_schema("order", db_path=orm)
    assert ddl["ok"] is True and "fastestLapSpeed" in ddl["ddl"]
    # CamelCase search hits fastestLapSpeed
    q = filter_query_tokens("fastest lap speed", schema_idents(orm))
    hits = search_table_schema(q, db_path=orm)
    assert any(h["table"] == "order" for h in hits["hits"])
    # Quoted "order" table passes check_sql_gate
    ok, reason = check_sql_gate(
        'SELECT o.order_id FROM "order" AS o JOIN Country AS c ON o.country_id = c.id',
        hit_tables={"order", "Country"},
        closure=closed,
        catalog=cat,
    )
    assert ok, reason


def test_rate_limit_is_not_an_execution_miss() -> None:
    class RateLimitError(Exception):
        status_code = 429

    assert is_rate_limit(RateLimitError("slow down"))
    assert not is_rate_limit(RuntimeError("syntax error"))
    assert is_transient(TimeoutError("timed out"))
    assert mentions_metric("SELECT * FROM metric_fact_bridge_a_id_b_id", ["metric_fact"]) is False
    assert mentions_metric('SELECT * FROM "metric_fact"', ["metric_fact"]) is True


def test_pilot_gate_ignores_a_two_question_gap() -> None:
    records = []
    for i in range(8):
        records.append({"qid": f"c{i}", "setting": "original", "slice": "control", "system": "steinermart", "ex_match": i >= 2})
        records.append({"qid": f"c{i}", "setting": "original", "slice": "control", "system": "dail_sql", "ex_match": True})
        records.append({"qid": f"t{i}", "setting": "hybrid", "slice": "trap", "system": "steinermart", "ex_match": True, "trap_hit": False})
        records.append({"qid": f"t{i}", "setting": "hybrid", "slice": "trap", "system": "dail_sql", "ex_match": i >= 3, "trap_hit": True})
    assert pilot_decision(records)["pass"] is True


def test_dail_prompt_hides_evidence_and_examples_unless_asked() -> None:
    if not PIN_CHECKOUT.is_dir():
        pytest.skip("pinned DAIL-SQL checkout is not on this machine")
    info, _question = sql_prompt_templates(PIN_CHECKOUT)
    assert "database schema" in info
    target = "How many accounts stayed in Prague?"
    bare = assemble_prompt(
        upstream=PIN_CHECKOUT,
        schema_sql="CREATE TABLE account (id INTEGER)",
        question=target,
        k_shot=0,
        evidence=None,
        examples=[{"question": target, "query": "SELECT 1"}],
    )
    assert "Evidence" not in bare
    assert "SELECT 1" not in bare
    asked = assemble_prompt(
        upstream=PIN_CHECKOUT,
        schema_sql="CREATE TABLE account (id INTEGER)",
        question=target,
        k_shot=0,
        evidence="Prague means A3 = 'Prague'",
    )
    assert "Prague means" in asked
    assert target in bare
    with pytest.raises(ValueError):
        assemble_prompt(
            upstream=PIN_CHECKOUT,
            schema_sql="CREATE TABLE account (id INTEGER)",
            question=target,
            k_shot=1,
            examples=[{"question": target, "query": "SELECT 1"}],
        )
    assert N_SAMPLES == 1 and TEMPERATURE == 0.0
    assert load_pin()["commit"] == "2061f68112222083134a0c9e2877961ff315ff44"
    assert "Answer the following" in example_template(PIN_CHECKOUT)


def test_few_shot_refuses_raw_bird_rows() -> None:
    if not PIN_CHECKOUT.is_dir():
        pytest.skip("pinned DAIL-SQL checkout is not on this machine")
    with pytest.raises(UpstreamPreprocessRequired):
        select_few_shot(
            PIN_CHECKOUT,
            [{"question": "q", "query": "SELECT 1", "db_id": "financial"}],
            {"question": "target", "db_id": "financial"},
        )


def test_inject_notes_are_fixed(tmp_path: Path) -> None:
    src = tmp_path / "toy.sqlite"
    _toy(src)
    graph = inject_marts(src)
    assert graph["notes"]
    assert all("do NOT use" in note["note"] for note in graph["notes"])


def test_question_timeout_is_scored_as_failure() -> None:
    from benchmarks.bird_mart_aug.run_batch1 import QUESTION_TIMEOUT_S, build_timeout_record

    assert QUESTION_TIMEOUT_S == 60.0
    item = {
        "key": "hybrid|steinermart|financial:1",
        "stage": "full",
        "setting": "hybrid",
        "slice": "trap",
        "system": "steinermart",
        "qid": "financial:1",
        "db_id": "financial",
        "gold_result": [[1]],
    }
    rec = build_timeout_record(item, timeout_s=60.0)
    assert rec["status"] == "scored"
    assert rec["ex_match"] is False
    assert rec["valid_sql"] is False
    assert rec["trap_hit"] is False
    assert rec["gate_ok"] is False
    assert rec["error"] == "question_timeout_60s"


def test_fairness_zero_prompt_spoilers_and_dail_hybrid_5shot(tmp_path: Path) -> None:
    """Enforce zero mart/BIRD spoilers in SteinerMart prompts and 5-shot parity in DAIL-SQL."""
    from benchmarks.bird_mart_aug.prepare_bird_orm import (
        SCHEMA_SYNONYM_LEXICON,
        build_orm_duckdb,
    )
    from benchmarks.bird_mart_aug.run_batch1 import FEW_SHOT_K, dail_k_shot_for_item
    from benchmarks.bird_mart_aug.steiner_tool_loop import (
        _synthesize_preprocess_hints,
        build_bird_system_messages,
    )

    assert SCHEMA_SYNONYM_LEXICON == {}

    # 1. DAIL-SQL must receive 5-shot examples on BOTH original and hybrid BIRD settings
    for stage in ("bird-smoke", "pilot", "full"):
        for setting in ("original", "hybrid"):
            assert (
                dail_k_shot_for_item(
                    {"system": "dail_sql", "stage": stage, "setting": setting}
                )
                == FEW_SHOT_K
                == 5
            )
    assert (
        dail_k_shot_for_item(
            {"system": "dail_sql", "stage": "calibrate", "setting": "original"}
        )
        == 0
    )

    # 2. Original & Hybrid system prompts + preprocess hints must contain zero spoiler instructions
    src = tmp_path / "toy_fair.sqlite"
    _toy(src)
    orig = tmp_path / "toy_fair_original.sqlite"
    hyb = tmp_path / "toy_fair_hybrid.sqlite"
    snapshot_sqlite(src, orig, inject=False)
    graph = snapshot_sqlite(src, hyb, inject=True)
    orm_orig = build_orm_duckdb(orig, [], [])
    orm_hyb = build_orm_duckdb(hyb, graph["notes"], graph["bridges"])

    forbidden_everywhere = (
        "source-fact",
        "do not use",
        "metric_event_count",
        "wormhole",
        "a16",
        "home_team_api_id",
        "away_team_api_id",
        "player_fifa_api_id",
    )
    orig_blob = "\n".join(m["content"] for m in build_bird_system_messages(orm_orig)).lower()
    hyb_blob = "\n".join(m["content"] for m in build_bird_system_messages(orm_hyb)).lower()
    assert "metric_" not in orig_blob
    for bad in forbidden_everywhere:
        assert bad not in orig_blob, f"found forbidden {bad!r} in original system messages"
        assert bad not in hyb_blob, f"found forbidden {bad!r} in hybrid system messages"

    _vals, hints = _synthesize_preprocess_hints("What is the percentage of fastest drivers?", [], set())
    hint_blob = "\n".join(hints).lower()
    assert "metric_" not in hint_blob
    assert "wormhole" not in hint_blob


