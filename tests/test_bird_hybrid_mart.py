"""Unit tests for Track B (`BIRD-HybridMart`) schema augmentation and operator evaluation."""
from __future__ import annotations

import json
import duckdb

from benchmarks.bird_mart_aug.augment_bird_mart import run_ablation_demo
from benchmarks.bird_mart_aug.baselines import evaluate_operator_metrics_for_query
from benchmarks.bird_mart_aug.build_bird_hybrid_db import (
    DB_PATH,
    QUERIES_JSON_PATH,
    build_database,
    compute_query_lexical_profile,
)
from benchmarks.bird_mart_aug.run_bird_mart_eval import (
    _check_steinermart_pre_gates,
    declared_left_edge_names,
    load_domain_metadata,
)


def test_bird_mart_aug_demo_compat() -> None:
    res = run_ablation_demo()
    assert len(res["graph_closure_ablation"]) == 4
    assert len(res["negation_stripping_ablation"]) == 2


def test_bird_hybrid_mart_60_queries_and_operator_dominance() -> None:
    if not DB_PATH.is_file() or not QUERIES_JSON_PATH.is_file():
        build_database(DB_PATH, QUERIES_JSON_PATH)

    queries = json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
    assert len(queries) == 60

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        catalogs, _ddls, cards = load_domain_metadata(con)
    finally:
        con.close()

    b2_jc_hits = 0
    b5_jc_hits = 0
    b2_neg_inv = 0
    b5_neg_inv = 0

    for q in queries:
        dom = q["domain"]
        ev_b2 = evaluate_operator_metrics_for_query(
            "B2_unweighted_flat_bm25", q, catalogs[dom], cards[dom]
        )
        ev_b5 = evaluate_operator_metrics_for_query(
            "B5_steinermart_full", q, catalogs[dom], cards[dom]
        )
        assert set(ev_b5["inferred_seeds"]) == set(q["seeds"]), q["id"]
        assert ev_b5["top1_hit"], q["id"]
        if ev_b2["jc_exact"]:
            b2_jc_hits += 1
        if ev_b5["jc_exact"]:
            b5_jc_hits += 1
        if ev_b2["neg_inversion"]:
            b2_neg_inv += 1
        if ev_b5["neg_inversion"]:
            b5_neg_inv += 1

    assert b5_jc_hits == 60
    assert b2_jc_hits < b5_jc_hits
    assert b5_neg_inv == 0
    assert b2_neg_inv >= 10

    lex_p = compute_query_lexical_profile(queries)
    assert lex_p["seed_extractor_hits"] == 60
    assert lex_p["distinct_ad_search_strings"] == 9
    assert lex_p["questions_naming_tables"] == 27
    assert lex_p["questions_naming_tables_by_group"] == {"A": 0, "B": 0, "C": 9, "D": 9, "E": 9}
    assert lex_p["questions_naming_columns"] == 36
    assert lex_p["questions_naming_columns_by_group"] == {"A": 11, "B": 9, "C": 12, "D": 3, "E": 1}
    assert lex_p["nl_questions_naming_tables"] == 0, lex_p["nl_leaked_details"]
    assert lex_p["nl_questions_naming_columns"] == 0, lex_p["nl_leaked_details"]
    assert lex_p["nl_questions_naming_tables_by_group"] == {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    assert lex_p["nl_questions_naming_columns_by_group"] == {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}


def test_bird_hybrid_mart_nl_open_retrieval_zero_rule_path(monkeypatch) -> None:
    """Verify `open_retrieval` mode never calls rule-based seed or retrieval extractors."""
    import benchmarks.bird_mart_aug.baselines as bl_mod

    build_database(DB_PATH, QUERIES_JSON_PATH)
    queries = json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        catalogs, ddls, cards = load_domain_metadata(con)
    finally:
        con.close()

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Rule-based extractor must NOT be called in open_retrieval mode")

    monkeypatch.setattr(bl_mod, "infer_seeds_from_question", _forbid)
    monkeypatch.setattr(bl_mod, "extract_retrieval_query_from_question", _forbid)

    b2_neg = 0
    b5_neg = 0
    for q in queries:
        assert q.get("question_nl"), q["id"]
        dom = q["domain"]
        ev_b2 = evaluate_operator_metrics_for_query(
            "B2_unweighted_flat_bm25",
            q,
            catalogs[dom],
            cards[dom],
            seed_mode="open_retrieval",
        )
        ev_b5 = evaluate_operator_metrics_for_query(
            "B5_steinermart_full",
            q,
            catalogs[dom],
            cards[dom],
            seed_mode="open_retrieval",
        )
        prompt_b5 = bl_mod.build_prompt_for_baseline(
            "B5_steinermart_full", q, ddls[dom], ev_b5
        )
        assert q["question_nl"] in prompt_b5
        if ev_b2["neg_inversion"]:
            b2_neg += 1
        if ev_b5["neg_inversion"]:
            b5_neg += 1

    assert b5_neg == 0
    assert b2_neg >= 7


def test_bird_counterfactual_arms_b2g_and_b4g() -> None:
    """Verify counterfactual arms B2g (unweighted+gates) and B4g (directed+gates, no role-wt/neg-strip)."""
    if not DB_PATH.is_file() or not QUERIES_JSON_PATH.is_file():
        build_database(DB_PATH, QUERIES_JSON_PATH)
    queries = json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
    q_by_id = {q["id"]: q for q in queries}

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        catalogs, _ddls, cards = load_domain_metadata(con)
    finally:
        con.close()

    # 1) B2g keeps B2's unweighted graph + flat raw BM25 (zero fan-out detection on Group C, fails Group A role)
    qc = q_by_id["BIRD-HM-C01"]
    ev_b2g_c = evaluate_operator_metrics_for_query(
        "B2g_unweighted_gates", qc, catalogs[qc["domain"]], cards[qc["domain"]]
    )
    assert ev_b2g_c["fanout_detected"] is False
    # Because unweighted closure emits no fanout_warning, a flat join bypasses GRAIN_GATE on B2g
    flat_sql_c = "SELECT p.person_name FROM rw_metric_rep_asof r JOIN rw_metric_rep_category_asof rc ON r.employee_no = rc.employee_no JOIN rw_person p ON r.employee_no = p.employee_no"
    allowed_c = {"rw_metric_rep_asof", "rw_metric_rep_category_asof", "rw_person"}
    assert _check_steinermart_pre_gates(flat_sql_c, qc, ev_b2g_c, allowed_c, declared_left_edge_names(catalogs[qc["domain"]])) is None

    # 2) B4g keeps B4's directed closure + flat raw BM25 (retains Group C fanout_warning & Group D LEFT/driving root, but loses Group E negation & Group A role)
    ev_b4g_c = evaluate_operator_metrics_for_query(
        "B4g_directed_gates", qc, catalogs[qc["domain"]], cards[qc["domain"]]
    )
    assert ev_b4g_c["fanout_detected"] is True
    assert _check_steinermart_pre_gates(flat_sql_c, qc, ev_b4g_c, allowed_c, declared_left_edge_names(catalogs[qc["domain"]])) is not None

    qd = q_by_id["BIRD-HM-D01"]
    ev_b4g_d = evaluate_operator_metrics_for_query(
        "B4g_directed_gates", qd, catalogs[qd["domain"]], cards[qd["domain"]]
    )
    assert ev_b4g_d["jc_exact"] is True

    qe = q_by_id["BIRD-HM-E01"]
    ev_b4g_e = evaluate_operator_metrics_for_query(
        "B4g_directed_gates", qe, catalogs[qe["domain"]], cards[qe["domain"]]
    )
    assert ev_b4g_e["neg_inversion"] is True


def test_b5_zero_preservation_gate_fires_only_on_declared_left_edges() -> None:
    """The zero-entity preservation gate is keyed on catalog-declared `join_default: left`.

    The solver also labels reverse edges leaving the driving table as LEFT (an orientation
    heuristic). That label must not make the gate reject the benchmark's own reference SQL
    for the dual-role and wormhole groups, while the declared Group D edges must still be
    enforced.
    """
    if not DB_PATH.is_file() or not QUERIES_JSON_PATH.is_file():
        build_database(DB_PATH, QUERIES_JSON_PATH)
    queries = json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        catalogs, _ddls, cards = load_domain_metadata(con)
    finally:
        con.close()

    for dom, cat in catalogs.items():
        assert len(declared_left_edge_names(cat)) == 1, dom

    n_heuristic_only = 0
    n_declared = 0
    for q in queries:
        dom = q["domain"]
        declared = declared_left_edge_names(catalogs[dom])
        ev = evaluate_operator_metrics_for_query(
            "B5_steinermart_full", q, catalogs[dom], cards[dom]
        )
        edges = ev["closure"].get("edges") or []
        allowed = set(q["seeds"])
        for e in edges:
            allowed.update({e["left_table"], e["right_table"]})
        if ev["top3_retrieved"]:
            allowed.add(ev["top3_retrieved"][0]["table_name"])

        left_names = {e["name"] for e in edges if e["join_type"] == "left"}
        uses_declared = bool(left_names & declared)

        if q["group"] in ("Group_A_Dual_Role", "Group_B_Wormhole"):
            assert not uses_declared, q["id"]
            if left_names:
                n_heuristic_only += 1
            err = _check_steinermart_pre_gates(
                q["gold_sql"], q, ev, allowed, declared
            )
            assert err is None, f"{q['id']}: gold SQL rejected: {err}"

        if q["group"] == "Group_D_Zero_Preservation":
            assert uses_declared, q["id"]
            n_declared += 1
            drv = ev["closure"]["driving_table"]
            keys = " ".join(str(e["on_sql"]) for e in edges)
            # Carries every join key but no LEFT JOIN: must be stopped by the gate.
            inner_sql = f"SELECT COUNT(*) FROM {drv} /* {keys} */"
            err = _check_steinermart_pre_gates(inner_sql, q, ev, allowed, declared)
            assert err is not None and "LEFT JOIN" in err, q["id"]
            # With no declared edge the same SQL passes the zero-preservation check.
            assert _check_steinermart_pre_gates(inner_sql, q, ev, allowed, set()) is None

    # Guards against the test going vacuous if the solver stops emitting heuristic LEFT edges.
    assert n_heuristic_only > 0
    assert n_declared == 12
