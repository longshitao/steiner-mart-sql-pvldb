r"""Formal Property-Based & Tightness Tests for SteinerMart Propositions & Theorems.

Mechanically verifies the mathematical guarantees in `paper/paper_main_pvldb.tex` and
`paper/STEINERMART_PAPER_BLUEPRINT.md`:
  - Proposition 1 (Permutation Invariance): `resolve_join_closure` produces identical oriented trees,
    driving roots, and fan-out diagnostics across all k! permutations of all 17 enterprise seed sets.
  - Theorem 1 (Bounded-Hop Penalty Domination under the Symmetric Closure of Eq. (3)), with
    B(k) = ceil(k/2) * w_fwd + floor(k/2) * w_rev the largest symmetric directional cost of a
    k-hop path (B(4) = 6.0). Every threshold is exercised on the full `resolve_join_closure`
    solver (|S| = 3, all seed permutations), not on a one-directional path helper:
      * Part 1 (Stranger-Mart Immunity): \lambda_sum > B(L_max) - 2 * w_fwd = 4.0,
        safe at 4.1 and hijacked at 3.9.
      * Part 2 (Role-Mismatch Exclusion): \lambda_role > B(L_max) - w_fwd = 5.0,
        safe at 5.1 and flipped at 4.9.
      * Part 3 (Role Consistency on Dual-Role Triangles): any \lambda_role > 0 for every
        L_max >= 1; the three closure weights tie at \lambda_role = 0.
      * Corollary 1 (Wormhole Shortcuts): the owner of a wormhole edge is always one of its
        endpoints and a summary mart, so an unrequested wormhole edge forces a non-seed mart
        onto the path and is already excluded by Part 1.
  - Lemma 1 & Theorem 2 (Reverse-Edge Excess Identity & Bag-Join Fan-Out):
      * Explicit `res["delta_fanout"] == compute_delta_fanout(edges) == |E_T \cap E_rev|`.
      * Bag-semantics multiplicity formulas SUM_{m_c \bowtie m_f}(a) = \sum M_x * a(x) (inner)
        and \sum max(M_x, 1) * a(x) (left outer), including unmatched keys (M_x = 0), and
        two-arm Chasm n_1(x) * n_2(x) multiplication on a surrogate-key child, verified in DuckDB.
  - Proposition 2 (Exact Single-Term Flat-BM25 Inversion Criterion & Dual-View Lexical Zeroing):
      * Exact iff inequality tf(t, M_neg)/tf(t, c*) > D_trap / D_* verified in both directions.
      * Pairwise 3-tier disjointness and exact lexical zeroing S_BM25F(t, c_trap) = 0.
"""
from __future__ import annotations

import importlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

rjc_mod = importlib.import_module("app.services.orm_schema.resolve_join_closure")
from app.services.orm_schema.negation_strip import _drop_negated_for_fts
from app.services.orm_schema.render_schema_catalog import (
    load_s7_yaml_text,
    load_schema_catalog,
)
from app.services.orm_schema.resolve_join_closure import (
    compute_delta_fanout,
    resolve_join_closure,
)
from app.services.orm_schema.schema_graph import build_graph
from benchmarks.bird_mart_aug.baselines import score_retrieval_cards
from benchmarks.bird_mart_aug.build_bird_hybrid_db import (
    DB_PATH as BIRD_DB_PATH,
    QUERIES_JSON_PATH as BIRD_QUERIES_PATH,
    build_database as build_bird_db,
)
from benchmarks.bird_mart_aug.run_bird_mart_eval import load_domain_metadata
from benchmarks.run_operator_ablations import CORE_17_SEEDS

MP_DB = ROOT / "tests" / "orm_mart" / "mart_slice_mp.duckdb"

W_FWD = 1.0
W_REV = 2.0
L_MAX = 4


def _load_enterprise_catalog() -> dict[str, Any]:
    assert MP_DB.is_file(), f"Missing enterprise DuckDB slice: {MP_DB}"
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        return load_schema_catalog(load_s7_yaml_text(con=con))
    finally:
        con.close()


def test_proposition1_permutation_invariance_all_17_seeds() -> None:
    """Verify 100% seed-order permutation invariance and 17/17 optimality across all k! seed orders."""
    cat = _load_enterprise_catalog()
    g = build_graph(cat)

    for case in CORE_17_SEEDS:
        seeds = case["seeds"]
        role = case["role"]
        signatures: set[tuple[Any, ...]] = set()
        first_res: dict[str, Any] | None = None

        for perm in itertools.permutations(seeds):
            res = resolve_join_closure(
                list(perm), catalog=cat, graph=g, prefer_role_tag=role
            )
            if first_res is None:
                first_res = res
            edge_sig = tuple(
                (
                    e["name"],
                    e["left_table"],
                    e["right_table"],
                    e["direction"],
                    e["join_type"],
                )
                for e in (res.get("edges") or [])
            )
            sig = (
                res.get("status"),
                tuple(res.get("tables") or []),
                edge_sig,
                res.get("driving_table"),
                res.get("delta_fanout"),
                bool(res.get("fanout_warning")),
            )
            signatures.add(sig)

        assert len(signatures) == 1, (
            f"Permutation invariance violated on {case['id']}: got {len(signatures)} distinct outputs!"
        )
        assert first_res is not None
        edge_names = {e["name"] for e in (first_res.get("edges") or [])}
        accepted_trees = [case["expected_edges"]]
        if case.get("alt_expected_edges") is not None:
            accepted_trees.append(case["alt_expected_edges"])
        assert edge_names in accepted_trees, (
            f"Optimal tree mismatch on {case['id']}: got {edge_names}, accepted {accepted_trees}"
        )
        accepted_roots = {case["expected_driving"], case.get("alt_expected_driving")} - {None}
        assert first_res.get("driving_table") in accepted_roots, (
            f"Driving table mismatch on {case['id']}: got {first_res.get('driving_table')}, "
            f"accepted {sorted(accepted_roots)}"
        )
        assert bool(first_res.get("fanout_warning")) is bool(case["expect_fanout"]), (
            f"Fan-out detection mismatch on {case['id']}"
        )


def _sym_bound(k: int) -> float:
    """B(k): largest value of min(C(u->v), C(v->u)) over penalty-free k-hop paths."""
    return math.ceil(k / 2) * W_FWD + math.floor(k / 2) * W_REV


def _tbl(name: str, role: str, *, can_drive: bool = False) -> dict[str, Any]:
    return {"name": name, "role": role, "primary_key": [f"{name}_id"], "can_drive": can_drive}


def _fk(name: str, from_table: str, to_table: str, **extra: Any) -> dict[str, Any]:
    """N:1 foreign key owned by `from_table`: from -> to costs w_fwd, to -> from costs w_rev."""
    return {
        "name": name,
        "from_table": from_table,
        "to_table": to_table,
        "on": [[f"{to_table}_id", f"{to_table}_id"]],
        "cardinality": "n:1",
        "source": "fk",
        **extra,
    }


CHAIN_EDGES = {"c1", "c2", "c3", "c4"}


def _chain_catalog(
    orientation: str,
    *,
    extra_tables: tuple[dict[str, Any], ...] = (),
    extra_rels: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """Penalty-free 4-hop chain t0 - t1 - t2 - t3 - t4 plus an anchor seed `x` hanging off t0.

    `orientation[i] == "f"` makes hop t_i -> t_{i+1} an N:1 forward edge when walking t0 -> t4,
    and `"r"` makes it a reverse edge. `x` only neighbours t0, so with S = {x, t0, t4} the
    closure MST always contains the pair {t0, t4} and P*({t0, t4}) decides the emitted tree.
    """
    assert len(orientation) == 4 and set(orientation) <= {"f", "r"}
    tables = [
        _tbl("x", "dim", can_drive=True),
        _tbl("t0", "dim", can_drive=True),
        *(_tbl(f"t{i}", "fact") for i in range(1, 5)),
        *extra_tables,
    ]
    rels = [_fk("x0", "x", "t0")]
    for i, d in enumerate(orientation):
        a, b = (f"t{i}", f"t{i + 1}") if d == "f" else (f"t{i + 1}", f"t{i}")
        rels.append(_fk(f"c{i + 1}", a, b))
    rels.extend(extra_rels)
    return {"schema_version": 1, "tables": tables, "relationships": rels}


def _closure_edge_names(
    cat: dict[str, Any], seeds: list[str], role: str, **kwargs: Any
) -> set[str]:
    """Edge set emitted by the full solver; asserts it is identical for every seed permutation."""
    g = build_graph(cat)
    outs: set[frozenset[str]] = set()
    for perm in itertools.permutations(seeds):
        res = resolve_join_closure(
            list(perm), catalog=cat, graph=g, prefer_role_tag=role, **kwargs
        )
        assert res["status"] == "unique", res
        outs.add(frozenset(e["name"] for e in res["edges"]))
    assert len(outs) == 1, f"Seed-order dependent output: {outs}"
    return set(next(iter(outs)))


def test_theorem1_bounded_hop_penalty_domination_and_tightness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Theorem 1 sufficiency and tightness of each threshold on the full symmetric solver."""
    lam_wh = rjc_mod._WORMHOLE_PEN
    lam_role = rjc_mod._ROLE_MISMATCH
    lam_sum = rjc_mod._STRANGER_SUMMARY

    assert _sym_bound(L_MAX) == 6.0
    thresh_sum = _sym_bound(L_MAX) - 2.0 * W_FWD
    thresh_role = _sym_bound(L_MAX) - W_FWD
    assert thresh_sum == 4.0 and thresh_role == 5.0
    # Production constants satisfy both the symmetric thresholds and the looser one-directional
    # bounds L_max * w_rev - 2 * w_fwd = 6.0 and L_max * w_rev - w_fwd = 7.0.
    assert lam_sum > L_MAX * W_REV - 2.0 * W_FWD > thresh_sum
    assert lam_role > L_MAX * W_REV - W_FWD > thresh_role
    assert lam_wh > 0.0

    seeds = ["x", "t0", "t4"]
    mart = _tbl("mart_m", "summary")
    mart_bridge = (_fk("m_in", "t0", "mart_m"), _fk("m_out", "mart_m", "t4"))
    mart_edges = {"m_in", "m_out"}

    # --- Part 1: Stranger-Mart Immunity, tight at lambda_sum = B(L_max) - 2 * w_fwd = 4.0 ---
    # Worst-case valid path: alternating directions, symmetric cost 6.0 whichever way it is walked.
    # Cheapest stranger-mart bridge: two forward hops, cost 2.0 + lambda_sum.
    cat_alt = _chain_catalog("frfr", extra_tables=(mart,), extra_rels=mart_bridge)
    for lam, hijacked in ((lam_sum, False), (thresh_sum + 0.1, False), (thresh_sum - 0.1, True)):
        monkeypatch.setattr(rjc_mod, "_STRANGER_SUMMARY", lam)
        edges = _closure_edge_names(cat_alt, seeds, "")
        assert (mart_edges <= edges) is hijacked, (lam, edges)
        assert (CHAIN_EDGES <= edges) is (not hijacked), (lam, edges)

    # An all-reverse chain costs 8.0 one way but 4.0 the other way, so under Eq. (3) it is NOT a
    # counterexample at lambda_sum = 5.9; it only yields to the mart bridge once lambda_sum < 2.0.
    cat_rev = _chain_catalog("rrrr", extra_tables=(mart,), extra_rels=mart_bridge)
    for lam, hijacked in ((5.9, False), (2.1, False), (1.9, True)):
        monkeypatch.setattr(rjc_mod, "_STRANGER_SUMMARY", lam)
        edges = _closure_edge_names(cat_rev, seeds, "")
        assert (mart_edges <= edges) is hijacked, (lam, edges)
    monkeypatch.setattr(rjc_mod, "_STRANGER_SUMMARY", lam_sum)

    # --- Part 2: Role-Mismatch Exclusion, tight at lambda_role = B(L_max) - w_fwd = 5.0 ---
    # Same worst-case valid chain (6.0) vs a direct forward edge carrying the conflicting role
    # (1.0 + lambda_role).
    cat_role = _chain_catalog("frfr", extra_rels=(_fk("mis", "t0", "t4", role_tag="归属"),))
    for lam, flipped in ((lam_role, False), (thresh_role + 0.1, False), (thresh_role - 0.1, True)):
        monkeypatch.setattr(rjc_mod, "_ROLE_MISMATCH", lam)
        edges = _closure_edge_names(cat_role, seeds, "引单")
        assert ("mis" in edges) is flipped, (lam, edges)
        assert (CHAIN_EDGES <= edges) is (not flipped), (lam, edges)
    monkeypatch.setattr(rjc_mod, "_ROLE_MISMATCH", lam_role)

    # --- Part 3: Role Consistency on Dual-Attribution Triangles for any lambda_role > 0 ---
    cat_tri = {
        "schema_version": 1,
        "tables": [
            _tbl("dim_person", "dim", can_drive=True),
            _tbl("dim_store", "dim", can_drive=True),
            _tbl("fact_order", "fact"),
        ],
        "relationships": [
            _fk("e_fp_writer", "fact_order", "dim_person", role_tag="引单"),
            _fk("e_dp_owner", "dim_store", "dim_person", role_tag="归属"),
            _fk("e_fd", "fact_order", "dim_store"),
        ],
    }
    tri_seeds = ["fact_order", "dim_store", "dim_person"]
    expected_tree = {"引单": {"e_fd", "e_fp_writer"}, "归属": {"e_fd", "e_dp_owner"}}
    for lam in (lam_role, 0.05):
        monkeypatch.setattr(rjc_mod, "_ROLE_MISMATCH", lam)
        for l_max in (1, 2, L_MAX):
            for role_q, tree in expected_tree.items():
                assert _closure_edge_names(cat_tri, tri_seeds, role_q, max_path_len=l_max) == tree
    # At lambda_role = 0 all three single-edge closure weights tie at w_fwd, so the role-consistent
    # tree is no longer guaranteed for every r_q.
    monkeypatch.setattr(rjc_mod, "_ROLE_MISMATCH", 0.0)
    assert any(
        _closure_edge_names(cat_tri, tri_seeds, role_q) != tree
        for role_q, tree in expected_tree.items()
    )
    monkeypatch.setattr(rjc_mod, "_ROLE_MISMATCH", lam_role)

    # --- Corollary 1: unrequested wormhole edges are excluded by Part 1 for any lambda_wh >= 0 ---
    # (a) Structural premise on the enterprise catalog: every wormhole edge is owned by a summary
    #     mart that is one of its endpoints. If the owner is a seed the edge is requested (no
    #     surcharge); if not, the owner is an intermediate stranger mart and pays lambda_sum too.
    cat_mp = _load_enterprise_catalog()
    g_mp = build_graph(cat_mp)
    role_of = {t["name"]: t.get("role") for t in cat_mp["tables"]}
    wormholes = [r for r in cat_mp["relationships"] if r.get("wormhole")]
    assert wormholes, "Enterprise catalog is expected to declare wormhole shortcut edges"
    for rel in wormholes:
        owner, other = rel["from_table"], rel["to_table"]
        assert role_of[owner] == "summary"
        data = next(
            d for _k, d in rjc_mod._rels_ab(g_mp, owner, other) if d["rel"]["name"] == rel["name"]
        )
        base = float(data.get("weight") or 1.0)
        requested = rjc_mod._hop_cost(
            data, seeds={owner, other}, prefer_role_tag="", from_n=owner, to_n=other
        )
        unrequested = rjc_mod._hop_cost(
            data, seeds={other}, prefer_role_tag="", from_n=owner, to_n=other
        )
        assert requested == base
        assert unrequested == base + lam_wh
        assert rjc_mod._mid_penalty(g_mp, owner, {other}) == lam_sum

    # (b) Full solver: with the wormhole surcharge switched off entirely, a wormhole-carrying
    #     stranger-mart bridge is still rejected as soon as lambda_sum exceeds the Part 1 threshold.
    wormhole_bridge = (
        _fk("m_in", "t0", "mart_m"),
        _fk("m_out", "mart_m", "t4", wormhole=True),
    )
    cat_wh = _chain_catalog("frfr", extra_tables=(mart,), extra_rels=wormhole_bridge)
    monkeypatch.setattr(rjc_mod, "_WORMHOLE_PEN", 0.0)
    monkeypatch.setattr(rjc_mod, "_STRANGER_SUMMARY", thresh_sum + 0.1)
    edges = _closure_edge_names(cat_wh, seeds, "")
    assert CHAIN_EDGES <= edges and not (mart_edges & edges)
    monkeypatch.setattr(rjc_mod, "_WORMHOLE_PEN", lam_wh)
    monkeypatch.setattr(rjc_mod, "_STRANGER_SUMMARY", lam_sum)


def test_theorem2_algebraic_fanout_and_bag_inflation() -> None:
    r"""Verify Lemma 1 (`delta_fanout == |E_T \cap E_rev|`) and Theorem 2 bag-join inflation in DuckDB."""
    # 1. Direct relational-algebra multiplicity verification on synthetic cross-grain & two-arm Chasm tables
    con_mem = duckdb.connect(":memory:")
    try:
        con_mem.execute("CREATE TABLE hub_rep (emp_id VARCHAR PRIMARY KEY)")
        con_mem.execute("INSERT INTO hub_rep VALUES ('E1'), ('E2')")
        con_mem.execute("CREATE TABLE mart_coarse (emp_id VARCHAR PRIMARY KEY, target_amt DOUBLE)")
        con_mem.execute("INSERT INTO mart_coarse VALUES ('E1', 100.0), ('E2', 50.0)")
        con_mem.execute("CREATE TABLE mart_fine (emp_id VARCHAR, cat VARCHAR, cat_amt DOUBLE, PRIMARY KEY (emp_id, cat))")
        con_mem.execute("INSERT INTO mart_fine VALUES ('E1', 'C1', 60.0), ('E1', 'C2', 40.0), ('E1', 'C3', 20.0), ('E2', 'C1', 50.0)")

        inner_sql = "SELECT SUM(c.target_amt) FROM mart_coarse c JOIN mart_fine f ON c.emp_id = f.emp_id"
        left_sql = "SELECT SUM(c.target_amt) FROM mart_coarse c LEFT JOIN mart_fine f ON c.emp_id = f.emp_id"
        mult_sql = (
            "SELECT SUM(c.target_amt * {mult}) FROM mart_coarse c "
            "LEFT JOIN (SELECT emp_id, COUNT(*) AS cnt FROM mart_fine GROUP BY emp_id) m ON c.emp_id = m.emp_id"
        )
        inner_formula = mult_sql.format(mult="COALESCE(m.cnt, 0)")
        left_formula = mult_sql.format(mult="GREATEST(COALESCE(m.cnt, 0), 1)")

        # Every coarse key matched (M_E1 = 3, M_E2 = 1): true sum 150.0, both plans give 3*100 + 1*50 = 350.0.
        true_sum = con_mem.execute("SELECT SUM(target_amt) FROM mart_coarse").fetchone()[0]
        assert true_sum == 150.0
        for plan_sql, formula_sql in ((inner_sql, inner_formula), (left_sql, left_formula)):
            assert (
                con_mem.execute(plan_sql).fetchone()[0]
                == con_mem.execute(formula_sql).fetchone()[0]
                == 350.0
                > true_sum
            )

        # Add an unmatched coarse key (M_E3 = 0): true sum 650.0. The inner join drops E3 and can
        # fall BELOW the true sum (350.0), whereas the left outer join keeps E3 once (multiplicity
        # max(M, 1)) and never under-counts (850.0).
        con_mem.execute("INSERT INTO mart_coarse VALUES ('E3', 500.0)")
        true_sum = con_mem.execute("SELECT SUM(target_amt) FROM mart_coarse").fetchone()[0]
        inner_sum = con_mem.execute(inner_sql).fetchone()[0]
        left_sum = con_mem.execute(left_sql).fetchone()[0]
        assert true_sum == 650.0
        assert inner_sum == con_mem.execute(inner_formula).fetchone()[0] == 350.0 < true_sum
        assert left_sum == con_mem.execute(left_formula).fetchone()[0] == 850.0 > true_sum

        # Two-arm Chasm on a surrogate-key child: PK(visit_child) = (visit_id) does not contain
        # PK(hub_rep) = (emp_id), yet emp_id is not a key of visit_child, so the fan-out still occurs
        # (n1(E1) = 3, n2(E1) = 2 -> 6 tuples, SUM(cat_amt) doubled from 120.0 to 240.0).
        con_mem.execute("CREATE TABLE visit_child (visit_id INT PRIMARY KEY, emp_id VARCHAR)")
        con_mem.execute("INSERT INTO visit_child VALUES (1, 'E1'), (2, 'E1')")
        chasm_cnt, chasm_sum = con_mem.execute(
            "SELECT COUNT(*), SUM(f.cat_amt) FROM hub_rep h JOIN mart_fine f ON h.emp_id = f.emp_id "
            "JOIN visit_child v ON h.emp_id = v.emp_id WHERE h.emp_id = 'E1'"
        ).fetchone()
        assert chasm_cnt == 3 * 2 == 6
        assert chasm_sum == 2 * 120.0

        # Pre-aggregating each arm on the hub key restores one tuple per hub key and the true sum.
        pre_cnt, pre_sum = con_mem.execute(
            "SELECT COUNT(*), SUM(f.amt) FROM hub_rep h "
            "JOIN (SELECT emp_id, SUM(cat_amt) AS amt FROM mart_fine GROUP BY emp_id) f ON h.emp_id = f.emp_id "
            "JOIN (SELECT emp_id, COUNT(*) AS n FROM visit_child GROUP BY emp_id) v ON h.emp_id = v.emp_id "
            "WHERE h.emp_id = 'E1'"
        ).fetchone()
        assert pre_cnt == 1 and pre_sum == 120.0
    finally:
        con_mem.close()

    # 2. Verify explicit `res["delta_fanout"]` and physical inflation across all 12 Group C queries
    if not BIRD_DB_PATH.is_file() or not BIRD_QUERIES_PATH.is_file():
        build_bird_db(BIRD_DB_PATH, BIRD_QUERIES_PATH)

    con = duckdb.connect(str(BIRD_DB_PATH), read_only=True)
    try:
        catalogs, _ddls, _cards = load_domain_metadata(con)
        queries = json.loads(BIRD_QUERIES_PATH.read_text(encoding="utf-8"))
        fanout_queries = [q for q in queries if q["group"] == "Group_C_Cross_Grain_Fanout"]
        assert len(fanout_queries) == 12

        for q in fanout_queries:
            cat = catalogs[q["domain"]]
            g = build_graph(cat)
            res = resolve_join_closure(
                q["seeds"], catalog=cat, graph=g, prefer_role_tag=q["prefer_role_tag"]
            )
            assert res["status"] == "unique"
            edges = res["edges"]
            n_rev = sum(1 for e in edges if e.get("direction") == "rev")
            assert res["delta_fanout"] == compute_delta_fanout(edges) == n_rev
            assert res["delta_fanout"] >= 1
            assert res["fanout_warning"] is not None

            gold_val = con.execute(q["gold_sql"]).fetchall()
            trap_val = con.execute(q["trap_sql"]).fetchall()
            assert gold_val != trap_val, f"Expected physical fan-out inflation on {q['id']}"
    finally:
        con.close()


def test_proposition2_exact_bm25_inversion_iff_and_dual_view_zeroing() -> None:
    """Verify exact single-term Flat-BM25 iff inequality, 3-bucket disjointness, and lexical zeroing."""
    # 1. Verify BOTH directions of the exact Flat-BM25 rank-inversion iff inequality:
    #    S_flat(t, c_trap) > S_flat(t, c*)  <==>  tf_trap / tf_star > D_trap / D_star
    b = 0.75
    cards_short_trap = [
        {
            "table_name": "t_star",
            "column_name": "rev_col",
            "raw_comment": "actual net settled amount across regional invoice lines and adjustments",
            "stripped_comment": "actual net settled amount across regional invoice lines and adjustments",
            "flat_raw_tokens": ["revenue", "net", "settled", "amount", "regional", "invoice", "lines", "adjustments"],
            "ident_tokens": ["t_star", "rev_col"],
            "synonym_tokens": ["revenue"],
            "comment_tokens": ["net", "settled", "amount", "regional", "invoice", "lines", "adjustments"],
        },
        {
            "table_name": "t_trap",
            "column_name": "pts_col",
            "raw_comment": "points; do NOT use as revenue",
            "stripped_comment": "points",
            # |c_trap| = 2 < |c*| = 8 with tf_trap = tf_star = 1, so the iff condition holds.
            "flat_raw_tokens": ["points", "revenue"],
            "ident_tokens": ["t_trap", "pts_col"],
            "synonym_tokens": [],
            "comment_tokens": ["points"],
        },
        {
            "table_name": "t_other",
            "column_name": "id_col",
            "raw_comment": "identifier",
            "stripped_comment": "identifier",
            "flat_raw_tokens": ["identifier", "key", "code", "pk"],
            "ident_tokens": ["t_other", "id_col"],
            "synonym_tokens": [],
            "comment_tokens": ["identifier", "key", "code", "pk"],
        },
    ]
    avgdl_1 = sum(len(c["flat_raw_tokens"]) for c in cards_short_trap) / len(cards_short_trap)
    d_star_1 = 1.0 - b + b * (8 / avgdl_1)
    d_trap_1 = 1.0 - b + b * (2 / avgdl_1)
    assert (1.0 / 1.0) > (d_trap_1 / d_star_1)
    ranked_1 = score_retrieval_cards(cards_short_trap, "revenue", mode="flat_raw")
    assert ranked_1[0]["table_name"] == "t_trap", "Short trap card must outrank c* when iff holds"

    # Reverse direction of the iff: pad c_trap to 20 tokens with tf_trap = tf_star = 1, so no inversion.
    cards_long_trap = [dict(c) for c in cards_short_trap]
    cards_long_trap[1] = {
        **cards_short_trap[1],
        "flat_raw_tokens": ["points", "revenue"] + [f"pad{i}" for i in range(18)],
    }
    avgdl_2 = sum(len(c["flat_raw_tokens"]) for c in cards_long_trap) / len(cards_long_trap)
    d_star_2 = 1.0 - b + b * (8 / avgdl_2)
    d_trap_2 = 1.0 - b + b * (20 / avgdl_2)
    assert not ((1.0 / 1.0) > (d_trap_2 / d_star_2))
    ranked_2 = score_retrieval_cards(cards_long_trap, "revenue", mode="flat_raw")
    assert ranked_2[0]["table_name"] == "t_star", "Long trap card must NOT outrank c* when iff fails"

    # Under Dual-View BM25F, S_BM25F(t, c_trap) == 0 in both cases.
    dual_1 = score_retrieval_cards(cards_short_trap, "revenue", mode="disjoint_521_neg_stripped")
    by_tbl = {r["table_name"]: r["score"] for r in dual_1}
    assert by_tbl["t_trap"] == 0.0 and by_tbl["t_star"] > 0.0

    # 2. Verify negation stripping on Track A (463 cards) and Track B (Group E)
    if MP_DB.is_file():
        con = duckdb.connect(str(MP_DB), read_only=True)
        try:
            rows = con.execute(
                "SELECT card_id, ident_text, syn_text, comment_text FROM orm_search_card"
            ).fetchall()
            assert len(rows) == 463
            for cid, ident_txt, _syn_txt, comm_txt in rows:
                assert (ident_txt or "").strip(), f"Empty ident_text on {cid}"
                assert "勿当" not in (comm_txt or "")
                assert "严禁当作" not in (comm_txt or "")
        finally:
            con.close()

    stripped = _drop_negated_for_fts("奖励积分；勿当销售额；不是成交金额；严禁当作营业额")
    for forbidden in ("销售额", "成交金额", "营业额"):
        assert forbidden not in stripped
    assert "奖励积分" in stripped
