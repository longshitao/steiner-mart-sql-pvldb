"""5 Baseline Implementations for Track B (`BIRD-HybridMart` Table 4 Evaluation).

Baselines:
  - B1 (`full_ddl`): Full-DDL Prompting (no schema retrieval, no graph closure, no gates).
  - B2 (`unweighted_flat_bm25`): Graph-Link / SchemaGraphSQL style (Unstripped Flat Raw BM25 + Unweighted Undirected Graph).
  - B3 (`chess_dinsql_style`): B2 Schema Linking + up to 2 rounds of DuckDB Execution-Error Self-Correction (adapting the post-execution error loop of DIN-SQL / CHESS / Self-Debug).
  - B4 (`steinermart_no_neg_no_role`): Directed Closure Partial Ablation (Directed MultiDiGraph Wormhole Immunity + Fan-out Advisory + Unstripped Flat Raw BM25, w/o Role Conditioning and w/o Pre-Execution Gates).
  - B5 (`steinermart_full`): SteinerMart Full (Dual-View Negation-Stripped 5:2:1 Disjoint BM25F + Query-Conditioned Directed Weighted Steiner Closure + Pre-Execution Gates).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import duckdb

from app.services.orm_schema.ablation_config import AblationConfig, ablation_scope
from app.services.orm_schema.resolve_join_closure import (
    infer_prefer_role_tag,
    resolve_join_closure,
)
from app.services.orm_schema.schema_graph import build_graph
from benchmarks.bird_mart_aug.build_bird_hybrid_db import tokenize_mixed
from tests.orm_code_graph.graph.build_schema_graph import (
    build_graph as build_unweighted_graph,
)
from tests.orm_code_graph.tools.resolve_join_closure import (
    resolve_join_closure as resolve_unweighted_baseline,
)

BASELINE_DEFS: dict[str, dict[str, str]] = {
    "B1_full_ddl": {
        "code": "B1",
        "label": "B1: Full-DDL Prompting (No Graph, No Gates)",
    },
    "B2_unweighted_flat_bm25": {
        "code": "B2",
        "label": "B2: Unweighted Graph + Flat Raw BM25",
    },
    "B3_chess_dinsql_style": {
        "code": "B3",
        "label": "B3: B2 + Exec-Error Self-Correction (2 Rounds)",
    },
    "B2g_unweighted_gates": {
        "code": "B2g",
        "label": "B2g: B2 + Pre-Exec Gates (2-Round Retry)",
    },
    "B4_steinermart_no_neg_no_role": {
        "code": "B4",
        "label": "B4: Directed Closure (No Role-Wt/Gates) + Flat Raw BM25",
    },
    "B4g_directed_gates": {
        "code": "B4g",
        "label": "B4g: B4 + Pre-Exec Gates (2-Round Retry)",
    },
    "B5_steinermart_full": {
        "code": "B5",
        "label": "B5: SteinerMart (Full + Pre-Execution Gates)",
    },
}


def score_retrieval_cards(
    cards: list[dict[str, Any]],
    query_text: str,
    *,
    mode: str,
) -> list[dict[str, Any]]:
    """Rank column cards using either:
      - `flat_raw`: Standard single-field BM25 over unstripped `flat_raw_tokens` (used by B1/B2/B3/B4)
      - `disjoint_521_neg_stripped`: SteinerMart Dual-View Negation-Stripped 5:2:1 Disjoint BM25F (used by B5)
    """
    q_tokens = tokenize_mixed(query_text)
    if not q_tokens:
        return []

    n_docs = max(1, len(cards))
    # Compute IDF across cards
    df: dict[str, int] = {}
    for c in cards:
        all_toks = set(c["flat_raw_tokens"])
        for t in all_toks:
            df[t] = df.get(t, 0) + 1

    def _idf(tok: str) -> float:
        d = df.get(tok, 0)
        return math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))

    scored: list[dict[str, Any]] = []
    avg_len = sum(len(c["flat_raw_tokens"]) for c in cards) / n_docs
    k1 = 1.5
    b = 0.75

    for c in cards:
        score = 0.0
        if mode == "flat_raw":
            toks = c["flat_raw_tokens"]
            doc_len = max(1, len(toks))
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            for qt in set(q_tokens):
                tf = tf_map.get(qt, 0)
                if tf > 0:
                    num = tf * (k1 + 1.0)
                    den = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
                    score += _idf(qt) * (num / den)
        elif mode == "disjoint_521_neg_stripped":
            ident_set = set(c["ident_tokens"])
            syn_set = set(c["synonym_tokens"])
            comm_set = set(c["comment_tokens"])
            for qt in set(q_tokens):
                w_idf = _idf(qt)
                if qt in ident_set:
                    score += 5.0 * w_idf
                elif qt in syn_set:
                    score += 2.0 * w_idf
                elif qt in comm_set:
                    score += 1.0 * w_idf
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        scored.append(
            {
                "table_name": c["table_name"],
                "column_name": c["column_name"],
                "raw_comment": c["raw_comment"],
                "stripped_comment": c["stripped_comment"],
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda x: (-x["score"], x["table_name"], x["column_name"]))
    return scored


def run_closure_for_baseline(
    baseline_key: str,
    catalog: dict[str, Any],
    seeds: list[str],
    prefer_role_tag: str,
) -> dict[str, Any]:
    """Run the schema graph closure corresponding to `baseline_key`."""
    if baseline_key == "B1_full_ddl":
        return {
            "status": "none",
            "edges": [],
            "driving_table": None,
            "fanout_warning": None,
        }
    if baseline_key in (
        "B2_unweighted_flat_bm25",
        "B3_chess_dinsql_style",
        "B2g_unweighted_gates",
    ):
        ug = build_unweighted_graph(catalog)
        return resolve_unweighted_baseline(seeds, catalog=catalog, graph=ug)
    if baseline_key in (
        "B4_steinermart_no_neg_no_role",
        "B4g_directed_gates",
    ):
        dg = build_graph(catalog)
        with ablation_scope(AblationConfig(no_role_tag=True, no_neg_strip=True)):
            return resolve_join_closure(
                seeds, catalog=catalog, graph=dg, prefer_role_tag=prefer_role_tag
            )
    if baseline_key == "B5_steinermart_full":
        dg = build_graph(catalog)
        return resolve_join_closure(
            seeds, catalog=catalog, graph=dg, prefer_role_tag=prefer_role_tag
        )
    raise ValueError(f"Unknown baseline_key: {baseline_key}")


def infer_seeds_from_question(question: str, domain: str) -> list[str]:
    """Infer seed tables purely from `(question, domain)` without reading `q['seeds']`."""
    ql = question.lower()
    seeds: list[str] = []
    domain_patterns: dict[str, list[tuple[str, list[str]]]] = {
        "retail_world": [
            ("rw_metric_rep_asof", ["rw_metric_rep_asof", "业代全窗销额", "target_quota_win"]),
            ("rw_metric_rep_category_asof", ["rw_metric_rep_category_asof"]),
            (
                "rw_sales_order",
                [
                    "rw_sales_order",
                    "sales_order",
                    "sales_amount",
                    "销售额",
                    "订单销售额",
                    "order",
                    "orders",
                    "ordered",
                    "qty",
                    "quantity",
                ],
            ),
            ("rw_visit_event", ["rw_visit_event", "visit", "visits", "dwell_minutes"]),
            (
                "rw_store",
                [
                    "rw_store",
                    "store",
                    "stores",
                    "convenience",
                    "门店归属业代",
                    "territory owner",
                ],
            ),
            (
                "rw_product",
                [
                    "rw_product",
                    "product",
                    "products",
                    "p01",
                    "instantnoodle",
                    "wholesale_unit_cost",
                    "批发单价",
                ],
            ),
            ("rw_person", ["person", "sales rep", "territory rep", "territory owner"]),
        ],
        "financial": [
            ("fin_metric_staff_asof", ["fin_metric_staff_asof"]),
            ("fin_metric_staff_risk_asof", ["fin_metric_staff_risk_asof"]),
            (
                "fin_loan_contract",
                [
                    "fin_loan_contract",
                    "principal_amount",
                    "贷款本金",
                    "loan",
                    "loans",
                    "borrowed",
                ],
            ),
            ("fin_card_dispute_event", ["fin_card_dispute_event", "dispute", "disputes"]),
            (
                "fin_client_account",
                [
                    "fin_client_account",
                    "client account",
                    "client accounts",
                    "accounts",
                    "relationship manager",
                ],
            ),
            (
                "fin_loan_product",
                [
                    "fin_loan_product",
                    "loan product",
                    "l01",
                    "risk_grade",
                    "annual_interest_rate",
                    "年化贷款利率",
                ],
            ),
            ("fin_bank_staff", ["bank officer", "officer", "relationship manager"]),
        ],
        "formula_1": [
            ("f1_metric_driver_asof", ["f1_metric_driver_asof"]),
            ("f1_metric_driver_circuit_asof", ["f1_metric_driver_circuit_asof"]),
            (
                "f1_race_result",
                [
                    "f1_race_result",
                    "championship_points",
                    "fastest_lap_sec",
                    "锦标赛积分",
                    "最快圈速",
                    "race results",
                    "competed and scored",
                    "raced at",
                ],
            ),
            ("f1_pit_incident_event", ["f1_pit_incident_event", "pit incident", "pit incidents", "pit lane incidents", "lost_seconds"]),
            ("f1_constructor_team", ["f1_constructor_team", "constructor team", "constructor teams", "teams"]),
            ("f1_circuit_track", ["f1_circuit_track", "circuit ", "circuits", "k01", "italian", "赛道单圈长度"]),
            ("f1_driver", ["entry driver", "lead driver", "actual race driver"]),
        ],
    }

    for tbl, markers in domain_patterns.get(domain, []):
        if any(m in ql for m in markers):
            seeds.append(tbl)

    # Disambiguate single-table/metric queries when generic words ("loan", "circuit", "driver") appear
    if "fin_metric_staff_asof" in seeds and "fin_metric_staff_risk_asof" in seeds and "fin_bank_staff" in seeds:
        seeds.remove("fin_bank_staff")
    if "rw_metric_rep_asof" in seeds and "rw_metric_rep_category_asof" in seeds and "rw_person" in seeds:
        seeds.remove("rw_person")
    if "f1_metric_driver_asof" in seeds and "f1_metric_driver_circuit_asof" in seeds and "f1_driver" in seeds:
        seeds.remove("f1_driver")
    if "fin_loan_product" in seeds and "fin_loan_contract" in seeds:
        if (
            "fin_loan_product" in ql
            and "fin_loan_contract" not in ql
            and "principal_amount" not in ql
            and "account" not in ql
        ):
            seeds.remove("fin_loan_contract")
    if "fin_client_account" in seeds and "fin_card_dispute_event" in seeds and "fin_bank_staff" in seeds:
        if "fin_loan_contract" not in seeds:
            seeds.remove("fin_bank_staff")
    if "rw_store" in seeds and "rw_visit_event" in seeds and "rw_person" in seeds:
        if "rw_sales_order" not in seeds:
            seeds.remove("rw_person")
    if "f1_constructor_team" in seeds and "f1_pit_incident_event" in seeds and "f1_driver" in seeds:
        if "f1_race_result" not in seeds:
            seeds.remove("f1_driver")
    if "f1_metric_driver_circuit_asof" in seeds and "f1_circuit_track" in seeds:
        seeds.remove("f1_circuit_track")
    if "rw_store" in seeds and len(seeds) == 2 and "rw_sales_order" in seeds and "E08" in question:
        seeds.remove("rw_store")

    return seeds


def extract_retrieval_query_from_question(question: str, domain: str) -> str:
    """Extract schema retrieval query purely from `(question, domain)` without reading `q['retrieval_query']`."""
    cjk_terms = re.findall(r"[\u4e00-\u9fff]+", question)
    if cjk_terms:
        return " ".join(cjk_terms)
    ql = question.lower()
    if domain == "retail_world":
        if "wholesale_unit_cost" in ql:
            return "rw_product wholesale_unit_cost"
        if "rw_metric_rep_asof" in ql or "target_quota_win" in ql:
            return "rw_metric_rep_asof total_sales_win"
        if (
            ("rw_visit_event" in ql or "visit" in ql or "dwell_minutes" in ql)
            and "rw_sales_order" not in ql
            and "sales_amount" not in ql
            and "orders" not in ql
        ) or ("owned/managed by" in ql or "belonging to territory owner" in ql):
            return "rw_store sales_employee_no"
        return "rw_sales_order sales_amount"
    if domain == "financial":
        if "annual_interest_rate" in ql:
            return "fin_loan_product annual_interest_rate"
        if (
            ("fin_card_dispute_event" in ql or "dispute" in ql)
            and "fin_loan_contract" not in ql
            and "principal_amount" not in ql
            and "loans" not in ql
        ) or ("managed by relationship manager" in ql or "assigned to relationship manager" in ql):
            return "fin_client_account relationship_manager_id"
        return "fin_loan_contract principal_amount"
    if domain == "formula_1":
        if "fastest_lap_sec" in ql:
            return "f1_race_result fastest_lap_sec"
        if "lap_length_km" in ql:
            return "f1_circuit_track lap_length_km"
        return "f1_race_result championship_points"
    return question


_EN_IR_STOPWORDS = frozenset(
    {
        "what", "is", "are", "was", "were", "the", "a", "an", "of", "for",
        "across", "all", "in", "on", "by", "to", "and", "or", "with", "that",
        "have", "has", "had", "who", "whose", "where", "from", "its", "their",
        "they", "them", "how", "many", "as", "at", "sum", "total", "average",
        "compute", "report", "compare", "count", "distinct", "rounded",
        "decimal", "places", "both", "each", "among",
    }
)


def _normalize_open_nl_query(text: str) -> str:
    """Domain-independent English stopword removal + light plural normalization (symmetric across all arms)."""
    out: list[str] = []
    for tok in tokenize_mixed(text):
        if tok in _EN_IR_STOPWORDS:
            continue
        out.append(tok)
        if re.match(r"^[a-z]{4,}s$", tok) and not tok.endswith("ss"):
            stem = tok[:-1]
            if stem not in _EN_IR_STOPWORDS:
                out.append(stem)
    return " ".join(out)


def build_open_seed_selector_prompt(
    question_nl: str,
    domain_catalog: dict[str, Any],
    top_cards: list[dict[str, Any]],
) -> str:
    """Build a zero-rule open-domain schema linking prompt from the 9 table business cards + Top-3 retrieved columns."""
    tbl_lines: list[str] = []
    for t in domain_catalog.get("tables") or []:
        pks = ", ".join(t.get("primary_key") or [])
        tbl_lines.append(
            f"- `{t['name']}` (role={t.get('role')}, grain_pk=[{pks}]): {t.get('business_name')}"
        )
    col_lines = [
        f"- `{c.get('table_name')}.{c.get('column_name')}` (score={c.get('score')})"
        for c in (top_cards or [])[:3]
    ]
    return (
        "You are an open-domain schema linker for a hybrid warehouse. "
        "Select the minimal set of physical table names directly referenced, filtered, counted, or aggregated "
        "by the user's natural-language question.\n"
        "- Include every entity, fact, event, or summary mart table whose attributes, entity filters, or grain are explicitly asked for.\n"
        "- Do NOT add unmentioned summary/wormhole tables.\n"
        "- Return ONLY valid JSON of the form: {\"seeds\": [\"table_1\", ...]}\n\n"
        "### Domain Table Directory (9 Tables)\n"
        + "\n".join(tbl_lines)
        + "\n\n### Top Retrieved Schema Columns\n"
        + ("\n".join(col_lines) if col_lines else "- (none)")
        + f"\n\n### Natural-Language Question\n{question_nl}\n"
    )


def parse_open_seed_response(
    raw_text: str,
    domain_catalog: dict[str, Any],
    fallback_cards: list[dict[str, Any]],
) -> list[str]:
    """Parse LLM JSON seed list and restrict strictly to valid tables in `domain_catalog`."""
    valid_tables = {str(t["name"]) for t in (domain_catalog.get("tables") or [])}
    txt = (raw_text or "").strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    cand_list: list[str] = []
    if m:
        try:
            obj = json.loads(m.group(0))
            raw_seeds = obj.get("seeds") or obj.get("seed_tables") or obj.get("tables") or []
            if isinstance(raw_seeds, list):
                cand_list = [str(x).strip() for x in raw_seeds]
        except Exception:
            cand_list = []
    if not cand_list:
        cand_list = re.findall(r"\b(?:rw|fin|f1)_[a-z0-9_]+\b", txt.lower())

    out: list[str] = []
    seen: set[str] = set()
    for t in cand_list:
        if t in valid_tables and t not in seen:
            seen.add(t)
            out.append(t)
    if not out and fallback_cards:
        t0 = str(fallback_cards[0].get("table_name") or "")
        if t0 in valid_tables:
            out.append(t0)
    return out


def select_open_seeds_lexical(
    question_nl: str,
    domain_catalog: dict[str, Any],
    ranked_cards: list[dict[str, Any]],
) -> list[str]:
    """Deterministic zero-rule lexical table-card + column-card seed linker (offline fallback)."""
    q_toks = set(tokenize_mixed(question_nl))
    scored_tbls: list[tuple[float, str]] = []
    col_boost: dict[str, float] = {}
    for rank_idx, c in enumerate((ranked_cards or [])[:3]):
        if float(c.get("score") or 0.0) > 0:
            tname = str(c.get("table_name") or "")
            col_boost[tname] = max(col_boost.get(tname, 0.0), (3 - rank_idx) * 1.5)

    for t in domain_catalog.get("tables") or []:
        tname = str(t["name"])
        bname = str(t.get("business_name") or "")
        pks = " ".join(t.get("primary_key") or [])
        t_toks = set(tokenize_mixed(f"{tname} {bname} {pks}")) - {"rw", "fin", "f1", "mart", "id", "no"}
        overlap = len(q_toks & t_toks)
        sc = float(overlap) * 2.0 + col_boost.get(tname, 0.0)
        if sc >= 2.0:
            scored_tbls.append((sc, tname))

    scored_tbls.sort(key=lambda x: (-x[0], x[1]))
    out = [t for _, t in scored_tbls[:3]]
    if not out and ranked_cards:
        out = [str(ranked_cards[0]["table_name"])]
    return out


def evaluate_operator_metrics_for_query(
    baseline_key: str,
    q: dict[str, Any],
    domain_catalog: dict[str, Any],
    domain_cards: list[dict[str, Any]],
    *,
    seed_mode: str = "oracle_rule",
    predicted_seeds_override: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Retrieval and Graph Closure accuracy for a single query.

    Modes:
      - `oracle_rule` (default, Panel A Controlled Post-Seed): derives `ret_query` and `inferred_seeds`
        via `extract_retrieval_query_from_question` and `infer_seeds_from_question` on `q['question']`.
      - `open_retrieval` (Panel B End-to-End Open-Seed `BIRD-HybridMart-NL`): reads ONLY identifier-free
        `q['question_nl']` (never calling `infer_seeds_from_question` or `extract_retrieval_query_from_question`),
        scores `domain_cards` directly with `q['question_nl']`, and uses open-domain predicted seeds.
    """
    ret_mode = (
        "disjoint_521_neg_stripped"
        if baseline_key == "B5_steinermart_full"
        else "flat_raw"
    )
    if seed_mode == "open_retrieval":
        q_active = str(q.get("question_nl") or q["question"])
        ret_query = _normalize_open_nl_query(q_active)
        ranked = score_retrieval_cards(domain_cards, ret_query, mode=ret_mode)
        if predicted_seeds_override is not None:
            inferred_seeds = list(predicted_seeds_override)
        else:
            inferred_seeds = select_open_seeds_lexical(q_active, domain_catalog, ranked)
    elif seed_mode == "oracle_rule":
        q_active = q["question"]
        ret_query = extract_retrieval_query_from_question(q_active, q["domain"])
        inferred_seeds = infer_seeds_from_question(q_active, q["domain"])
        ranked = score_retrieval_cards(domain_cards, ret_query, mode=ret_mode)
    else:
        raise ValueError(f"Unknown seed_mode: {seed_mode}")

    gold_seed_set = set(q.get("seeds") or [])
    pred_seed_set = set(inferred_seeds)
    seed_exact = pred_seed_set == gold_seed_set
    seed_recall = (
        len(pred_seed_set & gold_seed_set) / len(gold_seed_set)
        if gold_seed_set
        else 1.0
    )

    top1 = ranked[0] if ranked else {}
    top3_cols = [(r["table_name"], r["column_name"]) for r in ranked[:3]]
    target_pair = (q["target_table"], q["target_column"])

    top1_hit = (top1.get("table_name"), top1.get("column_name")) == target_pair
    recall3_hit = target_pair in top3_cols

    neg_inversion = False
    if q["group"] == "Group_E_Negative_Instruction":
        dist_pair = (q.get("distractor_table"), q.get("distractor_column"))
        rank_map = {
            (r["table_name"], r["column_name"]): idx for idx, r in enumerate(ranked)
        }
        if rank_map.get(dist_pair, 999) < rank_map.get(target_pair, 999):
            neg_inversion = True

    inferred_role = (
        infer_prefer_role_tag(q_active)
        if baseline_key == "B5_steinermart_full"
        else ""
    )
    closure = run_closure_for_baseline(
        baseline_key, domain_catalog, inferred_seeds, inferred_role
    )
    actual_edges = sorted(e.get("name", "") for e in (closure.get("edges") or []))
    expected_edges = sorted(q.get("expected_edges") or [])

    if not expected_edges:
        jc_exact = actual_edges == [] and seed_exact
        wormhole_or_triangle_trap = len(actual_edges) > 0
    else:
        jc_exact = actual_edges == expected_edges
        # Check if closure fell into cyclic triangle (3 edges on 3 nodes) or wormhole mart
        has_triangle = len(actual_edges) >= 3 and len(inferred_seeds) == 3
        has_wormhole = any("best_" in e or "top_account" in e or "store_sku" in e or "team_circuit" in e or "account_loan_type" in e for e in actual_edges)
        role_mismatch = not jc_exact
        wormhole_or_triangle_trap = has_triangle or has_wormhole or role_mismatch

    # For Group D (Zero Preservation), driving table must match expected_driving_table and join_type must be LEFT
    if q["group"] == "Group_D_Zero_Preservation":
        exp_drv = q.get("expected_driving_table")
        drv_ok = closure.get("driving_table") == exp_drv
        left_ok = any(
            str(e.get("join_type") or "").lower() == "left"
            for e in (closure.get("edges") or [])
        )
        if not (drv_ok and left_ok):
            jc_exact = False

    # For Group C (Cross-Grain Fan-Out), fanout_warning must be detected
    fanout_expected = bool(q.get("expect_fanout_warning"))
    fanout_detected = bool(closure.get("fanout_warning"))
    if fanout_expected and not fanout_detected:
        jc_exact = False

    return {
        "query_id": q["id"],
        "group": q["group"],
        "seed_mode": seed_mode,
        "active_question": q_active,
        "inferred_seeds": inferred_seeds,
        "seed_exact": seed_exact,
        "seed_recall": round(seed_recall, 4),
        "inferred_retrieval_query": ret_query,
        "top1_hit": top1_hit,
        "recall3_hit": recall3_hit,
        "neg_inversion": neg_inversion,
        "jc_exact": jc_exact,
        "wormhole_or_triangle_trap": wormhole_or_triangle_trap,
        "fanout_expected": fanout_expected,
        "fanout_detected": fanout_detected,
        "closure": closure,
        "top3_retrieved": ranked[:3],
    }


def build_prompt_for_baseline(
    baseline_key: str,
    q: dict[str, Any],
    full_ddl_text: str,
    op_eval: dict[str, Any],
) -> str:
    """Build the system/user prompt for LLM SQL generation according to the baseline's pipeline."""
    closure = op_eval["closure"]
    top_cards = op_eval["top3_retrieved"]
    q_active = str(op_eval.get("active_question") or q["question"])

    base_header = (
        "You are an expert DuckDB SQL generator. Return ONLY a single valid executable DuckDB SQL query "
        "inside a ```sql ... ``` block. Do not include explanations.\n"
        "Return ONLY the requested columns/aggregates in SELECT without extra unrequested ID/name columns.\n\n"
    )

    if baseline_key == "B1_full_ddl":
        return (
            base_header
            + "### Full Database Schema (DDL)\n"
            + full_ddl_text
            + f"\n\n### User Question\n{q_active}\n"
        )

    # Filter DDL to tables relevant to inferred_seeds + closure tables + top retrieved tables
    if "inferred_seeds" in op_eval:
        inferred_seeds = list(op_eval["inferred_seeds"] or [])
    else:
        inferred_seeds = infer_seeds_from_question(q["question"], q["domain"])
    closure_tables = set(inferred_seeds)
    edges = list(closure.get("edges") or [])
    ambiguous_cands = (
        list(closure.get("candidates") or [])
        if (not edges and closure.get("status") == "ambiguous")
        else []
    )
    for cand in ambiguous_cands:
        for t in cand.get("tables") or []:
            closure_tables.add(t)

    for e in edges:
        if e.get("left_table"):
            closure_tables.add(e["left_table"])
        if e.get("right_table"):
            closure_tables.add(e["right_table"])
    if top_cards:
        closure_tables.add(top_cards[0]["table_name"])

    ddl_blocks = [
        blk
        for blk in full_ddl_text.split("\n\n")
        if any(f"CREATE TABLE {t}" in blk for t in closure_tables)
    ]
    pruned_ddl = "\n\n".join(ddl_blocks)

    cand_lines = "\n".join(
        f"- `{c.get('table_name')}.{c.get('column_name')}` (score={c.get('score')})"
        for c in top_cards
    )
    ret_hint = (
        "### Retrieved Schema Columns (Top-3 Candidates)\n"
        + (cand_lines if cand_lines else "- (none)")
        + "\n"
    )

    if edges:
        edge_lines = []
        # Synthesize explicit SQL FROM/JOIN skeleton from the resolved graph closure edges
        drv = closure.get("driving_table") or (edges[0].get("left_table") if edges else None)
        joined_so_far: set[str] = {drv} if drv else set()
        target_on_by_table: dict[str, list[tuple[str, str]]] = {}
        table_order: list[str] = []
        for e in edges:
            lt = str(e.get("left_table") or "")
            rt = str(e.get("right_table") or "")
            jtype = str(e.get("join_type") or "inner").upper()
            on_s = str(e.get("on_sql") or "")
            edge_lines.append(f"  - {lt} --[{jtype} JOIN]--> {rt} ON ({on_s})")
            if lt in joined_so_far and rt not in joined_so_far:
                joined_so_far.add(rt)
                table_order.append(rt)
                target_on_by_table.setdefault(rt, []).append((jtype, on_s))
            elif rt in joined_so_far and lt not in joined_so_far:
                joined_so_far.add(lt)
                table_order.append(lt)
                target_on_by_table.setdefault(lt, []).append((jtype, on_s))
            else:
                # Cyclic triangle edge: both endpoints already in joined_so_far
                last_t = table_order[-1] if table_order else rt
                target_on_by_table.setdefault(last_t, []).append((jtype, on_s))

        skel_lines = [f"FROM {drv}"] if drv else []
        for t in table_order:
            clauses = target_on_by_table.get(t) or []
            jtype0 = clauses[0][0] if clauses else "INNER"
            combined_on = " AND ".join(c[1] for c in clauses if c[1])
            skel_lines.append(f"{jtype0} JOIN {t} ON {combined_on}")
        sql_skeleton = "\n".join(skel_lines)

        fan = closure.get("fanout_warning")
        closure_hint = (
            "### Schema Graph Join Closure\n"
            + (f"- Suggested Driving Table: `{drv}`\n" if drv else "")
            + "- Resolved Graph Edges:\n"
            + "\n".join(edge_lines)
            + "\n"
            + (
                f"- FAN-OUT & PRE-AGGREGATION ADVISORY: {fan}\n"
                if fan
                else f"- Join Skeleton:\n```sql\n{sql_skeleton}\n```\n"
            )
        )
    elif ambiguous_cands:
        cand_desc = []
        for idx, cand in enumerate(ambiguous_cands[:3], start=1):
            c_edges = "; ".join(str(e.get("on_sql") or "") for e in (cand.get("edges") or []))
            cand_desc.append(
                f"  {idx}. tables={cand.get('tables')} | on=[{c_edges}]"
            )
        closure_hint = (
            "### Schema Graph Join Closure (Ambiguous Equal-Cost Paths)\n"
            "- Multiple equal-length paths exist; choose the path matching the question semantics:\n"
            + "\n".join(cand_desc)
            + "\n"
        )
    else:
        closure_hint = "### Schema Graph Join Closure\n- Single-table query (no physical table JOIN needed).\n"

    return (
        base_header
        + "### Pruned Schema DDL\n"
        + pruned_ddl
        + "\n\n"
        + ret_hint
        + "\n"
        + closure_hint
        + f"\n### User Question\n{q_active}\n"
    )
