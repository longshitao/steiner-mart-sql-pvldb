#!/usr/bin/env python3
"""Track B (`BIRD-HybridMart`) Operator + End-to-End LLM SOTA Baseline Evaluation (Paper Table 4).

Evaluates 7 Arms (Baselines B1-B5 + Counterfactual Gate Arms B2g/B4g) across 60 queries (3 BIRD domains x 5 Perturbation Groups):
  - B1: Full-DDL Prompting (No Graph, No Gates)
  - B2: Unweighted Graph + Flat Raw BM25
  - B3: B2 + Exec-Error Self-Correction (2 Rounds)
  - B2g: B2 + Pre-Exec Gates (2-Round Retry)
  - B4: Directed Closure (No Role-Wt/Gates) + Flat Raw BM25
  - B4g: B4 + Pre-Exec Gates (2-Round Retry)
  - B5: SteinerMart (Full + Pre-Execution Gates)

Outputs:
  - `benchmarks/results/bird_hybrid_mart_eval.json`
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.core.tokenizer import count_tokens as estimate_tokens
from benchmarks.bird_mart_aug.baselines import (
    BASELINE_DEFS,
    build_open_seed_selector_prompt,
    build_prompt_for_baseline,
    evaluate_operator_metrics_for_query,
    infer_seeds_from_question,
    parse_open_seed_response,
    score_retrieval_cards,
)
from benchmarks.bird_mart_aug.build_bird_hybrid_db import (
    DB_PATH,
    QUERIES_JSON_PATH,
    _norm_rows,
    build_database,
)
from tests.orm_code_graph.harness.env_bootstrap import load_agent_env

RESULTS_PATH = ROOT / "benchmarks" / "results" / "bird_hybrid_mart_eval.json"

_SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    m = _SQL_BLOCK_RE.search(txt)
    if m:
        sql = m.group(1).strip()
    else:
        sql = txt
    sql = sql.rstrip(";").strip()
    return sql


def _numeric_only(row: list[Any]) -> list[float]:
    return [
        float(v)
        for v in row
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]


def _result_matches(actual: list[list[Any]], expected: list[list[Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    for r_act, r_exp in zip(actual, expected):
        if len(r_act) == len(r_exp):
            matched = True
            for va, ve in zip(r_act, r_exp):
                if isinstance(va, (int, float)) and isinstance(ve, (int, float)):
                    if abs(float(va) - float(ve)) > 1e-2:
                        matched = False
                        break
                else:
                    if str(va).strip() != str(ve).strip():
                        matched = False
                        break
            if matched:
                continue
        # Fallback: if expected row is purely numeric and actual row includes leading entity ID/name columns, compare numeric projection
        num_exp = _numeric_only(r_exp)
        num_act = _numeric_only(r_act)
        if num_exp and len(num_exp) == len(r_exp) and len(num_act) == len(num_exp):
            if all(abs(va - ve) <= 1e-2 for va, ve in zip(num_act, num_exp)):
                continue
        return False
    return True


def declared_left_edge_names(catalog: dict[str, Any]) -> set[str]:
    """Names of catalog relationships that explicitly declare `join_default: left`.

    The solver also emits `join_type == "left"` for reverse (1:N) edges leaving the
    driving table as an orientation heuristic; those are advisory and carry no
    zero-preservation contract. Only catalog-declared edges do.
    """
    return {
        str(r.get("name") or "")
        for r in (catalog.get("relationships") or [])
        if str(r.get("join_default") or "").lower() == "left"
    }


def _check_steinermart_pre_gates(
    sql: str,
    q: dict[str, Any],
    op_eval: dict[str, Any],
    allowed_tables: set[str],
    declared_left_edges: set[str],
) -> str | None:
    """Enforce SteinerMart Pre-Execution Deterministic Gates (TABLE_GATE + JOIN_GATE + Grain/Fanout Gate).

    `declared_left_edges` is the set of relationship names whose catalog entry declares
    `join_default: left` (see `declared_left_edge_names`); the zero-entity preservation
    gate fires only when the closure uses one of them.
    """
    sql_lower = sql.lower()
    # 1. TABLE_GATE: no stranger tables outside allowed closure + target table
    all_dom_tables = re.findall(r"\b(?:rw|fin|f1)_[a-z0-9_]+\b", sql_lower)
    for t in all_dom_tables:
        if t not in allowed_tables:
            return (
                f"[TABLE_GATE BLOCKED] SQL references unauthorized table `{t}` outside "
                f"the resolved Steiner closure {sorted(allowed_tables)}. Rewrite using only allowed tables."
            )

    # 2. JOIN_GATE: if closure has unique edges, verify required tables & join keys are present
    closure = op_eval["closure"]
    edges = closure.get("edges") or []
    for e in edges:
        on_sql = str(e.get("on_sql") or "")
        # Extract column names from on_sql
        cols = [c.split(".")[-1].strip().lower() for c in on_sql.split("=")]
        for col in cols:
            if col and col not in sql_lower:
                return (
                    f"[JOIN_GATE BLOCKED] SQL is missing mandatory join key `{col}` from "
                    f"Steiner closure edge `{on_sql}`. You must join along `{on_sql}`."
                )

    # 3. Zero-Entity Preservation Gate: require LEFT JOIN from driving table and zero-preserving average.
    #    Fires only for edges whose catalog relationship declares `join_default: left`; the solver's
    #    heuristic LEFT on reverse edges leaving the driving table does not trigger it.
    drv = closure.get("driving_table")
    has_left_edge = any(
        str(e.get("join_type") or "").lower() == "left"
        and str(e.get("name") or "") in declared_left_edges
        for e in edges
    )
    if drv and has_left_edge:
        if "left join" not in sql_lower and "left outer join" not in sql_lower:
            return (
                f"[JOIN_GATE BLOCKED] Closure specifies `LEFT JOIN` with driving table `{drv}` "
                f"to preserve zero-event entities. Use `FROM {drv} LEFT JOIN ...`."
            )
        if "avg(" in sql_lower and "coalesce(" not in sql_lower:
            return (
                f"[GRAIN_GATE BLOCKED] SQL uses raw `AVG(...)` over a `LEFT JOIN` without `COALESCE(..., 0)`, "
                f"which silently drops zero-event entities (`NULL` rows). Wrap the metric in `COALESCE(..., 0)` "
                f"or divide the sum/count by `COUNT(DISTINCT {drv}_pk)`."
            )
        if "group by" in sql_lower:
            return (
                f"[GRAIN_GATE BLOCKED] The user asked for a single overall aggregate across `{drv}`, "
                "not a multi-row `GROUP BY`. Remove `GROUP BY` and return a single summary row."
            )

    # 4. Group C Fan-out Gate: when fanout_warning is active, disallow raw flat multi-join without subquery/DISTINCT
    if closure.get("fanout_warning"):
        has_subquery_or_cte = (
            sql_lower.count("select") >= 2
            or "distinct" in sql_lower
            or "with " in sql_lower
        )
        if not has_subquery_or_cte:
            return (
                f"[GRAIN_GATE BLOCKED] Cross-grain 1:N fan-out detected: {closure['fanout_warning']} "
                "You must pre-aggregate the 1:N table(s) in a subquery or CTE before joining."
            )

    return None


def load_domain_metadata(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, list[dict[str, Any]]]]:
    catalogs: dict[str, dict[str, Any]] = {}
    ddls: dict[str, str] = {}
    cards: dict[str, list[dict[str, Any]]] = {}

    for dom_id, cat_json, ddl_txt in con.execute(
        "SELECT domain_id, catalog_json, ddl_full_text FROM bird_hybrid_catalog"
    ).fetchall():
        catalogs[dom_id] = json.loads(cat_json)
        ddls[dom_id] = ddl_txt
        cards[dom_id] = []

    for row in con.execute(
        """
        SELECT domain_id, table_name, column_name, raw_comment, stripped_comment,
               ident_tokens_json, synonym_tokens_json, comment_tokens_json, flat_raw_tokens_json
        FROM bird_hybrid_search_card
        """
    ).fetchall():
        dom_id = row[0]
        cards.setdefault(dom_id, []).append(
            {
                "table_name": row[1],
                "column_name": row[2],
                "raw_comment": row[3],
                "stripped_comment": row[4],
                "ident_tokens": json.loads(row[5]),
                "synonym_tokens": json.loads(row[6]),
                "comment_tokens": json.loads(row[7]),
                "flat_raw_tokens": json.loads(row[8]),
            }
        )
    return catalogs, ddls, cards


async def run_llm_for_query(
    client: AsyncOpenAI,
    model_id: str,
    baseline_key: str,
    q: dict[str, Any],
    full_ddl_text: str,
    op_eval: dict[str, Any],
    db_path: Path,
    declared_left_edges: set[str],
) -> dict[str, Any]:
    prompt = build_prompt_for_baseline(baseline_key, q, full_ddl_text, op_eval)
    prompt_tokens = estimate_tokens(prompt)
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

    closure = op_eval["closure"]
    if "inferred_seeds" in op_eval:
        allowed_tables = set(op_eval["inferred_seeds"] or [])
    else:
        allowed_tables = set(infer_seeds_from_question(q["question"], q["domain"]))
    for e in closure.get("edges") or []:
        if e.get("left_table"):
            allowed_tables.add(e["left_table"])
        if e.get("right_table"):
            allowed_tables.add(e["right_table"])
    if op_eval["top3_retrieved"]:
        allowed_tables.add(op_eval["top3_retrieved"][0]["table_name"])

    max_attempts = (
        3
        if baseline_key
        in (
            "B3_chess_dinsql_style",
            "B2g_unweighted_gates",
            "B4g_directed_gates",
            "B5_steinermart_full",
        )
        else 1
    )
    sql = ""
    valid_sql = False
    ex_match = False
    trap_hit = False
    rewrites = 0
    error_msg = ""
    t0 = time.perf_counter()

    for attempt in range(max_attempts):
        content = ""
        for _net_try in range(4):
            try:
                resp = await client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=600,
                )
                content = resp.choices[0].message.content or ""
                break
            except Exception as net_exc:
                if _net_try == 3:
                    error_msg = f"LLM API error: {net_exc}"
                await asyncio.sleep(2.0 * (_net_try + 1))
        sql = extract_sql(content)

        # Pre-execution gate check for gate-enabled arms (B2g, B4g, B5)
        if baseline_key in (
            "B2g_unweighted_gates",
            "B4g_directed_gates",
            "B5_steinermart_full",
        ):
            gate_err = _check_steinermart_pre_gates(
                sql, q, op_eval, allowed_tables, declared_left_edges
            )
            if gate_err and attempt + 1 < max_attempts:
                rewrites += 1
                messages.append({"role": "assistant", "content": f"```sql\n{sql}\n```"})
                messages.append({"role": "user", "content": gate_err})
                continue

        # Execute on DuckDB
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            rows = _norm_rows(con.execute(sql).fetchall())
            valid_sql = True
            error_msg = ""
            ex_match = _result_matches(rows, q["gold_result"])
            trap_hit = _result_matches(rows, q["trap_result"])
            break
        except Exception as exc:
            valid_sql = False
            error_msg = str(exc)
            if attempt + 1 < max_attempts:
                rewrites += 1
                messages.append({"role": "assistant", "content": f"```sql\n{sql}\n```"})
                messages.append(
                    {
                        "role": "user",
                        "content": f"DuckDB execution failed with error:\n{error_msg}\nFix the SQL query and return ONLY the corrected ```sql ... ``` block.",
                    }
                )
        finally:
            con.close()

    return {
        "query_id": q["id"],
        "domain": q["domain"],
        "group": q["group"],
        "seed_mode": op_eval.get("seed_mode", "oracle_rule"),
        "inferred_seeds": op_eval.get("inferred_seeds", []),
        "seed_exact": bool(op_eval.get("seed_exact", True)),
        "seed_recall": float(op_eval.get("seed_recall", 1.0)),
        "top1_hit": op_eval["top1_hit"],
        "recall3_hit": op_eval["recall3_hit"],
        "neg_inversion": op_eval["neg_inversion"],
        "jc_exact": op_eval["jc_exact"],
        "wormhole_or_triangle_trap": op_eval["wormhole_or_triangle_trap"],
        "fanout_expected": op_eval["fanout_expected"],
        "fanout_detected": op_eval["fanout_detected"],
        "valid_sql": valid_sql,
        "ex_match": ex_match,
        "trap_hit": trap_hit,
        "sql_rewrites": rewrites,
        "prompt_tokens": prompt_tokens,
        "latency_s": round(time.perf_counter() - t0, 2),
        "generated_sql": sql,
        "error": error_msg,
    }


def aggregate_baseline_summary(
    baseline_key: str,
    model_id: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    n = max(1, len(records))
    n_seed_em = sum(1 for r in records if r.get("seed_exact", True))
    avg_seed_rec = round(
        100.0 * sum(float(r.get("seed_recall", 1.0)) for r in records) / n, 1
    )
    n_top1 = sum(1 for r in records if r["top1_hit"])
    n_rec3 = sum(1 for r in records if r["recall3_hit"])

    neg_records = [r for r in records if r["group"] == "Group_E_Negative_Instruction"]
    n_neg_total = max(1, len(neg_records))
    n_neg_inv = sum(1 for r in neg_records if r["neg_inversion"])

    n_jc = sum(1 for r in records if r["jc_exact"])
    n_wh_tri = sum(1 for r in records if r["wormhole_or_triangle_trap"])

    fan_records = [r for r in records if r["fanout_expected"]]
    n_fan_total = max(1, len(fan_records))
    n_fan_det = sum(1 for r in fan_records if r["fanout_detected"])

    n_vsr = sum(1 for r in records if r["valid_sql"])
    n_ex = sum(1 for r in records if r["ex_match"])
    n_trap = sum(1 for r in records if r["trap_hit"])
    avg_tok = int(round(sum(r["prompt_tokens"] for r in records) / n))
    avg_lat = round(sum(r["latency_s"] for r in records) / n, 2)

    # Per-group EX breakdown
    groups = [
        "Group_A_Dual_Role",
        "Group_B_Wormhole",
        "Group_C_Cross_Grain_Fanout",
        "Group_D_Zero_Preservation",
        "Group_E_Negative_Instruction",
    ]
    group_ex: dict[str, str] = {}
    for g in groups:
        grecs = [r for r in records if r["group"] == g]
        if grecs:
            ghit = sum(1 for r in grecs if r["ex_match"])
            group_ex[g] = f"{ghit}/{len(grecs)} ({round(100.0 * ghit / len(grecs), 1)}%)"

    meta = BASELINE_DEFS[baseline_key]
    return {
        "baseline_key": baseline_key,
        "code": meta["code"],
        "label": meta["label"],
        "model": model_id,
        "n_queries": len(records),
        "seed_exact_count": n_seed_em,
        "seed_exact_pct": round(100.0 * n_seed_em / n, 1),
        "seed_recall_pct": avg_seed_rec,
        "top1_hit_count": n_top1,
        "top1_hit_pct": round(100.0 * n_top1 / n, 1),
        "recall3_pct": round(100.0 * n_rec3 / n, 1),
        "neg_inversion_count": n_neg_inv,
        "neg_inversion_total": len(neg_records),
        "neg_inversion_pct": round(100.0 * n_neg_inv / n_neg_total, 1),
        "jc_em_count": n_jc,
        "jc_em_pct": round(100.0 * n_jc / n, 1),
        "wormhole_triangle_traps": n_wh_tri,
        "wormhole_triangle_trap_pct": round(100.0 * n_wh_tri / n, 1),
        "fanout_recall_count": n_fan_det,
        "fanout_recall_total": len(fan_records),
        "fanout_recall_pct": round(100.0 * n_fan_det / n_fan_total, 1),
        "vsr_count": n_vsr,
        "vsr_pct": round(100.0 * n_vsr / n, 1),
        "ex_count": n_ex,
        "ex_pct": round(100.0 * n_ex / n, 1),
        "trap_hit_count": n_trap,
        "trap_hit_pct": round(100.0 * n_trap / n, 1),
        "avg_prompt_tokens": avg_tok,
        "avg_latency_s": avg_lat,
        "group_ex_breakdown": group_ex,
    }


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"baselines": {}, "summaries": []}


def _save_state(path: Path, state: dict[str, Any], model_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for bkey in BASELINE_DEFS:
        bobj = state["baselines"].get(bkey)
        if bobj and bobj.get("queries"):
            recs = list(bobj["queries"].values())
            summaries.append(aggregate_baseline_summary(bkey, model_id, recs))
    state["summaries"] = summaries
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


async def _ensure_open_seed_cache(
    queries: list[dict[str, Any]],
    catalogs: dict[str, dict[str, Any]],
    cards: dict[str, list[dict[str, Any]]],
    open_seed_cache: dict[str, list[str]],
    *,
    api_key: str,
    base_url: str,
    model_id: str,
    concurrency: int,
) -> None:
    """Run deterministic temperature=0.0 open-domain LLM seed linking per (query_id, retrieval_mode)."""
    tasks_needed: list[tuple[dict[str, Any], str]] = []
    for q in queries:
        for rmode in ("flat_raw", "disjoint_521_neg_stripped"):
            ck = f"{q['id']}::{rmode}"
            if ck not in open_seed_cache:
                tasks_needed.append((q, rmode))
    if not tasks_needed:
        return

    print(
        f"[OPEN-SEED] Running temperature=0.0 open-domain schema linking ({len(tasks_needed)} items)..."
    )
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
    sem = asyncio.Semaphore(max(1, concurrency))

    from benchmarks.bird_mart_aug.baselines import _normalize_open_nl_query

    async def _link_one(q_item: dict[str, Any], rmode: str) -> None:
        dom = q_item["domain"]
        q_nl = str(q_item.get("question_nl") or q_item["question"])
        ranked = score_retrieval_cards(
            cards[dom], _normalize_open_nl_query(q_nl), mode=rmode
        )
        prompt = build_open_seed_selector_prompt(q_nl, catalogs[dom], ranked[:3])
        raw = ""
        async with sem:
            for _try in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model_id,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=160,
                    )
                    raw = resp.choices[0].message.content or ""
                    break
                except Exception:
                    await asyncio.sleep(2.0 * (_try + 1))
        preds = parse_open_seed_response(raw, catalogs[dom], ranked[:3])
        open_seed_cache[f"{q_item['id']}::{rmode}"] = preds

    await asyncio.gather(*(_link_one(q_item, rmode) for q_item, rmode in tasks_needed))
    await client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baselines",
        default=",".join(BASELINE_DEFS.keys()),
        help="Comma-separated baseline keys",
    )
    parser.add_argument(
        "--seed-mode",
        choices=("oracle_rule", "open_retrieval"),
        default="oracle_rule",
        help="oracle_rule: Panel A controlled post-seed; open_retrieval: Panel B open-seed identifier-free BIRD-HybridMart-NL",
    )
    parser.add_argument("--model", default="qwen-max", help="LiteLLM model alias")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--operator-only", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    # 1. Build/Verify BIRD-HybridMart DuckDB & 60 queries
    build_info = build_database(DB_PATH, QUERIES_JSON_PATH)
    print(f"[OK] Verified BIRD-HybridMart DB ({build_info['verified_queries']} queries)")

    queries = json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        catalogs, ddls, cards = load_domain_metadata(con)
    finally:
        con.close()
    all_warehouse_ddl = "\n\n".join(ddls.values())

    load_agent_env()
    get_settings.cache_clear()
    settings = get_settings()
    api_key = os.environ.get("OPENAI_API_KEY") or settings.agent_api_key or "sk-noop"
    base_url = os.environ.get("OPENAI_BASE_URL") or settings.agent_base_url
    model_id = args.model

    bkeys = [b.strip() for b in args.baselines.split(",") if b.strip()]
    state = _load_state(args.out) if args.resume else {"baselines": {}, "summaries": []}
    state["model"] = model_id
    state["seed_mode"] = args.seed_mode
    state["n_total_queries"] = len(queries)
    state["lexical_profile"] = build_info.get("lexical_profile") or {}
    open_seed_cache: dict[str, list[str]] = state.setdefault("open_seed_cache", {})

    if args.seed_mode == "open_retrieval" and not args.operator_only:
        lex_prof = build_info.get("lexical_profile") or {}
        if (
            int(lex_prof.get("nl_questions_naming_tables", 0)) != 0
            or int(lex_prof.get("nl_questions_naming_columns", 0)) != 0
        ):
            raise RuntimeError(
                f"BIRD-HybridMart-NL identifier leak detected: {lex_prof.get('nl_leaked_details')}"
            )
        asyncio.run(
            _ensure_open_seed_cache(
                queries,
                catalogs,
                cards,
                open_seed_cache,
                api_key=api_key,
                base_url=base_url,
                model_id=model_id,
                concurrency=int(args.concurrency),
            )
        )
        _save_state(args.out, state, model_id)

    for bkey in bkeys:
        if bkey not in BASELINE_DEFS:
            raise ValueError(f"Unknown baseline {bkey}")
        bobj = state["baselines"].setdefault(
            bkey,
            {
                "baseline_key": bkey,
                "label": BASELINE_DEFS[bkey]["label"],
                "queries": {},
            },
        )
        print(
            f"\n================ [{BASELINE_DEFS[bkey]['label']} | seed_mode={args.seed_mode}] ================"
        )

        # Precompute operator metrics for all 60 queries
        op_evals: dict[str, dict[str, Any]] = {}
        rmode = (
            "disjoint_521_neg_stripped"
            if bkey == "B5_steinermart_full"
            else "flat_raw"
        )
        for q in queries:
            dom = q["domain"]
            pred_override = (
                open_seed_cache.get(f"{q['id']}::{rmode}")
                if args.seed_mode == "open_retrieval" and f"{q['id']}::{rmode}" in open_seed_cache
                else None
            )
            op_evals[q["id"]] = evaluate_operator_metrics_for_query(
                bkey,
                q,
                catalogs[dom],
                cards[dom],
                seed_mode=args.seed_mode,
                predicted_seeds_override=pred_override,
            )

        if args.operator_only:
            for q in queries:
                op = op_evals[q["id"]]
                bobj["queries"][q["id"]] = {
                    "query_id": q["id"],
                    "domain": q["domain"],
                    "group": q["group"],
                    "seed_mode": args.seed_mode,
                    "inferred_seeds": op["inferred_seeds"],
                    "seed_exact": op["seed_exact"],
                    "seed_recall": op["seed_recall"],
                    "top1_hit": op["top1_hit"],
                    "recall3_hit": op["recall3_hit"],
                    "neg_inversion": op["neg_inversion"],
                    "jc_exact": op["jc_exact"],
                    "wormhole_or_triangle_trap": op["wormhole_or_triangle_trap"],
                    "fanout_expected": op["fanout_expected"],
                    "fanout_detected": op["fanout_detected"],
                    "valid_sql": False,
                    "ex_match": False,
                    "trap_hit": False,
                    "sql_rewrites": 0,
                    "prompt_tokens": estimate_tokens(
                        build_prompt_for_baseline(
                            bkey,
                            q,
                            all_warehouse_ddl if bkey == "B1_full_ddl" else ddls[q["domain"]],
                            op,
                        )
                    ),
                    "latency_s": 0.0,
                    "generated_sql": "",
                    "error": "operator_only",
                }
            _save_state(args.out, state, model_id)
            continue

        pending_qs = [
            q
            for q in queries
            if not (
                args.resume
                and q["id"] in bobj["queries"]
                and bobj["queries"][q["id"]].get("error") != "operator_only"
            )
        ]
        if not pending_qs:
            print(f"  [RESUME-SKIP] All 60 queries already recorded for {bkey}")
            continue

        async def _run_batch(qlist: list[dict[str, Any]]) -> None:
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
            sem = asyncio.Semaphore(max(1, int(args.concurrency)))

            async def _one(q_item: dict[str, Any]) -> None:
                qid = q_item["id"]
                dom = q_item["domain"]
                async with sem:
                    rec = await run_llm_for_query(
                        client,
                        model_id,
                        bkey,
                        q_item,
                        all_warehouse_ddl if bkey == "B1_full_ddl" else ddls[dom],
                        op_evals[qid],
                        DB_PATH,
                        declared_left_edge_names(catalogs[dom]),
                    )
                    bobj["queries"][qid] = rec
                    status = "PASS" if rec["ex_match"] else ("TRAP" if rec["trap_hit"] else "FAIL")
                    print(
                        f"  [{status}] {qid} ({q_item['group']}): jc={rec['jc_exact']} top1={rec['top1_hit']} time={rec['latency_s']}s"
                    )
                    _save_state(args.out, state, model_id)

            await asyncio.gather(*(_one(q_item) for q_item in qlist))
            await client.close()

        asyncio.run(_run_batch(pending_qs))

    _save_state(args.out, state, model_id)
    print(f"\n[OK] Saved BIRD-HybridMart Table 4 evaluation to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
