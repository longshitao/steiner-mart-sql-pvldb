#!/usr/bin/env python3
"""Build the self-contained BIRD-HybridMart DuckDB database and verify all 60 benchmark queries.

Generates:
  - `benchmarks/bird_mart_aug/bird_hybrid_mart.duckdb`
  - `benchmarks/bird_mart_aug/benchmark_queries.json` (with verified gold_result != trap_result)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import jieba

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bird_mart_aug.schemas_and_seeds import (
    build_60_benchmark_queries,
    get_domain_definitions,
)
from app.services.orm_schema.negation_strip import _drop_negated_for_fts

DB_PATH = Path(__file__).resolve().parent / "bird_hybrid_mart.duckdb"
QUERIES_JSON_PATH = Path(__file__).resolve().parent / "benchmark_queries.json"

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize bilingual English + Chinese text using jieba (aligned with build_orm_search_index.py)."""
    raw = _TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw:
        if re.match(r"^[\u4e00-\u9fff]+$", tok):
            for seg in jieba.lcut(tok):
                if seg.strip():
                    out.append(seg.strip())
        else:
            out.append(tok)
            if "_" in tok:
                out.extend(p for p in tok.split("_") if p)
    return out


def build_disjoint_3tier_card(col_meta: dict[str, Any]) -> dict[str, Any]:
    """Build both raw Flat BM25 tokens and SteinerMart Dual-View Negation-Stripped 5:2:1 disjoint buckets."""
    tname = col_meta["table_name"]
    cname = col_meta["column_name"]
    syns = col_meta.get("synonyms", "")
    raw_comment = col_meta.get("comment", "")

    # Stripped comment view for index (Dual-View Negation Stripping)
    # Also strip English "NOT <phrase>" / "do NOT use as <phrase>" clauses alongside Chinese _drop_negated_for_fts
    stripped_comment = _drop_negated_for_fts(raw_comment)
    stripped_comment = re.sub(
        r"(?:do\s+not\s+(?:use|count|treat|aggregate)\s+as|never\s+(?:use|sum|count|treat|aggregate)\s+as|not\s+)[a-z0-9_\s]*",
        " ",
        stripped_comment,
        flags=re.IGNORECASE,
    )

    ident_set = set(tokenize_mixed(f"{tname} {cname}"))
    syn_raw = set(tokenize_mixed(syns))
    syn_set = syn_raw - ident_set
    comm_raw = set(tokenize_mixed(stripped_comment))
    comm_set = comm_raw - ident_set - syn_set

    # Flat unstripped tokens (keep repetition for TF sensitivity in standard Flat BM25)
    flat_raw_tokens = tokenize_mixed(f"{tname} {cname} {syns} {raw_comment}")

    return {
        "table_name": tname,
        "column_name": cname,
        "raw_comment": raw_comment,
        "stripped_comment": stripped_comment,
        "ident_tokens": sorted(ident_set),
        "synonym_tokens": sorted(syn_set),
        "comment_tokens": sorted(comm_set),
        "flat_raw_tokens": flat_raw_tokens,
    }


def _norm_rows(rows: list[tuple[Any, ...]]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for r in rows:
        item: list[Any] = []
        for v in r:
            if isinstance(v, float):
                item.append(round(v, 4))
            else:
                item.append(v)
        out.append(item)
    return out


def compute_query_lexical_profile(
    queries: list[dict[str, Any]] | None = None,
    domains: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute deterministic lexical identifier & extractor statistics across all 60 Track B queries."""
    from benchmarks.bird_mart_aug.baselines import (
        extract_retrieval_query_from_question,
        infer_seeds_from_question,
    )

    if domains is None:
        domains = get_domain_definitions()
    if queries is None:
        queries = (
            json.loads(QUERIES_JSON_PATH.read_text(encoding="utf-8"))
            if QUERIES_JSON_PATH.is_file()
            else build_60_benchmark_queries()
        )

    dom_tables: dict[str, set[str]] = {}
    dom_columns: dict[str, set[str]] = {}
    for dom_id, dom in domains.items():
        tbls: set[str] = set()
        cols: set[str] = set()
        for stmt in dom["ddl"]:
            lines = [ln.strip() for ln in stmt.strip().splitlines() if ln.strip()]
            tmatch = re.match(r"CREATE\s+TABLE\s+(\w+)", lines[0], re.IGNORECASE)
            if tmatch:
                tbls.add(tmatch.group(1))
            for ln in lines[1:]:
                cm = re.match(r"^(\w+)\s+(VARCHAR|DOUBLE|INTEGER|DATE)\b", ln, re.IGNORECASE)
                if cm:
                    cols.add(cm.group(1))
        dom_tables[dom_id] = tbls
        dom_columns[dom_id] = cols

    seed_hits = 0
    ad_search_strings: set[str] = set()
    table_by_group = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    column_by_group = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    nl_table_by_group = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    nl_column_by_group = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    nl_leaked_details: list[str] = []

    for q in queries:
        dom_id = q["domain"]
        grp = q["group"].split("_")[1]
        q_text = q["question"]
        q_nl = str(q.get("question_nl") or "")
        if set(infer_seeds_from_question(q_text, dom_id)) == set(q["seeds"]):
            seed_hits += 1
        if grp != "E":
            ad_search_strings.add(extract_retrieval_query_from_question(q_text, dom_id))
        if any(re.search(r"\b" + re.escape(t) + r"\b", q_text) for t in dom_tables[dom_id]):
            table_by_group[grp] += 1
        if any(re.search(r"\b" + re.escape(c) + r"\b", q_text) for c in dom_columns[dom_id]):
            column_by_group[grp] += 1
        if q_nl:
            hit_tbls = [
                t
                for t in sorted(dom_tables[dom_id])
                if re.search(r"\b" + re.escape(t) + r"\b", q_nl, re.IGNORECASE)
            ]
            hit_cols = [
                c
                for c in sorted(dom_columns[dom_id])
                if re.search(r"\b" + re.escape(c) + r"\b", q_nl, re.IGNORECASE)
            ]
            if hit_tbls:
                nl_table_by_group[grp] += 1
                nl_leaked_details.append(f"{q['id']} tables={hit_tbls}")
            if hit_cols:
                nl_column_by_group[grp] += 1
                nl_leaked_details.append(f"{q['id']} cols={hit_cols}")

    return {
        "n_queries": len(queries),
        "seed_extractor_hits": seed_hits,
        "distinct_ad_search_strings": len(ad_search_strings),
        "questions_naming_tables": sum(table_by_group.values()),
        "questions_naming_tables_by_group": table_by_group,
        "questions_naming_columns": sum(column_by_group.values()),
        "questions_naming_columns_by_group": column_by_group,
        "nl_questions_naming_tables": sum(nl_table_by_group.values()),
        "nl_questions_naming_tables_by_group": nl_table_by_group,
        "nl_questions_naming_columns": sum(nl_column_by_group.values()),
        "nl_questions_naming_columns_by_group": nl_column_by_group,
        "nl_leaked_details": nl_leaked_details,
    }


def build_database(db_path: Path = DB_PATH, queries_path: Path = QUERIES_JSON_PATH) -> dict[str, Any]:
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        domains = get_domain_definitions()
        con.execute(
            """
            CREATE TABLE bird_hybrid_catalog (
                domain_id VARCHAR PRIMARY KEY,
                catalog_json VARCHAR,
                ddl_full_text VARCHAR
            );
            CREATE TABLE bird_hybrid_search_card (
                domain_id VARCHAR,
                table_name VARCHAR,
                column_name VARCHAR,
                raw_comment VARCHAR,
                stripped_comment VARCHAR,
                ident_tokens_json VARCHAR,
                synonym_tokens_json VARCHAR,
                comment_tokens_json VARCHAR,
                flat_raw_tokens_json VARCHAR
            );
            """
        )

        for dom_id, dom in domains.items():
            for stmt in dom["ddl"]:
                con.execute(stmt)
            for stmt in dom["seeds"]:
                con.execute(stmt)

            # Build full annotated DDL text for LLM prompts (including defensive negative comments)
            col_comment_map = {
                (c["table_name"], c["column_name"]): c["comment"]
                for c in dom["columns_meta"]
            }
            annotated_ddl_blocks: list[str] = []
            for stmt in dom["ddl"]:
                lines = [ln.strip() for ln in stmt.strip().splitlines() if ln.strip()]
                tmatch = re.match(r"CREATE\s+TABLE\s+(\w+)", lines[0], re.IGNORECASE)
                tname = tmatch.group(1) if tmatch else ""
                new_lines: list[str] = []
                for ln in lines:
                    cm = re.match(r"^(\w+)\s+(VARCHAR|DOUBLE|INTEGER|DATE)\b", ln)
                    if cm and (tname, cm.group(1)) in col_comment_map:
                        comment_str = col_comment_map[(tname, cm.group(1))]
                        new_lines.append(f"  {ln}  -- {comment_str}")
                    else:
                        new_lines.append(ln)
                annotated_ddl_blocks.append("\n".join(new_lines))

            full_ddl_text = "\n\n".join(annotated_ddl_blocks)
            con.execute(
                "INSERT INTO bird_hybrid_catalog VALUES (?, ?, ?)",
                [dom_id, json.dumps(dom["catalog"], ensure_ascii=False), full_ddl_text],
            )

            for cmeta in dom["columns_meta"]:
                card = build_disjoint_3tier_card(cmeta)
                con.execute(
                    "INSERT INTO bird_hybrid_search_card VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        dom_id,
                        card["table_name"],
                        card["column_name"],
                        card["raw_comment"],
                        card["stripped_comment"],
                        json.dumps(card["ident_tokens"], ensure_ascii=False),
                        json.dumps(card["synonym_tokens"], ensure_ascii=False),
                        json.dumps(card["comment_tokens"], ensure_ascii=False),
                        json.dumps(card["flat_raw_tokens"], ensure_ascii=False),
                    ],
                )

        # Verify all 60 queries
        queries = build_60_benchmark_queries()
        verified_count = 0
        for q in queries:
            gold_rows = _norm_rows(con.execute(q["gold_sql"]).fetchall())
            trap_rows = _norm_rows(con.execute(q["trap_sql"]).fetchall())
            if gold_rows == trap_rows:
                raise AssertionError(
                    f"Trap SQL did not diverge from Gold SQL for {q['id']}: both returned {gold_rows}"
                )
            q["gold_result"] = gold_rows
            q["trap_result"] = trap_rows
            verified_count += 1

        queries_path.write_text(
            json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        con.close()

    lex_profile = compute_query_lexical_profile(queries, domains)
    return {
        "db_path": str(db_path),
        "queries_path": str(queries_path),
        "domains": len(domains),
        "verified_queries": verified_count,
        "lexical_profile": lex_profile,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out-queries", type=Path, default=QUERIES_JSON_PATH)
    parser.add_argument("--bird-sqlite-dir", type=Path)
    parser.add_argument("--dev-json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.bird_sqlite_dir is not None:
        from benchmarks.bird_mart_aug.run_batch1 import DEFAULT_OUT, prepare

        out = args.out_dir or DEFAULT_OUT
        if args.dev_json is None:
            parser.error("--bird-sqlite-dir requires --dev-json")
        info = prepare(args.bird_sqlite_dir, args.dev_json, out)
        print(json.dumps(info["freeze"]["counts"], ensure_ascii=False))
        return 0

    info = build_database(args.db, args.out_queries)
    print(f"[OK] Built BIRD-HybridMart database: {json.dumps(info, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
