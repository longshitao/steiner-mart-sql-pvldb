"""SteinerMart 4-stage Harness & Tool Loop for BIRD (aligned with ``tests/orm_mart/harness``).

Mirrors ``run_mart_agent.py`` + ``orm_duckdb_bind.py`` + ``maf_tools.py``:
  - System messages: NLD + Policy (4-stage SOP) + DuckDB briefing_sections
    (``S2``, ``SBIZ``, ``S4``, ``S5``, skipping ``S3``/``S7``) + ``BIRD_SLIM_MAP``.
  - Tools:
      1. ``intent_preprocess_tool`` (lightweight query-hygiene lock; zero schema leakage)
      2. ``search_table_schema`` (frozen ``app`` 5:2:1 Disjoint BM25F + negation strip)
      3. ``get_table_schema`` (frozen ``app`` per-table S3 compact DDL + sample values)
      4. ``get_full_schema_ddl`` (frozen ``app`` missing-table S3 fallback)
      5. ``resolve_join_closure`` (frozen ``app`` Directed Weighted MultiDiGraph Steiner closure)
      6. ``query_database_tool`` (frozen ``TABLE_GATE`` + ``JOIN_GATE`` + closure ON gate +
         read-only SQLite execution & self-healing feedback)
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import duckdb

from app.services.orm_schema.table_gate import (
    check_join_gate,
    check_table_gate,
    extract_join_physical_tables,
    extract_physical_tables,
    load_catalog_table_names,
)
from benchmarks.bird_mart_aug.prepare_bird_orm import filter_query_tokens, schema_idents
from benchmarks.bird_mart_aug.real_bird_batch1 import execute_sqlite

# Keywords that CANNOT be a table alias right after ``FROM <table> <alias>``
_ALIAS_STOPWORDS = frozenset(
    {
        "where",
        "group",
        "order",
        "limit",
        "inner",
        "left",
        "right",
        "full",
        "cross",
        "natural",
        "outer",
        "join",
        "on",
        "using",
        "union",
        "intersect",
        "except",
        "having",
        "set",
        "window",
        "qualify",
        "as",
    }
)
_COMMENT_RE = re.compile(r"/\*.*?\*/|--[^\n]*", re.DOTALL)
_STRING_RE = re.compile(r"'(?:''|[^'])*'")
_IDENT_PAT = r'(?:`[^`]+`|"[^"]+"|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_]*)'
_CTE_RE = re.compile(
    rf"(?:(?:\bWITH(?:\s+RECURSIVE)?\b|,)\s*)({_IDENT_PAT})\s+AS\s*\(",
    re.IGNORECASE,
)
_ALIAS_BLOCK_RE = (
    r"(?:WHERE|GROUP|ORDER|LIMIT|INNER|LEFT|RIGHT|FULL|CROSS|NATURAL|OUTER|"
    r"JOIN|ON|USING|UNION|INTERSECT|EXCEPT|HAVING|SET|WINDOW|QUALIFY|AS)"
)
_FROM_JOIN_ALIAS_RE = re.compile(
    rf"\b(?:FROM|JOIN)\s+({_IDENT_PAT})(?:\s+AS\s+({_IDENT_PAT})|\s+(?!\b{_ALIAS_BLOCK_RE}\b)({_IDENT_PAT}))?",
    re.IGNORECASE,
)
_ON_CLAUSE_RE = re.compile(
    r"(?is)\bON\b(.*?)(?=\b(?:INNER|LEFT|RIGHT|FULL|CROSS|NATURAL|JOIN|WHERE|GROUP|ORDER|LIMIT|UNION|INTERSECT|EXCEPT|HAVING|WINDOW)\b|\)|;|$)"
)
_EQ_PAIR_RE = re.compile(
    rf"({_IDENT_PAT})\s*\.\s*({_IDENT_PAT})\s*=\s*({_IDENT_PAT})\s*\.\s*({_IDENT_PAT})"
)

SKIP_BIRD_BRIEFING = frozenset({"S1", "S3", "S6", "S7", "PDMAP", "YPMAP", "YP_MAP", "MAP"})

BIRD_NLD_SYSTEM_PROMPT = """\
# 【NLD · Role & Operating Discipline】
You are an Analytical Text-to-SQL Coordinator operating on the SteinerMart deterministic schema-and-closure stack.
Your responsibility is to answer read-only analytical questions accurately by following the active policy and returning one verified SQLite `SELECT` statement.

★★★ Response Discipline (Strictly Enforced):
  - Keep intermediate reasoning concise and objective; invoke tools directly rather than guessing schema details.
  - Never fabricate table names, column names, coded filter values, or JOIN keys from memory.
  - Read-only boundary: execute only `SELECT` / `WITH ... SELECT` queries via `query_database_tool`.
  - Follow `bird_sql_analysis` in 【Active Policy】 step by step: lock intent -> discover schema & inspect table DDL -> resolve JOIN closure -> execute & self-heal -> output final ```sql ... ``` block.
"""

BIRD_SLIM_MAP = """\
# 【S7 · Table Space & Relationship SOP】
You are in deterministic SQL authoring mode. Strictly obey these three structural rules:

## Mandatory Structural SOP
1. **Table Legality**: Every physical table in `FROM` / `JOIN` MUST come from `search_table_schema` or `get_table_schema` in the current turn. Never write table names from memory.
2. **JOIN Topology Constraint**:
   - Whenever SQL joins two or more physical tables (excluding joins strictly between CTEs), you MUST call `resolve_join_closure(seeds=T)` first.
   - Every cross-table `ON` equality MUST match a returned `on_sql` (with table aliases substituted consistently).
   - `status="unique"`: use `edges`; `status="ambiguous"`: select ONE semantically matching candidate from `candidates`; `status="failed"`: do NOT invent arbitrary JOINs—re-check tables via `search_table_schema` / `get_table_schema`.
3. **Table Role & Grain Alignment**:
   - Base entity (`dim`) and transaction/event (`fact`) tables hold exact row-level attributes, dates, and complete relationships, whereas `summary` tables hold pre-aggregated rollups.
   - Verify column semantics and scope notes via `get_table_schema`, and follow `resolve_join_closure` when connecting multiple tables.
"""

BIRD_CHECK_POLICY: dict[str, Any] = {
    "policy_id": "bird_sql_analysis",
    "policy_name": "Deterministic Four-Stage Analytical Text-to-SQL",
    "precondition": "User provides an analytical natural-language question over the target SQLite database.",
    "instruction": (
        "At the start of the question, call `intent_preprocess_tool` first to lock the analytical intent. "
        "Once `intent_preprocess_tool` returns 【INTENT LOCKED】, execute `draft_and_query_02` strictly in order "
        "(Stage 1 -> Stage 2 -> Stage 3 -> Stage 4)."
    ),
    "steps": [
        {
            "step_id": "draft_and_query_02",
            "action": (
                "Execute the **Four-Stage Schema & Execution Pipeline** in order; never skip Schema Discovery to call `query_database_tool` directly.\n\n"
                "**Stage 1 · Schema Discovery (`search_table_schema` + `get_table_schema`)**\n"
                "- Mandatory first step: call `search_table_schema(query=<concise domain keywords>)` at least once to locate candidate tables `T`. Pass clean domain nouns/concepts, NOT the entire raw sentence.\n"
                "- Mandatory DDL & value check: once candidate tables `T` are identified, call `get_table_schema(tables=<comma-separated table names>)` to inspect exact column names, types, PK/FK keys, official column descriptions, and sample categorical/date values (`S3` compact DDL). If an FK points to another needed parent/child table, include it in `get_table_schema` as well.\n\n"
                "**Stage 2 · JOIN Path Resolution (`resolve_join_closure`)**\n"
                "- Single physical table (or `UNION ALL` / scalar subquery without physical `JOIN`): skip Stage 2 and proceed to Stage 3.\n"
                "- Physical `JOIN` across 2+ tables: MUST call `resolve_join_closure(seeds=T)` with the exact physical table names `T` you will join.\n"
                "- Copy `on_sql` faithfully (substituting aliases consistently). Respect `fanout_warning` (pre-aggregate `1:N` detail tables in CTEs when warned) and `join_type` (`LEFT JOIN` when preserving zero-match parent entities).\n\n"
                "**Stage 3 · Pre-Gated Execution & Self-Healing (`query_database_tool`)**\n"
                "- Call `query_database_tool(sql=<candidate SQLite SELECT>)` to verify `TABLE_GATE`, `JOIN_GATE`, and live SQLite execution.\n"
                "- Self-Healing Matrix on failure or anomalous output:\n"
                "  * `TABLE_GATE` / `JOIN_GATE` / `ON_GATE` rejection -> fix table names, call `resolve_join_closure`, and align `ON` with `on_sql`.\n"
                "  * `no such column` / SQLite syntax error -> call `get_table_schema` on the table, check quoting (e.g. `\"order\"`), and re-run `query_database_tool`.\n"
                "  * `no such table` -> call `get_full_schema_ddl` to inspect all table names.\n"
                "  * Unexpected `0` rows, `NULL` single row (e.g., forgot `WHERE col IS NOT NULL` before `ORDER BY col ASC LIMIT 1`), integer-division `0` (forgot `CAST(... AS REAL)`), or extra unrequested `SELECT` columns -> refine the SQL and re-verify with `query_database_tool`.\n\n"
                "**Stage 4 · Final SQL Delivery**\n"
                "- As soon as `query_database_tool` succeeds (`ok=true`) and the projected columns match ONLY what the question asks, stop calling tools and output ONLY the final SQLite query inside a ```sql ... ``` code block."
            ),
        }
    ],
}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "intent_preprocess_tool",
            "description": (
                "Lock analytical intent for the current question before schema discovery. "
                "Call this tool first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "Optional brief note on target entity and output columns.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_table_schema",
            "description": (
                "Map domain keywords/concepts to physical database tables and columns (5:2:1 BM25F). "
                "Pass concise domain keywords (2-6 words), not the full question sentence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise domain/entity/metric keywords.",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["all", "table", "column"],
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_table_schema",
            "description": (
                "Return exact per-table compact S3 DDL (all columns, types, PK/FK targets, "
                "official column descriptions, and sample DB values) for known table names."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tables": {
                        "type": "string",
                        "description": "Comma-separated exact physical table names (e.g. 'account, district, loan').",
                    }
                },
                "required": ["tables"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resolve_join_closure",
            "description": (
                "Compute optimal directed Steiner JOIN paths and exact `on_sql` clauses "
                "for physical seed tables discovered in Stage 1."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seeds": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Physical table names to connect (must be >= 2 tables).",
                    }
                },
                "required": ["seeds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database_tool",
            "description": (
                "Validate SQL against TABLE_GATE, JOIN_GATE, and closure ON contract, then execute "
                "read-only against SQLite and return row count, column names, and a compact preview."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Complete read-only SQLite SELECT / WITH ... SELECT statement.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_full_schema_ddl",
            "description": (
                "Fallback only when `query_database_tool` or `get_table_schema` reports a missing/unknown table: "
                "returns full compact S3 DDL for the database."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _unquote_ident(tok: str) -> str:
    s = (tok or "").strip()
    if len(s) >= 2 and ((s[0] == s[-1] and s[0] in "\"`") or (s[0] == "[" and s[-1] == "]")):
        return s[1:-1]
    return s


def _strip_sql_literals(sql: str) -> str:
    return _STRING_RE.sub("''", _COMMENT_RE.sub(" ", sql or ""))


def _cte_names(sql: str) -> set[str]:
    cleaned = _strip_sql_literals(sql)
    return {_unquote_ident(m.group(1)).lower() for m in _CTE_RE.finditer(cleaned)}


def _alias_map(sql: str) -> dict[str, str]:
    """Map lowercase table/alias -> physical table name (properly preserves `\"order\"`, `Match`, etc.)."""
    cleaned = _strip_sql_literals(sql)
    ctes = _cte_names(sql)
    mapping: dict[str, str] = {}
    for match in _FROM_JOIN_ALIAS_RE.finditer(cleaned):
        rest = cleaned[match.end(1) :].lstrip()
        if rest.startswith("("):
            continue
        raw_t = _unquote_ident(match.group(1))
        if not raw_t or raw_t.lower() in ctes:
            continue
        # Only skip unquoted pure syntax noise if regex ever matched SELECT/WHERE
        if raw_t.lower() in {"select", "where"} and match.group(1)[0] not in "\"`[":
            continue
        mapping[raw_t.lower()] = raw_t
        raw_alias = match.group(2) or match.group(3) or ""
        alias = _unquote_ident(raw_alias)
        if alias and alias.lower() not in _ALIAS_STOPWORDS and alias.lower() not in ctes:
            mapping[alias.lower()] = raw_t
    return mapping


def _sql_tables(sql: str) -> list[str]:
    return extract_physical_tables(sql)


def _cross_table_on_pairs(sql: str) -> tuple[bool, list[frozenset[tuple[str, str]]]]:
    """Extract cross-physical-table equality pairs inside `ON` clauses.

    Returns ``(ok_syntax, pairs)``. Equalities involving CTE aliases, subquery
    aliases, or self-joins on the same physical table are skipped rather than
    falsely rejected.
    """
    cleaned = _strip_sql_literals(sql)
    joined_phys = extract_join_physical_tables(sql)
    if not joined_phys:
        return True, []

    mapping = _alias_map(sql)
    pairs: list[frozenset[tuple[str, str]]] = []
    for on_m in _ON_CLAUSE_RE.finditer(cleaned):
        body = on_m.group(1)
        eqs = list(_EQ_PAIR_RE.finditer(body))
        if not eqs:
            continue
        for eq in eqs:
            la = _unquote_ident(eq.group(1)).lower()
            lc = _unquote_ident(eq.group(2)).lower()
            ra = _unquote_ident(eq.group(3)).lower()
            rc = _unquote_ident(eq.group(4)).lower()
            lt = mapping.get(la)
            rt = mapping.get(ra)
            # If either side is a CTE or subquery alias, skip direct physical pair check
            if lt is None or rt is None:
                continue
            # Self-join on the same physical table is valid without cross-table edge
            if lt.lower() == rt.lower():
                continue
            pairs.append(frozenset({(lt.lower(), lc), (rt.lower(), rc)}))
    return True, pairs


def _closure_contract(
    resp: dict[str, Any] | None,
    catalog: dict[str, Any] | None = None,
) -> tuple[set[str], set[frozenset[tuple[str, str]]]]:
    if not resp:
        return set(), set()
    tables: set[str] = {str(name) for name in (resp.get("tables") or []) if name}
    ons: set[frozenset[tuple[str, str]]] = set()

    def take(edges: list[dict[str, Any]]) -> None:
        for edge in edges:
            lt = str(edge.get("left_table") or "")
            rt = str(edge.get("right_table") or "")
            if lt:
                tables.add(lt)
            if rt:
                tables.add(rt)
            on_sql = str(edge.get("on_sql") or "")
            for eq in _EQ_PAIR_RE.finditer(on_sql):
                t1 = _unquote_ident(eq.group(1)).lower()
                c1 = _unquote_ident(eq.group(2)).lower()
                t2 = _unquote_ident(eq.group(3)).lower()
                c2 = _unquote_ident(eq.group(4)).lower()
                ons.add(frozenset({(t1, c1), (t2, c2)}))

    take(list(resp.get("edges") or []))
    for cand in resp.get("candidates") or []:
        if isinstance(cand, dict):
            for name in cand.get("tables") or []:
                if name:
                    tables.add(str(name))
            take(list(cand.get("edges") or []))

    # Also allow parallel base FKs in catalog between tables already in the closure
    # (e.g., Match.home_team_api_id vs Match.away_team_api_id when >=3 seeds ran KMB).
    if catalog and tables:
        folded = {t.lower() for t in tables}
        for rel in catalog.get("relationships") or []:
            if rel.get("wormhole"):
                continue
            ft = str(rel.get("from_table") or "").lower()
            tt = str(rel.get("to_table") or "").lower()
            if ft in folded and tt in folded:
                for pair in rel.get("on") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        ons.add(frozenset({(ft, str(pair[0]).lower()), (tt, str(pair[1]).lower())}))
    return tables, ons


def _are_disconnected_in_base_catalog(
    joined_tables: list[str],
    catalog: dict[str, Any] | None,
) -> bool:
    """True only when non-wormhole base relationships have NO path connecting `joined_tables`."""
    if not catalog or len(joined_tables) <= 1:
        return False
    targets = {t.lower() for t in joined_tables if t}
    if any(t.startswith("metric_") for t in targets):
        return False
    adj: dict[str, set[str]] = {t: set() for t in targets}
    for rel in catalog.get("relationships") or []:
        if rel.get("wormhole"):
            continue
        ft = str(rel.get("from_table") or "").lower()
        tt = str(rel.get("to_table") or "").lower()
        if not ft or not tt or ft.startswith("metric_") or tt.startswith("metric_"):
            continue
        adj.setdefault(ft, set()).add(tt)
        adj.setdefault(tt, set()).add(ft)
    start = next(iter(targets))
    seen: set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj.get(cur, set()) - seen)
    return not (targets <= seen)


def check_sql_gate(
    sql: str,
    *,
    hit_tables: set[str],
    closure: dict[str, Any] | None,
    legal_tables: set[str] | None = None,
    catalog: dict[str, Any] | None = None,
    closure_seeds: list[str] | None = None,
) -> tuple[bool, str]:
    """Verify SQL stays inside legal/discovered tables and resolved closure JOINs."""
    if not (sql or "").strip():
        return False, "empty SQL"
    if not re.match(r"(?is)^\s*(?:with\b|select\b)", (sql or "").strip()):
        return False, "only read-only SELECT / WITH ... SELECT statements are permitted"

    if legal_tables:
        t_rej = check_table_gate(sql, legal_tables)
        if t_rej is not None:
            return False, str(t_rej.get("detail") or "unknown table")

    tables = _sql_tables(sql)
    if not tables:
        return False, "no physical table in FROM or JOIN"

    folded_hits = {name.lower(): name for name in hit_tables}
    missing = [name for name in tables if name.lower() not in folded_hits]
    if missing:
        return (
            False,
            "tables not discovered via search_table_schema / get_table_schema: "
            + ", ".join(missing),
        )

    joined_phys = extract_join_physical_tables(sql)
    if not joined_phys:
        return True, ""

    # Self-join on a single physical table (e.g., FROM disp d1 JOIN disp d2 ...) needs no multi-table closure
    unique_phys = {t.lower() for t in tables}
    if len(unique_phys) <= 1:
        return True, ""

    rjc_ok = bool(closure and closure.get("status") != "failed")
    if (
        not rjc_ok
        and closure is not None
        and closure.get("status") == "failed"
        and _are_disconnected_in_base_catalog(joined_phys, catalog)
    ):
        seeded_low = {s.lower() for s in (closure_seeds or [])}
        if {t.lower() for t in joined_phys} <= seeded_low:
            return True, ""

    j_rej = check_join_gate(sql, rjc_called=rjc_ok)
    if j_rej is not None:
        return False, "JOIN requires a successful resolve_join_closure"

    allowed, ons = _closure_contract(closure, catalog=catalog)
    folded_allowed = {name.lower() for name in allowed}
    # Check joined physical tables (tables used only inside standalone scalar subqueries in WHERE/SELECT may differ,
    # so check tables participating in JOINs or main FROM+JOINs).
    outside = [name for name in joined_phys if name.lower() not in folded_allowed]
    if outside:
        return False, "tables outside the closure: " + ", ".join(outside)

    ok_on, pairs = _cross_table_on_pairs(sql)
    if not ok_on:
        return False, "JOIN ON does not match a returned on_sql"
    # If SQL wrote a physical JOIN without any ON equality (e.g., raw comma/USING when ON was required)
    if not pairs and re.search(r"(?i)\bjoin\b", _strip_sql_literals(sql)):
        # Allow if the JOIN is against a CTE/subquery (where lt or rt was None)
        cleaned = _strip_sql_literals(sql)
        mapping = _alias_map(sql)
        has_phys_to_phys_on = False
        has_any_on = bool(_ON_CLAUSE_RE.search(cleaned))
        if not has_any_on and not re.search(r"(?i)\bcross\s+join\b", cleaned):
            return False, "JOIN ON does not match a returned on_sql"
        for on_m in _ON_CLAUSE_RE.finditer(cleaned):
            body = on_m.group(1)
            if not list(_EQ_PAIR_RE.finditer(body)):
                # Non-equality ON between physical tables is rejected
                for tok_m in re.finditer(rf"({_IDENT_PAT})\s*\.", body):
                    if _unquote_ident(tok_m.group(1)).lower() in mapping:
                        has_phys_to_phys_on = True
        if has_phys_to_phys_on:
            return False, "JOIN ON does not match a returned on_sql"

    for pair in pairs:
        if pair not in ons:
            rendered = " = ".join(f"{t}.{c}" for t, c in sorted(pair))
            return False, f"JOIN ON ({rendered}) does not match a returned on_sql"
    return True, ""


def build_bird_system_messages(orm_duck: Path) -> list[dict[str, Any]]:
    """Assemble the 7-part SteinerMart system prompt suite from compiled DuckDB."""
    p = BIRD_CHECK_POLICY
    policy_block = (
        f"【Active Policy】policy_id={p['policy_id']} / {p['policy_name']}\n"
        f"precondition: {p['precondition']}\n\n"
        f"{p['instruction']}\n\n"
        + "\n".join(f"- {s['step_id']}: {s['action']}" for s in p["steps"])
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": BIRD_NLD_SYSTEM_PROMPT},
        {"role": "system", "content": policy_block},
    ]
    con = duckdb.connect(str(orm_duck), read_only=True)
    try:
        rows = con.execute(
            "SELECT seq, section_key, content FROM briefing_sections ORDER BY seq ASC"
        ).fetchall()
    finally:
        con.close()
    for _seq, key, content in rows:
        if str(key or "").strip().upper() in SKIP_BIRD_BRIEFING:
            continue
        text = str(content or "").strip()
        if text:
            msgs.append({"role": "system", "content": text})
    msgs.append({"role": "system", "content": BIRD_SLIM_MAP})
    return msgs


def _resolve_name(name: str, known: set[str]) -> str | None:
    if name in known:
        return name
    hits = [item for item in known if item.lower() == name.lower()]
    if len(hits) == 1:
        return hits[0]
    return None


def _format_sqlite_feedback(
    sql: str,
    rows: list[list[Any]],
    cols: list[str],
) -> str:
    n = len(rows)
    lines = [
        "【query_database_tool Execution Feedback】",
        "- Status: ok (passed TABLE_GATE, JOIN_GATE, and SQLite execution)",
        f"- Row count: {n}",
        f"- Columns ({len(cols)}): {', '.join(cols) if cols else '(none)'}",
    ]
    if n == 0:
        lines.append(
            "- Diagnostic: Result set is empty (0 rows). Verify whether your string filter literals, "
            "date format, or JOIN keys match actual database values in `get_table_schema` before concluding."
        )
    else:
        preview = rows[:5]
        lines.append(f"- Sample rows (showing {len(preview)} of {n}): {json.dumps(preview, ensure_ascii=False)}")
        if n == 1 and all(v is None for v in rows[0]):
            lines.append(
                "- Diagnostic: Single row is all `NULL`! Check if `WHERE col IS NOT NULL` is needed "
                "(e.g., before `ORDER BY col ASC LIMIT 1` or inside aggregates)."
            )
    lines.append(
        "- Next step: If columns and semantics strictly match ONLY what the question asks, "
        "output the final ```sql ... ``` block now."
    )
    return "\n".join(lines)


def _execute_sqlite_with_cols(sqlite_path: Path, sql: str, timeout_s: float = 20.0) -> tuple[list[str], list[list[Any]]]:
    import sqlite3
    import time
    from benchmarks.bird_mart_aug.real_bird_batch1 import _cell

    con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    con.set_progress_handler(_expired, 10000)
    try:
        cur = con.execute(sql)
        cols = [str(d[0]) for d in (cur.description or [])]
        raw_rows = cur.fetchall()
    finally:
        con.set_progress_handler(None, 0)
        con.close()
    norm: list[list[Any]] = []
    for row in raw_rows[:101]:
        item = []
        for v in row:
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace")
            item.append(_cell(v))
        norm.append(item)
    return cols, norm


def _load_l3_value_entries(orm_duck: Path) -> list[tuple[str, str, str]]:
    """Load `(surface, table, column)` L3 database value literals from `intent_lexicon`."""
    con = duckdb.connect(str(orm_duck), read_only=True)
    try:
        rows = con.execute(
            "SELECT surface, binds_json FROM intent_lexicon WHERE layer = 'L3' AND tag = 'VALUE'"
        ).fetchall()
    except Exception:
        rows = []
    finally:
        con.close()
    out: list[tuple[str, str, str]] = []
    for surf, bjson in rows:
        s = str(surf or "").strip()
        if len(s) < 3:
            continue
        try:
            binds = json.loads(bjson or "{}")
        except Exception:
            binds = {}
        t = str(binds.get("table") or "")
        c = str(binds.get("column") or "")
        if t and c:
            out.append((s, t, c))
    out.sort(key=lambda item: (-len(item[0]), item[0].lower(), item[1], item[2]))
    return out


def _synthesize_preprocess_hints(
    question: str,
    value_entries: list[tuple[str, str, str]],
    schema_ident_set: set[str],
) -> tuple[list[str], list[str]]:
    """Symmetric SteinerMart L3 instance value grounding + general SQLite micro-skills."""
    q = question or ""
    q_low = q.lower()

    matched_literals: list[str] = []
    seen_tc_val: set[tuple[str, str, str]] = set()
    for val, tname, cname in value_entries:
        v_low = val.lower()
        if len(v_low) < 3:
            continue
        # Skip generic single words that collide with schema names or common words
        if " " not in v_low and (v_low in schema_ident_set or len(v_low) < 4):
            if f"'{v_low}'" not in q_low and f'"{v_low}"' not in q_low:
                continue
        pat = rf"(?<![A-Za-z0-9]){re.escape(v_low)}(?![A-Za-z0-9])"
        if re.search(pat, q_low):
            sig = (val, tname, cname)
            if sig not in seen_tc_val:
                seen_tc_val.add(sig)
                matched_literals.append(f"{val!r} ({tname}.{cname})")
            if len(matched_literals) >= 6:
                break

    skills: list[str] = []
    if re.search(r"\b(?:percentage|percent)\b|%", q_low):
        skills.append(
            "Percentage scale (0-100): use `CAST(SUM(CASE WHEN <cond> THEN 1 ELSE 0 END) AS REAL) * 100.0 / COUNT(*)` (multiply by 100.0, avoid integer division)."
        )
    elif re.search(r"\b(?:ratio|rate|proportion|average|avg)\b", q_low):
        skills.append(
            "Floating-point division: use `CAST(<num> AS REAL) / NULLIF(<den>, 0)` (do NOT multiply by 100 unless percentage is asked)."
        )
    if re.search(r"\b(?:oldest|elder|eldest|earliest|first)\b", q_low):
        skills.append(
            "Oldest / earliest date = smallest date value (`ORDER BY date_col ASC` or `MIN(date_col)` with `WHERE date_col IS NOT NULL`)."
        )
    if re.search(r"\b(?:youngest|newest|latest|most\s+recent)\b", q_low):
        skills.append(
            "Youngest / latest date = largest date value (`ORDER BY date_col DESC` or `MAX(date_col)`)."
        )
    if re.search(r"\b(?:fastest|quickest|best\s+lap|shortest\s+time)\b", q_low):
        skills.append(
            "Fastest / best lap or race time = smallest non-null, non-empty duration/time (`WHERE col IS NOT NULL AND col != '' ORDER BY col ASC`)."
        )
    if re.search(r"\b(?:highest|lowest|most|least|maximum|minimum|top|tallest|shortest|largest|smallest)\b", q_low):
        skills.append(
            "Extrema & TEXT-typed numbers: check column SQLite type in `get_table_schema`; if numeric values are stored in a `TEXT` column, wrap with `CAST(col AS REAL)` in `ORDER BY` / comparisons, and add `WHERE col IS NOT NULL` before `ASC` sorting."
        )
    skills.append(
        "Projection discipline: `SELECT` ONLY the exact column(s) requested in the question, without appending unrequested sort or count columns."
    )
    return matched_literals, skills


def _tool_payload(name: str, arguments: str, state: dict[str, Any]) -> str:
    from app.services.orm_schema.get_full_schema_ddl import get_full_schema_ddl
    from app.services.orm_schema.get_table_schema import get_table_schema
    from app.services.orm_schema.resolve_join_closure import resolve_join_closure
    from app.services.orm_schema.search_table_schema import search_table_schema
    from tests.orm_code_graph.tools.query_duckdb import normalize_sql

    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            args = {}
    except json.JSONDecodeError:
        return json.dumps({"ok": False, "error": "arguments must be a JSON object"}, ensure_ascii=False)

    if name == "intent_preprocess_tool":
        kw = filter_query_tokens(state["question"], state["idents"])
        matched_vals, micro_skills = _synthesize_preprocess_hints(
            state["question"], state["value_entries"], state["idents"]
        )
        fb_lines = [
            "【INTENT LOCKED】Analytical question confirmed. Proceed through Stage 1 (`search_table_schema` -> `get_table_schema`), Stage 2 (`resolve_join_closure` for 2+ joined tables), and Stage 3 (`query_database_tool`)."
        ]
        if matched_vals:
            fb_lines.append(
                "- Exact DB value literals matched in question (use exact case in WHERE): "
                + "; ".join(matched_vals)
            )
        for sk in micro_skills:
            fb_lines.append(f"- Skill hint: {sk}")
        payload = {
            "ok": True,
            "intent_clear": True,
            "rule_id": "BIRD_INTENT_LOCKED",
            "query_terms": kw,
            "matched_db_values": matched_vals,
            "feedback": "\n".join(fb_lines),
        }
        state["tool_names"].append(name)
        return json.dumps(payload, ensure_ascii=False)

    if name == "search_table_schema":
        if state["searches"] >= 6:
            return json.dumps(
                {
                    "ok": False,
                    "error": "search limit reached; call get_table_schema on discovered tables or get_full_schema_ddl",
                    "discovered_tables": sorted(state["hit_tables"]),
                },
                ensure_ascii=False,
            )
        raw = str(args.get("query") or "")
        state["search_queries"].append(raw)
        cleaned = filter_query_tokens(raw, state["idents"])
        kind = str(args.get("kind") or "all").strip().lower()
        if kind not in {"all", "table", "column"}:
            kind = "all"
        resp = dict(search_table_schema(cleaned or raw, db_path=state["orm_duck"], kind=kind))
        resp.pop("term_notices", None)
        state["searches"] += 1
        state["tool_names"].append(name)
        hits_list = list(resp.get("hits") or [])
        if hits_list:
            top1_tbl = str(hits_list[0].get("table") or "").strip()
            if top1_tbl:
                state["search_top1_tables"].append(top1_tbl)
        for hit in hits_list:
            table = str(hit.get("table") or "").strip()
            if table:
                state["hit_tables"].add(table)
        return json.dumps(resp, ensure_ascii=False, default=str)

    if name == "get_table_schema":
        raw_tables = args.get("tables") or ""
        resp = dict(get_table_schema(raw_tables, db_path=state["orm_duck"]))
        state["tool_names"].append(name)
        for t in resp.get("by_table") or {}:
            resolved = _resolve_name(str(t), state["legal_tables"])
            if resolved:
                state["hit_tables"].add(resolved)
        return json.dumps(resp, ensure_ascii=False, default=str)

    if name == "get_full_schema_ddl":
        resp = dict(get_full_schema_ddl(db_path=state["orm_duck"]))
        state["tool_names"].append(name)
        if resp.get("ok"):
            state["hit_tables"].update(state["legal_tables"])
        return json.dumps(resp, ensure_ascii=False, default=str)

    if name == "resolve_join_closure":
        if not state["hit_tables"]:
            return json.dumps(
                {"ok": False, "error": "call search_table_schema / get_table_schema first"},
                ensure_ascii=False,
            )
        raw_seeds = args.get("seeds") or []
        if isinstance(raw_seeds, str):
            raw_seeds = [
                part.strip()
                for part in raw_seeds.replace("[", "").replace("]", "").replace('"', "").split(",")
                if part.strip()
            ]
        unknown: list[str] = []
        seeds: list[str] = []
        for item in raw_seeds:
            resolved = _resolve_name(str(item), state["legal_tables"])
            if resolved is None:
                unknown.append(str(item))
            else:
                state["hit_tables"].add(resolved)
                if resolved not in seeds:
                    seeds.append(resolved)
        if unknown:
            state["seed_rejects"] += 1
            return json.dumps(
                {
                    "ok": False,
                    "error": "unknown table(s) in seeds",
                    "unknown": unknown,
                    "legal_tables": sorted(state["legal_tables"]),
                },
                ensure_ascii=False,
            )
        for s in seeds:
            if s not in state["closure_seeds"]:
                state["closure_seeds"].append(s)
        resp = dict(resolve_join_closure(seeds, catalog=state["catalog"], prefer_role_tag=""))
        edges = list(resp.get("edges") or [])
        if edges:
            resp["alias_notice"] = (
                "Note: `on_sql` uses physical table names. If you alias tables in FROM/JOIN "
                "(e.g., `FROM table_a AS a JOIN table_b AS b`), substitute the corresponding aliases "
                "in `ON` (`ON a.id = b.a_id`)."
            )
            pair_counts: dict[frozenset[str], int] = {}
            for e in edges:
                pk = frozenset({str(e.get("left_table") or ""), str(e.get("right_table") or "")})
                pair_counts[pk] = pair_counts.get(pk, 0) + 1
            if any(cnt > 1 for cnt in pair_counts.values()):
                resp["parallel_fk_notice"] = (
                    "Multiple parallel foreign keys exist between the same two tables. "
                    "Choose ONLY the single FK column matching the question's semantic role "
                    "(or join the dimension table twice with two aliases if both roles are needed); "
                    "do NOT `AND` conflicting role FKs onto a single alias!"
                )
        # Merge into cumulative closure contract so subsequent multi-hop refinements retain legal edges
        prev = state.get("closure")
        if prev and prev.get("status") != "failed" and resp.get("status") != "failed":
            merged_edges = list(prev.get("edges") or []) + edges
            merged_tables = list(dict.fromkeys([*(prev.get("tables") or []), *(resp.get("tables") or [])]))
            merged_cands = list(prev.get("candidates") or []) + list(resp.get("candidates") or [])
            state["closure"] = {
                **resp,
                "tables": merged_tables,
                "edges": merged_edges,
                "candidates": merged_cands,
            }
        else:
            state["closure"] = resp
        state["tool_names"].append(name)
        return json.dumps(resp, ensure_ascii=False, default=str)

    if name == "query_database_tool":
        raw_sql = normalize_sql(str(args.get("sql") or ""))
        state["tool_names"].append(name)
        state["sql_attempts"] += 1
        if raw_sql:
            state["sql_history"].append(raw_sql)
        gate_ok, gate_reason = check_sql_gate(
            raw_sql,
            hit_tables=set(state["hit_tables"]),
            closure=state["closure"],
            legal_tables=state["legal_tables"],
            catalog=state["catalog"],
            closure_seeds=list(state["closure_seeds"]),
        )
        if not gate_ok:
            state["gate_reject_count"] += 1
            payload = {
                "ok": False,
                "stage": "PRE_EXECUTION_GATE",
                "error": gate_reason,
                "feedback": (
                    f"【Pre-Execution Gate Rejected】{gate_reason}. "
                    "Discover missing tables via `search_table_schema` / `get_table_schema`, "
                    "resolve physical JOINs via `resolve_join_closure`, and retry `query_database_tool`."
                ),
            }
            state["last_gate_ok"] = False
            state["last_gate_reason"] = gate_reason
            return json.dumps(payload, ensure_ascii=False)

        if state.get("sqlite_path") is None:
            state["verified_sql"] = raw_sql
            state["last_gate_ok"] = True
            state["last_gate_reason"] = ""
            return json.dumps({"ok": True, "stage": "execute", "sql": raw_sql}, ensure_ascii=False)

        try:
            cols, preview_rows = _execute_sqlite_with_cols(Path(state["sqlite_path"]), raw_sql)
        except Exception as exc:
            state["sqlite_error_count"] += 1
            err_msg = str(exc)
            hint = (
                "Call `get_table_schema` on your target tables to verify exact column names and quoting "
                "(remember to double-quote reserved table names like `\"order\"`)."
            )
            if "no such table" in err_msg.lower():
                hint = "Table does not exist. Call `get_full_schema_ddl` to inspect exact table names."
            payload = {
                "ok": False,
                "stage": "SQLITE_ERROR",
                "error": err_msg,
                "feedback": (
                    f"【SQLite Execution Failed · Please Self-Heal】\n"
                    f"Error: {err_msg}\nSQL: {raw_sql}\nHint: {hint}"
                ),
            }
            return json.dumps(payload, ensure_ascii=False)

        state["verified_sql"] = raw_sql
        state["last_gate_ok"] = True
        state["last_gate_reason"] = ""
        feedback = _format_sqlite_feedback(raw_sql, preview_rows, cols)
        return json.dumps(
            {
                "ok": True,
                "stage": "execute",
                "row_count": len(preview_rows),
                "columns": cols,
                "preview": preview_rows[:5],
                "feedback": feedback,
            },
            ensure_ascii=False,
            default=str,
        )

    return json.dumps({"ok": False, "error": f"unknown tool {name}"}, ensure_ascii=False)


def _write_trace_markdown(
    trace_path: Path,
    item: dict[str, Any],
    messages: list[dict[str, Any]],
    trace_summary: dict[str, Any],
) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# BIRD SteinerMart Trace · `{item.get('qid')}` ({item.get('setting')})",
        "",
        f"- **db_id**: `{item.get('db_id')}`",
        f"- **question**: {item.get('question')}",
        f"- **gold_sql**: `{item.get('gold_sql')}`",
        f"- **generated_sql**: `{trace_summary.get('generated_sql')}`",
        f"- **gate_ok**: `{trace_summary.get('gate_ok')}` ({trace_summary.get('gate_reason')})",
        f"- **n_model_calls**: `{trace_summary.get('n_model_calls')}`",
        "",
        "---",
        "",
    ]
    for idx, m in enumerate(messages):
        role = m.get("role", "?")
        if role == "system" and idx > 1:
            lines.append(f"## [{idx}] role=`system` (briefing block, {len(str(m.get('content') or ''))} chars)")
            lines.append("")
            continue
        lines.append(f"## [{idx}] role=`{role}`")
        lines.append("")
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                lines.append(f"- **tool_call**: `{fn.get('name')}` args=`{fn.get('arguments')}`")
            lines.append("")
        body = str(m.get("content") or "").strip()
        if body:
            lines.append("```text")
            lines.append(body[:1500])
            lines.append("```")
            lines.append("")
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def run_steiner_question(
    client: Any,
    item: dict[str, Any],
    *,
    complete_message: Any,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    """Drive one BIRD question through the 4-stage SteinerMart harness."""
    from app.services.orm_schema.render_schema_catalog import load_s7_yaml_text, load_schema_catalog
    from benchmarks.bird_mart_aug.run_bird_mart_eval import extract_sql

    orm = Path(item["orm_duck"])
    sqlite_str = item.get("sqlite") or item.get("duck") or ""
    sqlite_path = Path(sqlite_str) if sqlite_str and Path(sqlite_str).is_file() else None

    s7_text = await asyncio.to_thread(load_s7_yaml_text, db_path=orm)
    catalog = load_schema_catalog(s7_text)
    legal_tables = load_catalog_table_names(catalog)
    idents = await asyncio.to_thread(schema_idents, orm)
    value_entries = await asyncio.to_thread(_load_l3_value_entries, orm)
    sys_msgs = await asyncio.to_thread(build_bird_system_messages, orm)

    state: dict[str, Any] = {
        "orm_duck": orm,
        "sqlite_path": sqlite_path,
        "question": str(item["question"]),
        "catalog": catalog,
        "legal_tables": legal_tables,
        "idents": idents,
        "value_entries": value_entries,
        "hit_tables": set(),
        "search_queries": [],
        "searches": 0,
        "seed_rejects": 0,
        "sql_attempts": 0,
        "sql_history": [],
        "gate_reject_count": 0,
        "sqlite_error_count": 0,
        "closure_seeds": [],
        "search_top1_tables": [],
        "closure": None,
        "verified_sql": "",
        "last_gate_ok": False,
        "last_gate_reason": "",
        "tool_names": [],
    }

    messages: list[dict[str, Any]] = [
        *sys_msgs,
        {"role": "user", "content": str(item["question"])},
    ]

    prompt_tokens = 0
    completion_tokens = 0
    calls = 0
    nudges = 0
    last_sql = ""
    gate_ok = False
    gate_reason = ""

    while calls < 12:
        resp, err = await complete_message(client, messages, TOOLS)
        calls += 1
        if err:
            out = _trace(state, calls, prompt_tokens, completion_tokens, "", False, err, err)
            if trace_dir is not None:
                _write_trace_markdown(
                    trace_dir / f"{item.get('setting', 'run')}__{str(item.get('qid', 'q')).replace(':', '_')}.md",
                    item,
                    messages,
                    out,
                )
            return out

        usage = getattr(resp, "usage", None)
        if usage is not None:
            prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

        message = resp.choices[0].message
        tool_calls = list(getattr(message, "tool_calls", None) or [])
        content = message.content or ""

        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in tool_calls
                    ],
                }
            )
            for call in tool_calls:
                payload = await asyncio.to_thread(
                    _tool_payload,
                    call.function.name,
                    call.function.arguments or "{}",
                    state,
                )
                messages.append({"role": "tool", "tool_call_id": call.id, "content": payload})
            continue

        messages.append({"role": "assistant", "content": content})
        candidate_sql = extract_sql(content) if content.strip() else ""
        if candidate_sql:
            c_ok, c_reason = check_sql_gate(
                candidate_sql,
                hit_tables=set(state["hit_tables"]),
                closure=state["closure"],
                legal_tables=legal_tables,
                catalog=catalog,
                closure_seeds=list(state["closure_seeds"]),
            )
            # If the model wrote SQL in text without running query_database_tool yet, nudge once to verify
            if (not c_ok or state["sql_attempts"] == 0) and nudges < 2:
                nudges += 1
                nudge_msg = (
                    f"Your SQL has not passed `query_database_tool` yet ({c_reason or 'not executed'}). "
                    "Please follow the pipeline (`search_table_schema` -> `get_table_schema` -> "
                    "`resolve_join_closure` -> `query_database_tool`) before returning the final ```sql block."
                )
                messages.append({"role": "user", "content": nudge_msg})
                continue
            if c_ok:
                last_sql = candidate_sql
                gate_ok = True
                gate_reason = ""
                break
            if state["verified_sql"]:
                last_sql = state["verified_sql"]
                gate_ok = True
                gate_reason = ""
                break
            last_sql = candidate_sql
            gate_ok = False
            gate_reason = c_reason
            break

        # No SQL in assistant text: use already verified SQL if available, else nudge once
        if state["verified_sql"]:
            last_sql = state["verified_sql"]
            gate_ok = True
            gate_reason = ""
            break
        if nudges < 2:
            nudges += 1
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Please continue the tool pipeline (`search_table_schema` -> `get_table_schema` -> "
                        "`resolve_join_closure` -> `query_database_tool`) and return the final ```sql SELECT."
                    ),
                }
            )
            continue
        break

    if not last_sql and state["verified_sql"]:
        last_sql = state["verified_sql"]
        gate_ok = True
        gate_reason = ""

    err = "" if last_sql else "empty_sql"
    out = _trace(state, calls, prompt_tokens, completion_tokens, last_sql, gate_ok, gate_reason, err)
    if trace_dir is not None:
        _write_trace_markdown(
            trace_dir / f"{item.get('setting', 'run')}__{str(item.get('qid', 'q')).replace(':', '_')}.md",
            item,
            messages,
            out,
        )
    return out


def _trace(
    state: dict[str, Any],
    calls: int,
    prompt_tokens: int,
    completion_tokens: int,
    sql: str,
    gate_ok: bool,
    gate_reason: str,
    err: str,
) -> dict[str, Any]:
    closure = state.get("closure") or {}
    raw_hist = list(state.get("sql_history") or [])
    if sql and (not raw_hist or " ".join(raw_hist[-1].split()) != " ".join(sql.split())):
        raw_hist.append(sql)
    versions: list[str] = []
    for cand in raw_hist:
        norm = " ".join(str(cand).split())
        if norm and (not versions or versions[-1] != norm):
            versions.append(norm)
    sql_versions = len(versions)
    sql_rewrites = max(0, sql_versions - 1)
    return {
        "generated_sql": sql,
        "error": err,
        "gate_ok": gate_ok,
        "gate_reason": gate_reason,
        "gate_reject_count": int(state.get("gate_reject_count") or 0),
        "sqlite_error_count": int(state.get("sqlite_error_count") or 0),
        "closure_status": closure.get("status") or "",
        "closure_seeds": list(state.get("closure_seeds") or []),
        "closure_tables": list(closure.get("tables") or []),
        "fanout_detected": bool(closure.get("fanout_warning")),
        "search_queries": list(state.get("search_queries") or []),
        "search_top1_tables": list(state.get("search_top1_tables") or []),
        "hit_tables": sorted(state.get("hit_tables") or []),
        "called_tools": list(state.get("tool_names") or []),
        "sql_attempts": max(int(state.get("sql_attempts") or 0), len(raw_hist)),
        "sql_versions": sql_versions,
        "sql_rewrites": sql_rewrites,
        "sql_history": versions,
        "n_model_calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
