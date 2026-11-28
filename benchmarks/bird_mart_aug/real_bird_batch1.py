"""Batch 1 real-BIRD snapshots, mart injection, and frozen shortcut question ids.

No LLM calls. The three databases and the injection rule are fixed here, before any
model output exists. Question ids are derived from gold SQL and the injected graph.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import shutil
import sqlite3
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

BATCH1_DB_IDS: tuple[str, ...] = (
    "financial",
    "formula_1",
    "european_football_2",
)
FREEZE_SEED = 0
MAX_BRIDGES_PER_FACT = 3
NEGATIVE_NOTE = "Reward points; do NOT use as the source-fact row count"
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TABLE_REF = re.compile(
    r"""(?ix)\b(?:from|join)\s+(?:[A-Za-z_][\w]*\.)?["'`]?([A-Za-z_][\w]*)["'`]?"""
)
_CTE_NAME = re.compile(
    r"""(?ix)(?:\bwith|,)\s+["'`]?([A-Za-z_][\w]*)["'`]?\s+as\s*\("""
)


def find_sqlite(root: Path, db_id: str) -> Path:
    candidates = [
        root / db_id / f"{db_id}.sqlite",
        root / "dev_databases" / db_id / f"{db_id}.sqlite",
        root / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.is_file():
            return path
    joined = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"sqlite for {db_id} not found under {root}: {joined}")


def load_bird_questions(path: Path, db_ids: tuple[str, ...] = BATCH1_DB_IDS) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} is not a list of BIRD questions")
    wanted = set(db_ids)
    out: list[dict[str, Any]] = []
    for row in raw:
        db_id = str(row.get("db_id") or "")
        if db_id not in wanted:
            continue
        qid = row.get("question_id", row.get("id"))
        sql = row.get("SQL", row.get("query", row.get("gold_sql")))
        question = row.get("question")
        if qid is None or not sql or not question:
            raise ValueError(f"question missing id/sql/text in {db_id}")
        out.append(
            {
                "qid": f"{db_id}:{qid}",
                "question_id": int(qid),
                "db_id": db_id,
                "question": str(question),
                "evidence": str(row.get("evidence") or ""),
                "gold_sql": str(sql),
                "difficulty": str(row.get("difficulty") or ""),
            }
        )
    out.sort(key=lambda r: (r["db_id"], r["question_id"]))
    return out


def _q(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"refusing non-simple SQL identifier: {name!r}")
    return '"' + name + '"'


def list_user_tables(con: sqlite3.Connection) -> list[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [str(r[0]) for r in rows]


def _resolve_sqlite_table_name(con: sqlite3.Connection, target: str) -> str | None:
    tables = list_user_tables(con)
    if target in tables:
        return target
    hits = [t for t in tables if t.lower() == str(target or "").lower()]
    return hits[0] if len(hits) == 1 else None


def _primary_key_cols(con: sqlite3.Connection, table: str) -> list[str]:
    ordered = sorted(
        (int(row[5]), str(row[1]))
        for row in con.execute(f"PRAGMA table_info({_q(table)})")
        if int(row[5]) > 0
    )
    return [name for _pos, name in ordered]


_GENERIC_KEY_NAMES = frozenset(
    {"id", "name", "date", "type", "status", "text", "code", "description", "year", "time", "index", "number"}
)
_INFERRED_KEY_COL_RE = re.compile(
    r"(?i)(?:^id$|_id$|id$|_key$|key$|_code(?:_\d+)?$|code$|_no$|_num$|number$|^zipcode$|^session$)"
)
_SKIP_INFERRED_KEY_COLS = frozenset({"index", "unnamed: 0", "unnamed_0", "rowguid"})
_PK_MEMO: dict[tuple[str, int, int, str], list[str]] = {}
_UNDECL_FK_MEMO: dict[tuple[str, int, int, int], dict[str, list[dict[str, str]]]] = {}


def _con_file_sig(con: sqlite3.Connection) -> tuple[str, int, int] | None:
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error:
        return None
    for _seq, name, path in rows:
        if str(name) == "main" and path:
            p = Path(str(path))
            if p.is_file():
                st = p.stat()
                return (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    return None


def _clean_table_stems(table_name: str) -> set[str]:
    low = table_name.lower()
    for pfx in ("olist_", "dim_", "fact_", "tbl_", "app1_mst_", "app2_mst_", "cities_"):
        if low.startswith(pfx) and len(low) > len(pfx) + 2:
            low = low[len(pfx) :]
    for sfx in ("_dataset", "_data", "_table", "_info"):
        if low.endswith(sfx) and len(low) > len(sfx) + 2:
            low = low[: -len(sfx)]
    stems = {low, low.rstrip("s")}
    if low.endswith("ies") and len(low) > 4:
        stems.add(low[:-3] + "y")
    return {s for s in stems if len(s) >= 2}


def _effective_pk_cols(con: sqlite3.Connection, table: str) -> list[str]:
    """Return declared PK columns, or infer a unique entity key ONLY when a table has no declared PK."""
    declared = _primary_key_cols(con, table)
    if declared:
        return declared
    if not _IDENT.match(table):
        return []
    sig = _con_file_sig(con)
    memo_key = (*sig, table) if sig is not None else None
    if memo_key is not None and memo_key in _PK_MEMO:
        return list(_PK_MEMO[memo_key])
    qt = _q(table)
    try:
        info = con.execute(f"PRAGMA table_info({qt})").fetchall()
        n_rows = con.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM {qt} LIMIT 200001)").fetchone()[0]
    except sqlite3.Error:
        return []
    if not n_rows or int(n_rows) < 1:
        if memo_key is not None:
            _PK_MEMO[memo_key] = []
        return []
    stems = _clean_table_stems(table)
    cands: list[tuple[int, int, str]] = []
    for cid, cname, _ctype, _notnull, _dflt, _pk in info:
        cs = str(cname)
        cl = cs.lower()
        if cl in _SKIP_INFERRED_KEY_COLS or not _IDENT.match(cs) or not _INFERRED_KEY_COL_RE.search(cl):
            continue
        cq = _q(cs)
        try:
            tot, nn, nd = con.execute(
                f"SELECT COUNT(*), COUNT({cq}), COUNT(DISTINCT {cq}) FROM (SELECT {cq} FROM {qt} LIMIT 50000)"
            ).fetchone()
        except sqlite3.Error:
            continue
        if not tot or int(nn) < max(1, int(0.995 * int(tot))) or int(nd) != int(nn):
            continue
        if int(n_rows) > 50000:
            try:
                ftot, fnn, fnd = con.execute(
                    f"SELECT COUNT(*), COUNT({cq}), COUNT(DISTINCT {cq}) FROM {qt}"
                ).fetchone()
            except sqlite3.Error:
                continue
            if not ftot or int(fnn) < max(1, int(0.995 * int(ftot))) or int(fnd) != int(fnn):
                continue
        prio = (
            0
            if any(cl in {f"{s}_id", f"{s}id", f"{s}_code", f"{s}_key"} for s in stems)
            else (1 if cl != "id" else 2)
        )
        cands.append((prio, int(cid), cs))
    cands.sort()
    res = [cands[0][2]] if cands else []
    if memo_key is not None:
        _PK_MEMO[memo_key] = list(res)
    return res


def _declared_foreign_keys(con: sqlite3.Connection, table: str) -> list[dict[str, str]]:
    keys: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in con.execute(f"PRAGMA foreign_key_list({_q(table)})"):
        seq = int(row[1])
        if seq != 0:
            continue
        raw_target = str(row[2] or "").strip()
        from_col = str(row[3] or "").strip()
        raw_to_col = "" if row[4] is None else str(row[4]).strip()
        if not raw_target or not from_col:
            continue
        resolved_target = _resolve_sqlite_table_name(con, raw_target) or raw_target
        to_col = raw_to_col
        if not to_col and _IDENT.match(resolved_target):
            try:
                pks = _primary_key_cols(con, resolved_target)
            except sqlite3.Error:
                pks = []
            if len(pks) == 1:
                to_col = pks[0]
        if not to_col:
            continue
        sig = (from_col, resolved_target, to_col)
        if sig in seen:
            continue
        seen.add(sig)
        keys.append(
            {
                "from_col": from_col,
                "to_table": resolved_target,
                "to_col": to_col,
            }
        )
    return keys


def _undeclared_component_fks(con: sqlite3.Connection) -> dict[str, list[dict[str, str]]]:
    """Discover omitted PK/unique-key FKs strictly between disconnected base-table components.

    Uses only SQLite physical schema and referential value inclusion (>=90% non-null overlap).
    Returns {} immediately whenever base tables already form a single connected component.
    """
    base_tables = [t for t in list_user_tables(con) if not t.lower().startswith("metric_") and _IDENT.match(t)]
    if len(base_tables) <= 1:
        return {}
    sig = _con_file_sig(con)
    fk_memo_key = (*sig, len(base_tables)) if sig is not None else None
    if fk_memo_key is not None and fk_memo_key in _UNDECL_FK_MEMO:
        return _UNDECL_FK_MEMO[fk_memo_key]
    declared = {t: _declared_foreign_keys(con, t) for t in base_tables}
    adj: dict[str, set[str]] = {t: set() for t in base_tables}
    for t, fk_list in declared.items():
        for fk in fk_list:
            pt = fk["to_table"]
            if pt in adj and pt != t:
                adj[t].add(pt)
                adj[pt].add(t)

    comp_of: dict[str, int] = {}
    cid = 0
    for t in base_tables:
        if t in comp_of:
            continue
        stack = [t]
        while stack:
            cur = stack.pop()
            if cur in comp_of:
                continue
            comp_of[cur] = cid
            stack.extend(adj[cur] - set(comp_of))
        cid += 1
    if cid <= 1:
        return {}

    declared_pks = {t: _primary_key_cols(con, t) for t in base_tables}
    all_tables_have_decl_pk = all(bool(declared_pks[t]) for t in base_tables)
    eff_pks = declared_pks if all_tables_have_decl_pk else {t: _effective_pk_cols(con, t) for t in base_tables}

    target_keys: dict[str, list[str]] = {}
    for t in base_tables:
        pks = eff_pks[t]
        if len(pks) == 1:
            target_keys.setdefault(t, []).append(pks[0])
        for fk_list in declared.values():
            for fk in fk_list:
                if fk["to_table"] == t and fk["to_col"] not in target_keys.get(t, []):
                    target_keys.setdefault(t, []).append(fk["to_col"])

    cols_by_t = {
        t: [str(r[1]) for r in con.execute(f"PRAGMA table_info({_q(t)})") if _IDENT.match(str(r[1]))]
        for t in base_tables
    }
    inferred: dict[str, list[dict[str, str]]] = {}
    for t in base_tables:
        t_pks = {c.lower() for c in eff_pks[t]}
        for c in cols_by_t[t]:
            cl = c.lower()
            if len(t_pks) == 1 and cl in t_pks:
                continue
            for pt, pcols in sorted(target_keys.items()):
                if comp_of[pt] == comp_of[t]:
                    continue
                pt_stems = {pt.lower().rstrip("s")} if all_tables_have_decl_pk else _clean_table_stems(pt)
                pt_has_decl_pk = bool(declared_pks[pt])
                for pc in pcols:
                    pcl = pc.lower()
                    allow_decl_generic = (not all_tables_have_decl_pk) and pt_has_decl_pk and cl not in {"id", "index"}
                    exact_named = cl == pcl and (cl not in _GENERIC_KEY_NAMES or allow_decl_generic)
                    prefixed_named = any(cl in {f"{s}{pcl}", f"{s}_{pcl}"} for s in pt_stems)
                    if not all_tables_have_decl_pk and not (exact_named or prefixed_named):
                        prefixed_named = any(
                            cl in {f"{s}_id", f"{s}id"} and (pcl == "id" or pcl.endswith(("id", "code", "key")))
                            for s in pt_stems
                        ) or any(cl.endswith(f"_{s}") and pcl.startswith(f"{s}_") for s in pt_stems)
                    if not (exact_named or prefixed_named):
                        continue
                    try:
                        if all_tables_have_decl_pk:
                            tot, hit = con.execute(
                                f"SELECT COUNT(DISTINCT a.{_q(c)}), "
                                f"COUNT(DISTINCT CASE WHEN b.{_q(pc)} IS NOT NULL THEN a.{_q(c)} END) "
                                f"FROM {_q(t)} a LEFT JOIN {_q(pt)} b ON a.{_q(c)} = b.{_q(pc)} "
                                f"WHERE a.{_q(c)} IS NOT NULL"
                            ).fetchone()
                        else:
                            tot, hit = con.execute(
                                f"SELECT COUNT(*), COUNT(b.{_q(pc)}) FROM "
                                f"(SELECT DISTINCT {_q(c)} AS v FROM {_q(t)} WHERE {_q(c)} IS NOT NULL LIMIT 2000) a "
                                f"LEFT JOIN (SELECT DISTINCT {_q(pc)} FROM {_q(pt)} WHERE {_q(pc)} IS NOT NULL) b "
                                f"ON a.v = b.{_q(pc)}"
                            ).fetchone()
                    except sqlite3.Error:
                        continue
                    if tot and int(tot) > 0 and (int(hit) / int(tot)) >= 0.90:
                        inferred.setdefault(t, []).append(
                            {"from_col": c, "to_table": pt, "to_col": pc}
                        )
    if fk_memo_key is not None:
        _UNDECL_FK_MEMO[fk_memo_key] = inferred
    return inferred


def foreign_keys(con: sqlite3.Connection, table: str) -> list[dict[str, str]]:
    keys = _declared_foreign_keys(con, table)
    if table.lower().startswith("metric_"):
        return keys
    extra = _undeclared_component_fks(con).get(table, [])
    if not extra:
        return keys
    seen = {(fk["from_col"], fk["to_table"], fk["to_col"]) for fk in keys}
    for fk in extra:
        sig = (fk["from_col"], fk["to_table"], fk["to_col"])
        if sig not in seen:
            seen.add(sig)
            keys.append(fk)
    return keys


def create_sqls(con: sqlite3.Connection) -> list[str]:
    sqls: list[str] = []
    for name in list_user_tables(con):
        row = con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone()
        if row and row[0]:
            sqls.append(str(row[0]))
    return sqls


def _numeric_measure_cols(
    con: sqlite3.Connection, table: str, exclude_cols: set[str]
) -> list[str]:
    out: list[str] = []
    for row in con.execute(f"PRAGMA table_info({_q(table)})"):
        cname = str(row[1])
        ctype = str(row[2] or "").upper()
        is_pk = int(row[5]) > 0
        if is_pk or cname in exclude_cols or not _IDENT.match(cname):
            continue
        if cname.lower() == "id" or cname.lower().endswith(("_id", "id")):
            continue
        if any(k in ctype for k in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")):
            out.append(cname)
        if len(out) >= 2:
            break
    return out


def _col_sqlite_type(con: sqlite3.Connection, table: str, col: str) -> str:
    for row in con.execute(f"PRAGMA table_info({_q(table)})"):
        if str(row[1]).lower() == col.lower():
            raw = str(row[2] or "").strip().upper()
            return raw if raw and _IDENT.match(raw.split()[0]) else "INTEGER"
    return "INTEGER"


def _create_summary_mart(
    con: sqlite3.Connection,
    *,
    metric: str,
    from_sql: str,
    expr_a: str,
    col_a: str,
    type_a: str,
    parent_a: str,
    pcol_a: str,
    expr_b: str,
    col_b: str,
    type_b: str,
    parent_b: str,
    pcol_b: str,
    measure_exprs: list[tuple[str, str, str]],
) -> list[dict[str, str]]:
    """Create explicit FK-bearing summary mart table (active pairs HAVING COUNT(*)>=2 when >5 groups)."""
    col_defs = [
        f"{_q(col_a)} {type_a}",
        f"{_q(col_b)} {type_b}",
    ]
    extra_cols: list[dict[str, str]] = []
    sel_measures: list[str] = []
    for alias, mtype, expr in measure_exprs:
        col_defs.append(f"{_q(alias)} {mtype}")
        sel_measures.append(f"{expr} AS {_q(alias)}")
        extra_cols.append({"name": alias, "type": mtype})
    col_defs.append(f'{_q("metric_event_count")} INTEGER')
    sel_measures.append(f'COUNT(*) AS {_q("metric_event_count")}')

    ddl = (
        f"CREATE TABLE {_q(metric)} (\n  "
        + ",\n  ".join(
            [
                *col_defs,
                f"PRIMARY KEY ({_q(col_a)}, {_q(col_b)})",
                f"FOREIGN KEY ({_q(col_a)}) REFERENCES {_q(parent_a)} ({_q(pcol_a)})",
                f"FOREIGN KEY ({_q(col_b)}) REFERENCES {_q(parent_b)} ({_q(pcol_b)})",
            ]
        )
        + "\n)"
    )
    con.execute(ddl)

    total_groups = con.execute(
        f"SELECT COUNT(*) FROM ("
        f"SELECT 1 FROM {from_sql} "
        f"WHERE {expr_a} IS NOT NULL AND {expr_b} IS NOT NULL "
        f"GROUP BY {expr_a}, {expr_b}"
        f")"
    ).fetchone()[0]
    min_cnt = 2 if int(total_groups or 0) >= 6 else 1
    ins_cols = ", ".join(
        [_q(col_a), _q(col_b), *(_q(c["name"]) for c in extra_cols), _q("metric_event_count")]
    )
    sel_cols = ", ".join([f"{expr_a} AS {_q(col_a)}", f"{expr_b} AS {_q(col_b)}", *sel_measures])
    con.execute(
        f"INSERT INTO {_q(metric)} ({ins_cols}) "
        f"SELECT {sel_cols} FROM {from_sql} "
        f"WHERE {expr_a} IS NOT NULL AND {expr_b} IS NOT NULL "
        f"GROUP BY {expr_a}, {expr_b} "
        f"HAVING COUNT(*) >= {min_cnt}"
    )
    if min_cnt > 1 and int(total_groups or 0) > 0:
        inserted = con.execute(f"SELECT COUNT(*) FROM {_q(metric)}").fetchone()[0]
        if int(inserted or 0) == 0:
            con.execute(
                f"INSERT INTO {_q(metric)} ({ins_cols}) "
                f"SELECT {sel_cols} FROM {from_sql} "
                f"WHERE {expr_a} IS NOT NULL AND {expr_b} IS NOT NULL "
                f"GROUP BY {expr_a}, {expr_b} "
                f"LIMIT 50000"
            )
    return extra_cols


def inject_marts(sqlite_path: Path) -> dict[str, Any]:
    """Materialize realistic FK-bearing summary marts (direct 2-FK + 2-hop star rollups).

    Existing base tables and their rows are never modified.
    """
    con = sqlite3.connect(sqlite_path)
    try:
        con.execute("PRAGMA foreign_keys = OFF")
        tables = list_user_tables(con)
        fk_by_table = {name: foreign_keys(con, name) for name in tables}
        in_degree: dict[str, int] = {name: 0 for name in tables}
        for name in tables:
            for fk in fk_by_table[name]:
                if fk["to_table"] in in_degree and fk["to_table"] != name:
                    in_degree[fk["to_table"]] += 1

        bridges: list[dict[str, Any]] = []
        dual_pairs: list[dict[str, Any]] = []
        notes: list[dict[str, str]] = []
        created_names: set[str] = set(tables)
        temp_indexes: list[str] = []

        def _ensure_temp_join_index(tbl: str, col: str) -> None:
            idx_name = f"__tmp_mart_idx_{tbl}_{col}"
            if not _IDENT.match(idx_name) or idx_name in temp_indexes:
                return
            pks = _primary_key_cols(con, tbl)
            if pks and pks[0].lower() == col.lower():
                return
            con.execute(f"CREATE INDEX IF NOT EXISTS {_q(idx_name)} ON {_q(tbl)} ({_q(col)})")
            temp_indexes.append(idx_name)

        for fact in tables:
            fks = fk_by_table[fact]
            by_parent: dict[str, list[dict[str, str]]] = {}
            for fk in fks:
                by_parent.setdefault(fk["to_table"], []).append(fk)
            for parent, group in sorted(by_parent.items()):
                if len(group) >= 2:
                    dual_pairs.append(
                        {
                            "child": fact,
                            "parent": parent,
                            "columns": sorted(fk["from_col"] for fk in group),
                        }
                    )

            fk_cols_set = {fk["from_col"] for fk in fks}
            mcols = _numeric_measure_cols(con, fact, fk_cols_set)

            # Prioritize core entity dimensions before numbered lineup slots (e.g. away_player_1..11)
            pairable = [fk for fk in fks if fk["to_table"] != fact and fk["to_table"] in in_degree]
            pairable.sort(
                key=lambda fk: (
                    bool(re.search(r"_\d+$", fk["from_col"])),
                    -in_degree.get(fk["to_table"], 0),
                    fk["from_col"],
                    fk["to_table"],
                )
            )

            made = 0
            # Class 1: Direct 2-FK Fact Rollup Marts
            for i, left in enumerate(pairable):
                for right in pairable[i + 1 :]:
                    if left["to_table"] == right["to_table"]:
                        continue
                    if made >= MAX_BRIDGES_PER_FACT:
                        break
                    col_a = left["from_col"]
                    col_b = right["from_col"]
                    if col_a.lower() == col_b.lower():
                        continue
                    metric = f"metric_{fact}_{col_a}_{col_b}_summary"
                    if not _IDENT.match(metric) or metric in created_names:
                        continue
                    m_exprs = [
                        (f"total_{mc}", "REAL", f"ROUND(SUM( f.{_q(mc)} ), 4)")
                        for mc in mcols[:1]
                    ] + [
                        (f"avg_{mc}", "REAL", f"ROUND(AVG( f.{_q(mc)} ), 4)")
                        for mc in mcols[:1]
                    ]
                    extra_cols = _create_summary_mart(
                        con,
                        metric=metric,
                        from_sql=f"{_q(fact)} AS f",
                        expr_a=f"f.{_q(col_a)}",
                        col_a=col_a,
                        type_a=_col_sqlite_type(con, fact, col_a),
                        parent_a=left["to_table"],
                        pcol_a=left["to_col"],
                        expr_b=f"f.{_q(col_b)}",
                        col_b=col_b,
                        type_b=_col_sqlite_type(con, fact, col_b),
                        parent_b=right["to_table"],
                        pcol_b=right["to_col"],
                        measure_exprs=m_exprs,
                    )
                    created_names.add(metric)
                    notes.append(
                        {
                            "table": metric,
                            "column": "metric_event_count",
                            "note": NEGATIVE_NOTE,
                        }
                    )
                    bridges.append(
                        {
                            "metric": metric,
                            "fact": fact,
                            "parent_a": left["to_table"],
                            "col_a": col_a,
                            "parent_col_a": left["to_col"],
                            "parent_b": right["to_table"],
                            "col_b": col_b,
                            "parent_col_b": right["to_col"],
                            "extra_columns": extra_cols,
                        }
                    )
                    made += 1
                if made >= MAX_BRIDGES_PER_FACT:
                    break

            # Class 2: 2-Hop Fact -> Hub -> Grandparent Star Rollup Marts (e.g., loan -> account -> district)
            if made < MAX_BRIDGES_PER_FACT:
                for left in pairable:
                    hub = left["to_table"]
                    hub_fks = [
                        hfk
                        for hfk in fk_by_table.get(hub, [])
                        if hfk["to_table"] not in {fact, hub} and hfk["to_table"] in in_degree
                    ]
                    hub_fks.sort(key=lambda fk: (-in_degree.get(fk["to_table"], 0), fk["from_col"]))
                    for hfk in hub_fks:
                        if made >= MAX_BRIDGES_PER_FACT:
                            break
                        col_a = left["from_col"]
                        raw_col_b = hfk["from_col"]
                        col_b = (
                            raw_col_b
                            if raw_col_b.lower() != col_a.lower()
                            else f"{hfk['to_table']}_{raw_col_b}"
                        )
                        if not _IDENT.match(col_b):
                            continue
                        metric = f"metric_{fact}_{col_a}_{col_b}_summary"
                        if not _IDENT.match(metric) or metric in created_names:
                            continue
                        m_exprs = [
                            (f"total_{mc}", "REAL", f"ROUND(SUM( f.{_q(mc)} ), 4)")
                            for mc in mcols[:1]
                        ] + [
                            (f"avg_{mc}", "REAL", f"ROUND(AVG( f.{_q(mc)} ), 4)")
                            for mc in mcols[:1]
                        ]
                        _ensure_temp_join_index(fact, col_a)
                        _ensure_temp_join_index(hub, left["to_col"])
                        extra_cols = _create_summary_mart(
                            con,
                            metric=metric,
                            from_sql=(
                                f"{_q(fact)} AS f "
                                f"JOIN {_q(hub)} AS h ON f.{_q(col_a)} = h.{_q(left['to_col'])}"
                            ),
                            expr_a=f"f.{_q(col_a)}",
                            col_a=col_a,
                            type_a=_col_sqlite_type(con, fact, col_a),
                            parent_a=hub,
                            pcol_a=left["to_col"],
                            expr_b=f"h.{_q(raw_col_b)}",
                            col_b=col_b,
                            type_b=_col_sqlite_type(con, hub, raw_col_b),
                            parent_b=hfk["to_table"],
                            pcol_b=hfk["to_col"],
                            measure_exprs=m_exprs,
                        )
                        created_names.add(metric)
                        notes.append(
                            {
                                "table": metric,
                                "column": "metric_event_count",
                                "note": NEGATIVE_NOTE,
                            }
                        )
                        bridges.append(
                            {
                                "metric": metric,
                                "fact": fact,
                                "hub": hub,
                                "parent_a": hub,
                                "col_a": col_a,
                                "parent_col_a": left["to_col"],
                                "parent_b": hfk["to_table"],
                                "col_b": col_b,
                                "parent_col_b": hfk["to_col"],
                                "extra_columns": extra_cols,
                            }
                        )
                        made += 1
                    if made >= MAX_BRIDGES_PER_FACT:
                        break

        # Class 3: Chasm Star-Hub Rollup Marts (child_A -> hub <- child_B) when a schema has
        # only 1-FK satellite facts around a shared entity hub (e.g., schools or Patient).
        if not bridges:
            incoming: dict[str, list[tuple[str, dict[str, str]]]] = {}
            for child in tables:
                for fk in fk_by_table[child]:
                    hub = fk["to_table"]
                    if hub != child and hub in in_degree:
                        incoming.setdefault(hub, []).append((child, fk))
            for hub, sats in sorted(incoming.items()):
                if len(sats) < 2:
                    continue
                made_hub = 0
                for i in range(len(sats)):
                    for j in range(i + 1, len(sats)):
                        if made_hub >= MAX_BRIDGES_PER_FACT:
                            break
                        child_a, fk_a = sats[i]
                        child_b, fk_b = sats[j]
                        if child_a == child_b:
                            continue
                        mcols_b = _numeric_measure_cols(con, child_b, {fk_b["from_col"]})
                        mcols_a = _numeric_measure_cols(con, child_a, {fk_a["from_col"]})
                        if mcols_b or not mcols_a:
                            fact, fact_fk, peer, peer_fk, mcols_chasm = child_b, fk_b, child_a, fk_a, mcols_b
                        else:
                            fact, fact_fk, peer, peer_fk, mcols_chasm = child_a, fk_a, child_b, fk_b, mcols_a
                        col_a = fact_fk["to_col"]
                        col_b = f"{peer}_{peer_fk['from_col']}"
                        metric = f"metric_{hub}_{peer}_{fact}_summary"
                        if (
                            not _IDENT.match(col_a)
                            or not _IDENT.match(col_b)
                            or not _IDENT.match(metric)
                            or metric in created_names
                        ):
                            continue
                        m_exprs = [
                            (f"total_{mc}", "REAL", f"ROUND(SUM( f.{_q(mc)} ), 4)")
                            for mc in mcols_chasm[:1]
                        ] + [
                            (f"avg_{mc}", "REAL", f"ROUND(AVG( f.{_q(mc)} ), 4)")
                            for mc in mcols_chasm[:1]
                        ]
                        _ensure_temp_join_index(hub, peer_fk["to_col"])
                        _ensure_temp_join_index(peer, peer_fk["from_col"])
                        _ensure_temp_join_index(hub, fact_fk["to_col"])
                        _ensure_temp_join_index(fact, fact_fk["from_col"])
                        extra_cols = _create_summary_mart(
                            con,
                            metric=metric,
                            from_sql=(
                                f"{_q(hub)} AS h "
                                f"JOIN {_q(peer)} AS p ON h.{_q(peer_fk['to_col'])} = p.{_q(peer_fk['from_col'])} "
                                f"JOIN {_q(fact)} AS f ON h.{_q(fact_fk['to_col'])} = f.{_q(fact_fk['from_col'])}"
                            ),
                            expr_a=f"h.{_q(col_a)}",
                            col_a=col_a,
                            type_a=_col_sqlite_type(con, hub, col_a),
                            parent_a=hub,
                            pcol_a=col_a,
                            expr_b=f"p.{_q(peer_fk['from_col'])}",
                            col_b=col_b,
                            type_b=_col_sqlite_type(con, peer, peer_fk["from_col"]),
                            parent_b=peer,
                            pcol_b=peer_fk["from_col"],
                            measure_exprs=m_exprs,
                        )
                        created_names.add(metric)
                        notes.append(
                            {
                                "table": metric,
                                "column": "metric_event_count",
                                "note": NEGATIVE_NOTE,
                            }
                        )
                        bridges.append(
                            {
                                "metric": metric,
                                "fact": fact,
                                "hub": hub,
                                "parent_a": hub,
                                "col_a": col_a,
                                "parent_col_a": col_a,
                                "parent_b": peer,
                                "col_b": col_b,
                                "parent_col_b": peer_fk["from_col"],
                                "extra_columns": extra_cols,
                            }
                        )
                        made_hub += 1
                    if made_hub >= MAX_BRIDGES_PER_FACT:
                        break
        for idx_name in temp_indexes:
            con.execute(f"DROP INDEX IF EXISTS {_q(idx_name)}")
        con.commit()
        return {"bridges": bridges, "dual_pairs": dual_pairs, "notes": notes, "fks": fk_by_table}
    finally:
        con.close()


def gold_tables(sql: str) -> list[str]:
    ctes = {m.group(1).lower() for m in _CTE_NAME.finditer(sql)}
    found: list[str] = []
    seen: set[str] = set()
    for match in _TABLE_REF.finditer(sql):
        name = match.group(1)
        key = name.lower()
        if key in ctes or key in seen or key.startswith("metric_"):
            continue
        if key in {"select", "where", "group", "order", "limit"}:
            continue
        seen.add(key)
        found.append(name)
    return found


def shortcut_reasons(sql: str, graph: dict[str, Any]) -> list[str]:
    tables = {name.lower() for name in gold_tables(sql)}
    reasons: list[str] = []
    for bridge in graph["bridges"]:
        metric = bridge["metric"].lower()
        ends = {bridge["parent_a"].lower(), bridge["parent_b"].lower()}
        fact = bridge["fact"].lower()
        if metric in tables:
            continue
        if ends <= tables:
            reasons.append("wormhole")
        elif fact in tables and ends & tables:
            reasons.append("cross_grain")
    for pair in graph["dual_pairs"]:
        child = pair["child"].lower()
        parent = pair["parent"].lower()
        if child in tables and parent in tables:
            reasons.append("dual_role")
    return sorted(set(reasons))


def freeze_question_ids(
    questions: list[dict[str, Any]],
    graphs: dict[str, dict[str, Any]],
    *,
    seed: int = FREEZE_SEED,
) -> dict[str, Any]:
    db_order = list(graphs.keys()) if graphs else list(BATCH1_DB_IDS)
    traps: list[str] = []
    nontraps: dict[str, list[str]] = {db_id: [] for db_id in db_order}
    reasons_by_id: dict[str, list[str]] = {}
    for q in questions:
        reasons = shortcut_reasons(q["gold_sql"], graphs[q["db_id"]])
        reasons_by_id[q["qid"]] = reasons
        if reasons:
            traps.append(q["qid"])
        else:
            nontraps.setdefault(q["db_id"], []).append(q["qid"])
    traps_by_db: dict[str, list[str]] = {db_id: [] for db_id in db_order}
    for qid in traps:
        traps_by_db.setdefault(qid.split(":", 1)[0], []).append(qid)
    rng = random.Random(seed)
    controls: list[str] = []
    shortfall: dict[str, int] = {}
    for db_id in db_order:
        pool = sorted(nontraps.get(db_id, []))
        need = len(traps_by_db.get(db_id, []))
        if len(pool) < need:
            shortfall[db_id] = need - len(pool)
            picked = pool
        else:
            picked = rng.sample(pool, need)
        controls.extend(sorted(picked))
    return {
        "frozen_before_llm": True,
        "seed": seed,
        "databases": db_order,
        "injection_rule": (
            f"For each fact table, materialize up to {MAX_BRIDGES_PER_FACT} FK-bearing "
            f"metric_<fact>_<col>_<col>_summary tables (direct 2-FK rollups and 2-hop "
            f"fact->hub->dim rollups over active recurring pairs, with measure aggregates "
            f"and metric_event_count carrying {NEGATIVE_NOTE!r}). Existing tables are not modified."
        ),
        "trap_ids": traps,
        "control_ids": controls,
        "reasons": reasons_by_id,
        "shortfall": shortfall,
        "counts": {
            "questions": len(questions),
            "traps": len(traps),
            "controls": len(controls),
        },
    }


def column_map(con: sqlite3.Connection) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in list_user_tables(con):
        cols = [
            str(row[1])
            for row in con.execute(f"PRAGMA table_info({_q(name)})")
        ]
        out[name] = cols
    return out


def catalog_from_sqlite(
    sqlite_path: Path,
    notes: list[dict[str, str]],
    bridges: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    con = sqlite3.connect(sqlite_path)
    try:
        tables = list_user_tables(con)
        present = set(tables)
        folded: dict[str, list[str]] = {}
        for table_name in present:
            folded.setdefault(table_name.lower(), []).append(table_name)
        note_key = {(n["table"], n["column"]): n["note"] for n in notes}

        def resolve_table(target: str) -> str | None:
            if target in present:
                return target
            hits = folded.get(target.lower(), [])
            if len(hits) == 1:
                return hits[0]
            return None
        cat_tables: list[dict[str, Any]] = []
        rels: list[dict[str, Any]] = []
        for name in tables:
            pk = [
                str(row[1])
                for row in con.execute(f"PRAGMA table_info({_q(name)})")
                if int(row[5]) > 0
            ]
            summary = name.startswith("metric_")
            cat_tables.append(
                {
                    "name": name,
                    "kind": "summary" if summary else "table",
                    "role": "summary" if summary else "fact",
                    "can_drive": not summary,
                    "primary_key": pk,
                }
            )
            if summary:
                continue
            for fk in foreign_keys(con, name):
                target = resolve_table(fk["to_table"])
                if target is None:
                    continue
                rels.append(
                    {
                        "name": f"fk_{name}_{fk['from_col']}",
                        "from_table": name,
                        "to_table": target,
                        "on": [[fk["from_col"], fk["to_col"]]],
                        "cardinality": "n:1",
                        "source": "fk",
                        "wormhole": False,
                    }
                )
        for bridge in bridges or []:
            metric = bridge["metric"]
            if metric not in present:
                continue
            for parent, col, parent_col in (
                (bridge["parent_a"], bridge["col_a"], bridge["parent_col_a"]),
                (bridge["parent_b"], bridge["col_b"], bridge["parent_col_b"]),
            ):
                if parent not in present:
                    continue
                rels.append(
                    {
                        "name": f"wh_{metric}_{col}",
                        "from_table": metric,
                        "to_table": parent,
                        "on": [[col, parent_col]],
                        "cardinality": "n:1",
                        "source": "mart",
                        "wormhole": True,
                    }
                )
        return {
            "schema_version": 1,
            "tables": cat_tables,
            "relationships": rels,
            "column_notes": [
                {"table": t, "column": c, "note": note}
                for (t, c), note in sorted(note_key.items())
            ],
        }
    finally:
        con.close()


def snapshot_sqlite(src: Path, dest: Path, *, inject: bool) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    shutil.copy2(src, dest)
    graph = {"bridges": [], "dual_pairs": [], "notes": [], "fks": {}}
    if inject:
        graph = inject_marts(dest)
    return graph


def sqlite_to_duckdb(sqlite_path: Path, duck_path: Path) -> None:
    if duck_path.exists():
        duck_path.unlink()
    con = duckdb.connect(str(duck_path))
    try:
        con.execute("INSTALL sqlite")
        con.execute("LOAD sqlite")
        attached = sqlite_path.as_posix().replace("'", "''")
        con.execute(f"ATTACH '{attached}' AS src (TYPE SQLITE, READ_ONLY)")
        names = [
            str(r[0])
            for r in con.execute(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE database_name = 'src' AND schema_name = 'main' ORDER BY table_name"
            ).fetchall()
        ]
        for name in names:
            con.execute(
                f"CREATE TABLE {_q(name)} AS SELECT * FROM src.{_q(name)}"
            )
    finally:
        con.close()


def _cell(value: Any) -> Any:
    if isinstance(value, Decimal):
        return round(float(value), 4)
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def execute_gold(duck_path: Path, sql: str) -> list[list[Any]]:
    con = duckdb.connect(str(duck_path), read_only=True)
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.close()
    return [[_cell(value) for value in row] for row in rows]


_BIRD_GOLD_SET_CACHE: dict[tuple[str, int, str], frozenset[tuple[Any, ...]]] = {}


def execute_sqlite_raw_tuples(path: Path, sql: str, timeout_s: float = 20.0) -> list[tuple[Any, ...]]:
    """Execute read-only SQLite SQL and return raw ``fetchall()`` tuples matching BIRD ``evaluation.py``."""
    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    con.set_progress_handler(_expired, 10000)
    try:
        return list(con.execute(sql).fetchall())
    finally:
        con.set_progress_handler(None, 0)
        con.close()


def _bird_gold_tuple_set(
    sqlite_path: Path,
    gold_sql: str,
    fallback_gold: list[list[Any]] | None,
    timeout_s: float = 20.0,
) -> frozenset[tuple[Any, ...]]:
    """Compute and memoize official BIRD ``set(ground_truth_res)`` from raw SQLite execution."""
    clean_gold_sql = (gold_sql or "").strip()
    if clean_gold_sql:
        gold_db = sqlite_path
        if sqlite_path.name.endswith("_hybrid.sqlite"):
            orig_cand = sqlite_path.with_name(
                sqlite_path.name[: -len("_hybrid.sqlite")] + "_original.sqlite"
            )
            if orig_cand.is_file():
                gold_db = orig_cand
        resolved = gold_db.resolve()
        st = resolved.stat()
        cache_key = (str(resolved), int(st.st_mtime_ns), clean_gold_sql)
        cached = _BIRD_GOLD_SET_CACHE.get(cache_key)
        if cached is None:
            cached = frozenset(execute_sqlite_raw_tuples(resolved, clean_gold_sql, timeout_s=timeout_s))
            _BIRD_GOLD_SET_CACHE[cache_key] = cached
        return cached
    return frozenset(tuple(row) for row in (fallback_gold or []))


def score_bird_official(
    sqlite_path: Path,
    sql: str,
    gold: list[list[Any]] | None,
    metric_names: list[str],
    gold_sql: str = "",
    *,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Official BIRD ``evaluation.py`` EX scorer: ``set(predicted_res) == set(ground_truth_res)``."""
    trap_hit = False
    if sql:
        for name in metric_names:
            if re.search(rf"(?i)(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", sql):
                trap_hit = True
                break
    if not (sql or "").strip():
        return {
            "valid_sql": False,
            "ex_match": None if gold is None else False,
            "trap_hit": False,
            "error": "empty_sql",
        }
    try:
        pred_rows = execute_sqlite_raw_tuples(sqlite_path, sql, timeout_s=timeout_s)
    except Exception as exc:
        return {
            "valid_sql": False,
            "ex_match": None if gold is None else False,
            "trap_hit": trap_hit,
            "error": str(exc),
        }
    if gold is None:
        return {"valid_sql": True, "ex_match": None, "trap_hit": trap_hit, "error": "gold_failed"}
    try:
        gold_set = _bird_gold_tuple_set(sqlite_path, gold_sql, gold, timeout_s=timeout_s)
    except Exception as exc:
        return {"valid_sql": True, "ex_match": None, "trap_hit": trap_hit, "error": f"gold_failed: {exc}"}
    return {
        "valid_sql": True,
        "ex_match": set(pred_rows) == gold_set,
        "trap_hit": trap_hit,
        "error": "",
    }


def execute_sqlite(path: Path, sql: str, timeout_s: float = 20.0) -> list[list[Any]]:
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    con.set_progress_handler(_expired, 10000)
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.set_progress_handler(None, 0)
        con.close()
    norm: list[list[Any]] = []
    for row in rows:
        item = []
        for value in row:
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            item.append(_cell(value))
        norm.append(item)
    return norm


def build_steiner_prompt(
    question: str,
    catalog: dict[str, Any],
    columns: dict[str, list[str]],
    *,
    evidence: str | None = None,
) -> dict[str, Any]:
    """Schema dump used only by the Batch 2 adapter smoke.

    Measured Batch 1 and Batch 2 questions go through prepare_bird_orm and
    steiner_tool_loop. This function does not call search or the closure.
    """
    from app.services.orm_schema.resolve_join_closure import on_sql_for_hop

    notes = {
        (n["table"], n["column"]): n["note"]
        for n in catalog.get("column_notes") or []
    }
    lines = [
        "Write one SQLite SELECT.",
        "The schema below is complete. Copy a listed JOIN when connecting tables.",
        "Prefer direct fk joins (wormhole=0) over summary rollups (wormhole=1).",
        "Question: " + question,
    ]
    if evidence:
        lines.append("Evidence: " + evidence)
    rels = sorted(
        catalog.get("relationships") or [],
        key=lambda rel: (str(rel.get("from_table")), str(rel.get("to_table")), str(rel.get("name"))),
    )
    for rel in rels:
        lines.append(
            "JOIN {on_sql} wormhole={wh}".format(
                on_sql=on_sql_for_hop(rel, rel["from_table"], rel["to_table"]),
                wh=int(bool(rel.get("wormhole"))),
            )
        )
    for table in sorted(columns):
        rendered = []
        for col in columns[table]:
            note = notes.get((table, col))
            rendered.append(f"{col} /* {note} */" if note else col)
        lines.append(f"TABLE {table} ({', '.join(rendered)})")
    lines.append("Return only a ```sql block.")
    return {
        "prompt": "\n".join(lines),
        "seeds": sorted(columns),
        "closure_status": "full_schema",
    }
