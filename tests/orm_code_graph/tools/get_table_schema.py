#!/usr/bin/env python3
"""get_table_schema — slice per-table compact DDL from briefing S3 (§AO-ORM-P0e).

Index keys come only from ``CREATE TABLE|VIEW <ident>`` statement heads.
Comment mentions such as ``FK → stores.store_id`` never become keys.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from app.services.orm_schema.hidden_columns import hide_schema_ddl
from app.services.orm_schema.get_table_schema import mark_slice_value_samples

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = _ROOT / "tests/orm_code_graph/inventory_weekly.duckdb"
TOOL_NAME = "get_table_schema"
TOOL_DESCRIPTION = (
    "在已锁定准确物理表名时，返回这些表/视图在 S3 中的完整紧凑 DDL（按表切片）。"
    "入参为准确表名（可多个）；定表发现仍用 search_table_schema；本工具不做关键词检索。"
)

_CREATE_HEAD = re.compile(
    r"^(CREATE\s+(?:TABLE|VIEW)\s+)([A-Za-z_][A-Za-z0-9_]*)\b",
    re.I | re.M,
)
_SPLIT_CREATE = re.compile(r"(?=(?:CREATE\s+TABLE|CREATE\s+VIEW)\s+)", re.I)
_SEP = re.compile(r"[\s,，;]+")

_cache_lock = threading.Lock()
# db resolve path → {"by_lower": dict[str,str], "order": list[str], "body": str}
_INDEX_CACHE: dict[str, dict[str, Any]] = {}


def invalidate_table_schema_cache(db_path: Path | str | None = None) -> None:
    """Clear cache for one db or all."""
    with _cache_lock:
        if db_path is None:
            _INDEX_CACHE.clear()
            return
        _INDEX_CACHE.pop(str(Path(db_path).resolve()), None)


def _strip_s3_preamble(s3: str) -> str:
    """Drop 【S3】 title / intro; keep compact DDL body starting at first CREATE."""
    text = (s3 or "").strip()
    m = re.search(r"(?im)^(CREATE\s+(?:TABLE|VIEW)\s+)", text)
    if not m:
        return text
    return text[m.start() :].rstrip() + "\n"


def parse_s3_table_ddl_index(s3: str) -> dict[str, Any]:
    """Parse S3 content into ordered per-object DDL chunks.

    Returns:
      by_lower: lower(name) → chunk (exact CREATE… fragment)
      order: list of canonical names as they appear in CREATE heads
      body: stripped S3 body used for round-trip checks
    """
    body = _strip_s3_preamble(s3)
    by_lower: dict[str, str] = {}
    order: list[str] = []
    for part in _SPLIT_CREATE.split(body):
        chunk = part.strip()
        if not chunk:
            continue
        m = _CREATE_HEAD.match(chunk)
        if not m:
            continue
        name = m.group(2)
        key = name.lower()
        if key in by_lower:
            raise RuntimeError(f"duplicate CREATE object in S3: {name}")
        # Keep statement only (drop trailing blank noise)
        by_lower[key] = chunk
        order.append(name)
    if not by_lower:
        raise RuntimeError("S3 has no CREATE TABLE/VIEW statements")
    return {"by_lower": by_lower, "order": order, "body": body}


def _load_s3_content(db_path: Path) -> str:
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            """
            SELECT content FROM briefing_sections
            WHERE upper(section_key)='S3'
            ORDER BY seq ASC
            LIMIT 1
            """
        ).fetchone()
    finally:
        con.close()
    if not row or not str(row[0] or "").strip():
        raise RuntimeError(f"briefing_sections missing S3 in {db_path}")
    return str(row[0])


def get_or_build_table_ddl_index(
    *, db_path: Path | str | None = None
) -> tuple[dict[str, Any], bool]:
    """Return (index, cache_hit)."""
    db = Path(db_path) if db_path else DEFAULT_DB
    key = str(db.resolve())
    with _cache_lock:
        hit = _INDEX_CACHE.get(key)
        if hit is not None:
            return hit, True
    if not db.is_file():
        raise FileNotFoundError(f"duckdb_missing:{db}")
    idx = parse_s3_table_ddl_index(_load_s3_content(db))
    with _cache_lock:
        _INDEX_CACHE[key] = idx
    return idx, False


def _normalize_tables(tables: Any) -> list[str]:
    if tables is None:
        return []
    if isinstance(tables, (list, tuple)):
        raw = [str(x).strip() for x in tables]
    else:
        s = str(tables).strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                arr = json.loads(s)
                if isinstance(arr, list):
                    raw = [str(x).strip() for x in arr]
                else:
                    raw = _SEP.split(s)
            except json.JSONDecodeError:
                raw = _SEP.split(s)
        else:
            raw = _SEP.split(s)
    return [t for t in raw if t]


def get_table_schema(
    tables: Any,
    *,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return compact DDL slices for exact physical table/view names."""
    req = _normalize_tables(tables)
    if not req:
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "tables": [],
            "missing": [],
            "ddl": "",
            "by_table": {},
            "error": "empty_tables",
            "cache_hit": False,
            "feedback": "【get_table_schema 失败】tables 为空；请传入准确物理表名。",
        }

    try:
        idx, cache_hit = get_or_build_table_ddl_index(db_path=db_path)
    except FileNotFoundError as e:
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "tables": req,
            "missing": list(req),
            "ddl": "",
            "by_table": {},
            "error": str(e),
            "cache_hit": False,
            "feedback": f"【get_table_schema 失败】库不存在: {e}",
        }
    except Exception as e:
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "tables": req,
            "missing": list(req),
            "ddl": "",
            "by_table": {},
            "error": f"index_error:{e}",
            "cache_hit": False,
            "feedback": f"【get_table_schema 失败】无法解析 S3: {e}",
        }

    by_lower: dict[str, str] = idx["by_lower"]
    missing: list[str] = []
    by_table: dict[str, str] = {}
    chunks: list[str] = []
    for name in req:
        chunk = by_lower.get(name.lower())
        if chunk is None:
            missing.append(name)
            continue
        chunk = mark_slice_value_samples(hide_schema_ddl(chunk))
        by_table[name] = chunk
        chunks.append(chunk)

    ok = not missing
    ddl = "\n\n".join(chunks)
    if ok:
        feedback = (
            f"【表 DDL · S3 切片】已返回 {len(chunks)} 张表/视图的紧凑 DDL；"
            "请据此补全 SELECT/过滤列，勿把本工具当关键词检索入口。"
        )
    else:
        feedback = (
            f"【get_table_schema 失败】未知表: {', '.join(missing)}。"
            "表名须与【表目录】/S3 CREATE 头完全一致。"
        )
    return {
        "ok": ok,
        "tool": TOOL_NAME,
        "tables": req,
        "missing": missing,
        "ddl": ddl,
        "by_table": by_table,
        "error": None if ok else "unknown_table",
        "cache_hit": cache_hit,
        "indexed_count": len(by_lower),
        "feedback": feedback,
    }


def get_table_schema_text(
    tables: Any, *, db_path: Path | str | None = None
) -> str:
    return json.dumps(
        get_table_schema(tables, db_path=db_path), ensure_ascii=False
    )


def list_indexed_table_names(*, db_path: Path | str | None = None) -> list[str]:
    idx, _ = get_or_build_table_ddl_index(db_path=db_path)
    return list(idx["order"])
