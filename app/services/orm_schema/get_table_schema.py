"""get_table_schema — slice per-table compact DDL from briefing S3."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from app.services.orm_schema.get_full_schema_ddl import load_s3_content
from app.services.orm_schema.hidden_columns import hide_schema_ddl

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
_INDEX_CACHE: dict[str, dict[str, Any]] = {}


def _cache_key(*, con: Any | None = None, db_path: Path | str | None = None) -> str:
    if db_path is not None:
        return str(Path(db_path).resolve())
    if con is not None:
        try:
            row = con.execute("PRAGMA database_list").fetchone()
            if row and len(row) > 2 and row[2]:
                return str(Path(str(row[2])).resolve())
        except Exception:
            pass
        return f"con:{id(con)}"
    raise TypeError("get_table_schema requires con= or db_path=")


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
    """Parse S3 content into ordered per-object DDL chunks."""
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
        by_lower[key] = chunk
        order.append(name)
    if not by_lower:
        raise RuntimeError("S3 has no CREATE TABLE/VIEW statements")
    return {"by_lower": by_lower, "order": order, "body": body}


def get_or_build_table_ddl_index(
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Return (index, cache_hit)."""
    key = _cache_key(con=con, db_path=db_path)
    with _cache_lock:
        hit = _INDEX_CACHE.get(key)
        if hit is not None:
            return hit, True
    idx = parse_s3_table_ddl_index(load_s3_content(con=con, db_path=db_path))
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
    con: Any | None = None,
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
        idx, cache_hit = get_or_build_table_ddl_index(con=con, db_path=db_path)
    except TypeError:
        raise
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


def mark_slice_value_samples(ddl: str) -> str:
    """S3 的「本库取值」是整列样例，不是当前查询行。回包时改标，不改库内原文。"""
    return (ddl or "").replace("本库取值：", "整列样例（不是当前行）：")


def get_table_schema_text(
    tables: Any,
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> str:
    return json.dumps(
        get_table_schema(tables, con=con, db_path=db_path), ensure_ascii=False
    )


def list_indexed_table_names(
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> list[str]:
    idx, _ = get_or_build_table_ddl_index(con=con, db_path=db_path)
    return list(idx["order"])
