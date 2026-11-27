#!/usr/bin/env python3
"""get_full_schema_ddl — return briefing S3 compact DDL from orm DuckDB (§1.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.services.orm_schema.hidden_columns import hide_schema_ddl

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = _ROOT / "tests/orm_code_graph/inventory_weekly.duckdb"
TOOL_NAME = "get_full_schema_ddl"
TOOL_DESCRIPTION = (
    "仅当上一轮查库报错是缺表（找不到这张表）时，返回 briefing S3 全文紧凑 DDL。"
    "列不存在用 get_table_schema。禁止为对照整库结构调用本工具。"
)


def get_full_schema_ddl(*, db_path: Path | str | None = None) -> dict[str, Any]:
    """Load S3 content from orm inventory_weekly.duckdb."""
    import duckdb

    db = Path(db_path) if db_path else DEFAULT_DB
    if not db.is_file():
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "error": f"duckdb_missing:{db}",
            "feedback": f"【get_full_schema_ddl 失败】库不存在: {db}",
        }
    con = duckdb.connect(str(db), read_only=True)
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
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "error": "s3_missing",
            "feedback": "【get_full_schema_ddl 失败】briefing_sections 无 S3 内容",
        }
    content = hide_schema_ddl(str(row[0]))
    return {
        "ok": True,
        "tool": TOOL_NAME,
        "section_key": "S3",
        "chars": len(content),
        "content": content,
        "feedback": "【完整 Schema DDL · S3】已返回；请据此改写 SQL，勿把本工具当默认定表入口。",
    }


def get_full_schema_ddl_text(*, db_path: Path | str | None = None) -> str:
    """Tool-facing string (JSON)."""
    return json.dumps(get_full_schema_ddl(db_path=db_path), ensure_ascii=False)
