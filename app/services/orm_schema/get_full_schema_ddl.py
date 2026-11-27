"""get_full_schema_ddl — 整份 S3 紧凑 DDL。只做缺表兜底，不是定表入口。

定表定列的正路是 search_table_schema（按业务词找表）和 get_table_schema（表名已经
锁定时拉这一张表的列）。S3 是库里全部表的 DDL，一次塞进对话又长又慢，还会把已经
命中的卡片挤掉。旧说明写成「缺表或需对照完整库表结构」，模型在表名已知时也会来拉
整份，例如拜访明细已经锁定 visit_event，只是检索没展开 event_date。

因此本工具只在上一轮 query_duckdb 报「找不到这张表」时才允许调用（Referenced table
… not found，或 Table … does not exist）。那种错说明写出的表名不在切片里，卡片对不上，
才需要看全库有哪些表。列不存在、语法错、JOIN 错都不是缺表，应改走 get_table_schema
或直接改 SQL，禁止为了对照结构调用本工具。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.services.orm_schema.hidden_columns import hide_schema_ddl

TOOL_NAME = "get_full_schema_ddl"
# 这段会原样进工具列表。写宽了（「或对照整库」）模型就会在表已知时调用。
TOOL_DESCRIPTION = (
    "仅当上一轮查库报错是缺表（找不到这张表）时，返回 briefing S3 全文紧凑 DDL。"
    "列不存在用 get_table_schema。禁止为对照整库结构调用本工具。"
)


def _require_con(*, con: Any | None = None, db_path: Path | str | None = None) -> tuple[Any, bool]:
    if con is not None:
        return con, False
    if db_path is None:
        raise TypeError("get_full_schema_ddl requires con= or db_path=")
    from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

    return open_readonly_counted(db_path), True


def load_s3_content(*, con: Any | None = None, db_path: Path | str | None = None) -> str:
    """Load briefing_sections S3 text from DuckDB. Raises if missing."""
    c, own = _require_con(con=con, db_path=db_path)
    try:
        row = c.execute(
            """
            SELECT content FROM briefing_sections
            WHERE upper(section_key)='S3'
            ORDER BY seq ASC
            LIMIT 1
            """
        ).fetchone()
    finally:
        if own:
            c.close()
    if not row or not str(row[0] or "").strip():
        raise RuntimeError("briefing_sections missing S3 in DuckDB")
    return str(row[0])


def get_full_schema_ddl(
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """返回整份 S3。调用方必须已经确认是缺表；本函数不再做第二次判断。"""
    try:
        content = load_s3_content(con=con, db_path=db_path)
    except TypeError:
        raise
    except Exception as e:
        err = str(e)
        if "missing S3" in err:
            return {
                "ok": False,
                "tool": TOOL_NAME,
                "error": "s3_missing",
                "feedback": "【get_full_schema_ddl 失败】briefing_sections 无 S3 内容",
            }
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "error": err,
            "feedback": f"【get_full_schema_ddl 失败】{e}",
        }
    content = hide_schema_ddl(content)
    return {
        "ok": True,
        "tool": TOOL_NAME,
        "section_key": "S3",
        "chars": len(content),
        "content": content,
        "feedback": "【完整 Schema DDL · S3】已返回；请据此改写 SQL，勿把本工具当默认定表入口。",
    }


def get_full_schema_ddl_text(
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> str:
    return json.dumps(get_full_schema_ddl(con=con, db_path=db_path), ensure_ascii=False)
