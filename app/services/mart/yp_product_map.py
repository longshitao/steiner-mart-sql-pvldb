"""产品地图：过宽/过窄时给用户选可锁口径。只读 DuckDB，不读仓库 md。"""

from __future__ import annotations

from typing import Any

TOOL_NAME = "get_yp_product_map"
TOOL_DESCRIPTION = (
    "返回产品地图（可锁口径菜单）。仅当 intent_preprocess_tool "
    "反馈货维过宽/过窄并点名本工具时调用；把地图展示给用户请其改口。"
    "禁止用地图口号编 SQL，禁止把 dxx 当 WHERE。"
)

PD_KEY = "PDMAP"
PD_TITLE = "产品地图"
# 已发布库仍可能是 YPMAP；读认旧钥匙，写只写 PDMAP。
MAP_KEYS = (PD_KEY, "YPMAP", "YP_MAP", "MAP")
_MISSING = (
    "missing product map in DuckDB "
    "(briefing_sections section_key in PDMAP/YPMAP/YP_MAP/MAP, or product_map.content)"
)


def map_keys_sql() -> str:
    return ", ".join(f"'{k}'" for k in MAP_KEYS)


def get_yp_product_map(con: Any) -> str:
    """Return map body from DuckDB. Raises RuntimeError if the map is missing."""
    row = con.execute(
        f"""
        SELECT content FROM briefing_sections
        WHERE upper(section_key) IN ({map_keys_sql()})
        ORDER BY CASE upper(section_key) WHEN '{PD_KEY}' THEN 0 ELSE 1 END, seq ASC
        LIMIT 1
        """
    ).fetchone()
    if row and str(row[0] or "").strip():
        return str(row[0]).strip() + "\n"

    try:
        row = con.execute("SELECT content FROM product_map LIMIT 1").fetchone()
    except Exception:
        row = None
    if row and str(row[0] or "").strip():
        return str(row[0]).strip() + "\n"

    raise RuntimeError(_MISSING)
