"""Render schema_catalog / S7 YAML into LLM-facing slim map.

Pure function: returns str only — does NOT write files.
Source of truth is schema_catalog YAML text (DuckDB briefing_sections S7).
Never emit YAML keys, JSON, or S3 DDL.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROLE_ORDER = {
    "dim": 0,
    "fact": 1,
    "summary": 2,
    "trend": 3,
    "view": 4,
    "bridge": 5,
    "meta": 6,
}

_GRAIN_SOP = """\
3. 【表类型选择策略 (Granularity Strategy)】：
   - **宏观/周度分析**（如周趋势、大类汇总、业代周报）：优先使用 `summary`、`trend` 或 `view` 类型的表，查询速度最快。
   - **下钻/细粒度分析**（如具体门店、具体 SKU、单笔投诉）：使用 `fact` 类型的表。
   - **快捷冗余键优先**：若事实表已包含冗余键，查询时**必须直接关联**，严禁二次多余 JOIN。
"""

_JOIN_SOP_MAP = """\
2. 【JOIN 拓扑强约束】：
   - 所有的 JOIN 必须且只能使用【关系地图】中声明的关联条件。严禁根据字段名主观臆测 ON 条件。
   - **复合关联规则**：如果【关系地图】中某个 `name` 包含了多行列对（元组形式），在 JOIN ON 时**必须用 AND 同时连接所有列对**，绝对禁止漏写任何一对！
"""

_JOIN_SOP_CLOSURE = """\
2. 【JOIN 拓扑强约束】：
   - 仅当 SQL 含对物理业务表的 JOIN（不含 `slice_meta`、不含只 JOIN CTE）时，必须先调 `resolve_join_closure(seeds=T)`。UNION ALL / 标量子查询 / 多 CTE 独立出数不算 JOIN。`slice_meta` 用 CROSS JOIN，不进 seeds。
   - ON 只能抄返回的 `on_sql`（可左右互换）。`unique` 用 edges；`ambiguous` 按意图选且仅选一条 candidate；`failed` 禁止硬编 JOIN。
"""


_TABLE_SOP_CATALOG = (
    "1. 【表合法性】：所有 FROM / JOIN 的表名，必须且只能出自【表目录】。\n"
)
_TABLE_SOP_SEARCH = (
    "1. 【表合法性】：所有 FROM / JOIN 的表名，必须且只能出自本轮 "
    "`search_table_schema` / `get_table_schema` 返回。禁止凭记忆写表名。\n"
)


def _preamble(*, include_rels: bool, include_tables: bool) -> str:
    join = _JOIN_SOP_MAP if include_rels else _JOIN_SOP_CLOSURE
    table = _TABLE_SOP_CATALOG if include_tables else _TABLE_SOP_SEARCH
    return (
        "【表与关系地图 (Schema Map)】\n"
        "你当前处于局部切片的 SQL 编写模式。以下是合法的表空间与 JOIN 约束，请严格遵守以下 SOP 生成 SQL：\n"
        "\n"
        "一、 核心执行规则 (Mandatory SOP)\n"
        f"{table}{join}{_GRAIN_SOP}"
    )


SLIM_PREAMBLE = _preamble(include_rels=False, include_tables=False)
SLIM_PREAMBLE_WITH_RELS = _preamble(include_rels=True, include_tables=True)

TABLE_SECTION_TITLE = "二、 表目录 (Table Catalog)"
REL_SECTION_TITLE = "三、 关系地图 (Relationship Map - 允许 JOIN 的唯一路径)"
TABLE_FORMAT_LINE = (
    "格式：table | 业务中文名 | 同义词/关键词 | 角色(role) | 类型(kind) | 主键(primary_key)"
)
REL_FORMAT_LINE = "格式：name | from_col -> to_col | cardinality | 业务含义/注意事项"


def _require_con(*, con: Any | None = None, db_path: Path | str | None = None) -> tuple[Any, bool]:
    if con is not None:
        return con, False
    if db_path is None:
        raise TypeError("require con= or db_path=; no default DuckDB path")
    from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

    return open_readonly_counted(db_path), True


def load_s7_yaml_text(*, con: Any | None = None, db_path: Path | str | None = None) -> str:
    """Load briefing_sections S7 YAML text from DuckDB."""
    c, own = _require_con(con=con, db_path=db_path)
    try:
        row = c.execute(
            """
            SELECT content FROM briefing_sections
            WHERE upper(section_key)='S7'
            ORDER BY seq ASC
            LIMIT 1
            """
        ).fetchone()
    finally:
        if own:
            c.close()
    if not row or not str(row[0] or "").strip():
        raise RuntimeError("briefing_sections missing S7 YAML in DuckDB")
    return str(row[0])


def load_schema_catalog(catalog: Path | dict[str, Any] | str) -> dict[str, Any]:
    """Accept file path, already-parsed dict, or YAML text (e.g. S7.content)."""
    if isinstance(catalog, dict):
        data = catalog
    elif isinstance(catalog, Path):
        data = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    elif isinstance(catalog, str):
        p = Path(catalog)
        if len(catalog) < 512 and p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(catalog)
    else:
        raise TypeError(f"unsupported catalog type: {type(catalog)!r}")

    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("catalog invalid or schema_version != 1")
    if "tables" not in data or "relationships" not in data:
        raise ValueError("catalog missing tables/relationships")
    return data


load_catalog = load_schema_catalog


def load_schema_catalog_from_con(con: Any) -> dict[str, Any]:
    return load_schema_catalog(load_s7_yaml_text(con=con))


def _synonyms_text(synonyms: list[Any] | None, max_synonyms: int) -> str:
    items = [str(x).strip() for x in (synonyms or []) if str(x).strip()]
    return ",".join(items[: max(0, max_synonyms)])


def _sorted_tables(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        tables,
        key=lambda t: (
            ROLE_ORDER.get(str(t.get("role") or ""), 99),
            str(t.get("name") or ""),
        ),
    )


def _sorted_relationships(rels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rels,
        key=lambda r: (
            0 if r.get("source") == "fk" else 1,
            str(r.get("name") or ""),
        ),
    )


def _normalize_on(on: Any) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in on or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid on pair: {item!r}")
        pairs.append((str(item[0]), str(item[1])))
    if not pairs:
        raise ValueError("relationship.on must be non-empty")
    return pairs


def _format_on_arrow(from_table: str, to_table: str, pairs: list[tuple[str, str]]) -> str:
    """Single-line ON: `a.x -> b.y` or `(a.x, a.z) -> (b.y, b.w)` for composites."""
    if len(pairs) == 1:
        a, b = pairs[0]
        return f"{from_table}.{a} -> {to_table}.{b}"
    left = ", ".join(f"{from_table}.{a}" for a, _ in pairs)
    right = ", ".join(f"{to_table}.{b}" for _, b in pairs)
    return f"({left}) -> ({right})"


def render_schema_catalog(
    catalog: Path | dict[str, Any] | str,
    *,
    include_description: bool = False,
    max_synonyms: int = 5,
    include_rels: bool = False,
    include_tables: bool = False,
) -> str:
    """Render slim map for system injection. Default is SOP only (no catalog, no rels)."""
    cat = load_schema_catalog(catalog)
    preamble = _preamble(include_rels=include_rels, include_tables=include_tables)
    lines: list[str] = [preamble.rstrip()]
    if include_tables:
        lines.extend(["", "---", "", TABLE_SECTION_TITLE, TABLE_FORMAT_LINE, ""])
        for t in _sorted_tables(list(cat.get("tables") or [])):
            name = str(t.get("name") or "")
            biz = str(t.get("business_name") or name)
            syn = _synonyms_text(t.get("synonyms"), max_synonyms)
            role = str(t.get("role") or "")
            kind = str(t.get("kind") or "table")
            pk = "+".join(str(c) for c in (t.get("primary_key") or []))
            lines.append(f"- {name} | {biz} | {syn} | {role} | {kind} | {pk}")
            if include_description:
                desc = str(t.get("description") or "").strip()
                if desc:
                    one = " ".join(desc.split())
                    lines.append(f"  · {one}")

    if include_rels:
        lines.extend(["", "---", "", REL_SECTION_TITLE, REL_FORMAT_LINE, ""])
        for r in _sorted_relationships(list(cat.get("relationships") or [])):
            rname = str(r.get("name") or "")
            ft = str(r.get("from_table") or "")
            tt = str(r.get("to_table") or "")
            card = str(r.get("cardinality") or "")
            role = str(r.get("role") or "")
            on_expr = _format_on_arrow(ft, tt, _normalize_on(r.get("on")))
            lines.append(f"- {rname} | {on_expr} | {card} | {role}")

    return "\n".join(lines) + "\n"


def _est_tokens(text: str) -> int:
    from app.core.tokenizer import count_tokens

    return count_tokens(text)


def compare_with_s3(slim: str, s3: str) -> str:
    rows = [
        ("S3 DDL", s3),
        ("瘦地图 render(S7)", slim),
    ]
    out = ["=== S3 vs 瘦地图（实测）==="]
    out.append(
        f"{'artifact':<22} {'chars':>7} {'utf8B':>7} {'lines':>6} {'tok≈mid':>8} {'vsS3':>8}"
    )
    s3_tok = _est_tokens(s3)
    for name, text in rows:
        tok = _est_tokens(text)
        out.append(
            f"{name:<22} {len(text):7} {len(text.encode()):7} "
            f"{text.count(chr(10)) + (0 if text.endswith(chr(10)) else 1):6} "
            f"{tok:8} {tok / s3_tok:7.1%}"
        )
    saved = s3_tok - _est_tokens(slim)
    out.append(
        f"节省 ≈ {saved} tokens ({saved / s3_tok:.0%}); "
        f"chars 瘦/S3 = {len(slim) / len(s3):.1%}"
    )
    return "\n".join(out) + "\n"
