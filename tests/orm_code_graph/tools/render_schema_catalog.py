#!/usr/bin/env python3
"""Render schema_catalog / S7 YAML into LLM-facing slim map (设计 §7.7).

Pure function module (migratable to production): returns str only — does NOT write files.
Disk snapshots for tests belong in test programs (e.g. test_render_schema_catalog.py).

Output: plain text with 【表目录】+【关系地图】+【使用规则】.
Source of truth is schema_catalog YAML (not ORM). Never emit YAML keys, JSON, or S3 DDL.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DEFAULT_YAML = _ROOT / "tests/orm_code_graph/models/schema_catalog.yml"
DEFAULT_DB = _ROOT / "tests/orm_code_graph/inventory_weekly.duckdb"

ROLE_ORDER = {
    "dim": 0,
    "fact": 1,
    "summary": 2,
    "trend": 3,
    "view": 4,
    "bridge": 5,
    "meta": 6,
}

# System-prompt framing: Mandatory SOP first, then catalogs (设计 §7.7).
SLIM_PREAMBLE = """\
【表与关系地图 (Schema Map)】
你当前处于局部切片的 SQL 编写模式。以下是合法的表空间与 JOIN 约束，请严格遵守以下 SOP 生成 SQL：

一、 核心执行规则 (Mandatory SOP)
1. 【表合法性】：所有 FROM / JOIN 的表名，必须且只能出自【表目录】。
2. 【JOIN 拓扑强约束】：
   - 所有的 JOIN 必须且只能使用【关系地图】中声明的关联条件。严禁根据字段名主观臆测 ON 条件。
   - **复合关联规则**：如果【关系地图】中某个 `name` 包含了多行列对（元组形式），在 JOIN ON 时**必须用 AND 同时连接所有列对**，绝对禁止漏写任何一对！
3. 【表类型选择策略 (Granularity Strategy)】：
   - **宏观/周度分析**（如周趋势、大类汇总、业代周报）：优先使用 `summary`、`trend` 或 `view` 类型的表，查询速度最快。
   - **下钻/细粒度分析**（如具体门店、具体 SKU、单笔投诉）：使用 `fact` 类型的表（如 `balances`）。
   - **快捷冗余键优先**：若事实表（如 `balances`）已包含冗余键 `owner_rep_id`，查询业代数据时**必须直接与 `people.person_id` 关联**，严禁通过 `stores` 表进行二次多余 JOIN。
"""

TABLE_SECTION_TITLE = "二、 表目录 (Table Catalog)"
REL_SECTION_TITLE = "三、 关系地图 (Relationship Map - 允许 JOIN 的唯一路径)"
TABLE_FORMAT_LINE = (
    "格式：table | 业务中文名 | 同义词/关键词 | 角色(role) | 类型(kind) | 主键(primary_key)"
)
REL_FORMAT_LINE = "格式：name | from_col -> to_col | cardinality | 业务含义/注意事项"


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


# Back-compat alias (internal / older call sites)
load_catalog = load_schema_catalog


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
) -> str:
    """Render slim map text for system injection (设计 §7.7)."""
    cat = load_schema_catalog(catalog)
    lines: list[str] = [SLIM_PREAMBLE.rstrip(), "", "---", ""]
    lines.append(TABLE_SECTION_TITLE)
    lines.append(TABLE_FORMAT_LINE)
    lines.append("")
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

    lines.extend(["", "---", "", REL_SECTION_TITLE, REL_FORMAT_LINE, ""])
    for r in _sorted_relationships(list(cat.get("relationships") or [])):
        rname = str(r.get("name") or "")
        ft = str(r.get("from_table") or "")
        tt = str(r.get("to_table") or "")
        card = str(r.get("cardinality") or "")
        role = str(r.get("role") or "")
        on_expr = _format_on_arrow(ft, tt, _normalize_on(r.get("on")))
        # LLM surface: no source=fk|business column
        lines.append(f"- {rname} | {on_expr} | {card} | {role}")

    return "\n".join(lines) + "\n"


def _est_tokens(text: str) -> int:
    from app.core.tokenizer import count_tokens

    return count_tokens(text)


def load_s7_from_db(db_path: Path) -> str:
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            "SELECT content FROM briefing_sections WHERE section_key='S7' LIMIT 1"
        ).fetchone()
        if not row:
            raise RuntimeError(f"missing S7 in {db_path}")
        return str(row[0])
    finally:
        con.close()


def load_s3_from_db(db_path: Path) -> str:
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            "SELECT content FROM briefing_sections WHERE section_key='S3' LIMIT 1"
        ).fetchone()
        if not row:
            raise RuntimeError(f"missing S3 in {db_path}")
        return str(row[0])
    finally:
        con.close()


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
    out.append("token≈mid = (CJK×1 + 非CJK÷4 与 chars/2.5) 均值；无 BPE 词表时的对照口径。")
    return "\n".join(out) + "\n"


def main() -> int:
    """CLI: print slim map to stdout only (no file I/O)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    p.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="DuckDB for --s7-db / --compare-s3",
    )
    p.add_argument(
        "--s7-db",
        action="store_true",
        help="Render from briefing_sections.S7 instead of --yaml",
    )
    p.add_argument("--compare-s3", action="store_true")
    p.add_argument("--include-description", action="store_true")
    p.add_argument("--max-synonyms", type=int, default=5)
    args = p.parse_args()

    if args.s7_db:
        src: Path | str = load_s7_from_db(args.db)
    else:
        if not args.yaml.is_file():
            raise SystemExit(f"missing yaml: {args.yaml}")
        src = args.yaml

    text = render_schema_catalog(
        src,
        include_description=args.include_description,
        max_synonyms=args.max_synonyms,
    )
    sys.stdout.write(text)
    if args.compare_s3:
        s3 = load_s3_from_db(args.db)
        sys.stderr.write("\n")
        sys.stderr.write(compare_with_s3(text, s3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
