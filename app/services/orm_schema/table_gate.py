"""SQL table / JOIN gates for query_duckdb_tool (before run_duckdb_query)."""
from __future__ import annotations

import re
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path
from typing import Any

from app.services.orm_schema.render_schema_catalog import load_schema_catalog

TABLE_GATE_STREAK_THRESHOLD = 2
_IDENT = r'(?:`[^`]+`|"[^"]+"|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_]*)'
_FROM_JOIN = re.compile(
    rf"\b(?:FROM|JOIN)\s+({_IDENT})(?:\s*\.\s*({_IDENT}))?",
    re.IGNORECASE,
)
_JOIN_ONLY = re.compile(
    rf"\bJOIN\s+({_IDENT})(?:\s*\.\s*({_IDENT}))?",
    re.IGNORECASE,
)
_CTE = re.compile(
    rf"(?:(?:\bWITH(?:\s+RECURSIVE)?\b|,)\s*)({_IDENT})\s+AS\s*\(",
    re.IGNORECASE,
)
_COMMENT = re.compile(r"/\*.*?\*/|--[^\n]*", re.DOTALL)
_STRING = re.compile(r"'(?:''|[^'])*'")


def load_catalog_table_names(catalog: Path | dict[str, Any] | str) -> set[str]:
    cat = load_schema_catalog(catalog)
    return {
        str(t.get("name") or "").strip()
        for t in (cat.get("tables") or [])
        if str(t.get("name") or "").strip()
    }


def _unquote(tok: str) -> str:
    s = tok.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"`[":
        return s[1:-1] if s[0] != "[" else s[1:-1]
    return s


def _scan_ident_tables(sql: str, pattern: re.Pattern[str]) -> list[str]:
    text = _STRING.sub("''", _COMMENT.sub(" ", sql or ""))
    ctes = {_unquote(m.group(1)).lower() for m in _CTE.finditer(text)}
    out: list[str] = []
    seen: set[str] = set()
    for m in pattern.finditer(text):
        rest = text[m.end() :].lstrip()
        if rest.startswith("("):
            continue
        name = _unquote(m.group(2) or m.group(1))
        key = name.lower()
        if not name or key in ctes or key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def extract_physical_tables(sql: str) -> list[str]:
    return _scan_ident_tables(sql, _FROM_JOIN)


def extract_join_physical_tables(sql: str) -> list[str]:
    """JOIN 目标表（含 CROSS/LEFT/INNER）。CTE 名剔除；FROM / 标量子查询的 FROM 不算。"""
    return _scan_ident_tables(sql, _JOIN_ONLY)


def _nearest(unknown: str, legal: list[str], n: int = 3) -> list[str]:
    hits = get_close_matches(unknown, legal, n=n, cutoff=0.45)
    if hits:
        return hits
    ranked = sorted(
        legal,
        key=lambda x: SequenceMatcher(None, unknown.lower(), x.lower()).ratio(),
        reverse=True,
    )
    return [x for x in ranked[:n] if SequenceMatcher(None, unknown.lower(), x.lower()).ratio() >= 0.3]


def check_table_gate(
    sql: str,
    legal: set[str],
    *,
    streak: int = 0,
) -> dict[str, Any] | None:
    """None = 放行。否则 TABLE_GATE 拒绝载荷（含累加后的 streak）。"""
    legal_l = {x.lower(): x for x in legal}
    unknown = [t for t in extract_physical_tables(sql) if t.lower() not in legal_l]
    if not unknown:
        return None
    nxt = int(streak) + 1
    names = list(legal)
    nearest: list[str] = []
    seen_n: set[str] = set()
    for u in unknown:
        for h in _nearest(u, names):
            if h not in seen_n:
                seen_n.add(h)
                nearest.append(h)
    fused = nxt > TABLE_GATE_STREAK_THRESHOLD
    if fused:
        action = "停止自愈：本切片没有该对象，不要再改表名重试。"
    else:
        action = "改用上列合法表名，或先调 search_table_schema 重新定表"
    detail = f"SQL 中的 {unknown[0]} 不在本切片表空间内"
    feedback = (
        f"【表名闸门】{detail}。nearest={nearest}。{action}"
        if not fused
        else f"【表名闸门·熔断】连续第 {nxt} 次非法表名。{detail}。{action}"
    )
    return {
        "ok": False,
        "stage": "TABLE_GATE",
        "error_type": "unknown_table",
        "detail": detail,
        "nearest": nearest,
        "action": action,
        "unknown_tables": unknown,
        "table_gate_streak": nxt,
        "feedback": feedback,
    }


def check_join_gate(sql: str, *, rjc_called: bool) -> dict[str, Any] | None:
    """None = 放行。对物理业务表的 JOIN（不含 CTE、slice_meta）且本轮未调闭包 → JOIN_GATE。"""
    joined = [t for t in extract_join_physical_tables(sql) if t.lower() != "slice_meta"]
    if not joined or rjc_called:
        return None
    phys = [t for t in extract_physical_tables(sql) if t.lower() != "slice_meta"]
    action = (
        "先调用 resolve_join_closure(seeds=T)，ON 只抄返回的 on_sql；"
        "slice_meta 用 CROSS JOIN，不要放进 seeds。"
        "UNION ALL / 标量子查询不算 JOIN。"
    )
    detail = f"物理 JOIN {joined} 未调用 resolve_join_closure"
    return {
        "ok": False,
        "stage": "JOIN_GATE",
        "error_type": "join_without_closure",
        "detail": detail,
        "tables": phys,
        "joined_tables": joined,
        "action": action,
        "feedback": f"【JOIN 闸门】{detail}。{action}",
    }
