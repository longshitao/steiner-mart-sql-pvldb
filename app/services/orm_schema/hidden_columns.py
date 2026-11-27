"""问数 schema 出口隐藏列。物理列仍在切片里，检索和 DDL 不交出列名。"""

from __future__ import annotations

import re
from typing import Any

# 饱满度问数已废。缩量仍直接读表，不经 schema 卡片。
HIDDEN_SCHEMA_COLUMNS = frozenset({"fullness_ratio"})

_HIDDEN_LINE = re.compile(r"^.*\bfullness_ratio\b.*(?:\r?\n|$)", re.I | re.M)
_HIDDEN_WORD = re.compile(r"\bfullness_ratio\b", re.I)


def hide_schema_ddl(text: str) -> str:
    """去掉紧凑 DDL / COMMENT 里点名隐藏列的行。"""
    if not text or not _HIDDEN_WORD.search(text):
        return text
    return _HIDDEN_LINE.sub("", text)


def column_hidden(name: str | None) -> bool:
    return (name or "").strip().lower() in HIDDEN_SCHEMA_COLUMNS


def scrub_schema_text(text: str | None) -> str | None:
    if text is None or not _HIDDEN_WORD.search(text):
        return text
    return "".join(
        ln for ln in text.splitlines(keepends=True) if not _HIDDEN_WORD.search(ln)
    )


def drop_hidden_column_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for hit in hits:
        if column_hidden(hit.get("column")):
            continue
        for key in ("snippet", "synonyms", "business_name"):
            val = hit.get(key)
            if isinstance(val, str):
                hit[key] = scrub_schema_text(val)
        kept.append(hit)
    return kept
