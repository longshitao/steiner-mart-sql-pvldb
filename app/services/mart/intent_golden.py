"""Attach retrieved golden SQL after intent lock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.services.orm_schema.golden_case_store import (
    HIT_MARKER,
    format_golden_hits,
    retrieve_golden_cases,
)


def attach_golden_if_locked(
    out: dict[str, Any],
    question: str,
    con: Any = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Append 【检索命中 · 金标】 to feedback when intent is locked and τ hits.

    ``con`` may be a DuckDB connection or a filesystem path (positional 3rd arg).
    Prefer an open connection.
    """
    if not out.get("intent_clear"):
        return out
    fb = str(out.get("feedback") or "")
    if HIT_MARKER in fb:
        return out

    path: Path | str | None = db_path
    conn: Any | None = None
    if con is not None and hasattr(con, "execute"):
        conn = con
    elif con is not None and path is None:
        path = con

    hits = retrieve_golden_cases(question, db_path=path, con=conn)
    block = format_golden_hits(hits)
    if not block:
        return out
    extra = "\n\n" + block
    out["feedback"] = fb + extra
    llm = out.get("llm")
    if isinstance(llm, dict):
        llm_fb = str(llm.get("feedback") or fb)
        if HIT_MARKER not in llm_fb:
            llm["feedback"] = llm_fb + extra
        llm["golden_sources"] = [h.get("source") for h in hits]
    out["golden_hits"] = hits
    return out
