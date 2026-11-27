"""Runtime: init jieba userdict from DuckDB intent_lexicon winners."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

_CACHE: dict[str, Any] = {}
_POS_CACHE: dict[str, dict[str, str]] = {}

_POS_MAP = {
    "PER": "nr",
    "REP": "nr",
    "LOC": "ns",
    "DISTRICT": "ns",
    "ORG": "nt",
    "BRAND": "nt",
    "TIME": "t",
    "TIME_WEEK": "t",
    "TIME_REL": "t",
    "PRIOR_PERIOD": "t",
    "STORE": "nz",
    "PRODUCT": "nz",
    "CATALOG": "nz",
    "TABLE": "nz",
    "CLASS": "nz",
    "FIELD": "nz",
    "ID": "nz",
    "METRIC": "n",
    "TERM": "n",
    "INTENT": "v",
    "GBYL3": "n",
    "GBYL4": "n",
    "GBYL5": "n",
}


def _require_con(*, con: Any | None = None, db_path: Path | str | None = None) -> tuple[Any, bool]:
    if con is not None:
        return con, False
    if db_path is None:
        raise TypeError("jieba lexicon requires con= or db_path=")
    from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

    return open_readonly_counted(db_path), True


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
    raise TypeError("jieba lexicon requires con= or db_path=")


def map_pos(pos_hint: str | None, tag: str | None = None) -> str | None:
    if pos_hint:
        p = str(pos_hint).strip()
        if p in _POS_MAP:
            return _POS_MAP[p]
        if p in {
            "n",
            "v",
            "a",
            "nr",
            "ns",
            "nt",
            "nz",
            "t",
            "m",
            "q",
            "d",
            "p",
            "c",
            "u",
            "w",
            "f",
            "s",
            "vn",
            "an",
        }:
            return p
        if p.startswith("TIME"):
            return "t"
        if p.startswith("INTENT"):
            return "v"
    if tag:
        t = str(tag).strip()
        if t.startswith("CATALOG"):
            return "nz"
        return _POS_MAP.get(t)
    return None


def to_freq(effective_weight: float | None) -> int:
    w = float(effective_weight) if effective_weight is not None else 1.0
    return max(1000, int(1_000_000 * w))


def _lexicon_rows(con: Any) -> list[tuple[Any, ...]]:
    cols = {r[0] for r in con.execute("DESCRIBE intent_lexicon").fetchall()}
    if "effective_weight" in cols:
        return con.execute(
            """
            SELECT surface, effective_weight, pos_hint, tag
            FROM intent_lexicon ORDER BY surface
            """
        ).fetchall()
    return [
        (s, 1.0, p, t)
        for s, p, t in con.execute(
            "SELECT surface, pos_hint, tag FROM intent_lexicon ORDER BY surface"
        ).fetchall()
    ]


def export_jieba_userdict(
    db_path: Path | str | None = None,
    out_path: Path | None = None,
    *,
    con: Any | None = None,
) -> Path:
    c, own = _require_con(con=con, db_path=db_path)
    try:
        rows = _lexicon_rows(c)
    finally:
        if own:
            c.close()

    lines: list[str] = []
    for surface, ew, pos_hint, tag in rows:
        if not surface or any(ch.isspace() for ch in str(surface)):
            continue
        freq = to_freq(ew)
        pos = map_pos(pos_hint, tag)
        if pos:
            lines.append(f"{surface} {freq} {pos}")
        else:
            lines.append(f"{surface} {freq}")

    if out_path is None:
        fd, name = tempfile.mkstemp(prefix="jieba_userdict_", suffix=".txt")
        os.close(fd)
        out_path = Path(name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


_FALSE_GLUE_SPLITS: dict[str, tuple[tuple[str, str], ...]] = {
    "时查": (("时", "ng"), ("查", "v")),
    "时直": (("时", "ng"), ("直", "d")),
}


def _apply_force_splits(jieba_mod: Any) -> None:
    import jieba.posseg as pseg

    for glued, parts in _FALSE_GLUE_SPLITS.items():
        pair = tuple(p[0] for p in parts)
        for tok in (jieba_mod, getattr(pseg.dt, "tokenizer", None)):
            if tok is None:
                continue
            try:
                tok.suggest_freq(pair, True)
                tok.del_word(glued)
            except Exception:
                pass


def load_lex_pos_overlay(
    db_path: Path | str | None = None,
    *,
    con: Any | None = None,
    force: bool = False,
) -> dict[str, str]:
    """surface → jieba POS from intent_lexicon (authoritative over posseg HMM)."""
    key = _cache_key(con=con, db_path=db_path)
    if not force and key in _POS_CACHE:
        return _POS_CACHE[key]
    c, own = _require_con(con=con, db_path=db_path)
    try:
        rows = c.execute("SELECT surface, pos_hint, tag FROM intent_lexicon").fetchall()
    finally:
        if own:
            c.close()
    overlay: dict[str, str] = {}
    for surface, pos_hint, tag in rows:
        pos = map_pos(pos_hint, tag)
        if surface and pos:
            overlay[str(surface)] = pos
    _POS_CACHE[key] = overlay
    return overlay


def init_jieba(
    db_path: Path | str | None = None,
    *,
    con: Any | None = None,
    force: bool = False,
) -> Any:
    """Load jieba userdict from DuckDB; return jieba module (singleton per db)."""
    import jieba

    key = _cache_key(con=con, db_path=db_path)
    if not force and key in _CACHE:
        return _CACHE[key]
    path = export_jieba_userdict(db_path=db_path, con=con)
    if force:
        jieba.initialize()
        _POS_CACHE.pop(key, None)
    jieba.load_userdict(str(path))
    _apply_force_splits(jieba)
    load_lex_pos_overlay(db_path=db_path, con=con, force=True)
    _CACHE[key] = jieba
    return jieba


def tokenize(
    text: str,
    db_path: Path | str | None = None,
    *,
    con: Any | None = None,
) -> tuple[list[str], list[str]]:
    """Return (words, tags) via jieba.posseg after loading userdict."""
    import jieba.posseg as pseg

    init_jieba(db_path=db_path, con=con)
    overlay = load_lex_pos_overlay(db_path=db_path, con=con)
    words: list[str] = []
    tags: list[str] = []
    for w, t in pseg.cut(str(text)):
        w, t = str(w), str(t)
        if not w.strip():
            continue
        if w in _FALSE_GLUE_SPLITS:
            for pw, pt in _FALSE_GLUE_SPLITS[w]:
                words.append(pw)
                tags.append(overlay.get(pw, pt))
            continue
        words.append(w)
        tags.append(overlay.get(w, t))
    return words, tags


def tokenize_bare(text: str) -> tuple[list[str], list[str]]:
    """jieba without our userdict (contrast). Uses a fresh Tokenizer."""
    import jieba

    tok = jieba.Tokenizer()
    words = [w for w in tok.cut(str(text)) if str(w).strip()]
    return words, ["x"] * len(words)


export_lac_custom_from_db = export_jieba_userdict
init_lac = init_jieba
init_tokenizer = init_jieba
