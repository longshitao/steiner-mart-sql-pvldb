#!/usr/bin/env python3
"""Runtime: init jieba userdict from DuckDB intent_lexicon winners (§6.3.1).

Userdict line: ``surface freq pos`` where
freq = max(1000, int(1_000_000 * effective_weight)).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import duckdb

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "inventory_weekly.duckdb"
_CACHE: dict[str, Any] = {}
_POS_CACHE: dict[str, dict[str, str]] = {}

# business / legacy tags → jieba POS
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


def map_pos(pos_hint: str | None, tag: str | None = None) -> str | None:
    if pos_hint:
        p = str(pos_hint).strip()
        if p in _POS_MAP:
            return _POS_MAP[p]
        # already jieba-like
        if p in {"n", "v", "a", "nr", "ns", "nt", "nz", "t", "m", "q", "d", "p", "c", "u", "w", "f", "s", "vn", "an"}:
            return p
        if p.startswith("TIME"):
            return "t"
        if p.startswith("INTENT"):
            return "v"
    if tag:
        return _POS_MAP.get(str(tag).strip())
    return None


def to_freq(effective_weight: float | None) -> int:
    w = float(effective_weight) if effective_weight is not None else 1.0
    return max(1000, int(1_000_000 * w))


def export_jieba_userdict(db_path: Path, out_path: Path | None = None) -> Path:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cols = {r[0] for r in con.execute("DESCRIBE intent_lexicon").fetchall()}
        if "effective_weight" in cols:
            rows = con.execute(
                """
                SELECT surface, effective_weight, pos_hint, tag
                FROM intent_lexicon ORDER BY surface
                """
            ).fetchall()
        else:
            rows = [
                (s, 1.0, p, t)
                for s, p, t in con.execute(
                    "SELECT surface, pos_hint, tag FROM intent_lexicon ORDER BY surface"
                ).fetchall()
            ]
    finally:
        con.close()

    lines: list[str] = []
    for surface, ew, pos_hint, tag in rows:
        if not surface or any(ch.isspace() for ch in str(surface)):
            # jieba userdict is whitespace-separated; skip spaces in surface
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


# posseg HMM occasionally glues function-word + verb (not in userdict).
# Force-split after cut; also suggest_freq on the plain tokenizer for jieba.cut.
_FALSE_GLUE_SPLITS: dict[str, tuple[tuple[str, str], ...]] = {
    "时查": (("时", "ng"), ("查", "v")),
    "时直": (("时", "ng"), ("直", "d")),
}


def _apply_force_splits(jieba_mod) -> None:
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


def load_lex_pos_overlay(db_path: Path | None = None, *, force: bool = False) -> dict[str, str]:
    """surface → jieba POS from intent_lexicon (authoritative over posseg HMM)."""
    db = Path(db_path) if db_path else _DEFAULT_DB
    key = str(db.resolve())
    if not force and key in _POS_CACHE:
        return _POS_CACHE[key]
    con = duckdb.connect(str(db), read_only=True)
    try:
        rows = con.execute("SELECT surface, pos_hint, tag FROM intent_lexicon").fetchall()
    finally:
        con.close()
    overlay: dict[str, str] = {}
    for surface, pos_hint, tag in rows:
        pos = map_pos(pos_hint, tag)
        if surface and pos:
            overlay[str(surface)] = pos
    _POS_CACHE[key] = overlay
    return overlay


def init_jieba(db_path: Path | None = None, *, force: bool = False):
    """Load jieba userdict from DuckDB; return jieba module (singleton per db)."""
    import jieba

    db = Path(db_path) if db_path else _DEFAULT_DB
    key = str(db.resolve())
    if not force and key in _CACHE:
        return _CACHE[key]
    path = export_jieba_userdict(db)
    # fresh dictionary for force reload
    if force:
        jieba.initialize()
        _POS_CACHE.pop(key, None)
    jieba.load_userdict(str(path))
    _apply_force_splits(jieba)
    load_lex_pos_overlay(db, force=True)
    _CACHE[key] = jieba
    return jieba


def tokenize(text: str, db_path: Path | None = None) -> tuple[list[str], list[str]]:
    """Return (words, tags) via jieba.posseg after loading userdict.

    Boundary from jieba; POS for lexicon surfaces overwritten by ``pos_hint``
    (posseg HMM otherwise may keep e.g. 个 as ``m`` despite userdict ``q``).
    """
    import jieba.posseg as pseg

    init_jieba(db_path)
    overlay = load_lex_pos_overlay(db_path)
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
    import jieba.posseg as pseg

    tok = jieba.Tokenizer()
    # posseg uses default tokenizer; cut with plain jieba Tokenizer for words
    words = [w for w in tok.cut(str(text)) if str(w).strip()]
    # tags unknown in bare cut — fill 'x'
    return words, ["x"] * len(words)


# aliases for gradual migration
export_lac_custom_from_db = export_jieba_userdict  # type: ignore[misc]
init_lac = init_jieba
init_tokenizer = init_jieba
