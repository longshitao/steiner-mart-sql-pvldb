"""Compile a BIRD SQLite snapshot into full SteinerMart ORM & DuckDB artifacts.

Follows the exact compile-time SteinerMart pipeline:
  1. Extract SQLite physical schema, PK/FK graph, official BIRD static schema docs
     (``dev_tables.json`` + ``database_description/*.csv`` when present), and
     deterministic column value samples (low-cardinality enums & format examples).
  2. Generate an inspectable Python Declarative ORM module (``orm_models/*_models.py``)
     as the compile-time Single Source of Truth (SSOT).
  3. Extract ``schema_catalog.yml`` (``S7``) from ORM mappers with structural table
     roles (``dim`` / ``fact`` / ``summary``), ``can_drive``, ``wormhole`` flags on
     ``metric_*`` bridges, and ``pair_with`` links on parallel unlabeled FKs.
  4. Render ``S3`` compact annotated DDL compatible with frozen ``get_table_schema``
     and ``get_full_schema_ddl``.
  5. Build layered ``intent_lexicon`` (``L3`` enum literals + ``L4`` ORM symbols)
     and 3-tier strictly disjoint ``orm_search_card`` (``5:2:1`` BM25F) with
     Dual-View negation stripping (``Psi_neg``) and English stopword filtering.
  6. Seed full ``briefing_sections`` (``S2``, ``SBIZ``, ``S3``, ``S4``, ``S5``, ``S7``).

Strictly database-level & question-independent: never reads ``dev.json`` questions,
``evidence``, or ``gold_sql``.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib.util
import json
import keyword
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import duckdb
import yaml

from app.services.orm_schema.fts_field_weights import create_fts_index_sql
from app.services.orm_schema.fts_stopwords import keep_fts_token
from app.services.orm_schema.negation_strip import _drop_negated_for_fts
from benchmarks.bird_mart_aug.real_bird_batch1 import (
    _effective_pk_cols,
    _primary_key_cols,
    _resolve_sqlite_table_name,
    foreign_keys,
    list_user_tables,
)

DEFAULT_BIRD_ROOTS: tuple[Path, ...] = (
    Path.home() / "data" / "bird" / "dev_20240627",
    Path.home() / "data" / "bird",
)

# Comprehensive English function words & NL question boilerplate.
# Real schema words (order, date, status, name, type, time, year, count, points,
# code, rate, ratio, amount, balance, score, rank, position, result, match) stay!
ENGLISH_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "for",
        "to",
        "and",
        "or",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "with",
        "from",
        "by",
        "that",
        "this",
        "these",
        "those",
        "there",
        "here",
        "their",
        "theirs",
        "them",
        "they",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "it",
        "its",
        "as",
        "at",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "above",
        "below",
        "between",
        "through",
        "during",
        "before",
        "after",
        "without",
        "within",
        "across",
        "among",
        "against",
        "around",
        "towards",
        "toward",
        "does",
        "do",
        "did",
        "doing",
        "done",
        "not",
        "no",
        "nor",
        "any",
        "some",
        "what",
        "which",
        "where",
        "when",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "many",
        "much",
        "more",
        "most",
        "less",
        "least",
        "few",
        "fewer",
        "show",
        "list",
        "find",
        "give",
        "get",
        "return",
        "tell",
        "calculate",
        "compute",
        "identify",
        "provide",
        "display",
        "me",
        "please",
        "all",
        "each",
        "every",
        "per",
        "than",
        "then",
        "about",
        "both",
        "either",
        "neither",
        "but",
        "if",
        "so",
        "such",
        "only",
        "also",
        "just",
        "very",
        "too",
        "quite",
        "same",
        "other",
        "others",
        "another",
        "own",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "having",
        "you",
        "your",
        "yours",
        "we",
        "us",
        "our",
        "ours",
        "i",
        "my",
        "mine",
        "up",
        "down",
        "out",
        "off",
        "again",
        "further",
        "once",
        "belong",
        "belongs",
        "belonging",
        "refer",
        "refers",
        "referred",
        "unique",
        "identifying",
        "identifies",
        "number",
        "numbers",
        "record",
        "records",
        "table",
        "tables",
        "column",
        "columns",
        "database",
        "field",
        "fields",
        "eg",
        "etc",
        "ie",
    }
)

# Schema-level hand-crafted synonym lexicon intentionally left empty so that
# external benchmark runs rely strictly on database identifiers, official schema
# descriptions, and generic English morphology (zero benchmark-specific vocabulary).
SCHEMA_SYNONYM_LEXICON: dict[str, tuple[str, ...]] = {}

SQLITE_RESERVED_WORDS = frozenset(
    {
        "abort",
        "action",
        "add",
        "after",
        "all",
        "alter",
        "always",
        "analyze",
        "and",
        "as",
        "asc",
        "attach",
        "autoincrement",
        "before",
        "begin",
        "between",
        "by",
        "cascade",
        "case",
        "cast",
        "check",
        "collate",
        "column",
        "commit",
        "conflict",
        "constraint",
        "create",
        "cross",
        "current",
        "current_date",
        "current_time",
        "current_timestamp",
        "database",
        "default",
        "deferrable",
        "deferred",
        "delete",
        "desc",
        "detach",
        "distinct",
        "do",
        "drop",
        "each",
        "else",
        "end",
        "escape",
        "except",
        "exclude",
        "exclusive",
        "exists",
        "explain",
        "fail",
        "filter",
        "first",
        "following",
        "for",
        "foreign",
        "from",
        "full",
        "generated",
        "glob",
        "group",
        "groups",
        "having",
        "if",
        "ignore",
        "immediate",
        "in",
        "index",
        "indexed",
        "initially",
        "inner",
        "insert",
        "instead",
        "intersect",
        "into",
        "is",
        "isnull",
        "join",
        "key",
        "last",
        "left",
        "like",
        "limit",
        "match",
        "materialized",
        "natural",
        "no",
        "not",
        "nothing",
        "notnull",
        "null",
        "nulls",
        "of",
        "offset",
        "on",
        "or",
        "order",
        "others",
        "outer",
        "over",
        "partition",
        "plan",
        "pragma",
        "preceding",
        "primary",
        "query",
        "raise",
        "range",
        "recursive",
        "references",
        "regexp",
        "reindex",
        "release",
        "rename",
        "replace",
        "restrict",
        "returning",
        "right",
        "rollback",
        "row",
        "rows",
        "savepoint",
        "select",
        "set",
        "table",
        "temp",
        "temporary",
        "then",
        "ties",
        "to",
        "transaction",
        "trigger",
        "unbounded",
        "union",
        "unique",
        "update",
        "using",
        "vacuum",
        "values",
        "view",
        "virtual",
        "when",
        "where",
        "window",
        "with",
        "without",
    }
)

_EN_PROHIBIT = re.compile(
    r"(?i)\b(?:do\s+not|don't|not\s+use|never\s+use|not\s+for|not\s+useful)\b[^.;；]*"
)
_SPLIT = re.compile(r"[\s,，、;/|?()\[\]{}:]+")
_TOKEN = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")
_CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_SIMPLE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

LAYER_WEIGHT = {
    "L0": 1.0,
    "L1": 1.2,
    "L2": 1.5,
    "L3": 1.8,
    "L4": 2.0,
}


def orm_duck_path(sqlite_path: Path) -> Path:
    return sqlite_path.with_name(sqlite_path.stem + "_orm.duckdb")


def orm_models_path(duck_path: Path) -> Path:
    return duck_path.parent / "orm_models" / f"{duck_path.stem}_models.py"


def orm_catalog_yaml_path(duck_path: Path) -> Path:
    return duck_path.with_name(duck_path.stem + "_catalog.yml")


def _quote_sql_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _lex_id(surface: str) -> str:
    return hashlib.sha1(surface.encode("utf-8")).hexdigest()[:16]


def is_stopword(token: str) -> bool:
    text = (token or "").strip().lower()
    if not text:
        return True
    if text in ENGLISH_FTS_STOPWORDS:
        return True
    return not keep_fts_token(text)


def split_camel_and_snake(text: str) -> list[str]:
    """Split ``driverStandings`` or ``away_team_api_id`` into lowercase word pieces."""
    if not text:
        return []
    decamel = _CAMEL_1.sub(r"\1 \2", _CAMEL_2.sub(r"\1 \2", str(text)))
    out: list[str] = []
    for piece in re.split(r"[^A-Za-z0-9\u4e00-\u9fff]+", decamel):
        low = piece.strip().lower()
        if low:
            out.append(low)
    return out


def morphological_variants(word: str) -> list[str]:
    """Lightweight deterministic singular/plural variants for ``stemmer='none'`` FTS."""
    w = (word or "").strip().lower()
    if len(w) < 3 or not w.isalpha() or is_stopword(w):
        return []
    forms: list[str] = []
    if w.endswith("ies") and len(w) > 4:
        forms.append(w[:-3] + "y")
    elif w.endswith("ses") or w.endswith("xes") or w.endswith("ches") or w.endswith("shes"):
        forms.append(w[:-2])
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        forms.append(w[:-1])
    else:
        if w.endswith("y") and len(w) > 3 and w[-2] not in "aeiou":
            forms.append(w[:-1] + "ies")
        elif w.endswith(("s", "x", "ch", "sh")):
            forms.append(w + "es")
        else:
            forms.append(w + "s")
    return [f for f in forms if f != w and len(f) >= 2 and not is_stopword(f)]


def comment_index_text(raw: str | None) -> str:
    """Drop Chinese and English prohibition clauses before FTS sees the comment (Psi_neg)."""
    text = _drop_negated_for_fts(raw or "")
    text = _EN_PROHIBIT.sub(" ", text)
    kept: list[str] = []
    for chunk in re.split(r"[;；\n]", text):
        piece = chunk.strip()
        if not piece or re.search(
            r"(?i)\b(?:do\s+not|don't|not\s+use|never\s+use|not\s+for|not\s+useful)\b",
            piece,
        ):
            continue
        kept.append(piece)
    return " ".join(kept)


def content_tokens(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN.finditer(text or ""):
        raw_tok = match.group(0)
        for tok in [raw_tok.lower(), *split_camel_and_snake(raw_tok)]:
            if tok in seen or is_stopword(tok) or len(tok) < 2:
                continue
            seen.add(tok)
            out.append(tok)
    return out


def ident_tokens(*names: str) -> list[str]:
    """Keep full identifiers intact; split camelCase & snake_case and drop stopwords."""
    out: list[str] = []
    seen: set[str] = set()

    def add(token: str, *, force: bool) -> None:
        tok = token.strip().lower()
        if not tok or tok in seen or not _TOKEN.fullmatch(tok):
            return
        if not force and (is_stopword(tok) or len(tok) < 2):
            return
        seen.add(tok)
        out.append(tok)

    for name in names:
        if not name:
            continue
        raw = str(name).strip()
        if not raw:
            continue
        if _TOKEN.fullmatch(raw.replace(".", "_")):
            add(raw, force=True)
        if "." in raw:
            left, right = raw.split(".", 1)
            add(left, force=True)
            add(right, force=True)
        for part in split_camel_and_snake(raw):
            if part and part != raw.lower():
                add(part, force=False)
            elif " " in raw:
                add(part, force=False)
    return out


def filter_query_tokens(query: str, keep_idents: set[str] | None = None) -> str:
    """Clean a model search query: drop stopwords, expand camelCase & singular/plural roots.

    A token that is itself a table or column name is always kept.
    """
    keep = {item.lower() for item in (keep_idents or set())}
    out: list[str] = []
    seen: set[str] = set()

    def push(tok: str, *, allow_stop: bool = False) -> None:
        low = tok.strip().lower()
        if not low or low in seen:
            return
        if not allow_stop and low not in keep and is_stopword(low):
            return
        seen.add(low)
        out.append(low)

    for part in _SPLIT.split(query or ""):
        tok = part.strip().strip("\"'`.,;!?")
        if not tok:
            continue
        low = tok.lower()
        if low in keep:
            push(low, allow_stop=True)
        elif not is_stopword(low):
            push(low)
        for sub in split_camel_and_snake(tok):
            if sub != low:
                push(sub)
            for morph in morphological_variants(sub):
                push(morph)
        for morph in morphological_variants(low):
            push(morph)
    return " ".join(out)


def schema_idents(duck_path: Path) -> set[str]:
    con = duckdb.connect(str(duck_path), read_only=True)
    try:
        rows = con.execute("SELECT table_name, column_name FROM orm_search_card").fetchall()
    finally:
        con.close()
    names: set[str] = set()
    for table_name, column_name in rows:
        if table_name:
            names.add(str(table_name).lower())
        if column_name:
            names.add(str(column_name).lower())
    return names


def _infer_db_id_and_bird_root(
    sqlite_path: Path, bird_root: Path | None = None
) -> tuple[str, Path | None]:
    stem = sqlite_path.stem
    for suffix in ("_original", "_hybrid"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    candidates: list[Path] = []
    if bird_root is not None:
        candidates.extend([bird_root, bird_root.parent])
    # Check relative to sqlite_path first (e.g. .../dev_databases/<db_id>/<db_id>.sqlite)
    candidates.extend([sqlite_path.parent.parent.parent, sqlite_path.parent.parent, sqlite_path.parent])
    candidates.extend(DEFAULT_BIRD_ROOTS)
    for root in candidates:
        if not root or not root.is_dir():
            continue
        desc_a = root / "dev_databases" / stem / "database_description"
        desc_b = root / stem / "database_description"
        tjson = root / "dev_tables.json"
        if desc_a.is_dir() or desc_b.is_dir() or tjson.is_file():
            return stem, root
    return stem, None


def _clean_doc_text(text: str | None, max_len: int = 240) -> str:
    if not text:
        return ""
    cleaned = str(text).replace("\ufffd", " ").replace("\r", " ").replace("\n", "; ")
    cleaned = re.sub(r"(?i)\bcreate\s+(table|view)\b", r"create-\1", cleaned)
    cleaned = re.sub(r"\s*;\s*;\s*", "; ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ;,")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _load_bird_static_docs(
    db_id: str, bird_root: Path | None
) -> tuple[dict[str, str], dict[tuple[str, str], dict[str, str]], list[tuple[str, str, str, str]]]:
    """Load database-level table/column labels & CSV descriptions from BIRD static docs."""
    table_labels: dict[str, str] = {}
    col_docs: dict[tuple[str, str], dict[str, str]] = {}
    extra_fks: list[tuple[str, str, str, str]] = []
    if bird_root is None:
        return table_labels, col_docs, extra_fks

    tjson = bird_root / "dev_tables.json"
    if tjson.is_file():
        try:
            entries = json.loads(tjson.read_text(encoding="utf-8"))
        except Exception:
            entries = []
        for entry in entries:
            if str(entry.get("db_id") or "") != db_id:
                continue
            orig_tables = list(entry.get("table_names_original") or [])
            human_tables = list(entry.get("table_names") or [])
            for ot, ht in zip(orig_tables, human_tables):
                table_labels[str(ot).lower()] = _clean_doc_text(str(ht), 80)
            orig_cols = list(entry.get("column_names_original") or [])
            human_cols = list(entry.get("column_names") or [])
            for idx, pair in enumerate(orig_cols):
                if not isinstance(pair, list) or len(pair) < 2 or int(pair[0]) < 0:
                    continue
                t_idx = int(pair[0])
                if t_idx >= len(orig_tables):
                    continue
                tname = str(orig_tables[t_idx]).lower()
                cname = str(pair[1]).lower()
                hlabel = ""
                if idx < len(human_cols) and isinstance(human_cols[idx], list) and len(human_cols[idx]) >= 2:
                    hlabel = _clean_doc_text(str(human_cols[idx][1]), 80)
                col_docs.setdefault((tname, cname), {})["human_name"] = hlabel
            for fk_pair in entry.get("foreign_keys") or []:
                if not isinstance(fk_pair, list) or len(fk_pair) != 2:
                    continue
                a, b = int(fk_pair[0]), int(fk_pair[1])
                if a < len(orig_cols) and b < len(orig_cols):
                    ft_i, fc = int(orig_cols[a][0]), str(orig_cols[a][1])
                    tt_i, tc = int(orig_cols[b][0]), str(orig_cols[b][1])
                    if 0 <= ft_i < len(orig_tables) and 0 <= tt_i < len(orig_tables):
                        extra_fks.append(
                            (str(orig_tables[ft_i]), fc, str(orig_tables[tt_i]), tc)
                        )

    desc_dir = bird_root / "dev_databases" / db_id / "database_description"
    if not desc_dir.is_dir():
        desc_dir = bird_root / db_id / "database_description"
    if desc_dir.is_dir():
        for csv_path in sorted(desc_dir.glob("*.csv")):
            tlow = csv_path.stem.lower()
            raw_bytes = csv_path.read_bytes()
            text = ""
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    text = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            reader = csv.DictReader(text.splitlines())
            for row in reader:
                norm_row = {
                    (k or "").strip().lower(): (v or "").strip()
                    for k, v in (row or {}).items()
                    if k is not None
                }
                orig_c = norm_row.get("original_column_name") or ""
                if not orig_c:
                    continue
                bucket = col_docs.setdefault((tlow, orig_c.lower()), {})
                cname_h = _clean_doc_text(norm_row.get("column_name"), 80)
                cdesc = _clean_doc_text(norm_row.get("column_description"), 200)
                vdesc = _clean_doc_text(norm_row.get("value_description"), 220)
                if cname_h and not bucket.get("human_name"):
                    bucket["human_name"] = cname_h
                if cdesc:
                    bucket["description"] = cdesc
                if vdesc:
                    bucket["value_description"] = vdesc
    return table_labels, col_docs, extra_fks


def _profile_column_samples(
    con: sqlite3.Connection, table: str, col: str, dtype: str
) -> tuple[str, list[str]]:
    """Deterministic low-cardinality enum, L3 instance value, & numeric-TEXT profiler."""
    qt = _quote_sql_ident(table)
    qc = _quote_sql_ident(col)
    dtype_u = (dtype or "").upper()
    is_id_like = col.lower() == "id" or col.lower().endswith(("_id", "id"))
    if is_id_like:
        return "", []
    if any(k in dtype_u for k in ("BLOB", "REAL", "FLOA", "DOUB")):
        return "", []
    is_numeric_type = any(k in dtype_u for k in ("INT", "NUM", "DEC"))
    if is_numeric_type:
        return "", []
    try:
        total_distinct = con.execute(
            f"SELECT COUNT(DISTINCT {qc}) FROM {qt} WHERE {qc} IS NOT NULL"
        ).fetchone()[0]
        limit_n = 350 if int(total_distinct or 0) <= 350 else 14
        rows = con.execute(
            f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL LIMIT {limit_n}"
        ).fetchall()
    except sqlite3.Error:
        return "", []
    vals: list[str] = []
    for (v,) in rows:
        s = str(v).strip()
        if not s or len(s) > 48 or "\n" in s or "\r" in s:
            continue
        if s.startswith("http://") or s.startswith("https://"):
            continue
        vals.append(s)
    if not vals:
        return "", []

    # Detect numeric measures stored inside TEXT columns (e.g. district.A4 '95907')
    num_re = re.compile(r"^-?\d+(?:\.\d+)?$")
    numeric_str_ratio = sum(1 for x in vals[:12] if num_re.fullmatch(x)) / max(1, len(vals[:12]))
    cast_tip = (
        " (Numeric values stored in TEXT column: wrap with CAST(col AS REAL) when sorting/comparing!)"
        if numeric_str_ratio >= 0.8
        else ""
    )

    l3_vals: list[str] = []
    if int(total_distinct or 0) <= 350 and numeric_str_ratio < 0.8:
        l3_vals = [
            x
            for x in vals
            if 2 <= len(x) <= 44
            and not num_re.fullmatch(x)
            and not re.fullmatch(r"\d{4}[-/]\d{2}[-/]\d{2}.*", x)
        ]

    if int(total_distinct or 0) <= 12:
        ordered = sorted(vals)
        rendered = ", ".join(repr(x) for x in ordered[:10])
        return f"Sample values: {rendered}{cast_tip}", l3_vals
    rendered = ", ".join(repr(x) for x in vals[:3])
    return f"e.g. {rendered}{cast_tip}", l3_vals


def _class_name(table: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", table) if p]
    cls = "".join(p[:1].upper() + p[1:] for p in parts) or "TableModel"
    if cls[0].isdigit() or keyword.iskeyword(cls) or cls in {"Base", "Mapped", "ForeignKey"}:
        cls = f"Model{cls}"
    return cls


def _py_attr_name(col: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", str(col)).strip("_") or "col"
    if base[0].isdigit():
        base = f"c_{base}"
    if keyword.iskeyword(base) or base in {"metadata", "registry"}:
        base = f"{base}_col"
    cand = base
    idx = 2
    while cand in used:
        cand = f"{base}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _orm_type_names(sqlite_dtype: str) -> tuple[str, str, str]:
    u = (sqlite_dtype or "").upper()
    if "BOOL" in u:
        return "bool", "Boolean", "BOOLEAN"
    if "INT" in u:
        return "int", "Integer", "INTEGER"
    if any(k in u for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return "float", "Float", "REAL"
    if u == "DATE":
        return "str", "Date", "DATE"
    if "TIME" in u:
        return "str", "DateTime", "TIMESTAMP"
    return "str", "String", sqlite_dtype.strip().upper() or "TEXT"


def _schema_aliases_for(
    raw_name: str,
    human_name: str,
) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()

    def add(item: str) -> None:
        clean = " ".join(str(item or "").strip().lower().split())
        if not clean or clean in seen or is_stopword(clean):
            return
        seen.add(clean)
        aliases.append(clean)

    low = raw_name.strip().lower()
    for syn in SCHEMA_SYNONYM_LEXICON.get(low, ()):
        add(syn)
    pieces = split_camel_and_snake(raw_name)
    if len(pieces) > 1:
        add(" ".join(pieces))
    for p in pieces:
        for syn in SCHEMA_SYNONYM_LEXICON.get(p, ()):
            add(syn)
        for morph in morphological_variants(p):
            add(morph)
    for morph in morphological_variants(low):
        add(morph)
    if human_name:
        h_clean = human_name.strip().lower()
        if h_clean and h_clean != low:
            add(h_clean)
        for hp in split_camel_and_snake(h_clean):
            for morph in morphological_variants(hp):
                add(morph)
    return aliases[:12]


def _classify_table_roles(
    tables: list[str],
    pks_by_table: dict[str, list[str]],
    fks_by_table: dict[str, list[dict[str, str]]],
) -> dict[str, tuple[str, bool]]:
    """Infer ``(role, can_drive)`` from PK/FK graph topology (like ``_gen_schema_catalog``)."""
    in_ref_count: dict[str, int] = {t: 0 for t in tables}
    for t in tables:
        if t.startswith("metric_"):
            continue
        for fk in fks_by_table.get(t, []):
            tgt = fk["to_table"]
            if tgt in in_ref_count and tgt != t:
                in_ref_count[tgt] += 1

    roles: dict[str, tuple[str, bool]] = {}
    for t in tables:
        if t.startswith("metric_"):
            roles[t] = ("summary", False)
            continue
        pk_len = len(pks_by_table.get(t) or [])
        out_fks = len([fk for fk in fks_by_table.get(t, []) if fk["to_table"] != t])
        in_refs = in_ref_count.get(t, 0)
        # Entity/dimension table: referenced by child tables, single PK, few outgoing FKs
        if in_refs >= 1 and pk_len <= 1 and out_fks <= 1:
            roles[t] = ("dim", True)
        elif in_refs >= 2 and pk_len == 1 and out_fks <= 2:
            roles[t] = ("dim", True)
        else:
            roles[t] = ("fact", False)

    # If a DB has no dim tables at all, allow non-summary single-PK tables to drive
    if not any(can_d for _r, can_d in roles.values()):
        for t in tables:
            if not t.startswith("metric_"):
                roles[t] = (roles[t][0], True)
    return roles


def generate_orm_models_file(
    sqlite_path: Path,
    *,
    notes: list[dict[str, str]] | None = None,
    bridges: list[dict[str, str]] | None = None,
    out_py: Path,
    bird_root: Path | None = None,
) -> tuple[Path, str, list[tuple[str, str, str]]]:
    """Generate a Python Declarative ORM file from SQLite + static BIRD schema docs.

    Returns ``(models_py_path, db_id, enum_lexicon_triples)`` where each triple is
    ``(enum_value, table_name, column_name)``.
    """
    db_id, resolved_bird_root = _infer_db_id_and_bird_root(sqlite_path, bird_root)
    table_labels, col_docs, extra_fks = _load_bird_static_docs(db_id, resolved_bird_root)
    note_map = {
        (str(n["table"]), str(n["column"])): str(n["note"]) for n in (notes or [])
    }
    bridge_by_metric = {str(b["metric"]): b for b in (bridges or [])}

    con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    try:
        tables = list_user_tables(con)
        present = set(tables)
        pks_by_table = {t: _effective_pk_cols(con, t) for t in tables}
        fks_by_table: dict[str, list[dict[str, str]]] = {}
        for t in tables:
            raw_fks = foreign_keys(con, t)
            have_sigs = {(fk["from_col"].lower(), fk["to_table"].lower()) for fk in raw_fks}
            for ft, fc, tt, tc in extra_fks:
                rt = _resolve_sqlite_table_name(con, tt)
                if ft.lower() == t.lower() and rt and (fc.lower(), rt.lower()) not in have_sigs:
                    raw_fks.append({"from_col": fc, "to_table": rt, "to_col": tc})
                    have_sigs.add((fc.lower(), rt.lower()))
            fks_by_table[t] = raw_fks

        # Add bridge synthetic FKs onto metric_* tables for ORM introspection
        for metric, b in bridge_by_metric.items():
            if metric not in present:
                continue
            mfks = list(fks_by_table.get(metric, []))
            for parent, col, pcol in (
                (b["parent_a"], b["col_a"], b["parent_col_a"]),
                (b["parent_b"], b["col_b"], b["parent_col_b"]),
            ):
                rp = _resolve_sqlite_table_name(con, parent) or parent
                if rp in present and pcol and pcol != "None":
                    mfks.append({"from_col": col, "to_table": rp, "to_col": pcol})
            fks_by_table[metric] = mfks

        roles_by_table = _classify_table_roles(tables, pks_by_table, fks_by_table)

        lines: list[str] = [
            f'"""Auto-compiled SteinerMart Declarative ORM models for BIRD database `{db_id}`.',
            "",
            "Compiled deterministically from SQLite schema, static BIRD schema descriptions,",
            "and read-only column value profiling. Zero question/evidence leakage.",
            '"""',
            "from __future__ import annotations",
            "",
            "from typing import Optional",
            "",
            "from benchmarks.bird_mart_aug.bird_orm_base import (",
            "    BigInteger,",
            "    Boolean,",
            "    Date,",
            "    DateTime,",
            "    DeclarativeBase,",
            "    Float,",
            "    ForeignKey,",
            "    Integer,",
            "    Mapped,",
            "    String,",
            "    mapped_column,",
            ")",
            "",
            "",
            "class Base(DeclarativeBase):",
            f'    """Declarative base for `{db_id}`."""',
            "",
        ]

        enum_triples: list[tuple[str, str, str]] = []
        used_classes: set[str] = set()

        for t in tables:
            cls_name = _class_name(t)
            if cls_name in used_classes:
                cls_name = f"{cls_name}_{len(used_classes)}"
            used_classes.add(cls_name)
            role, can_drive = roles_by_table[t]
            is_summary = role == "summary"
            pks = pks_by_table[t]
            fk_lookup = {fk["from_col"]: fk for fk in fks_by_table.get(t, [])}
            raw_t_label = table_labels.get(t.lower()) or ""
            entity_label = (
                raw_t_label
                if raw_t_label and raw_t_label.lower() != t.lower()
                else " ".join(split_camel_and_snake(t)) or t
            )
            fk_summary = ", ".join(
                f"{fk['from_col']} -> {fk['to_table']}.{fk['to_col']}"
                for fk in fks_by_table.get(t, [])
            )
            pk_summary = ", ".join(pks) if pks else "none"
            reserved_tip = (
                f' Reserved SQL keyword: quote as "{t}" in SQLite queries.'
                if t.lower() in SQLITE_RESERVED_WORDS
                else ""
            )
            t_desc = (
                f"{role.upper()} table `{t}` ({entity_label}). Primary key: ({pk_summary})."
                + (f" Foreign keys: {fk_summary}." if fk_summary else "")
                + reserved_tip
            )
            t_aliases = _schema_aliases_for(t, raw_t_label)

            t_info = {
                "entity": entity_label,
                "role": role,
                "can_drive": can_drive,
                "aliases": t_aliases,
                "wormhole_bridge": bool(t in bridge_by_metric),
                "description": t_desc,
            }

            lines.append("")
            lines.append(f"class {cls_name}(Base):")
            lines.append('    """')
            lines.append(f"    【实体名称】：{entity_label}")
            lines.append(f"    【业务域】：{db_id} ({role})")
            lines.append(f"    【业务别名/近义词】：{', '.join(t_aliases)}")
            lines.append(f"    【业务说明】：{t_desc}")
            lines.append('    """')
            lines.append(f"    __tablename__ = {t!r}")
            lines.append(f"    __table_args__ = {{\"info\": {repr(t_info)}}}")
            lines.append("")

            used_attrs: set[str] = set()
            col_rows = con.execute(f"PRAGMA table_info({_quote_sql_ident(t)})").fetchall()
            eff_pk_set = {c.lower() for c in pks}
            synth_pk_col = str(col_rows[0][1]).lower() if (not eff_pk_set and col_rows) else ""
            for crow in col_rows:
                cname = str(crow[1])
                cdtype = str(crow[2] or "")
                is_phys_pk = int(crow[5]) > 0 or cname.lower() in eff_pk_set
                is_pk = is_phys_pk or (cname.lower() == synth_pk_col)
                py_t, sa_t, ddl_t = _orm_type_names(cdtype)
                attr = _py_attr_name(cname, used_attrs)
                fk = fk_lookup.get(cname)

                doc = col_docs.get((t.lower(), cname.lower()), {})
                human_col = doc.get("human_name") or ""
                cdesc = doc.get("description") or ""
                vdesc = doc.get("value_description") or ""

                raw_note = note_map.get((t, cname), "")

                sample_note, enums = ("", [])
                if not is_summary:
                    sample_note, enums = _profile_column_samples(con, t, cname, cdtype)
                    for ev in enums:
                        enum_triples.append((ev, t, cname))

                c_entity = (
                    human_col
                    if human_col and human_col.lower() != cname.lower()
                    else (" ".join(split_camel_and_snake(cname)) or cname)
                )
                c_aliases = _schema_aliases_for(cname, human_col)

                comment_parts: list[str] = []
                if is_pk:
                    comment_parts.append("PRIMARY KEY")
                if fk:
                    comment_parts.append(f"FOREIGN KEY -> {fk['to_table']}.{fk['to_col']}")
                if raw_note:
                    comment_parts.append(raw_note)
                if human_col and human_col.lower() not in {cname.lower(), cdesc.lower()}:
                    comment_parts.append(human_col)
                if cdesc and cdesc.lower() != cname.lower():
                    comment_parts.append(cdesc)
                if vdesc:
                    comment_parts.append(f"Values: {vdesc}")
                if sample_note:
                    comment_parts.append(sample_note)
                if not comment_parts:
                    comment_parts.append(c_entity)
                full_comment = "；".join(comment_parts)

                c_info = {
                    "entity": c_entity,
                    "aliases": c_aliases,
                    "sqlite_type": ddl_t,
                    "wormhole_edge": bool(t in bridge_by_metric and fk is not None),
                }
                fk_target = f"{fk['to_table']}.{fk['to_col']}" if fk else ""
                fk_arg = f", ForeignKey({fk_target!r})" if fk else ""
                type_annot = f"Mapped[{py_t}]" if is_pk else f"Mapped[Optional[{py_t}]]"
                lines.append(
                    f"    {attr}: {type_annot} = mapped_column("
                    f"{cname!r}, {sa_t}{fk_arg}, primary_key={is_pk}, "
                    f"nullable={not is_pk}, comment={full_comment!r}, info={repr(c_info)})"
                )
            if not col_rows:
                lines.append("    pass")

        out_py.parent.mkdir(parents=True, exist_ok=True)
        out_py.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_py, db_id, enum_triples
    finally:
        con.close()


def _load_orm_module(models_py: Path) -> Any:
    mod_name = f"_bird_orm_{models_py.stem}_{_sha(str(models_py.resolve()))}"
    spec = importlib.util.spec_from_file_location(mod_name, models_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load generated ORM module: {models_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_s7_catalog_from_orm(mod: Any, *, dataset_id: str, db_id: str) -> dict[str, Any]:
    """Extract ``S7`` ``schema_catalog.yml`` directly from generated ORM mappers."""
    tables: list[dict[str, Any]] = []
    rels: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str, str, str]] = set()
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for mapper in mod.Base.registry.mappers:
        cls = mapper.class_
        tname = str(cls.__tablename__)
        tinfo = dict(getattr(cls.__table__, "info", None) or {})
        role = str(tinfo.get("role") or ("summary" if tname.startswith("metric_") else "fact"))
        can_drive = bool(tinfo.get("can_drive", role != "summary"))
        pks = [str(c.key) for c in mapper.columns if c.primary_key]
        tables.append(
            {
                "name": tname,
                "kind": "summary" if role == "summary" else "table",
                "role": role,
                "can_drive": can_drive,
                "business_name": str(tinfo.get("entity") or tname),
                "synonyms": list(tinfo.get("aliases") or [])[:8],
                "primary_key": pks,
            }
        )
        for col in mapper.columns:
            cinfo = dict(col.info or {})
            is_wh = bool(cinfo.get("wormhole_edge")) or tname.startswith("metric_")
            for fk in col.foreign_keys:
                ft = tname
                fc = str(col.key)
                tt = str(fk.column.table.name)
                tc = str(fk.column.name)
                sig = (ft, fc, tt, tc)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                rel_name = f"wh_{ft}_{fc}" if is_wh else f"fk_{ft}_{fc}"
                rel: dict[str, Any] = {
                    "name": rel_name,
                    "from_table": ft,
                    "to_table": tt,
                    "on": [[fc, tc]],
                    "cardinality": "n:1",
                    "role": (
                        f"Summary mart shortcut {ft}.{fc}->{tt}.{tc}"
                        if is_wh
                        else f"FK {ft}.{fc}->{tt}.{tc}"
                    ),
                    "source": "mart" if is_wh else "fk",
                    "wormhole": is_wh,
                }
                rels.append(rel)
                if not is_wh:
                    by_pair.setdefault((ft, tt), []).append(rel)

    # Link parallel unlabeled base FKs between the same (from_table, to_table)
    # via ``pair_with`` (native SteinerMart contract in resolve_join_closure.py!)
    for _pair, group in by_pair.items():
        if len(group) >= 2:
            group.sort(key=lambda r: str(r["name"]))
            group[0]["pair_with"] = group[1]["name"]
            group[1]["pair_with"] = group[0]["name"]

    tables.sort(key=lambda r: str(r["name"]))
    rels.sort(key=lambda r: (r.get("source") != "fk", str(r["name"])))
    return {
        "schema_version": 1,
        "dataset": {
            "id": dataset_id,
            "db_id": db_id,
            "description": f"SteinerMart compiled ORM catalog for BIRD `{db_id}` ({dataset_id})",
        },
        "exclude_tables": [
            "briefing_sections",
            "intent_lexicon",
            "intent_lexicon_meta",
            "orm_search_card",
            "orm_search_meta",
        ],
        "tables": tables,
        "relationships": rels,
    }


def compile_s3_compact_ddl_from_orm(mod: Any) -> str:
    """Render compact ``S3`` DDL compatible with frozen ``get_table_schema``."""
    chunks: list[str] = []
    for mapper in sorted(mod.Base.registry.mappers, key=lambda m: str(m.class_.__tablename__)):
        cls = mapper.class_
        tname = str(cls.__tablename__)
        tinfo = dict(getattr(cls.__table__, "info", None) or {})
        tdesc = _clean_doc_text(str(tinfo.get("description") or tname), 320)
        col_lines: list[str] = []
        cols = list(mapper.columns)
        for idx, col in enumerate(cols):
            cinfo = dict(col.info or {})
            sql_t = str(cinfo.get("sqlite_type") or col.type)
            cname = str(col.key)
            disp_col = cname if _SIMPLE_IDENT.match(cname) else _quote_sql_ident(cname)
            pk_tok = " PK" if col.primary_key else ""
            comma = "," if idx < len(cols) - 1 else ""
            left = f"  {disp_col} {sql_t}{pk_tok}{comma}"
            pad = max(1, 36 - len(left))
            note = _clean_doc_text(col.comment or cname, 360)
            col_lines.append(f"{left}{' ' * pad}-- {note}")
        chunks.append(
            f"CREATE TABLE {tname} (\n" + "\n".join(col_lines) + f"\n);  -- {tdesc}"
        )
    header = (
        "【S3 · 库表结构】\n"
        "Compact SQLite schema projection compiled from ORM models (PK = PRIMARY KEY; "
        "-- inline annotations show FK targets, column descriptions, and sample DB values):\n\n"
    )
    return header + "\n\n".join(chunks) + "\n"


def _compose_briefing_sections(
    mod: Any, catalog: dict[str, Any], s3_text: str, *, db_id: str
) -> list[tuple[int, str, str, str]]:
    """Build S2, SBIZ, S3, S4, S5, S7 briefing sections."""
    s2 = (
        "# 【S2 · SQLite Dialect & Writing Rules】\n"
        "Queries execute against a read-only **SQLite 3** database.\n\n"
        "1. **Table & JOIN Legality**: Every table in `FROM` / `JOIN` MUST come from `search_table_schema` or `get_table_schema` in the current turn. Whenever joining two or more physical tables, you MUST call `resolve_join_closure(seeds=T)` first and copy `on_sql` (substituting table aliases consistently). CTE-only joins or scalar subqueries without physical `JOIN` do not require closure.\n"
        "2. **Floating-Point Division**: In SQLite, integer `/` truncates (`1 / 2 = 0`). For ANY ratio, rate, average share, or percentage, ALWAYS multiply by `1.0` or `CAST(... AS REAL) / NULLIF(..., 0)`. When the question asks for a *percentage*, verify whether `100.0 * ...` is requested vs a ratio.\n"
        "3. **NULL Ordering in Extrema**: In SQLite, `NULL` sorts **smallest** in `ORDER BY col ASC`! Whenever finding a minimum (`ORDER BY col ASC LIMIT 1`), ALWAYS filter `WHERE col IS NOT NULL` (or append `NULLS LAST`).\n"
        "4. **Identifier Quoting**: Always double-quote reserved SQL identifiers (such as `\"order\"`, `\"group\"`, `\"select\"`, or column names containing spaces/punctuation).\n"
        "5. **Date Handling**: Check exact date format in column comments via `get_table_schema` (`YYYY-MM-DD`, `YYMMDD`, or `YYYY-MM-DD HH:MM:SS`) before using `STRFTIME('%Y', col)` or `SUBSTR(col, 1, 4)`.\n"
    )

    dim_names = [t["name"] for t in catalog["tables"] if t["role"] == "dim"]
    fact_names = [t["name"] for t in catalog["tables"] if t["role"] == "fact"]
    sum_names = [t["name"] for t in catalog["tables"] if t["role"] == "summary"]
    reserved_present = [
        t["name"] for t in catalog["tables"] if t["name"].lower() in SQLITE_RESERVED_WORDS
    ]
    sbiz_lines = [
        f"# 【SBIZ · Database Domain Overview (`{db_id}`)】",
        f"This relational database (`{db_id}`) contains {len(catalog['tables'])} physical tables:",
        f"- **Entity / Dimension Tables (`role=dim`)**: {', '.join(f'`{x}`' for x in dim_names) or '(none)'}",
        f"- **Transaction / Event / Detail Tables (`role=fact`)**: {', '.join(f'`{x}`' for x in fact_names) or '(none)'}",
    ]
    if sum_names:
        sbiz_lines.append(
            f"- **Pre-Aggregated Summary Marts (`role=summary`)**: {', '.join(f'`{x}`' for x in sum_names)}"
        )
    if reserved_present:
        res_fmt = ", ".join(f'`"{x}"`' for x in reserved_present)
        sbiz_lines.append(
            f"- **Reserved-Keyword Table Names**: {res_fmt} — ALWAYS wrap in double quotes in SQL!"
        )
    sbiz_lines.extend(
        [
            "",
            "## Core Domain & Warehouse Guardrails",
            "1. **Inspect Exact Columns & Coded Values (`get_table_schema`)**: Abbreviated or coded columns carry descriptions and sample values in their `S3` column comments. Always call `get_table_schema` on candidate tables before writing filter literals or column names.",
            "2. **Table Granularity & Role Discipline**: Entity (`role=dim`) and transaction/event (`role=fact`) tables store row-level records, whereas pre-aggregated summary tables (`role=summary`) store grouped rollups. Always check column comments for grain/scope notes and rely on `resolve_join_closure` to select valid join paths.",
            "3. **Grain & Primary-Key Grouping**: When counting distinct entities or aggregating `1:N` detail tables onto an entity, watch `resolve_join_closure`'s `fanout_warning`: pre-aggregate `1:N` child tables in a CTE by parent key before joining, or use `COUNT(DISTINCT ...)` when counting unique entities across detail rows.",
        ]
    )
    sbiz = "\n".join(sbiz_lines) + "\n"

    s4 = (
        "# 【S4 · Canonical SQLite Patterns】\n\n"
        "**P-01 Safe Ratio / Percentage (Avoid SQLite Integer Division)**\n"
        "```sql\n"
        "SELECT CAST(SUM(CASE WHEN t.flag = 'Y' THEN 1 ELSE 0 END) AS REAL) * 100.0 / COUNT(*)\n"
        "FROM target_table AS t;\n"
        "```\n\n"
        "**P-02 Minimum Value Lookup (Guard Against SQLite `NULL`-First `ASC` Sort)**\n"
        "```sql\n"
        "SELECT entity_name\n"
        "FROM entity_table\n"
        "WHERE val_col IS NOT NULL\n"
        "ORDER BY val_col ASC\n"
        "LIMIT 1;\n"
        "```\n\n"
        "**P-03 Multi-Arm `1:N` Pre-Aggregation (Eliminate Chasm Fan-Out)**\n"
        "```sql\n"
        "WITH child_a AS (\n"
        "  SELECT parent_id, COUNT(*) AS cnt_a FROM fact_a GROUP BY parent_id\n"
        "), child_b AS (\n"
        "  SELECT parent_id, SUM(amount) AS sum_b FROM fact_b GROUP BY parent_id\n"
        ")\n"
        "SELECT p.parent_id, COALESCE(a.cnt_a, 0), COALESCE(b.sum_b, 0)\n"
        "FROM parent_dim AS p\n"
        "LEFT JOIN child_a AS a ON p.parent_id = a.parent_id\n"
        "LEFT JOIN child_b AS b ON p.parent_id = b.parent_id;\n"
        "```\n"
    )

    s5 = (
        "# 【S5 · Analytical SQL Skills】\n\n"
        "1. **Exact `SELECT` Projection Discipline (CRITICAL)**:\n"
        "   - Project **ONLY** the exact column(s) or scalar expression(s) explicitly requested by the user's question, in the exact order asked.\n"
        "   - If the question asks *\"Who / Which client / What is the name of the driver with the highest X?\"*, `SELECT` **ONLY** the name/ID requested — do **NOT** append `, X` or `, COUNT(*)` unless the question also asks for that number!\n"
        "2. **Exact Filter Literals**:\n"
        "   - Never guess abbreviations or case for categorical strings. Read the `-- Values:` / `Sample values:` annotations from `get_table_schema` (or verify with a quick query if needed).\n"
        "3. **Parallel Foreign Keys**:\n"
        "   - When a child table has multiple foreign keys referencing the same parent table for distinct roles, bind **only** the single FK matching the semantic role requested (or join the parent table twice with distinct aliases when both roles are needed simultaneously). Never `AND` two conflicting role FKs onto a single parent alias.\n"
    )

    s7_yaml = yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False, width=120)
    return [
        (2, "S2", "SQLite Dialect Rules", s2),
        (3, "SBIZ", "Database Domain Overview", sbiz),
        (4, "S3", "Schema DDL", s3_text),
        (5, "S4", "Canonical SQL Patterns", s4),
        (6, "S5", "Analytical SQL Skills", s5),
        (8, "S7", "SchemaCatalogYAML", s7_yaml),
    ]


def _disjoint_card_bags(
    *,
    phys_idents: list[str],
    entity_label: str,
    aliases: list[str],
    raw_comment: str,
) -> tuple[str, str, str, str]:
    """Build strictly disjoint ``(ident_text, syn_text, comment_text, search_text)``."""
    ident = ident_tokens(*phys_idents, entity_label)
    ident_set = set(ident)

    syn: list[str] = []
    syn_set: set[str] = set()
    for alias in aliases:
        for tok in content_tokens(alias):
            if tok not in ident_set and tok not in syn_set:
                syn_set.add(tok)
                syn.append(tok)

    stripped_comment = comment_index_text(raw_comment)
    comm: list[str] = []
    comm_set: set[str] = set()
    for tok in content_tokens(stripped_comment):
        if tok not in ident_set and tok not in syn_set and tok not in comm_set:
            comm_set.add(tok)
            comm.append(tok)

    ident_text = " ".join(ident)
    syn_text = " ".join(syn)
    comment_text = " ".join(comm)
    search_text = " ".join(t for t in (*ident, *syn, *comm) if t)
    return ident_text, syn_text, comment_text, search_text


def build_orm_duckdb(
    sqlite_path: Path,
    notes: list[dict[str, str]] | None = None,
    bridges: list[dict[str, str]] | None = None,
    dest: Path | None = None,
    *,
    bird_root: Path | None = None,
) -> Path:
    """Compile SQLite snapshot -> ORM ``.py`` -> S7 YAML + S3 DDL + Lexicon + Cards + FTS."""
    dest = dest or orm_duck_path(sqlite_path)
    if dest.exists():
        dest.unlink()

    models_py = orm_models_path(dest)
    models_py, db_id, enum_triples = generate_orm_models_file(
        sqlite_path,
        notes=notes,
        bridges=bridges,
        out_py=models_py,
        bird_root=bird_root,
    )
    mod = _load_orm_module(models_py)
    catalog = compile_s7_catalog_from_orm(mod, dataset_id=sqlite_path.stem, db_id=db_id)
    cat_yml_path = orm_catalog_yaml_path(dest)
    cat_yml_path.write_text(
        yaml.safe_dump(catalog, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )
    s3_text = compile_s3_compact_ddl_from_orm(mod)
    briefing_rows = _compose_briefing_sections(mod, catalog, s3_text, db_id=db_id)

    cards: list[tuple[Any, ...]] = []
    lexicon: dict[str, dict[str, Any]] = {}

    def upsert_lex(
        surface: str,
        *,
        layer: str,
        tag: str,
        pos_hint: str,
        source: str,
        canonical: str | None = None,
        binds: dict[str, Any] | None = None,
        weight: float = 1.0,
        allow_spaces: bool = False,
    ) -> None:
        surf = str(surface or "").strip()
        if not surf or (not allow_spaces and any(ch.isspace() for ch in surf)):
            return
        lw = LAYER_WEIGHT[layer]
        entry = {
            "surface": surf,
            "canonical": canonical or surf,
            "tag": tag,
            "pos_hint": pos_hint,
            "binds_json": json.dumps(binds, ensure_ascii=False) if binds else "{}",
            "weight": float(weight),
            "layer": layer,
            "layer_weight": lw,
            "effective_weight": lw * float(weight),
            "source": source,
        }
        cur = lexicon.get(surf)
        if cur is None or entry["effective_weight"] >= cur["effective_weight"]:
            lexicon[surf] = entry

    # L3: database instance values (single-word & multi-word literals for preprocess grounding;
    # jieba_lexicon automatically ignores space-containing surfaces).
    for ev, tname, cname in enum_triples:
        upsert_lex(
            ev,
            layer="L3",
            tag="VALUE",
            pos_hint="nz",
            source="bird_enum_value",
            binds={"table": tname, "column": cname},
            allow_spaces=True,
        )

    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for mapper in sorted(mod.Base.registry.mappers, key=lambda m: str(m.class_.__tablename__)):
        cls = mapper.class_
        tname = str(cls.__tablename__)
        cls_name = cls.__name__
        tinfo = dict(getattr(cls.__table__, "info", None) or {})
        t_entity = str(tinfo.get("entity") or tname)
        t_aliases = list(tinfo.get("aliases") or [])
        t_desc = str(tinfo.get("description") or "")
        pk_cols = [str(c.key) for c in mapper.columns if c.primary_key]

        upsert_lex(tname, layer="L4", tag="TABLE", pos_hint="nz", source="orm_table", binds={"table": tname})
        upsert_lex(tname.lower(), layer="L4", tag="TABLE", pos_hint="nz", source="orm_table", canonical=tname, binds={"table": tname})
        upsert_lex(cls_name, layer="L4", tag="CLASS", pos_hint="nz", source="orm_class", binds={"table": tname})
        for piece in split_camel_and_snake(tname):
            if not is_stopword(piece) and len(piece) >= 2:
                upsert_lex(piece, layer="L4", tag="TERM", pos_hint="n", source="orm_table_part", binds={"table": tname})

        ident_text, syn_text, comment_text, search_text = _disjoint_card_bags(
            phys_idents=[tname, cls_name],
            entity_label=t_entity,
            aliases=t_aliases,
            raw_comment=t_desc,
        )
        cards.append(
            (
                f"table:{tname}",
                "table",
                tname,
                cls_name,
                None,
                "",
                t_entity,
                "、".join(t_aliases),
                ident_text,
                syn_text,
                comment_text,
                search_text,
                t_desc[:240],
                None,
                False,
                None,
                json.dumps(pk_cols, ensure_ascii=False),
                db_id,
                1.1,
                now,
                _sha(search_text),
                now,
            )
        )

        for col in mapper.columns:
            cname = str(col.key)
            cinfo = dict(col.info or {})
            c_entity = str(cinfo.get("entity") or cname)
            c_aliases = list(cinfo.get("aliases") or [])
            raw_comment = str(col.comment or "")
            fk_to = str(col.foreign_keys[0].column) if col.foreign_keys else None

            upsert_lex(cname, layer="L4", tag="FIELD", pos_hint="nz", source="orm_column", binds={"table": tname, "column": cname})
            upsert_lex(cname.lower(), layer="L4", tag="FIELD", pos_hint="nz", source="orm_column", canonical=cname, binds={"table": tname, "column": cname})
            upsert_lex(f"{tname}.{cname}", layer="L4", tag="FIELD", pos_hint="nz", source="orm_table_column", binds={"table": tname, "column": cname})
            for piece in split_camel_and_snake(cname):
                if not is_stopword(piece) and len(piece) >= 2:
                    upsert_lex(piece, layer="L4", tag="FIELD", pos_hint="n", source="orm_col_part", binds={"table": tname, "column": cname})
            for al in c_aliases:
                if not any(ch.isspace() for ch in al) and not is_stopword(al):
                    upsert_lex(al, layer="L4", tag="TERM", pos_hint="n", source="orm_col_alias", binds={"table": tname, "column": cname})

            c_ident, c_syn, c_comm, c_search = _disjoint_card_bags(
                phys_idents=[tname, cname, f"{tname}.{cname}"],
                entity_label=c_entity,
                aliases=c_aliases,
                raw_comment=raw_comment,
            )
            cards.append(
                (
                    f"column:{tname}.{cname}",
                    "column",
                    tname,
                    cls_name,
                    cname,
                    cname,
                    c_entity,
                    "、".join(c_aliases),
                    c_ident,
                    c_syn,
                    c_comm,
                    c_search,
                    raw_comment,
                    str(cinfo.get("sqlite_type") or col.type),
                    bool(col.primary_key),
                    fk_to,
                    None,
                    db_id,
                    1.0,
                    now,
                    _sha(c_search),
                    now,
                )
            )

    from app.services.orm_schema.get_table_schema import invalidate_table_schema_cache

    con = duckdb.connect(str(dest))
    try:
        con.execute(
            """
            CREATE TABLE briefing_sections (
                seq INTEGER NOT NULL,
                section_key VARCHAR NOT NULL,
                title VARCHAR,
                content VARCHAR NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE orm_search_card (
                card_id VARCHAR PRIMARY KEY,
                kind VARCHAR NOT NULL,
                table_name VARCHAR NOT NULL,
                class_name VARCHAR NOT NULL,
                column_name VARCHAR,
                column_key VARCHAR NOT NULL,
                business_name VARCHAR,
                synonyms VARCHAR,
                ident_text VARCHAR NOT NULL,
                syn_text VARCHAR NOT NULL,
                comment_text VARCHAR NOT NULL,
                search_text VARCHAR NOT NULL,
                snippet VARCHAR,
                dtype VARCHAR,
                is_pk BOOLEAN,
                fk_to VARCHAR,
                pk_columns_json VARCHAR,
                domain VARCHAR,
                weight DOUBLE,
                source_mtime TIMESTAMP,
                content_sha VARCHAR,
                built_at TIMESTAMP,
                UNIQUE (kind, table_name, column_key)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE orm_search_meta (
                key VARCHAR PRIMARY KEY,
                value VARCHAR
            )
            """
        )
        con.execute(
            """
            CREATE TABLE intent_lexicon (
                lex_id VARCHAR PRIMARY KEY,
                surface VARCHAR NOT NULL,
                canonical VARCHAR,
                tag VARCHAR NOT NULL,
                pos_hint VARCHAR,
                binds_json VARCHAR,
                weight DOUBLE,
                layer VARCHAR NOT NULL,
                layer_weight DOUBLE NOT NULL,
                effective_weight DOUBLE NOT NULL,
                source VARCHAR,
                overridden_json VARCHAR,
                content_sha VARCHAR,
                built_at TIMESTAMP
            )
            """
        )
        con.execute(
            """
            CREATE TABLE intent_lexicon_meta (
                key VARCHAR PRIMARY KEY,
                value VARCHAR
            )
            """
        )

        con.executemany(
            "INSERT INTO briefing_sections VALUES (?, ?, ?, ?)",
            briefing_rows,
        )
        con.executemany(
            """
            INSERT INTO orm_search_card VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            cards,
        )
        lex_rows = [
            (
                _lex_id(surf),
                surf,
                e["canonical"],
                e["tag"],
                e["pos_hint"],
                e["binds_json"],
                e["weight"],
                e["layer"],
                e["layer_weight"],
                e["effective_weight"],
                e["source"],
                None,
                _sha(surf + ":" + e["tag"]),
                now,
            )
            for surf, e in sorted(lexicon.items())
        ]
        con.executemany(
            "INSERT INTO intent_lexicon VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            lex_rows,
        )
        con.executemany(
            "INSERT INTO orm_search_meta VALUES (?, ?)",
            [
                ("models_path", str(models_py)),
                ("catalog_path", str(cat_yml_path)),
                ("card_count", str(len(cards))),
                ("fts_fields", "ident_text,syn_text,comment_text"),
                ("built_at", now.isoformat(sep=" ", timespec="seconds")),
            ],
        )
        con.executemany(
            "INSERT INTO intent_lexicon_meta VALUES (?, ?)",
            [
                ("entry_count", str(len(lex_rows))),
                ("built_at", now.isoformat(sep=" ", timespec="seconds")),
            ],
        )
        try:
            con.execute("LOAD fts")
        except Exception:
            con.execute("INSTALL fts")
            con.execute("LOAD fts")
        con.execute(create_fts_index_sql())
    finally:
        con.close()
    invalidate_table_schema_cache(dest)
    return dest
