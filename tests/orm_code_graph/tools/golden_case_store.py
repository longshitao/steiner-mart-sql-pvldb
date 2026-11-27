"""Golden SQL examples in DuckDB: DDL + keyword analyzer.

Keywords must be cut with the same jieba userdict as runtime
(``intent_lexicon`` already in the slice DB). Do not ingest examples
before lexicon seed.

Design: ORM-CodeGraph-Text2SQL设计方案.md §13.2–13.4
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DDL = """
CREATE TABLE IF NOT EXISTS golden_case_store (
  case_id         VARCHAR PRIMARY KEY,
  query_text      TEXT NOT NULL,
  golden_sql      TEXT NOT NULL,
  involved_tables VARCHAR[],
  tags            VARCHAR[],
  keyword_text    TEXT,
  keyword_tokens  VARCHAR[],
  embedding       FLOAT[],
  embed_model     VARCHAR,
  source          VARCHAR,
  module          VARCHAR,
  updated_at      TIMESTAMP
);
CREATE TABLE IF NOT EXISTS golden_case_meta (
  key   VARCHAR PRIMARY KEY,
  value VARCHAR
);
"""

INSTANCE_TAGS = frozenset(
    {"PER", "DEALER", "STORE", "STORE_NO", "PRODUCT_NO", "REP"}
)
PLACEHOLDER = {
    "PER": "{业代}",
    "REP": "{业代}",
    "DEALER": "{经销商}",
    "STORE": "{门店}",
    "STORE_NO": "{店号}",
    "PRODUCT_NO": "{货号}",
}
KEEP_TAGS = frozenset(
    {
        "METRIC",
        "DIM",
        "TERM",
        "INTENT",
        "TIME",
        "TIME_WEEK",
        "TIME_REL",
        "STORE_LEVEL",
        "CHANNEL_L2",
    }
)
STOPWORDS = frozenset(
    {
        "帮我",
        "看看",
        "看一下",
        "拉一下",
        "查一下",
        "查询",
        "怎么样",
        "如何",
        "有哪些",
        "分别",
        "一下",
        "请",
        "麻烦",
        "的",
        "了",
        "吗",
        "呢",
        "啊",
        "吧",
        "是",
        "在",
        "和",
        "与",
        "个",
        "们",
        "这",
        "那",
        "什么",
    }
)
_FROM_JOIN = re.compile(r"(?i)\b(?:from|join)\s+([A-Za-z_][A-Za-z0-9_]*)")
_KEEP_CHAR = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)
_PURE_NUM = re.compile(r"^\d+$")

LEXICON_MISSING = (
    "golden_case_store 必须在 jieba 词典（intent_lexicon）灌入数据库之后。"
    "金标 example 在 P0 已写入 briefing_s4_examples.sql.md，本步只是入库。"
    "请先运行: python tests/orm_mart/seed_mart_lexicon.py"
)

# P4r/P4b retrieve threshold. Live sweep 2026-08-20 (77 gold variants, α=0.6):
# gold self hybrid min=0.83 p10=0.92. 宁缺勿滥：错 SQL 进 Top-K 比少示范更糟。
# 0.55 injected extras on 8/77. Spoken「上个月」S4-28=0.712 / 全窗 S4-01=0.672；
# 「两人谁更高」S4-08 组均=0.734。τ=0.75 drops all three mismatches (S4-28 也空，可接受).
DEFAULT_TAU = 0.75
DEFAULT_MIN_OVERLAP = 2
DEFAULT_TOP_K = 3
# P4b: same model as kb_gate / upsert_kb_gate FAQ encode.
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
EMBED_DIM = 512
DEFAULT_ALPHA = 0.6
HIT_MARKER = "【检索命中 · 金标】"
REWRITE_HINT = "下列为写法示范，须按本轮实体改写，勿照抄。"


def ensure_tables(con: Any) -> None:
    con.execute(DDL)


def lexicon_rowcount(con: Any) -> int:
    try:
        n = con.execute("SELECT count(*) FROM intent_lexicon").fetchone()[0]
    except Exception:  # noqa: BLE001
        return 0
    return int(n or 0)


def require_intent_lexicon(con: Any) -> int:
    n = lexicon_rowcount(con)
    if n <= 0:
        raise RuntimeError(LEXICON_MISSING)
    return n


def load_lexicon_rows(con: Any) -> list[dict[str, Any]]:
    require_intent_lexicon(con)
    rows = con.execute(
        """
        SELECT surface, canonical, tag, binds_json
        FROM intent_lexicon
        ORDER BY length(surface) DESC, surface
        """
    ).fetchall()
    out: list[dict[str, Any]] = []
    for surface, canonical, tag, binds_json in rows:
        binds: dict[str, Any] = {}
        raw = binds_json
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    binds = parsed
            except json.JSONDecodeError:
                binds = {}
        out.append(
            {
                "surface": str(surface),
                "canonical": str(canonical or surface),
                "tag": str(tag or ""),
                "binds": binds,
            }
        )
    return out


def _keep_tag(tag: str) -> bool:
    t = (tag or "").strip().upper()
    if t in INSTANCE_TAGS:
        return False
    if t in KEEP_TAGS:
        return True
    if t.startswith("CATALOG"):
        return True
    if t.startswith("TIME"):
        return True
    if t.startswith("CHANNEL"):
        return True
    return False


def templatize_query(text: str, lexicon: list[dict[str, Any]]) -> str:
    """Replace instance surfaces (PER/DEALER/…) with placeholders."""
    q = str(text or "")
    for row in lexicon:
        if row["tag"] not in INSTANCE_TAGS:
            continue
        surf = row["surface"]
        if not surf or surf not in q:
            continue
        q = q.replace(surf, PLACEHOLDER.get(row["tag"], "{实体}"))
    return q


def involved_tables_from_sql(sql: str) -> list[str]:
    seen: list[str] = []
    for name in _FROM_JOIN.findall(sql or ""):
        if name not in seen:
            seen.append(name)
    return seen


def tokenize_query_keywords(
    text: str,
    db_path: Path | str,
    *,
    lexicon: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Cut *text* with DuckDB-backed jieba; return tokens + keyword_text.

    ``db_path`` must already contain ``intent_lexicon``.
    """
    import duckdb

    from tests.orm_code_graph.lexicon_prep.jieba_from_duckdb import tokenize

    path = Path(db_path)
    if lexicon is None:
        con = duckdb.connect(str(path), read_only=True)
        try:
            lexicon = load_lexicon_rows(con)
        finally:
            con.close()

    templated = templatize_query(text, lexicon)
    by_surface = {r["surface"]: r for r in lexicon}
    words, _tags = tokenize(templated, db_path=path)
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = (tok or "").strip()
        if not t or t in seen:
            return
        seen.add(t)
        tokens.append(t)

    for w in words:
        if w in STOPWORDS or w in PLACEHOLDER.values():
            continue
        if len(w) < 2 and not w.isascii():
            continue
        if _PURE_NUM.match(w) or not _KEEP_CHAR.search(w):
            continue
        row = by_surface.get(w)
        if row is not None:
            if not _keep_tag(row["tag"]):
                continue
            _add(w)
            can = str(row.get("canonical") or "")
            if can != w and any("\u4e00" <= ch <= "\u9fff" for ch in can):
                _add(can)
            alias = str((row.get("binds") or {}).get("alias_of") or "")
            if alias:
                _add(alias)
            continue
        if len(w) >= 2:
            _add(w)

    return {
        "query_text": templated,
        "keyword_tokens": tokens,
        "keyword_text": " ".join(tokens),
    }


def meta_put(con: Any, rows: dict[str, str]) -> None:
    for k, v in rows.items():
        con.execute(
            "INSERT OR REPLACE INTO golden_case_meta VALUES (?, ?)",
            [k, v],
        )


def replace_rows(con: Any, rows: list[dict[str, Any]]) -> None:
    ensure_tables(con)
    con.execute("DELETE FROM golden_case_store")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for row in rows:
        con.execute(
            """
            INSERT INTO golden_case_store (
              case_id, query_text, golden_sql, involved_tables, tags,
              keyword_text, keyword_tokens, embedding, embed_model,
              source, module, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?)
            """,
            [
                row["case_id"],
                row["query_text"],
                row["golden_sql"],
                row.get("involved_tables") or [],
                row.get("tags") or [],
                row.get("keyword_text") or "",
                row.get("keyword_tokens") or [],
                row.get("source") or "",
                row.get("module") or "",
                now,
            ],
        )


def score_keyword(
    query_tokens: list[str] | None,
    case_tokens: list[str] | None,
) -> tuple[float, int]:
    """Query-coverage: |q ∩ c| / |q|. Empty q → (0.0, 0)."""
    q = {str(t) for t in (query_tokens or []) if str(t).strip()}
    c = {str(t) for t in (case_tokens or []) if str(t).strip()}
    if not q:
        return 0.0, 0
    n = len(q & c)
    return n / len(q), n


def score_hybrid(
    score_kw: float,
    score_emb: float,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    a = min(max(float(alpha), 0.0), 1.0)
    return a * float(score_kw) + (1.0 - a) * float(score_emb)


def embed_texts(
    texts: list[str],
    *,
    model_name: str = EMBED_MODEL,
) -> Any:
    """L2-normalized float32 matrix [n, d]. Same model as kb_gate._embed_texts."""
    import numpy as np
    from fastembed import TextEmbedding

    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    model = TextEmbedding(model_name=model_name)
    vecs = list(model.embed(texts))
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / norms


def fill_embeddings(
    con: Any,
    *,
    model_name: str = EMBED_MODEL,
) -> int:
    """Offline: embed each query_text. Does not touch keyword_*."""
    rows = con.execute(
        "SELECT case_id, query_text FROM golden_case_store ORDER BY case_id"
    ).fetchall()
    if not rows:
        return 0
    mat = embed_texts([str(q or "") for _cid, q in rows], model_name=model_name)
    if int(mat.shape[0]) != len(rows):
        raise RuntimeError("embed row count mismatch")
    n = 0
    for i, (cid, _q) in enumerate(rows):
        vec = mat[i].astype("float32").tolist()
        con.execute(
            """
            UPDATE golden_case_store
            SET embedding = ?, embed_model = ?
            WHERE case_id = ?
            """,
            [vec, model_name, cid],
        )
        n += 1
    return n


def _as_vec(raw: Any) -> Any:
    import numpy as np

    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        vec = raw.astype(np.float32).reshape(-1)
    else:
        try:
            seq = list(raw)
        except TypeError:
            return None
        if not seq:
            return None
        vec = np.asarray(seq, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        return None
    nrm = float(np.linalg.norm(vec)) + 1e-9
    return vec / nrm


def _cosine(a: Any, b: Any) -> float:
    import numpy as np

    if a is None or b is None:
        return 0.0
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


def _token_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    try:
        return [str(x) for x in raw if str(x).strip()]
    except TypeError:
        return []


def golden_product_line_mismatch(con: Any) -> bool:
    """True when meta.product_line is set and differs from person.product_line.

    Missing meta key / empty / no person.product_line → False (old DBs stay open).
    """
    try:
        row = con.execute(
            "SELECT value FROM golden_case_meta WHERE key = 'product_line'"
        ).fetchone()
    except Exception:  # noqa: BLE001
        return False
    stored = str(row[0] or "").strip() if row else ""
    if not stored:
        return False
    try:
        prow = con.execute(
            "SELECT any_value(product_line) FROM person "
            "WHERE product_line IS NOT NULL AND trim(CAST(product_line AS VARCHAR)) <> ''"
        ).fetchone()
    except Exception:  # noqa: BLE001
        return False
    live = str(prow[0] or "").strip() if prow else ""
    if not live:
        return False
    return stored != live


def retrieve_golden_cases(
    question: str,
    db_path: Path | str,
    *,
    tau: float = DEFAULT_TAU,
    k: int = DEFAULT_TOP_K,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    alpha: float = DEFAULT_ALPHA,
    query_tokens: list[str] | None = None,
    query_emb: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve from ``golden_case_store``. Missing table / empty q → [].

    Keyword floor: overlap ≥ min_overlap. With embeddings, score is
    ``α·kw + (1-α)·cosine``; without, score is kw only (P4r).
    Pass ``query_tokens`` (and optional ``query_emb``) to skip jieba / fastembed.
    """
    import numpy as np
    import duckdb

    path = Path(db_path)
    embed_text = str(question or "")
    if query_tokens is None:
        try:
            cut = tokenize_query_keywords(question, path)
            qtok = list(cut.get("keyword_tokens") or [])
            embed_text = str(cut.get("query_text") or embed_text)
        except Exception:  # noqa: BLE001
            return []
    else:
        qtok = list(query_tokens)
    if not qtok:
        return []

    try:
        con = duckdb.connect(str(path), read_only=True)
        try:
            if golden_product_line_mismatch(con):
                return []
            rows = con.execute(
                """
                SELECT case_id, query_text, golden_sql, involved_tables,
                       keyword_tokens, source, module, embedding
                FROM golden_case_store
                """
            ).fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return []

    vecs = [_as_vec(r[7]) for r in rows]
    has_emb = any(v is not None for v in vecs)
    qv = None
    if query_emb is not None:
        qv = _as_vec(query_emb)
        if qv is not None:
            nrm = float(np.linalg.norm(qv)) + 1e-9
            qv = qv / nrm
    elif has_emb:
        try:
            mat = embed_texts([embed_text])
            qv = mat[0] if mat.shape[0] else None
        except Exception:  # noqa: BLE001
            qv = None

    scored: list[dict[str, Any]] = []
    for row, cvec in zip(rows, vecs, strict=True):
        case_id, query_text, golden_sql, tables, ctok, source, module, _emb = row
        s_kw, n = score_keyword(qtok, _token_list(ctok))
        if n < min_overlap:
            continue
        if has_emb and qv is not None:
            s = score_hybrid(s_kw, _cosine(qv, cvec), alpha=alpha)
        else:
            s = s_kw
        if s < tau:
            continue
        scored.append(
            {
                "case_id": str(case_id or ""),
                "query_text": str(query_text or ""),
                "golden_sql": str(golden_sql or ""),
                "involved_tables": _token_list(tables),
                "source": str(source or ""),
                "module": str(module or ""),
                "score": s,
                "score_kw": s_kw,
                "overlap": n,
            }
        )
    scored.sort(
        key=lambda r: (-r["score"], -r["overlap"], r["source"], r["case_id"])
    )
    uniq: list[dict[str, Any]] = []
    seen: set[str] = set()
    cap = max(int(k), 0)
    for row in scored:
        src = row["source"] or row["case_id"]
        if src in seen:
            continue
        seen.add(src)
        uniq.append(row)
        if len(uniq) >= cap:
            break
    return uniq


def format_golden_hits(hits: list[dict[str, Any]] | None) -> str:
    """LLM-facing block. Empty hits → empty string (do not inject a header)."""
    if not hits:
        return ""
    lines = [f"{HIT_MARKER}{REWRITE_HINT}"]
    for h in hits:
        src = (h.get("source") or h.get("case_id") or "").strip()
        qt = str(h.get("query_text") or "").strip()
        sql = str(h.get("golden_sql") or "").rstrip()
        lines.append(f"- {src} 「{qt}」")
        lines.append("```sql")
        lines.append(sql)
        lines.append("```")
    return "\n".join(lines)
