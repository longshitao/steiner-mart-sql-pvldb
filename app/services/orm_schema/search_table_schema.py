"""search_table_schema — map NL / business terms to physical DB schema (FTS).

Catalog metadata comes from DuckDB briefing_sections S7 YAML, not a git path.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.services.orm_schema.fts_field_weights import match_bm25_score_sql
from app.services.orm_schema.fts_stopwords import keep_fts_token
from app.services.orm_schema.hidden_columns import drop_hidden_column_hits

TOOL_NAME = "search_table_schema"
TOOL_DESCRIPTION = """将自然语言查询（含业务口语、俗称或同义词）映射并检索为数据库物理 Schema。

输入：用户的自然语言提问或业务关键词（如“业代本周销量”）。

输出：匹配到的物理表名、字段名、指标公式及注释摘要。

约束：不返回数据行；不生成 JOIN 路径（多表须先调 resolve_join_closure，ON 只抄返回 on_sql）。"""
FETCH_LIMIT = 12
HARD_SCORE_FLOOR = 0.40
REL_SCORE_THRESHOLD = 0.60
CLIFF_RATIO = 0.50
MAX_RECOMMEND = 2
MAX_REST = 3
_SEP = re.compile(r"[\s,，、;/|]+")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_KEEP = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)

_ROLE_ZH = {
    "fact": "事实表",
    "dim": "维度表",
    "summary": "周汇总",
    "trend": "趋势表",
    "view": "视图",
    "meta": "元数据表",
}


def _require_con(*, con: Any | None = None, db_path: Path | str | None = None) -> tuple[Any, bool]:
    if con is not None:
        return con, False
    if db_path is None:
        raise TypeError("search_table_schema requires con= or db_path=")
    from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

    return open_readonly_counted(db_path), True


def normalize_query(
    query: str,
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> str:
    """Space-normalize query; Chinese segments via jieba(+intent_lexicon)."""
    q = (query or "").strip()
    if not q:
        return ""
    parts = [p for p in _SEP.split(q) if p]
    out: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        t = tok.strip()
        if not t or t in seen or not _KEEP.search(t) or not keep_fts_token(t):
            return
        seen.add(t)
        out.append(t)

    tokenize = None
    try:
        from app.services.orm_intent.jieba_lexicon import tokenize as _tok

        tokenize = _tok
    except Exception:
        tokenize = None

    for p in parts:
        if _IDENT.fullmatch(p) or re.fullmatch(r"\d{4}-W\d{2}", p):
            add(p)
            continue
        if tokenize is not None:
            try:
                words, _ = tokenize(p, db_path=db_path, con=con)
                for w in words:
                    add(w)
            except Exception:
                add(p)
        else:
            add(p)
    return " ".join(out)


def _query_terms(query: str) -> list[str]:
    return [t for t in query.split() if t]


def _matched_terms(terms: list[str], *fields: str | None) -> list[str]:
    blob = " ".join(f for f in fields if f)
    hit: list[str] = []
    for t in terms:
        if t and t in blob:
            hit.append(t)
    return hit


def _kind_sql(kind: str) -> str:
    k = (kind or "all").strip().lower()
    if k in ("", "all"):
        return "all"
    if k == "metric":
        return "column"
    if k in ("table", "column"):
        return k
    raise ValueError(f"unsupported kind: {kind!r}")


def _load_catalog_from_s7(con: Any) -> dict[str, dict[str, Any]]:
    """table_name -> {kind, role, business_name, primary_key} from S7 YAML."""
    from app.services.orm_schema.render_schema_catalog import load_schema_catalog_from_con

    raw = load_schema_catalog_from_con(con)
    tables: dict[str, dict[str, Any]] = {}
    for t in raw.get("tables") or []:
        name = t.get("name")
        if not name:
            continue
        tables[name] = {
            "kind": t.get("kind") or "table",
            "role": t.get("role") or "",
            "business_name": t.get("business_name") or "",
            "primary_key": list(t.get("primary_key") or []),
        }
    return tables


def _role_label(role: str, kind: str) -> str:
    if role in _ROLE_ZH:
        return _ROLE_ZH[role]
    if kind == "view":
        return "视图"
    return "表"


def _short_biz(text: str | None, *, fallback: str = "") -> str:
    s = (text or "").strip()
    if not s:
        return fallback
    for sep in ("；", ";", "——", "—"):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    return s[:48]


def _group_tables(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for h in hits:
        table = (h.get("table") or "").strip()
        if not table:
            continue
        score = float(h.get("score") or 0.0)
        rank = int(h.get("rank") or 10**9)
        b = buckets.setdefault(
            table,
            {
                "table": table,
                "best_score": score,
                "best_rank": rank,
                "cols": {},
                "table_biz_hit": None,
            },
        )
        if score > b["best_score"]:
            b["best_score"] = score
        if rank < b["best_rank"]:
            b["best_rank"] = rank
        col = h.get("column")
        if not col:
            if h.get("business_name"):
                b["table_biz_hit"] = h.get("business_name")
            continue
        prev = b["cols"].get(col)
        if prev is None or score > prev["score"]:
            b["cols"][col] = {
                "score": score,
                "rank": rank,
                "business_name": h.get("business_name") or "",
            }
    ordered = sorted(
        buckets.values(), key=lambda x: (-x["best_score"], x["best_rank"], x["table"])
    )
    return ordered


def _apply_hard_floor(
    ordered: list[dict[str, Any]],
    *,
    floor: float = HARD_SCORE_FLOOR,
) -> list[dict[str, Any]]:
    return [t for t in ordered if float(t.get("best_score") or 0.0) >= floor]


def _pick_recommend_rest(
    ordered: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not ordered:
        return [], []
    best = ordered[0]["best_score"] or 1e-9
    for t in ordered:
        t["score_rel"] = t["best_score"] / best

    pool = [t for t in ordered if t["score_rel"] >= REL_SCORE_THRESHOLD]
    if not pool:
        pool = ordered[:1]

    clipped: list[dict[str, Any]] = [pool[0]]
    for i in range(len(pool) - 1):
        prev_s = pool[i]["best_score"] or 1e-9
        next_s = pool[i + 1]["best_score"]
        if next_s < CLIFF_RATIO * prev_s:
            break
        clipped.append(pool[i + 1])

    recommend = clipped[:MAX_RECOMMEND]
    rec_names = {x["table"] for x in recommend}
    rest = [t for t in ordered if t["table"] not in rec_names][:MAX_REST]
    return recommend, rest


def _disambiguation(
    display: list[dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
) -> list[str]:
    col_map: dict[str, list[dict[str, Any]]] = {}
    for t in display:
        for col, meta in (t.get("cols") or {}).items():
            col_map.setdefault(col, []).append(
                {
                    "table": t["table"],
                    "biz": _short_biz(meta.get("business_name"), fallback=col),
                    "pk": list(
                        (catalog.get(t["table"]) or {}).get("primary_key")
                        or t.get("primary_key")
                        or []
                    ),
                    "table_biz": t.get("business_name") or t["table"],
                }
            )
    tips: list[str] = []
    for col, appearances in sorted(col_map.items()):
        if len(appearances) < 2:
            continue
        bizs = {a["biz"] for a in appearances}
        pks = {tuple(a["pk"]) for a in appearances}
        if len(bizs) <= 1 and len(pks) <= 1:
            continue
        parts = []
        for a in appearances:
            grain = "+".join(a["pk"]) if a["pk"] else "键未知"
            parts.append(f"{a['table']}（{a['table_biz']}，粒度 {grain}）")
        tips.append(f"- `{col}`：{'；'.join(parts)}——勿跨粒度混比。")
    return tips


def _format_feedback(
    *,
    ok: bool,
    query: str,
    hits: list[dict[str, Any]],
    reason: str | None = None,
    catalog: dict[str, dict[str, Any]] | None = None,
    table_meta: dict[str, dict[str, Any]] | None = None,
) -> str:
    if not ok:
        if reason == "empty_query":
            return "【schema 检索失败】query 为空，请传入业务词/指标/表列片段。"
        if reason == "backend_error":
            return (
                "【schema 检索失败】全文检索不可用（LOAD fts / match_bm25）。\n"
                "不要臆造表列名；本轮勿继续写 SQL。"
            )
        return f"【schema 检索失败】{reason or 'unknown'}"

    if not hits:
        return (
            f"【schema 检索】query「{query}」匹配到 0 张表。\n"
            "- 可更换 keywords（更具体的业务词/指标/表列名）后再次调用本工具；\n"
            "- 或请用户补充查询信息（要查的对象、指标、时间范围等）后再检索。"
        )

    catalog = catalog or {}
    table_meta = table_meta or {}
    ordered = _apply_hard_floor(_group_tables(hits))
    if not ordered:
        return (
            f"【schema 检索】query「{query}」匹配到 0 张表。\n"
            "- 可更换 keywords（更具体的业务词/指标/表列名）后再次调用本工具；\n"
            "- 或请用户补充查询信息（要查的对象、指标、时间范围等）后再检索。"
        )
    for t in ordered:
        name = t["table"]
        cat = catalog.get(name) or {}
        tm = table_meta.get(name) or {}
        t["business_name"] = (
            tm.get("business_name")
            or t.get("table_biz_hit")
            or cat.get("business_name")
            or name
        )
        t["primary_key"] = list(tm.get("primary_key") or cat.get("primary_key") or [])
        t["role"] = cat.get("role") or ""
        t["kind"] = cat.get("kind") or "table"
        t["role_label"] = _role_label(t["role"], t["kind"])

    recommend, rest = _pick_recommend_rest(ordered)
    lines = [
        f"【schema 检索】query「{query}」· 候选 {len(ordered)} 张表，展开推荐 {len(recommend)} 张"
    ]
    for i, t in enumerate(recommend, start=1):
        rel = t.get("score_rel", 0.0)
        lines.append(
            f"### {i}. `{t['table']}` [{t['role_label']}] ⭐推荐（score_rel={rel:.2f}）"
        )
        lines.append(f"- 表含义：{t['business_name']}")
        cols_sorted = sorted(
            t["cols"].items(), key=lambda kv: (-kv[1]["score"], kv[1]["rank"], kv[0])
        )
        if cols_sorted:
            bits = []
            for col, meta in cols_sorted[:6]:
                biz = _short_biz(meta.get("business_name"), fallback="")
                bits.append(f"`{col}`（{biz}）" if biz else f"`{col}`")
            lines.append(f"- 命中字段：{'；'.join(bits)}")
        else:
            lines.append("- 命中字段：（表级命中）")
        if t["primary_key"]:
            lines.append(f"- 常用键：{', '.join(t['primary_key'])}")

    if rest:
        lines.append("")
        lines.append("其余命中：")
        for t in rest:
            lines.append(f"- `{t['table']}` — {t['business_name']}")

    tips = _disambiguation(recommend + rest, catalog)
    if tips:
        lines.append("")
        lines.append("⚠️ 同名列消歧（仅基于已注厚元数据）：")
        lines.extend(tips)

    return "\n".join(lines)


def _load_table_meta(con: Any, table_names: list[str]) -> dict[str, dict[str, Any]]:
    if not table_names:
        return {}
    placeholders = ", ".join(["?"] * len(table_names))
    sql = f"""
    SELECT table_name, business_name, pk_columns_json
    FROM orm_search_card
    WHERE kind = 'table' AND table_name IN ({placeholders})
    """
    out: dict[str, dict[str, Any]] = {}
    try:
        rows = con.execute(sql, table_names).fetchall()
    except Exception:
        return out
    for table_name, business_name, pk_json in rows:
        pk: list[str] = []
        if pk_json:
            try:
                pk = list(json.loads(pk_json))
            except Exception:
                pk = []
        out[table_name] = {"business_name": business_name or "", "primary_key": pk}
    return out


def search_table_schema(
    query: str,
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
    kind: str = "all",
    table_hint: str | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Search table/column schema. Catalog comes from DuckDB S7, not a YAML path."""
    q = normalize_query(query, con=con, db_path=db_path)
    lex_con = con

    def _done(payload: dict[str, Any]) -> dict[str, Any]:
        from app.services.orm_intent.term_notice import build_search_term_notices

        payload["term_notices"] = build_search_term_notices(
            query,
            list(payload.get("hits") or []),
            con=lex_con,
        )
        return payload

    if not q:
        return _done({
            "ok": False,
            "tool": TOOL_NAME,
            "query": query,
            "kind": kind,
            "table_hint": table_hint,
            "hit_count": 0,
            "hits": [],
            "reason": "empty_query",
            "feedback": _format_feedback(ok=False, query="", hits=[], reason="empty_query"),
        })

    try:
        kind_f = _kind_sql(kind)
    except ValueError as e:
        return _done({
            "ok": False,
            "tool": TOOL_NAME,
            "query": q,
            "kind": kind,
            "table_hint": table_hint,
            "hit_count": 0,
            "hits": [],
            "reason": "bad_kind",
            "feedback": f"【schema 检索失败】{e}",
        })

    limit = FETCH_LIMIT if top_k is None else max(1, min(int(top_k), 20))
    hint = (table_hint or "").strip() or None
    c, own = _require_con(con=con, db_path=db_path)
    lex_con = c

    try:
        try:
            c.execute("LOAD fts;")
        except Exception as e:
            return _done({
                "ok": False,
                "tool": TOOL_NAME,
                "query": q,
                "kind": kind,
                "table_hint": hint,
                "hit_count": 0,
                "hits": [],
                "reason": "backend_error",
                "error": f"LOAD fts failed: {e}",
                "feedback": _format_feedback(
                    ok=False, query=q, hits=[], reason="backend_error"
                ),
            })

        sql = f"""
        SELECT
          c.card_id,
          c.kind,
          c.table_name,
          c.column_name,
          c.business_name,
          c.synonyms,
          c.snippet,
          c.dtype,
          c.is_pk,
          c.fk_to,
          c.pk_columns_json,
          c.weight,
          c.search_text,
          {match_bm25_score_sql()} AS score
        FROM orm_search_card AS c
        WHERE fts_main_orm_search_card.match_bm25(c.card_id, ?) IS NOT NULL
          AND lower(coalesce(c.column_name, '')) <> 'fullness_ratio'
          AND (? = 'all' OR c.kind = ?)
          AND (? IS NULL OR c.table_name = ?)
        ORDER BY score DESC NULLS LAST
        LIMIT ?
        """
        from app.services.orm_schema.ablation_config import get_ablation_config

        ab = get_ablation_config()
        try:
            rows = c.execute(
                sql, [q, q, q, q, kind_f, kind_f, hint, hint, limit]
            ).fetchall()
            cols = [d[0] for d in c.description]
        except Exception as e:
            return _done({
                "ok": False,
                "tool": TOOL_NAME,
                "query": q,
                "kind": kind,
                "table_hint": hint,
                "hit_count": 0,
                "hits": [],
                "reason": "backend_error",
                "error": f"match_bm25 failed: {e}",
                "feedback": _format_feedback(
                    ok=False, query=q, hits=[], reason="backend_error"
                ),
            })

        terms = _query_terms(q)
        if ab.no_neg_strip and terms:
            # 消融臂：模拟未剥离否定从句时的原始注释匹配污染
            existing_ids = {r[0] for r in rows}
            cand_rows = c.execute(
                """
                SELECT card_id, kind, table_name, column_name, business_name,
                       synonyms, snippet, dtype, is_pk, fk_to, pk_columns_json,
                       weight, search_text, 0.0 AS score
                FROM orm_search_card
                WHERE lower(coalesce(column_name, '')) <> 'fullness_ratio'
                  AND (? = 'all' OR kind = ?)
                  AND (? IS NULL OR table_name = ?)
                """,
                [kind_f, kind_f, hint, hint],
            ).fetchall()
            neg_re = re.compile(
                r"(?:勿当|不要当|非成交|不是成交|禁止用|切勿|do\s+not\s+use|not\s+for)[^。；;]*",
                re.I,
            )
            merged_rows = list(rows)
            for cr in cand_rows:
                if cr[0] in existing_ids:
                    continue
                snip = str(cr[6] or "")
                neg_blob = " ".join(neg_re.findall(snip))
                if any(t in neg_blob for t in terms):
                    merged_rows.append(cr)
            scored_merged: list[tuple[float, tuple[Any, ...]]] = []
            for mr in merged_rows:
                base_s = float(mr[13] or 0.0)
                snip = str(mr[6] or "")
                neg_blob = " ".join(neg_re.findall(snip))
                neg_hits = sum(1 for t in terms if t in neg_blob)
                boost = neg_hits * 2.5 * float(mr[11] or 1.0)
                scored_merged.append((base_s + boost, mr))
            scored_merged.sort(key=lambda x: -x[0])
            rows = [(*mr[:-1], s) for s, mr in scored_merged[:limit]]
        raw_hits: list[dict[str, Any]] = []
        for i, row in enumerate(rows, start=1):
            rec = dict(zip(cols, row))
            score = float(rec["score"] or 0.0)
            pk_cols = None
            if rec.get("pk_columns_json"):
                try:
                    pk_cols = json.loads(rec["pk_columns_json"])
                except Exception:
                    pk_cols = None
            out_kind = rec["kind"]
            if (kind or "").lower() == "metric":
                out_kind = "metric"
            raw_hits.append(
                {
                    "rank": i,
                    "kind": out_kind,
                    "table": rec["table_name"],
                    "column": rec["column_name"],
                    "score": round(score, 6),
                    "matched_terms": _matched_terms(
                        terms,
                        rec.get("search_text"),
                        rec.get("synonyms"),
                        rec.get("business_name"),
                    ),
                    "business_name": rec.get("business_name"),
                    "synonyms": rec.get("synonyms"),
                    "snippet": rec.get("snippet") or "",
                    "pk_columns": pk_cols,
                    "dtype": rec.get("dtype"),
                    "fk_to": rec.get("fk_to"),
                }
            )

        try:
            catalog = _load_catalog_from_s7(c)
        except Exception as e:
            return _done({
                "ok": False,
                "tool": TOOL_NAME,
                "query": q,
                "kind": kind,
                "table_hint": hint,
                "hit_count": 0,
                "hits": [],
                "reason": "s7_missing",
                "error": str(e),
                "feedback": f"【schema 检索失败】briefing_sections 缺少可用 S7：{e}",
            })
        floored_hits = drop_hidden_column_hits(
            [h for h in raw_hits if float(h.get("score") or 0.0) >= HARD_SCORE_FLOOR]
        )
        ordered = _apply_hard_floor(_group_tables(floored_hits))
        if not ordered:
            return _done({
                "ok": True,
                "tool": TOOL_NAME,
                "query": q,
                "kind": kind or "all",
                "table_hint": hint,
                "hit_count": 0,
                "hits": [],
                "feedback": _format_feedback(ok=True, query=q, hits=[]),
                "reason": "below_score_floor",
            })

        table_names = sorted({h["table"] for h in floored_hits if h.get("table")})
        table_meta = _load_table_meta(c, table_names)
        feedback = _format_feedback(
            ok=True,
            query=q,
            hits=floored_hits,
            catalog=catalog,
            table_meta=table_meta,
        )
        return _done({
            "ok": True,
            "tool": TOOL_NAME,
            "query": q,
            "kind": kind or "all",
            "table_hint": hint,
            "hit_count": len(floored_hits),
            "hits": floored_hits,
            "feedback": feedback,
        })
    finally:
        if own and c is not None:
            c.close()


search_models = search_table_schema
