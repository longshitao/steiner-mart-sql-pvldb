#!/usr/bin/env python3
"""Experimental intent_preprocess (orm_code_graph) — slim LLM IO per design §11.5.

Does not replace production ``app.services.intent_preprocess_rules`` until accepted.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "inventory_weekly.duckdb"

# --- detectors (regex; lexicon supplements) ---------------------------------

_ISO_WEEK_RE = re.compile(r"(?i)20\d{2}-W(\d{2})")
_WEEK_NUM_RE = re.compile(
    r"(?<!\d)(?:20\d{2}-)?W?(?P<a>\d{1,2})\s*周?|(?<!\d)(?P<b>\d{1,2})\s*W(?!\d)",
    re.I,
)
_TOP_N_RE = re.compile(
    r"(?i)(?:top|TOP)\s*[-_]?\s*(\d+)|"
    r"前\s*(\d+)\s*[个名家条项]?|"
    r"后\s*(\d+)\s*[个名家条项]?"
)
_TOP_FEW_RE = re.compile(r"前\s*几|后\s*几")
_LAST_2_RE = re.compile(r"连续\s*两\s*周|近\s*两\s*周|两\s*周")

_RANK_KWS = (
    "排名",
    "排行",
    "谁最高",
    "谁最好",
    "谁的销量最高",
    "由高到低",
    "从高到低",
    "进步最快",
    "最快进步",
    "第一名",
    "最高",
    "最好的",
    "卖的最好",
    "卖得最好",
)
_FOLLOW_KWS = ("加上", "追加", "再看", "再加上", "补上", "补一下", "补充")
_FOLLOW_FIELDS = ("门店名", "店名", "地址", "电话", "联系方式", "字段", "一列")

# surface → balances-oriented bind (design: primary fact grain)
_METRIC_BIND: dict[str, dict[str, str]] = {
    "销量": {"surface": "销量", "table": "balances", "column": "sales_qty_7d"},
    "销售": {"surface": "销量", "table": "balances", "column": "sales_qty_7d"},
    "出货": {"surface": "销量", "table": "balances", "column": "sales_qty_7d"},
    "库存": {"surface": "库存", "table": "balances", "column": "on_hand_qty"},
    "现货": {"surface": "库存", "table": "balances", "column": "on_hand_qty"},
    "存量": {"surface": "库存", "table": "balances", "column": "on_hand_qty"},
    "断货": {"surface": "断货", "table": "balances", "column": "status"},
    "缺货": {"surface": "断货", "table": "balances", "column": "status"},
    "投诉": {"surface": "投诉", "table": "complaints", "column": "complaint_id"},
}

_ALL_WEEKS_SURFACES = frozenset(
    {
        "最近",
        "近期",
        "近几天",
        "这几天",
        "近几周",
        "这几周",
        "近三周",
        "近3周",
        "最近三周",
        "这几周",
    }
)
_LATEST_SURFACES = frozenset(
    {"本周", "最近一周", "这周", "这一周", "latest_week", "this_week"}
)
_PREV_SURFACES = frozenset({"上周", "上一周", "prev_week"})

_PHRASE_SUBJECTS = (
    ("业绩最好的是谁", "五业代排名宇宙", True),
    ("谁业绩最好", "五业代排名宇宙", True),
    ("五业代", "五业代", False),
)

_UNIVERSE = (
    ("每一个SKU", "全SKU宇宙"),
    ("每个SKU", "全SKU宇宙"),
    ("全SKU", "全SKU宇宙"),
    ("所有SKU", "全SKU宇宙"),
    ("全片区", "全片区"),
    ("SKU", "SKU维度"),
)


def _json_loads(s: str | None) -> dict[str, Any]:
    if not s:
        return {}
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else {}
    except json.JSONDecodeError:
        return {}


def load_week_universe(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    rows = con.execute(
        """
        SELECT DISTINCT iso_week FROM balances
        WHERE iso_week IS NOT NULL AND CAST(iso_week AS VARCHAR) <> ''
        ORDER BY iso_week
        """
    ).fetchall()
    weeks = [str(r[0]).strip() for r in rows if r and r[0]]
    num_map: dict[int, str] = {}
    for w in weeks:
        m = _ISO_WEEK_RE.fullmatch(w) or _ISO_WEEK_RE.search(w)
        if m:
            try:
                num_map[int(m.group(1))] = w
            except ValueError:
                pass
    return {
        "all_weeks": weeks,
        "latest_week": weeks[-1] if weeks else None,
        "prev_week": weeks[-2] if len(weeks) >= 2 else (weeks[-1] if weeks else None),
        "week_num_to_iso": num_map,
    }


def load_lexicon(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        SELECT surface, canonical, tag, binds_json
        FROM intent_lexicon
        ORDER BY length(surface) DESC, surface
        """
    ).fetchall()
    out: list[dict[str, Any]] = []
    for surface, canonical, tag, binds_json in rows:
        out.append(
            {
                "surface": str(surface),
                "canonical": str(canonical or surface),
                "tag": str(tag or ""),
                "binds": _json_loads(binds_json if isinstance(binds_json, str) else None),
            }
        )
    return out


def _contains_any(text: str, kws: tuple[str, ...] | list[str]) -> bool:
    return any(k and k in text for k in kws)


def detect_top_n(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Regex for arbitrary N wins when digits present; else lexicon / 前几个."""
    m = _TOP_N_RE.search(text)
    if m:
        g0 = m.group(0)
        n_s = m.group(1) or m.group(2) or m.group(3)
        n = int(n_s)
        if re.match(r"(?i)top", g0.lstrip()):
            side = "top"
        elif g0.lstrip().startswith("后"):
            side = "bottom"
        else:
            side = "top"
        return {"n": n, "side": side, "surface": re.sub(r"\s+", "", g0)}

    best: dict[str, Any] | None = None
    best_len = -1
    for item in lexicon:
        binds = item["binds"] or {}
        if binds.get("order") is not None:
            continue
        if binds.get("side") is None and binds.get("n") is None:
            continue
        if item.get("canonical") not in {"top_n", None} and "n" not in binds:
            # allow rows with side/n even if canonical differs
            if "side" not in binds:
                continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            best = {"surface": surf, "side": binds.get("side") or "top"}
            if binds.get("n") is not None:
                best["n"] = int(binds["n"])
    if best:
        return best
    m2 = _TOP_FEW_RE.search(text)
    if m2:
        side = "bottom" if "后" in m2.group(0) else "top"
        return {"side": side, "surface": re.sub(r"\s+", "", m2.group(0))}
    return None


def detect_sort_order(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    best_len = -1
    for item in lexicon:
        binds = item.get("binds") or {}
        if "order" not in binds:
            continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            best = {"order": str(binds["order"]), "surface": surf}
    return best


def detect_time_mode(
    text: str,
    *,
    lexicon: list[dict[str, Any]],
    week_universe: dict[str, Any],
) -> dict[str, Any]:
    """Return week_mode hint, surface, parsed explicit weeks."""
    parsed: list[str] = []
    num_map: dict[int, str] = dict(week_universe.get("week_num_to_iso") or {})

    for m in _ISO_WEEK_RE.finditer(text):
        w = re.sub(r"(?i)w", "W", m.group(0))
        if w not in parsed:
            parsed.append(w)
    for m in _WEEK_NUM_RE.finditer(text):
        raw = m.group("a") or m.group("b")
        if not raw:
            continue
        try:
            n = int(raw)
        except ValueError:
            continue
        iso = num_map.get(n)
        if iso and iso not in parsed:
            parsed.append(iso)

    surface = ""
    mode_from_lex: str | None = None
    # longest TIME_* surface in text
    best_len = -1
    for item in lexicon:
        tag = item["tag"]
        if not (tag.startswith("TIME") or tag == "TIME_REL" or tag == "TIME_WEEK"):
            continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            surface = surf
            can = str(item.get("canonical") or "")
            if can in ("all_weeks", "last_3_weeks") or surf in _ALL_WEEKS_SURFACES:
                mode_from_lex = "all_weeks"
            elif can in _LATEST_SURFACES or surf in _LATEST_SURFACES:
                mode_from_lex = "latest_week"
            elif can in _PREV_SURFACES or surf in _PREV_SURFACES:
                mode_from_lex = "prev_week"
            elif tag == "TIME_WEEK" or can.startswith("2026-W"):
                mode_from_lex = "explicit"
                if can.startswith("2026-W") and can not in parsed:
                    parsed.append(can)

    # bare 最近 etc. even if lexicon stale
    for s in sorted(_ALL_WEEKS_SURFACES, key=len, reverse=True):
        if s in text and len(s) > best_len:
            surface = s
            mode_from_lex = "all_weeks"
            best_len = len(s)
            break
    for s in sorted(_LATEST_SURFACES, key=len, reverse=True):
        if s in text and s not in ("latest_week", "this_week") and len(s) > best_len:
            surface = s
            mode_from_lex = "latest_week"
            best_len = len(s)
            break

    last_2 = bool(_LAST_2_RE.search(text))
    has_time = bool(parsed) or bool(mode_from_lex) or last_2
    return {
        "has_time": has_time,
        "parsed_weeks": parsed,
        "surface": surface,
        "mode_from_lex": mode_from_lex,
        "last_2": last_2,
    }


def detect_metric(text: str) -> dict[str, str] | None:
    for kw, bind in _METRIC_BIND.items():
        if kw in text:
            return dict(bind)
    return None


def detect_entities(
    text: str,
    *,
    lexicon: list[dict[str, Any]],
    con: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    reps: list[dict[str, Any]] = []
    catalogs: list[dict[str, Any]] = []
    stores: list[dict[str, Any]] = []
    seen_rep: set[str] = set()
    seen_cat: set[str] = set()
    seen_store: set[str] = set()

    for item in lexicon:
        surf = item["surface"]
        if not surf or surf not in text:
            continue
        tag = item["tag"]
        binds = item["binds"] or {}
        if tag in {"PER", "REP"} and binds.get("person_id"):
            pid = str(binds["person_id"])
            if pid not in seen_rep:
                seen_rep.add(pid)
                reps.append({"name": surf, "person_id": pid})
        elif tag == "CATALOG" and binds.get("catalog_id"):
            cid = str(binds["catalog_id"])
            if cid not in seen_cat:
                seen_cat.add(cid)
                catalogs.append({"name": surf, "catalog_id": cid})
        elif tag == "STORE":
            if surf in seen_store:
                continue
            seen_store.add(surf)
            n = con.execute(
                "SELECT count(*) FROM stores WHERE store_name = ?", [surf]
            ).fetchone()
            cnt = int(n[0]) if n else 0
            if cnt == 1:
                sid = binds.get("store_id") or con.execute(
                    "SELECT store_id FROM stores WHERE store_name = ? LIMIT 1", [surf]
                ).fetchone()
                sid = sid[0] if isinstance(sid, tuple) else sid
                stores.append(
                    {"name": surf, "store_id": str(sid), "unique": True}
                )
            else:
                stores.append({"name": surf, "unique": False})

    # catalog name without binds: resolve from categories table
    if "包装饮用水" in text and not any(
        c.get("name") == "包装饮用水" for c in catalogs
    ):
        row = con.execute(
            "SELECT catalog_id FROM categories WHERE catalog_name = ? LIMIT 1",
            ["包装饮用水"],
        ).fetchone()
        if row:
            catalogs.append({"name": "包装饮用水", "catalog_id": str(row[0])})

    out: dict[str, Any] = {}
    if reps:
        out["reps"] = reps
    if catalogs:
        out["catalogs"] = catalogs
    if stores:
        out["stores"] = stores
    return out


def detect_facts(
    text: str,
    *,
    prior_sql_basis: str | None,
    lexicon: list[dict[str, Any]],
    week_universe: dict[str, Any],
    con: duckdb.DuckDBPyConnection,
) -> dict[str, Any]:
    t = (text or "").strip()
    time_info = detect_time_mode(t, lexicon=lexicon, week_universe=week_universe)
    top_n = detect_top_n(t, lexicon)
    is_ranking = (
        _contains_any(t, _RANK_KWS)
        or bool(re.search(r"(?i)\btop\b", t))
        or bool(top_n)
    )
    phrase_subject = ""
    phrase_is_ranking = False
    for match, subj, is_rank in _PHRASE_SUBJECTS:
        if match in t:
            phrase_subject = subj
            phrase_is_ranking = is_rank
            if is_rank:
                is_ranking = True
            break

    entities = detect_entities(t, lexicon=lexicon, con=con)
    universe_subject = ""
    if not phrase_subject:
        for match, subj in sorted(_UNIVERSE, key=lambda x: len(x[0]), reverse=True):
            if match in t:
                universe_subject = subj
                break
        if not universe_subject and "业代" in t:
            universe_subject = "业代"
        if not universe_subject and "门店" in t and not entities.get("reps"):
            universe_subject = "门店（片区口径）"
        if not universe_subject and "片区" in t:
            universe_subject = "片区"

    has_entity = bool(entities)
    has_subject = bool(phrase_subject or has_entity or universe_subject)
    follow_kw = _contains_any(t, _FOLLOW_KWS)
    is_followup = follow_kw
    has_prior = bool((prior_sql_basis or "").strip())

    return {
        "text": t,
        "time": time_info,
        "is_ranking": is_ranking,
        "has_subject": has_subject,
        "phrase_subject": phrase_subject,
        "phrase_is_ranking": phrase_is_ranking,
        "universe_subject": universe_subject,
        "entities": entities,
        "is_followup": is_followup,
        "has_prior": has_prior,
        "metric": detect_metric(t),
        "top_n": top_n,
        "sort_order": detect_sort_order(t, lexicon),
        "week_universe": week_universe,
    }


def _resolve_iso_weeks(
    *,
    week_mode: str,
    time_info: dict[str, Any],
    week_universe: dict[str, Any],
) -> tuple[list[str], str]:
    """Return (iso_weeks, time_surface_for_feedback)."""
    all_w = list(week_universe.get("all_weeks") or [])
    latest = week_universe.get("latest_week")
    prev = week_universe.get("prev_week")
    parsed = list(time_info.get("parsed_weeks") or [])
    surface = str(time_info.get("surface") or "")

    if week_mode == "latest_week":
        return ([latest] if latest else parsed), (surface or "未指定")
    if week_mode == "all_weeks":
        return (all_w or parsed), (surface or "未指定")
    if week_mode == "prev_week":
        return ([prev] if prev else parsed), (surface or "上周")
    if week_mode == "last_2_weeks":
        w = all_w[-2:] if len(all_w) >= 2 else all_w
        return w, (surface or "近两周")
    if week_mode == "explicit" or parsed:
        return parsed, (surface or ",".join(parsed))
    # mode_from_lex fallback
    mfl = time_info.get("mode_from_lex")
    if mfl == "all_weeks":
        return all_w, (surface or "最近")
    if mfl == "latest_week":
        return ([latest] if latest else []), (surface or "本周")
    if mfl == "prev_week":
        return ([prev] if prev else []), (surface or "上周")
    if time_info.get("last_2"):
        w = all_w[-2:] if len(all_w) >= 2 else all_w
        return w, (surface or "近两周")
    return [], surface


def apply_rules(facts: dict[str, Any]) -> dict[str, Any]:
    time_info = facts["time"]
    wu = facts["week_universe"]
    rule_id = ""
    week_mode = "none"
    intent_clear = False
    keep_prior = False
    missing = ""
    risks: list[str] = []

    if facts["is_followup"] and facts["has_prior"]:
        rule_id = "R5_keep_prior"
        intent_clear = True
        keep_prior = True
        week_mode = "none"
    elif time_info.get("has_time") or time_info.get("parsed_weeks") or time_info.get(
        "mode_from_lex"
    ) or time_info.get("last_2"):
        rule_id = "R1_explicit_time"
        intent_clear = bool(
            facts["has_subject"]
            or facts["is_ranking"]
            or facts["phrase_subject"]
        )
        if time_info.get("parsed_weeks") and not time_info.get("mode_from_lex"):
            week_mode = "explicit"
        elif time_info.get("last_2") and not time_info.get("mode_from_lex"):
            week_mode = "last_2_weeks"
        else:
            week_mode = str(time_info.get("mode_from_lex") or "all_weeks")
            if week_mode == "explicit":
                week_mode = "explicit"
    elif facts["phrase_is_ranking"] or (
        facts["is_ranking"] and not time_info.get("has_time")
    ):
        rule_id = "R2b_best_who" if facts["phrase_is_ranking"] else "R2_ranking_default_week"
        intent_clear = True
        week_mode = "latest_week"
    elif facts["has_subject"] and not facts["is_ranking"]:
        rule_id = "R3_subject_all_weeks"
        intent_clear = True
        week_mode = "all_weeks"
    else:
        rule_id = "R4_unclear"
        intent_clear = False
        week_mode = "none"
        missing = "未识别到分析主体（片区/业代/品类/排名宇宙均未指定）"

    # ranking + explicit time already handled in R1 branch with intent_clear
    if rule_id == "R1_explicit_time" and facts["is_ranking"]:
        intent_clear = True

    iso_weeks, time_surface = _resolve_iso_weeks(
        week_mode=week_mode, time_info=time_info, week_universe=wu
    )
    # R1 with 最近-class must not leave empty weeks
    if rule_id == "R1_explicit_time" and not iso_weeks:
        if time_info.get("mode_from_lex") == "latest_week":
            iso_weeks = [wu["latest_week"]] if wu.get("latest_week") else []
            time_surface = time_surface or "本周"
        else:
            iso_weeks = list(wu.get("all_weeks") or [])
            time_surface = time_surface or "最近"

    top_n = facts.get("top_n")
    if top_n and top_n.get("n") is None:
        risks.append("未给出具体 N")
    if time_surface in {"近几天", "这几天", "近期"} or (
        time_info.get("surface") in {"近几天", "这几天", "近期"}
    ):
        risks.append(f"本库为周粒度，「{time_info.get('surface') or time_surface}」已按全部分析周落地")

    for st in (facts.get("entities") or {}).get("stores") or []:
        if st.get("unique") is False:
            risks.append(f"门店「{st['name']}」名称可能不唯一")

    metric = facts.get("metric")
    # secondary 断货 when primary is 销量
    if metric and metric.get("surface") == "销量" and (
        "断货" in facts["text"] or "缺货" in facts["text"]
    ):
        risks.append("「断货」未绑定独立指标列")

    return {
        "rule_id": rule_id,
        "intent_clear": intent_clear,
        "keep_prior": keep_prior,
        "week_mode": week_mode,
        "iso_weeks": [w for w in iso_weeks if w],
        "time_surface": time_surface,
        "metric": metric,
        "entities": facts.get("entities") or {},
        "top_n": top_n,
        "sort_order": facts.get("sort_order"),
        "phrase_subject": facts.get("phrase_subject") or "",
        "universe_subject": facts.get("universe_subject") or "",
        "missing": missing,
        "risks": risks,
        "text": facts["text"],
    }


def _format_subject(result: dict[str, Any]) -> str:
    parts: list[str] = []
    if result.get("phrase_subject"):
        parts.append(str(result["phrase_subject"]))
    ent = result.get("entities") or {}
    reps = ent.get("reps") or []
    if reps:
        bits = [f"「{r['name']}」({r['person_id']})" for r in reps]
        parts.append("业代" + "、".join(bits))
    cats = ent.get("catalogs") or []
    if cats:
        bits = [f"「{c['name']}」({c['catalog_id']})" for c in cats]
        parts.append("品类" + "、".join(bits))
    stores = ent.get("stores") or []
    for st in stores:
        if st.get("unique") and st.get("store_id"):
            parts.append(f"门店「{st['name']}」({st['store_id']})")
        else:
            parts.append(f"门店「{st['name']}」")
    if result.get("universe_subject") and not parts:
        parts.append(str(result["universe_subject"]))
    elif result.get("universe_subject") and result["universe_subject"] not in parts:
        # keep focus hints like 门店差异 only if useful
        us = str(result["universe_subject"])
        if us.startswith("门店") and "门店" in result.get("text", ""):
            if "差异" in result.get("text", "") or "哪些门店" in result.get("text", ""):
                parts.append("关注门店销量差异")
    if "差异" in result.get("text", "") and reps and not any(
        "差异" in p for p in parts
    ):
        parts.append("关注门店销量差异")
    return "；".join(parts) if parts else "（未点名实体）"


def format_intent_feedback(result: dict[str, Any]) -> str:
    if not result.get("ok", True) and result.get("intent_clear") is None:
        pass
    if result.get("ok") is False:
        reason = result.get("reason") or result.get("missing") or "unknown"
        return (
            "【意图预处理失败】\n"
            f"- [风险提醒]：{reason}\n"
            "- 门闩：本轮未锁定；禁止 query_duckdb_tool / generate_brief_tool"
        )

    if not result.get("intent_clear"):
        miss = result.get("missing") or "意图不清"
        lines = [
            "【意图未明】",
            f"- [风险提醒]：{miss}",
            "- 门闩：禁止 query_duckdb_tool / generate_brief_tool",
        ]
        return "\n".join(lines)

    lines = ["【意图已锁定】"]
    if result.get("keep_prior"):
        lines.append("- 模式：补字段续问（keep_prior）")
        for r in result.get("risks") or []:
            lines.append(f"- [风险提醒]：{r}")
        return "\n".join(lines)

    subj = _format_subject(result)
    if subj:
        lines.append(f"- 主体：{subj}")
    metric = result.get("metric")
    if metric:
        lines.append(
            f"- 指标：{metric['surface']} → {metric['table']}.{metric['column']}"
        )
    weeks = result.get("iso_weeks") or []
    if weeks:
        surf = result.get("time_surface") or "未指定"
        if len(weeks) == 1:
            lines.append(f"- 时间：{surf} → iso_week='{weeks[0]}'")
        else:
            inn = ",".join(f"'{w}'" for w in weeks)
            lines.append(f"- 时间：{surf} → iso_week IN ({inn})")
    elif result.get("time_surface") or result.get("time_window"):
        surf = result.get("time_surface") or result.get("time_window")
        win = result.get("time_window") or ""
        line = f"- 时间：{surf}"
        if win:
            line += f" → {win}"
        hint = str(result.get("time_sql_hint") or "").strip()
        if hint:
            line += f"；{hint}"
        lines.append(line)
    top_n = result.get("top_n")
    if top_n:
        if top_n.get("n") is not None:
            side = "前" if top_n.get("side") != "bottom" else "后"
            lines.append(f"- Top-N：{side}{top_n['n']}")
        else:
            lines.append(f"- Top-N：{top_n.get('surface') or '前几个'}")
    sort_order = result.get("sort_order")
    if sort_order:
        lines.append(f"- 排序：{sort_order.get('surface') or sort_order.get('order')}")
    for r in result.get("risks") or []:
        lines.append(f"- [风险提醒]：{r}")
    return "\n".join(lines)


def slim_llm_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Fields visible to the main LLM (no tokens / soft_hint)."""
    out: dict[str, Any] = {
        "ok": bool(result.get("ok", True)),
        "intent_clear": bool(result.get("intent_clear")),
        "feedback": str(result.get("feedback") or ""),
    }
    if result.get("keep_prior"):
        out["keep_prior"] = True
    weeks = result.get("iso_weeks") or []
    if weeks and not result.get("keep_prior"):
        out["iso_weeks"] = list(weeks)
    if result.get("time_window") and not result.get("keep_prior"):
        out["time_window"] = result["time_window"]
    if result.get("time_surface") and not result.get("keep_prior"):
        out["time_surface"] = result["time_surface"]
    if result.get("time_sql_hint") and not result.get("keep_prior"):
        out["time_sql_hint"] = result["time_sql_hint"]
    metric = result.get("metric")
    if metric and not result.get("keep_prior"):
        out["metric"] = metric
    ent = result.get("entities") or {}
    if ent and not result.get("keep_prior"):
        # strip store_id when not unique already done
        out["entities"] = ent
    if result.get("top_n"):
        out["top_n"] = result["top_n"]
    if result.get("sort_order"):
        out["sort_order"] = result["sort_order"]
    return out


def intent_preprocess(
    question: str,
    *,
    db_path: Path | str | None = None,
    prior_sql_basis: str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Any]:
    """Main entry. Returns full result + ``llm`` slim view."""
    q = (question or "").strip()
    if not q:
        full = {
            "ok": False,
            "reason": "empty_user_text",
            "intent_clear": False,
        }
        full["feedback"] = format_intent_feedback(full)
        full["llm"] = slim_llm_payload({**full, "ok": False})
        return full

    own = con is None
    path = Path(db_path) if db_path else DEFAULT_DB
    if own:
        con = duckdb.connect(str(path), read_only=True)
    assert con is not None
    try:
        wu = load_week_universe(con)
        lexicon = load_lexicon(con)
        facts = detect_facts(
            q,
            prior_sql_basis=prior_sql_basis,
            lexicon=lexicon,
            week_universe=wu,
            con=con,
        )
        applied = apply_rules(facts)
        applied["ok"] = True
        applied["feedback"] = format_intent_feedback(applied)
        # ban phrases smoke for callers
        fb = applied["feedback"]
        for bad in ("以 search", "可写 SQL", "勿再为", "备注："):
            if bad in fb:
                applied["risks"] = list(applied.get("risks") or []) + [
                    f"internal_feedback_ban:{bad}"
                ]
        applied["llm"] = slim_llm_payload(applied)
        return applied
    finally:
        if own:
            con.close()


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--prior", default="")
    args = ap.parse_args()
    out = intent_preprocess(args.question, db_path=args.db, prior_sql_basis=args.prior or None)
    print(json.dumps(out.get("llm") or out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
