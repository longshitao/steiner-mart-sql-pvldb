#!/usr/bin/env python3
"""华麦切片 intent preprocess。

复用 tests/orm_code_graph/tools/intent_preprocess 的词典加载、时间/Top-N/排序/反馈格式。
本模块只做：slice_meta 时间（不碰 balances）、饮品货维门闩、人货场抽维、度量绑到本库列。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.orm_code_graph.tools.intent_preprocess import (  # noqa: E402
    detect_sort_order,
    detect_time_mode,
    detect_top_n,
    load_lexicon,
)
from app.services.orm_intent.detectors import (  # noqa: E402
    format_intent_feedback,
    slim_llm_payload,
)
from tests.orm_code_graph.lexicon_prep.jieba_from_duckdb import tokenize  # noqa: E402
from app.services.orm_intent.day_spans import cn_num  # noqa: E402
from tests.orm_mart.product_grain import (  # noqa: E402
    STATUS_LOCK_L1,
    STATUS_LOCK_L2,
    STATUS_LOCK_L3,
    STATUS_LOCK_L4,
    STATUS_LOCK_L5,
    STATUS_GROUP_L3,
    STATUS_GROUP_L4,
    STATUS_GROUP_L5,
    STATUS_TOO_BROAD,
    STATUS_TOO_NARROW,
    STATUS_NONE,
    classify_product_grain,
    load_slim_atlas,
)
from app.services.orm_intent.preprocess import (  # noqa: E402
    _prior_period_hint,
    detect_metric_mart,
    detect_prior_period,
    detect_stores_mart,
    detect_tier2_canonical_hints,
    detect_unknown_persons,
    unspecified_time_advice,
    window_sql_hint,
)
from app.services.orm_intent.product_grain import gbyl_sql_hint  # noqa: E402


def is_noodle_line(product_line: str) -> bool:
    return "面" in (product_line or "")

MART_DIR = Path(__file__).resolve().parent
DEFAULT_DB = MART_DIR / "mart_slice_mp.duckdb"


_LOCK_OK = {
    STATUS_LOCK_L1,
    STATUS_LOCK_L2,
    STATUS_LOCK_L3,
    STATUS_LOCK_L4,
    STATUS_LOCK_L5,
    STATUS_GROUP_L3,
    STATUS_GROUP_L4,
    STATUS_GROUP_L5,
}

_DIM_TAGS = frozenset(
    {"PER", "DEALER", "PRODUCT_NO", "STORE_LEVEL", "CHANNEL_L2"}
)
_PRON_POS_PREFIX = "r"
_OWNED_ASK = ("所辖", "名下", "地盘")
_L1_NOODLE = ("面品", "方便面", "华麦面品")
_L1_DRINK = ("饮品", "饮料", "饮品类", "华麦饮品")
_LOCK_COL = {
    STATUS_LOCK_L3: "atlas_l3",
    STATUS_LOCK_L4: "atlas_l4",
    STATUS_LOCK_L5: "atlas_l5",
}


def _owned_ask(text: str) -> bool:
    t = text or ""
    return any(k in t for k in _OWNED_ASK)


def _align_grain_to_slice(
    con: duckdb.DuckDBPyConnection,
    grain: dict[str, Any],
    product_line: str,
) -> dict[str, Any]:
    """本库 product 对不上的目录不锁。宁缺毋滥，不编另一条事业部的货维。"""
    status = str(grain.get("status") or "")
    surf = str(grain.get("surface") or "")
    noodle = is_noodle_line(product_line)
    if status == STATUS_LOCK_L1:
        if noodle and surf in _L1_DRINK:
            return {"status": STATUS_NONE, "surface": surf, "hits": grain.get("hits")}
        if (not noodle) and surf in _L1_NOODLE:
            return {"status": STATUS_NONE, "surface": surf, "hits": grain.get("hits")}
        return grain
    if status == STATUS_LOCK_L2:
        l3 = [str(x) for x in (grain.get("l3") or []) if x]
        if not l3:
            return {"status": STATUS_NONE, "surface": surf, "hits": grain.get("hits")}
        n = con.execute(
            "SELECT count(*) FROM product WHERE atlas_l3 IN (SELECT * FROM UNNEST(?))",
            [l3],
        ).fetchone()[0]
        if int(n or 0) == 0:
            return {"status": STATUS_NONE, "surface": surf, "hits": grain.get("hits")}
        return grain
    col = _LOCK_COL.get(status)
    if not col:
        return grain
    val = str(grain.get("value") or surf)
    if not val:
        return grain
    n = con.execute(f"SELECT count(*) FROM product WHERE {col} = ?", [val]).fetchone()[0]
    if int(n or 0) == 0:
        return {"status": STATUS_NONE, "surface": surf, "hits": grain.get("hits")}
    return grain

MAP_TOOL = "get_product_map"
YP_MAP_TOOL = MAP_TOOL
YP_MAP_HINT = (
    f"建议调用 `{MAP_TOOL}`，把产品地图展示给用户，"
    "请其改口到可锁口径（茶饮 / 茶果 / 暴打柠檬冰红茶 等）。"
    "未改口前，你仍可按已识别的人/场/指标查询。"
)
MP_MAP_HINT = (
    f"建议调用 `{MAP_TOOL}`，把产品地图展示给用户，"
    "请其改口到可锁口径（挂面 / 拉面工坊 / 普通挂面 等）。"
    "未改口前，你仍可按已识别的人/场/指标查询。"
)


def _product_line_of(con: duckdb.DuckDBPyConnection) -> str:
    try:
        row = con.execute(
            "SELECT any_value(product_line) FROM person "
            "WHERE product_line IS NOT NULL AND trim(CAST(product_line AS VARCHAR)) <> ''"
        ).fetchone()
    except Exception:
        return ""
    return str(row[0] or "").strip() if row else ""


def _map_tool_and_hint(con: duckdb.DuckDBPyConnection) -> tuple[str, str]:
    if is_noodle_line(_product_line_of(con)):
        return MAP_TOOL, MP_MAP_HINT
    return MAP_TOOL, YP_MAP_HINT


def _with_map_hint(missing: str, hint: str, tool: str) -> str:
    base = (missing or "货维未明").rstrip("。；; ")
    if tool in base:
        return base + "。"
    return f"{base}。{hint}"


def _db_path_of(con: duckdb.DuckDBPyConnection, fallback: Path) -> Path:
    try:
        row = con.execute("PRAGMA database_list").fetchone()
        if row and row[2]:
            return Path(str(row[2]))
    except Exception:
        pass
    return fallback


def _window_from_lexicon(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    best_len = -1
    for item in lexicon:
        if str(item.get("tag") or "") != "TIME_REL":
            continue
        surf = str(item.get("surface") or "")
        if surf and surf in text and len(surf) > best_len:
            best_len = len(surf)
            binds = item.get("binds") or {}
            if not isinstance(binds, dict):
                binds = {}
            best = {
                "surface": surf,
                "window": binds.get("window"),
                "canonical": item.get("canonical"),
                "days": binds.get("days"),
                "kind": binds.get("kind") or "rolling",
            }
    return best


def _binds(item: dict[str, Any]) -> dict[str, Any]:
    raw = item.get("binds")
    return raw if isinstance(raw, dict) else {}


_ROLLING_DAYS_RE = re.compile(r"(过去|近|最近)\s*(\d+)\s*天")
_CN_DAY = {cn_num(i): i for i in range(1, 91)}
_CN_DAY["两"] = 2
_ROLLING_CN_RE = re.compile(
    r"(过去|近|最近)\s*("
    + "|".join(sorted(_CN_DAY, key=len, reverse=True))
    + r")\s*天"
)
MART_BY_WINDOW = {
    "d7": "*_d7",
    "lw": "*_lw",
    "tw": "*_tw",
    "mtd": "*_mtd",
    "lm": "*_lm",
}


def _window_for_days(n: int) -> tuple[str, str]:
    if n == 1:
        return "day_prev", "t_asof-1"
    if n == 7:
        return "d7", "*_d7"
    return f"d{n}", f"t_asof-d{n}"


def _surface_preceded_by_rolling_prefix(text: str, surface: str) -> bool:
    """True only when 过去/近/最近 sits immediately before this surface."""
    t = text or ""
    surf = str(surface or "")
    if not surf:
        return False
    start = 0
    while True:
        i = t.find(surf, start)
        if i < 0:
            return False
        if re.search(r"(过去|近|最近)\s*$", t[:i]):
            return True
        start = i + 1


def _days_from_window_code(code: str | None) -> int | None:
    m = re.fullmatch(r"d(\d+)", str(code or ""))
    if not m:
        return None
    return int(m.group(1))


def _rolling_days_window(text: str) -> dict[str, Any] | None:
    t = text or ""
    m = _ROLLING_DAYS_RE.search(t)
    if not m:
        m = _ROLLING_CN_RE.search(t)
        if not m:
            return None
        n = _CN_DAY[m.group(2)]
    else:
        n = int(m.group(2))
    if n <= 0:
        return None
    window, canonical = _window_for_days(n)
    return {
        "surface": m.group(0),
        "window": window,
        "days": n,
        "kind": "rolling",
        "canonical": canonical,
    }


def detect_mart_window(
    text: str, lexicon: list[dict[str, Any]]
) -> dict[str, Any] | None:
    lex = _window_from_lexicon(text, lexicon)
    if lex and str(lex.get("kind") or "") == "span":
        if not _surface_preceded_by_rolling_prefix(
            text, str(lex.get("surface") or "")
        ):
            lex = None
    roll = _rolling_days_window(text)
    chosen = lex
    if roll and (
        lex is None or len(roll["surface"]) > len(str(lex.get("surface") or ""))
    ):
        chosen = roll
    if not chosen:
        return None
    days = chosen.get("days")
    if days is None:
        parsed = _days_from_window_code(str(chosen.get("window") or ""))
        if parsed:
            chosen = {**chosen, "days": parsed}
    hint = window_sql_hint(chosen, text)
    if hint:
        chosen = {**chosen, "sql_hint": hint}
    return chosen


def detect_mart_dims(
    text: str,
    lexicon: list[dict[str, Any]],
    *,
    masked_store_names: list[str] | None = None,
    has_locked_store: bool = False,
) -> dict[str, Any]:
    """抽人/场/物料号。最长整词占用。禁止走库存 detect_entities 的 STORE 店名分支。"""
    t = text or ""
    t_no_stores = re.sub(r"【[^】]{2,32}】", " ", t)
    for mname in sorted(masked_store_names or [], key=len, reverse=True):
        if mname:
            t_no_stores = t_no_stores.replace(f"【{mname}】", " ").replace(mname, " ")
    ranked: list[dict[str, Any]] = []
    for item in lexicon:
        tag = str(item.get("tag") or "")
        if tag not in _DIM_TAGS:
            continue
        surf = str(item.get("surface") or "").strip()
        if tag in {"CHANNEL_L2", "STORE_LEVEL"} and (len(surf) < 2 and surf not in {"A", "B", "C", "D"}):
            continue
        target_text = t_no_stores if tag in {"CHANNEL_L2", "STORE_LEVEL"} else t
        if not surf or surf not in target_text:
            continue
        ranked.append(item)
    ranked.sort(key=lambda x: len(str(x.get("surface") or "")), reverse=True)
    accepted: list[dict[str, Any]] = []
    used: list[str] = []
    for item in ranked:
        surf = str(item.get("surface") or "")
        if any(surf != u and surf in u for u in used):
            continue
        accepted.append(item)
        used.append(surf)

    reps: list[dict[str, Any]] = []
    dealers: list[dict[str, Any]] = []
    product_nos: list[dict[str, Any]] = []
    store_levels: list[dict[str, Any]] = []
    channels_l2: list[dict[str, Any]] = []
    risks: list[str] = []
    subjects: list[str] = []
    seen_emp: set[str] = set()
    seen_dealer: set[str] = set()
    seen_pno: set[str] = set()
    seen_lv: set[str] = set()
    seen_ch: set[str] = set()

    for item in accepted:
        tag = str(item.get("tag") or "")
        surf = str(item.get("surface") or "")
        binds = _binds(item)
        if tag == "PER":
            emp = str(binds.get("employee_no") or binds.get("person_id") or item.get("canonical") or "")
            if not emp or emp in seen_emp:
                continue
            seen_emp.add(emp)
            role = str(binds.get("role") or "业代")
            rec = {"name": surf, "person_id": emp, "employee_no": emp, "role": role}
            reps.append(rec)
            if has_locked_store and _owned_ask(t):
                risks.append(
                    f"人维：{role}「{surf}」，工号 `{emp}`（本轮用于锚定所辖目标门店归属）。"
                    f"若查询已锁定单店的拜访明细（visit_event），请仅按 store_no 过滤，不要加 visit_event.employee_no = '{emp}'（以完整保留所长/他人协同到访记录）。"
                    f"禁止 WHERE person_name。"
                )
            elif _owned_ask(t):
                risks.append(
                    f"人维：{role}「{surf}」，工号 `{emp}`。"
                    f"本轮是所辖/地盘销售额：过滤 store.sales_employee_no / "
                    f"metric_store_asof.sales_employee_no = '{emp}'；"
                    f"JOIN store 后按店聚合。禁止 sales_order.employee_no（那是引单人）。"
                    f"禁止 WHERE person_name。"
                )
            else:
                risks.append(
                    f"人维：{role}「{surf}」，工号 `{emp}`。"
                    f"开单/销量：sales_order.employee_no / metric_rep_asof.employee_no = '{emp}'（引单人）；"
                    f"地盘/沉睡/失客：store.sales_employee_no / metric_store_asof.sales_employee_no = '{emp}'（门店归属）。"
                    f"禁止 WHERE person_name。"
                )
        elif tag == "DEALER":
            full = str(binds.get("dealer_name") or item.get("canonical") or surf)
            if not full or full in seen_dealer:
                continue
            seen_dealer.add(full)
            rec = {"surface": surf, "dealer_name": full}
            dealers.append(rec)
            risks.append(
                f"人维：经销商库内全称「{full}」（用户说法「{surf}」）。"
                f"过滤用 store.dealer_name = '{full}'；简称仅展示。"
            )
            subjects.append(f"经销商「{full}」")
        elif tag == "PRODUCT_NO":
            val = str(binds.get("value") or surf)
            if not val or val in seen_pno:
                continue
            seen_pno.add(val)
            product_nos.append({"surface": surf, "product_no": val})
            risks.append(
                f"货维：物料号 `{val}`（tag=PRODUCT_NO）。"
                f"过滤用 product.product_no = '{val}'；品名仅展示。"
            )
            subjects.append(f"物料号 {val}")
        elif tag == "STORE_LEVEL":
            val = str(binds.get("value") or "")
            if not val or val in seen_lv:
                continue
            seen_lv.add(val)
            store_levels.append({"surface": surf, "store_level": val})
            risks.append(
                f"场维：门店等级 tag=STORE_LEVEL，过滤用 store.store_level = '{val}'"
                f"（用户说「{surf}」）。"
            )
            subjects.append(f"门店等级「{val}」")
        elif tag == "CHANNEL_L2":
            val = str(binds.get("value") or surf)
            if not val or val in seen_ch:
                continue
            seen_ch.add(val)
            channels_l2.append({"surface": surf, "channel_l2": val})
            risks.append(
                f"场维：二级渠道 tag=CHANNEL_L2，store.channel_l2 = '{val}'。"
                "这是渠道不是店名；点名某一家须给 store_no。"
            )
            subjects.append(f"渠道L2「{val}」")

    entities: dict[str, Any] = {}
    if reps:
        entities["reps"] = reps
    if dealers:
        entities["dealers"] = dealers
    if product_nos:
        entities["product_nos"] = product_nos
    if store_levels:
        entities["store_levels"] = store_levels
    if channels_l2:
        entities["channels_l2"] = channels_l2
    return {
        "entities": entities,
        "risks": risks,
        "subjects": subjects,
        "has_person": bool(reps or dealers),
        "has_venue": bool(store_levels or channels_l2),
        "has_sku": bool(product_nos),
    }


def detect_pronoun_subject(text: str, db_path: Path | str) -> dict[str, Any]:
    """分词器词性为代词（jieba ``r``）即算有主体。指代交给 LLM。"""
    words, tags = tokenize(text or "", Path(db_path))
    hits: list[str] = []
    seen: set[str] = set()
    for w, tag in zip(words, tags):
        pos = str(tag or "").lower()
        if not pos.startswith(_PRON_POS_PREFIX):
            continue
        if w in seen:
            continue
        seen.add(w)
        hits.append(w)
    if not hits:
        return {"surfaces": [], "has_pronoun": False, "risks": [], "subject": ""}
    if "谁" in hits:
        return {
            "surfaces": hits,
            "has_pronoun": True,
            "subject": "人维「谁」（未点名具体业代，按业代排名）",
            "risks": [
                "问「谁」即人主体，不算没主体。"
                "开单/人效排名用 metric_rep_asof.employee_no；"
                "沉睡/失客地盘用 metric_store_asof.sales_employee_no / store.sales_employee_no。"
                "禁止 WHERE person_name。未点名某人时不要当意图未明。"
            ],
        }
    shown = "、".join(f"「{h}」" for h in hits)
    return {
        "surfaces": hits,
        "has_pronoun": True,
        "subject": f"代词{shown}（分词词性 r，未解析，请你判断）",
        "risks": [
            f"分词器把{shown}标成代词，未绑到具体人/货/场。"
            "这不算没有主体；指代请你按问句判断，preprocess 不锁实体。"
        ],
    }


def intent_preprocess_mart(
    question: str,
    *,
    db_path: Path | str | None = None,
    prior_sql_basis: str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Any]:
    q = (question or "").strip()
    if not q:
        full = {"ok": False, "reason": "empty_user_text", "intent_clear": False}
        full["feedback"] = format_intent_feedback(full)
        full["llm"] = slim_llm_payload({**full, "ok": False})
        return full

    own = con is None
    path = Path(db_path) if db_path else DEFAULT_DB
    if own:
        con = duckdb.connect(str(path), read_only=True)
    assert con is not None
    try:
        lexicon = load_lexicon(con)
        line = _product_line_of(con)
        slim = load_slim_atlas(noodle=is_noodle_line(line))
        grain = _align_grain_to_slice(con, classify_product_grain(q, lexicon, slim=slim), line)
        status = grain.get("status")
        if status in {STATUS_TOO_BROAD, STATUS_TOO_NARROW}:
            map_tool, map_hint = _map_tool_and_hint(con)
            applied = {
                "ok": True,
                "rule_id": "MART_grain_block",
                "intent_clear": False,
                "keep_prior": False,
                "week_mode": "none",
                "iso_weeks": [],
                "missing": _with_map_hint(
                    str(grain.get("missing") or "货维未明"), map_hint, map_tool
                ),
                "next_tool": map_tool,
                "risks": [],
                "text": q,
                "grain": grain,
                "metric": detect_metric_mart(q, lexicon),
            }
            applied["feedback"] = format_intent_feedback(applied)
            llm = slim_llm_payload(applied)
            llm["next_tool"] = map_tool
            applied["llm"] = llm
            return applied

        time_info = detect_time_mode(q, lexicon=lexicon, week_universe={})
        window = detect_mart_window(q, lexicon)
        prior = detect_prior_period(q, lexicon)
        store_info = detect_stores_mart(q, con, lexicon)
        has_locked_store = bool(store_info.get("has_store"))
        metric = detect_metric_mart(q, lexicon, has_locked_store=has_locked_store)
        top_n = detect_top_n(q, lexicon)
        sort_order = detect_sort_order(q, lexicon)
        matched_store_names = [
            str(s.get("name") or "")
            for s in (store_info.get("stores") or [])
            if s.get("name")
        ]
        dims = detect_mart_dims(
            q,
            lexicon,
            masked_store_names=matched_store_names,
            has_locked_store=has_locked_store,
        )
        if store_info.get("has_store"):
            dims["has_venue"] = True
            dims["entities"] = {
                **(dims.get("entities") or {}),
                "stores": store_info["stores"],
            }
            dims["subjects"] = list(dims.get("subjects") or []) + list(
                store_info.get("subjects") or []
            )
            dims["risks"] = list(dims.get("risks") or []) + list(store_info["risks"])
        tok_db = _db_path_of(con, path)
        pron = detect_pronoun_subject(q, tok_db)
        unknown = detect_unknown_persons(q, lexicon, con=con, db_path=tok_db)
        grain_ok = status in _LOCK_OK
        sku_ok = bool(dims.get("has_sku"))
        huo_ok = grain_ok or sku_ok
        follow = bool(prior_sql_basis) and any(
            k in q for k in ("加上", "追加", "再看", "补上", "补充")
        )
        named = bool(
            dims.get("has_person")
            or dims.get("has_venue")
            or huo_ok
            or unknown.get("surfaces")
        )
        has_metric = bool(metric)
        # 过宽过窄才禁查。代词/指标/无人货场都可查，没主体只提示。
        intent_clear = True
        missing = ""

        risks: list[str] = list(dims.get("risks") or [])
        if unknown.get("risks"):
            risks.extend(unknown["risks"])
        elif (not named) and pron.get("has_pronoun"):
            risks.extend(pron.get("risks") or [])
        elif (not named) and has_metric:
            risks.append(
                f"已识别指标「{metric['surface']}」，人货场未锁具体值。"
                "指标算有主体；筛选范围请你按问句判断。"
            )
        elif not named:
            risks.append(
                "人货场未锁、分词也未标出代词、也未识别指标。"
                "没有明确主体，请你自判问句指向。"
            )
        if grain_ok and grain.get("l3"):
            risks.append(
                f"L2 下属品项：{'、'.join(grain['l3'])}。"
                f"SQL：product.atlas_l3 IN 这些值，或先按 atlas 品项表汇总。"
            )
        if status == STATUS_LOCK_L1:
            label = str((grain or {}).get("surface") or "").strip() or "本切片货"
            risks.append(f"货维：{label} = 本切片全部货，无需再滤品类，不要写货 WHERE。")
        if grain_ok and grain.get("column") and grain.get("value"):
            table = grain.get("table") or "product"
            risks.append(f"货维字段：{table}.{grain['column']} = '{grain['value']}'")
        locked_store_no = ""
        for s_ent in store_info.get("stores") or []:
            locked_store_no = str(
                s_ent.get("store_id") or s_ent.get("anchor_store_id") or ""
            )
            if locked_store_no:
                break
        if grain.get("group_by"):
            risks.append(
                gbyl_sql_hint(
                    grain,
                    has_store=has_locked_store,
                    store_no=locked_store_no,
                ).rstrip("。")
            )
        for t2_hint in detect_tier2_canonical_hints(q):
            if t2_hint not in risks:
                risks.append(t2_hint)
        pp_hint = _prior_period_hint(prior)
        sql_hint = (window or {}).get("sql_hint") or ""
        if pp_hint:
            sql_hint = f"{sql_hint}；{pp_hint}" if sql_hint else pp_hint
            if not (
                (window or {}).get("surface")
                or time_info.get("surface")
                or (window or {}).get("window")
            ):
                risks.append(pp_hint)
        time_locked = bool(
            (window or {}).get("window")
            or (window or {}).get("surface")
            or time_info.get("surface")
        )
        time_advice = (
            ""
            if follow or time_locked
            else unspecified_time_advice(prior_sql_basis)
        )

        subjects = list(dims.get("subjects") or [])
        grain_subj = str(grain.get("subject") or "")
        phrase = grain_subj if grain_subj else "；".join(subjects)
        if unknown.get("subject"):
            phrase = (
                f"{unknown['subject']}；{phrase}" if phrase else str(unknown["subject"])
            )
        elif not phrase and pron.get("subject"):
            phrase = str(pron["subject"])
        if not phrase and has_metric:
            phrase = f"指标「{metric['surface']}」"
        if not phrase and not (dims.get("has_person") or dims.get("has_venue")):
            phrase = "未点名人货场（请你自判）"

        applied = {
            "ok": True,
            "rule_id": "MART_grain_ok" if named else "MART_open",
            "intent_clear": intent_clear,
            "keep_prior": follow,
            "week_mode": "slice_meta",
            "iso_weeks": [],
            "time_surface": (window or {}).get("surface") or time_info.get("surface") or "",
            "time_window": (window or {}).get("window"),
            "time_sql_hint": sql_hint,
            "time_advice": time_advice,
            "prior_period": prior,
            "metric": metric,
            "entities": dims.get("entities") or {},
            "top_n": top_n,
            "sort_order": sort_order,
            "phrase_subject": phrase,
            "universe_subject": phrase,
            "missing": missing,
            "risks": risks,
            "text": q,
            "grain": grain,
            "dims": dims,
        }
        applied["feedback"] = format_intent_feedback(applied)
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
    args = ap.parse_args()
    out = intent_preprocess_mart(args.question, db_path=args.db)
    print(json.dumps(out.get("llm") or out, ensure_ascii=False, indent=2))
    print(out.get("feedback") or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
