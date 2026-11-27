"""人货场 intent preprocess（只读本轮 DuckDB ``intent_lexicon``）。

Lock-only: does not retrieve gold SQL. Too-broad grain is a successful
unclear result (ok=True, intent_clear=False) that names get_yp_product_map.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.services.orm_intent.day_spans import cn_num
from app.services.orm_intent.detectors import (
    detect_sort_order,
    detect_time_mode,
    detect_top_n,
    format_intent_feedback,
    load_lexicon,
    slim_llm_payload,
)
from app.services.orm_intent.jieba_lexicon import tokenize
from app.services.orm_intent.product_grain import (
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
    classify_product_grain,
    gbyl_sql_hint,
)

TOOL_NAME = "intent_preprocess_tool"
TOOL_DESCRIPTION = (
    "锁定本轮统计分析意图（主体、指标、维度、时间）。"
    "结果含【意图已锁定】或【意图未明】；须在写 SQL 前调用。"
)

_MART_METRIC: tuple[tuple[str, str, str], ...] = (
    ("单均件数", "drop_size_qty_win", "metric_rep_asof"),
    ("单均箱数", "drop_size_qty_win", "metric_rep_asof"),
    ("销售额", "sales_amount", "metric_rep_asof"),
    ("成交额", "sales_amount", "metric_rep_asof"),
    ("金额", "sales_amount", "metric_rep_asof"),
    ("销量", "sales_amount", "metric_rep_asof"),
    ("业绩", "sales_amount", "metric_rep_asof"),
    ("出货量", "qty", "metric_order"),
    ("出货件数", "qty", "metric_order"),
    ("走货量", "qty", "metric_order"),
    ("发货量", "qty", "metric_order"),
    ("出货", "qty", "metric_order"),
    ("走货", "qty", "metric_order"),
    ("发货", "qty", "metric_order"),
    ("箱数", "qty", "metric_order"),
    ("件数", "qty", "metric_order"),
    ("订单量", "order_cnt", "metric_order"),
    ("开单笔数", "order_cnt_win", "metric_store_asof"),
    ("开单次数", "order_cnt_win", "metric_store_asof"),
    ("单数", "order_cnt", "metric_order"),
    ("开单数", "order_cnt", "metric_order"),
)

# 包装单位明说时，销量/销售额也改锁件数。
_QTY_UNIT_SURFACES: tuple[str, ...] = (
    "多少箱",
    "多少袋",
    "多少件",
    "多少kg",
    "多少公斤",
    "箱数",
    "件数",
)

_OFFICE_AMOUNT = ("本月", "所里", "大盘")
_OFFICE_AMOUNT_HINT = (
    "本月所额：SUM(metric_order.sales_amount)，"
    "order_date 介于 slice_meta.this_month_start 与 slice_meta.t_asof（含）。"
    "不要用 metric_rep_asof.sales_amount。"
)


def _named_person(text: str, lexicon: list[dict[str, Any]] | None) -> bool:
    t = text or ""
    for item in lexicon or []:
        if str(item.get("tag") or "") != "PER":
            continue
        surf = str(item.get("surface") or "")
        if surf and surf in t:
            return True
    return False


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


def _owned_ask(text: str) -> bool:
    t = text or ""
    return any(k in t for k in _OWNED_ASK)

YP_MAP_TOOL = "get_yp_product_map"
YP_MAP_HINT = (
    f"建议调用 `{YP_MAP_TOOL}`，把产品地图展示给用户，"
    "请其改口到可锁口径（茶饮 / 茶果 / 暴打柠檬冰红茶 等）。"
    "未改口前，你仍可按已识别的人/场/指标查询。"
)


def _failed(reason: str) -> dict[str, Any]:
    full = {"ok": False, "reason": reason, "intent_clear": False}
    full["feedback"] = format_intent_feedback(full)
    full["llm"] = slim_llm_payload({**full, "ok": False})
    return full


def _with_map_hint(missing: str) -> str:
    base = (missing or "货维未明").rstrip("。；; ")
    if YP_MAP_TOOL in base:
        return base + "。"
    return f"{base}。{YP_MAP_HINT}"


def detect_metric_mart(
    text: str,
    lexicon: list[dict[str, Any]] | None = None,
    *,
    has_locked_store: bool = False,
) -> dict[str, str] | None:
    t = text or ""
    best: dict[str, str] | None = None
    best_len = -1
    for surf, column, table in _MART_METRIC:
        if surf in t and len(surf) > best_len:
            best_len = len(surf)
            best = {"surface": surf, "table": table, "column": column}
    if lexicon:
        for item in lexicon:
            if str(item.get("tag") or "") != "METRIC":
                continue
            surf = str(item.get("surface") or "")
            if not surf or surf not in t or len(surf) <= best_len:
                continue
            binds = _binds(item)
            col = str(binds.get("column") or "")
            if not col:
                continue
            best_len = len(surf)
            best = {
                "surface": surf,
                "table": str(binds.get("table") or "metric_store_asof"),
                "column": col,
            }
    if best and best.get("column") == "drop_size_qty_win" and has_locked_store:
        return {
            "surface": best["surface"],
            "table": "metric_store_asof",
            "column": "qty_win",
            "sql_hint": (
                "单店级单均件数：metric_store_asof 无 drop_size_qty_win 物化列，"
                "请用 ROUND(ms.qty_win * 1.0 / NULLIF(ms.order_cnt_win, 0), 2) AS drop_size_qty_win 计算。"
            ),
        }
    if best and best.get("column") == "sales_amount":
        for unit in _QTY_UNIT_SURFACES:
            if unit in t:
                return {"surface": unit, "table": "metric_order", "column": "qty"}
    if (
        best
        and best.get("column") == "sales_amount"
        and best.get("table") == "metric_rep_asof"
        and any(k in t for k in _OFFICE_AMOUNT)
        and not _named_person(t, lexicon)
    ):
        return {
            "surface": best["surface"],
            "table": "metric_order",
            "column": "sales_amount",
            "sql_hint": _OFFICE_AMOUNT_HINT,
        }
    return best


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


def detect_prior_period(
    text: str, lexicon: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Longest PRIOR_PERIOD surface; skip if nested in a longer TIME_REL hit."""
    t = text or ""
    time_rel = [
        str(item.get("surface") or "")
        for item in lexicon
        if str(item.get("tag") or "") == "TIME_REL"
        and str(item.get("surface") or "") in t
    ]
    best: dict[str, Any] | None = None
    best_len = -1
    for item in lexicon:
        if str(item.get("tag") or "") != "PRIOR_PERIOD":
            continue
        surf = str(item.get("surface") or "")
        if not surf or surf not in t or len(surf) <= best_len:
            continue
        if any(surf != tr and surf in tr for tr in time_rel):
            continue
        best_len = len(surf)
        binds = item.get("binds") or {}
        if not isinstance(binds, dict):
            binds = {}
        best = {
            "surface": surf,
            "kind": str(binds.get("kind") or "prior_period"),
            "canonical": item.get("canonical") or "prior_period",
        }
    return best


def _prior_period_hint(prior: dict[str, Any] | None) -> str:
    if not prior:
        return ""
    surf = str(prior.get("surface") or "上一期")
    return (
        f"对照窗「{surf}」：把本期已锁窗口等长前移一段；"
        f"不要用 last_21d / *_d21 冒充上一期。"
    )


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


_SALES_NEEDLES = ("销售", "销量", "金额", "业绩", "订单", "箱", "件数", "成交")
_VISIT_NEEDLES = ("拜访", "进店", "打卡", "漏访")
_PLACE_NEEDLES = ("沉睡",)
_CAL_VISIT_DATE = {
    "lm": "event_date 落在相对 t_asof 的上一自然月",
    "lw": "event_date 落在相对 t_asof 的上一自然周",
    "tw": "event_date 落在相对 t_asof 的本自然周",
    "mtd": "event_date 落在月初至 t_asof",
    "day_prev": "event_date = t_asof 减 1 天",
}


def _text_has_any(text: str, needles: tuple[str, ...]) -> bool:
    t = text or ""
    return any(n in t for n in needles)


def _rolling_date_between(col: str, n: int) -> str:
    k = n - 1
    return (
        f"CAST({col} AS DATE) BETWEEN t_asof - INTERVAL {k} DAY AND t_asof"
        f"（含切片日共 {n} 个自然日）"
    )


def _sales_window_hint(win: dict[str, Any]) -> str:
    """有 *_dN/周月列则建议用；否则优先日面板 order_date，没有对应 day 表再切订单行。"""
    code = str(win.get("window") or "")
    if code in MART_BY_WINDOW:
        col = MART_BY_WINDOW[code]
        return (
            f"建议优先使用物化列 {col}（当前表有对应列时再用；"
            f"没有则按该窗口切事实表）。"
        )
    if code == "day_prev":
        return "相对 slice_meta.t_asof 减 1 天；不要用 CURRENT_DATE。"
    days = win.get("days")
    if days is None:
        days = _days_from_window_code(code)
    if days and int(days) > 0:
        n = int(days)
        day_cut = _rolling_date_between("metric_*_day.order_date", n)
        so_cut = _rolling_date_between("sales_order.order_at", n)
        return (
            f"无 *_d{n} 物化列。优先 {day_cut}"
            f"（有对应日面板时：metric_atlas_l3_day / l4_day / l5_day / metric_rep_day / metric_channel_day）。"
            f"无对应 metric_*_day 再切 {so_cut}。"
            f"不要用 *_win / qty_win 代替本窗，不要用 CURRENT_DATE。"
        )
    return ""


def _visit_window_hint(win: dict[str, Any]) -> str:
    """有日期窗的拜访：主表 store，用 event_date 限定日期；asof 不当主表。"""
    code = str(win.get("window") or "")
    days = win.get("days")
    if days is None:
        days = _days_from_window_code(code)
    head = (
        "拜访：主表写 FROM store，按 store.store_no 分组。"
        "LEFT JOIN visit_event。"
    )
    tail = (
        "不要用 visit_event_cnt / has_visit_win / *_win 代替这段日期里的拜访。"
        "不要 FROM visit_event 当主表。"
        "不要 FROM metric_store_asof 当主表。"
    )
    if days and int(days) > 0:
        n = int(days)
        return f"{head}日期 {_rolling_date_between('visit_event.event_date', n)}。{tail}"
    if code in _CAL_VISIT_DATE:
        return f"{head}{_CAL_VISIT_DATE[code]}。{tail}"
    return f"{head}用 event_date 限定日期。{tail}"


def _place_window_hint() -> str:
    return (
        "沉睡/非沉睡看 metric_store_asof.is_dormant（整段窗口的标志，不是近 N 天有没有单）。"
        "JOIN metric_store_asof 即可；主表仍写 FROM store，不要 FROM metric_store_asof 当主表。"
    )


def _asof_short_sales_cols_hint() -> str:
    """短窗销售额已锁定且须 JOIN asof：只拿旗标/归属，不当本窗额。"""
    return (
        "metric_store_asof 只取 is_dormant / sales_employee_no（归属）。"
        "不要用同表 sales_amount_win / visit_event_cnt / *_win 当本窗销售额或拜访。"
    )


_TIME_ADVICE_FRESH = (
    "本轮未检出时间约束。按全窗 *_win（t_start 至 t_asof）查；不要默认近 7 天 / *_d7。"
)
_TIME_ADVICE_PRIOR = (
    "本轮未检出时间约束。省略续问（那 X 呢、换主体、同样排一下 Y）优先沿用上一轮"
    "【简报数据依据】SQL 的窗口；完整新问（新指标、新口径）用全窗 *_win，不要沿用短窗。"
    "不要默认近 7 天。"
)


def unspecified_time_advice(prior_sql_basis: str | None) -> str:
    """No time words this turn: suggest full window; mention prior SQL if present."""
    if (prior_sql_basis or "").strip():
        return _TIME_ADVICE_PRIOR
    return _TIME_ADVICE_FRESH


def window_sql_hint(win: dict[str, Any] | None, text: str = "") -> str:
    """按问句补人货场/拜访切窗提醒；无问句时保持原销售 hint。永不禁切日期。"""
    if not win:
        return ""
    sales_h = _sales_window_hint(win)
    t = text or ""
    if not t:
        return sales_h
    visit_h = _visit_window_hint(win) if _text_has_any(t, _VISIT_NEEDLES) else ""
    place_h = _place_window_hint() if _text_has_any(t, _PLACE_NEEDLES) else ""
    sales_needed = _text_has_any(t, _SALES_NEEDLES) or (not visit_h and not place_h)
    parts: list[str] = []
    if sales_needed and sales_h:
        parts.append(sales_h)
    if visit_h:
        parts.append(visit_h)
    if place_h:
        parts.append(place_h)
        if sales_needed and sales_h:
            parts.append(_asof_short_sales_cols_hint())
    return " ".join(parts)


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
    """抽人/场/物料号。最长整词占用。

    为防止门店名称中包含的渠道词（如【24小时便利店】含“便利店”、【宏达烟酒批发】含“批发”、
    【佳乐福星连锁超市】含“连锁超市”、【天天鲜四季火锅店】含“火锅店”等）误触发 CHANNEL_L2 过滤：
    1. 将 detect_stores_mart 已检出的门店名称从 CHANNEL_L2 / STORE_LEVEL 扫描文本中掩码移除；
    2. 将问句中所有以【...】书名号显式包裹的实体（门店名/系列名/品名）从 CHANNEL_L2 / STORE_LEVEL
       扫描文本中一并掩码移除（【...】在战情室与问数规范中专用于点名具体门店或品项，绝非二级渠道泛筛选）；
    3. 过滤掉词表中长度为 1 或纯标点的脏渠道值（如 CHANNEL_L2 = '-'，否则含连字符的店名或日期会被误锁）。
    """
    t = text or ""
    t_no_stores = _BRACKET_STORE_RE.sub(" ", t)
    for mname in sorted(masked_store_names or [], key=len, reverse=True):
        if mname:
            t_no_stores = t_no_stores.replace(f"【{mname}】", " ").replace(mname, " ")
    ranked: list[dict[str, Any]] = []
    for item in lexicon:
        tag = str(item.get("tag") or "")
        if tag not in _DIM_TAGS:
            continue
        surf = str(item.get("surface") or "").strip()
        # 拦截 CHANNEL_L2 = '-' 等单字符/标点脏枚举，防止连字符店名（如“系统外特殊网点返利-库房”）或日期误锁渠道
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
                # 当问句形如“查询业代 林浩 所辖的【24小时便利店】...”时，“业代 X 所辖”用于锚定门店归属：
                # 查该单店的 visit_event 时只按 store_no 过滤，不能额外加 visit_event.employee_no = emp（否则会漏掉所长/主任协同拜访记录）。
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


def detect_pronoun_subject(
    text: str,
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """分词器词性为代词（jieba ``r``）即算有主体。指代交给 LLM。"""
    words, tags = tokenize(text or "", db_path=db_path, con=con)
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


_PERSON_ROLE_TERMS = frozenset(
    {
        "业代",
        "人员",
        "员工",
        "姓名",
        "所长",
        "称呼",
        "销售",
        "业务员",
        "人员键",
        "业代ID",
        "业代姓名",
        "店长姓名",
        "店长工号",
        "归属姓名",
        "门店业代姓名",
        "rep",
    }
)


def _looks_like_person_name(surf: str) -> bool:
    return bool(surf) and 2 <= len(surf) <= 4 and all("\u4e00" <= c <= "\u9fff" for c in surf)


def detect_unknown_persons(
    text: str,
    lexicon: list[dict[str, Any]],
    *,
    con: Any | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """问句命中 lexicon 已标明的人名、且本切片没有 PER → 才说此人没有。

    jieba nr / 姓氏启发式 / 分词胶水一律不算。职务词、字段别名、嵌在更长词里的
    片段（销售⊂销售额）也不算。不确定就不说。
    ``con`` / ``db_path`` 保留给调用方，本函数不再分词。
    """
    del con, db_path
    q = text or ""
    known: set[str] = set()
    all_surfs: set[str] = set()
    unbound: set[str] = set()
    for item in lexicon:
        surf = str(item.get("surface") or "").strip()
        if not surf:
            continue
        all_surfs.add(surf)
        if str(item.get("tag") or "") == "PER":
            known.add(surf)
    for item in lexicon:
        surf = str(item.get("surface") or "").strip()
        if not surf or surf in known:
            continue
        binds = _binds(item)
        if str(item.get("tag") or "") != "TERM" or str(binds.get("table") or "") != "person":
            continue
        if binds.get("column"):
            continue
        if surf in _PERSON_ROLE_TERMS or not _looks_like_person_name(surf):
            continue
        unbound.add(surf)
    unknown: list[str] = []
    for surf in sorted(unbound, key=len, reverse=True):
        if surf not in q:
            continue
        if any(surf != k and surf in k and k in q for k in known):
            continue
        if any(len(s) > len(surf) and surf in s and s in q for s in all_surfs):
            continue
        if any(surf != u and surf in u for u in unknown):
            continue
        unknown.append(surf)
    if not unknown:
        return {"surfaces": [], "risks": [], "subject": ""}
    shown = "、".join(f"「{n}」" for n in unknown)
    return {
        "surfaces": unknown,
        "subject": f"{shown}不在本切片人员表",
        "risks": [
            f"人维：{shown}不在本切片人员表（花名册不进 system）。"
            "不要查库、不要编造该人业绩或投诉。禁止 WHERE person_name。"
        ],
    }


# ---------------------------------------------------------------------------
# 门店名 vs 二级渠道（CHANNEL_L2）/ 零售业态泛词碰撞防误锁表
# ---------------------------------------------------------------------------
# 背景说明：
# 1. 全量切片中共有 51 个有效 CHANNEL_L2 枚举值（外加 1 个脏值 '-'）：
#    'KA大卖场', 'KTV/酒吧', '一二超', '三四星酒店', '三星以下酒店', '两油', '中餐厅', '主食厨房',
#    '会展/展览中心', '体育场馆', '便利店', '充电站', '其它休闲', '包子店', '单位食堂',
#    '厂区/工地内小卖店', '厂区/工地内超市', '台球厅', '名烟名酒店', '地方加油站', '墙体广告',
#    '外卖', '学校小卖店', '学校超市', '学校餐厅', '彩票站', '快餐厅', '批发', '批发兼零售',
#    '早餐店', '景区/游乐园', '步行街', '水吧', '水直发', '火锅店', '烧烤店', '社区店', '窗口店',
#    '经销商1', '网吧', '网红餐厅', '自动贩卖机', '自助餐', '规上企业', '连锁便利', '连锁超市',
#    '零食连锁店', '面条店', '食杂店', '馒头房', '高速服务区'。
# 2. 真实门店表（store / metric_store_asof）中存在两类高频碰撞：
#    (A) 店名完全由零售业态泛词或渠道词构成（全库共检出 71 个纯泛词店名，如 store_name = '超市'、
#        '便利店'、'24小时便利店'、'超市便利店'、'生活超市'、'食品批发'、'百货门市' 等）；
#    (B) 店名包含某个 CHANNEL_L2 子串，但该店实际属于另一个二级渠道（全库共 173 家店，例如：
#        - 含“便利店”但实际为 '连锁便利' 的【24小时便利店】【超市便利店】【自助便利店】【兴烁24小时便利店】，
#          或实际为 '社区店' 的【京华便利店】【天诚便利店】【乡通便利店】，或 '批发兼零售' 的【鹏达便利店】；
#        - 含“批发”但实际为 '社区店' 的【宏达烟酒批发】【福瑞德超市批发】【中和糖酒批发】，
#          或实际为 '便利店' 的【巧达综合批发】【恒达批发超市】【兴旺百货批发部】；
#        - 含“连锁超市”但实际为 '社区店' 的【佳乐福星连锁超市】、实际为 '便利店' 的【2元连锁超市】；
#        - 含“外卖/步行街/火锅店/烧烤店/食杂店/馒头房”但实际属于其它渠道的【涮🐟外卖】【步行街农家菜】
#          【天天鲜四季火锅店】【迎春烧烤店】【蔬菜食杂店】【鄂中馒头房】）。
# 3. 消歧规则：
#    - 未加【...】书名号时：若命中的候选店名属于 _GENERIC_STORE_NAMES 或与词表 CHANNEL_L2 / STORE_LEVEL
#      表面词完全一致，视为用户在按渠道/业态泛问，跳过单店锁定（防止“看下便利店/生活超市销量”误锁某一家同名店）；
#    - 加【...】书名号时（如“业代 林浩 所辖的【24小时便利店】”）：明确为点名具体门店，直接绕过泛词过滤锁定
#      该门店，并在 detect_mart_dims 中将店名及【...】片段掩码，彻底阻断店名内部子串误触发 CHANNEL_L2。
_GENERIC_STORE_NAMES = frozenset(
    {
        # 1) 与 CHANNEL_L2 完全同形或口语同义的渠道/场所词
        "便利店",
        "社区店",
        "一二超",
        "食杂店",
        "名烟名酒店",
        "烟酒店",
        "台球厅",
        "台球",
        "快餐厅",
        "中餐厅",
        "餐饮店",
        "早餐店",
        "早点",
        "烧烤店",
        "烧烤",
        "火锅店",
        "面条店",
        "包子店",
        "馒头房",
        "网吧",
        "充电站",
        "墙体广告",
        "外卖",
        "步行街",
        "窗口店",
        "水吧",
        "自助餐",
        "单位食堂",
        "彩票站",
        "连锁便利",
        "连锁超市",
        "零食连锁店",
        "批发兼零售",
        # 2) 便利店类纯泛词店名（未加【】时不锁单店，加【】时正常锁店）
        "24小时便利店",
        "24小时社区便利店",
        "24小时自助店",
        "超市便利店",
        "社区便利店",
        "自助便利店",
        "副食便利店",
        "果蔬便利店",
        "便利超市",
        # 3) 超市类纯泛词店名
        "超市",
        "小超市",
        "大超市",
        "生活超市",
        "生鲜超市",
        "生鲜果蔬超市",
        "平价超市",
        "便民超市",
        "便民综合超市",
        "百货超市",
        "综合超市",
        "中心超市",
        "烟酒超市",
        "烟酒百货超市",
        "果蔬超市",
        "水果超市",
        "肉食蔬菜超市",
        "日用品超市",
        # 4) 百货 / 商店 / 门市 / 小卖部类纯泛词店名
        "商店",
        "百货",
        "百货店",
        "百货商店",
        "百货日杂",
        "百货日杂门市",
        "百货烟酒门市",
        "百货门市",
        "日用百货",
        "烟酒副食日用百货",
        "便民",
        "便民厅",
        "便民商店",
        "便民百货",
        "便民烟酒",
        "门市",
        "副食门市",
        "综合门市",
        "烟酒门市",
        "烟酒百货门市",
        "蔬菜门市",
        "食品门市",
        "小卖部",
        "小卖店",
        "小摊",
        # 5) 批发 / 烟酒 / 副食 / 粮油类纯泛词店名
        "批发",
        "批发部",
        "批发行",
        "食品批发",
        "烟酒百货",
        "烟酒副食",
        "烟酒日杂",
        "烟酒坊",
        "平价烟酒",
        "平价粮油",
        "粮油烟酒",
        # 6) 果蔬 / 生鲜 / 肉食 / 调料类纯泛词店名
        "平价果蔬",
        "肉食店",
        "便民肉食店",
        "蔬菜水果店",
        "蔬菜肉食",
        "蔬菜肉食店",
        "蔬菜食杂店",
        "调料酱菜店",
    }
)
_BRACKET_STORE_RE = re.compile(r"【([^】]{2,32})】")

# ---------------------------------------------------------------------------
# 第二层（Tier 2）：确定性业务纠偏与标准关键字体系（全问数会话共用）
# ---------------------------------------------------------------------------
# 仅收录跨产线复杂原生概念与同一标准概念在不同主体/粒度下的多表路由规则：
# - 商超：饮品 store_level='等级A' / 面品 channel_l2='一二超'，底层统一物化为 is_supermarket = TRUE；
# - 陈列店 / 陈列专架：底层统一物化为 is_display_shop = '是'；
# - 沉睡：is_dormant = TRUE。未拜访沉睡 / 空跑沉睡再收窄到 is_unvisited_dormant / is_empty_visit_dormant
#   （空跑沉睡只匹配全窗空跑，不拦截单日“昨日拜访未开单”；「非沉睡」不触发本条）；
# - 路线分布 / 各路线：关联 route_store rs ON rs.store_no = msa.store_no 按 rs.route_id 分组（禁 store.route_no）；
# - 单品 / SKU 商品明细：区分于品项(L3)/品系(L4)/口味(L5)，路由至 metric_store_sku / sales_order。
_TIER2_CANONICAL_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("商超", "一二超"),
        "- [商超口径]：面品/饮品商超直接过滤 metric_store_asof.is_supermarket = TRUE"
        "（面品等价 channel_l2 = '一二超'，饮品等价 store_level = '等级A'）；"
        "严禁写 channel_l2 = '商超'，也无需 SELECT DISTINCT 探查渠道枚举。",
    ),
    (
        ("陈列专架", "陈列店"),
        "- [陈列店口径]：陈列店/陈列专架直接过滤 metric_store_asof.is_display_shop = '是'。",
    ),
    (
        ("沉睡",),
        "- [沉睡口径]：直接过滤 metric_store_asof.is_dormant = TRUE"
        "（整段窗口零单；未拜访沉睡 / 空跑沉睡用各自分型列，不要退回本条）。",
    ),
    (
        ("未拜访沉睡", "未访沉睡", "未拜访休眠", "未访休眠", "unvisited_dormant"),
        "- [沉睡细分·未拜访沉睡口径]：直接过滤 metric_store_asof.is_unvisited_dormant = TRUE"
        "（等价 is_dormant = TRUE AND COALESCE(visit_event_cnt, 0) = 0，窗口零单且零进店；"
        "查门店清单/明细时须同时选出 metric_store_asof.store_no, metric_store_asof.store_name）。",
    ),
    (
        ("空跑沉睡", "已访沉睡", "空跑0单", "is_empty_visit_dormant"),
        "- [沉睡细分·空跑沉睡口径]：直接过滤 metric_store_asof.is_empty_visit_dormant = TRUE"
        "（等价 is_dormant = TRUE AND COALESCE(visit_event_cnt, 0) > 0，窗口零单但有进店）。",
    ),
    (
        ("路线分布", "各路线", "每条路线"),
        "- [路线分布口径]：查某业代名下门店的路线分布时，关联 route_store rs（经 store_no）按 rs.route_id 分组统计"
        "（禁止使用已废弃的 store.route_no 或 D-1）。",
    ),
    (
        ("单品明细", "主销单品", "临期单品", "进货单品", "畅销单品", "SKU明细", "具体SKU"),
        "- [货维粒度·单品/SKU]：标准货维中「品项」专指 L3 (atlas_l3)，「单品/SKU」指具体商品明细；"
        "门店×SKU 汇总请查 metric_store_sku (product_no, dist_sku_name)，订单流水请查 sales_order (product_no, product_name)。",
    ),
    (
        ("产品",),
        "- [货维粒度·裸词「产品」]：标准货维中「品项」专指 L3 (atlas_l3)，「系列/产品系列」专指 L4 (atlas_l4)，「口味」专指 L5 (atlas_l5)；"
        "问裸词「产品」（如卖得最好的产品、畅销产品）指具体单品/SKU，全所畅销产品排行请查 metric_sku_asof（选出 product_no, dist_sku_name 及对应窗口销量/销额列），门店×SKU 请查 metric_store_sku，勿查 metric_atlas_l3_asof 品项表。",
    ),
)


_DORMANT_SPECIFIC = (
    "未拜访沉睡",
    "未访沉睡",
    "未拜访休眠",
    "未访休眠",
    "空跑沉睡",
    "已访沉睡",
    "空跑0单",
)


def _tier2_keyword_hit(q: str, keywords: tuple[str, ...]) -> bool:
    """裸词「沉睡」只在分型词和「非沉睡」被摘掉之后仍出现时命中。"""
    if keywords == ("沉睡",):
        rest = q
        for phrase in _DORMANT_SPECIFIC:
            rest = rest.replace(phrase, " ")
        rest = rest.replace("非沉睡", " ").replace("不沉睡", " ")
        return "沉睡" in rest
    if keywords == ("产品",):
        rest = q.replace("产品系列", " ").replace("产品图谱", " ").replace("产品线", " ")
        return "产品" in rest
    return any(kw in q for kw in keywords)


def detect_tier2_canonical_hints(text: str) -> list[str]:
    """扫描问句中命中的第二层（Tier 2）标准关键字并返回确定性口径纠偏提示。"""
    q = (text or "").strip()
    if not q:
        return []
    hints: list[str] = []
    for keywords, hint_line in _TIER2_CANONICAL_RULES:
        if _tier2_keyword_hit(q, keywords):
            hints.append(hint_line.lstrip("- ").strip())
    return hints


def append_tier2_canonical_hints(out: dict[str, Any], text: str) -> dict[str, Any]:
    """对预处理输出字典幂等补齐第二层（Tier 2）标准关键字口径提示（供多轮指代补齐或单测替身复用）。"""
    copied = dict(out or {})
    if not copied.get("ok"):
        return copied
    q = text or ""
    feedback = str(copied.get("feedback") or "")
    added: list[str] = []
    for keywords, hint_line in _TIER2_CANONICAL_RULES:
        raw_body = hint_line.lstrip("- ").strip()
        if _tier2_keyword_hit(q, keywords) and raw_body not in feedback and hint_line not in feedback:
            added.append(hint_line)
    if not added:
        return copied
    joined = "\n".join(added)
    copied["feedback"] = f"{feedback}\n{joined}" if feedback else joined
    llm = dict(copied.get("llm") or {})
    llm["feedback"] = copied["feedback"]
    copied["llm"] = llm
    return copied


def detect_stores_mart(
    text: str,
    con: Any,
    lexicon: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """从 metric_store_asof 解析问句中点名的门店（支持唯一店锁定、业代归属消歧与重名店活跃度消歧）。"""
    q = (text or "").strip()
    if not q or con is None:
        return {"stores": [], "risks": [], "subjects": [], "has_store": False}
    bracketed = {
        m.group(1).strip()
        for m in _BRACKET_STORE_RE.finditer(q)
        if m.group(1).strip()
    }
    channel_surfs = {
        str(item.get("surface") or "").strip()
        for item in (lexicon or [])
        if str(item.get("tag") or "") in {"CHANNEL_L2", "STORE_LEVEL"}
    }
    try:
        ms_cols = {
            str(r[1])
            for r in con.execute("PRAGMA table_info('metric_store_asof')").fetchall()
        }
        mo_cols = {
            str(r[1])
            for r in con.execute("PRAGMA table_info('metric_order')").fetchall()
        }
        rs_cols = {
            str(r[1])
            for r in con.execute("PRAGMA table_info('route_store')").fetchall()
        }
        rc_cols = {
            str(r[1])
            for r in con.execute("PRAGMA table_info('route_candidate')").fetchall()
        }
        if not ms_cols:
            return {"stores": [], "risks": [], "subjects": [], "has_store": False}
        pile_expr = "ms.pile_qty" if "pile_qty" in ms_cols else "NULL"
        ch_expr = (
            "CAST(COALESCE(ms.channel_l2, '') AS VARCHAR)"
            if "channel_l2" in ms_cols
            else "''"
        )
        narrow_expr = (
            "(SELECT AVG(CASE WHEN mo.is_narrow_order THEN 1.0 ELSE 0.0 END) FROM metric_order mo WHERE mo.store_no = ms.store_no)"
            if "is_narrow_order" in mo_cols
            else "NULL"
        )
        on_primary_expr = (
            "EXISTS(SELECT 1 FROM route_store rs JOIN route_candidate rc ON rc.route_id = rs.route_id WHERE rs.store_no = ms.store_no AND rc.employee_no = ms.sales_employee_no AND rc.is_primary = true)"
            if {"route_id", "store_no"} <= rs_cols
            and {"route_id", "employee_no", "is_primary"} <= rc_cols
            else "FALSE"
        )
        # 允许 >= 2 字的店名入池，随后在 Python 侧要求：2 字短店名必须在【...】书名号内显式点名才生效
        rows = con.execute(
            f"""
            SELECT
              CAST(ms.store_no AS VARCHAR) AS store_no,
              trim(CAST(ms.store_name AS VARCHAR)) AS store_name,
              CAST(COALESCE(ms.sales_employee_no, '') AS VARCHAR) AS sales_employee_no,
              CAST(COALESCE(p.person_name, '') AS VARCHAR) AS rep_name,
              CAST(COALESCE(ms.order_cnt_win, 0) AS INTEGER) AS order_cnt_win,
              CAST(COALESCE(ms.sales_amount_win, 0.0) AS DOUBLE) AS sales_amount_win,
              {narrow_expr} AS narrow_order_ratio_win,
              {pile_expr} AS pile_qty,
              {ch_expr} AS channel_l2,
              {on_primary_expr} AS on_primary_route
            FROM metric_store_asof ms
            LEFT JOIN person p ON p.employee_no = ms.sales_employee_no
            WHERE ms.store_name IS NOT NULL
              AND length(trim(CAST(ms.store_name AS VARCHAR))) >= 2
              AND strpos(?, trim(CAST(ms.store_name AS VARCHAR))) > 0
            ORDER BY
              length(trim(CAST(ms.store_name AS VARCHAR))) DESC,
              COALESCE(ms.order_cnt_win, 0) DESC,
              COALESCE(ms.sales_amount_win, 0.0) DESC,
              ms.store_no ASC
            """,
            [q],
        ).fetchall()
    except Exception:
        return {"stores": [], "risks": [], "subjects": [], "has_store": False}

    if not rows:
        return {"stores": [], "risks": [], "subjects": [], "has_store": False}

    by_name: dict[str, list[tuple[Any, ...]]] = {}
    name_order: list[str] = []
    for r in rows:
        sname = str(r[1] or "").strip()
        if not sname:
            continue
        # 2 字短店名（如“勇盛”“德馨”“超市”）仅在【...】书名号内显式点名时才作为门店识别
        if len(sname) < 3 and sname not in bracketed:
            continue
        if sname not in bracketed and (
            sname in _GENERIC_STORE_NAMES or sname in channel_surfs
        ):
            continue
        if sname not in by_name:
            by_name[sname] = []
            name_order.append(sname)
        by_name[sname].append(r)

    accepted_names: list[str] = []
    for sname in name_order:
        if any(sname != u and sname in u for u in accepted_names):
            continue
        accepted_names.append(sname)

    stores: list[dict[str, Any]] = []
    risks: list[str] = []
    subjects: list[str] = []
    for sname in accepted_names:
        cands = by_name[sname]
        explicit_hit = [r for r in cands if str(r[0]) and str(r[0]) in q]
        if len(explicit_hit) == 1:
            cands = explicit_hit
        elif len(cands) > 1:
            # 当问句同时点名了负责业代（如“查询业代 唐广 所辖的【芳华超市】...”）时，
            # 优先收敛到该业代名下的同名门店候选，消除跨业代同名店歧义
            rep_matched = [
                r
                for r in cands
                if (str(r[3] or "").strip() and str(r[3] or "").strip() in q)
                or (str(r[2] or "").strip() and str(r[2] or "").strip() in q)
            ]
            if rep_matched:
                cands = rep_matched
        if len(cands) == 1:
            sno, _, emp_no, rep_name, order_cnt, sales_amt, narrow_r, pile_q, ch_l2, _on_pri = cands[0]
            rep_label = f"{rep_name}({emp_no})" if rep_name else emp_no
            ch_label = f"，二级渠道：'{ch_l2}'" if ch_l2 else ""
            stores.append(
                {
                    "name": sname,
                    "store_id": sno,
                    "channel_l2": ch_l2 or None,
                    "unique": True,
                }
            )
            subjects.append(f"门店「{sname}」({sno})")
            risks.append(
                f"场维：门店「{sname}」唯一对应 store_no='{sno}'"
                f"（负责业代：{rep_label}{ch_label}，全窗 {order_cnt} 单 / 销额 {sales_amt:.2f} 元），"
                f"SQL 过滤请直接写 store_no = '{sno}'。"
            )
        else:
            active_cands = [r for r in cands if int(r[4] or 0) > 0]
            primary_cands = [r for r in cands if bool(r[9])]
            anchor_cand = (
                primary_cands[0]
                if len(primary_cands) == 1
                else (active_cands[0] if active_cands else cands[0])
            )
            anchor_sno = str(anchor_cand[0] or "")
            anchor_ch = str(anchor_cand[8] or "").strip()
            stores.append(
                {
                    "name": sname,
                    "unique": False,
                    "anchor_store_id": anchor_sno or None,
                    "channel_l2": anchor_ch or None,
                }
            )
            subjects.append(f"门店「{sname}」（重名共 {len(cands)} 家）")
            desc_bits: list[str] = []
            for r in cands[:5]:
                sno, _, emp_no, rep_name, order_cnt, sales_amt, narrow_r, pile_q, ch_l2, on_pri = r
                rep_label = rep_name or emp_no
                ch_bit = f"/{ch_l2}" if ch_l2 else ""
                pri_bit = "/今日主推线" if on_pri else ""
                extra = ""
                if narrow_r is not None:
                    extra += f"/窄单率{float(narrow_r) * 100:.0f}%"
                if pile_q is not None:
                    extra += f"/堆头{int(pile_q)}"
                desc_bits.append(
                    f"store_no='{sno}'[{rep_label}{ch_bit}{pri_bit}, 全窗{order_cnt}单/销额{sales_amt:.0f}元{extra}]"
                )
            cand_str = "；".join(desc_bits)
            if len(active_cands) == 1:
                top_sno = str(active_cands[0][0])
                top_orders = int(active_cands[0][4] or 0)
                risks.append(
                    f"场维：门店「{sname}」在库中有 {len(cands)} 家同名店（{cand_str}）。"
                    f"其中仅 store_no='{top_sno}' 全窗有单（{top_orders} 单），其余为 0 单沉睡同名店；"
                    f"查已进货系列/开单/窄单等活跃指标时须锁定 WHERE store_no = '{top_sno}'，"
                    f"严禁按 store_name 无序 LIMIT 1 误取 0 单同名店。"
                )
            elif len(primary_cands) == 1 and sname in bracketed:
                pri_sno = str(primary_cands[0][0])
                top_sno = str(active_cands[0][0]) if active_cands else pri_sno
                active_snos = ", ".join(f"'{r[0]}'" for r in active_cands[:5])
                risks.append(
                    f"场维：门店「{sname}」在库中有 {len(cands)} 家同名店（{cand_str}）。"
                    f"其中位于今日主推路线（早会派单卡目标店）的唯一门店为 store_no='{pri_sno}'，"
                    f"全窗开单最多的同名店为 store_no='{top_sno}'；"
                    f"若从早会今日卡片跟进单店请优先锁定 WHERE store_no = '{pri_sno}'（或用 store_no IN ({active_snos}) 按 store_no 分店展示并注明同名店），"
                    f"严禁按 store_name 无序 LIMIT 1。"
                )
            elif len(active_cands) > 1:
                top_sno = str(active_cands[0][0])
                active_snos = ", ".join(f"'{r[0]}'" for r in active_cands[:5])
                risks.append(
                    f"场维：门店「{sname}」在库中有 {len(cands)} 家同名店（{cand_str}）。"
                    f"严禁按 store_name 无序 LIMIT 1（会误取 0 单沉睡同名店）；"
                    f"查已进货系列/开单/窄单等指标时，请锁定开单最多的主店 store_no='{top_sno}'"
                    f"（或用 store_no IN ({active_snos}) 按 store_no 分店展示并注明同名店）。"
                )
            else:
                top_sno = str(cands[0][0])
                risks.append(
                    f"场维：门店「{sname}」在库中有 {len(cands)} 家同名店（{cand_str}），"
                    f"请按 store_no 分组查询（如 store_no='{top_sno}'），禁止只按 store_name 聚合或无序 LIMIT 1。"
                )
    return {
        "stores": stores,
        "risks": risks,
        "subjects": subjects,
        "has_store": bool(stores),
    }


def intent_preprocess(
    question: str,
    *,
    db_path: Path | str | None = None,
    prior_sql_basis: str | None = None,
    con: Any | None = None,
) -> dict[str, Any]:
    q = (question or "").strip()
    if not q:
        return _failed("empty_user_text")

    own = con is None
    if own:
        if db_path is None:
            raise TypeError("intent_preprocess requires con= or db_path=")
        from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

        con = open_readonly_counted(db_path)
    assert con is not None
    try:
        try:
            lexicon = load_lexicon(con)
        except Exception as e:
            return _failed(f"intent_lexicon unavailable: {e}")
        if not lexicon:
            return _failed("intent_lexicon empty")

        store_info = detect_stores_mart(q, con, lexicon)
        matched_store_names = [
            str(s.get("name") or "")
            for s in (store_info.get("stores") or [])
            if s.get("name")
        ]
        # 仅将已识别为真实门店的店名（及书名号包裹）从货维扫描文本中移除；
        # 非门店的书名号（如【高汤面系列】）保留给 classify_product_grain 识别。
        q_for_grain = q
        for sname in sorted(matched_store_names, key=len, reverse=True):
            if sname:
                q_for_grain = q_for_grain.replace(f"【{sname}】", " ").replace(sname, " ")
        grain = classify_product_grain(q_for_grain, lexicon, slim={})
        status = grain.get("status")
        has_locked_store = bool(store_info.get("has_store"))
        if status in {STATUS_TOO_BROAD, STATUS_TOO_NARROW}:
            applied = {
                "ok": True,
                "rule_id": "MART_grain_block",
                "intent_clear": False,
                "keep_prior": False,
                "missing": _with_map_hint(str(grain.get("missing") or "货维未明")),
                "next_tool": YP_MAP_TOOL,
                "risks": [],
                "text": q,
                "grain": grain,
                "metric": detect_metric_mart(q, lexicon, has_locked_store=has_locked_store),
            }
            applied["feedback"] = format_intent_feedback(applied)
            llm = slim_llm_payload(applied)
            llm["next_tool"] = YP_MAP_TOOL
            applied["llm"] = llm
            return applied

        time_info = detect_time_mode(q, lexicon=lexicon, week_universe={})
        window = detect_mart_window(q, lexicon)
        prior = detect_prior_period(q, lexicon)
        metric = detect_metric_mart(q, lexicon, has_locked_store=has_locked_store)
        top_n = detect_top_n(q, lexicon)
        sort_order = detect_sort_order(q, lexicon)
        dims = detect_mart_dims(
            q,
            lexicon,
            masked_store_names=matched_store_names,
            has_locked_store=has_locked_store,
        )
        if has_locked_store:
            dims["has_venue"] = True
            dims["entities"] = {
                **(dims.get("entities") or {}),
                "stores": store_info["stores"],
            }
            dims["subjects"] = list(dims.get("subjects") or []) + list(
                store_info.get("subjects") or []
            )
            dims["risks"] = list(dims.get("risks") or []) + list(store_info["risks"])
        pron = detect_pronoun_subject(q, con=con, db_path=db_path)
        unknown = detect_unknown_persons(q, lexicon, con=con, db_path=db_path)
        grain_ok = status in _LOCK_OK
        sku_ok = bool(dims.get("has_sku"))
        huo_ok = grain_ok or sku_ok
        # grain=none 仍可 intent_clear（有指标/代词）。不补「请 search」——光杆「产品」无货维建议。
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


intent_preprocess_mart = intent_preprocess
