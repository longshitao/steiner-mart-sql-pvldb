"""问数本轮附上的战情室看板。只解释看板上的数，不重算路线分。"""

from __future__ import annotations

import json
from typing import Any

ASK_HIDDEN_KEYS = frozenset(
    {
        "std_efficiency_r30",
        "std_efficiency_r30_floored",
        "dupont_factor",
        "dupont_medal",
        "efficiency_gap_per_hr",
        "active_days_r30",
        "visit_event_cnt_r30",
        "visited_store_cnt_r30",
        "visit_freq_r30",
        "valid_dwell_cnt_r30",
        "dwell_null_ratio_r30",
        "owned_store_cnt",
        "missed_store_cnt_r30",
        "effective_visit_rate_r30",
        "store_coverage_rate_r30",
        "order_cnt_r30",
        "sku_depth_r30",
        "drop_size_r30",
        "hours_anomaly",
        "can_award_excellence",
        "anomaly_tags",
        "anomaly_tag",
        "thin_drop_p25",
        "D_strike",
        "D_width",
        "D_volume",
        "route_missed_r30_cnt",
        "p0_card_cnt",
        "target_box",
        "route_lost_cnt",
        "route_dormant_cnt",
        "route_promo_cnt",
        "route_thin_cnt",
        "route_visited_dormant_cnt",
        "sample_missed_store",
        "sample_promo_store",
        "sample_visited_dormant_store",
        "is_familiar_addicted",
        "is_polarized_width",
        "is_three_sku_ceiling",
        "strike_momentum_7v30",
        "has_high_pile_low_volume",
        "has_no_pile_thin_volume",
        "persona_key",
        "sub_reason_key",
        "p0_route_target",
        "specific_push_series",
        "route_specific_target",
        "quant_target_step",
        "persona_tag",
        "system_directives",
    }
)


def strip_ask_hidden(value: Any) -> Any:
    """问数投影用。嵌套字典里的同名键一并丢掉。"""
    if isinstance(value, dict):
        return {
            key: strip_ask_hidden(item)
            for key, item in value.items()
            if key not in ASK_HIDDEN_KEYS
        }
    if isinstance(value, list):
        return [strip_ask_hidden(item) for item in value]
    return value

_SECTIONS = ("header", "firm_progress", "store_ops", "charts", "routes", "reps")
_BAN_KEYS = frozenset(
    {"potential_display_cnt", "deep_dormant_ratio", "display_stalled_cnt"}
)
_ROUTE_KEYS = (
    "route_id",
    "employee_no",
    "store_cnt",
    "cadence_days",
    "weight",
    "lost_store_nos",
    "dormant_store_nos",
    "promo_store_nos",
    "thin_store_nos",
)
_REP_KEYS = (
    "employee_no",
    "person_name",
    "label",
    "bottleneck_dimension",
    "thin_drop",
    "narrow_order_ratio_win",
    "multiplier_status",
    "badges",
)
_WEIGHT_NOTE = (
    "weight 已在制备时写入，不要重算。"
    "单店分 = 渠道系数（普通 1.0、陈列 1.8、商超 2.5）"
    "×（失客 1.5、沉睡 1.2、支柱特陈/窄单 1.0、缩量：商超或陈列 0.8、普通店 0.5），"
    "一条线把店分加总后再乘跑线间隔。"
    "失客含 is_lost_candidate 或高价值一单流失；"
    "特陈/窄单是 promo_store_nos（非失客商超/陈列店满足：无堆头 pile_qty=0，或订单数≥2笔且窄单率>20%，仅1笔订单不算）；"
    "缩量是 thin_store_nos。"
    "看板 routes 仅含今日主推线，查候选路线总数及 is_primary 须查 route_candidate 表。"
)


def _drop_banned(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_banned(item)
            for key, item in value.items()
            if key not in _BAN_KEYS
        }
    if isinstance(value, list):
        return [_drop_banned(item) for item in value]
    return value


def _pick(row: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: row[key] for key in keys if key in row}


def render_board_ask_context(board: dict[str, Any] | None) -> str:
    """看板 JSON 里问数需要的几段。没有看板时返回空串。"""
    if not isinstance(board, dict) or not board:
        return ""
    board = strip_ask_hidden(board)
    payload: dict[str, Any] = {}
    for key in _SECTIONS:
        if key not in board:
            continue
        value = _drop_banned(board[key])
        if key == "routes" and isinstance(value, list):
            value = [_pick(row, _ROUTE_KEYS) for row in value if isinstance(row, dict)]
        elif key == "reps" and isinstance(value, list):
            value = [_pick(row, _REP_KEYS) for row in value if isinstance(row, dict)]
        payload[key] = value
    if not payload:
        return ""
    body = json.dumps(payload, ensure_ascii=False, default=str)
    return (
        "【战情室看板】以下数字来自当前看板，只用来解释看板上的数。"
        "每轮收到用户问题（含「是的，帮我看看那4家」等简短确认追问）第一步必须先调用 intent_preprocess_tool 获取本轮指代补齐与双支柱口径提示，严禁跳过。"
        "查库仍用问数表，不要把下面的店单当成 SQL 结果。"
        "routes 里的 dormant_store_nos 是今日主推线上的沉睡店号，不是未拜访沉睡（is_unvisited_dormant）；不能用这份名单的长度回答未拜访沉睡。\n"
        f"{_WEIGHT_NOTE}\n"
        f"{body}"
    )


def load_board_ask_context(con: Any) -> str:
    try:
        row = con.execute(
            "SELECT skeleton_json FROM morning_board_mart LIMIT 1"
        ).fetchone()
    except Exception:
        return ""
    if not row or not row[0]:
        return ""
    raw = row[0]
    if isinstance(raw, str):
        try:
            board = json.loads(raw)
        except json.JSONDecodeError:
            return ""
    elif isinstance(raw, dict):
        board = raw
    else:
        return ""
    return render_board_ask_context(board)


_SKELETON = """\
这是 Postgres 早会看板 board 的字段说明，没有数字。每轮与用户交互（含简短确认追问）必须先调用 intent_preprocess_tool 获取指代补齐与口径提示；看板数字必须再调 get_morning_board_tool。
顶层：header、windows、firm_progress、store_ops、charts、routes、reps、directives、directive_packs、case_lifecycle、drill_peek、pinned_cards。
header：as_of、product_line、org.office_name。
windows：full 与 month，各有 start、end、days。
firm_progress：month_sales、this_month_sales_target、yesterday_sales、time_progress（elapsed_days、month_days）、display（sales、store_cnt）、supermarket（sales、store_cnt）、overlap_count、non_display_median、non_display_zero_count、note。销量就是 month_sales，目标就是 this_month_sales_target。
store_ops：registered、dormant、lost、active_store_count、supermarket_dormant、supermarket_lost、display_dormant、display_lost、visit_store_cnt、order_cnt、window_visit_store_cnt、window_strike_store_cnt、note。
charts.series_top5[]：atlas_l3、atlas_l4、amount_win、stores_with、shelf_rate、moving_stores、velocity_rate。charts.reps[]：employee_no、person_name、narrow_order_ratio_win、pile_store_cnt。charts 另有 note。
routes[]：route_id、employee_no、store_cnt、cadence_days、weight，以及 lost / dormant / thin / promo。每一类是 {count, items}，item 形如 店号(店名)。制备原文只有店号，店名由取数工具补上。
reps[]：employee_no、person_name、nm、visit_store_cnt、strike_store_cnt、strike_rate、active_stores、qty_sum、order_cnt、drop_size_qty、r7_visit、r7_strike、r7_pct、drop_size_r7、narrow_order_ratio_win、label、unplanned_cnt、plan_store_cnt、badges、thin_drop、bottleneck_dimension、multiplier_status、sales_amount_yd、direction_suggestion、engine_direction_suggestion、direction_overridden、dispatch_cards。
directives：字符串列表。directive_packs[].text 与之一致。direction_overridden 为 true 时，direction_suggestion 已被人工改写，engine_direction_suggestion 仍是引擎原稿。
case_lifecycle：读取时现算的案卷摘要。pinned_cards：钉住的卡。drill_peek：下钻摘要。
不要引用 _slot*、hit_rule_ids、slot_timing。
不要引用滚动 30 天现算指标、杜邦因子、勋章、persona_key、sub_reason_key。这些只在早会看板，不在问数范围。
"""

_BOARD_SECTIONS = (
    "header",
    "windows",
    "firm_progress",
    "store_ops",
    "charts",
    "routes",
    "reps",
    "directives",
    "directive_packs",
    "case_lifecycle",
    "drill_peek",
    "pinned_cards",
)
_DROP_KEYS = frozenset(
    {"hit_rule_ids", "slot_timing", "directive_rule_ids", "system_directives"}
)
_ROUTE_LISTS = (
    ("lost_store_nos", "lost"),
    ("dormant_store_nos", "dormant"),
    ("thin_store_nos", "thin"),
    ("promo_store_nos", "promo"),
)


def render_morning_board_skeleton() -> str:
    """字段骨架。不含任何一期的数字。"""
    return _SKELETON + _WEIGHT_NOTE


def project_morning_board(
    board: dict[str, Any],
    *,
    section: str = "all",
    rep_names: list[str] | None = None,
    store_names: dict[str, str] | None = None,
    person_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """按板块裁 PG board。路线店号展开成 店号(店名)。"""
    source = board if isinstance(board, dict) else {}
    if "header" not in source and isinstance(source.get("board"), dict):
        source = source["board"]
    source = strip_ask_hidden(public_board_keys(source))
    chosen = (section or "all").strip() or "all"
    if chosen != "all" and chosen not in _BOARD_SECTIONS:
        return {"ok": False, "error": f"未知板块: {chosen}"}

    names = {str(k): str(v) for k, v in (store_names or {}).items() if v}
    people = {str(k): str(v) for k, v in (person_names or {}).items() if v}
    reps = [r for r in (source.get("reps") or []) if isinstance(r, dict)]
    for rep in reps:
        emp = str(rep.get("employee_no") or "")
        if emp and emp not in people and rep.get("person_name"):
            people[emp] = str(rep["person_name"])

    wanted = {str(x).strip() for x in (rep_names or []) if str(x).strip()}
    keep_emp: set[str] | None = None
    if wanted:
        keep_emp = set()
        for emp, person in people.items():
            if emp in wanted or person in wanted:
                keep_emp.add(emp)

    def take(key: str) -> Any:
        if key == "routes":
            return _project_routes(source.get("routes"), names, people, keep_emp)
        if key == "reps":
            rows = reps
            if keep_emp is not None:
                rows = [r for r in rows if str(r.get("employee_no") or "") in keep_emp]
            return rows
        return source.get(key)

    if chosen == "all":
        out = {key: take(key) for key in _BOARD_SECTIONS if key in source or key == "routes"}
        if "routes" in source:
            out["routes"] = take("routes")
        return {"section": "all", "board": out}

    data = take(chosen)
    out = {"section": chosen, chosen: data}
    if chosen == "routes" and wanted and not data:
        out["note"] = "没有匹配到这些业代"
    return out


def _project_routes(
    routes: Any,
    store_names: dict[str, str],
    people: dict[str, str],
    keep_emp: set[str] | None,
) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for route in routes or []:
        if not isinstance(route, dict):
            continue
        emp = str(route.get("employee_no") or "")
        if keep_emp is not None and emp not in keep_emp:
            continue
        item = {
            "route_id": route.get("route_id"),
            "employee_no": emp,
            "person_name": people.get(emp, ""),
            "store_cnt": route.get("store_cnt"),
            "cadence_days": route.get("cadence_days"),
            "weight": route.get("weight"),
        }
        for src, dest in _ROUTE_LISTS:
            nos = [str(no) for no in (route.get(src) or [])]
            labels = [
                f"{no}({store_names[no]})" if store_names.get(no) else no
                for no in nos
            ]
            item[dest] = {"count": len(labels), "items": labels}
        projected.append(item)
    return projected


def public_board_keys(board: dict[str, Any]) -> dict[str, Any]:
    """丢掉问数不该看见的内部键。投影前可选用。"""
    return {
        key: value
        for key, value in (board or {}).items()
        if not str(key).startswith("_") and key not in _DROP_KEYS
    }
