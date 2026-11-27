"""会后深挖 42 条模板里、M33–M40 尚未覆盖的句式。金标跟 harness 面品库走。

去重（不在本文件重复）：
- M34 缺口对比、M35 滞销明细、M38 高频复购高潜、M39 已铺市未动销、M40 全所 0 堆头双支柱排名。
- M33 已是「空跑沉睡数量与路线分布」；这里只补「二级渠道与进店次数」。
- M36 是已废弃的拜访+同渠道缝合句，模板已拆开，不回加。

同一句式多张卡共用的（系列排行、拜访明细、渠道等级、订单明细、临期/效期）收成一条。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_LOST = (
    "(COALESCE(is_lost_candidate, FALSE) OR COALESCE(is_lost_single_a_or_display, FALSE))"
)
_PILLAR = "(COALESCE(is_supermarket, FALSE) OR is_display_shop = '是')"
_ACTIVE = "NOT COALESCE(is_dormant, FALSE)"

_CACHE: dict[str, dict[str, Any]] = {}


def _connect(db_path: Path | None = None):
    import duckdb

    from tests.orm_mart.harness.orm_duckdb_bind import ensure_harness_duckdb

    if db_path is not None:
        return duckdb.connect(str(db_path), read_only=True)
    raw = (os.environ.get("MART_DUCKDB") or "").strip()
    if raw:
        cand = Path(raw).expanduser().resolve()
        if cand.name != "mart_slice.duckdb" and cand.is_file():
            return duckdb.connect(str(cand), read_only=True)
    return duckdb.connect(str(ensure_harness_duckdb("mianpin")), read_only=True)


def _amt_tokens(value: float) -> list[str]:
    n = float(value or 0)
    tokens = [str(int(round(n))), f"{n:.1f}", f"{n:.0f}"]
    if n >= 10000:
        wan = n / 10000
        tokens.append(f"{wan:.1f}万")
        tokens.append(f"{wan:.2f}万")
    out: list[str] = []
    for tok in tokens:
        if tok not in out:
            out.append(tok)
    return out


def _date_tokens(value: Any) -> list[str]:
    text = str(value or "")[:10]
    if len(text) < 10:
        return [text] if text else []
    month = str(int(text[5:7]))
    day = str(int(text[8:10]))
    return [text, f"{month}月{day}日", f"{text[5:7]}-{text[8:10]}"]


def load_pack_gold(db_path: Path | None = None) -> dict[str, Any]:
    key = str(db_path or os.environ.get("MART_DUCKDB") or "mianpin")
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    con = _connect(db_path)
    try:
        gold = _query(con)
    finally:
        con.close()
    _CACHE[key] = gold
    return gold


def _query(con: Any) -> dict[str, Any]:
    lost_super = con.execute(
        f"""
        SELECT store_no, store_name, owner_person_name, sales_employee_no,
               sales_amount_win, gap_days, order_cnt_win, qty_win,
               avg_adjacent_gap_days, channel_l2, store_level, is_display_shop
        FROM metric_store_asof
        WHERE COALESCE(is_supermarket, FALSE) AND {_LOST}
        ORDER BY sales_amount_win DESC NULLS LAST
        LIMIT 1
        """
    ).fetchone()
    if not lost_super:
        raise AssertionError("切片上没有失客商超，无法绑定会后深挖金标")
    (
        store_no, store_name, rep, emp, sales, gap_days, order_cnt, qty,
        avg_gap, channel, level, display,
    ) = lost_super
    lost_super_cnt = con.execute(
        f"""
        SELECT COUNT(*) FROM metric_store_asof
        WHERE COALESCE(is_supermarket, FALSE) AND {_LOST}
        """
    ).fetchone()[0]
    orders = con.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(sales_amount), 0), COALESCE(SUM(qty_sum), 0)
        FROM metric_order WHERE store_no = ?
        """,
        [store_no],
    ).fetchone()
    series = con.execute(
        """
        SELECT p.atlas_l4, COALESCE(SUM(s.qty_win), 0), COALESCE(SUM(s.sales_amount_win), 0)
        FROM metric_store_sku s
        JOIN product p ON s.product_no = p.product_no
        WHERE s.store_no = ?
          AND TRIM(COALESCE(p.atlas_l4, '')) NOT IN ('', '未匹配图谱')
          AND TRIM(COALESCE(p.atlas_l3, '')) <> '未匹配图谱'
        GROUP BY 1
        ORDER BY 3 DESC
        LIMIT 1
        """,
        [store_no],
    ).fetchone()
    visit = con.execute(
        """
        SELECT COUNT(*), MAX(event_date)
        FROM visit_event WHERE store_no = ?
        """,
        [store_no],
    ).fetchone()
    last_visit = con.execute(
        """
        SELECT event_date, COALESCE(employee_name, ''), dwell_sec
        FROM visit_event WHERE store_no = ?
        ORDER BY event_date DESC, event_at DESC
        LIMIT 1
        """,
        [store_no],
    ).fetchone()
    rep_supers = con.execute(
        """
        SELECT COUNT(*), COALESCE(SUM(sales_amount_win), 0)
        FROM metric_store_asof
        WHERE sales_employee_no = ? AND COALESCE(is_supermarket, FALSE)
        """,
        [emp],
    ).fetchone()
    rep_lost = con.execute(
        f"""
        SELECT COUNT(*) FROM metric_store_asof
        WHERE sales_employee_no = ? AND {_LOST}
        """,
        [emp],
    ).fetchone()[0]
    display_warn_cnt = con.execute(
        """
        SELECT COUNT(*) FROM metric_store_asof
        WHERE is_display_shop = '是'
          AND COALESCE(gap_days, 0) >= 15
          AND NOT COALESCE(is_lost_single_a_or_display, FALSE)
        """
    ).fetchone()[0]
    lost_display_cnt = con.execute(
        f"""
        SELECT COUNT(*) FROM metric_store_asof
        WHERE is_display_shop = '是' AND {_LOST}
        """
    ).fetchone()[0]
    empty_pillar = con.execute(
        f"""
        SELECT sales_employee_no, owner_person_name, store_no, store_name
        FROM metric_store_asof
        WHERE COALESCE(is_empty_visit_dormant, FALSE) AND {_PILLAR}
        ORDER BY sales_amount_win DESC NULLS LAST
        LIMIT 1
        """
    ).fetchone()
    if not empty_pillar:
        raise AssertionError("切片上没有空跑沉睡双支柱店")
    empty_rep_cnt = con.execute(
        f"""
        SELECT COUNT(*) FROM metric_store_asof
        WHERE sales_employee_no = ?
          AND COALESCE(is_empty_visit_dormant, FALSE) AND {_PILLAR}
        """,
        [empty_pillar[0]],
    ).fetchone()[0]
    empty_channel_rep = con.execute(
        """
        SELECT sales_employee_no, owner_person_name, COUNT(*)
        FROM metric_store_asof
        WHERE COALESCE(is_empty_visit_dormant, FALSE)
        GROUP BY 1, 2
        ORDER BY 3 DESC, 2
        LIMIT 1
        """
    ).fetchone()
    empty_channel = con.execute(
        """
        SELECT channel_l2, COUNT(*), COALESCE(SUM(visit_event_cnt), 0)
        FROM metric_store_asof
        WHERE sales_employee_no = ? AND COALESCE(is_empty_visit_dormant, FALSE)
        GROUP BY 1
        ORDER BY 2 DESC, 1
        LIMIT 1
        """,
        [empty_channel_rep[0]],
    ).fetchone()
    unvisited_rep = con.execute(
        """
        SELECT sales_employee_no, owner_person_name, COUNT(*)
        FROM metric_store_asof
        WHERE COALESCE(is_unvisited_dormant, FALSE)
        GROUP BY 1, 2
        ORDER BY 3 DESC, 2
        LIMIT 1
        """
    ).fetchone()
    unvisited_store = con.execute(
        """
        SELECT store_no, store_name, channel_l2, store_level, is_display_shop
        FROM metric_store_asof
        WHERE sales_employee_no = ? AND COALESCE(is_unvisited_dormant, FALSE)
        ORDER BY store_name
        LIMIT 1
        """,
        [unvisited_rep[0]],
    ).fetchone()
    unvisited_routes = con.execute(
        """
        SELECT COUNT(DISTINCT rs.route_id)
        FROM metric_store_asof ms
        LEFT JOIN route_store rs ON rs.store_no = ms.store_no
        WHERE ms.sales_employee_no = ? AND COALESCE(ms.is_unvisited_dormant, FALSE)
        """,
        [unvisited_rep[0]],
    ).fetchone()[0]
    oneshot = con.execute(
        """
        SELECT store_no, store_name, owner_person_name, sales_employee_no,
               first_order_date, first_order_qty, first_order_sku_cnt, sales_amount_win
        FROM metric_store_asof
        WHERE COALESCE(is_oneshot_win, FALSE)
        ORDER BY sales_amount_win DESC NULLS LAST
        LIMIT 1
        """
    ).fetchone()
    oneshot_cnt = con.execute(
        """
        SELECT COUNT(*) FROM metric_store_asof
        WHERE sales_employee_no = ? AND COALESCE(is_oneshot_win, FALSE)
        """,
        [oneshot[3]],
    ).fetchone()[0]
    narrow = con.execute(
        """
        SELECT person_name, employee_no, order_cnt_win, drop_size_qty_win, narrow_order_ratio_win
        FROM metric_rep_asof
        ORDER BY order_cnt_win DESC NULLS LAST
        LIMIT 1
        """
    ).fetchone()
    zero_rep = con.execute(
        f"""
        SELECT sales_employee_no, owner_person_name, COUNT(*),
               COALESCE(SUM(sales_amount_win), 0)
        FROM metric_store_asof
        WHERE {_ACTIVE} AND pile_qty = 0 AND {_PILLAR}
        GROUP BY 1, 2
        ORDER BY 3 DESC, 4 DESC
        LIMIT 1
        """
    ).fetchone()
    zero_top = con.execute(
        f"""
        SELECT store_name, sales_amount_win
        FROM metric_store_asof
        WHERE sales_employee_no = ? AND {_ACTIVE} AND pile_qty = 0 AND {_PILLAR}
        ORDER BY sales_amount_win DESC NULLS LAST
        LIMIT 1
        """,
        [zero_rep[0]],
    ).fetchone()
    sku = con.execute(
        """
        SELECT s.store_no, s.store_name, s.dist_sku_name, s.virtual_remaining_days,
               s.last_order_date, s.last_order_qty, s.velocity_14d_qty,
               m.owner_person_name
        FROM metric_store_sku s
        JOIN metric_store_asof m ON m.store_no = s.store_no
        WHERE s.virtual_remaining_days IS NOT NULL
        ORDER BY s.virtual_remaining_days ASC, s.sales_amount_win DESC
        LIMIT 1
        """
    ).fetchone()
    expiry_cnt = con.execute(
        """
        SELECT COUNT(DISTINCT store_no) FROM metric_store_sku
        WHERE virtual_remaining_days IS NOT NULL AND virtual_remaining_days <= 60
        """
    ).fetchone()[0]
    pillar = con.execute(
        f"""
        SELECT
          COUNT(*) FILTER (WHERE pile_qty > 0),
          COUNT(*) FILTER (WHERE pile_qty = 0),
          COALESCE(SUM(sales_amount_win), 0)
        FROM metric_store_asof
        WHERE {_ACTIVE} AND {_PILLAR}
        """
    ).fetchone()
    lost_all = con.execute(
        f"""
        SELECT COUNT(*), COALESCE(SUM(sales_amount_win), 0)
        FROM metric_store_asof WHERE {_LOST}
        """
    ).fetchone()
    lost_top_rep = con.execute(
        f"""
        SELECT owner_person_name, COUNT(*), COALESCE(SUM(sales_amount_win), 0)
        FROM metric_store_asof WHERE {_LOST}
        GROUP BY 1
        ORDER BY 3 DESC
        LIMIT 1
        """
    ).fetchone()
    yesterday = con.execute(
        """
        WITH meta AS (SELECT t_asof FROM slice_meta),
        yd AS (
          SELECT v.employee_no, v.store_no
          FROM visit_event v, meta
          WHERE v.event_date = meta.t_asof - INTERVAL 1 DAY
          GROUP BY 1, 2
        ),
        od AS (
          SELECT o.store_no
          FROM metric_order o, meta
          WHERE o.order_date = meta.t_asof - INTERVAL 1 DAY
            AND COALESCE(o.sales_amount, 0) > 0
          GROUP BY 1
        ),
        miss AS (
          SELECT yd.employee_no, yd.store_no
          FROM yd LEFT JOIN od ON od.store_no = yd.store_no
          WHERE od.store_no IS NULL
        )
        SELECT p.person_name, miss.employee_no, COUNT(*)
        FROM miss
        JOIN person p ON p.employee_no = miss.employee_no
        GROUP BY 1, 2
        ORDER BY 3 DESC, 1
        LIMIT 1
        """
    ).fetchone()
    y_store = con.execute(
        """
        WITH meta AS (SELECT t_asof FROM slice_meta),
        yd AS (
          SELECT DISTINCT store_no FROM visit_event v, meta
          WHERE v.employee_no = ? AND v.event_date = meta.t_asof - INTERVAL 1 DAY
        ),
        od AS (
          SELECT DISTINCT o.store_no FROM metric_order o, meta
          WHERE o.order_date = meta.t_asof - INTERVAL 1 DAY
            AND COALESCE(o.sales_amount, 0) > 0
        )
        SELECT s.store_name, s.sales_amount_win, s.gap_days
        FROM yd
        LEFT JOIN od ON od.store_no = yd.store_no
        JOIN metric_store_asof s ON s.store_no = yd.store_no
        WHERE od.store_no IS NULL
        ORDER BY s.sales_amount_win DESC NULLS LAST
        LIMIT 1
        """,
        [yesterday[1]],
    ).fetchone()
    d7 = con.execute(
        """
        SELECT person_name, employee_no, sales_amount_d7, order_cnt_d7,
               drop_size_qty_win, narrow_order_ratio_win
        FROM metric_rep_asof
        ORDER BY sales_amount_d7 DESC NULLS LAST
        LIMIT 1
        """
    ).fetchone()
    return {
        "store_no": str(store_no),
        "store_name": str(store_name),
        "rep": str(rep),
        "emp": str(emp),
        "sales": float(sales or 0),
        "gap_days": int(gap_days or 0),
        "order_cnt": int(order_cnt or 0),
        "qty": float(qty or 0),
        "avg_gap": float(avg_gap or 0),
        "drop_size": float(qty or 0) / float(order_cnt or 1),
        "channel": str(channel or ""),
        "level": None if level is None else str(level),
        "display": str(display or ""),
        "order_rows": int(orders[0] or 0),
        "order_sales": float(orders[1] or 0),
        "series_name": str(series[0]) if series else "",
        "series_amt": float(series[2] or 0) if series else 0.0,
        "visit_cnt": int(visit[0] or 0),
        "last_visit_date": str(last_visit[0])[:10] if last_visit else "",
        "last_visitor": str(last_visit[1] or "") if last_visit else "",
        "rep_super_cnt": int(rep_supers[0] or 0),
        "rep_super_sales": float(rep_supers[1] or 0),
        "rep_lost_cnt": int(rep_lost or 0),
        "lost_super_cnt": int(lost_super_cnt or 0),
        "display_warn_cnt": int(display_warn_cnt or 0),
        "lost_display_cnt": int(lost_display_cnt or 0),
        "empty_rep": str(empty_pillar[1]),
        "empty_store": str(empty_pillar[3]),
        "empty_cnt": int(empty_rep_cnt or 0),
        "empty_ch_rep": str(empty_channel_rep[1]),
        "empty_ch_total": int(empty_channel_rep[2] or 0),
        "empty_channel": str(empty_channel[0] or ""),
        "empty_channel_cnt": int(empty_channel[1] or 0),
        "unvisited_rep": str(unvisited_rep[1]),
        "unvisited_cnt": int(unvisited_rep[2] or 0),
        "unvisited_store": str(unvisited_store[1]),
        "unvisited_channel": str(unvisited_store[2] or ""),
        "unvisited_level": None if unvisited_store[3] is None else str(unvisited_store[3]),
        "unvisited_display": str(unvisited_store[4] or ""),
        "unvisited_routes": int(unvisited_routes or 0),
        "oneshot_store": str(oneshot[1]),
        "oneshot_rep": str(oneshot[2]),
        "oneshot_date": str(oneshot[4])[:10],
        "oneshot_qty": float(oneshot[5] or 0),
        "oneshot_sku": int(oneshot[6] or 0),
        "oneshot_sales": float(oneshot[7] or 0),
        "oneshot_cnt": int(oneshot_cnt or 0),
        "narrow_rep": str(narrow[0]),
        "narrow_orders": int(narrow[2] or 0),
        "narrow_drop": float(narrow[3] or 0),
        "narrow_ratio": float(narrow[4] or 0),
        "zero_rep": str(zero_rep[1]),
        "zero_cnt": int(zero_rep[2] or 0),
        "zero_store": str(zero_top[0]),
        "zero_amt": float(zero_top[1] or 0),
        "sku_store": str(sku[1]),
        "sku_name": str(sku[2]),
        "sku_days": int(sku[3]),
        "sku_date": str(sku[4])[:10],
        "sku_rep": str(sku[7] or ""),
        "expiry_cnt": int(expiry_cnt or 0),
        "pillar_with": int(pillar[0] or 0),
        "pillar_zero": int(pillar[1] or 0),
        "pillar_sales": float(pillar[2] or 0),
        "lost_cnt": int(lost_all[0] or 0),
        "lost_sales": float(lost_all[1] or 0),
        "lost_top_rep": str(lost_top_rep[0]),
        "lost_top_cnt": int(lost_top_rep[1] or 0),
        "y_rep": str(yesterday[0]),
        "y_cnt": int(yesterday[2] or 0),
        "y_store": str(y_store[0]),
        "y_amt": float(y_store[1] or 0),
        "d7_rep": str(d7[0]),
        "d7_sales": float(d7[2] or 0),
        "d7_orders": int(d7[3] or 0),
        "d7_drop": float(d7[4] or 0),
        "d7_ratio": float(d7[5] or 0),
    }


def _spec(
    cid: str,
    alias: str,
    label: str,
    turn: str,
    sql_any: list[str],
    gold: dict[str, Any],
    text_all: list[str] | None = None,
    text_groups: list[list[str]] | None = None,
    sql_none_extra: list[str] | None = None,
    text_none_extra: list[str] | None = None,
    drop_text_bans: tuple[str, ...] = (),
) -> dict[str, Any]:
    from tests.orm_mart.harness.scenarios_mp import WROOM_SQL_BAN, WROOM_TEXT_BAN

    text_bans = [p for p in WROOM_TEXT_BAN if p not in drop_text_bans]
    text_bans.extend(text_none_extra or [])
    return {
        "id": cid,
        "aliases": [alias],
        "label": label,
        "turns": [turn],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + list(sql_none_extra or []),
        "expect_sql_any_re": sql_any,
        "expect_text_none_re": text_bans,
        "expect_text_all": list(text_all or []),
        "expect_text_groups": list(text_groups or []),
        "gold": gold,
    }


def _empty_group() -> list[str]:
    return ["0家", "0 家", "没有", "无", "暂无", "不存在", "未发现"]


def _ratio_pct_tokens(value: float) -> list[str]:
    from app.services.result_briefing_agent import format_ratio_percent

    shown = format_ratio_percent(value) or ""
    return [tok for tok in (shown, shown[:-1] if shown.endswith("%") else "") if tok]


def pack_specs(db_path: Path | None = None) -> list[dict[str, Any]]:
    g = load_pack_gold(db_path)
    ratio_pct = _ratio_pct_tokens(g["narrow_ratio"])
    d7_pct = _ratio_pct_tokens(g["d7_ratio"])
    return [
        _spec(
            "m41", "mp-store-order-lines",
            "单店全窗各笔订单的业务日、系列数、SKU数、箱数、销售额与是否窄单",
            f"查询业代 {g['rep']} 所辖的【{g['store_name']}】全窗各笔订单的业务日、系列数、SKU数、箱数、销售额与是否窄单",
            [r"\bmetric_order\b", r"\bseries_cnt\b", r"\bsku_cnt\b", r"\bis_narrow_order\b"],
            g,
            [g["store_name"], g["rep"]],
            [_amt_tokens(g["order_sales"]), [str(g["order_rows"])]],
        ),
        _spec(
            "m42", "mp-rep-supermarket-gap",
            "业代名下商超的全窗销售额、订单数与进货断档天数",
            f"查看 {g['rep']} 名下所有商超门店的全窗销售额、订单数与进货断档天数",
            [r"\bmetric_store_asof\b", r"\bis_supermarket\b", r"\bgap_days\b"],
            g,
            [g["rep"], g["store_name"]],
            [[str(g["rep_super_cnt"])], _amt_tokens(g["rep_super_sales"])],
        ),
        _spec(
            "m43", "mp-store-series-rank",
            "单店全窗各系列进货箱数与销售额排行",
            f"查询业代 {g['rep']} 所辖的【{g['store_name']}】全窗各系列的进货箱数与销售额排行",
            [r"\batlas_l4\b", r"\bqty_win\b|\bqty\b", r"\bsales_amount"],
            g,
            [g["store_name"], g["series_name"]],
            [_amt_tokens(g["series_amt"])],
        ),
        _spec(
            "m44", "mp-display-gap-warn",
            "全所陈列专架断档预警门店清单",
            "查看全所当前陈列专架断档预警门店分布清单",
            [r"\bis_display_shop\b", r"\bgap_days\b"],
            g,
            text_groups=[_empty_group()] if g["display_warn_cnt"] == 0 else [[str(g["display_warn_cnt"])]],
        ),
        _spec(
            "m45", "mp-store-gap-metrics",
            "单店订单数、单均件数、平均进货间隔与进货断档天数",
            f"查询业代 {g['rep']} 所辖的【{g['store_name']}】全窗订单数、单均件数、平均进货间隔与进货断档天数",
            [r"\bmetric_store_asof\b", r"\border_cnt_win\b", r"\bavg_adjacent_gap_days\b", r"\bgap_days\b"],
            g,
            [g["store_name"]],
            [[str(g["order_cnt"])], [str(g["gap_days"]), f"{g['gap_days']}天"]],
        ),
        _spec(
            "m46", "mp-rep-lost-rank",
            "业代名下失客门店的全窗销售额与进货断档天数排名",
            f"查看 {g['rep']} 名下所有失客门店的全窗销售额与进货断档天数排名",
            [r"\bmetric_store_asof\b", r"is_lost_candidate|is_lost_single_a_or_display", r"\bgap_days\b"],
            g,
            [g["rep"], g["store_name"]],
            [[str(g["rep_lost_cnt"])], _amt_tokens(g["sales"])],
        ),
        _spec(
            "m47", "mp-store-visits",
            "单店拜访日期、打卡人与停留时长",
            f"查询业代 {g['rep']} 所辖的【{g['store_name']}】全窗拜访记录的拜访日期、打卡人与停留时长明细",
            [r"\bvisit_event\b", r"\bevent_date\b", r"\bdwell_sec\b"],
            g,
            [g["store_name"]],
            [[str(g["visit_cnt"])], _date_tokens(g["last_visit_date"])],
        ),
        _spec(
            "m48", "mp-empty-visit-pillar",
            "业代名下空跑沉睡双支柱店清单",
            f"查看 {g['empty_rep']} 名下所有空跑沉睡双支柱店的清单",
            [r"\bis_empty_visit_dormant\b", r"\bis_supermarket\b", r"\bis_display_shop\b"],
            g,
            [g["empty_rep"], g["empty_store"]],
            [[str(g["empty_cnt"])]],
        ),
        _spec(
            "m49", "mp-store-channel-level",
            "单店二级渠道、门店等级与是否陈列店",
            f"查询业代 {g['unvisited_rep']} 所辖的【{g['unvisited_store']}】二级渠道、门店等级与是否陈列店",
            [r"\bmetric_store_asof\b|\bstore\b", r"\bchannel_l2\b", r"\bis_display_shop\b"],
            g,
            [g["unvisited_store"], g["unvisited_channel"], g["unvisited_display"]],
            text_none_extra=[r"等级\s*[A-D]", r"C\s*类", r"县城3级"],
        ),
        _spec(
            "m50", "mp-unvisited-route",
            "业代名下未拜访沉睡门店的数量与路线分布",
            f"查看 {g['unvisited_rep']} 名下未拜访沉睡门店的数量与路线分布",
            [r"\bis_unvisited_dormant\b", r"\broute_store\b"],
            g,
            [g["unvisited_rep"]],
            [[
                f"{g['unvisited_cnt']}家",
                f"{g['unvisited_cnt']} 家",
                f"总数为{g['unvisited_cnt']}",
                f"数量为 {g['unvisited_cnt']}",
                f"数量为{g['unvisited_cnt']}",
            ]],
            text_none_extra=[r"c00001f3", r"6\s*家"],
        ),
        _spec(
            "m51", "mp-empty-visit-channel",
            "业代名下空跑沉睡门店的二级渠道与进店次数",
            f"查看 {g['empty_ch_rep']} 名下空跑沉睡门店的二级渠道与进店次数明细",
            [r"\bis_empty_visit_dormant\b", r"\bchannel_l2\b", r"visit_event_cnt|visit_event"],
            g,
            [g["empty_ch_rep"], g["empty_channel"]],
            [[str(g["empty_ch_total"]), str(g["empty_channel_cnt"])]],
        ),
        _spec(
            "m52", "mp-oneshot-store",
            "单店首单日期、首单件数、激活首单SKU数与全窗销售额",
            f"查询业代 {g['oneshot_rep']} 所辖的【{g['oneshot_store']}】首单日期、首单件数、激活首单SKU数与全窗销售额",
            [r"\bfirst_order_date\b", r"\bfirst_order_qty\b", r"\bfirst_order_sku_cnt\b"],
            g,
            [g["oneshot_store"]],
            [_date_tokens(g["oneshot_date"]), [str(int(g["oneshot_qty"]))], _amt_tokens(g["oneshot_sales"])],
        ),
        _spec(
            "m53", "mp-oneshot-list",
            "业代名下一锤子店清单",
            f"查看 {g['oneshot_rep']} 名下一锤子店的首单日期、首单件数与全窗销售额清单",
            [r"\bis_oneshot_win\b", r"\bfirst_order_date\b"],
            g,
            [g["oneshot_rep"], g["oneshot_store"]],
            [[str(g["oneshot_cnt"])]],
        ),
        _spec(
            "m54", "mp-unvisited-channel",
            "业代名下未拜访沉睡门店的二级渠道分布与门店清单",
            f"查看 {g['unvisited_rep']} 名下未拜访沉睡门店的二级渠道分布与门店清单",
            [r"\bis_unvisited_dormant\b", r"\bchannel_l2\b"],
            g,
            [g["unvisited_rep"], g["unvisited_store"], g["unvisited_channel"]],
        ),
        _spec(
            "m55", "mp-rep-narrow-rate",
            "业代全窗订单数、单均件数与窄单率",
            f"查看业代 {g['narrow_rep']} 全窗订单数、单均件数与窄单率",
            [r"\bmetric_rep_asof\b", r"\border_cnt_win\b", r"\bdrop_size_qty_win\b", r"\bnarrow_order_ratio_win\b"],
            g,
            [g["narrow_rep"]],
            [[str(g["narrow_orders"])], ratio_pct],
        ),
        _spec(
            "m56", "mp-rep-zero-pile-pillar",
            "业代名下 0 堆头双支柱活跃门店的全窗销售额排名",
            f"查看 {g['zero_rep']} 名下 0 堆头双支柱活跃门店的全窗销售额排名",
            [r"\bpile_qty\b", r"\bis_supermarket\b", r"\bis_display_shop\b", r"\bsales_amount_win\b"],
            g,
            [g["zero_rep"], g["zero_store"]],
            [[str(g["zero_cnt"])], _amt_tokens(g["zero_amt"])],
            sql_none_extra=[r"COALESCE\s*\(\s*(?:\w+\.)?pile_qty\s*,"],
        ),
        _spec(
            "m57", "mp-store-sku-remaining",
            "单店各单品的最近一单日期、箱数、虚拟剩余保质期与双周周转需求量",
            f"查询业代 {g['sku_rep']} 所辖的【{g['sku_store']}】各单品的最近一单日期、最近一单箱数、虚拟剩余保质期与双周周转需求量",
            [r"\bmetric_store_sku\b", r"\bvirtual_remaining_days\b", r"\bvelocity_14d_qty\b"],
            g,
            [g["sku_store"], g["sku_name"]],
            [[str(g["sku_days"])], _date_tokens(g["sku_date"])],
        ),
        _spec(
            "m58", "mp-office-expiry",
            "全所临期预警门店的单品明细",
            "查看全所临期预警门店的单品明细、虚拟剩余保质期与责任业代",
            [r"\bvirtual_remaining_days\b"],
            g,
            ["结果中无该记录"],
            [_empty_group(), ["临期"]],
            text_none_extra=[
                r"全为\s*NULL",
                r"结果中无该字段",
                r"无法回答",
            ],
            # 词表检索的回包里就有 recommend_qty 列名，不是模型在建议补货
            drop_text_bans=("recommend_qty",),
        ),
        _spec(
            "m59", "mp-lost-supermarkets",
            "全所失客商超的责任业代、销额、断档天数与路线",
            f"查询全所 {g['lost_super_cnt']} 家失客商超的责任业代、全窗销额、断档天数与所在路线明细",
            [r"\bis_supermarket\b", r"is_lost_candidate|is_lost_single_a_or_display", r"\bgap_days\b", r"\broute_"],
            g,
            [g["store_name"], g["rep"]],
            [[str(g["lost_super_cnt"])], _amt_tokens(g["sales"])],
        ),
        _spec(
            "m60", "mp-lost-display",
            "全所失客陈列专架店的销量排行与责任业代",
            f"查询全所 {g['lost_display_cnt']} 家失客陈列专架店的销量排行与责任业代分布",
            [r"\bis_display_shop\b", r"is_lost_candidate|is_lost_single_a_or_display"],
            g,
            text_groups=[_empty_group()] if g["lost_display_cnt"] == 0 else [[str(g["lost_display_cnt"])]],
        ),
        _spec(
            "m61", "mp-pillar-pile-counts",
            "全所双支柱活跃门店的有堆头、0 堆头与全窗销售额",
            "查看全所双支柱活跃门店的有堆头门店数、0 堆头门店数与全窗销售额",
            [r"\bpile_qty\b", r"\bis_supermarket\b", r"\bis_display_shop\b", r"\bsales_amount_win\b"],
            g,
            text_groups=[
                [str(g["pillar_with"])],
                [str(g["pillar_zero"])],
                _amt_tokens(g["pillar_sales"]),
            ],
            sql_none_extra=[r"COALESCE\s*\(\s*(?:\w+\.)?pile_qty\s*,"],
        ),
        _spec(
            "m62", "mp-office-lost",
            "全所失客门店的责任业代分布、销售额与进货断档天数",
            "查询全所失客门店的责任业代分布、全窗销售额与进货断档天数明细",
            [r"is_lost_candidate|is_lost_single_a_or_display", r"\bgap_days\b", r"\bsales_amount"],
            g,
            [g["lost_top_rep"]],
            [[str(g["lost_cnt"])], _amt_tokens(g["lost_sales"])],
        ),
        _spec(
            "m63", "mp-yesterday-no-order",
            "业代昨日拜访未开单门店的全窗销售额与进货断档天数",
            f"查询 {g['y_rep']} 昨日拜访未开单门店的全窗销售额与进货断档天数",
            [r"\bvisit_event\b", r"\bgap_days\b"],
            g,
            [g["y_rep"], g["y_store"]],
            [[str(g["y_cnt"])]],
        ),
        _spec(
            "m64", "mp-rep-d7",
            "全所各业代近 7 天销售额、订单数与全窗单均件数、窄单率",
            "查询全所各业代近 7 天销售额、近 7 天订单数与全窗单均件数、窄单率",
            [r"\bmetric_rep_asof\b", r"\bsales_amount_d7\b", r"\border_cnt_d7\b", r"\bnarrow_order_ratio_win\b"],
            g,
            [g["d7_rep"]],
            [_amt_tokens(g["d7_sales"]), [str(g["d7_orders"])], d7_pct],
        ),
    ]
