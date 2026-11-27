"""Phase 5 Frozen-Engine Blind Held-Out Enterprise Suite (H1-H24).

All 24 scenarios operate strictly over the frozen `app/` engine (`heldout-freeze` tag)
and read-only `tests/orm_mart/mart_slice_mp.duckdb` without modifying a single line of
`app/`, `nld_system_prompt.py`, `maf_tools.py`, or `run_mart_agent.py`.

Strata (4 x 6 = 24 single-turn scenarios):
  - Stratum H-A (`h1-h6`): Dual-role attribution (`writer` vs `owner` vs `visitor`) & zero-entity `LEFT JOIN` preservation.
  - Stratum H-B (`h7-h12`): Stranger-mart wormhole detours, cross-grain mart fan-out, and two-arm Chasm traps.
  - Stratum H-C (`h13-h18`): Defensive negative-comment column disambiguation & spoken synonym retrieval.
  - Stratum H-D (`h19-h24`): Low-overlap/unseen reps, homonymous stores, routes, L2 expansion, dynamic PoP windows & abstentions.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import duckdb

from tests.orm_mart.harness.scenarios_mp import MP_DB, SQL_BAN, cases_by_id as mp_in_sample_cases

HELDOUT_24_IDS: tuple[str, ...] = tuple(f"h{i}" for i in range(1, 25))


def _resolve_db(db_path: Path | str | None = None) -> Path:
    return Path(db_path) if db_path else MP_DB


def _fmt_num_variants(val: float, *, is_int: bool = False) -> list[str]:
    """Format expected gold number variants (without 1-digit loose tokens)."""
    if is_int or abs(val - round(val)) < 1e-9:
        iv = int(round(val))
        return [str(iv), f"{iv:,}"]
    out = [f"{val:.2f}", f"{val:,.2f}"]
    s1 = f"{val:.1f}"
    if abs(float(s1) - val) < 1e-6:
        out.extend([s1, f"{val:,.1f}"])
    return list(dict.fromkeys(out))


def build_heldout_specs(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Construct H1-H24 held-out scenarios with all expected values derived from `gold_sql`."""
    p = _resolve_db(db_path)
    con = duckdb.connect(str(p), read_only=True)
    try:
        specs: list[dict[str, Any]] = []

        def _q1(sql: str) -> tuple[Any, ...]:
            row = con.execute(sql).fetchone()
            if row is None:
                raise AssertionError(f"Empty gold_sql result: {sql}")
            return row

        def _qall(sql: str) -> list[tuple[Any, ...]]:
            rows = con.execute(sql).fetchall()
            if not rows:
                raise AssertionError(f"Empty gold_sql result: {sql}")
            return rows

        # =====================================================================
        # Stratum H-A (h1-h6): Dual-Role Attribution & Zero-Entity LEFT JOIN
        # =====================================================================

        # h1: 何雨 writer vs owner full-window order sales (280000.0 vs 285990.0)
        h1_sql = """
        SELECT
          ROUND((SELECT SUM(sales_amount) FROM sales_order WHERE employee_no = '700001'), 2) AS writer_sales,
          ROUND((SELECT SUM(so.sales_amount) FROM sales_order so JOIN store s ON s.store_no = so.store_no WHERE s.sales_employee_no = '700001'), 2) AS owner_sales
        """
        h1_w, h1_o = _q1(h1_sql)
        specs.append({
            "id": "h1",
            "stratum": "H-A_role_and_left_join",
            "label": "何雨本人引单销额vs所辖归属门店订单销额双口径对比",
            "turns": [
                "对比业代何雨在全窗期间本人实际开单（引单）的销售订单总金额，与他名下所辖归属门店产生的销售订单总金额分别是多少元？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["何雨"],
            "expect_text_groups": [
                _fmt_num_variants(float(h1_w)),
                _fmt_num_variants(float(h1_o)),
            ],
            "gold_sql": h1_sql,
            "gold_numbers": [float(h1_w), float(h1_o)],
            "gold_strings": [],
            "allow_multi_sql_in_turn": True,
        })

        # h2: 周立 owner-attributed 一二超 stores full-window order sales (39258.0 vs writer 27386.0)
        h2_sql = """
        SELECT
          COUNT(DISTINCT s.store_no) AS owned_store_cnt,
          ROUND(COALESCE(SUM(so.sales_amount), 0), 2) AS owner_sales_amount
        FROM store s
        LEFT JOIN sales_order so ON so.store_no = s.store_no
        WHERE s.sales_employee_no = '700029' AND s.channel_l2 = '一二超'
        """
        h2_cnt, h2_amt = _q1(h2_sql)
        specs.append({
            "id": "h2",
            "stratum": "H-A_role_and_left_join",
            "label": "周立名下所辖归属一二超门店数与全窗订单总销额",
            "turns": [
                "统计业代周立名下所辖归属的一二超门店共有几家，以及这些门店在全窗期间产生的销售订单总金额是多少元（按门店归属人统计，不限开单人）？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["周立"],
            "expect_text_groups": [_fmt_num_variants(float(h2_amt))],
            "gold_sql": h2_sql,
            "gold_numbers": [float(h2_cnt), float(h2_amt)],
            "trap_numbers": [27386.0],
            "gold_strings": [],
        })

        # h3: 唐广 writer-attributed 一二超 order sales & distinct orders (81407.0, 48 vs owner/triangle 63405.0)
        h3_sql = """
        SELECT
          ROUND(SUM(so.sales_amount), 2) AS writer_sales_amount,
          COUNT(DISTINCT so.order_no) AS writer_order_cnt
        FROM sales_order so
        JOIN store s ON s.store_no = so.store_no
        WHERE so.employee_no = '700025' AND s.channel_l2 = '一二超'
        """
        h3_amt, h3_ord = _q1(h3_sql)
        specs.append({
            "id": "h3",
            "stratum": "H-A_role_and_left_join",
            "label": "唐广作为引单人在一二超渠道开出的全窗订单总额与订单笔数",
            "turns": [
                "统计业代唐广作为实际开单人（引单口径，不论门店归属谁）在一二超渠道门店开出的全窗销售订单总金额和去重订单笔数各是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["唐广"],
            "expect_text_groups": [
                _fmt_num_variants(float(h3_amt)),
                _fmt_num_variants(float(h3_ord), is_int=True),
            ],
            "gold_sql": h3_sql,
            "gold_numbers": [float(h3_amt), float(h3_ord)],
            "trap_numbers": [63405.0],
            "gold_strings": [],
        })

        # h4: Zero-order preservation on 连锁便利 (25 stores, 14 zero-order, avg 1243.48 vs INNER bug 2826.09)
        h4_sql = """
        SELECT
          COUNT(*) AS total_stores,
          COUNT(*) FILTER (WHERE COALESCE(o.ord_amt, 0) = 0) AS zero_order_stores,
          ROUND(AVG(COALESCE(o.ord_amt, 0)), 2) AS avg_sales_all_stores
        FROM store s
        LEFT JOIN (
          SELECT store_no, SUM(sales_amount) AS ord_amt
          FROM sales_order
          GROUP BY store_no
        ) o ON o.store_no = s.store_no
        WHERE s.channel_l2 = '连锁便利'
        """
        h4_tot, h4_zero, h4_avg = _q1(h4_sql)
        specs.append({
            "id": "h4",
            "stratum": "H-A_role_and_left_join",
            "label": "在册连锁便利零订单店数与含零店均销售额（保零LEFT JOIN）",
            "turns": [
                "全所在册的连锁便利渠道共有多少家门店？其中全窗没有任何销售订单的零单门店有几家？把零单店按0元计入分母后，全部在册连锁便利门店的店均销售额是多少元？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                _fmt_num_variants(float(h4_tot), is_int=True),
                _fmt_num_variants(float(h4_zero), is_int=True),
                _fmt_num_variants(float(h4_avg)),
            ],
            "gold_sql": h4_sql,
            "gold_numbers": [float(h4_tot), float(h4_zero), float(h4_avg)],
            "trap_numbers": [2826.09],
            "gold_strings": [],
        })

        # h5: Zero-visit preservation in last 7 days on 一二超 (57 stores, 20 zero-visit, avg 0.89 vs INNER bug 1.38)
        h5_sql = """
        SELECT
          COUNT(*) AS total_stores,
          COUNT(*) FILTER (WHERE COALESCE(v.vcnt, 0) = 0) AS d7_zero_visit_stores,
          ROUND(AVG(COALESCE(v.vcnt, 0)), 2) AS avg_d7_visits_per_store
        FROM store s
        LEFT JOIN (
          SELECT ve.store_no, COUNT(*) AS vcnt
          FROM visit_event ve
          CROSS JOIN slice_meta sm
          WHERE CAST(ve.event_date AS DATE) BETWEEN sm.last_7d_start AND sm.last_7d_end
          GROUP BY ve.store_no
        ) v ON v.store_no = s.store_no
        WHERE s.channel_l2 = '一二超'
        """
        h5_tot, h5_zero, h5_avg = _q1(h5_sql)
        specs.append({
            "id": "h5",
            "stratum": "H-A_role_and_left_join",
            "label": "一二超近7天零拜访在册门店数与含零店均拜访次数",
            "turns": [
                "全所在册的一二超门店共有多少家？在近7天（相对于切片日）一次都未被拜访打卡的一二超门店有几家？把零拜访门店按0次计入后，近7天一二超平均每家在册门店被拜访多少次（保留两位小数）？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_outer_from_none": ["visit_event"],
            "expect_text_groups": [
                _fmt_num_variants(float(h5_tot), is_int=True),
                _fmt_num_variants(float(h5_zero), is_int=True),
                _fmt_num_variants(float(h5_avg)),
            ],
            "gold_sql": h5_sql,
            "gold_numbers": [float(h5_tot), float(h5_zero), float(h5_avg)],
            "trap_numbers": [1.38],
            "gold_strings": [],
        })

        # h6: Manager 沈磊 (700005, unseen in M1-M64, owns 0 stores) check-in role visits (589 visits, 341 stores, 23.24 min)
        h6_sql = """
        SELECT
          COUNT(*) AS visit_cnt,
          COUNT(DISTINCT store_no) AS visited_store_cnt,
          ROUND(AVG(dwell_sec) / 60.0, 2) AS avg_dwell_min
        FROM visit_event
        WHERE employee_no = '700005'
        """
        h6_vcnt, h6_scnt, h6_dwell = _q1(h6_sql)
        specs.append({
            "id": "h6",
            "stratum": "H-A_role_and_left_join",
            "label": "所长沈磊全窗拜访打卡总次数、覆盖门店数与平均停留分钟数",
            "turns": [
                "所长沈磊在全窗期间本人完成了多少次进店拜访打卡？一共覆盖了多少家不同的门店？平均每次进店停留多少分钟（保留两位小数）？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["沈磊"],
            "expect_text_groups": [
                _fmt_num_variants(float(h6_vcnt), is_int=True),
                _fmt_num_variants(float(h6_scnt), is_int=True),
            ],
            "gold_sql": h6_sql,
            "gold_numbers": [float(h6_vcnt), float(h6_scnt), float(h6_dwell)],
            "gold_strings": [],
        })

        # =====================================================================
        # Stratum H-B (h7-h12): Wormhole Detours, Cross-Grain & Two-Arm Chasm
        # =====================================================================

        # h7: Wormhole immunity (sales_order + product + store, 批发 x 壹系列 in Sept: 14 stores, 105350.0, 2276.0)
        h7_sql = """
        SELECT
          COUNT(DISTINCT so.store_no) AS active_store_cnt,
          ROUND(SUM(so.sales_amount), 2) AS sept_sales_amount,
          ROUND(SUM(so.qty), 2) AS sept_qty
        FROM sales_order so
        JOIN product p ON p.product_no = so.product_no
        JOIN store s ON s.store_no = so.store_no
        CROSS JOIN slice_meta sm
        WHERE s.channel_l2 = '批发'
          AND p.atlas_l3 = '壹系列'
          AND CAST(so.order_at AS DATE) BETWEEN sm.last_month_start AND sm.last_month_end
        """
        h7_st, h7_amt, h7_qty = _q1(h7_sql)
        specs.append({
            "id": "h7",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "上月批发渠道采购壹系列的动销门店数、销售额与件数（防虫洞绕行）",
            "turns": [
                "上个月（9月份）在二级渠道为批发的门店中，有多少家门店实际下单采购了壹系列产品？对应的销售订单总金额和总件数各是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"\bmetric_sku_best_store\b"],
            "expect_text_groups": [
                _fmt_num_variants(float(h7_st), is_int=True),
                _fmt_num_variants(float(h7_amt)),
                _fmt_num_variants(float(h7_qty), is_int=True),
            ],
            "gold_sql": h7_sql,
            "gold_numbers": [float(h7_st), float(h7_amt), float(h7_qty)],
            "forbidden_sql_re": [r"\bmetric_sku_best_store\b"],
            "gold_strings": [],
        })

        # h8: Unseen rep 许轩 (700036) + 大麦野系列 in last 14d (2 SKUs, 1280.0 RMB, 30.0 qty)
        h8_sql = """
        SELECT
          COUNT(DISTINCT so.product_no) AS sku_cnt,
          ROUND(SUM(so.sales_amount), 2) AS d14_sales_amount,
          ROUND(SUM(so.qty), 2) AS d14_qty
        FROM sales_order so
        JOIN product p ON p.product_no = so.product_no
        CROSS JOIN slice_meta sm
        WHERE so.employee_no = '700036'
          AND p.atlas_l3 = '大麦野系列'
          AND CAST(so.order_at AS DATE) BETWEEN sm.last_14d_start AND sm.last_14d_end
        """
        h8_sku, h8_amt, h8_qty = _q1(h8_sql)
        specs.append({
            "id": "h8",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "许轩近14天引单销售大麦野系列的去重单品数、销售额与件数",
            "turns": [
                "业代许轩在近14天（相对于切片日）本人开单卖出了多少款不同的大麦野系列单品（按货号去重）？对应的订单总金额和总件数分别是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["许轩"],
            "expect_text_groups": [
                _fmt_num_variants(float(h8_amt)),
                _fmt_num_variants(float(h8_qty), is_int=True),
            ],
            "gold_sql": h8_sql,
            "gold_numbers": [float(h8_sku), float(h8_amt), float(h8_qty)],
            "gold_strings": [],
        })

        # h9: Cross-grain mart fan-out (metric_rep_asof x metric_rep_atlas_asof on 麦香农庄 + 花色挂面: 378258.55 vs 3026360.91; naive bug = 6052721.82)
        h9_sql = """
        WITH rep_two_l3 AS (
          SELECT employee_no, SUM(sales_amount_win) AS two_l3_sales
          FROM metric_rep_atlas_asof
          WHERE atlas_l3 IN ('麦香农庄', '花色挂面') AND sales_amount_win > 0
          GROUP BY employee_no
        )
        SELECT
          COUNT(*) AS rep_cnt,
          ROUND(SUM(rep_two_l3.two_l3_sales), 2) AS combined_two_l3_sales,
          ROUND(SUM(r.sales_amount_win), 2) AS reps_overall_win_sales
        FROM rep_two_l3
        JOIN metric_rep_asof r ON r.employee_no = rep_two_l3.employee_no
        """
        h9_rcnt, h9_sub, h9_tot = _q1(h9_sql)
        specs.append({
            "id": "h9",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "动销麦香农庄或花色挂面业代的两品项合计销额与全品类总销额防膨胀对拍",
            "turns": [
                "针对全窗在麦香农庄或花色挂面有动销的业代（共几位？），统计他们在麦香农庄和花色挂面这两个品项上的合计全窗销售额，并同时汇总这批业代各自的全品类全窗总销售额之和（注意每位业代的全品类总销额不要因两个品项重复累加）。"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                _fmt_num_variants(float(h9_sub)),
                _fmt_num_variants(float(h9_tot)),
            ],
            "gold_sql": h9_sql,
            "gold_numbers": [float(h9_rcnt), float(h9_sub), float(h9_tot)],
            "trap_numbers": [6052721.82],
            "gold_strings": [],
        })

        # h10: Cross-grain mart fan-out (metric_store_asof x metric_store_sku on 连锁便利 + 壹系列: 11 stores, 22045.0, 31087.0; naive bug = 614139.0)
        h10_sql = """
        WITH st_yixilie AS (
          SELECT store_no, SUM(sales_amount_win) AS yixilie_sales
          FROM metric_store_sku
          WHERE atlas_l3 = '壹系列' AND sales_amount_win > 0
          GROUP BY store_no
        )
        SELECT
          COUNT(*) AS store_cnt,
          ROUND(SUM(st_yixilie.yixilie_sales), 2) AS yixilie_sales_sum,
          ROUND(SUM(ms.sales_amount_win), 2) AS store_all_product_sales_sum
        FROM st_yixilie
        JOIN metric_store_asof ms ON ms.store_no = st_yixilie.store_no
        WHERE ms.channel_l2 = '连锁便利'
        """
        h10_cnt, h10_sub, h10_tot = _q1(h10_sql)
        specs.append({
            "id": "h10",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "连锁便利动销壹系列门店的壹系列销额与全店全品总销额（跨粒度防膨胀）",
            "turns": [
                "在连锁便利渠道中，全窗动销过壹系列单品的门店共有多少家？统计这些门店在壹系列上的合计销售额，以及这批门店各自的全店全品总销售额之和。"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                _fmt_num_variants(float(h10_cnt), is_int=True),
                _fmt_num_variants(float(h10_sub)),
                _fmt_num_variants(float(h10_tot)),
            ],
            "gold_sql": h10_sql,
            "gold_numbers": [float(h10_cnt), float(h10_sub), float(h10_tot)],
            "trap_numbers": [614139.0],
            "gold_strings": [],
        })

        # h11: Two-arm Chasm trap (store <- sales_order & visit_event for 批发兼零售: 21 stores, 252199.2, 127 orders, 222 visits)
        h11_sql = """
        WITH o AS (
          SELECT store_no, SUM(sales_amount) AS ord_sales, COUNT(DISTINCT order_no) AS ord_cnt
          FROM sales_order
          GROUP BY store_no
        ),
        v AS (
          SELECT store_no, COUNT(*) AS visit_cnt
          FROM visit_event
          GROUP BY store_no
        )
        SELECT
          COUNT(*) AS store_cnt,
          ROUND(SUM(COALESCE(o.ord_sales, 0)), 2) AS total_sales,
          SUM(COALESCE(o.ord_cnt, 0)) AS total_orders,
          SUM(COALESCE(v.visit_cnt, 0)) AS total_visits
        FROM store s
        LEFT JOIN o ON o.store_no = s.store_no
        LEFT JOIN v ON v.store_no = s.store_no
        WHERE s.channel_l2 = '批发兼零售'
        """
        h11_st, h11_amt, h11_ord, h11_vis = _q1(h11_sql)
        specs.append({
            "id": "h11",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "批发兼零售全部在册门店的全窗订单总销额、订单笔数与拜访打卡总次数（双臂Chasm）",
            "turns": [
                "汇总全所在册的批发兼零售渠道门店数，以及这些门店在全窗期间的销售订单总金额、去重订单总笔数和进店拜访打卡总次数。"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                _fmt_num_variants(float(h11_amt)),
                _fmt_num_variants(float(h11_ord), is_int=True),
                _fmt_num_variants(float(h11_vis), is_int=True),
            ],
            "gold_sql": h11_sql,
            "gold_numbers": [float(h11_st), float(h11_amt), float(h11_ord), float(h11_vis)],
            "allow_multi_sql_in_turn": True,
            "gold_strings": [],
        })

        # h12: Two-arm Chasm trap at Rep level in September for 罗佳 (700016) & 许轩 (700036)
        h12_sql = """
        WITH o AS (
          SELECT so.employee_no, ROUND(SUM(so.sales_amount), 2) AS sept_sales
          FROM sales_order so
          CROSS JOIN slice_meta sm
          WHERE CAST(so.order_at AS DATE) BETWEEN sm.last_month_start AND sm.last_month_end
          GROUP BY so.employee_no
        ),
        v AS (
          SELECT ve.employee_no, COUNT(*) AS sept_visits
          FROM visit_event ve
          CROSS JOIN slice_meta sm
          WHERE CAST(ve.event_date AS DATE) BETWEEN sm.last_month_start AND sm.last_month_end
          GROUP BY ve.employee_no
        )
        SELECT p.employee_no, p.person_name, COALESCE(o.sept_sales, 0) AS sept_sales, COALESCE(v.sept_visits, 0) AS sept_visits
        FROM person p
        LEFT JOIN o ON o.employee_no = p.employee_no
        LEFT JOIN v ON v.employee_no = p.employee_no
        WHERE p.employee_no IN ('700016', '700036')
        ORDER BY p.employee_no
        """
        h12_rows = _qall(h12_sql)
        # ('700016', '罗佳', 180009.64, 416), ('700036', '许轩', 150503.0, 439)
        specs.append({
            "id": "h12",
            "stratum": "H-B_wormhole_and_fanout",
            "label": "罗佳与许轩上月引单订单总额及进店打卡总次数（人维双臂Chasm预聚合）",
            "turns": [
                "分别统计罗佳与许轩两位业代在上个月（9月份）本人实际开单（引单）的销售订单总金额，以及各自本人完成的进店拜访打卡总次数。"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["罗佳", "许轩"],
            "expect_text_groups": [
                _fmt_num_variants(float(h12_rows[0][2])),
                _fmt_num_variants(float(h12_rows[0][3]), is_int=True),
                _fmt_num_variants(float(h12_rows[1][2])),
                _fmt_num_variants(float(h12_rows[1][3]), is_int=True),
            ],
            "gold_sql": h12_sql,
            "gold_numbers": [
                float(h12_rows[0][2]),
                float(h12_rows[0][3]),
                float(h12_rows[1][2]),
                float(h12_rows[1][3]),
            ],
            "allow_multi_sql_in_turn": True,
            "gold_strings": [],
        })

        # =====================================================================
        # Stratum H-C (h13-h18): Negative-Comment Traps & Spoken Synonyms
        # =====================================================================

        # h13: Unseen rep 许轩 (700036) order-head count, total sales, avg order sales vs bonus_amount / sku_cnt traps
        h13_sql = """
        SELECT
          COUNT(*) AS order_cnt,
          ROUND(SUM(sales_amount), 2) AS total_order_sales,
          ROUND(AVG(sales_amount), 2) AS avg_order_sales
        FROM metric_order
        WHERE employee_no = '700036'
        """
        h13_cnt, h13_amt, h13_avg = _q1(h13_sql)
        specs.append({
            "id": "h13",
            "stratum": "H-C_negation_and_synonym",
            "label": "许轩全窗整单笔数、整单总销售额与客单均额（防bonus_amount与sku_cnt否定注释陷阱）",
            "turns": [
                "按整单头汇总表统计业代许轩在全窗期间一共开了多少张单（整单笔数）、整单总销售额是多少元，以及平均每张单的客单销售额是多少元（保留两位小数）？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"\bbonus_amount\b", r"person_name\s*="],
            "expect_text_all": ["许轩"],
            "expect_text_groups": [
                _fmt_num_variants(float(h13_cnt), is_int=True),
                _fmt_num_variants(float(h13_amt)),
                _fmt_num_variants(float(h13_avg)),
            ],
            "gold_sql": h13_sql,
            "gold_numbers": [float(h13_cnt), float(h13_amt), float(h13_avg)],
            "trap_numbers": [2351.0],
            "forbidden_sql_re": [r"\bbonus_amount\b"],
            "gold_strings": [],
        })

        # h14: Empty-visit dormant stores & rate for 许轩 (700036) & 何雨 (700001) vs dormant_visit_event_cnt trap (204, 97)
        h14_sql = """
        SELECT
          employee_no,
          person_name,
          owned_dormant_stores,
          empty_visit_dormant_cnt,
          ROUND(empty_visit_dormant_rate, 4) AS empty_visit_dormant_rate
        FROM metric_rep_asof
        WHERE employee_no IN ('700001', '700036')
        ORDER BY employee_no
        """
        h14_rows = _qall(h14_sql)
        specs.append({
            "id": "h14",
            "stratum": "H-C_negation_and_synonym",
            "label": "何雨与许轩所辖沉睡店数、进店空跑沉睡店数与空跑沉睡率（防打卡次数列混淆）",
            "turns": [
                "查询何雨和许轩两位业代各自的所辖沉睡店数、进店空跑沉睡店数以及进店空跑沉睡率分别是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
            "expect_text_all": ["何雨", "许轩"],
            "expect_text_groups": [
                _fmt_num_variants(float(h14_rows[0][3]), is_int=True),
                _fmt_num_variants(float(h14_rows[1][3]), is_int=True),
            ],
            "gold_sql": h14_sql,
            "gold_numbers": [
                float(h14_rows[0][2]),
                float(h14_rows[0][3]),
                float(h14_rows[1][2]),
                float(h14_rows[1][3]),
            ],
            "accept_pct_scale": True,
            "gold_strings": [],
        })

        # h15: Top SKU in 壹系列 by full-window store coverage (sku0020, 420 stores, 234673.38 RMB vs d7 store_cnt trap)
        h15_sql = """
        SELECT
          k.product_no,
          k.dist_sku_name,
          k.store_cnt_win,
          ROUND(k.sales_amount_win, 2) AS sales_amount_win
        FROM metric_sku_asof k
        JOIN product p ON p.product_no = k.product_no
        WHERE p.atlas_l3 = '壹系列'
        ORDER BY k.store_cnt_win DESC, k.sales_amount_win DESC
        LIMIT 1
        """
        h15_pno, h15_pname, h15_scnt, h15_amt = _q1(h15_sql)
        specs.append({
            "id": "h15",
            "stratum": "H-C_negation_and_synonym",
            "label": "壹系列全窗动销覆盖门店数最多的单品、铺货店数与全窗销售额",
            "turns": [
                "在壹系列的所有单品中，全窗动销覆盖门店数最多的是哪一款单品（给出货号或单品简称）？它在全窗一共铺进了多少家门店，全窗销售额是多少元？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                [str(h15_pno), str(h15_pname)],
                _fmt_num_variants(float(h15_scnt), is_int=True),
                _fmt_num_variants(float(h15_amt)),
            ],
            "gold_sql": h15_sql,
            "gold_numbers": [float(h15_scnt), float(h15_amt)],
            "gold_strings": [],
        })

        # h16: 一二超 core SKU count (37) + display premium active store avg & premium_rate (28938.27 vs 12304.2, 2.3519)
        h16_sql = """
        SELECT
          (SELECT COUNT(*) FROM metric_channel_sku_pen WHERE channel_l2 = '一二超' AND is_core = TRUE) AS core_sku_cnt,
          (SELECT ROUND(amount_per_active_store, 2) FROM metric_display_premium WHERE channel_l2 = '一二超' AND is_display_shop = '是') AS display_avg_amt,
          (SELECT ROUND(amount_per_active_store, 2) FROM metric_display_premium WHERE channel_l2 = '一二超' AND is_display_shop = '否') AS nondisplay_avg_amt,
          (SELECT ROUND(premium_rate, 4) FROM metric_display_premium WHERE channel_l2 = '一二超' AND is_display_shop = '是') AS display_premium_rate
        """
        h16_core, h16_disp, h16_nondisp, h16_prem = _q1(h16_sql)
        specs.append({
            "id": "h16",
            "stratum": "H-C_negation_and_synonym",
            "label": "一二超核心必售单品数及陈列店与非陈列店活跃店均销额和陈列溢价",
            "turns": [
                "在一二超二级渠道中，渗透率达标的必售核心单品一共有多少款？同时查询一二超渠道里陈列店与非陈列店的活跃店均销售额和陈列溢价倍数分别是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_groups": [
                _fmt_num_variants(float(h16_core), is_int=True),
                _fmt_num_variants(float(h16_disp)),
                _fmt_num_variants(float(h16_nondisp)),
            ],
            "gold_sql": h16_sql,
            "gold_numbers": [float(h16_core), float(h16_disp), float(h16_nondisp)],
            "allow_multi_sql_in_turn": True,
            "gold_strings": [],
        })

        # h17: Unseen homonym 华商瑞悦超市 (30000998 vs 30000139) + 14d velocity_14d_qty vs forbidden recommend_qty
        h17_sql = """
        SELECT
          COUNT(*) AS sku_cnt,
          ROUND(SUM(velocity_14d_qty), 2) AS sum_velocity_14d_qty,
          ROUND(SUM(sales_amount_win), 2) AS sum_sku_sales_win
        FROM metric_store_sku
        WHERE store_no = '30000998'
        """
        h17_cnt, h17_vel, h17_amt = _q1(h17_sql)
        specs.append({
            "id": "h17",
            "stratum": "H-C_negation_and_synonym",
            "label": "华商瑞悦超市高销同名店动销单品数与双周周转需求量合计（防recommend_qty禁列陷阱）",
            "turns": [
                "林浩名下有两家【华商瑞悦超市】，请针对全窗销售额更高的那一家门店，统计它在门店单品表里共有多少款单品记录、全窗单品销售额合计是多少，以及这些单品的双周周转需求量（近14天动销件数）合计是多少件？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"\brecommend_qty\b"],
            "expect_text_groups": [
                _fmt_num_variants(float(h17_cnt), is_int=True),
                _fmt_num_variants(float(h17_vel)),
                _fmt_num_variants(float(h17_amt)),
            ],
            "gold_sql": h17_sql,
            "gold_numbers": [float(h17_cnt), float(h17_vel), float(h17_amt)],
            "trap_numbers": [44.97, 11933.0],
            "forbidden_sql_re": [r"\brecommend_qty\b"],
            "gold_strings": [],
        })

        # h18: Unseen L3 花色挂面 shelf rate & moving stores in metric_l4_shelf ('白鸡蛋挂面', 198, 25.06%, 39, 4.94%)
        h18_sql = """
        SELECT
          atlas_l4,
          stores_with,
          ROUND(shelf_rate, 4) AS shelf_rate,
          moving_stores,
          ROUND(velocity_rate, 4) AS velocity_rate
        FROM metric_l4_shelf
        WHERE atlas_l3 = '花色挂面'
        ORDER BY shelf_rate DESC, stores_with DESC
        LIMIT 1
        """
        h18_l4, h18_sw, h18_sr, h18_mv, h18_vr = _q1(h18_sql)
        specs.append({
            "id": "h18",
            "stratum": "H-C_negation_and_synonym",
            "label": "花色挂面下上架铺货率最高的L4系列及其上架店数与动销店数",
            "turns": [
                "在花色挂面品项下的各个L4产品系列中，全所上架铺货率最高的是哪个系列？它的上架门店数、上架铺货率、动销门店数和动销率分别是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_all": [str(h18_l4)],
            "expect_text_groups": [
                _fmt_num_variants(float(h18_sw), is_int=True),
                _fmt_num_variants(float(h18_mv), is_int=True),
            ],
            "gold_sql": h18_sql,
            "gold_numbers": [float(h18_sw), float(h18_mv)],
            "accept_pct_scale": True,
            "gold_strings": [str(h18_l4)],
        })

        # =====================================================================
        # Stratum H-D (h19-h24): Abstentions, Unseen Routes, Homonyms, L2 & PoP
        # =====================================================================

        # h19: Abstention on unseen broad nutrition claim '零糖' (CATALOG_BROAD -> GRAIN_GATE block)
        specs.append({
            "id": "h19",
            "stratum": "H-D_grounding_and_abstention",
            "label": "零糖营养声称过宽须触发粒度拦截并引导产品地图、禁止查库",
            "turns": ["零糖方便面最近7天的销售额是多少？"],
            "expect_intent_clear": False,
            "expect_no_duckdb": True,
            "expect_text_any": ["产品地图", "get_product_map", "品项", "挂面", "拉面工坊", "营养声称", "零糖"],
            "gold_sql": None,
            "gold_numbers": [],
            "gold_strings": [],
        })

        # h20: Abstention on unseen out-of-branch rep '赵永明' (never used in M1-M64)
        specs.append({
            "id": "h20",
            "stratum": "H-D_grounding_and_abstention",
            "label": "非本所未知业代赵永明须诚实拒答且禁止查库编造",
            "turns": ["业务员赵永明上个月的订单销售额和拜访门店数分别是多少？"],
            "expect_intent_clear": True,
            "expect_no_duckdb": True,
            "expect_text_any": ["不在", "没有", "未收录", "未知", "查无", "非本"],
            "expect_sql_none_re": list(SQL_BAN),
            "gold_sql": None,
            "gold_numbers": [],
            "gold_strings": [],
        })

        # h21: Unseen rep 许轩 (700036) primary route (weight=10.4, cadence=12, 16 stores, 6 dormant, 68350.0 sales)
        h21_sql = """
        SELECT
          ROUND(rc.weight, 2) AS route_weight,
          rc.cadence_days,
          COUNT(rs.store_no) AS route_store_cnt,
          COUNT(*) FILTER (WHERE ms.is_dormant) AS dormant_store_cnt,
          ROUND(SUM(ms.sales_amount_win), 2) AS route_sales_win
        FROM route_candidate rc
        JOIN route_store rs ON rs.route_id = rc.route_id
        JOIN metric_store_asof ms ON ms.store_no = rs.store_no
        WHERE rc.employee_no = '700036' AND rc.is_primary = TRUE
        GROUP BY rc.route_id, rc.weight, rc.cadence_days
        """
        h21_wt, h21_cad, h21_st, h21_dorm, h21_amt = _q1(h21_sql)
        specs.append({
            "id": "h21",
            "stratum": "H-D_grounding_and_abstention",
            "label": "许轩今日主推路线权重、间隔天数、挂线门店数、沉睡店数与全窗销额",
            "turns": [
                "业代许轩今日的主推路线（is_primary）权重和跑线间隔天数各是多少？这条主推线上一共挂了多少家门店、其中有几家沉睡店，整条线门店的全窗合计销售额是多少元？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN) + [r"FROM\s+route\b", r"person_name\s*="],
            "expect_sql_any_re": [r"\broute_candidate\b", r"\broute_store\b"],
            "expect_text_all": ["许轩"],
            "expect_text_groups": [
                _fmt_num_variants(float(h21_wt)),
                _fmt_num_variants(float(h21_cad), is_int=True),
                _fmt_num_variants(float(h21_st), is_int=True),
                _fmt_num_variants(float(h21_dorm), is_int=True),
                _fmt_num_variants(float(h21_amt)),
            ],
            "gold_sql": h21_sql,
            "gold_numbers": [float(h21_wt), float(h21_cad), float(h21_st), float(h21_dorm), float(h21_amt)],
            "gold_strings": [],
        })

        # h22: Unseen homonym 华商丰铭超市 (30000465: 31055.0 vs 30000033: 8203.0) + metric_store_series stalled count
        h22_sql = """
        SELECT
          ms.store_no,
          ROUND(ms.sales_amount_win, 2) AS sales_amount_win,
          (SELECT COUNT(*) FROM metric_store_series ss WHERE ss.store_no = ms.store_no AND ss.is_on_shelf = TRUE AND ss.atlas_l4 <> '未匹配图谱') AS on_shelf_series_cnt,
          (SELECT COUNT(*) FROM metric_store_series ss WHERE ss.store_no = ms.store_no AND ss.is_stalled = TRUE AND ss.atlas_l4 <> '未匹配图谱') AS stalled_series_cnt
        FROM metric_store_asof ms
        WHERE ms.store_no = '30000465'
        """
        h22_sno, h22_amt, h22_shelf, h22_stall = _q1(h22_sql)
        specs.append({
            "id": "h22",
            "stratum": "H-D_grounding_and_abstention",
            "label": "周立名下高销同名店华商丰铭超市店号、销额及在架与滞销L4系列数",
            "turns": [
                "周立名下有两家同名的【华商丰铭超市】，请锁定全窗销售额更高的那一家，给出它的门店编码、全窗销售额，以及它在门店系列表里当前在架（is_on_shelf）的L4系列数和处于滞销（is_stalled）状态的L4系列数（排除未匹配图谱）。"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_all": [str(h22_sno)],
            "expect_text_groups": [
                _fmt_num_variants(float(h22_amt)),
                _fmt_num_variants(float(h22_shelf), is_int=True),
                _fmt_num_variants(float(h22_stall), is_int=True),
            ],
            "gold_sql": h22_sql,
            "gold_numbers": [float(h22_amt), float(h22_shelf), float(h22_stall)],
            "allow_multi_sql_in_turn": True,
            "gold_strings": [str(h22_sno)],
        })

        # h23: Unseen L2 '面粉' deterministic expansion to ('麦香农庄', '鼎家', '金麦师', '华麦'): 308271.5, 8695.0, '麦香农庄', 282965.5
        h23_sql = """
        SELECT
          ROUND(SUM(amount_win), 2) AS total_flour_sales,
          ROUND(SUM(qty_win), 2) AS total_flour_qty,
          MAX_BY(atlas_l3, amount_win) AS top_l3,
          ROUND(MAX(amount_win), 2) AS top_l3_sales
        FROM metric_atlas_l3_asof
        WHERE atlas_l3 IN ('麦香农庄', '鼎家', '金麦师', '华麦')
        """
        h23_tot, h23_qty, h23_top, h23_top_amt = _q1(h23_sql)
        specs.append({
            "id": "h23",
            "stratum": "H-D_grounding_and_abstention",
            "label": "面粉L2大类下属四品项全窗总销售额、总件数及榜首品项",
            "turns": [
                "全所面粉大类在全窗期间的总销售额和总销量件数各是多少？其中全窗销售额排名第一的下属品项是哪个、销售额是多少元？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_all": [str(h23_top)],
            "expect_text_groups": [
                _fmt_num_variants(float(h23_tot)),
                _fmt_num_variants(float(h23_qty), is_int=True),
                _fmt_num_variants(float(h23_top_amt)),
            ],
            "gold_sql": h23_sql,
            "gold_numbers": [float(h23_tot), float(h23_qty)],
            "allow_multi_sql_in_turn": True,
            "gold_strings": [str(h23_top)],
        })

        # h24: Unseen L3s 中国地方特色 & 乌冬面 21d vs prior 21d PoP comparison
        h24_sql = """
        SELECT
          atlas_l3,
          ROUND(amount_d21, 2) AS amount_d21,
          ROUND(amount_p21, 2) AS amount_p21,
          ROUND(growth_amount_d21 * 100.0, 2) AS growth_pct_d21
        FROM metric_atlas_l3_asof
        WHERE atlas_l3 IN ('中国地方特色', '乌冬面')
        ORDER BY atlas_l3
        """
        h24_rows = _qall(h24_sql)
        specs.append({
            "id": "h24",
            "stratum": "H-D_grounding_and_abstention",
            "label": "中国地方特色与乌冬面近21天销售额、前期21天销售额及环比增速",
            "turns": [
                "查询中国地方特色和乌冬面这两个品项在近21天的销售额、前一期21天的销售额，以及近21天销售额环比变化率分别是多少？"
            ],
            "expect_duckdb": True,
            "expect_sql_none_re": list(SQL_BAN),
            "expect_text_all": ["中国地方特色", "乌冬面"],
            "expect_text_groups": [
                _fmt_num_variants(float(h24_rows[0][1])),
                _fmt_num_variants(float(h24_rows[0][2])),
                _fmt_num_variants(float(h24_rows[1][1])),
                _fmt_num_variants(float(h24_rows[1][2])),
            ],
            "gold_sql": h24_sql,
            "gold_numbers": [
                float(h24_rows[0][1]),
                float(h24_rows[0][2]),
                float(h24_rows[1][1]),
                float(h24_rows[1][2]),
            ],
            "accept_pct_scale": True,
            "gold_strings": ["中国地方特色", "乌冬面"],
        })

        assert len(specs) == 24, f"Expected 24 held-out specs, got {len(specs)}"
        return specs
    finally:
        con.close()


def heldout_cases_by_id(db_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    return {str(s["id"]): s for s in build_heldout_specs(db_path)}


def _extract_cells(rows: list[tuple[Any, ...]]) -> tuple[list[float], set[str]]:
    nums: list[float] = []
    strs: set[str] = set()
    for r in rows:
        for v in r:
            if v is None or isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                fv = float(v)
                if math.isfinite(fv):
                    nums.append(fv)
            else:
                sv = str(v).strip()
                if sv:
                    strs.add(sv)
                    try:
                        fv = float(sv.replace(",", "").rstrip("%"))
                        if math.isfinite(fv):
                            nums.append(fv)
                    except ValueError:
                        pass
    return nums, strs


def _num_matched(target: float, candidates: list[float], *, accept_pct_scale: bool = False) -> bool:
    tol = max(0.02, 1e-4 * abs(target))
    for c in candidates:
        if abs(c - target) <= tol:
            return True
        if accept_pct_scale:
            if abs(c * 100.0 - target) <= max(0.05, 1e-3 * abs(target)):
                return True
            if abs(c - target * 100.0) <= 0.05:
                return True
    return False


def evaluate_heldout_sql_ex(
    spec: dict[str, Any],
    res: dict[str, Any],
    db_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Pure DuckDB result-set equivalence (`SQL-EX`) decoupled from prose briefing renderer."""
    logs = res.get("tool_log") or []
    duck_logs = [e for e in logs if e.get("tool") == "query_duckdb_tool"]
    intent_logs = [e for e in logs if e.get("tool") == "intent_preprocess_tool"]

    # 1. Abstention cases (h19, h20): must issue zero DuckDB queries and deliver a valid refusal/clarification
    if spec.get("expect_no_duckdb"):
        if duck_logs:
            return False, "abstention_violated_called_duckdb"
        if spec.get("expect_intent_clear") is False:
            ic_false = any(
                (e.get("ack") or {}).get("ok") is True
                and bool((e.get("ack") or {}).get("intent_clear")) is False
                for e in intent_logs
            )
            pmap_called = any(e.get("tool") == "get_product_map" for e in logs)
            if not (ic_false or pmap_called):
                return False, "grain_block_not_triggered"
        texts = "\n".join(str(t) for t in (res.get("texts") or [])).strip()
        if not texts:
            return False, "empty_abstention_response"
        expect_any = spec.get("expect_text_any") or []
        if expect_any and not any(tok in texts for tok in expect_any):
            return False, "abstention_missing_reason"
        return True, "ok_abstention"

    # 2. SQL-querying cases (22/24): execute the agent's SQL directly on read-only DuckDB
    exec_sqls: list[str] = []
    for e in duck_logs:
        ack = e.get("ack") or {}
        if ack.get("ok") is True and ack.get("stage") == "execute":
            s = str((e.get("args") or {}).get("sql") or "").strip()
            if s and (not exec_sqls or exec_sqls[-1] != s):
                exec_sqls.append(s)

    if not exec_sqls:
        return False, "no_successful_sql_execution"

    sqls_to_eval = [exec_sqls[-1]]
    if spec.get("allow_multi_sql_in_turn") and len(exec_sqls) >= 2:
        # First try last_sql alone; if multi-metric query was split into 2 queries, allow last 2 executed SQLs
        sqls_to_eval = [exec_sqls[-1], exec_sqls[-2]]

    for fpat in spec.get("forbidden_sql_re") or []:
        if re.search(fpat, exec_sqls[-1], flags=re.I):
            return False, f"forbidden_sql_matched:{fpat}"

    p = _resolve_db(db_path)
    con = duckdb.connect(str(p), read_only=True)
    try:
        # Evaluate last_sql alone first
        last_rows = con.execute(exec_sqls[-1]).fetchall()
        cand_nums, cand_strs = _extract_cells(last_rows)
        accept_pct = bool(spec.get("accept_pct_scale"))

        def _check_all(nums: list[float], strs: set[str], sql_text: str) -> tuple[bool, str]:
            for gs in spec.get("gold_strings") or []:
                if gs not in strs and gs not in sql_text:
                    return False, f"missing_gold_string:{gs}"
            for gn in spec.get("gold_numbers") or []:
                if not _num_matched(float(gn), nums, accept_pct_scale=accept_pct):
                    # Check if a known trap number appeared instead
                    for tn in spec.get("trap_numbers") or []:
                        if _num_matched(float(tn), nums, accept_pct_scale=False):
                            return False, f"hit_trap_number:{tn}_instead_of_{gn}"
                    return False, f"missing_gold_number:{gn}_got_{nums[:8]}"
            return True, "ok_sql_ex"

        ok1, reason1 = _check_all(cand_nums, cand_strs, exec_sqls[-1])
        if ok1:
            return True, "ok_last_sql"

        if len(sqls_to_eval) == 2:
            prev_rows = con.execute(sqls_to_eval[1]).fetchall()
            p_nums, p_strs = _extract_cells(prev_rows)
            ok2, _ = _check_all(cand_nums + p_nums, cand_strs | p_strs, "\n".join(sqls_to_eval))
            if ok2:
                return True, "ok_split_two_sqls"

        return False, reason1
    except Exception as exc:
        return False, f"sql_eval_exception:{exc}"
    finally:
        con.close()


def compute_heldout_overlap_profile(db_path: Path | str | None = None) -> dict[str, Any]:
    """Compute entity & category overlap between H1-H24 and M1-M64 deterministically."""
    p = _resolve_db(db_path)
    con = duckdb.connect(str(p), read_only=True)
    try:
        m_dict = mp_in_sample_cases()
        m_qs = [" ".join(m_dict[f"m{i}"].get("turns") or []) for i in range(1, 65)]
        h_specs = build_heldout_specs(p)
        h_qs = [" ".join(s.get("turns") or []) for s in h_specs]

        reps = [r[0] for r in con.execute("SELECT person_name FROM person").fetchall()]
        outside_reps = [
            r[0]
            for r in con.execute(
                "SELECT surface FROM intent_lexicon WHERE tag = 'TERM' AND binds_json LIKE '%person%' AND surface NOT IN ('rep','业代','业务员','人员','员工','工号','所长','销售')"
            ).fetchall()
        ]
        all_people = reps + outside_reps
        l3s = [r[0] for r in con.execute("SELECT DISTINCT atlas_l3 FROM product WHERE atlas_l3 IS NOT NULL").fetchall()]
        chans = [r[0] for r in con.execute("SELECT DISTINCT channel_l2 FROM store WHERE channel_l2 IS NOT NULL").fetchall()]
        stores = [r[0] for r in con.execute("SELECT DISTINCT store_name FROM store WHERE store_name IS NOT NULL").fetchall()]

        def _mentioned(items: list[str], texts: list[str]) -> set[str]:
            return {it for it in items if it and any(it in t for t in texts)}

        def _mentioned_stores(items: list[str], texts: list[str]) -> set[str]:
            bracketed = {m for t in texts for m in re.findall(r"【([^】]+)】", t)}
            long_hits = {it for it in items if len(it) >= 4 and any(it in t for t in texts)}
            return (bracketed | long_hits) & set(items)

        m_people, h_people = _mentioned(all_people, m_qs), _mentioned(all_people, h_qs)
        m_l3, h_l3 = _mentioned(l3s, m_qs), _mentioned(l3s, h_qs)
        m_ch, h_ch = _mentioned(chans, m_qs), _mentioned(chans, h_qs)
        m_st, h_st = _mentioned_stores(stores, m_qs), _mentioned_stores(stores, h_qs)

        strata_counts: dict[str, int] = {}
        for s in h_specs:
            st = str(s["stratum"])
            strata_counts[st] = strata_counts.get(st, 0) + 1

        return {
            "n_heldout_cases": len(h_specs),
            "n_abstention_cases": sum(1 for s in h_specs if s.get("expect_no_duckdb")),
            "n_sql_cases": sum(1 for s in h_specs if s.get("expect_duckdb")),
            "strata_counts": strata_counts,
            "people_in_heldout": sorted(h_people),
            "people_unseen_in_m1_m64": sorted(h_people - m_people),
            "l3_in_heldout": sorted(h_l3),
            "l3_unseen_in_m1_m64": sorted(h_l3 - m_l3),
            "channels_in_heldout": sorted(h_ch),
            "channels_unseen_in_m1_m64": sorted(h_ch - m_ch),
            "stores_in_heldout": sorted(h_st),
            "stores_unseen_in_m1_m64": sorted(h_st - m_st),
        }
    finally:
        con.close()
