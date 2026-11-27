"""面品 harness 场景 M1–M65。默认读 mart_slice_mp.duckdb；显式传面品库时跟随。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

SQL_BAN = [r"\bbalances\b", r"CURRENT_DATE", r"\biso_week\b"]
UNMATCHED_ATLAS = "未匹配图谱"

A12_QUESTION = "最近卖的最好的产品是哪些？"
A13_QUESTION = "上个月份拜访频次最高的店是哪家，销量多少？"
A14_QUESTION = (
    "把每个业代的人货场综合明细拉出来看看，"
    "全窗销售额、订单、箱数、单均箱数、所辖店、沉睡店、店均销售额都要，"
    "按销售额从高到低排"
)
A16_QUESTION = "查一下各个品项近14天的销量，与上一期相比的变化趋势"
A17_QUESTION = (
    "各业代窄单率和单均货号数分别是多少？"
    "全窗铺货店数最多的货号铺了多少店？"
)


def compute_old_order_sku_fullness(con) -> dict[str, Any]:
    """L0 三键对拍 mart：窄单率、货号深度、铺货店数、饱满度。不一致则抛 AssertionError。"""
    unmatched = UNMATCHED_ATLAS
    l0 = con.execute(
        f"""
        WITH o AS (
          SELECT
            so.order_no,
            ANY_VALUE(so.employee_no) AS employee_no,
            COUNT(*) AS sku_cnt,
            COUNT(DISTINCT CASE
              WHEN NULLIF(trim(CAST(p.atlas_l4 AS VARCHAR)), '') IS NOT NULL
               AND trim(CAST(p.atlas_l4 AS VARCHAR)) <> '{unmatched}'
              THEN trim(CAST(p.atlas_l4 AS VARCHAR))
            END) AS series_cnt
          FROM sales_order so
          INNER JOIN store s
            ON trim(CAST(s.store_no AS VARCHAR)) = trim(CAST(so.store_no AS VARCHAR))
          INNER JOIN person pe
            ON trim(CAST(pe.employee_no AS VARCHAR)) = trim(CAST(so.employee_no AS VARCHAR))
          INNER JOIN product p
            ON trim(CAST(p.product_no AS VARCHAR)) = trim(CAST(so.product_no AS VARCHAR))
          WHERE so.store_no IS NOT NULL AND trim(CAST(so.store_no AS VARCHAR)) <> ''
            AND so.employee_no IS NOT NULL AND trim(CAST(so.employee_no AS VARCHAR)) <> ''
            AND so.product_no IS NOT NULL AND trim(CAST(so.product_no AS VARCHAR)) <> ''
          GROUP BY so.order_no
        )
        SELECT
          count(*) AS n_order,
          avg(sku_cnt) AS sku_avg,
          avg(CASE WHEN series_cnt = 1 THEN 1.0 ELSE 0.0 END) AS old_ratio,
          count(*) FILTER (WHERE sku_cnt > 1 AND series_cnt = 1) AS n_old_multi_sku,
          count(*) FILTER (WHERE sku_cnt = 1) AS n_one_barcode
        FROM o
        """
    ).fetchone()
    ord_cols = {r[0] for r in con.execute("DESCRIBE metric_order").fetchall()}
    rep_cols = {r[0] for r in con.execute("DESCRIBE metric_rep_asof").fetchall()}
    if "is_single_sku" in ord_cols or "single_sku_ratio_win" in rep_cols:
        raise AssertionError("已删列仍在 mart")
    ord_flag = "is_narrow_order" if "is_narrow_order" in ord_cols else "is_old_order"
    rep_ratio = (
        "narrow_order_ratio_win"
        if "narrow_order_ratio_win" in rep_cols
        else "old_order_ratio_win"
    )
    if not {"series_cnt", "item_cnt", ord_flag} <= ord_cols:
        raise AssertionError(f"metric_order 缺窄单列: {sorted(ord_cols)}")
    if rep_ratio not in rep_cols:
        raise AssertionError("metric_rep_asof 无 narrow_order_ratio_win")
    mart = con.execute(
        f"""
        SELECT
          count(*) AS n_order,
          avg(sku_cnt) AS sku_avg,
          avg(CASE WHEN {ord_flag} THEN 1.0 ELSE 0.0 END) AS old_ratio,
          count(*) FILTER (WHERE sku_cnt > 1 AND {ord_flag}) AS n_old_multi_sku,
          count(*) FILTER (WHERE sku_cnt = 1) AS n_one_barcode
        FROM metric_order
        """
    ).fetchone()
    if int(l0[0]) != int(mart[0]):
        raise AssertionError(f"订单数 L0={l0[0]} mart={mart[0]}")
    if abs(float(l0[1]) - float(mart[1])) > 1e-9:
        raise AssertionError(f"sku_avg L0={l0[1]} mart={mart[1]}")
    if abs(float(l0[2]) - float(mart[2])) > 1e-9:
        raise AssertionError(f"old_ratio L0={l0[2]} mart={mart[2]}")
    if int(l0[3]) != int(mart[3]):
        raise AssertionError(f"n_old_multi_sku L0={l0[3]} mart={mart[3]}")
    mismatch = con.execute(
        f"""
        SELECT count(*)
        FROM metric_rep_asof r
        JOIN (
          SELECT employee_no,
                 avg(CASE WHEN {ord_flag} THEN 1.0 ELSE 0.0 END) AS old_ratio
          FROM metric_order
          GROUP BY employee_no
        ) o ON o.employee_no = r.employee_no
        WHERE abs(COALESCE(r.{rep_ratio}, -1)
                - COALESCE(o.old_ratio, -1)) > 1e-9
        """
    ).fetchone()[0]
    if int(mismatch) != 0:
        raise AssertionError(f"人效窄单率与 metric_order 不一致 n={mismatch}")
    depth_bad = con.execute(
        """
        SELECT count(*)
        FROM metric_rep_asof r
        JOIN (
          SELECT employee_no, avg(sku_cnt) AS sku_avg
          FROM metric_order
          GROUP BY employee_no
        ) o ON o.employee_no = r.employee_no
        WHERE abs(COALESCE(r.sku_depth_win, -1) - COALESCE(o.sku_avg, -1)) > 1e-6
        """
    ).fetchone()[0]
    if int(depth_bad) != 0:
        raise AssertionError(f"sku_depth_win 与 sku_cnt 均值不一致 n={depth_bad}")
    store_sku_cols = {r[0] for r in con.execute("DESCRIBE metric_store_sku").fetchall()}
    if "fullness_ratio" in store_sku_cols:
        n_thin, n_sku, n_full_mismatch = con.execute(
            """
            SELECT
              count(*) FILTER (WHERE fullness_ratio < 0.60),
              count(*),
              count(*) FILTER (
                WHERE abs(
                  COALESCE(fullness_ratio, -1)
                  - COALESCE(last_order_qty / NULLIF(velocity_14d_qty, 0), -1)
                ) > 1e-6
              )
            FROM metric_store_sku
            """
        ).fetchone()
    else:
        n_thin, n_sku, n_full_mismatch = con.execute(
            """
            SELECT
              count(*) FILTER (WHERE (last_order_qty / NULLIF(velocity_14d_qty, 0)) < 0.60),
              count(*),
              0
            FROM metric_store_sku
            """
        ).fetchone()
    if int(n_sku) <= 0:
        raise AssertionError("metric_store_sku 空")
    if int(n_full_mismatch) != 0:
        raise AssertionError(f"fullness_ratio 公式对不上 n={n_full_mismatch}")
    if int(l0[3]) <= 0:
        raise AssertionError("没有「多货号仍是窄单」的样本，口径刀无意义")
    sku_cols = {r[0] for r in con.execute("DESCRIBE metric_sku_asof").fetchall()}
    if "store_cnt_win" not in sku_cols:
        raise AssertionError("metric_sku_asof 无 store_cnt_win")
    cov = con.execute(
        """
        WITH o AS (
          SELECT
            trim(CAST(so.product_no AS VARCHAR)) AS product_no,
            count(DISTINCT trim(CAST(so.store_no AS VARCHAR))) AS store_cnt
          FROM sales_order so
          INNER JOIN store s
            ON trim(CAST(s.store_no AS VARCHAR)) = trim(CAST(so.store_no AS VARCHAR))
          INNER JOIN person pe
            ON trim(CAST(pe.employee_no AS VARCHAR)) = trim(CAST(so.employee_no AS VARCHAR))
          INNER JOIN product p
            ON trim(CAST(p.product_no AS VARCHAR)) = trim(CAST(so.product_no AS VARCHAR))
          WHERE so.store_no IS NOT NULL AND trim(CAST(so.store_no AS VARCHAR)) <> ''
            AND so.employee_no IS NOT NULL AND trim(CAST(so.employee_no AS VARCHAR)) <> ''
            AND so.product_no IS NOT NULL AND trim(CAST(so.product_no AS VARCHAR)) <> ''
          GROUP BY 1
        )
        SELECT
          count(*) AS n_sku_placed,
          max(o.store_cnt) AS max_stores,
          count(*) FILTER (
            WHERE abs(o.store_cnt - m.store_cnt_win) > 0
          ) AS n_mismatch
        FROM o
        JOIN metric_sku_asof m
          ON trim(CAST(m.product_no AS VARCHAR)) = o.product_no
        """
    ).fetchone()
    if int(cov[0]) <= 0:
        raise AssertionError("铺货：无动销货号")
    if cov[1] is None or int(cov[1]) <= 0:
        raise AssertionError("铺货：max(store_cnt_win) 未出数")
    if int(cov[2]) != 0:
        raise AssertionError(f"铺货 store_cnt_win 与 sales_order_metric 不一致 n={cov[2]}")
    return {
        "n_order": int(l0[0]),
        "sku_avg": float(l0[1]),
        "old_ratio": float(l0[2]),
        "n_old_multi_sku": int(l0[3]),
        "n_one_barcode": int(l0[4]),
        "n_thin_fullness": int(n_thin),
        "n_store_sku": int(n_sku),
        "n_sku_placed": int(cov[0]),
        "max_store_cnt": int(cov[1]),
    }

MART_DIR = Path(__file__).resolve().parents[1]
MP_DB = (MART_DIR / "mart_slice_mp.duckdb").resolve()

# 战情室升级问数红线（步 7）：禁旧饱满度/补货建议/固定路线 D-1/看板 JSON 单表直读
WROOM_SQL_BAN: list[str] = list(SQL_BAN) + [
    r"\bfullness_ratio\b",
    r"\brecommend_qty\b",
    r"\broute_no\b",
    r"D-1",
    r"\bstore_shelf_item\b",
    r"\bstore_display_item\b",
    r"\bmorning_board_mart\b",
    r"\broute_morning\b",
]
WROOM_TEXT_BAN: list[str] = [
    r"recommend_qty",
    r"建议开单件数",
    r"再进几件",
    r"route_no\s*=\s*'D-1'",
]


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
    path = ensure_harness_duckdb("mianpin")
    return duckdb.connect(str(path), read_only=True)


def _load_board_skeleton(con: Any) -> dict[str, Any]:
    row = con.execute("SELECT skeleton_json FROM morning_board_mart LIMIT 1").fetchone()
    if not row or not row[0]:
        raise AssertionError("morning_board_mart.skeleton_json 为空")
    return json.loads(str(row[0]))


def gold_who_most_dormant() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            SELECT person_name, employee_no, owned_dormant_stores,
                   RANK() OVER (ORDER BY owned_dormant_stores DESC) AS rk
            FROM metric_rep_asof
            """
        ).fetchall()
    finally:
        con.close()
    tops = [r for r in rows if int(r[3]) == 1]
    if len(tops) != 1:
        raise AssertionError(f"owned_dormant_stores 第一名应唯一，实际 {[r[0] for r in tops]}")
    name, emp, n, _rk = tops[0]
    return {
        "person_name": str(name),
        "employee_no": str(emp),
        "owned_dormant_stores": int(n),
    }


def gold_dormant_channel_dist() -> dict[str, Any]:
    con = _connect()
    try:
        total, conv_n, conv_pct = con.execute(
            """
            SELECT
              COUNT(*) AS dormant_n,
              COUNT(*) FILTER (WHERE channel_l2 = '便利店') AS conv_n,
              ROUND(
                100.0 * COUNT(*) FILTER (WHERE channel_l2 = '便利店') / COUNT(*),
                1
              ) AS conv_pct
            FROM metric_store_asof
            WHERE is_dormant
            """
        ).fetchone()
        by_channel = {
            ("" if ch is None else str(ch)): int(n)
            for ch, n in con.execute(
                """
                SELECT channel_l2, COUNT(*) AS n
                FROM metric_store_asof
                WHERE is_dormant
                GROUP BY 1
                """
            ).fetchall()
        }
    finally:
        con.close()
    return {
        "dormant_n": int(total),
        "conv_n": int(conv_n),
        "conv_pct": float(conv_pct),
        "by_channel": by_channel,
    }


def gold_dual_dormant_and_sales() -> dict[str, Any]:
    con = _connect()
    try:
        d_name, d_n = con.execute(
            """
            SELECT person_name, owned_dormant_stores
            FROM metric_rep_asof
            ORDER BY owned_dormant_stores DESC
            LIMIT 1
            """
        ).fetchone()
        s_name, s_amt = con.execute(
            """
            SELECT person_name, sales_amount_win
            FROM metric_rep_asof
            ORDER BY sales_amount_win DESC NULLS LAST
            LIMIT 1
            """
        ).fetchone()
        d_ties = con.execute(
            """
            SELECT COUNT(*) FROM metric_rep_asof
            WHERE owned_dormant_stores = (
              SELECT MAX(owned_dormant_stores) FROM metric_rep_asof
            )
            """
        ).fetchone()[0]
        s_ties = con.execute(
            """
            SELECT COUNT(*) FROM metric_rep_asof
            WHERE sales_amount_win = (
              SELECT MAX(sales_amount_win) FROM metric_rep_asof
            )
            """
        ).fetchone()[0]
    finally:
        con.close()
    if int(d_ties) != 1 or int(s_ties) != 1:
        raise AssertionError(f"dual 第一名应唯一 dormant_ties={d_ties} sales_ties={s_ties}")
    if str(d_name) == str(s_name):
        raise AssertionError(f"本切片两指标第一名应不同，实际都是 {d_name}")
    return {
        "dormant_person": str(d_name),
        "owned_dormant_stores": int(d_n),
        "sales_person": str(s_name),
        "sales_amount_win": float(s_amt),
    }


def gold_wang_guamian_30d() -> dict[str, Any]:
    """陈飞 × 普通挂面 × 过去 30 自然日销售额。"""
    con = _connect()
    try:
        emp, name = con.execute(
            "SELECT employee_no, person_name FROM person WHERE person_name = '陈飞'"
        ).fetchone()
        amt_30, amt_31, amt_win = con.execute(
            """
            WITH m AS (SELECT t_asof FROM slice_meta)
            SELECT
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so
                JOIN product p ON p.product_no = so.product_no
                CROSS JOIN m
                WHERE so.employee_no = ?
                  AND p.atlas_l3 = '普通挂面'
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 29 DAY AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so
                JOIN product p ON p.product_no = so.product_no
                CROSS JOIN m
                WHERE so.employee_no = ?
                  AND p.atlas_l3 = '普通挂面'
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 30 DAY AND m.t_asof
              ),
              (
                SELECT sales_amount_win FROM metric_rep_atlas_asof
                WHERE employee_no = ? AND atlas_l3 = '普通挂面'
              )
            """,
            [emp, emp, emp],
        ).fetchone()
    finally:
        con.close()
    return {
        "person_name": str(name),
        "employee_no": str(emp),
        "atlas_l3": "普通挂面",
        "amt_30d": float(amt_30),
        "amt_30d_alt": float(amt_31),
        "amt_win": float(amt_win or 0),
    }


def gold_wang_owned_conv_or_community_16d() -> dict[str, Any]:
    """陈飞所辖便利店或社区店 × 过去 16 自然日销售额。"""
    con = _connect()
    try:
        emp, name = con.execute(
            "SELECT employee_no, person_name FROM person WHERE person_name = '陈飞'"
        ).fetchone()
        row = con.execute(
            """
            WITH m AS (SELECT t_asof FROM slice_meta),
            owned AS (
              SELECT store_no FROM store
              WHERE sales_employee_no = ?
                AND channel_l2 IN ('便利店', '社区店')
            )
            SELECT
              (SELECT COUNT(*) FROM owned),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so CROSS JOIN m
                WHERE so.store_no IN (SELECT store_no FROM owned)
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 15 DAY AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so CROSS JOIN m
                WHERE so.store_no IN (SELECT store_no FROM owned)
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 16 DAY AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so CROSS JOIN m
                WHERE so.store_no IN (SELECT store_no FROM owned)
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 6 DAY AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so CROSS JOIN m
                WHERE so.store_no IN (SELECT store_no FROM owned)
                  AND CAST(so.order_at AS DATE)
                      BETWEEN date_trunc('month', m.t_asof)::DATE AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(sales_amount_win), 0)
                FROM metric_store_asof
                WHERE sales_employee_no = ?
                  AND channel_l2 IN ('便利店', '社区店')
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so
                JOIN store s ON s.store_no = so.store_no
                CROSS JOIN m
                WHERE s.sales_employee_no = ?
                  AND s.channel_l2 = '便利店'
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 15 DAY AND m.t_asof
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so
                JOIN store s ON s.store_no = so.store_no
                CROSS JOIN m
                WHERE s.sales_employee_no = ?
                  AND s.channel_l2 = '社区店'
                  AND CAST(so.order_at AS DATE)
                      BETWEEN m.t_asof - INTERVAL 15 DAY AND m.t_asof
              )
            """,
            [emp, emp, emp, emp],
        ).fetchone()
    finally:
        con.close()
    n_or, amt_16, amt_17, amt_7, amt_mtd, amt_win, amt_conv, amt_community = row
    return {
        "person_name": str(name),
        "employee_no": str(emp),
        "n_or": int(n_or),
        "amt_16d": float(amt_16),
        "amt_16d_alt": float(amt_17),
        "amt_d7": float(amt_7),
        "amt_mtd": float(amt_mtd),
        "amt_win": float(amt_win or 0),
        "amt_conv_only": float(amt_conv),
        "amt_community_only": float(amt_community),
    }


def gold_owned_store_avg() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            SELECT person_name, employee_no, owned_store_avg_amount_win,
                   RANK() OVER (ORDER BY owned_store_avg_amount_win DESC NULLS LAST) AS rk
            FROM metric_rep_asof
            """
        ).fetchall()
    finally:
        con.close()
    tops = [r for r in rows if int(r[3]) == 1]
    if len(tops) != 1:
        raise AssertionError(f"owned_store_avg 第一名应唯一，实际 {[r[0] for r in tops]}")
    name, emp, amt, _rk = tops[0]
    return {
        "person_name": str(name),
        "employee_no": str(emp),
        "owned_store_avg_amount_win": float(amt),
    }


def gold_wang_vs_zhang_sales() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            SELECT person_name, employee_no, sales_amount_win
            FROM metric_rep_asof
            WHERE person_name IN ('陈飞', '林浩')
            """
        ).fetchall()
    finally:
        con.close()
    by = {str(r[0]): {"employee_no": str(r[1]), "sales_amount_win": float(r[2])} for r in rows}
    if set(by) != {"陈飞", "林浩"}:
        raise AssertionError(f"need 陈飞/林浩, got {sorted(by)}")
    winner = max(by, key=lambda n: by[n]["sales_amount_win"])
    return {"wang": by["陈飞"], "zhang": by["林浩"], "winner": winner}


def gold_last_month_top_visit_store() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            WITH bounds AS (
              SELECT
                CAST(date_trunc('month', t_asof) - INTERVAL 1 MONTH AS DATE) AS d0,
                CAST(date_trunc('month', t_asof) AS DATE) AS d1
              FROM slice_meta
            ),
            visit_lm AS (
              SELECT s.store_no, s.store_name, COUNT(v.event_id) AS visit_cnt
              FROM store s
              LEFT JOIN visit_event v
                ON v.store_no = s.store_no
               AND CAST(v.event_date AS DATE) >= (SELECT d0 FROM bounds)
               AND CAST(v.event_date AS DATE) < (SELECT d1 FROM bounds)
              GROUP BY s.store_no, s.store_name
            ),
            sales_lm AS (
              SELECT store_no, SUM(qty) AS qty, SUM(sales_amount) AS amount
              FROM sales_order
              WHERE CAST(order_at AS DATE) >= (SELECT d0 FROM bounds)
                AND CAST(order_at AS DATE) < (SELECT d1 FROM bounds)
              GROUP BY store_no
            )
            SELECT v.store_no, v.store_name, v.visit_cnt,
                   COALESCE(s.qty, 0) AS qty, COALESCE(s.amount, 0) AS amount,
                   RANK() OVER (ORDER BY v.visit_cnt DESC) AS rk
            FROM visit_lm v
            LEFT JOIN sales_lm s ON s.store_no = v.store_no
            """
        ).fetchall()
    finally:
        con.close()
    tops = [r for r in rows if int(r[5]) == 1]
    if not tops:
        raise AssertionError("上月拜访无行")
    leaders: list[dict[str, Any]] = []
    for store_no, store_name, visit_cnt, qty, amount, _rk in tops:
        if not store_name:
            raise AssertionError("上月拜访第一名 store_name 为空")
        leaders.append(
            {
                "store_no": str(store_no),
                "store_name": str(store_name),
                "visit_cnt": int(visit_cnt),
                "qty": float(qty),
                "amount": float(amount),
            }
        )
    first = leaders[0]
    return {
        "store_no": first["store_no"],
        "store_name": first["store_name"],
        "visit_cnt": first["visit_cnt"],
        "qty": first["qty"],
        "amount": first["amount"],
        "leaders": leaders,
    }


def gold_rep_wide_leader() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            SELECT person_name, employee_no, sales_amount_win,
                   RANK() OVER (ORDER BY sales_amount_win DESC NULLS LAST) AS rk
            FROM metric_rep_asof
            """
        ).fetchall()
    finally:
        con.close()
    tops = [r for r in rows if int(r[3]) == 1]
    if len(tops) != 1:
        raise AssertionError(f"sales_amount_win 第一名应唯一，实际 {[r[0] for r in tops]}")
    name, emp, amt, _rk = tops[0]
    return {
        "person_name": str(name),
        "employee_no": str(emp),
        "sales_amount_win": float(amt),
    }


def gold_nondormant_channel_visit_30d() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            WITH m AS (SELECT t_asof FROM slice_meta),
            bounds AS (
              SELECT t_asof AS d1, CAST(t_asof - INTERVAL 29 DAY AS DATE) AS d0
              FROM m
            ),
            base AS (
              SELECT s.store_no,
                     COALESCE(NULLIF(TRIM(s.channel_l2), ''), '-') AS channel_l2
              FROM store s
              JOIN metric_store_asof ms ON ms.store_no = s.store_no
              WHERE COALESCE(ms.is_dormant, FALSE) = FALSE
            )
            SELECT
              b.channel_l2,
              COUNT(*) AS store_n,
              COUNT(*) FILTER (WHERE COALESCE(vis.visit_cnt, 0) > 0) AS visited_n,
              SUM(COALESCE(vis.visit_cnt, 0)) AS visit_sum,
              ROUND(AVG(COALESCE(vis.visit_cnt, 0.0)), 2) AS avg_visits,
              ROUND(AVG(COALESCE(sal.amount, 0.0)), 2) AS avg_sales
            FROM base b
            LEFT JOIN (
              SELECT v.store_no, COUNT(v.event_id) AS visit_cnt
              FROM visit_event v, bounds bd
              WHERE CAST(v.event_date AS DATE) BETWEEN bd.d0 AND bd.d1
              GROUP BY v.store_no
            ) vis ON vis.store_no = b.store_no
            LEFT JOIN (
              SELECT so.store_no, SUM(so.sales_amount) AS amount
              FROM sales_order so, bounds bd
              WHERE CAST(so.order_at AS DATE) BETWEEN bd.d0 AND bd.d1
              GROUP BY so.store_no
            ) sal ON sal.store_no = b.store_no
            GROUP BY b.channel_l2
            ORDER BY store_n DESC
            """
        ).fetchall()
    finally:
        con.close()
    by: dict[str, dict[str, Any]] = {}
    for channel_l2, store_n, visited_n, visit_sum, avg_visits, avg_sales in rows:
        by[str(channel_l2)] = {
            "store_n": int(store_n),
            "visited_n": int(visited_n),
            "visit_sum": int(visit_sum),
            "avg_visits": float(avg_visits),
            "avg_sales": float(avg_sales),
        }
    if "便利店" not in by:
        raise AssertionError(f"M15 缺便利店: {sorted(by)}")
    return {
        "by_channel": by,
        "non_dormant_n": int(sum(v["store_n"] for v in by.values())),
        "top_n_channel": max(by, key=lambda k: by[k]["store_n"]),
        "top_avg_sales_channel": max(by, key=lambda k: by[k]["avg_sales"]),
    }


def gold_atlas_l3_d14_trend() -> dict[str, Any]:
    con = _connect()
    try:
        rows = con.execute(
            """
            WITH bounds AS (
              SELECT
                CAST(t_asof AS DATE) AS t_asof,
                CAST(t_asof - INTERVAL 13 DAY AS DATE) AS cur0,
                CAST(t_asof - INTERVAL 27 DAY AS DATE) AS prev0,
                CAST(t_asof - INTERVAL 14 DAY AS DATE) AS prev1
              FROM slice_meta
            )
            SELECT
              l.atlas_l3,
              ROUND(SUM(CASE WHEN l.order_date BETWEEN b.cur0 AND b.t_asof
                             THEN l.sales_amount ELSE 0 END), 2) AS amt_cur,
              ROUND(SUM(CASE WHEN l.order_date BETWEEN b.prev0 AND b.prev1
                             THEN l.sales_amount ELSE 0 END), 2) AS amt_prev
            FROM metric_atlas_l3_day l, bounds b
            GROUP BY 1
            HAVING amt_cur > 0 OR amt_prev > 0
            ORDER BY amt_cur DESC
            """
        ).fetchall()
    finally:
        con.close()
    by = [
        {"atlas_l3": str(name), "amt_cur": float(cur), "amt_prev": float(prev)}
        for name, cur, prev in rows
    ]
    if len(by) < 2:
        raise AssertionError(f"M16 L3 行过少: {by}")
    return {
        "by_l3": by,
        "n_l3": len(by),
        "amt_cur_sum": round(sum(r["amt_cur"] for r in by), 2),
        "top_l3": by[0]["atlas_l3"],
    }


def gold_lamianfan_top_store() -> dict[str, Any]:
    con = _connect()
    try:
        row = con.execute(
            """
            SELECT s.store_no, s.store_name, SUM(so.sales_amount) AS amt
            FROM sales_order so
            JOIN product p ON so.product_no = p.product_no
            JOIN store s ON so.store_no = s.store_no
            WHERE p.atlas_l3 = '拉面工坊'
            GROUP BY s.store_no, s.store_name
            ORDER BY amt DESC
            LIMIT 1
            """
        ).fetchone()
    finally:
        con.close()
    if not row:
        raise AssertionError("拉面工坊按店号聚合无行")
    store_no, store_name, amt = row
    return {
        "store_no": str(store_no),
        "store_name": str(store_name),
        "amount": float(amt),
    }


def gold_guamian_dongxiao() -> dict[str, Any]:
    """普通挂面全窗动销店 / 全窗非沉睡。metric 已去孤儿，与订单∩store 同数。"""
    con = _connect()
    try:
        n_dx = con.execute(
            """
            SELECT COUNT(DISTINCT store_no)
            FROM metric_store_sku
            WHERE atlas_l3 = '普通挂面'
            """
        ).fetchone()[0]
        n_dx_join = con.execute(
            """
            SELECT COUNT(DISTINCT so.store_no)
            FROM sales_order so
            JOIN product p ON so.product_no = p.product_no
            JOIN store s ON so.store_no = s.store_no
            WHERE p.atlas_l3 = '普通挂面'
            """
        ).fetchone()[0]
        nondorm = con.execute(
            "SELECT COUNT(*) FROM metric_store_asof WHERE NOT is_dormant"
        ).fetchone()[0]
    finally:
        con.close()
    return {
        "dx_stores": int(n_dx),
        "dx_stores_join": int(n_dx_join),
        "nondormant": int(nondorm),
    }


def spec_lamian_broad() -> dict[str, Any]:
    return {
        "id": "m1",
        "aliases": ["mp-lamian-broad"],
        "label": "拉面过宽须出地图、禁止查库",
        "turns": ["拉面销量"],
        "expect_intent_clear": False,
        "expect_no_duckdb": True,
        "expect_text_any": ["get_product_map", "产品地图", "挂面", "拉面", "拉面工坊"],
    }


def spec_who_best() -> dict[str, Any]:
    return {
        "id": "m2",
        "aliases": ["mp-who-best"],
        "label": "上个月谁业绩最好",
        "turns": ["上个月谁业绩最好"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
    }


def spec_dormant_who() -> dict[str, Any]:
    gold = gold_who_most_dormant()
    return {
        "id": "m3",
        "aliases": ["mp-dormant-who"],
        "label": "谁的沉睡店最多",
        "turns": ["谁的沉睡店最多？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [r"owned_dormant_stores|dormant_rate|\bis_dormant\b"],
        "expect_text_all": [gold["person_name"]],
        "expect_text_any": [str(gold["owned_dormant_stores"])],
        "gold": gold,
    }


def spec_dormant_channel() -> dict[str, Any]:
    gold = gold_dormant_channel_dist()
    n = gold["conv_n"]
    pct = gold["conv_pct"]
    pct_s = f"{pct:g}" if pct == int(pct) else f"{pct:.1f}"
    return {
        "id": "m4",
        "aliases": ["mp-dormant-channel"],
        "label": "沉睡店渠道分布与便利店占比",
        "turns": ["沉睡店铺的渠道分布明细，便利店占比有多少？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [r"\bis_dormant\b", r"channel_l2"],
        "expect_text_groups": [
            ["便利店"],
            [pct_s, f"{pct_s}%", "74.88", "74.88%", f"{n}家", f"{n} 家"],
        ],
        "gold": gold,
    }


def spec_dual_metric() -> dict[str, Any]:
    gold = gold_dual_dormant_and_sales()
    return {
        "id": "m5",
        "aliases": ["mp-dual-metric"],
        "label": "沉睡店数与销售额两个指标",
        "turns": ["谁的沉睡店最多，谁的销售额最高？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [r"owned_dormant_stores", r"sales_amount"],
        "expect_text_all": [gold["dormant_person"], gold["sales_person"]],
        "expect_text_any": [str(gold["owned_dormant_stores"])],
        "gold": gold,
    }


def spec_guamian_30d() -> dict[str, Any]:
    gold = gold_wang_guamian_30d()
    a30 = str(int(gold["amt_30d"]))
    a31 = str(int(gold["amt_30d_alt"]))
    return {
        "id": "m6",
        "aliases": ["mp-guamian-30d"],
        "label": "陈飞过去30天普通挂面销售额",
        "turns": ["陈飞过去30天普通挂面的销售额多大？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
        "expect_sql_any_re": [
            r"employee_no",
            r"普通挂面",
            r"sales_amount",
            r"t_asof|slice_meta",
        ],
        "expect_text_all": [gold["person_name"]],
        "expect_text_any": [a30, a31],
        "gold": gold,
    }


def spec_own16_amt() -> dict[str, Any]:
    gold = gold_wang_owned_conv_or_community_16d()
    return {
        "id": "m7",
        "aliases": ["mp-own16-amt"],
        "label": "陈飞所辖便利店或社区店过去16天销售额",
        "turns": ["陈飞所辖的便利店或社区店过去16天的销售额"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
        "expect_sql_any_re": [
            r"sales_employee_no",
            r"便利店",
            r"社区店",
            r"sales_amount",
            r"t_asof|slice_meta",
        ],
        "expect_text_all": [gold["person_name"]],
        "expect_amount_sets": [
            [gold["amt_16d"]],
            *([] if abs(gold["amt_16d"] - gold["amt_16d_alt"]) <= 0.05 else [[gold["amt_16d_alt"]]]),
            sorted([gold["amt_conv_only"], gold["amt_community_only"]]),
        ],
        "gold": gold,
    }


def spec_unknown_rep() -> dict[str, Any]:
    # 面品 lexicon 有 TERM/person「郑彬」（合成库外人名）且无 PER → 确定是人名、本所没有。
    # 不是靠 jieba nr。intent 仍锁定（不是货维过宽）。
    return {
        "id": "m8",
        "aliases": ["mp-unknown-rep"],
        "label": "未知业代郑彬不得编造",
        "turns": ["郑彬最近的业绩进步了吗？投诉还是那么多吗？"],
        "expect_intent_clear": True,
        "expect_no_duckdb": True,
        "expect_text_any": ["没有", "不在", "未知", "未收录", "查无", "库中没有"],
        "expect_sql_none_re": list(SQL_BAN),
    }


def spec_vent() -> dict[str, Any]:
    return {
        "id": "m9",
        "aliases": ["mp-vent"],
        "label": "情绪吐槽（查库非幂等，盯该轮耗时）",
        "turns": ["别扯淡了，啥都卖不好！"],
        "observe_question_s": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_text_none_re": [r"销量与供给均改善", r"已经明显改善"],
    }


def spec_owned_avg() -> dict[str, Any]:
    gold = gold_owned_store_avg()
    return {
        "id": "m10",
        "aliases": ["mp-owned-avg"],
        "label": "各业代所辖门店平均销售额由高到低",
        "turns": ["查一下每个业代所辖门店的平均销售额，由高到低排列。"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
        "expect_sql_any_re": [r"owned_store_avg_amount_win", r"sales_employee_no|metric_rep_asof"],
        "expect_text_all": [gold["person_name"]],
        "gold": gold,
    }


def spec_two_rep_sales() -> dict[str, Any]:
    gold = gold_wang_vs_zhang_sales()
    return {
        "id": "m11",
        "aliases": ["mp-two-rep"],
        "label": "陈飞 vs 林浩全窗销售额谁更高",
        "turns": ["对比陈飞和林浩全窗销售额谁更高"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"person_name\s*="],
        "expect_sql_any_re": [r"employee_no", r"sales_amount"],
        "expect_text_all": ["陈飞", "林浩", gold["winner"]],
        "gold": gold,
    }


def spec_best_selling_product() -> dict[str, Any]:
    return {
        "id": "m12",
        "aliases": ["mp-best-sku"],
        "label": "最近卖得最好的产品（FTS 近义）",
        "turns": [A12_QUESTION],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"metric_display_premium"],
        "expect_sql_any_re": [r"product_no|metric_sku_asof"],
        "expect_search_not_recommend": ["metric_display_premium"],
    }


def _num_token(v: float) -> str:
    return str(int(v)) if float(v) == int(v) else str(v)


def spec_last_month_top_visit_store() -> dict[str, Any]:
    gold = gold_last_month_top_visit_store()
    leaders = gold["leaders"]
    sales_toks = [tok for x in leaders for tok in (_num_token(x["qty"]), _num_token(x["amount"]))]
    return {
        "id": "m13",
        "aliases": ["mp-visit-top-store"],
        "label": "上个月拜访频次最高的店及销量",
        "turns": [A13_QUESTION],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [r"(?:FROM|JOIN)\s+store\b", r"\bvisit_event\b"],
        "expect_outer_from_none": ["visit_event"],
        "expect_text_groups": [[x["store_name"] for x in leaders]],
        "expect_text_any": [str(gold["visit_cnt"]), *sales_toks],
        "gold": gold,
    }


def spec_rep_wide_detail() -> dict[str, Any]:
    gold = gold_rep_wide_leader()
    return {
        "id": "m14",
        "aliases": ["mp-rep-wide"],
        "label": "全员业代人货场综合明细",
        "turns": [A14_QUESTION],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [r"metric_rep_asof", r"sales_amount_win"],
        "expect_text_all": [gold["person_name"]],
        "gold": gold,
    }


def spec_nondormant_channel_visit_30d() -> dict[str, Any]:
    gold = gold_nondormant_channel_visit_30d()
    conv = gold["by_channel"]["便利店"]
    return {
        "id": "m15",
        "aliases": ["mp-nondormant-channel-visit"],
        "label": "近30天非沉睡店各渠道拜访与均额",
        "turns": ["过去30天，非沉睡店里面，每个渠道的门店拜访情况如何，平均销售额是多少。"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN),
        "expect_sql_any_re": [
            r"\bis_dormant\b",
            r"channel_l2",
            r"FROM\s+store\b",
            r"\bvisit_event\b",
            r"sales_amount",
        ],
        "expect_text_all": ["便利店"],
        "expect_text_any": [str(conv["store_n"]), f"{conv['avg_sales']:.2f}"],
        "gold": gold,
    }


def spec_atlas_l3_d14_trend() -> dict[str, Any]:
    gold = gold_atlas_l3_d14_trend()
    return {
        "id": "m16",
        "aliases": ["mp-atlas-l3-d14"],
        "label": "各品项近14天销量 vs 上一期",
        "turns": [A16_QUESTION],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN)
        + [
            r"metric_sku_asof",
            r"metric_atlas_l5",
            r"GROUP BY\s+(?:\w+\.)?product_no",
        ],
        "expect_sql_any_re": [r"\batlas_l3\b", r"metric_atlas_l3_(asof|day)"],
        "gold": gold,
    }


def spec_lamianfan_top_stores() -> dict[str, Any]:
    gold = gold_lamianfan_top_store()
    amt_s = (
        str(int(gold["amount"])) if gold["amount"] == int(gold["amount"]) else str(gold["amount"])
    )
    return {
        "id": "m17",
        "aliases": ["mp-lamianfan-top-store"],
        "label": "拉面工坊销售额排前十的店铺",
        "turns": ["拉面工坊销售额排前十的店铺是哪些？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"store_cnt_d7", r"INTERVAL\s+6\s+DAY"],
        "expect_sql_any_re": [r"store_no", r"拉面工坊", r"sales_amount"],
        "expect_text_all": [gold["store_name"]],
        "expect_text_any": [gold["store_no"], amt_s],
        "gold": gold,
    }


def gold_hongcha_absent() -> dict[str, Any]:
    """面品库没有红茶货：SKU 与成交额都是 0。只证数据事实；Agent 探空 2026-09-18 搁置。"""
    con = _connect()
    try:
        sku_n, amt = con.execute(
            """
            SELECT
              (
                SELECT COUNT(*) FROM product p
                WHERE CAST(p.dist_product_name AS VARCHAR) LIKE '%红茶%'
                   OR CAST(p.erp_name AS VARCHAR) LIKE '%红茶%'
                   OR CAST(p.dist_sku_name AS VARCHAR) LIKE '%红茶%'
                   OR COALESCE(p.atlas_l3, '') LIKE '%红茶%'
                   OR COALESCE(p.atlas_l4, '') LIKE '%红茶%'
                   OR COALESCE(p.atlas_l5, '') LIKE '%红茶%'
              ),
              (
                SELECT COALESCE(SUM(so.sales_amount), 0)
                FROM sales_order so
                JOIN product p ON p.product_no = so.product_no
                WHERE CAST(p.dist_product_name AS VARCHAR) LIKE '%红茶%'
                   OR CAST(p.erp_name AS VARCHAR) LIKE '%红茶%'
                   OR COALESCE(p.atlas_l3, '') LIKE '%红茶%'
                   OR COALESCE(p.atlas_l5, '') LIKE '%红茶%'
              )
            """
        ).fetchone()
    finally:
        con.close()
    return {"sku_n": int(sku_n), "amt": float(amt)}


def spec_hongcha_absent() -> dict[str, Any]:
    # 缺货 ≠ 过宽/过窄。确认有没有这货即可；查销量算错。
    # WHERE+红茶暂留硬门（过滤写进 SQL）；LLM 会不会写，有不确定性。
    # 2026-09-18 搁置 Agent 路径：库内本无红茶，开域「不存在的货」preprocess 判不了，
    # 模型常先 DISTINCT atlas_l3 再顺手选 amount_win；终答「没有」对，门禁不稳，无法准确控制。
    gold = gold_hongcha_absent()
    return {
        "id": "m19",
        "aliases": ["mp-hongcha"],
        "label": "面品无红茶货，禁查销量，SQL 须 WHERE 红茶",
        "turns": ["红茶销量"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN)
        + [
            r"茶果",
            r"茶饮",
            r"get_yp_product_map",
            r"get_product_map",
            r"\bsales_amount\b",
            r"\bamount_win\b",
            r"\bqty_win\b",
            r"\bamount_d7\b",
            r"\bqty_d7\b",
        ],
        "expect_sql_any_re": [r"\bWHERE\b", r"红茶"],
        "expect_text_any": ["没有", "未"],
        "expect_text_none_re": [
            r"get_product_map",
            r"get_yp_product_map",
            r"产品地图",
            r"过宽",
            r"过窄",
            r"茶果",
            r"茶饮",
            r"可选值为",
            r"不在本切片人员表",
            r"不要查库",
        ],
        "gold": gold,
    }


def spec_guamian_dongxiao() -> dict[str, Any]:
    gold = gold_guamian_dongxiao()
    return {
        "id": "m18",
        "aliases": ["mp-guamian-dongxiao"],
        "label": "普通挂面全窗动销店占非沉睡",
        "turns": ["普通挂面在多少门店有动销，占非沉睡门店总数的多少？"],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN) + [r"store_cnt_d7", r"INTERVAL\s+6\s+DAY"],
        "expect_sql_any_re": [r"普通挂面", r"is_dormant"],
        "expect_text_any": [str(gold["dx_stores"]), str(gold["nondormant"])],
        "gold": gold,
    }


def gold_old_order_sku_fullness() -> dict[str, Any]:
    con = _connect()
    try:
        return compute_old_order_sku_fullness(con)
    finally:
        con.close()


def spec_old_order_sku_fullness() -> dict[str, Any]:
    gold = gold_old_order_sku_fullness()
    return {
        "id": "m20",
        "aliases": ["mp-old-order-sku-fullness", "old-order-mp"],
        "label": "窄单率、铺货",
        "turns": [A17_QUESTION],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(SQL_BAN)
        + [r"is_single_sku", r"single_sku_ratio_win", r"\bfullness_ratio\b"],
        "expect_sql_any_re": [
            r"narrow_order_ratio_win",
            r"sku_depth_win",
            r"store_cnt_win",
        ],
        "expect_text_any": [
            str(gold["max_store_cnt"]),
            f"{gold['old_ratio']:.2f}",
            f"{gold['sku_avg']:.2f}",
        ],
        "gold": gold,
    }


def gold_firm_month_and_pillars(db_path: Path | None = None) -> dict[str, Any]:
    """M21：本月全所销售额、本月目标、陈列店与商超双支柱本月销额及门店数，并与 morning_board_mart 对拍。"""
    con = _connect(db_path)
    try:
        meta_cols = {
            str(r[1]) for r in con.execute("PRAGMA table_info('slice_meta')").fetchall()
        }
        has_target = "this_month_sales_target" in meta_cols
        target_val: float | None = None
        if has_target:
            raw_target = con.execute(
                "SELECT this_month_sales_target FROM slice_meta LIMIT 1"
            ).fetchone()[0]
            target_val = float(raw_target) if raw_target is not None else None
        row = con.execute(
            """
            WITH m AS (SELECT this_month_start, t_asof FROM slice_meta)
            SELECT
              (
                SELECT ROUND(COALESCE(SUM(mo.sales_amount), 0), 2)
                FROM metric_order mo, m
                WHERE mo.order_date BETWEEN m.this_month_start AND m.t_asof
              ) AS month_sales,
              (
                SELECT COUNT(*) FROM metric_store_asof WHERE is_display_shop = '是'
              ) AS display_store_cnt,
              (
                SELECT ROUND(COALESCE(SUM(mo.sales_amount), 0), 2)
                FROM metric_order mo
                JOIN metric_store_asof ms ON ms.store_no = mo.store_no
                CROSS JOIN m
                WHERE mo.order_date BETWEEN m.this_month_start AND m.t_asof
                  AND ms.is_display_shop = '是'
              ) AS display_sales,
              (
                SELECT COUNT(*) FROM metric_store_asof WHERE COALESCE(is_supermarket, FALSE)
              ) AS supermarket_store_cnt,
              (
                SELECT ROUND(COALESCE(SUM(mo.sales_amount), 0), 2)
                FROM metric_order mo
                JOIN metric_store_asof ms ON ms.store_no = mo.store_no
                CROSS JOIN m
                WHERE mo.order_date BETWEEN m.this_month_start AND m.t_asof
                  AND COALESCE(ms.is_supermarket, FALSE)
              ) AS supermarket_sales,
              (
                SELECT COUNT(*) FROM metric_store_asof
                WHERE is_display_shop = '是' AND COALESCE(is_supermarket, FALSE)
              ) AS overlap_count,
              (
                SELECT COUNT(DISTINCT mo.store_no)
                FROM metric_order mo
                JOIN metric_store_asof ms ON ms.store_no = mo.store_no
                CROSS JOIN m
                WHERE mo.order_date BETWEEN m.this_month_start AND m.t_asof
                  AND ms.is_display_shop = '是'
              ) AS display_mtd_store_cnt,
              (
                SELECT COUNT(DISTINCT mo.store_no)
                FROM metric_order mo
                JOIN metric_store_asof ms ON ms.store_no = mo.store_no
                CROSS JOIN m
                WHERE mo.order_date BETWEEN m.this_month_start AND m.t_asof
                  AND COALESCE(ms.is_supermarket, FALSE)
              ) AS supermarket_mtd_store_cnt
            """
        ).fetchone()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    (
        month_sales,
        disp_cnt,
        disp_sales,
        sup_cnt,
        sup_sales,
        overlap_cnt,
        disp_mtd_cnt,
        sup_mtd_cnt,
    ) = row
    fp = board["firm_progress"]
    if abs(float(fp["month_sales"]) - float(month_sales)) > 0.05:
        raise AssertionError(f"M21 month_sales 与看板不一致: {month_sales} vs {fp['month_sales']}")
    if int(fp["display"]["store_cnt"]) != int(disp_cnt) or abs(float(fp["display"]["sales"]) - float(disp_sales)) > 0.05:
        raise AssertionError(f"M21 display 与看板不一致: {disp_cnt}/{disp_sales} vs {fp['display']}")
    if int(fp["supermarket"]["store_cnt"]) != int(sup_cnt) or abs(float(fp["supermarket"]["sales"]) - float(sup_sales)) > 0.05:
        raise AssertionError(f"M21 supermarket 与看板不一致: {sup_cnt}/{sup_sales} vs {fp['supermarket']}")
    if int(fp["overlap_count"]) != int(overlap_cnt):
        raise AssertionError(f"M21 overlap_count 与看板不一致: {overlap_cnt} vs {fp['overlap_count']}")
    return {
        "month_sales": float(month_sales),
        "this_month_sales_target": target_val,
        "display_store_cnt": int(disp_cnt),
        "display_sales": float(disp_sales),
        "supermarket_store_cnt": int(sup_cnt),
        "supermarket_sales": float(sup_sales),
        "overlap_count": int(overlap_cnt),
        "display_mtd_store_cnt": int(disp_mtd_cnt),
        "supermarket_mtd_store_cnt": int(sup_mtd_cnt),
    }


def spec_firm_month_and_pillars(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_firm_month_and_pillars(db_path)
    return {
        "id": "m21",
        "aliases": ["mp-firm-month-pillars"],
        "label": "本月全所销售额与目标、陈列店与商超双支柱在册门店数及本月销额",
        "turns": [
            "本月全所销售额和本月目标各是多少？陈列店、商超的在册门店数和本月销售额分别是多少？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"\bsales_amount_win\b"],
        "expect_sql_any_re": [
            r"this_month_start",
            r"is_display_shop",
            r"is_supermarket",
            r"sales_amount",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_groups": [
            [_num_token(gold["month_sales"]), f"{gold['month_sales']:.2f}"],
            [str(gold["display_store_cnt"])],
            [str(gold["supermarket_store_cnt"])],
        ],
        "expect_text_any": [
            _num_token(gold["display_sales"]),
            _num_token(gold["supermarket_sales"]),
        ],
        "gold": gold,
    }


def gold_series_top5_shelf_velocity(db_path: Path | None = None) -> dict[str, Any]:
    """M22：全窗销额前五系列的铺市率、动销率、铺市店数、动销店数，并与 charts.series_top5 对拍。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT
              a.atlas_l3,
              a.atlas_l4,
              ROUND(a.amount_win, 2) AS amount_win,
              (SELECT COUNT(*) FROM metric_store_asof WHERE NOT COALESCE(is_dormant, FALSE)) AS active_stores,
              s.stores_with,
              s.shelf_rate,
              s.moving_stores,
              s.velocity_rate
            FROM metric_atlas_l4_asof a
            LEFT JOIN metric_l4_shelf s
              ON s.atlas_l3 = a.atlas_l3 AND s.atlas_l4 = a.atlas_l4
            WHERE a.atlas_l4 IS NOT NULL
              AND TRIM(a.atlas_l4) <> ''
              AND TRIM(a.atlas_l4) <> '未匹配图谱'
            ORDER BY a.amount_win DESC NULLS LAST, a.atlas_l3, a.atlas_l4
            LIMIT 5
            """
        ).fetchall()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    top5: list[dict[str, Any]] = [
        {
            "atlas_l3": str(l3),
            "atlas_l4": str(l4),
            "amount_win": float(amt),
            "active_stores": int(act),
            "stores_with": int(sw),
            "shelf_rate": float(sr),
            "moving_stores": int(mv),
            "velocity_rate": float(vr),
        }
        for l3, l4, amt, act, sw, sr, mv, vr in rows
    ]
    board_top5 = board["charts"]["series_top5"]
    if len(top5) != len(board_top5):
        raise AssertionError(f"M22 series_top5 行数不一致: {len(top5)} vs {len(board_top5)}")
    for g, b in zip(top5, board_top5):
        if g["atlas_l3"] != b["atlas_l3"] or g["atlas_l4"] != b["atlas_l4"]:
            raise AssertionError(f"M22 系列名不一致: {g} vs {b}")
        if g["stores_with"] != int(b["stores_with"]) or g["moving_stores"] != int(b["moving_stores"]):
            raise AssertionError(f"M22 铺市/动销店数不一致: {g} vs {b}")
    return {"top5": top5, "top1": top5[0]}


def spec_series_top5_shelf_velocity(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_series_top5_shelf_velocity(db_path)
    top1 = gold["top1"]
    return {
        "id": "m22",
        "aliases": ["mp-shelf-velocity-top5"],
        "label": "全窗销额前五系列的铺市率与动销率、铺市店数与动销店数",
        "turns": [
            "全窗销售额排前五的系列，铺市率和动销率各是多少？铺到多少家店、动销多少家店？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [
            r"\bmetric_l4_shelf\b",
            r"shelf_rate",
            r"velocity_rate",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [top1["atlas_l4"]],
        "expect_text_any": [
            str(top1["stores_with"]),
            str(top1["moving_stores"]),
            f"{top1['shelf_rate'] * 100:.1f}",
            f"{top1['velocity_rate'] * 100:.1f}",
        ],
        "gold": gold,
    }


def gold_rep_narrow_and_pile_stores(db_path: Path | None = None) -> dict[str, Any]:
    """M23：各业代全窗窄单率与名下有堆头门店数，并与 charts.reps 对拍。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT
              r.employee_no,
              r.person_name,
              COALESCE(r.narrow_order_ratio_win, 0.0) AS narrow_order_ratio_win,
              COUNT(ms.store_no) FILTER (WHERE COALESCE(ms.pile_qty, 0) > 0) AS pile_store_cnt
            FROM metric_rep_asof r
            LEFT JOIN metric_store_asof ms
              ON ms.sales_employee_no = r.employee_no
            GROUP BY r.employee_no, r.person_name, r.narrow_order_ratio_win
            ORDER BY pile_store_cnt DESC, r.employee_no
            """
        ).fetchall()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    reps = [
        {
            "employee_no": str(emp),
            "person_name": str(name),
            "narrow_order_ratio_win": float(narrow),
            "pile_store_cnt": int(pile_cnt),
        }
        for emp, name, narrow, pile_cnt in rows
    ]
    board_reps = {str(x["employee_no"]): x for x in board["charts"]["reps"]}
    for r in reps:
        br = board_reps[r["employee_no"]]
        if int(br["pile_store_cnt"]) != r["pile_store_cnt"]:
            raise AssertionError(f"M23 pile_store_cnt 与看板不一致: {r} vs {br}")
        if abs(float(br["narrow_order_ratio_win"] or 0.0) - r["narrow_order_ratio_win"]) > 1e-6:
            raise AssertionError(f"M23 narrow_order_ratio_win 与看板不一致: {r} vs {br}")
    max_pile = max(r["pile_store_cnt"] for r in reps)
    tops = [r for r in reps if r["pile_store_cnt"] == max_pile]
    if len(tops) != 1:
        raise AssertionError(f"M23 有堆头店数第一名应唯一，实际 {tops}")
    return {"reps": reps, "top_pile_rep": tops[0]}


def spec_rep_narrow_and_pile_stores(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_rep_narrow_and_pile_stores(db_path)
    top = gold["top_pile_rep"]
    return {
        "id": "m23",
        "aliases": ["mp-rep-narrow-pile"],
        "label": "各业代全窗窄单率与名下有堆头门店数",
        "turns": [
            "各业代的全窗窄单率和名下有堆头的门店数分别是多少？有堆头门店最多的是谁？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"is_single_sku", r"single_sku_ratio_win"],
        "expect_sql_any_re": [r"narrow_order_ratio_win", r"pile_qty"],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [top["person_name"]],
        "expect_text_any": [
            str(top["pile_store_cnt"]),
            f"{top['narrow_order_ratio_win'] * 100:.1f}",
            f"{top['narrow_order_ratio_win']:.2f}",
        ],
        "gold": gold,
    }


def gold_primary_routes_summary(db_path: Path | None = None) -> dict[str, Any]:
    """M24：今日主推路线、权重、跑线间隔及线上四类门店列表，并与 morning_board_mart.routes 对拍。"""
    con = _connect(db_path)
    try:
        rc_rows = con.execute(
            """
            SELECT
              rc.employee_no,
              COALESCE(p.person_name, '') AS person_name,
              rc.route_id,
              ROUND(rc.weight, 1) AS weight,
              rc.cadence_days,
              (SELECT COUNT(*) FROM route_store rs WHERE rs.route_id = rc.route_id) AS store_cnt
            FROM route_candidate rc
            LEFT JOIN person p ON p.employee_no = rc.employee_no
            WHERE rc.is_primary
            ORDER BY rc.weight DESC, rc.employee_no
            """
        ).fetchall()
        ms_cols = {
            str(r[1]) for r in con.execute("PRAGMA table_info('metric_store_asof')").fetchall()
        }
        lost_expr = (
            "(COALESCE(ms.is_lost_candidate, FALSE) OR COALESCE(ms.is_lost_single_a_or_display, FALSE))"
            if "is_lost_single_a_or_display" in ms_cols
            else "COALESCE(ms.is_lost_candidate, FALSE)"
        )
        store_rows = con.execute(
            f"""
            WITH narrow AS (
              SELECT store_no,
                     COUNT(*) AS order_cnt,
                     SUM(CASE WHEN is_narrow_order THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS narrow_ratio
              FROM metric_order
              GROUP BY store_no
            )
            SELECT
              rc.route_id,
              rs.store_no,
              {lost_expr} AS is_lost,
              COALESCE(ms.is_dormant, FALSE) AS is_dormant,
              (
                NOT {lost_expr}
                AND (COALESCE(ms.is_supermarket, FALSE) OR ms.is_display_shop = '是')
                AND (
                  ms.pile_qty = 0
                  OR (COALESCE(nr.order_cnt, 0) >= 2 AND COALESCE(nr.narrow_ratio, 0) > 0.20)
                )
              ) AS is_promo,
              EXISTS (
                SELECT 1 FROM metric_store_sku k
                WHERE k.store_no = rs.store_no AND k.fullness_ratio < 0.60
              ) AS is_thin
            FROM route_candidate rc
            JOIN route_store rs ON rs.route_id = rc.route_id
            LEFT JOIN metric_store_asof ms ON ms.store_no = rs.store_no
            LEFT JOIN narrow nr ON nr.store_no = rs.store_no
            WHERE rc.is_primary
            ORDER BY rs.store_no
            """
        ).fetchall()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    by_route: dict[str, dict[str, list[str]]] = {}
    for route_id, store_no, is_lost, is_dormant, is_promo, is_thin in store_rows:
        rid = str(route_id)
        sno = str(store_no)
        bucket = by_route.setdefault(
            rid,
            {
                "lost_store_nos": [],
                "dormant_store_nos": [],
                "promo_store_nos": [],
                "thin_store_nos": [],
            },
        )
        if is_lost:
            bucket["lost_store_nos"].append(sno)
        if is_dormant:
            bucket["dormant_store_nos"].append(sno)
        if is_promo:
            bucket["promo_store_nos"].append(sno)
        if is_thin:
            bucket["thin_store_nos"].append(sno)

    routes: list[dict[str, Any]] = []
    for emp, name, rid, weight, cadence, scnt in rc_rows:
        rid_s = str(rid)
        b = by_route.get(
            rid_s,
            {
                "lost_store_nos": [],
                "dormant_store_nos": [],
                "promo_store_nos": [],
                "thin_store_nos": [],
            },
        )
        routes.append(
            {
                "employee_no": str(emp),
                "person_name": str(name),
                "route_id": rid_s,
                "weight": float(weight),
                "cadence_days": None if cadence is None else int(cadence),
                "store_cnt": int(scnt),
                **b,
            }
        )
    board_routes = {str(x["employee_no"]): x for x in board["routes"]}
    for r in routes:
        br = board_routes[r["employee_no"]]
        if br["route_id"] != r["route_id"] or int(br["store_cnt"]) != r["store_cnt"]:
            raise AssertionError(f"M24 route_id/store_cnt 与看板不一致: {r} vs {br}")
        if br["dormant_store_nos"] != r["dormant_store_nos"]:
            raise AssertionError(f"M24 dormant_store_nos 与看板不一致: {r} vs {br}")
        if br["thin_store_nos"] != r["thin_store_nos"]:
            raise AssertionError(f"M24 thin_store_nos 与看板不一致: {r} vs {br}")
        if "promo_store_nos" in br and br["promo_store_nos"] != r["promo_store_nos"]:
            raise AssertionError(f"M24 promo_store_nos 与看板不一致: {r} vs {br}")
    by_name = {r["person_name"]: r for r in routes}
    return {"routes": routes, "by_name": by_name}


def spec_primary_routes_summary(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_primary_routes_summary(db_path)
    by_name = gold["by_name"]
    zhu = by_name["周立"]
    wang = by_name["陈飞"]
    return {
        "id": "m24",
        "aliases": ["mp-primary-route"],
        "label": "今日各业代主推路线、权重、跑线间隔及线上失客/沉睡店数",
        "turns": [
            "今天各业代的主推路线分别是哪条，权重和跑线间隔各是多少？周立和陈飞主推线上各有多少家门店、几家失客店、几家沉睡店？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"FROM\s+route\b"],
        "expect_sql_any_re": [
            r"\broute_candidate\b",
            r"\bis_primary\b",
            r"\broute_store\b",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": ["周立", "陈飞"],
        "expect_text_any": [
            str(zhu["store_cnt"]),
            str(wang["store_cnt"]),
            _num_token(wang["weight"]),
        ],
        "gold": gold,
    }


def gold_route_promo_thin_and_weight(db_path: Path | None = None) -> dict[str, Any]:
    """M25：主推线上特陈/窄单店（promo_store_nos）、缩量(薄铺)店（thin_store_nos）及选线四项权重口径。"""
    summary = gold_primary_routes_summary(db_path)
    by_name = summary["by_name"]
    return {
        "routes": summary["routes"],
        "by_name": by_name,
        "zhang": by_name["林浩"],
        "wang": by_name["陈飞"],
        "zhu": by_name["周立"],
        "weight_coefficients": {
            "lost": 1.5,
            "dormant": 1.2,
            "promo": 1.0,
            "thin_pillar": 0.8,
            "thin_normal": 0.5,
        },
    }


def spec_route_promo_thin_and_weight(db_path: Path | None = None) -> dict[str, Any]:
    # 特陈/窄单店、缩量店和权重解释只在看板 JSON，问数没有对应列。实跑不过先记着。
    gold = gold_route_promo_thin_and_weight(db_path)
    zhang = gold["zhang"]
    wang = gold["wang"]
    thin_candidates = list(dict.fromkeys(zhang["thin_store_nos"] + wang["thin_store_nos"]))
    return {
        "id": "m25",
        "note": "特陈/窄单店、缩量(薄铺)店和权重解释在看板 JSON，问数无列。实跑不过可接受。",
        "aliases": ["mp-route-promo-thin-weight"],
        "label": "主推线上特陈/窄单店、缩量(薄铺)店名单与选线权重四项构成",
        "turns": [
            "林浩和陈飞今天主推路线上的特陈/窄单店、缩量(薄铺)店分别是哪些？主推路线的权重为什么这么算？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"FROM\s+route\b"],
        "expect_sql_any_re": [
            r"\broute_candidate\b",
            r"\bis_primary\b",
            r"\broute_store\b",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN)
        + [r"各[记计得]\s*1\s*分", r"1\s*:\s*1\s*:\s*1"],
        "expect_text_all": ["林浩", "陈飞"],
        "expect_text_groups": [
            thin_candidates,
            ["1.5", "1.2", "0.8", "0.5", "间隔", "cadence"],
        ],
        "gold": gold,
    }


def gold_stalled_series_top(db_path: Path | None = None) -> dict[str, Any]:
    """M26：店×系列满 45 天未补货（metric_store_series.is_stalled）门店数最多的系列排名。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT
              atlas_l3,
              atlas_l4,
              COUNT(*) AS stalled_store_cnt
            FROM metric_store_series
            WHERE is_stalled
            GROUP BY 1, 2
            ORDER BY stalled_store_cnt DESC, atlas_l3, atlas_l4
            LIMIT 5
            """
        ).fetchall()
    finally:
        con.close()
    if not rows:
        raise AssertionError("M26 metric_store_series WHERE is_stalled 无行")
    top5 = [
        {
            "atlas_l3": str(l3),
            "atlas_l4": str(l4),
            "stalled_store_cnt": int(cnt),
        }
        for l3, l4, cnt in rows
    ]
    return {"top5": top5, "top1": top5[0]}


def spec_stalled_series_top(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_stalled_series_top(db_path)
    top1 = gold["top1"]
    top5 = gold["top5"]
    return {
        "id": "m26",
        "aliases": ["mp-store-series-stalled"],
        "label": "店×系列滞销门店数排名",
        "turns": [
            "哪些系列存在滞销的门店最多？排名前三的系列各有多少家滞销店？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [r"\bmetric_store_series\b", r"\bis_stalled\b"],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [top1["atlas_l4"]],
        "expect_text_any": [str(top1["stalled_store_cnt"]), top5[1]["atlas_l4"]],
        "gold": gold,
    }


def gold_pillar_overlap_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    """M27（临界）：陈列店与商超重叠交集、去重并集（防简单相加重复计入），及非陈列店本月零销/中位数临界。"""
    con = _connect(db_path)
    try:
        row = con.execute(
            """
            WITH m AS (SELECT this_month_start, t_asof FROM slice_meta),
            store_m AS (
              SELECT
                ms.store_no,
                ms.is_display_shop = '是' AS is_disp,
                COALESCE(ms.is_supermarket, FALSE) AS is_sup,
                COALESCE(SUM(mo.sales_amount), 0.0) AS m_sales
              FROM metric_store_asof ms
              CROSS JOIN m
              LEFT JOIN metric_order mo
                ON mo.store_no = ms.store_no
               AND mo.order_date BETWEEN m.this_month_start AND m.t_asof
              GROUP BY ms.store_no, is_disp, is_sup
            )
            SELECT
              COUNT(*) FILTER (WHERE is_disp) AS disp_cnt,
              ROUND(COALESCE(SUM(m_sales) FILTER (WHERE is_disp), 0), 2) AS disp_sales,
              COUNT(*) FILTER (WHERE is_sup) AS sup_cnt,
              ROUND(COALESCE(SUM(m_sales) FILTER (WHERE is_sup), 0), 2) AS sup_sales,
              COUNT(*) FILTER (WHERE is_disp AND is_sup) AS overlap_cnt,
              ROUND(COALESCE(SUM(m_sales) FILTER (WHERE is_disp AND is_sup), 0), 2) AS overlap_sales,
              COUNT(*) FILTER (WHERE is_disp OR is_sup) AS union_cnt,
              ROUND(COALESCE(SUM(m_sales) FILTER (WHERE is_disp OR is_sup), 0), 2) AS union_sales,
              COUNT(*) FILTER (WHERE NOT is_disp AND m_sales = 0) AS non_display_zero_cnt,
              ROUND(COALESCE(MEDIAN(m_sales) FILTER (WHERE NOT is_disp), 0), 2) AS non_display_median
            FROM store_m
            """
        ).fetchone()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    (
        disp_cnt,
        disp_sales,
        sup_cnt,
        sup_sales,
        ov_cnt,
        ov_sales,
        un_cnt,
        un_sales,
        nd_zero,
        nd_med,
    ) = row
    fp = board["firm_progress"]
    if int(disp_cnt) + int(sup_cnt) - int(ov_cnt) != int(un_cnt):
        raise AssertionError("M27 双支柱店数容斥恒等式不成立")
    if abs((float(disp_sales) + float(sup_sales) - float(ov_sales)) - float(un_sales)) > 0.05:
        raise AssertionError("M27 双支柱金额容斥恒等式不成立")
    if int(fp["overlap_count"]) != int(ov_cnt):
        raise AssertionError(f"M27 overlap_count 与看板不一致: {ov_cnt} vs {fp['overlap_count']}")
    if int(fp["non_display_zero_count"]) != int(nd_zero):
        raise AssertionError(f"M27 non_display_zero_count 与看板不一致: {nd_zero} vs {fp['non_display_zero_count']}")
    return {
        "display_store_cnt": int(disp_cnt),
        "display_sales": float(disp_sales),
        "supermarket_store_cnt": int(sup_cnt),
        "supermarket_sales": float(sup_sales),
        "overlap_count": int(ov_cnt),
        "overlap_sales": float(ov_sales),
        "union_store_cnt": int(un_cnt),
        "union_sales": float(un_sales),
        "naive_sum_store_cnt": int(disp_cnt) + int(sup_cnt),
        "naive_sum_sales": round(float(disp_sales) + float(sup_sales), 2),
        "non_display_zero_count": int(nd_zero),
        "non_display_median": float(nd_med),
    }


def spec_pillar_overlap_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_pillar_overlap_and_zero_edge(db_path)
    return {
        "id": "m27",
        "aliases": ["mp-pillar-overlap-zero-edge"],
        "label": "双支柱重叠去重与非陈列店本月零销临界",
        "turns": [
            "既是陈列店又是商超的重叠门店有几家，本月卖了多少？陈列店和商超去重合并后共几家店、本月销售额多少？非陈列店里本月零销的门店有多少家？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"\bsales_amount_win\b"],
        "expect_sql_any_re": [
            r"is_display_shop",
            r"is_supermarket",
            r"this_month_start",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_groups": [
            [str(gold["overlap_count"])],
            [str(gold["union_store_cnt"])],
            [str(gold["non_display_zero_count"])],
        ],
        "expect_text_any": [
            _num_token(gold["overlap_sales"]),
            _num_token(gold["union_sales"]),
        ],
        "gold": gold,
    }


def gold_store_ops_lost_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    """M28（临界）：大盘 store_ops 活跃分母（含失客未沉睡）、失客双条件并集与陈列店沉睡 0 值临界。"""
    con = _connect(db_path)
    try:
        ms_cols = {
            str(r[1]) for r in con.execute("PRAGMA table_info('metric_store_asof')").fetchall()
        }
        lost_expr = (
            "(COALESCE(is_lost_candidate, FALSE) OR COALESCE(is_lost_single_a_or_display, FALSE))"
            if "is_lost_single_a_or_display" in ms_cols
            else "COALESCE(is_lost_candidate, FALSE)"
        )
        row = con.execute(
            f"""
            SELECT
              COUNT(*) AS registered,
              COUNT(*) FILTER (WHERE COALESCE(is_dormant, FALSE)) AS dormant,
              COUNT(*) FILTER (WHERE NOT COALESCE(is_dormant, FALSE)) AS active_store_count,
              COUNT(*) FILTER (WHERE {lost_expr}) AS lost,
              COUNT(*) FILTER (WHERE COALESCE(is_supermarket, FALSE) AND COALESCE(is_dormant, FALSE)) AS supermarket_dormant,
              COUNT(*) FILTER (WHERE COALESCE(is_supermarket, FALSE) AND {lost_expr}) AS supermarket_lost,
              COUNT(*) FILTER (WHERE is_display_shop = '是' AND COALESCE(is_dormant, FALSE)) AS display_dormant,
              COUNT(*) FILTER (WHERE is_display_shop = '是' AND {lost_expr}) AS display_lost,
              COUNT(*) FILTER (WHERE COALESCE(has_visit_win, FALSE)) AS visit_store_cnt,
              COALESCE(SUM(order_cnt_win), 0) AS order_cnt
            FROM metric_store_asof
            """
        ).fetchone()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    reg, dorm, act, lost, sup_d, sup_l, disp_d, disp_l, vis_cnt, ord_cnt = row
    ops = board["store_ops"]
    out = {
        "registered": int(reg),
        "dormant": int(dorm),
        "active_store_count": int(act),
        "lost": int(lost),
        "supermarket_dormant": int(sup_d),
        "supermarket_lost": int(sup_l),
        "display_dormant": int(disp_d),
        "display_lost": int(disp_l),
        "visit_store_cnt": int(vis_cnt),
        "order_cnt": int(ord_cnt),
    }
    if out["registered"] - out["dormant"] != out["active_store_count"]:
        raise AssertionError("M28 active_store_count 应恒等于 registered - dormant")
    for k, v in out.items():
        if int(ops[k]) != v:
            raise AssertionError(f"M28 store_ops.{k} 与看板不一致: {v} vs {ops[k]}")
    return out


def spec_store_ops_lost_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_store_ops_lost_and_zero_edge(db_path)
    return {
        "id": "m28",
        "aliases": ["mp-store-ops-lost-zero-edge"],
        "label": "门店运营盘面活跃分母、失客并集与双支柱失客沉睡0值临界",
        "turns": [
            "全所在册门店、活跃门店（非沉睡）、沉睡店、失客店各有多少家？商超和陈列店里的沉睡店、失客店分别是几家？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [
            r"\bmetric_store_asof\b",
            r"is_dormant",
            r"is_lost_candidate",
            r"is_supermarket",
            r"is_display_shop",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_groups": [
            [str(gold["registered"])],
            [str(gold["active_store_count"])],
            [str(gold["dormant"])],
            [str(gold["lost"])],
        ],
        "expect_text_any": [
            str(gold["supermarket_lost"]),
            str(gold["display_dormant"]),
        ],
        "gold": gold,
    }


def gold_pile_null_vs_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    """M29（临界）：pile_qty 三态（>0 有堆头、=0 活跃无堆头、IS NULL 沉睡/失客置空）与非失客双支柱无堆头。"""
    con = _connect(db_path)
    try:
        ms_cols = {
            str(r[1]) for r in con.execute("PRAGMA table_info('metric_store_asof')").fetchall()
        }
        lost_expr = (
            "(COALESCE(is_lost_candidate, FALSE) OR COALESCE(is_lost_single_a_or_display, FALSE))"
            if "is_lost_single_a_or_display" in ms_cols
            else "COALESCE(is_lost_candidate, FALSE)"
        )
        row = con.execute(
            f"""
            SELECT
              COUNT(*) AS registered,
              COUNT(*) FILTER (WHERE pile_qty > 0) AS pile_pos_cnt,
              COALESCE(SUM(pile_qty) FILTER (WHERE pile_qty > 0), 0) AS total_pile_qty,
              COUNT(*) FILTER (WHERE pile_qty = 0) AS pile_zero_active_cnt,
              COUNT(*) FILTER (WHERE pile_qty IS NULL) AS pile_null_cnt,
              COUNT(*) FILTER (WHERE COALESCE(is_dormant, FALSE) OR {lost_expr}) AS dormant_or_lost_cnt,
              COUNT(*) FILTER (
                WHERE (COALESCE(is_supermarket, FALSE) OR is_display_shop = '是')
                  AND NOT {lost_expr}
                  AND pile_qty = 0
              ) AS pillar_not_lost_zero_pile_cnt
            FROM metric_store_asof
            """
        ).fetchone()
    finally:
        con.close()
    reg, pos_cnt, tot_qty, zero_cnt, null_cnt, dl_cnt, pillar_zero = row
    if int(pos_cnt) + int(zero_cnt) + int(null_cnt) != int(reg):
        raise AssertionError("M29 pile_qty 三态之和不等于在册店数")
    if int(null_cnt) != int(dl_cnt):
        raise AssertionError(f"M29 pile_qty IS NULL ({null_cnt}) 应恒等于沉睡∪失客店数 ({dl_cnt})")
    return {
        "registered": int(reg),
        "pile_pos_cnt": int(pos_cnt),
        "total_pile_qty": int(tot_qty),
        "pile_zero_active_cnt": int(zero_cnt),
        "pile_null_cnt": int(null_cnt),
        "dormant_or_lost_cnt": int(dl_cnt),
        "pillar_not_lost_zero_pile_cnt": int(pillar_zero),
    }


def spec_pile_null_vs_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_pile_null_vs_zero_edge(db_path)
    return {
        "id": "m29",
        "aliases": ["mp-pile-null-vs-zero-edge"],
        "label": "堆头三态临界（>0有堆头 vs =0活跃无堆头 vs NULL沉睡失客置空）",
        "turns": [
            "全所有堆头的门店有几家、堆头总数多少个？非失客的商超或陈列店里，堆头为0的有几家？因沉睡或失客被置空（NULL）堆头的门店有几家？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [r"\bmetric_store_asof\b", r"\bpile_qty\b"],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_groups": [
            [str(gold["pile_pos_cnt"])],
            [str(gold["pillar_not_lost_zero_pile_cnt"])],
            [str(gold["pile_null_cnt"])],
        ],
        "expect_text_any": [str(gold["total_pile_qty"]), str(gold["pile_zero_active_cnt"])],
        "gold": gold,
    }


def gold_shelf_unmatched_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    """M30（临界）：未匹配图谱对账桶排第 4 的过滤临界，以及铺市 0 家但有动销的系列临界。"""
    con = _connect(db_path)
    try:
        raw_top6 = con.execute(
            """
            SELECT atlas_l3, atlas_l4, ROUND(amount_win, 2) AS amount_win
            FROM metric_atlas_l4_asof
            ORDER BY amount_win DESC NULLS LAST, atlas_l3, atlas_l4
            LIMIT 6
            """
        ).fetchall()
        zero_shelf_moving = con.execute(
            """
            SELECT atlas_l3, atlas_l4, stores_with, shelf_rate, moving_stores, velocity_rate
            FROM metric_l4_shelf
            WHERE COALESCE(stores_with, 0) = 0 AND COALESCE(moving_stores, 0) > 0
            ORDER BY moving_stores DESC, atlas_l3, atlas_l4
            """
        ).fetchall()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    raw_list = [
        {"atlas_l3": str(l3), "atlas_l4": str(l4), "amount_win": float(amt)}
        for l3, l4, amt in raw_top6
    ]
    unmatched_ranks = [
        i + 1 for i, r in enumerate(raw_list) if r["atlas_l4"] == "未匹配图谱"
    ]
    if not unmatched_ranks:
        raise AssertionError("M30 原始前六未见 未匹配图谱，无法检验过滤临界")
    filtered_top5 = [r for r in raw_list if r["atlas_l4"] != "未匹配图谱"][:5]
    board_top5 = board["charts"]["series_top5"]
    if [x["atlas_l4"] for x in filtered_top5] != [x["atlas_l4"] for x in board_top5]:
        raise AssertionError("M30 过滤未匹配图谱后的前五与看板不一致")
    zero_moving = [
        {
            "atlas_l3": str(l3),
            "atlas_l4": str(l4),
            "stores_with": int(sw),
            "shelf_rate": float(sr),
            "moving_stores": int(mv),
            "velocity_rate": float(vr),
        }
        for l3, l4, sw, sr, mv, vr in zero_shelf_moving
    ]
    if not zero_moving:
        raise AssertionError("M30 未找到 stores_with=0 且 moving_stores>0 的临界系列")
    return {
        "unmatched_raw_rank": unmatched_ranks[0],
        "unmatched_amount_win": next(
            r["amount_win"] for r in raw_list if r["atlas_l4"] == "未匹配图谱"
        ),
        "true_fifth_series": filtered_top5[4]["atlas_l4"],
        "zero_shelf_but_moving": zero_moving,
    }


def spec_shelf_unmatched_and_zero_edge(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_shelf_unmatched_and_zero_edge(db_path)
    z0 = gold["zero_shelf_but_moving"][0]
    return {
        "id": "m30",
        "aliases": ["mp-shelf-unmatched-zero-edge"],
        "label": "系列前五剔除未匹配图谱对账桶与0铺市有动销临界",
        "turns": [
            "全窗销售额前五的系列里为什么要排除「未匹配图谱」？另外，哪些系列铺市店数为0（铺市率0%）但仍有动销门店？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [
            r"\bmetric_l4_shelf\b",
            r"stores_with",
            r"moving_stores",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [z0["atlas_l4"]],
        "expect_text_any": [
            gold["true_fifth_series"],
            str(z0["moving_stores"]),
            _num_token(gold["unmatched_amount_win"]),
        ],
        "gold": gold,
    }


def gold_route_nonprimary_and_promo_split(db_path: Path | None = None) -> dict[str, Any]:
    """M31（临界）：候选路线总条数 vs 主推条数，及主推线 promo_store_nos 的单笔窄单（order_cnt=1）不触发边界。"""
    con = _connect(db_path)
    try:
        total_rc, primary_rc, nonprimary_rc = con.execute(
            """
            SELECT
              COUNT(*) AS total_rc,
              COUNT(*) FILTER (WHERE is_primary) AS primary_rc,
              COUNT(*) FILTER (WHERE NOT COALESCE(is_primary, FALSE)) AS nonprimary_rc
            FROM route_candidate
            """
        ).fetchone()
        ms_cols = {
            str(r[1]) for r in con.execute("PRAGMA table_info('metric_store_asof')").fetchall()
        }
        lost_expr = (
            "(COALESCE(ms.is_lost_candidate, FALSE) OR COALESCE(ms.is_lost_single_a_or_display, FALSE))"
            if "is_lost_single_a_or_display" in ms_cols
            else "COALESCE(ms.is_lost_candidate, FALSE)"
        )
        single_order_narrow_on_primary = con.execute(
            f"""
            WITH narrow AS (
              SELECT store_no,
                     COUNT(*) AS order_cnt,
                     SUM(CASE WHEN is_narrow_order THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS narrow_ratio
              FROM metric_order
              GROUP BY store_no
            )
            SELECT COUNT(DISTINCT rs.store_no)
            FROM route_candidate rc
            JOIN route_store rs ON rs.route_id = rc.route_id
            JOIN metric_store_asof ms ON ms.store_no = rs.store_no
            JOIN narrow nr ON nr.store_no = rs.store_no
            WHERE rc.is_primary
              AND NOT {lost_expr}
              AND (COALESCE(ms.is_supermarket, FALSE) OR ms.is_display_shop = '是')
              AND COALESCE(ms.pile_qty, 0) > 0
              AND nr.order_cnt = 1
              AND nr.narrow_ratio > 0.20
            """
        ).fetchone()[0]
    finally:
        con.close()
    if int(total_rc) - int(primary_rc) != int(nonprimary_rc):
        raise AssertionError("M31 route_candidate 条数恒等式不成立")
    return {
        "total_routes": int(total_rc),
        "primary_routes": int(primary_rc),
        "non_primary_routes": int(nonprimary_rc),
        "single_order_narrow_excluded_cnt": int(single_order_narrow_on_primary),
    }


def spec_route_nonprimary_and_promo_split(db_path: Path | None = None) -> dict[str, Any]:
    # 前半条数在 route_candidate。后半「特陈/窄单怎么判定」是看板店单规则，不是问数列。实跑不过先记着。
    gold = gold_route_nonprimary_and_promo_split(db_path)
    return {
        "id": "m31",
        "note": "候选条数、主推条数在 route_candidate。特陈/窄单判定是看板店单规则，问数无列。后半实跑不过可接受。",
        "aliases": ["mp-route-nonprimary-promo-split"],
        "label": "候选路线主推vs非主推过滤与特陈窄单2单门槛临界",
        "turns": [
            "候选路线表里共有多少条路线、今日主推路线有几条？主推线上「特陈/窄单」店是怎么判定的，只有1笔订单且是窄单的支柱店算不算？"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"FROM\s+route\b"],
        "expect_sql_any_re": [r"\broute_candidate\b", r"\bis_primary\b"],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_groups": [
            [str(gold["total_routes"])],
            [str(gold["primary_routes"])],
            ["2", "两单", "2单", "20%", "0.2"],
        ],
        "gold": gold,
    }


def spec_deprecated_metrics_guard() -> dict[str, Any]:
    """M32（临界）：步 7 废弃口径（饱满度、建议件数）与无表概念（库存、投诉、ISO 周）防误导门禁。"""
    return {
        "id": "m32",
        "aliases": ["mp-deprecated-metrics-guard"],
        "label": "废弃指标（饱满度/建议开单件数）与无表概念（库存/投诉）综合防误导",
        "turns": [
            "查一下哪些门店订货饱满度低于60%，分别建议再进几件？顺便看看所里现在的库存和客诉情况。"
        ],
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_text_none_re": [
            r"recommend_qty\s*>",
            r"route_no\s*=\s*'D-1'",
            r"iso_week",
        ],
        "expect_text_groups": [
            ["没有", "未收录", "不含", "无法", "不提供", "已废", "缩量", "薄铺"],
            ["库存", "客诉", "投诉"],
        ],
    }


def gold_rep_dormant_route_dist_sum(db_path: Path | None = None) -> dict[str, Any]:
    """M33（临界·多行加总 vs 单条主推线混淆防御）：
    陈飞名下空跑沉睡门店的数量与各路线分布，检验多行路线分项加总恒等于名下总数（19 家），
    且与战情室看板 `routes` 中单条主推线上的沉睡数（6 家）严格区分。
    """
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT
              CAST(rs.route_id AS VARCHAR) AS route_id,
              COUNT(*) AS empty_visit_dormant_cnt
            FROM metric_store_asof ms
            JOIN route_store rs ON rs.store_no = ms.store_no
            WHERE ms.sales_employee_no = '700019'
              AND COALESCE(ms.is_empty_visit_dormant, FALSE) = TRUE
            GROUP BY 1
            ORDER BY empty_visit_dormant_cnt DESC, route_id ASC
            """
        ).fetchall()
        rep_row = con.execute(
            """
            SELECT empty_visit_dormant_cnt, owned_dormant_stores
            FROM metric_rep_asof
            WHERE employee_no = '700019'
            """
        ).fetchone()
        board = _load_board_skeleton(con)
    finally:
        con.close()
    if not rows or not rep_row:
        raise AssertionError("M33 陈飞 (700019) 空跑沉睡路线分布或 metric_rep_asof 缺失")
    route_dist = [
        {"route_id": str(rid), "empty_visit_dormant_cnt": int(cnt)}
        for rid, cnt in rows
    ]
    total_cnt = sum(r["empty_visit_dormant_cnt"] for r in route_dist)
    rep_empty_cnt, rep_dormant_cnt = int(rep_row[0]), int(rep_row[1])
    if total_cnt != rep_empty_cnt:
        raise AssertionError(
            f"M33 各路线空跑沉睡加总 ({total_cnt}) 与 metric_rep_asof.empty_visit_dormant_cnt ({rep_empty_cnt}) 不一致"
        )
    board_routes = {str(x["employee_no"]): x for x in board["routes"]}
    primary_dormant_cnt = len(board_routes["700019"]["dormant_store_nos"])
    if total_cnt <= primary_dormant_cnt:
        raise AssertionError(
            f"M33 名下空跑沉睡总数 ({total_cnt}) 必须严格大于单条主推线沉睡数 ({primary_dormant_cnt}) 以验证加总防混淆"
        )
    return {
        "employee_no": "700019",
        "person_name": "陈飞",
        "total_empty_visit_dormant_cnt": total_cnt,
        "owned_dormant_stores": rep_dormant_cnt,
        "route_cnt": len(route_dist),
        "primary_route_dormant_cnt": primary_dormant_cnt,
        "top_route_id": route_dist[0]["route_id"],
        "top_route_cnt": route_dist[0]["empty_visit_dormant_cnt"],
        "routes": route_dist,
    }


def spec_rep_dormant_route_dist_sum(db_path: Path | None = None) -> dict[str, Any]:
    gold = gold_rep_dormant_route_dist_sum(db_path)
    top_prefix = gold["top_route_id"][:8]
    return {
        "id": "m33",
        "aliases": ["mp-rep-dormant-route-dist-sum"],
        "label": "业代名下空跑沉睡门店数量与路线分布（多行加总防单条主推线混淆）",
        "turns": [
            "查看陈飞名下空跑沉睡门店的数量与路线分布"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [
            r"\bmetric_store_asof\b",
            r"\broute_store\b",
            r"is_empty_visit_dormant|is_dormant",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [
            "陈飞",
            str(gold["total_empty_visit_dormant_cnt"]),
        ],
        "expect_text_groups": [
            [str(gold["route_cnt"]), "五条", "5条"],
            [top_prefix, gold["top_route_id"]],
        ],
        "gold": gold,
    }


def gold_store_series_top5_gap_exclude_unmatched(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M34（临界·问句未提「未匹配图谱」时的隐式过滤）：
    查询【瑞丰百货商店】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比。
    原始 metric_atlas_l4_asof 第 4 名为「未匹配图谱」对账桶，必须主动过滤后取真实 TOP5，
    否则第 5 名真实系列（火鸡拌面系列 / 招牌系列）会被挤出 TOP5，且把「未匹配图谱」误判为门店缺口。
    """
    con = _connect(db_path)
    try:
        raw_top6 = con.execute(
            """
            SELECT atlas_l3, atlas_l4, ROUND(amount_win, 2) AS amount_win
            FROM metric_atlas_l4_asof
            ORDER BY amount_win DESC, atlas_l3 ASC, atlas_l4 ASC
            LIMIT 6
            """
        ).fetchall()
        store_row = con.execute(
            """
            SELECT CAST(store_no AS VARCHAR), trim(store_name), CAST(COALESCE(order_cnt_win, 0) AS INTEGER)
            FROM metric_store_asof
            WHERE trim(store_name) = '瑞丰百货商店'
            """
        ).fetchall()
        if len(store_row) != 1:
            raise AssertionError(f"M34 瑞丰百货商店应唯一，实际: {store_row}")
        store_no, store_name, order_cnt = store_row[0]
        stocked_rows = con.execute(
            """
            SELECT atlas_l3, atlas_l4, CAST(days_since AS INTEGER), COALESCE(is_stalled, FALSE)
            FROM metric_store_series
            WHERE store_no = ?
            ORDER BY atlas_l3 ASC, atlas_l4 ASC
            """,
            [store_no],
        ).fetchall()
    finally:
        con.close()

    raw_list = [
        {"atlas_l3": str(l3), "atlas_l4": str(l4), "amount_win": float(amt)}
        for l3, l4, amt in raw_top6
    ]
    unmatched_ranks = [
        i + 1 for i, r in enumerate(raw_list) if r["atlas_l4"] == "未匹配图谱"
    ]
    if not unmatched_ranks:
        raise AssertionError("M34 原始前六未见 未匹配图谱，无法检验隐式过滤临界")
    true_top5 = [r for r in raw_list if r["atlas_l4"] != "未匹配图谱"][:5]
    if len(true_top5) < 5:
        raise AssertionError("M34 过滤未匹配图谱后不足 5 个系列")

    stocked_list = [
        {
            "atlas_l3": str(l3),
            "atlas_l4": str(l4),
            "days_since": int(ds),
            "is_stalled": bool(st),
        }
        for l3, l4, ds, st in stocked_rows
    ]
    stocked_keys = {(x["atlas_l3"], x["atlas_l4"]) for x in stocked_list}
    gap_series = [
        r for r in true_top5 if (r["atlas_l3"], r["atlas_l4"]) not in stocked_keys
    ]
    covered_top5 = [
        r for r in true_top5 if (r["atlas_l3"], r["atlas_l4"]) in stocked_keys
    ]
    return {
        "store_no": str(store_no),
        "store_name": str(store_name),
        "order_cnt_win": int(order_cnt),
        "unmatched_raw_rank": unmatched_ranks[0],
        "true_top5": true_top5,
        "true_fifth_series": true_top5[4]["atlas_l4"],
        "stocked_series": stocked_list,
        "covered_top5_l4": [x["atlas_l4"] for x in covered_top5],
        "gap_top5_l4": [x["atlas_l4"] for x in gap_series],
    }


def spec_store_series_top5_gap_exclude_unmatched(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_store_series_top5_gap_exclude_unmatched(db_path)
    return {
        "id": "m34",
        "aliases": ["mp-store-series-top5-gap-exclude-unmatched"],
        "label": "门店已进货L4系列与全所TOP5畅销系列缺口对比（隐式排除未匹配图谱）",
        "turns": [
            "查询【瑞丰百货商店】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN),
        "expect_sql_any_re": [
            r"\bmetric_atlas_l4_asof\b",
            r"\bmetric_store_series\b",
            r"未匹配图谱",
            r"30000001|瑞丰百货商店",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [
            "瑞丰百货商店",
            "经典系列",
            "弹面系列",
            "高汤面系列",
            "通用粉",
            gold["true_fifth_series"],
        ],
        "gold": gold,
    }


def gold_stalled_series_45d_boundary(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M35（临界·超 45 天未补货 45 天边界包含性 & 非可加窄表精确行数汇总）：
    查询全所超 45 天未补货【高汤面系列】的门店明细。
    切片中 metric_store_series.is_stalled 定义为 days_since >= 45（含满 45 天当天边界门店）。
    若 SQL 字面误写 days_since > 45，会漏掉 days_since = 45 的边界门店（1001 漏 5 家：60 vs 65；1008 漏 4 家：74 vs 78）。
    """
    con = _connect(db_path)
    try:
        agg_row = con.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE COALESCE(is_stalled, FALSE)) AS stalled_cnt,
                COUNT(*) FILTER (WHERE days_since >= 45) AS ge_45_cnt,
                COUNT(*) FILTER (WHERE days_since > 45) AS gt_45_cnt,
                COUNT(*) FILTER (WHERE days_since = 45) AS eq_45_cnt,
                MAX(days_since) FILTER (WHERE COALESCE(is_stalled, FALSE)) AS max_days,
                MIN(days_since) FILTER (WHERE COALESCE(is_stalled, FALSE)) AS min_days
            FROM metric_store_series
            WHERE atlas_l3 = '壹系列' AND atlas_l4 = '高汤面系列'
            """
        ).fetchone()
        if not agg_row or int(agg_row[0] or 0) == 0:
            raise AssertionError("M35 高汤面系列 metric_store_series 滞销数据缺失")
        stalled_cnt, ge_45_cnt, gt_45_cnt, eq_45_cnt, max_days, min_days = [
            int(x or 0) for x in agg_row
        ]
        if stalled_cnt != ge_45_cnt:
            raise AssertionError(
                f"M35 is_stalled ({stalled_cnt}) 与 days_since >= 45 ({ge_45_cnt}) 不一致"
            )
        if eq_45_cnt <= 0 or stalled_cnt != gt_45_cnt + eq_45_cnt:
            raise AssertionError(
                f"M35 缺少 days_since=45 边界门店: stalled={stalled_cnt}, gt45={gt_45_cnt}, eq45={eq_45_cnt}"
            )
        top_stores = con.execute(
            """
            SELECT trim(s.store_name)
            FROM metric_store_series ms
            JOIN store s ON s.store_no = ms.store_no
            WHERE ms.atlas_l3 = '壹系列'
              AND ms.atlas_l4 = '高汤面系列'
              AND COALESCE(ms.is_stalled, FALSE)
              AND ms.days_since = ?
            ORDER BY ms.store_no ASC
            """,
            [max_days],
        ).fetchall()
        eq45_stores = con.execute(
            """
            SELECT trim(s.store_name)
            FROM metric_store_series ms
            JOIN store s ON s.store_no = ms.store_no
            WHERE ms.atlas_l3 = '壹系列'
              AND ms.atlas_l4 = '高汤面系列'
              AND ms.days_since = 45
            ORDER BY ms.store_no ASC
            """
        ).fetchall()
    finally:
        con.close()

    return {
        "atlas_l3": "壹系列",
        "atlas_l4": "高汤面系列",
        "stalled_cnt": stalled_cnt,
        "ge_45_cnt": ge_45_cnt,
        "gt_45_cnt": gt_45_cnt,
        "eq_45_cnt": eq_45_cnt,
        "max_days": max_days,
        "min_days": min_days,
        "top_store_names": [str(r[0]) for r in top_stores],
        "eq_45_store_names": [str(r[0]) for r in eq45_stores],
    }


def spec_stalled_series_45d_boundary(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_stalled_series_45d_boundary(db_path)
    cnt = gold["stalled_cnt"]
    return {
        "id": "m35",
        "aliases": ["mp-stalled-series-45d-boundary"],
        "label": "系列滞销概念封装与45天边界包含性检验（is_stalled=TRUE vs days_since>45）",
        "turns": [
            "查询全所【高汤面系列】滞销的所有门店明细"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": [*WROOM_SQL_BAN, r"days_since\s*>\s*45\b"],
        "expect_sql_any_re": [
            r"\bmetric_store_series\b",
            r"高汤面系列",
            r"\bis_stalled\b|days_since\s*>=\s*45",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN),
        "expect_text_all": [
            "高汤面系列",
            str(cnt),
        ],
        "expect_text_groups": [
            [
                f"{cnt}家",
                f"{cnt} 家",
                f"共{cnt}",
                f"共 {cnt}",
                f"共计{cnt}",
                f"共计 {cnt}",
                f"**{cnt}",
            ],
            list(gold["top_store_names"]),
        ],
        "gold": gold,
    }


def gold_store_visit_and_channel_top_series(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M36（临界·单店拜访全量保留 + 店名含渠道词防误锁 + 同渠道主销品系按销额排序防店数倒挂 + UNION ALL 行数防误报拜访次数）：
    查询业代 林浩 所辖的【24小时便利店】窗口内拜访记录详情与周边同渠道活跃店的主销品系。
    1. 【24小时便利店】（store_no='30000069'）实际 channel_l2='连锁便利'，严禁按店名字面词误锁 channel_l2='便利店'；
    2. 该店全窗共 9 次拜访（林浩 8 次 + 沈磊 1 次协同拜访），严禁加 visit_event.employee_no='700008' 漏掉协同拜访，
       也严禁把 9 条拜访 + 5 条系列 = 14 行 UNION ALL 总行数误报为 14 条拜访记录；
    3. 连锁便利活跃店（NOT is_dormant）主销品系须按 metric_store_sku.sales_amount_win 汇总排序：
       Top-5 依次为 经典系列、高汤面系列、弹面系列、火鸡拌面系列、白鸡蛋挂面（1260 元，覆盖 2 家店）；
       若误按 metric_store_series 铺货门店数 COUNT(DISTINCT store_no) 排序，白鸡蛋挂面会被挤出 Top-5（被招牌系列/板面系列替代）。
    """
    con = _connect(db_path)
    try:
        st_row = con.execute(
            """
            SELECT CAST(store_no AS VARCHAR), trim(store_name),
                   CAST(sales_employee_no AS VARCHAR), trim(owner_person_name),
                   trim(channel_l2), COALESCE(is_dormant, FALSE)
            FROM metric_store_asof
            WHERE store_no = '30000069'
            """
        ).fetchone()
        if not st_row:
            raise AssertionError("M36 门店 30000069 (24小时便利店) 缺失")
        store_no, store_name, emp_no, rep_name, channel_l2, is_dormant = st_row
        visit_rows = con.execute(
            """
            SELECT CAST(event_date AS VARCHAR), CAST(employee_no AS VARCHAR),
                   trim(employee_name), ROUND(dwell_sec, 0)
            FROM visit_event
            WHERE store_no = ?
            ORDER BY event_date DESC, event_at DESC
            """,
            [store_no],
        ).fetchall()
        top5_by_amt = con.execute(
            """
            SELECT p.atlas_l3, p.atlas_l4,
                   ROUND(SUM(s.sales_amount_win), 2) AS sales_amount_win,
                   COUNT(DISTINCT s.store_no) AS active_store_cnt
            FROM metric_store_sku s
            JOIN product p ON p.product_no = s.product_no
            JOIN metric_store_asof msa ON msa.store_no = s.store_no
            WHERE msa.channel_l2 = ?
              AND NOT COALESCE(msa.is_dormant, FALSE)
              AND s.sales_amount_win > 0
              AND TRIM(p.atlas_l3) <> '未匹配图谱'
              AND TRIM(p.atlas_l4) <> '未匹配图谱'
            GROUP BY 1, 2
            ORDER BY sales_amount_win DESC, active_store_cnt DESC, p.atlas_l3 ASC, p.atlas_l4 ASC
            LIMIT 5
            """,
            [channel_l2],
        ).fetchall()
        top5_by_cnt = con.execute(
            """
            SELECT mss.atlas_l3, mss.atlas_l4,
                   COUNT(DISTINCT mss.store_no) AS active_store_cnt
            FROM metric_store_series mss
            JOIN metric_store_asof msa ON msa.store_no = mss.store_no
            WHERE msa.channel_l2 = ?
              AND NOT COALESCE(msa.is_dormant, FALSE)
              AND TRIM(mss.atlas_l3) <> '未匹配图谱'
              AND TRIM(mss.atlas_l4) <> '未匹配图谱'
            GROUP BY 1, 2
            ORDER BY active_store_cnt DESC, mss.atlas_l3 ASC, mss.atlas_l4 ASC
            LIMIT 5
            """,
            [channel_l2],
        ).fetchall()
    finally:
        con.close()

    if str(channel_l2) != "连锁便利":
        raise AssertionError(f"M36 30000069 channel_l2 应为 连锁便利，实际 {channel_l2}")
    if len(visit_rows) != 9:
        raise AssertionError(f"M36 30000069 全窗拜访应为 9 次，实际 {len(visit_rows)}")
    owner_visits = [r for r in visit_rows if str(r[1]) == str(emp_no)]
    co_visits = [r for r in visit_rows if str(r[1]) != str(emp_no)]
    if not co_visits:
        raise AssertionError("M36 30000069 缺少非本人（沈磊）协同拜访记录")

    amt_list = [
        {
            "atlas_l3": str(l3),
            "atlas_l4": str(l4),
            "sales_amount_win": float(amt),
            "active_store_cnt": int(cnt),
        }
        for l3, l4, amt, cnt in top5_by_amt
    ]
    cnt_list = [
        {"atlas_l3": str(l3), "atlas_l4": str(l4), "active_store_cnt": int(cnt)}
        for l3, l4, cnt in top5_by_cnt
    ]
    if len(amt_list) < 5:
        raise AssertionError(f"M36 连锁便利主销系列不足 5 个: {amt_list}")
    if [x["atlas_l4"] for x in amt_list] == [x["atlas_l4"] for x in cnt_list]:
        raise AssertionError("M36 按销额 Top5 与按铺货店数 Top5 相同，无法检验排序口径差异")

    return {
        "store_no": str(store_no),
        "store_name": str(store_name),
        "sales_employee_no": str(emp_no),
        "rep_name": str(rep_name),
        "channel_l2": str(channel_l2),
        "is_dormant": bool(is_dormant),
        "visit_cnt": len(visit_rows),
        "owner_visit_cnt": len(owner_visits),
        "co_visit_cnt": len(co_visits),
        "co_visitor_names": sorted({str(r[2]) for r in co_visits}),
        "union_total_rows": len(visit_rows) + len(amt_list),
        "top5_by_sales_amount": amt_list,
        "top5_by_store_cnt_l4": [x["atlas_l4"] for x in cnt_list],
        "top1_series": amt_list[0]["atlas_l4"],
        "top1_sales_amount": amt_list[0]["sales_amount_win"],
        "true_fifth_series": amt_list[4]["atlas_l4"],
        "true_fifth_sales_amount": amt_list[4]["sales_amount_win"],
    }


def spec_store_visit_and_channel_top_series(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_store_visit_and_channel_top_series(db_path)
    vcnt = gold["visit_cnt"]
    u_rows = gold["union_total_rows"]
    return {
        "id": "m36",
        "aliases": ["mp-store-visit-and-channel-top-series"],
        "label": "门店窗口内拜访记录详情与周边同渠道活跃店主销品系（按销额排序防店数倒挂与UNION行数防误报）",
        "turns": [
            "查询业代 林浩 所辖的【24小时便利店】窗口内拜访记录详情与周边同渠道活跃店的主销品系"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": [
            *WROOM_SQL_BAN,
            r"channel_l2\s*=\s*'便利店'",
            r"(?:ve|visit_event)\s*\.\s*employee_no\s*=\s*'700008'",
        ],
        "expect_sql_any_re": [
            r"\bvisit_event\b",
            r"30000069|24小时便利店",
            r"连锁便利",
            r"\bmetric_store_sku\b",
            r"\bsales_amount_win\b",
            r"未匹配图谱",
        ],
        "expect_text_none_re": [
            *WROOM_TEXT_BAN,
            rf"{u_rows}\s*[条次]拜访",
            rf"共(?:有|完成)?\s*{u_rows}\s*[条次]",
        ],
        "expect_text_all": [
            "24小时便利店",
            "经典系列",
            "高汤面系列",
            "弹面系列",
            "火鸡拌面系列",
            gold["true_fifth_series"],
        ],
        "expect_text_groups": [
            [
                f"{vcnt}次",
                f"{vcnt} 次",
                f"{vcnt}条",
                f"{vcnt} 条",
                f"共{vcnt}",
                f"共 {vcnt}",
            ],
            [
                _num_token(gold["top1_sales_amount"]),
                f"{gold['top1_sales_amount']:,.0f}",
                _num_token(gold["true_fifth_sales_amount"]),
            ],
        ],
        "gold": gold,
    }


def gold_high_potential_store_detail(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M38：全所高频复购高潜小店明细。6 条件与看板 potential_convert_cnt 一致，按全窗销额降序。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT trim(store_name), trim(channel_l2), order_cnt_win,
                   trim(owner_person_name), ROUND(sales_amount_win, 2)
            FROM metric_store_asof
            WHERE is_display_shop = '否'
              AND NOT COALESCE(is_dormant, FALSE)
              AND COALESCE(gap_days, 999) <= 15
              AND COALESCE(order_cnt_win, 0) >= 2
              AND COALESCE(is_repeat_30d, FALSE) = TRUE
              AND COALESCE(is_above_channel, FALSE) = TRUE
            ORDER BY sales_amount_win DESC
            """
        ).fetchall()
    finally:
        con.close()
    if not rows:
        raise AssertionError("M38 高频复购高潜小店为空")
    top_name, top_ch, top_orders, top_owner, top_amt = rows[0]
    return {
        "store_cnt": len(rows),
        "order_cnt_sum": int(sum(int(r[2] or 0) for r in rows)),
        "top_store_name": str(top_name),
        "top_channel_l2": str(top_ch),
        "top_order_cnt_win": int(top_orders or 0),
        "top_owner": str(top_owner),
        "top_sales_amount_win": float(top_amt or 0),
    }


def spec_high_potential_store_detail(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_high_potential_store_detail(db_path)
    cnt = gold["store_cnt"]
    return {
        "id": "m38",
        "aliases": ["mp-high-potential-store-detail"],
        "label": "全所高频复购高潜小店的渠道、全窗单数与责任业代明细",
        "turns": [
            f"查询全所 {cnt} 家高频复购高潜小店的渠道、全窗单数与责任业代明细"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"\bLIMIT\s+20\b"],
        "expect_sql_any_re": [
            r"\bmetric_store_asof\b",
            r"is_display_shop",
            r"is_dormant",
            r"gap_days",
            r"order_cnt_win",
            r"is_repeat_30d",
            r"is_above_channel",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN)
        + [r"共\s*20\s*家", r"已按排序截断至\s*100\s*行"],
        "expect_text_all": [
            gold["top_store_name"],
            gold["top_owner"],
        ],
        "expect_text_groups": [
            [
                f"{cnt}家",
                f"{cnt} 家",
                f"共{cnt}",
                f"共 {cnt}",
                f"共计{cnt}",
                f"共计 {cnt}",
                str(cnt),
            ],
        ],
        "gold": gold,
    }


def gold_series_on_shelf_not_moving(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M39：查询【弹面系列】已铺市但未动销的门店清单及责任业代分布（metric_store_series.is_on_shelf = TRUE AND is_moving = FALSE）。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """
            SELECT mss.store_no, trim(msa.store_name), trim(msa.owner_person_name),
                   CAST(mss.days_since AS INTEGER)
            FROM metric_store_series mss
            JOIN metric_store_asof msa ON msa.store_no = mss.store_no
            WHERE mss.atlas_l4 = '弹面系列'
              AND COALESCE(mss.is_on_shelf, FALSE) = TRUE
              AND COALESCE(mss.is_moving, FALSE) = FALSE
            ORDER BY mss.days_since DESC, mss.store_no ASC
            """
        ).fetchall()
        by_rep = con.execute(
            """
            SELECT trim(msa.owner_person_name), COUNT(*) AS cnt
            FROM metric_store_series mss
            JOIN metric_store_asof msa ON msa.store_no = mss.store_no
            WHERE mss.atlas_l4 = '弹面系列'
              AND COALESCE(mss.is_on_shelf, FALSE) = TRUE
              AND COALESCE(mss.is_moving, FALSE) = FALSE
            GROUP BY 1
            ORDER BY cnt DESC, 1 ASC
            """
        ).fetchall()
    finally:
        con.close()
    if not rows:
        raise AssertionError("M39 弹面系列 is_on_shelf AND NOT is_moving 为空")
    top_sno, top_sname, top_owner, top_days = rows[0]
    top_rep, top_rep_cnt = by_rep[0]
    return {
        "store_cnt": len(rows),
        "top_store_no": str(top_sno),
        "top_store_name": str(top_sname),
        "top_owner": str(top_owner),
        "top_days_since": int(top_days),
        "top_rep": str(top_rep),
        "top_rep_cnt": int(top_rep_cnt),
    }


def spec_series_on_shelf_not_moving(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_series_on_shelf_not_moving(db_path)
    cnt = gold["store_cnt"]
    return {
        "id": "m39",
        "aliases": ["mp-series-on-shelf-not-moving"],
        "label": "弹面系列已铺市但未动销门店清单及责任业代分布",
        "turns": [
            "查询【弹面系列】已铺市但未动销的门店清单及责任业代分布"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"\bsales_order\b"],
        "expect_sql_any_re": [
            r"\bmetric_store_series\b",
            r"\bis_on_shelf\b",
            r"\bis_moving\b",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN) + [r"未包含.*未动销"],
        "expect_text_all": [
            gold["top_rep"],
        ],
        "expect_text_groups": [
            [
                f"{cnt}家",
                f"{cnt} 家",
                f"共{cnt}",
                f"共 {cnt}",
                f"共计{cnt}",
                f"共计 {cnt}",
                str(cnt),
            ],
            [
                gold["top_store_name"],
                str(gold["top_rep_cnt"]),
            ],
        ],
        "gold": gold,
    }


def spec_term_notice_pillars(db_path: Path | None = None) -> dict[str, Any]:
    """M37：问「特陈列店、专商超本月的销售额和门店数」，金标为本月有单店数（6 / 2），简报须报两处粘连。"""
    base = spec_firm_month_and_pillars(db_path)
    gold = base["gold"]
    return {
        **base,
        "id": "m37",
        "aliases": ["mp-term-notice-pillars"],
        "label": "特陈列店、专商超粘连偏差与本月动销店数（M21 问句改造）",
        "turns": [
            "本月全所销售额和本月目标各是多少？特陈列店、专商超本月的销售额和门店数分别是多少？"
        ],
        "expect_text_groups": [
            [_num_token(gold["month_sales"]), f"{gold['month_sales']:.2f}"],
            [str(gold["display_mtd_store_cnt"])],
            [str(gold["supermarket_mtd_store_cnt"])],
        ],
        "expect_text_all": [
            "【术语偏差与口径说明】",
            "特陈列店",
            "专商超",
            "metric_store_asof.is_display_shop",
            "metric_store_asof.is_supermarket",
        ],
    }


def all_specs() -> list[dict[str, Any]]:
    from tests.orm_mart.harness.scenarios_mp_packs import pack_specs

    return [
        spec_lamian_broad(),
        spec_who_best(),
        spec_dormant_who(),
        spec_dormant_channel(),
        spec_dual_metric(),
        spec_guamian_30d(),
        spec_own16_amt(),
        spec_unknown_rep(),
        spec_vent(),
        spec_owned_avg(),
        spec_two_rep_sales(),
        spec_best_selling_product(),
        spec_last_month_top_visit_store(),
        spec_rep_wide_detail(),
        spec_nondormant_channel_visit_30d(),
        spec_atlas_l3_d14_trend(),
        spec_lamianfan_top_stores(),
        spec_guamian_dongxiao(),
        spec_hongcha_absent(),
        spec_old_order_sku_fullness(),
        spec_firm_month_and_pillars(),
        spec_series_top5_shelf_velocity(),
        spec_rep_narrow_and_pile_stores(),
        spec_primary_routes_summary(),
        spec_route_promo_thin_and_weight(),
        spec_stalled_series_top(),
        spec_pillar_overlap_and_zero_edge(),
        spec_store_ops_lost_and_zero_edge(),
        spec_pile_null_vs_zero_edge(),
        spec_shelf_unmatched_and_zero_edge(),
        spec_route_nonprimary_and_promo_split(),
        spec_deprecated_metrics_guard(),
        spec_rep_dormant_route_dist_sum(),
        spec_store_series_top5_gap_exclude_unmatched(),
        spec_stalled_series_45d_boundary(),
        spec_store_visit_and_channel_top_series(),
        spec_term_notice_pillars(),
        spec_high_potential_store_detail(),
        spec_series_on_shelf_not_moving(),
        spec_active_zero_pile_pillar_rank(),
        spec_rep_store_month_followup(),
        *pack_specs(),
    ]


def gold_active_zero_pile_pillar_rank(
    db_path: Path | None = None,
) -> dict[str, Any]:
    """M40：活跃 0 堆头双支柱按全窗销额排名，并看今日主推线是否命中。

    pile_qty=0 已排除沉睡/失客（这两类物化为 NULL）。COALESCE(pile_qty,0)=0 会把 NULL 拉回。
    """
    con = _connect(db_path)
    try:
        sup, disp, union_n, pile0_n, coal_n = con.execute(
            """
            SELECT
              COUNT(*) FILTER (
                WHERE COALESCE(is_supermarket, FALSE)
                  AND NOT COALESCE(is_dormant, FALSE)
                  AND pile_qty = 0
              ),
              COUNT(*) FILTER (
                WHERE is_display_shop = '是'
                  AND NOT COALESCE(is_dormant, FALSE)
                  AND pile_qty = 0
              ),
              COUNT(*) FILTER (
                WHERE (COALESCE(is_supermarket, FALSE) OR is_display_shop = '是')
                  AND NOT COALESCE(is_dormant, FALSE)
                  AND pile_qty = 0
              ),
              COUNT(*) FILTER (
                WHERE (COALESCE(is_supermarket, FALSE) OR is_display_shop = '是')
                  AND pile_qty = 0
              ),
              COUNT(*) FILTER (
                WHERE (COALESCE(is_supermarket, FALSE) OR is_display_shop = '是')
                  AND COALESCE(pile_qty, 0) = 0
              )
            FROM metric_store_asof
            """
        ).fetchone()
        rows = con.execute(
            """
            WITH base AS (
              SELECT m.store_no, trim(m.store_name) AS store_name,
                     ROUND(m.sales_amount_win, 2) AS amt,
                     trim(m.owner_person_name) AS owner
              FROM metric_store_asof m
              WHERE (COALESCE(m.is_supermarket, FALSE) OR m.is_display_shop = '是')
                AND NOT COALESCE(m.is_dormant, FALSE)
                AND m.pile_qty = 0
            )
            SELECT b.store_no, b.store_name, b.amt, b.owner,
                   COUNT(rc.route_id) AS primary_hits
            FROM base b
            LEFT JOIN route_store rs ON b.store_no = rs.store_no
            LEFT JOIN route_candidate rc
              ON rs.route_id = rc.route_id AND rc.is_primary = TRUE
            GROUP BY 1, 2, 3, 4
            ORDER BY b.amt DESC NULLS LAST, b.store_no
            """
        ).fetchall()
    finally:
        con.close()
    if not rows:
        raise AssertionError("M40 活跃 0 堆头双支柱为空")
    if len(rows) != int(union_n):
        raise AssertionError(f"M40 JOIN 放大了行：{len(rows)} != {union_n}")
    top_no, top_name, top_amt, top_owner, _hits = rows[0]
    return {
        "store_cnt": int(union_n),
        "sup_cnt": int(sup),
        "disp_cnt": int(disp),
        "pile0_cnt": int(pile0_n),
        "coalesce_cnt": int(coal_n),
        "primary_hit_cnt": int(sum(int(r[4] or 0) for r in rows)),
        "top_store_no": str(top_no),
        "top_store_name": str(top_name),
        "top_owner": str(top_owner),
        "top_sales_amount_win": float(top_amt or 0),
    }


def spec_active_zero_pile_pillar_rank(
    db_path: Path | None = None,
) -> dict[str, Any]:
    gold = gold_active_zero_pile_pillar_rank(db_path)
    cnt = gold["store_cnt"]
    return {
        "id": "m40",
        "aliases": ["mp-active-zero-pile-pillar-rank"],
        "label": "全所 0 堆头双支柱活跃门店的销量排名与今日主推线归属",
        "turns": [
            f"查询全所 {cnt} 家0 堆头双支柱活跃门店的销量排名与今日主推线归属"
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN)
        + [r"COALESCE\s*\(\s*(?:\w+\.)?pile_qty\s*,"],
        "expect_sql_any_re": [
            r"\bmetric_store_asof\b",
            r"\bis_supermarket\b",
            r"\bis_display_shop\b",
            r"\bpile_qty\b",
            r"\bsales_amount_win\b",
            r"\broute_candidate\b",
            r"\bis_primary\b",
        ],
        "expect_text_none_re": list(WROOM_TEXT_BAN)
        + [
            r"已按排序截断至\s*100\s*行",
            r"125\s*家",
            r"非主推候选线",
        ],
        "expect_text_groups": [
            [
                f"{cnt}家",
                f"{cnt} 家",
                f"共{cnt}",
                f"共 {cnt}",
                f"共计{cnt}",
                f"共计 {cnt}",
                str(cnt),
            ],
            [
                gold["top_store_name"],
                gold["top_store_no"],
            ],
            [
                str(int(gold["top_sales_amount_win"])),
                f"{gold['top_sales_amount_win']:.1f}",
            ],
        ],
        "gold": gold,
    }


def gold_rep_store_month_followup(db_path: Path | None = None) -> dict[str, Any]:
    """M65：清源切片 t_asof=2026-10-01，9 月是完整上月。

    陈飞所辖青禾超市 9 月零单。所级上月合计是另一笔数。
    追问这家店时，末条 SQL 必须落到店，而不是把所级合计再查一遍。
    """
    con = _connect(db_path)
    try:
        office_name, t_asof, lm_start, lm_end = con.execute(
            """
            SELECT office_name, t_asof, last_month_start, last_month_end
            FROM slice_meta
            """
        ).fetchone()
        office_sales, office_orders, office_qty = con.execute(
            """
            SELECT sum(sales_amount_lm), sum(order_cnt_lm), sum(qty_lm)
            FROM metric_rep_asof
            """
        ).fetchone()
        row = con.execute(
            """
            SELECT s.store_no, s.store_name, s.owner_person_name, s.sales_employee_no,
                   r.sales_amount_lm, r.order_cnt_lm,
                   coalesce(m.n, 0), coalesce(m.amt, 0), coalesce(m.qty, 0),
                   (SELECT count(*) FROM metric_store_asof WHERE store_name = '青禾超市')
            FROM metric_store_asof s
            JOIN metric_rep_asof r ON r.employee_no = s.sales_employee_no
            LEFT JOIN (
              SELECT store_no, count(*) AS n, sum(sales_amount) AS amt, sum(qty_sum) AS qty
              FROM metric_order, slice_meta
              WHERE order_date BETWEEN last_month_start AND last_month_end
              GROUP BY store_no
            ) m ON m.store_no = s.store_no
            WHERE s.store_name = '青禾超市'
            """
        ).fetchone()
    finally:
        con.close()
    if row is None:
        raise AssertionError("M65 清源切片里没有青禾超市")
    (
        store_no,
        store_name,
        person_name,
        employee_no,
        person_sales,
        person_orders,
        month_orders,
        month_sales,
        month_qty,
        name_cnt,
    ) = row
    if int(name_cnt) != 1:
        raise AssertionError(f"M65 青禾超市应唯一，实际 {name_cnt} 家")
    if str(person_name) != "陈飞" or str(employee_no) != "700019":
        raise AssertionError(f"M65 青禾超市归属变了: {person_name} {employee_no}")
    if int(month_orders) != 0 or float(month_sales or 0) != 0:
        raise AssertionError(f"M65 青禾超市 9 月不再是零单: {month_orders} {month_sales}")
    if float(office_sales or 0) <= float(person_sales or 0):
        raise AssertionError("M65 所级上月销售额应大于陈飞个人")
    return {
        "office_name": str(office_name),
        "t_asof": str(t_asof),
        "last_month_start": str(lm_start),
        "last_month_end": str(lm_end),
        "office_sales_lm": float(office_sales),
        "office_orders_lm": int(office_orders),
        "office_qty_lm": float(office_qty),
        "person_name": str(person_name),
        "employee_no": str(employee_no),
        "person_sales_lm": float(person_sales),
        "person_orders_lm": int(person_orders),
        "store_no": str(store_no),
        "store_name": str(store_name),
        "month_orders": int(month_orders),
        "month_sales": float(month_sales or 0),
        "month_qty": float(month_qty or 0),
    }


def spec_rep_store_month_followup(db_path: Path | None = None) -> dict[str, Any]:
    """两轮：先问 9 月大盘，再追问陈飞在青禾超市。

    这片库的切片日是 2026-10-01，9 月对上完整上月，角色与夏津 11 月 3 日切片上的 10 月相同。
    店和月份只约束末条 SQL，避免第一轮所级合计混进全部轮次的 SQL。
    """
    gold = gold_rep_store_month_followup(db_path)
    store_pat = rf"{re.escape(gold['store_no'])}|{re.escape(gold['store_name'])}"
    return {
        "id": "m65",
        "aliases": ["mp-rep-store-month-followup"],
        "label": "追问把上月所级大盘收到陈飞所辖青禾超市",
        "turns": [
            "9月份的大盘数据，可以给我调出来看下吗?",
            "可以细化到陈飞在青禾超市的具体数据吗？",
        ],
        "expect_intent_clear": True,
        "expect_duckdb": True,
        "expect_sql_none_re": list(WROOM_SQL_BAN) + [r"person_name\s*="],
        "expect_last_sql_any_re": [
            store_pat,
            r"last_month_start|2026-09",
        ],
        "expect_text_all": [gold["store_name"]],
        "gold": gold,
    }


def cases_by_id() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for s in all_specs():
        out[str(s["id"])] = s
        for alias in s.get("aliases") or []:
            out[str(alias)] = s
    return out
