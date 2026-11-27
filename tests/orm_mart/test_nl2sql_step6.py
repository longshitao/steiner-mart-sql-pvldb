"""步 6：本月所额改锁 metric_order，问数消息带上看板店单。"""

from __future__ import annotations

from app.services.orm_intent.board_ask_context import render_board_ask_context
from app.services.orm_intent.preprocess import detect_metric_mart

_PER = [
    {
        "tag": "PER",
        "surface": "陈航远",
        "binds": {"employee_no": "1", "column": "employee_no"},
    }
]
_SHELF = [
    {
        "tag": "METRIC",
        "surface": "铺市率",
        "binds": {"table": "metric_l4_shelf", "column": "shelf_rate"},
    }
]


def test_office_month_amount_locks_metric_order():
    for text in ("本月全所销售额", "所里销量", "大盘销售额"):
        hit = detect_metric_mart(text)
        assert hit["table"] == "metric_order", text
        assert hit["column"] == "sales_amount", text
        assert "this_month_start" in hit["sql_hint"]
        assert "t_asof" in hit["sql_hint"]


def test_named_rep_keeps_rep_table():
    hit = detect_metric_mart("陈航远本月销量", _PER)
    assert hit["table"] == "metric_rep_asof"
    assert hit["column"] == "sales_amount"
    assert "sql_hint" not in hit


def test_board_metric_and_plain_window_stay():
    shelf = detect_metric_mart("本月铺市率", _SHELF)
    assert shelf["table"] == "metric_l4_shelf"
    assert shelf["column"] == "shelf_rate"
    week = detect_metric_mart("近7天销量")
    assert week["table"] == "metric_rep_asof"
    assert week["column"] == "sales_amount"


def test_board_ask_context_keeps_store_lists():
    text = render_board_ask_context(
        {
            "header": {"office_name": "清源县级所"},
            "firm_progress": {"potential_display_cnt": 9, "month_sales": 1},
            "store_ops": {"deep_dormant_ratio": 0.2},
            "charts": {"display_stalled_cnt": 3},
            "routes": [
                {
                    "route_id": "r1",
                    "employee_no": "1",
                    "weight": 10.4,
                    "lost_store_nos": ["a"],
                    "dormant_store_nos": ["b"],
                    "promo_store_nos": ["c", "d"],
                    "thin_store_nos": ["e"],
                    "store_score": 99,
                }
            ],
            "reps": [
                {
                    "employee_no": "1",
                    "person_name": "陈航远",
                    "bottleneck_dimension": "窄单",
                    "qty_sum": 80,
                }
            ],
            "directives": ["废卡片"],
        }
    )
    assert "promo_store_nos" in text
    assert "thin_store_nos" in text
    assert "lost_store_nos" in text
    assert "dormant_store_nos" in text
    assert "不要重算" in text
    assert "各记 1 分" not in text
    assert "potential_display_cnt" not in text
    assert "deep_dormant_ratio" not in text
    assert "display_stalled_cnt" not in text
    assert "废卡片" not in text
    assert "qty_sum" not in text
    assert "store_score" not in text


def test_search_table_schema_no_180_truncation():
    from app.services.orm_schema.search_table_schema import search_table_schema
    from tests.orm_mart.harness.scenarios_mp import MP_DB

    res = search_table_schema(
        "产品系列 畅销 系列窗口额 metric_atlas_l4_asof",
        kind="table",
        db_path=MP_DB,
    )
    assert res["ok"] is True
    l4_hit = next(
        (h for h in res["hits"] if h["kind"] == "table" and h["table"] == "metric_atlas_l4_asof"),
        None,
    )
    assert l4_hit is not None
    assert len(l4_hit["snippet"]) > 180
    assert not l4_hit["snippet"].endswith("…")
    assert "未匹配图谱" in l4_hit["snippet"]


def test_gbyl4_sql_hint_excludes_unmatched_atlas():
    from app.services.orm_intent.product_grain import gbyl_sql_hint

    hint = gbyl_sql_hint(
        {
            "group_by": "atlas_l4",
            "group_by_table": "metric_atlas_l4_asof",
            "group_by_surface": "系列",
            "group_by_label": "产品系列",
        }
    )
    assert "未匹配图谱" in hint
    assert "双键" not in hint
    assert "metric_atlas_l4_asof" in hint

    # 纠偏 6：已锁单店（has_store=True）时，禁止引导 metric_atlas_l4_asof，改引导 metric_store_sku JOIN product
    hint_store = gbyl_sql_hint(
        {
            "group_by": "atlas_l4",
            "group_by_table": "metric_atlas_l4_asof",
            "group_by_surface": "品系",
            "group_by_label": "产品系列",
        },
        has_store=True,
        store_no="30000413",
    )
    assert "优先 metric_atlas_l4_asof" not in hint_store
    assert "metric_store_sku JOIN product ON metric_store_sku.product_no = product.product_no" in hint_store
    assert "metric_store_sku.store_no = '30000413'" in hint_store
    assert "无销量列" in hint_store
    assert "偏好品系/主销品系" in hint_store
    assert "SUM(metric_store_sku.qty_win) AS series_qty_win" in hint_store
    assert "未匹配图谱" in hint_store


def test_preprocess_store_disambiguation_julu():
    from app.services.orm_intent.preprocess import intent_preprocess
    from tests.orm_mart.harness.scenarios_mp import MP_DB

    r_unique = intent_preprocess(
        "查询【瑞丰百货商店】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比",
        db_path=MP_DB,
    )
    assert r_unique["ok"] is True
    assert "30000001" in r_unique["feedback"]
    assert "未匹配图谱" in r_unique["feedback"]

    r_dup_one_active = intent_preprocess(
        "查询【星辰超市】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比",
        db_path=MP_DB,
    )
    assert r_dup_one_active["ok"] is True
    assert "30000413" in r_dup_one_active["feedback"]
    assert "30000015" in r_dup_one_active["feedback"]

    r_dup_multi_active = intent_preprocess(
        "查询【百福超市】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比",
        db_path=MP_DB,
    )
    assert r_dup_multi_active["ok"] is True
    assert "30000480" in r_dup_multi_active["feedback"]
    assert "30000748" in r_dup_multi_active["feedback"]
    assert "30000438" in r_dup_multi_active["feedback"]


def test_preprocess_photo_and_order_cnt_hint():
    from app.services.orm_intent.morning_board_intent import append_pillar_and_lost_hints
    from app.services.orm_intent.preprocess import intent_preprocess
    from tests.orm_mart.harness.scenarios_mp import MP_DB

    q = "查看【星辰超市】最近一次陈列拍照识别结果与历史开单笔数"
    r = intent_preprocess(q, db_path=MP_DB)
    assert r["ok"] is True
    assert "order_cnt_win" in r["feedback"]
    # 纠偏 5：未入库图像字段降级守卫归属第三层 morning_board_intent.py，不在第二层 preprocess.py
    assert "严禁因部分字段未入库而不查数直接反问用户" not in r["feedback"]
    r_t3 = append_pillar_and_lost_hints(r, q)
    assert "严禁因部分字段未入库而不查数直接反问用户" in r_t3["feedback"]


def test_preprocess_store_masks_bracketed_channel_substring():
    from app.services.orm_intent.morning_board_intent import append_pillar_and_lost_hints
    from app.services.orm_intent.preprocess import intent_preprocess
    from tests.orm_mart.harness.scenarios_mp import MP_DB

    # 1) 门店含“便利店”但实际为“连锁便利”，且带“业代 林浩 所辖”主语
    q1 = "查询业代 林浩 所辖的【24小时便利店】窗口内拜访记录详情与周边同渠道活跃店的主销品系"
    r = intent_preprocess(q1, db_path=MP_DB)
    assert r["ok"] is True
    fb = r["feedback"]
    assert "30000069" in fb
    assert "连锁便利" in fb
    assert "store.channel_l2 = '便利店'" not in fb
    assert "未匹配图谱" in fb
    assert "优先 metric_atlas_l4_asof" not in fb
    # 纠偏 5：周边同渠道活跃店与拜访记录组合模板归属第三层 morning_board_intent.py
    assert "同渠道锚定" not in fb
    r_t3 = append_pillar_and_lost_hints(r, q1)
    fb_t3 = r_t3["feedback"]
    assert "同渠道锚定" in fb_t3
    assert "metric_store_sku" in fb_t3
    assert "sales_amount_win" in fb_t3
    assert "拜访记录(共" in fb_t3
    assert "不要加 visit_event.employee_no = '700008'" in fb_t3
    assert "sales_employee_no = '700008'" in fb_t3
    assert "限制同渠道对标范围" in fb_t3

    # 2) 门店含“批发”但实际为“社区店”（如许轩名下【宏达烟酒批发】），不误锁 channel_l2='批发'
    q_pifa = "查询业代 许轩 所辖的【宏达烟酒批发】全窗已进货的 L4 系列明细与全所 TOP5 畅销系列的缺口对比"
    r_pifa = intent_preprocess(q_pifa, db_path=MP_DB)
    assert r_pifa["ok"] is True
    fb_pifa = r_pifa["feedback"]
    assert "30000626" in fb_pifa
    assert "store.channel_l2 = '批发'" not in fb_pifa
    assert "FULL OUTER JOIN" not in fb_pifa
    r_pifa_t3 = append_pillar_and_lost_hints(r_pifa, q_pifa)
    assert "FULL OUTER JOIN" in r_pifa_t3["feedback"]

    # 3) 门店含“连锁超市”但实际为“社区店”（【佳乐福星连锁超市】），不误锁 channel_l2='连锁超市'
    r_lscs = intent_preprocess(
        "查询【佳乐福星连锁超市】全窗销量",
        db_path=MP_DB,
    )
    assert r_lscs["ok"] is True
    assert "30000005" in r_lscs["feedback"]
    assert "store.channel_l2 = '连锁超市'" not in r_lscs["feedback"]

    # 4) 跨业代同名店（【芳华超市】何雨 30000442 vs 唐广 30000383）：点名“业代 唐广 所辖”时唯一锁定 30000383
    #    且同时验证第二层：单店单均件数派生公式 + 单店×品系 metric_store_sku JOIN product 路由（纠偏 6）
    r_rep_disambig = intent_preprocess(
        "查询业代 唐广 所辖的【芳华超市】全窗历史进货周期、单均件数与偏好品系",
        db_path=MP_DB,
    )
    assert r_rep_disambig["ok"] is True
    assert "唯一对应 store_no='30000383'" in r_rep_disambig["feedback"]
    assert "ROUND(ms.qty_win * 1.0 / NULLIF(ms.order_cnt_win, 0), 2) AS drop_size_qty_win" in r_rep_disambig["feedback"]
    assert "metric_store_sku JOIN product ON metric_store_sku.product_no = product.product_no WHERE metric_store_sku.store_no = '30000383'" in r_rep_disambig["feedback"]
    assert "优先 metric_atlas_l4_asof" not in r_rep_disambig["feedback"]

    # 5) 未加【】的泛化零售词（如“生活超市”“食品批发”）不误锁单店；加【】的 2 字店名（【德馨】）正常锁店
    r_generic = intent_preprocess("看下生活超市和百货门市的销量", db_path=MP_DB)
    assert "stores" not in (r_generic.get("entities") or {})
    r_short = intent_preprocess("查询【德馨】全窗销量", db_path=MP_DB)
    assert "30000109" in r_short["feedback"]


def test_tier2_canonical_concepts_in_preprocess():
    """MART-S6-9（纠偏 4）：第二层 preprocess.py 原生概念确定性映射验证（双支柱归口第三层）。"""
    from app.services.orm_intent.morning_board_intent import append_pillar_and_lost_hints
    from app.services.orm_intent.preprocess import intent_preprocess
    from tests.orm_mart.harness.scenarios_mp import MP_DB

    # 1) 商超 / 陈列店在第二层；双支柱在第三层
    r_sm = intent_preprocess("查询全所商超门店销量", db_path=MP_DB)
    assert "metric_store_asof.is_supermarket = TRUE" in r_sm["feedback"]

    r_ds = intent_preprocess("查询全所陈列店销量", db_path=MP_DB)
    assert "metric_store_asof.is_display_shop = '是'" in r_ds["feedback"]

    r_techen = intent_preprocess("查询全所特陈店销量", db_path=MP_DB)
    assert "[陈列店口径]" not in r_techen["feedback"]

    r_dp_t2 = intent_preprocess("查询全所双支柱门店数量", db_path=MP_DB)
    assert "[双支柱口径]" not in r_dp_t2["feedback"]
    r_dp_t3 = append_pillar_and_lost_hints(r_dp_t2, "查询全所双支柱门店数量")
    assert "[双支柱口径]" in r_dp_t3["feedback"]
    assert "COALESCE(metric_store_asof.is_supermarket, FALSE) OR metric_store_asof.is_display_shop = '是'" in r_dp_t3["feedback"]

    # 2) 沉睡 / 未拜访沉睡 / 空跑沉睡 / 路线分布
    r_dm = intent_preprocess("查询全所沉睡门店有多少家", db_path=MP_DB)
    assert "[沉睡口径]" in r_dm["feedback"]
    assert "metric_store_asof.is_dormant = TRUE" in r_dm["feedback"]
    assert "is_unvisited_dormant" not in r_dm["feedback"]

    r_not_dm = intent_preprocess("查询全所非沉睡门店销量", db_path=MP_DB)
    assert "[沉睡口径]" not in r_not_dm["feedback"]

    r_ud = intent_preprocess("查看方谊名下未拜访沉睡门店的路线分布", db_path=MP_DB)
    assert "metric_store_asof.is_unvisited_dormant = TRUE" in r_ud["feedback"]
    assert "[沉睡口径]" not in r_ud["feedback"]
    assert "route_store rs" in r_ud["feedback"]

    r_ed = intent_preprocess("查看全所空跑沉睡门店清单", db_path=MP_DB)
    assert "metric_store_asof.is_empty_visit_dormant = TRUE" in r_ed["feedback"]

    # 昨日拜访未开单不应在第二层被误判为 90 天全窗的 is_empty_visit_dormant
    r_yd = intent_preprocess("查看昨日拜访未开单的门店", db_path=MP_DB)
    assert "is_empty_visit_dormant" not in r_yd["feedback"]

    # 3) 单品明细 / 主销单品 / 临期单品
    r_sku = intent_preprocess("查询【星辰超市】主销单品明细与临期单品", db_path=MP_DB)
    assert "metric_store_sku" in r_sku["feedback"]
    assert "dist_sku_name" in r_sku["feedback"]




