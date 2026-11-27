"""MB-NOTICE：检索粘连对齐说明，只在配上某一列时出现。"""

from __future__ import annotations

import duckdb

from app.services.orm_intent.morning_board_intent import extract_assistant_followup_tail
from app.services.orm_intent.term_notice import (
    build_search_term_notices,
    collapse_contained_notices,
    compose_brief_delivery,
)
from app.services.orm_schema.search_table_schema import search_table_schema
from tests.orm_mart.harness.scenarios_mp import MP_DB

_DISPLAY = "是否陈列店（metric_store_asof.is_display_shop）"


def _con():
    return duckdb.connect(str(MP_DB), read_only=True)


def _fixture_hits() -> list[dict]:
    syn = "特陈店、有无陈列、陈列门店"
    return [
        {
            "table": "metric_store_asof",
            "column": "",
            "business_name": "门店快照",
            "synonyms": "商超、陈列店、双支柱",
            "snippet": "门店快照",
            "score": 9.5,
            "rank": 1,
        },
        {
            "table": "metric_order",
            "column": "sales_amount",
            "business_name": "销售额",
            "synonyms": "金额、成交额、销量、陈列店销售额",
            "snippet": "整单销售额。查商超或陈列店在本月的销售额",
            "score": 9.0,
            "rank": 2,
        },
        {
            "table": "metric_store_asof",
            "column": "sales_amount_win",
            "business_name": "销售额",
            "synonyms": "金额",
            "snippet": "全窗口销售额。陈列店本月销售额请关联 metric_order",
            "score": 8.0,
            "rank": 3,
        },
        {
            "table": "store",
            "column": "is_display_shop",
            "business_name": "陈列店",
            "synonyms": syn,
            "snippet": "是否陈列店（是/否）",
            "score": 6.0,
            "rank": 4,
        },
        {
            "table": "metric_display_premium",
            "column": "is_display_shop",
            "business_name": "陈列店",
            "synonyms": syn,
            "snippet": "是否陈列店（是/否）",
            "score": 5.0,
            "rank": 5,
        },
        {
            "table": "metric_store_asof",
            "column": "is_display_shop",
            "business_name": "陈列店",
            "synonyms": syn,
            "snippet": "是否陈列店（是/否）；切勿与 is_supermarket 同时 GROUP BY",
            "score": 4.0,
            "rank": 6,
        },
    ]


def _assert_display_notice(text: str) -> None:
    assert "特陈列店" in text
    assert _DISPLAY in text
    assert "陈列店" in text
    assert "特陈/窄单" in text
    assert "陈列专架" not in text
    assert "已按该列处理" not in text
    assert "sales_amount" not in text
    assert "store.is_display_shop" not in text
    assert "metric_display_premium.is_display_shop" not in text


def test_mb_notice_01_glued_display_shop_on_slice() -> None:
    con = _con()
    try:
        res = search_table_schema("特陈列店 销售额", con=con)
    finally:
        con.close()
    notices = res["term_notices"]
    assert len(notices) == 1
    _assert_display_notice(notices[0])
    assert "销售额" not in notices[0]
    assert "检索词「销售额」" not in "".join(notices)


def test_mb_notice_02_known_phrases_stay_silent() -> None:
    con = _con()
    try:
        a = search_table_schema("陈列店 铺市率 动销率", con=con)
        b = search_table_schema("业代本周销量", con=con)
    finally:
        con.close()
    assert a["term_notices"] == []
    assert b["term_notices"] == []


def test_mb_notice_03_unknown_and_empty_hits() -> None:
    con = _con()
    try:
        unknown = search_table_schema("玄铁铺 销售额", con=con)
        floored = search_table_schema("xyzzyplugh", con=con)
    finally:
        con.close()
    assert unknown["term_notices"] == []
    assert "无法识别" not in str(unknown)
    assert "本轮已忽略" not in str(unknown)
    assert floored.get("reason") == "below_score_floor"
    assert floored["term_notices"] == []
    assert "term_notices" in floored


def test_mb_notice_04_question_left_char() -> None:
    hits = [
        {
            "table": "metric_store_asof",
            "column": "is_display_shop",
            "business_name": "陈列店",
            "synonyms": "特陈店、有无陈列、陈列门店",
            "snippet": "是否陈列店（是/否）",
            "score": 4.0,
            "rank": 1,
        }
    ]
    notices = build_search_term_notices(
        "is_display_shop",
        hits,
        question="今天林浩主推路线上的特陈列店有哪些",
    )
    assert len(notices) == 1
    _assert_display_notice(notices[0])
    assert build_search_term_notices("is_display_shop", [], question="特陈列店") == []
    assert (
        build_search_term_notices(
            "窄单率",
            hits,
            question="各业代的非陈列店和销售额是多少",
        )
        == []
    )
    sku_hits = [
        {
            "table": "metric_sku_asof",
            "column": "product_no",
            "business_name": "分销产品档案编号",
            "synonyms": "货号、SKU",
            "snippet": "分销产品档案编号",
            "score": 9.0,
            "rank": 1,
        }
    ]
    assert build_search_term_notices("单均货号数", sku_hits) == []
    both = [
        {
            "table": "metric_store_asof",
            "column": "is_display_shop",
            "business_name": "陈列店",
            "synonyms": "特陈店、有无陈列、陈列门店",
            "snippet": "是否陈列店（是/否）",
            "score": 4.0,
            "rank": 1,
        },
        {
            "table": "metric_store_asof",
            "column": "is_supermarket",
            "business_name": "商超",
            "synonyms": "商超店、大型超市",
            "snippet": "商超",
            "score": 4.0,
            "rank": 2,
        },
        {
            "table": "metric_atlas_l5_asof",
            "column": "amount_mtd",
            "business_name": "本月",
            "synonyms": "本月销售额",
            "snippet": "销售额 · 本月未完",
            "score": 9.0,
            "rank": 3,
        },
    ]
    glued = build_search_term_notices(
        "销售额",
        both,
        question="特陈列店、专商超本月的销售额和门店数分别是多少？",
    )
    assert any("特陈列店" in n and "is_display_shop" in n for n in glued)
    assert any("专商超" in n and "is_supermarket" in n for n in glued)
    assert not any("超本月" in n for n in glued)


def test_mb_notice_05_compose_only_when_delivered() -> None:
    body = "本周陈列店铺市率上升。"
    notice = "检索词「特陈列店」不是标准术语。检索把它对齐到了「是否陈列店（metric_store_asof.is_display_shop）」。"
    sql = "【简报数据依据】\n```sql\nSELECT 1\n```"
    delivered = compose_brief_delivery(body, [notice], sql, delivered=True)
    assert delivered.index(body) < delivered.index("【术语偏差与口径说明】")
    assert delivered.index("【术语偏差与口径说明】") < delivered.index("【简报数据依据】")
    assert "【术语偏差与口径说明】" not in compose_brief_delivery(body, [], sql, delivered=True)
    assert "【术语偏差与口径说明】" not in compose_brief_delivery(body, [notice], sql, delivered=False)
    assert compose_brief_delivery(body, [notice], "", delivered=False) == body


def test_mb_notice_06_followup_tail_strips_both_markers() -> None:
    class _FakeMsg:
        def __init__(self, role: str, text: str) -> None:
            self.role = role
            self.contents = [{"type": "text", "text": text}]

    body = (
        "### 陈列店\n"
        "铺市率上升。\n\n"
        "需要我把那4家商超失客店的明细也拉出来对照看一下吗？\n\n"
        "【术语偏差与口径说明】\n"
        "- 检索词「特陈列店」不是标准术语。\n\n"
        "【简报数据依据】\n```sql\nSELECT * FROM metric_store_asof\n```"
    )
    tail = extract_assistant_followup_tail([_FakeMsg("assistant", body)])
    assert tail == "需要我把那4家商超失客店的明细也拉出来对照看一下吗？"
    assert "术语偏差" not in tail
    assert "SELECT" not in tail


def test_mb_notice_07_fixture_prefers_store_asof_column() -> None:
    notices = build_search_term_notices("特陈列店 销售额", _fixture_hits())
    assert len(notices) == 1
    _assert_display_notice(notices[0])
    assert "是否陈列店（是/否）" not in notices[0]


def test_mb_notice_contained_span_keeps_longer() -> None:
    con = _con()
    try:
        short = search_table_schema("订单数", con=con)["term_notices"]
        long = search_table_schema("大订单数", con=con)["term_notices"]
    finally:
        con.close()
    merged = collapse_contained_notices(short + long)
    assert any("检索词「大订单数」" in n for n in merged)
    assert not any("检索词「订单数」" in n for n in merged)
    brief = compose_brief_delivery("正文", short + long, "【简报数据依据】", delivered=True)
    assert "检索词「大订单数」" in brief
    assert "检索词「订单数」" not in brief
