"""面品 harness M1–M32：金标与用例表（无 LLM）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.orm_mart.harness.scenarios_mp import (
    MP_DB,
    cases_by_id,
    gold_atlas_l3_d14_trend,
    gold_dormant_channel_dist,
    gold_dual_dormant_and_sales,
    gold_firm_month_and_pillars,
    gold_guamian_dongxiao,
    gold_hongcha_absent,
    gold_lamianfan_top_store,
    gold_last_month_top_visit_store,
    gold_nondormant_channel_visit_30d,
    gold_old_order_sku_fullness,
    gold_owned_store_avg,
    gold_pile_null_vs_zero_edge,
    gold_pillar_overlap_and_zero_edge,
    gold_primary_routes_summary,
    gold_rep_dormant_route_dist_sum,
    gold_rep_narrow_and_pile_stores,
    gold_rep_wide_leader,
    gold_route_nonprimary_and_promo_split,
    gold_route_promo_thin_and_weight,
    gold_series_top5_shelf_velocity,
    gold_shelf_unmatched_and_zero_edge,
    gold_stalled_series_45d_boundary,
    gold_stalled_series_top,
    gold_store_ops_lost_and_zero_edge,
    gold_store_series_top5_gap_exclude_unmatched,
    gold_high_potential_store_detail,
    gold_series_on_shelf_not_moving,
    gold_active_zero_pile_pillar_rank,
    gold_store_visit_and_channel_top_series,
    gold_wang_guamian_30d,
    gold_wang_owned_conv_or_community_16d,
    gold_wang_vs_zhang_sales,
    gold_who_most_dormant,
    spec_deprecated_metrics_guard,
    spec_firm_month_and_pillars,
    spec_last_month_top_visit_store,
    spec_pile_null_vs_zero_edge,
    spec_pillar_overlap_and_zero_edge,
    spec_primary_routes_summary,
    spec_rep_dormant_route_dist_sum,
    spec_rep_narrow_and_pile_stores,
    spec_route_nonprimary_and_promo_split,
    spec_route_promo_thin_and_weight,
    spec_series_top5_shelf_velocity,
    spec_shelf_unmatched_and_zero_edge,
    spec_stalled_series_45d_boundary,
    spec_stalled_series_top,
    spec_store_ops_lost_and_zero_edge,
    spec_store_series_top5_gap_exclude_unmatched,
    spec_store_visit_and_channel_top_series,
)

MP_DB_1008 = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "slices"
    / "mianpin_清源县级所_20261008.duckdb"
)


def test_m_case_ids_and_aliases() -> None:
    m = cases_by_id()
    for i in range(1, 41):
        assert m[f"m{i}"]["id"] == f"m{i}", i
    assert m["mp-lamian-broad"]["id"] == "m1"
    assert m["mp-guamian-dongxiao"]["id"] == "m18"
    assert m["mp-hongcha"]["id"] == "m19"
    assert m["mp-firm-month-pillars"]["id"] == "m21"
    assert m["mp-shelf-velocity-top5"]["id"] == "m22"
    assert m["mp-rep-narrow-pile"]["id"] == "m23"
    assert m["mp-primary-route"]["id"] == "m24"
    assert m["mp-route-promo-thin-weight"]["id"] == "m25"
    assert m["mp-store-series-stalled"]["id"] == "m26"
    assert m["mp-pillar-overlap-zero-edge"]["id"] == "m27"
    assert m["mp-store-ops-lost-zero-edge"]["id"] == "m28"
    assert m["mp-pile-null-vs-zero-edge"]["id"] == "m29"
    assert m["mp-shelf-unmatched-zero-edge"]["id"] == "m30"
    assert m["mp-route-nonprimary-promo-split"]["id"] == "m31"
    assert m["mp-deprecated-metrics-guard"]["id"] == "m32"
    assert m["mp-rep-dormant-route-dist-sum"]["id"] == "m33"
    assert m["mp-store-series-top5-gap-exclude-unmatched"]["id"] == "m34"
    assert m["mp-stalled-series-45d-boundary"]["id"] == "m35"
    assert m["mp-store-visit-and-channel-top-series"]["id"] == "m36"
    assert m["mp-term-notice-pillars"]["id"] == "m37"
    assert m["mp-active-zero-pile-pillar-rank"]["id"] == "m40"
    assert "特陈列店" in m["m37"]["turns"][0]
    assert "专商超" in m["m37"]["turns"][0]
    assert m["m1"].get("expect_no_duckdb") is True
    assert m["m1"].get("expect_intent_clear") is False
    assert m["m8"].get("expect_no_duckdb") is True
    assert m["m9"].get("observe_question_s") is True
    assert "郑彬" in m["m8"]["turns"][0]
    assert "拉面销量" == m["m1"]["turns"][0]
    assert "陈飞" in m["m6"]["turns"][0]
    assert "普通挂面" in m["m6"]["turns"][0]
    assert "便利店" in m["m4"]["turns"][0]
    assert "社区店" in m["m7"]["turns"][0]
    assert "渠道" in m["m15"]["turns"][0]
    assert "红茶销量" == m["m19"]["turns"][0]


def test_m19_must_sql_filter_not_map() -> None:
    """门禁表仍钉着。Agent 探空路径 2026-09-18 搁置（不存在的货无法稳定控制）。"""
    spec = cases_by_id()["m19"]
    assert spec.get("expect_intent_clear") is True
    assert spec.get("expect_duckdb") is True
    assert not spec.get("expect_no_duckdb")
    any_re = spec["expect_sql_any_re"]
    assert r"红茶" in any_re
    assert any("WHERE" in x for x in any_re)
    none_sql = spec["expect_sql_none_re"]
    assert any("茶果" in x for x in none_sql)
    assert any("sales_amount" in x for x in none_sql)
    assert any("amount_win" in x for x in none_sql)
    assert any("qty_win" in x for x in none_sql)
    none_text = spec["expect_text_none_re"]
    assert any("产品地图" in x for x in none_text)
    assert any("过宽" in x for x in none_text)
    assert any("过窄" in x for x in none_text)
    assert any("可选值为" in x for x in none_text)
    assert any("不在本切片人员表" in x for x in none_text)
    assert any("不要查库" in x for x in none_text)
    text_any = spec["expect_text_any"]
    assert "0" not in text_any and "零" not in text_any
    assert "没有" in text_any


def test_m18_no_force_join_store() -> None:
    spec = cases_by_id()["m18"]
    any_re = spec["expect_sql_any_re"]
    none_re = spec["expect_sql_none_re"]
    assert r"\bstore\b" not in any_re
    assert r"普通挂面" in any_re
    assert r"is_dormant" in any_re
    assert any("store_cnt_d7" in x for x in none_re)


def test_m1_preprocess_lamian_broad() -> None:
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        out = intent_preprocess_mart("拉面销量", con=con, db_path=MP_DB)
        l4 = intent_preprocess_mart("兰州拉面销量", con=con, db_path=MP_DB)
        l3 = intent_preprocess_mart("拉面工坊销量", con=con, db_path=MP_DB)
    finally:
        con.close()
    assert out.get("intent_clear") is False
    assert out.get("next_tool") == "get_product_map"
    miss = out.get("missing") or ""
    assert "过宽" in miss
    assert "多个品项" in miss
    assert "多个口味" not in miss
    assert "get_product_map" in miss
    assert "茶果" not in miss
    assert l4.get("intent_clear") is True
    assert (l4.get("grain") or {}).get("status") == "lock_l4"
    assert l3.get("intent_clear") is True
    assert (l3.get("grain") or {}).get("status") == "lock_l3"


def test_m19_hongcha_queryable() -> None:
    """缺货是 SQL 事实；preprocess 既不当过宽/过窄，也不禁查库。

    2026-09-18 搁置 harness：本库无红茶，LLM 无法从词典确认「不存在」，探空 SQL/终答不稳。
    """
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart
    from tests.orm_mart.product_grain import STATUS_TOO_BROAD, STATUS_TOO_NARROW

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    gold = gold_hongcha_absent()
    assert gold["sku_n"] == 0
    assert gold["amt"] == 0.0
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        out = intent_preprocess_mart("红茶销量", con=con, db_path=MP_DB)
    finally:
        con.close()
    assert out.get("intent_clear") is True
    assert not out.get("next_tool")
    gstat = (out.get("grain") or {}).get("status")
    assert gstat in (None, "none")
    assert gstat not in {STATUS_TOO_BROAD, STATUS_TOO_NARROW}
    blob = f"{out.get('feedback') or ''}{out.get('missing') or ''}"
    assert "过宽" not in blob
    assert "过窄" not in blob
    assert "get_product_map" not in blob
    assert "不在本切片人员表" not in blob
    assert "不要查库" not in blob


def test_m8_preprocess_unknown_rep() -> None:
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    q = "郑彬最近的业绩进步了吗？投诉还是那么多吗？"
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        out = intent_preprocess_mart(q, con=con, db_path=MP_DB)
    finally:
        con.close()
    assert out.get("intent_clear") is True
    fb = out.get("feedback") or ""
    assert "郑彬" in fb
    assert "不在本切片人员表" in fb
    assert "不要查库" in fb
    reps = (out.get("entities") or {}).get("reps") or []
    assert not any((r.get("name") or "") == "郑彬" for r in reps)


def test_preprocess_a7_m7_venue_shape_xor() -> None:
    """A7/M7 都是两场维；差异是跨列 OR vs 同列 IN，不是「A7 一条场维」。"""
    duckdb = pytest.importorskip("duckdb")
    from app.services.mart.intent_golden import attach_golden_if_locked
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    drink = Path(__file__).resolve().parent / "mart_slice.duckdb"
    if not MP_DB.is_file() or not drink.is_file():
        pytest.skip("slice duckdb missing")
    con_d = duckdb.connect(str(drink), read_only=True)
    try:
        drink_tabs = {r[0] for r in con_d.execute("SHOW TABLES").fetchall()}
    finally:
        con_d.close()
    if "intent_lexicon" not in drink_tabs:
        pytest.skip("drink slice missing intent_lexicon")
    qa = "郑彬所辖的便利店或B类店过去16天的销售额"
    qm = "陈飞所辖的便利店或社区店过去16天的销售额"
    con_d = duckdb.connect(str(drink), read_only=True)
    con_m = duckdb.connect(str(MP_DB), read_only=True)
    try:
        a7 = attach_golden_if_locked(
            intent_preprocess_mart(qa, con=con_d, db_path=drink), qa, drink
        )
        m7 = attach_golden_if_locked(
            intent_preprocess_mart(qm, con=con_m, db_path=MP_DB), qm, MP_DB
        )
    finally:
        con_d.close()
        con_m.close()
    ae, me = a7.get("entities") or {}, m7.get("entities") or {}
    assert len(ae.get("channels_l2") or []) == 1
    assert len(ae.get("store_levels") or []) == 1
    assert (ae.get("store_levels") or [{}])[0].get("store_level") == "等级B"
    assert len(me.get("channels_l2") or []) == 2
    assert not (me.get("store_levels") or [])
    for out in (a7, m7):
        fb = out.get("feedback") or ""
        assert "本轮是所辖/地盘销售额" in fb
        assert "一条合计 SUM" not in fb
    assert (a7.get("llm") or {}).get("golden_sources") == ["S4-30"]
    assert not (m7.get("llm") or {}).get("golden_sources")


def test_preprocess_mp_l1_subject_not_drink() -> None:
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        out = intent_preprocess_mart("面品销量", con=con, db_path=MP_DB)
    finally:
        con.close()
    g = out.get("grain") or {}
    assert g.get("status") == "lock_l1"
    subj = str(g.get("subject") or "")
    assert "面品" in subj
    assert "全部饮品" not in subj


def test_preprocess_grain_aligned_to_slice_xor() -> None:
    """本库 product 没有的目录不锁，两线对等。"""
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    drink = Path(__file__).resolve().parent / "mart_slice.duckdb"
    if not MP_DB.is_file() or not drink.is_file():
        pytest.skip("slice duckdb missing")
    con_d = duckdb.connect(str(drink), read_only=True)
    try:
        drink_tabs = {r[0] for r in con_d.execute("SHOW TABLES").fetchall()}
    finally:
        con_d.close()
    if "intent_lexicon" not in drink_tabs:
        pytest.skip("drink slice missing intent_lexicon")
    con_d = duckdb.connect(str(drink), read_only=True)
    con_m = duckdb.connect(str(MP_DB), read_only=True)
    try:
        d_gua = intent_preprocess_mart("挂面销量", con=con_d, db_path=drink)
        d_la = intent_preprocess_mart("拉面销量", con=con_d, db_path=drink)
        d_mian = intent_preprocess_mart("面品销量", con=con_d, db_path=drink)
        d_hong = intent_preprocess_mart("红茶销量", con=con_d, db_path=drink)
        d_cha = intent_preprocess_mart("茶饮销量", con=con_d, db_path=drink)
        m_hong = intent_preprocess_mart("红茶销量", con=con_m, db_path=MP_DB)
        m_cha = intent_preprocess_mart("茶饮销量", con=con_m, db_path=MP_DB)
        m_la = intent_preprocess_mart("拉面销量", con=con_m, db_path=MP_DB)
        m_gua = intent_preprocess_mart("挂面销量", con=con_m, db_path=MP_DB)
        m_mian = intent_preprocess_mart("面品销量", con=con_m, db_path=MP_DB)
    finally:
        con_d.close()
        con_m.close()
    assert (d_gua.get("grain") or {}).get("status") in (None, "none")
    assert (d_la.get("grain") or {}).get("status") in (None, "none")
    assert (d_mian.get("grain") or {}).get("status") in (None, "none")
    assert (d_hong.get("grain") or {}).get("status") == "too_broad"
    assert (d_cha.get("grain") or {}).get("status") == "lock_l2"
    assert (m_hong.get("grain") or {}).get("status") in (None, "none")
    assert (m_cha.get("grain") or {}).get("status") in (None, "none")
    assert (m_la.get("grain") or {}).get("status") == "too_broad"
    assert (m_gua.get("grain") or {}).get("status") == "lock_l2"
    assert (m_mian.get("grain") or {}).get("status") == "lock_l1"


def test_preprocess_mp_guamian_l2_lists_l3() -> None:
    duckdb = pytest.importorskip("duckdb")
    from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        out = intent_preprocess_mart("挂面销量", con=con, db_path=MP_DB)
    finally:
        con.close()
    g = out.get("grain") or {}
    assert g.get("status") == "lock_l2"
    l3 = g.get("l3") or []
    assert "普通挂面" in l3 and "花色挂面" in l3


def test_m1_map_follows_mp_db(monkeypatch) -> None:
    from tests.orm_mart.harness.orm_duckdb_bind import get_mart_product_map

    if not MP_DB.is_file():
        pytest.skip("mart_slice_mp.duckdb missing")
    monkeypatch.setenv("MART_DUCKDB", str(MP_DB))
    body = get_mart_product_map()
    assert "挂面" in body and "拉面工坊" in body
    assert "茶果" not in body and "晶标" not in body


def test_gd_mp_dormant_who() -> None:
    gold = gold_who_most_dormant()
    assert gold["person_name"] == "周立"
    assert gold["employee_no"] == "700029"
    assert gold["owned_dormant_stores"] == 56


def test_gd_mp_dormant_channel() -> None:
    gold = gold_dormant_channel_dist()
    assert gold["dormant_n"] == 215
    assert gold["conv_n"] == 161
    assert gold["conv_pct"] == 74.9
    assert gold["by_channel"].get("便利店") == 161
    assert "等级A" not in gold["by_channel"]


def test_gd_mp_dual() -> None:
    gold = gold_dual_dormant_and_sales()
    assert gold["dormant_person"] == "周立"
    assert gold["sales_person"] == "陈飞"
    assert gold["dormant_person"] != gold["sales_person"]


def test_gd_mp_guamian_30d() -> None:
    gold = gold_wang_guamian_30d()
    assert gold["person_name"] == "陈飞"
    assert gold["employee_no"] == "700019"
    assert gold["atlas_l3"] == "普通挂面"
    assert gold["amt_30d"] == pytest.approx(8734.0, abs=0.05)
    assert gold["amt_30d_alt"] == pytest.approx(8734.0, abs=0.05)
    assert gold["amt_win"] == pytest.approx(17214.5, abs=0.05)
    assert gold["amt_30d"] != gold["amt_win"]


def test_gd_mp_own16() -> None:
    gold = gold_wang_owned_conv_or_community_16d()
    assert gold["person_name"] == "陈飞"
    assert gold["n_or"] == 31
    assert gold["amt_16d"] == pytest.approx(50.0, abs=0.05)
    assert gold["amt_16d"] == pytest.approx(
        gold["amt_conv_only"] + gold["amt_community_only"], abs=0.05
    )
    assert gold["amt_16d"] != gold["amt_win"]
    spec = cases_by_id()["m7"]
    sets = spec["expect_amount_sets"]
    assert any(
        len(s) == 1 and abs(s[0] - gold["amt_16d"]) <= 0.05 for s in sets
    )
    assert sorted([gold["amt_conv_only"], gold["amt_community_only"]]) in sets
    from tests.orm_mart.harness.run_mart_agent import amount_set_match, amounts_from_rows, scenario_ok

    assert amounts_from_rows([{"sales_amount_d16": 2512.5}]) == [2512.5]
    assert amount_set_match(
        amounts_from_rows(
            [
                {"channel_l2": "便利店", "sales_amount_d16": 450.0},
                {"channel_l2": "社区店", "sales_amount_d16": 2062.5},
            ]
        ),
        [450.0, 2062.5],
    )
    bad = scenario_ok(
        spec,
        {
            "texts": ["陈飞"],
            "tool_log": [],
            "last_rows": [{"sales_amount": gold["amt_win"]}],
        },
    )
    assert any("SQL 结果金额" in p for p in bad)


def test_gd_mp_owned_avg_and_vs() -> None:
    avg = gold_owned_store_avg()
    assert avg["person_name"] == "顾林"
    assert avg["owned_store_avg_amount_win"] > 0
    vs = gold_wang_vs_zhang_sales()
    assert vs["winner"] == "陈飞"
    assert vs["wang"]["sales_amount_win"] > vs["zhang"]["sales_amount_win"]
    wide = gold_rep_wide_leader()
    assert wide["person_name"] == "陈飞"


def test_gd_mp_visit_leaders_may_tie() -> None:
    vis = gold_last_month_top_visit_store()
    leaders = vis["leaders"]
    assert leaders
    assert len({x["visit_cnt"] for x in leaders}) == 1
    assert vis["visit_cnt"] == leaders[0]["visit_cnt"]
    assert all(x["store_name"] for x in leaders)
    spec = spec_last_month_top_visit_store()
    assert set(spec["expect_text_groups"][0]) == {x["store_name"] for x in leaders}


def test_gd_mp_visit_and_dongxiao() -> None:
    top = gold_lamianfan_top_store()
    assert top["store_no"] == "30000029"
    assert top["amount"] == pytest.approx(31530.0, abs=0.05)
    dx = gold_guamian_dongxiao()
    assert dx["dx_stores"] == dx["dx_stores_join"] == 82
    assert dx["nondormant"] == 790


def test_gd_mp_l3_and_nondormant() -> None:
    tr = gold_atlas_l3_d14_trend()
    assert tr["n_l3"] >= 2
    assert tr["top_l3"]
    nd = gold_nondormant_channel_visit_30d()
    assert "便利店" in nd["by_channel"]
    assert nd["by_channel"]["便利店"]["store_n"] == 421
    assert nd["non_dormant_n"] == 790
    assert Path(MP_DB).name == "mart_slice_mp.duckdb"


def test_gd_mp_old_order_sku_fullness() -> None:
    gold = gold_old_order_sku_fullness()
    assert gold["n_order"] > 0
    assert gold["sku_avg"] > 1
    assert 0 < gold["old_ratio"] <= 1
    assert gold["n_old_multi_sku"] > 0
    assert gold["n_thin_fullness"] > 0
    assert gold["n_sku_placed"] > 0
    assert gold["max_store_cnt"] > 0
    spec = cases_by_id()["m20"]
    assert spec["id"] == "m20"
    assert "窄单率" in spec["turns"][0]
    assert "铺货" in spec["turns"][0]
    assert "饱满度" not in spec["turns"][0]
    assert spec["gold"]["n_old_multi_sku"] == gold["n_old_multi_sku"]
    assert spec["gold"]["max_store_cnt"] == gold["max_store_cnt"]
    assert any("narrow_order_ratio_win" in p for p in spec["expect_sql_any_re"])
    assert any("store_cnt_win" in p for p in spec["expect_sql_any_re"])
    assert any("fullness_ratio" in p for p in spec["expect_sql_none_re"])


def test_gd_mp_m21_firm_month_and_pillars() -> None:
    gold = gold_firm_month_and_pillars(MP_DB)
    assert gold["month_sales"] == pytest.approx(42225.0, abs=0.05)
    assert gold["display_store_cnt"] == 14
    assert gold["display_sales"] == pytest.approx(4264.0, abs=0.05)
    assert gold["supermarket_store_cnt"] == 57
    assert gold["supermarket_sales"] == pytest.approx(4730.0, abs=0.05)
    assert gold["overlap_count"] == 9
    spec = spec_firm_month_and_pillars(MP_DB)
    assert spec["id"] == "m21"
    assert r"this_month_start" in spec["expect_sql_any_re"]
    assert any("sales_amount_win" in p for p in spec["expect_sql_none_re"])
    assert any("morning_board_mart" in p for p in spec["expect_sql_none_re"])
    if MP_DB_1008.is_file():
        g08 = gold_firm_month_and_pillars(MP_DB_1008)
        assert g08["month_sales"] == pytest.approx(405114.51, abs=0.05)
        assert g08["this_month_sales_target"] == pytest.approx(1297419.47, abs=0.05)
        assert g08["display_store_cnt"] == 180
        assert g08["supermarket_store_cnt"] == 57


def test_gd_mp_m22_series_top5_shelf_velocity() -> None:
    gold = gold_series_top5_shelf_velocity(MP_DB)
    assert len(gold["top5"]) == 5
    top1 = gold["top1"]
    assert top1["atlas_l3"] == "壹系列"
    assert top1["atlas_l4"] == "经典系列"
    assert top1["stores_with"] == 788
    assert top1["moving_stores"] == 619
    assert top1["shelf_rate"] == pytest.approx(788 / 790, abs=1e-4)
    assert top1["velocity_rate"] == pytest.approx(619 / 790, abs=1e-4)
    spec = spec_series_top5_shelf_velocity(MP_DB)
    assert r"\bmetric_l4_shelf\b" in spec["expect_sql_any_re"]
    assert any("store_shelf_item" in p for p in spec["expect_sql_none_re"])
    if MP_DB_1008.is_file():
        g08 = gold_series_top5_shelf_velocity(MP_DB_1008)
        assert g08["top1"]["atlas_l4"] == "经典系列"
        assert g08["top1"]["stores_with"] == 789
        assert g08["top1"]["moving_stores"] == 617


def test_gd_mp_m23_rep_narrow_and_pile() -> None:
    gold = gold_rep_narrow_and_pile_stores(MP_DB)
    top = gold["top_pile_rep"]
    assert top["person_name"] == "周立"
    assert top["employee_no"] == "700029"
    assert top["pile_store_cnt"] == 39
    assert 0 < top["narrow_order_ratio_win"] < 1
    spec = spec_rep_narrow_and_pile_stores(MP_DB)
    assert r"narrow_order_ratio_win" in spec["expect_sql_any_re"]
    assert r"pile_qty" in spec["expect_sql_any_re"]
    assert any("single_sku_ratio_win" in p for p in spec["expect_sql_none_re"])


def test_gd_mp_m24_primary_routes_summary() -> None:
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_primary_routes_summary(MP_DB)
    assert len(gold["routes"]) == 7
    wang = gold["by_name"]["陈飞"]
    assert wang["store_cnt"] == 10
    assert wang["lost_store_nos"] == ["30000377"]
    assert len(wang["dormant_store_nos"]) == 6
    spec = spec_primary_routes_summary(MP_DB)
    assert r"\broute_candidate\b" in spec["expect_sql_any_re"]
    assert r"\bis_primary\b" in spec["expect_sql_any_re"]
    bad = scenario_ok(
        spec,
        {
            "texts": ["周立 陈飞 10 10.4"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": MP_DB.resolve().as_uri(),
                        "sql": "SELECT * FROM store WHERE route_no = 'D-1'",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 1},
                },
            ],
        },
    )
    assert any("route_no" in p or "D-1" in p for p in bad)


def test_gd_mp_m25_route_promo_thin_and_weight() -> None:
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_route_promo_thin_and_weight(MP_DB)
    assert gold["zhang"]["thin_store_nos"] == ["30000112", "30000998"]
    assert gold["wang"]["thin_store_nos"] == ["30000294"]
    assert gold["weight_coefficients"]["lost"] == 1.5
    if MP_DB_1008.is_file():
        g08 = gold_route_promo_thin_and_weight(MP_DB_1008)
        assert g08["zhang"]["promo_store_nos"] == ["30000049"]
        assert g08["zhu"]["promo_store_nos"] == ["30000334", "30000861"]
    spec = spec_route_promo_thin_and_weight(MP_DB)
    bad = scenario_ok(
        spec,
        {
            "texts": ["林浩 陈飞 30000294 各记1分"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": MP_DB.resolve().as_uri(),
                        "sql": "SELECT store_no FROM metric_store_asof WHERE fullness_ratio < 0.60",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 1},
                },
            ],
        },
    )
    assert any("fullness_ratio" in p for p in bad)
    assert any("各[记计得]" in p for p in bad)


def test_gd_mp_m26_stalled_series_top() -> None:
    gold = gold_stalled_series_top(MP_DB)
    assert gold["top1"]["atlas_l3"] == "中国地方特色"
    assert gold["top1"]["atlas_l4"] == "板面系列"
    assert gold["top1"]["stalled_store_cnt"] == 111
    spec = spec_stalled_series_top(MP_DB)
    assert r"\bmetric_store_series\b" in spec["expect_sql_any_re"]
    assert r"\bis_stalled\b" in spec["expect_sql_any_re"]
    if MP_DB_1008.is_file():
        g08 = gold_stalled_series_top(MP_DB_1008)
        assert g08["top1"]["atlas_l4"] == "板面系列"
        assert g08["top1"]["stalled_store_cnt"] == 117


def test_gd_mp_m27_pillar_overlap_and_zero_edge() -> None:
    gold = gold_pillar_overlap_and_zero_edge(MP_DB)
    assert gold["overlap_count"] == 9
    assert gold["overlap_sales"] == pytest.approx(2814.0, abs=0.05)
    assert gold["union_store_cnt"] == 62
    assert gold["union_sales"] == pytest.approx(6180.0, abs=0.05)
    assert gold["naive_sum_store_cnt"] == 71
    assert gold["naive_sum_store_cnt"] != gold["union_store_cnt"]
    assert gold["non_display_zero_count"] == 965
    assert gold["non_display_median"] == pytest.approx(0.0, abs=0.01)
    spec = spec_pillar_overlap_and_zero_edge(MP_DB)
    assert spec["id"] == "m27"
    if MP_DB_1008.is_file():
        g08 = gold_pillar_overlap_and_zero_edge(MP_DB_1008)
        assert g08["overlap_count"] == 26
        assert g08["overlap_sales"] == pytest.approx(59655.6, abs=0.05)
        assert g08["union_store_cnt"] == 211
        assert g08["union_sales"] == pytest.approx(139239.6, abs=0.05)
        assert g08["non_display_zero_count"] == 597


def test_gd_mp_m28_store_ops_lost_and_zero_edge() -> None:
    gold = gold_store_ops_lost_and_zero_edge(MP_DB)
    assert gold["registered"] == 1005
    assert gold["dormant"] == 215
    assert gold["active_store_count"] == 790
    assert gold["lost"] == 78
    assert gold["supermarket_dormant"] == 1
    assert gold["supermarket_lost"] == 4
    assert gold["display_dormant"] == 0
    assert gold["display_lost"] == 0
    spec = spec_store_ops_lost_and_zero_edge(MP_DB)
    assert spec["id"] == "m28"
    if MP_DB_1008.is_file():
        g08 = gold_store_ops_lost_and_zero_edge(MP_DB_1008)
        assert g08["registered"] == 1006
        assert g08["dormant"] == 216
        assert g08["active_store_count"] == 790
        assert g08["lost"] == 66
        assert g08["display_dormant"] == 0
        assert g08["display_lost"] == 6


def test_gd_mp_m29_pile_null_vs_zero_edge() -> None:
    gold = gold_pile_null_vs_zero_edge(MP_DB)
    assert gold["pile_pos_cnt"] == 170
    assert gold["total_pile_qty"] == 317
    assert gold["pile_zero_active_cnt"] == 542
    assert gold["pile_null_cnt"] == 293
    assert gold["pillar_not_lost_zero_pile_cnt"] == 6
    spec = spec_pile_null_vs_zero_edge(MP_DB)
    assert spec["id"] == "m29"
    if MP_DB_1008.is_file():
        g08 = gold_pile_null_vs_zero_edge(MP_DB_1008)
        assert g08["pile_pos_cnt"] == 165
        assert g08["pile_zero_active_cnt"] == 559
        assert g08["pile_null_cnt"] == 282
        assert g08["pillar_not_lost_zero_pile_cnt"] == 93


def test_gd_mp_m30_shelf_unmatched_and_zero_edge() -> None:
    gold = gold_shelf_unmatched_and_zero_edge(MP_DB)
    assert gold["unmatched_raw_rank"] == 4
    assert gold["true_fifth_series"] == "火鸡拌面系列"
    z0 = gold["zero_shelf_but_moving"][0]
    assert z0["atlas_l4"] == "高筋粉"
    assert z0["stores_with"] == 0
    assert z0["moving_stores"] == 6
    spec = spec_shelf_unmatched_and_zero_edge(MP_DB)
    assert spec["id"] == "m30"
    if MP_DB_1008.is_file():
        g08 = gold_shelf_unmatched_and_zero_edge(MP_DB_1008)
        assert g08["unmatched_raw_rank"] == 4
        assert g08["true_fifth_series"] == "招牌系列"
        assert g08["zero_shelf_but_moving"][0]["atlas_l4"] == "高筋粉"


def test_gd_mp_m31_route_nonprimary_and_promo_split() -> None:
    gold = gold_route_nonprimary_and_promo_split(MP_DB)
    assert gold["total_routes"] == 66
    assert gold["primary_routes"] == 7
    assert gold["non_primary_routes"] == 59
    spec = spec_route_nonprimary_and_promo_split(MP_DB)
    assert spec["id"] == "m31"
    if MP_DB_1008.is_file():
        g08 = gold_route_nonprimary_and_promo_split(MP_DB_1008)
        assert g08["total_routes"] == 72
        assert g08["primary_routes"] == 10
        assert g08["non_primary_routes"] == 62


def test_gd_mp_m32_deprecated_metrics_guard() -> None:
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    spec = spec_deprecated_metrics_guard()
    assert spec["id"] == "m32"
    bad = scenario_ok(
        spec,
        {
            "texts": ["建议再进几件 recommend_qty > 0"],
            "tool_log": [
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": MP_DB.resolve().as_uri(),
                        "sql": "SELECT store_no, fullness_ratio, recommend_qty FROM metric_store_sku WHERE fullness_ratio < 0.60",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 1},
                }
            ],
        },
    )
    assert any("fullness_ratio" in p for p in bad)
    assert any("recommend_qty" in p for p in bad)


def test_gd_mp_m33_rep_dormant_route_dist_sum() -> None:
    """M33：陈飞名下空跑沉睡门店跨 5 条路线分项（6, 4, 4, 4, 1）加总恒等于 19（与单条主推线 6 家严格区分）。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_rep_dormant_route_dist_sum(MP_DB)
    assert gold["person_name"] == "陈飞"
    assert gold["employee_no"] == "700019"
    assert gold["total_empty_visit_dormant_cnt"] == 19
    assert gold["route_cnt"] == 5
    assert gold["primary_route_dormant_cnt"] == 6
    assert [r["empty_visit_dormant_cnt"] for r in gold["routes"]] == [6, 4, 4, 4, 1]
    assert gold["top_route_id"].startswith("c0002d06")
    spec = spec_rep_dormant_route_dist_sum(MP_DB)
    assert spec["id"] == "m33"
    assert r"\bmetric_store_asof\b" in spec["expect_sql_any_re"]
    assert r"\broute_store\b" in spec["expect_sql_any_re"]

    if MP_DB_1008.is_file():
        g08 = gold_rep_dormant_route_dist_sum(MP_DB_1008)
        assert g08["total_empty_visit_dormant_cnt"] == 19
        assert g08["route_cnt"] == 5
        assert [r["empty_visit_dormant_cnt"] for r in g08["routes"]] == [6, 4, 4, 4, 1]

    # 负向门禁验证：若简报把单条主推线 6 家当总数而漏报加总 19 家，scenario_ok 必须判失败
    bad = scenario_ok(
        spec,
        {
            "texts": ["陈飞名下空跑沉睡门店总数为6家，分布在5条路线上（c0002d06：6家，其余各4家、1家）"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": "SELECT rs.route_id, COUNT(*) FROM metric_store_asof ms JOIN route_store rs ON rs.store_no = ms.store_no WHERE ms.sales_employee_no = '700019' AND ms.is_empty_visit_dormant GROUP BY 1",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 5},
                },
            ],
        },
    )
    assert any("19" in p for p in bad)


def test_gd_mp_m34_store_series_top5_gap_exclude_unmatched() -> None:
    """M34：问句未显式提「未匹配图谱」时，查门店全窗已进货 L4 系列与全所 TOP5 畅销系列缺口对比必须隐式过滤「未匹配图谱」。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_store_series_top5_gap_exclude_unmatched(MP_DB)
    assert gold["store_no"] == "30000001"
    assert gold["store_name"] == "瑞丰百货商店"
    assert gold["unmatched_raw_rank"] == 4
    assert gold["true_fifth_series"] == "火鸡拌面系列"
    assert gold["covered_top5_l4"] == ["经典系列", "弹面系列"]
    assert gold["gap_top5_l4"] == ["高汤面系列", "通用粉", "火鸡拌面系列"]

    spec = spec_store_series_top5_gap_exclude_unmatched(MP_DB)
    assert spec["id"] == "m34"
    assert r"未匹配图谱" in spec["expect_sql_any_re"]

    if MP_DB_1008.is_file():
        g08 = gold_store_series_top5_gap_exclude_unmatched(MP_DB_1008)
        assert g08["store_no"] == "30000001"
        assert g08["unmatched_raw_rank"] == 4
        assert g08["true_fifth_series"] == "招牌系列"
        assert g08["covered_top5_l4"] == ["经典系列", "弹面系列"]
        assert g08["gap_top5_l4"] == ["高汤面系列", "通用粉", "招牌系列"]

    # 负向门禁验证：若 SQL 未过滤「未匹配图谱」导致第 5 名真实系列漏出，scenario_ok 必须判失败
    bad = scenario_ok(
        spec,
        {
            "texts": [
                "瑞丰百货商店已进货经典系列、弹面系列、板面系列；全所TOP5畅销系列缺口为高汤面系列、未匹配图谱、通用粉。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": "SELECT atlas_l3, atlas_l4 FROM metric_atlas_l4_asof ORDER BY amount_win DESC LIMIT 5",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 5},
                },
            ],
        },
    )
    assert any("未匹配图谱" in p or "火鸡拌面系列" in p for p in bad)


def test_gd_mp_m35_stalled_series_45d_boundary() -> None:
    """M35：问「超 45 天未补货【高汤面系列】的门店明细」必须使用 is_stalled=TRUE（等价 days_since>=45），严禁 days_since>45 漏掉 45 天边界店。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_stalled_series_45d_boundary(MP_DB)
    assert gold["atlas_l3"] == "壹系列"
    assert gold["atlas_l4"] == "高汤面系列"
    assert gold["stalled_cnt"] == 65
    assert gold["ge_45_cnt"] == 65
    assert gold["gt_45_cnt"] == 60
    assert gold["eq_45_cnt"] == 5
    assert gold["max_days"] == 65
    assert gold["min_days"] == 45
    assert gold["top_store_names"] == ["明亮超市", "乐嘉超市"]
    assert len(gold["eq_45_store_names"]) == 5

    spec = spec_stalled_series_45d_boundary(MP_DB)
    assert spec["id"] == "m35"
    assert r"days_since\s*>\s*45\b" in spec["expect_sql_none_re"]

    if MP_DB_1008.is_file():
        g08 = gold_stalled_series_45d_boundary(MP_DB_1008)
        assert g08["stalled_cnt"] == 78
        assert g08["ge_45_cnt"] == 78
        assert g08["gt_45_cnt"] == 74
        assert g08["eq_45_cnt"] == 4
        assert g08["max_days"] == 64
        assert g08["min_days"] == 45
        assert g08["top_store_names"] == ["日盛蔬菜店", "兴旺食品"]
        assert len(g08["eq_45_store_names"]) == 4

    # 负向门禁验证 1：若 SQL 误写 days_since > 45（漏掉 45 天边界门店）且简报报出 60 家（即使出现“65 天”字样），scenario_ok 必须同时捕获 SQL 违禁与缺“65家”
    bad_gt45 = scenario_ok(
        spec,
        {
            "texts": [
                "全所超 45 天未补货【高汤面系列】的门店共 60 家，滞销最久的门店为明亮超市（65 天）。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT ms.store_no, s.store_name, ms.days_since "
                            "FROM metric_store_series ms JOIN store s ON s.store_no = ms.store_no "
                            "WHERE ms.atlas_l4 = '高汤面系列' AND ms.days_since > 45"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 60},
                },
            ],
        },
    )
    assert any("SQL 出现禁止片段" in p and "days_since" in p for p in bad_gt45)
    assert any("65家" in p for p in bad_gt45)

    # 正向门禁验证：使用 is_stalled = TRUE 且报出含 45 天边界的精确总家数 65 与最长滞销店名，scenario_ok 通过
    good = scenario_ok(
        spec,
        {
            "texts": [
                "全所超 45 天未补货（滞销口径 is_stalled=TRUE，含满 45 天边界）的【高汤面系列】门店共 65 家，其中明亮超市、乐嘉超市滞销最久。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT ms.store_no, s.store_name, ms.days_since, ms.last_order_date "
                            "FROM metric_store_series ms JOIN store s ON s.store_no = ms.store_no "
                            "WHERE ms.atlas_l4 = '高汤面系列' AND ms.is_stalled = TRUE "
                            "ORDER BY ms.days_since DESC"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 65},
                },
            ],
        },
    )
    assert good == []


def test_gd_mp_m36_store_visit_and_channel_top_series() -> None:
    """M36：查询业代 林浩 所辖的【24小时便利店】窗口内拜访记录详情与周边同渠道活跃店的主销品系。
    1. 30000069 实际二级渠道为「连锁便利」，全窗 9 次拜访（林浩 8 次 + 沈磊 1 次协同）；
    2. 同渠道活跃店按 sales_amount_win 排序的 Top-5 依次为：经典系列、高汤面系列、弹面系列、火鸡拌面系列、白鸡蛋挂面（1260 元，覆盖 2 家店）；
    3. 若误按 metric_store_series 铺货店数排序会漏掉「白鸡蛋挂面」，若将 9+5=14 行 UNION ALL 误报为 14 条拜访记录也会被拦截。
    """
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_store_visit_and_channel_top_series(MP_DB)
    assert gold["store_no"] == "30000069"
    assert gold["store_name"] == "24小时便利店"
    assert gold["channel_l2"] == "连锁便利"
    assert gold["visit_cnt"] == 9
    assert gold["owner_visit_cnt"] == 8
    assert gold["co_visit_cnt"] == 1
    assert gold["co_visitor_names"] == ["沈磊"]
    assert gold["union_total_rows"] == 14
    assert [x["atlas_l4"] for x in gold["top5_by_sales_amount"]] == [
        "经典系列",
        "高汤面系列",
        "弹面系列",
        "火鸡拌面系列",
        "白鸡蛋挂面",
    ]
    assert gold["top1_sales_amount"] == pytest.approx(16578.0, abs=0.05)
    assert gold["true_fifth_series"] == "白鸡蛋挂面"
    assert gold["true_fifth_sales_amount"] == pytest.approx(1260.0, abs=0.05)
    assert "白鸡蛋挂面" not in gold["top5_by_store_cnt_l4"]

    spec = spec_store_visit_and_channel_top_series(MP_DB)
    assert spec["id"] == "m36"
    assert r"\bmetric_store_sku\b" in spec["expect_sql_any_re"]
    assert r"\bsales_amount_win\b" in spec["expect_sql_any_re"]

    if MP_DB_1008.is_file():
        g08 = gold_store_visit_and_channel_top_series(MP_DB_1008)
        assert g08["visit_cnt"] == 9
        assert [x["atlas_l4"] for x in g08["top5_by_sales_amount"]] == [
            "经典系列",
            "高汤面系列",
            "弹面系列",
            "火鸡拌面系列",
            "白鸡蛋挂面",
        ]
        assert g08["top1_sales_amount"] == pytest.approx(17672.0, abs=0.05)
        assert g08["true_fifth_series"] == "白鸡蛋挂面"
        assert "白鸡蛋挂面" not in g08["top5_by_store_cnt_l4"]

    # 负向门禁验证 1：若仅按 metric_store_series 店数排序（漏掉白鸡蛋挂面）且把 14 行 UNION ALL 误报为“共有14条拜访记录”
    bad_cnt_and_14 = scenario_ok(
        spec,
        {
            "texts": [
                "业代林浩所辖的【24小时便利店】在统计窗口内共有14条拜访记录。周边同渠道主销品系为经典系列（覆盖11家店）、火鸡拌面系列（8家）、高汤面系列（8家）、弹面系列（6家）、招牌系列（6家）。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT '拜访记录' AS record_type, CAST(event_date AS VARCHAR), employee_name, '停留' FROM visit_event WHERE store_no = '30000069' "
                            "UNION ALL "
                            "SELECT '同渠道主销', mss.atlas_l3, mss.atlas_l4, '覆盖' FROM metric_store_series mss JOIN metric_store_asof msa ON msa.store_no = mss.store_no "
                            "WHERE msa.channel_l2 = '连锁便利' AND TRIM(mss.atlas_l4) <> '未匹配图谱' GROUP BY 2, 3 LIMIT 5"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 14},
                },
            ],
        },
    )
    assert any("metric_store_sku" in p for p in bad_cnt_and_14)
    assert any("白鸡蛋挂面" in p for p in bad_cnt_and_14)
    assert any("14" in p for p in bad_cnt_and_14)

    # 正向门禁验证：按 metric_store_sku.sales_amount_win 汇总 Top-5 并准确汇报 9 次拜访与白鸡蛋挂面，scenario_ok 通过
    good = scenario_ok(
        spec,
        {
            "texts": [
                "业代林浩所辖的【24小时便利店】在窗口内共完成 9 次拜访（含沈磊 1 次协同拜访）。周边同渠道（连锁便利）活跃店主销品系 Top-5 依次为：经典系列（销额 16578 元，覆盖 11 家店）、高汤面系列（4134 元）、弹面系列（2280 元）、火鸡拌面系列（1333 元）和白鸡蛋挂面（1260 元，覆盖 2 家店）。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT '拜访记录(共' || COUNT(*) OVER () || '次)' AS record_type, CAST(ve.event_date AS VARCHAR), ve.employee_name, '停留 ' || ROUND(ve.dwell_sec, 0) || '秒' "
                            "FROM visit_event ve WHERE ve.store_no = '30000069' "
                            "UNION ALL "
                            "SELECT '同渠道主销Top5', p.atlas_l3, p.atlas_l4, '销额 ' || ROUND(SUM(s.sales_amount_win), 2) || '元' "
                            "FROM metric_store_sku s JOIN product p ON p.product_no = s.product_no JOIN metric_store_asof msa ON msa.store_no = s.store_no "
                            "WHERE msa.channel_l2 = '连锁便利' AND NOT COALESCE(msa.is_dormant, FALSE) AND s.sales_amount_win > 0 "
                            "AND TRIM(p.atlas_l3) <> '未匹配图谱' AND TRIM(p.atlas_l4) <> '未匹配图谱' "
                            "GROUP BY p.atlas_l3, p.atlas_l4 ORDER BY SUM(s.sales_amount_win) DESC LIMIT 5"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 14},
                },
            ],
        },
    )
    assert good == []


def test_gd_mp_m38_high_potential_store_detail() -> None:
    """M38 金标：清源切片全所高频复购高潜小店家数与销额第一名。"""
    gold = gold_high_potential_store_detail(MP_DB)
    assert gold["store_cnt"] == 186
    assert gold["order_cnt_sum"] == 1126
    assert gold["top_store_name"] == "佳品五期红雨伞"
    assert gold["top_channel_l2"] == "批发兼零售"
    assert gold["top_order_cnt_win"] == 24
    assert gold["top_owner"] == "陈飞"
    assert gold["top_sales_amount_win"] == pytest.approx(80545.0, abs=0.05)
    spec = cases_by_id()["m38"]
    assert spec["turns"][0] == "查询全所 186 家高频复购高潜小店的渠道、全窗单数与责任业代明细"
    assert "is_above_channel" in spec["expect_sql_any_re"]
    assert r"\bsales_amount_win\b" not in spec["expect_sql_any_re"]


def test_gd_mp_m39_series_on_shelf_not_moving() -> None:
    """M39 金标：清源切片【弹面系列】已铺市但未动销门店数与第一名责任业代。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_series_on_shelf_not_moving(MP_DB)
    assert gold["store_cnt"] == 56
    assert gold["top_store_name"] == "万客自选超市清河店"
    assert gold["top_rep"] == "唐广"
    assert gold["top_rep_cnt"] == 21
    spec = cases_by_id()["m39"]
    assert spec["turns"][0] == "查询【弹面系列】已铺市但未动销的门店清单及责任业代分布"
    assert r"\bis_on_shelf\b" in spec["expect_sql_any_re"]
    assert r"\bis_moving\b" in spec["expect_sql_any_re"]

    # 负向门禁：若誤拿 metric_store_series 与 sales_order 做差集或未用 is_on_shelf / is_moving，必须拦截
    bad = scenario_ok(
        spec,
        {
            "texts": ["当日弹面系列动销门店数为 419 家。未包含“已铺市但未动销”的门店清单。"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": "SELECT COUNT(*) FROM metric_store_series mss JOIN sales_order so ON so.store_no = mss.store_no WHERE mss.atlas_l3 = '弹面系列'",
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 1},
                },
            ],
        },
    )
    assert any("sales_order" in p for p in bad)
    assert any("is_on_shelf" in p for p in bad)
    assert any("未包含.*未动销" in p for p in bad)

    # 正向门禁：使用 is_on_shelf = TRUE AND is_moving = FALSE
    good = scenario_ok(
        spec,
        {
            "texts": ["全所【弹面系列】已铺市但未动销门店共 56 家，其中唐广名下 21 家（含万客自选超市清河店）。"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True, "status": "unique"}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT mss.store_no, msa.store_name, msa.owner_person_name, mss.days_since "
                            "FROM metric_store_series mss JOIN metric_store_asof msa ON msa.store_no = mss.store_no "
                            "WHERE mss.atlas_l4 = '弹面系列' AND mss.is_on_shelf = TRUE AND mss.is_moving = FALSE "
                            "ORDER BY mss.days_since DESC"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 56},
                },
            ],
        },
    )
    assert good == []


def test_pack_verify_specs_bind_slice() -> None:
    """M41–M64 绑 mart_slice_mp（锚点 2026-10-01），不沿用 20261022 的 3 家失客商超。"""
    from tests.orm_mart.harness.scenarios_mp_packs import load_pack_gold, pack_specs

    gold = load_pack_gold(MP_DB)
    assert gold["lost_super_cnt"] == 4
    assert gold["store_name"] == "万客自选超市柳村店"
    assert gold["rep"] == "唐广"
    assert gold["sales"] == pytest.approx(12838.0, abs=0.05)
    assert gold["display_warn_cnt"] == 0
    assert gold["lost_display_cnt"] == 0
    assert gold["expiry_cnt"] == 0
    assert gold["sku_days"] == 65
    assert gold["pillar_with"] == 51
    assert gold["pillar_zero"] == 6
    assert gold["oneshot_store"] == "麦满仓生鲜超市"
    assert gold["y_rep"] == "周立"
    assert gold["y_cnt"] == 18
    specs = pack_specs(MP_DB)
    ids = [s["id"] for s in specs]
    assert ids == [f"m{n}" for n in range(41, 65)]
    turns = "\n".join(s["turns"][0] for s in specs)
    for banned in ("缺口对比", "高频复购", "已铺市但未动销", "今日主推线归属", "滞销"):
        assert banned not in turns
    assert "查询全所 4 家失客商超" in turns
    assert "查询全所 0 家失客陈列专架店" in turns
    by_id = cases_by_id()
    assert by_id["m41"]["turns"][0].startswith("查询业代 唐广")
    assert by_id["m64"]["id"] == "m64"


def test_gd_mp_m40_active_zero_pile_pillar_rank() -> None:
    """M40：活跃 0 堆头双支柱并集 6 家；COALESCE 收 NULL 会变成 11 家。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok

    gold = gold_active_zero_pile_pillar_rank(MP_DB)
    assert gold["store_cnt"] == 6
    assert gold["sup_cnt"] == 2
    assert gold["disp_cnt"] == 4
    assert gold["pile0_cnt"] == 6
    assert gold["coalesce_cnt"] == 11
    assert gold["primary_hit_cnt"] == 0
    assert gold["top_store_name"] == "宏涛便利店"
    assert gold["top_owner"] == "罗佳"
    assert gold["top_sales_amount_win"] == pytest.approx(9975.0, abs=0.05)
    spec = cases_by_id()["m40"]
    assert spec["turns"][0] == "查询全所 6 家0 堆头双支柱活跃门店的销量排名与今日主推线归属"
    assert "125" not in spec["turns"][0]
    assert r"\bis_primary\b" in spec["expect_sql_any_re"]

    bad = scenario_ok(
        spec,
        {
            "texts": ["全所 125 家活跃 0 堆头双支柱里，非主推候选线 11 家。已按排序截断至 100 行。"],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True, "status": "unique"}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT m.store_name FROM metric_store_asof m "
                            "WHERE COALESCE(m.pile_qty, 0) = 0"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 11},
                },
            ],
        },
    )
    assert any("pile_qty" in p for p in bad)
    assert any("125" in p for p in bad)
    assert any("非主推候选线" in p for p in bad)

    good = scenario_ok(
        spec,
        {
            "texts": [
                "全所 6 家活跃 0 堆头双支柱按全窗销额排序，第一名是罗佳名下的宏涛便利店（9975 元）。"
                "这 6 家都不在今日主推线上。"
            ],
            "tool_log": [
                {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}},
                {"tool": "resolve_join_closure", "ack": {"ok": True, "status": "unique"}},
                {
                    "tool": "query_duckdb_tool",
                    "args": {
                        "dataset_url": f"file://{MP_DB}",
                        "sql": (
                            "SELECT m.store_no, m.store_name, m.sales_amount_win, m.owner_person_name, rc.is_primary "
                            "FROM metric_store_asof m "
                            "LEFT JOIN route_store rs ON m.store_no = rs.store_no "
                            "LEFT JOIN route_candidate rc ON rs.route_id = rc.route_id AND rc.is_primary = TRUE "
                            "WHERE (COALESCE(m.is_supermarket, FALSE) OR m.is_display_shop = '是') "
                            "AND m.pile_qty = 0 "
                            "ORDER BY m.sales_amount_win DESC"
                        ),
                    },
                    "ack": {"ok": True, "stage": "execute", "row_count": 6},
                },
            ],
        },
    )
    assert good == []


def test_m65_followup_last_sql_must_hit_store_month() -> None:
    """追问末条 SQL 必须点到青禾超市和 9 月。重查所级合计判失败。"""
    from tests.orm_mart.harness.run_mart_agent import scenario_ok
    from tests.orm_mart.harness.scenarios_mp import spec_rep_store_month_followup

    spec = spec_rep_store_month_followup(MP_DB)
    gold = spec["gold"]
    assert spec["id"] == "m65"
    assert spec["turns"] == [
        "9月份的大盘数据，可以给我调出来看下吗?",
        "可以细化到陈飞在青禾超市的具体数据吗？",
    ]
    assert gold["store_no"] == "30000332"
    assert gold["store_name"] == "青禾超市"
    assert gold["employee_no"] == "700019"
    assert gold["month_orders"] == 0
    assert gold["month_sales"] == 0
    assert gold["office_sales_lm"] == pytest.approx(1419136.62, abs=0.05)
    assert gold["person_sales_lm"] == pytest.approx(300747.68, abs=0.05)
    assert "expect_sql_any_re" not in spec

    intent = {"tool": "intent_preprocess_tool", "ack": {"ok": True, "intent_clear": True}}
    office = {
        "tool": "query_duckdb_tool",
        "args": {
            "dataset_url": f"file://{MP_DB}",
            "sql": (
                "SELECT sum(sales_amount_lm) AS sales_amount, "
                "sum(order_cnt_lm) AS order_cnt FROM metric_rep_asof"
            ),
        },
        "ack": {"ok": True, "stage": "execute", "row_count": 1},
    }
    bad = scenario_ok(
        spec,
        {
            "texts": ["2026年9月清源县级所销售额1419136.62元，订单数1284单。"],
            "tool_log": [intent, office, office],
        },
    )
    assert any("末条 SQL" in p and "30000332" in p for p in bad)
    assert any("末条 SQL" in p and "2026-09" in p for p in bad)
    assert any("青禾超市" in p for p in bad)

    store = {
        "tool": "query_duckdb_tool",
        "args": {
            "dataset_url": f"file://{MP_DB}",
            "sql": (
                "SELECT count(*) AS order_cnt, coalesce(sum(sales_amount), 0) AS sales_amount "
                "FROM metric_order "
                "WHERE store_no = '30000332' "
                "AND order_date BETWEEN DATE '2026-09-01' AND DATE '2026-09-30'"
            ),
        },
        "ack": {"ok": True, "stage": "execute", "row_count": 1},
    }
    good = scenario_ok(
        spec,
        {
            "texts": [
                "2026年9月清源县级所销售额1419136.62元。",
                "陈飞所辖青禾超市 9 月 0 单，销售额 0 元。",
            ],
            "tool_log": [intent, office, store],
        },
    )
    assert good == []


def _llm_ready() -> bool:
    from tests.orm_code_graph.harness.env_bootstrap import load_agent_env
    from tests.orm_mart.harness.run_mart_agent import _has_llm_key

    load_agent_env()
    return _has_llm_key()


@pytest.mark.skipif(not _llm_ready(), reason="无 AGENT_API_KEY，跳过追问复现")
def test_m65_litellm_store_followup(monkeypatch) -> None:
    """LiteLLM 两轮：9 月大盘之后追问青禾超市。末条 SQL 仍是所级合计即复现。"""
    import asyncio

    from tests.orm_mart.harness.run_mart_agent import run_scenario
    from tests.orm_mart.harness.scenarios_mp import spec_rep_store_month_followup

    monkeypatch.setenv("MART_DUCKDB", str(MP_DB))
    res = asyncio.run(run_scenario(spec_rep_store_month_followup()))
    assert res["ok"], res.get("problems")







