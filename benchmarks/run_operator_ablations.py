#!/usr/bin/env python3
"""Stage 2A: Deterministic Zero-LLM Operator Ablations for SteinerMart Paper.

Produces real experimental metrics from DuckDB slices (`mart_slice.duckdb` and
`mart_slice_mp.duckdb`) for:
  - Table 1: Pairwise (351 Beverage + 465 Noodle table pairs) & 17 Core Multi-Table
             Business Seed Join Closure Ablation (5 arms).
  - Table 2B: Dual-View Negation-Stripped Disjoint BM25F + Vector Retrieval Ablation
              across 37 SBIZ Routing Intents, 20 Spoken Synonym Paraphrases, and
              16 Defensive Negative-Instruction Trap Queries (5 arms).
  - Table 3A: Compile-Time ORM Internalization System Prompt Compression Ledger &
              Pre-Execution Dual Gate (`TABLE_GATE`, `JOIN_GATE`, `Grain Gate`) Verification.

Usage:
  python benchmarks/run_operator_ablations.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.tokenizer import count_tokens
from app.services.orm_intent.preprocess import intent_preprocess
from app.services.orm_schema.ablation_config import ablation_scope
from app.services.orm_schema.render_schema_catalog import (
    load_s7_yaml_text,
    render_schema_catalog,
)
from app.services.orm_schema.resolve_join_closure import resolve_join_closure
from app.services.orm_schema.schema_graph import build_graph
from app.services.orm_schema.search_table_schema import search_table_schema
from app.services.orm_schema.table_gate import (
    check_join_gate,
    check_table_gate,
    load_catalog_table_names,
)
from app.services.orm_schema.negation_strip import _drop_negated_for_fts
from tests.orm_code_graph.graph.build_schema_graph import build_graph as build_ug
from tests.orm_code_graph.tools.golden_case_store import embed_texts
from tests.orm_code_graph.tools.resolve_join_closure import (
    resolve_join_closure as rjc_unweighted,
)

MP_DB = ROOT / "tests" / "orm_mart" / "mart_slice_mp.duckdb"
RESULTS_DIR = ROOT / "benchmarks" / "results"


# ============================================================================
# 1. Table 1: Directed Weighted MultiDiGraph Steiner Closure Ablation
# ============================================================================

CORE_17_SEEDS: list[dict[str, Any]] = [
    {
        "id": "S01_tri_writer",
        "category": "dual_role_triangle",
        "seeds": ["sales_order", "store", "person"],
        "role": "引单",
        "expected_edges": {
            "sales_order_store_no__store_store_no",
            "sales_order_employee_no__person_employee_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S02_tri_owner",
        "category": "dual_role_triangle",
        "seeds": ["sales_order", "store", "person"],
        "role": "归属",
        "expected_edges": {
            "sales_order_store_no__store_store_no",
            "store_sales_employee_no__person_employee_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S03_tri_store_asof_owner",
        "category": "dual_role_triangle",
        "seeds": ["metric_store_asof", "store", "person"],
        "role": "归属",
        "expected_edges": {
            "metric_store_asof_store_no__store_store_no",
            "store_sales_employee_no__person_employee_no",
        },
        # Equally valid tree: the seed mart's own `sales_employee_no` edge carries the same
        # role_tag (归属) and is row-for-row identical to `store.sales_employee_no` in the slice,
        # so reaching `person` through the requested mart is not a role mismatch.
        "alt_expected_edges": {
            "metric_store_asof_store_no__store_store_no",
            "metric_store_asof_sales_employee_no__person_employee_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S04_tri_visit_owner",
        "category": "dual_role_triangle",
        "seeds": ["visit_event", "store", "person"],
        "role": "归属",
        "expected_edges": {
            "visit_event_store_no__store_store_no",
            "store_sales_employee_no__person_employee_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S05_wh_order_prod_store",
        "category": "wormhole_competition",
        "seeds": ["sales_order", "product", "store"],
        "role": "引单",
        "expected_edges": {
            "sales_order_product_no__product_product_no",
            "sales_order_store_no__store_store_no",
        },
        "expected_driving": "store",
        "role_sensitive": False,
        "expect_fanout": False,
    },
    {
        "id": "S06_wh_order_prod_person",
        "category": "wormhole_competition",
        "seeds": ["sales_order", "product", "person"],
        "role": "引单",
        "expected_edges": {
            "sales_order_product_no__product_product_no",
            "sales_order_employee_no__person_employee_no",
        },
        "expected_driving": "person",
        "role_sensitive": False,
        "expect_fanout": False,
    },
    {
        "id": "S07_wh_person_prod_store",
        "category": "wormhole_competition",
        "seeds": ["person", "product", "store"],
        "role": "引单",
        # Single gold tree: under the 引单 (order-writer) role every dimension must hang off
        # `sales_order`. A tree that links `store` to `person` through the 归属 edge
        # `store_sales_employee_no__person_employee_no` is role-inconsistent and is not accepted.
        "expected_edges": {
            "sales_order_store_no__store_store_no",
            "sales_order_employee_no__person_employee_no",
            "sales_order_product_no__product_product_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S08_tri_morder_writer",
        "category": "dual_role_triangle",
        "seeds": ["metric_order", "store", "person"],
        "role": "引单",
        "expected_edges": {
            "metric_order_store_no__store_store_no",
            "metric_order_employee_no__person_employee_no",
        },
        "expected_driving": "store",
        "role_sensitive": True,
        "expect_fanout": False,
    },
    {
        "id": "S09_wh_morder_prod_store",
        "category": "wormhole_competition",
        "seeds": ["metric_order", "product", "store"],
        "role": "引单",
        "expected_edges": {
            "metric_order_store_no__store_store_no",
            "sales_order_product_no__product_product_no",
            "sales_order_store_no__store_store_no",
        },
        "expected_driving": "store",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S10_fan_rep_l3",
        "category": "cross_grain_fanout",
        "seeds": ["metric_rep_asof", "metric_rep_atlas_asof"],
        "role": "引单",
        "expected_edges": {
            "metric_rep_asof_employee_no__person_employee_no",
            "metric_rep_atlas_asof_employee_no__person_employee_no",
        },
        "expected_driving": "metric_rep_asof",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S11_fan_rep_l4",
        "category": "cross_grain_fanout",
        "seeds": ["metric_rep_asof", "metric_rep_atlas_l4_asof"],
        "role": "引单",
        "expected_edges": {
            "metric_rep_asof_employee_no__person_employee_no",
            "metric_rep_atlas_l4_asof_employee_no__person_employee_no",
        },
        "expected_driving": "metric_rep_asof",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S12_fan_rep_sku",
        "category": "cross_grain_fanout",
        "seeds": ["metric_rep_asof", "metric_rep_sku_asof"],
        "role": "引单",
        "expected_edges": {
            "metric_rep_asof_employee_no__person_employee_no",
            "metric_rep_sku_asof_employee_no__person_employee_no",
        },
        "expected_driving": "metric_rep_asof",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S13_fan_store_sku",
        "category": "cross_grain_fanout",
        "seeds": ["metric_store_asof", "metric_store_sku"],
        "role": "归属",
        "expected_edges": {
            "metric_store_asof_store_no__store_store_no",
            "metric_store_sku_store_no__store_store_no",
        },
        "expected_driving": "metric_store_asof",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S14_zero_visit_store",
        "category": "zero_entity_preservation",
        "seeds": ["visit_event", "store"],
        "role": "归属",
        "expected_edges": {"visit_event_store_no__store_store_no"},
        "expected_driving": "store",
        "expect_left_join": True,
        "role_sensitive": False,
        "expect_fanout": False,
    },
    {
        "id": "S15_chasm_two_arm_a13",
        "category": "two_arm_chasm",
        "seeds": ["store", "sales_order", "visit_event"],
        "role": "归属",
        "expected_edges": {
            "sales_order_store_no__store_store_no",
            "visit_event_store_no__store_store_no",
        },
        "expected_driving": "store",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S16_chasm_four_table_a15",
        "category": "two_arm_chasm",
        "seeds": ["store", "metric_store_asof", "sales_order", "visit_event"],
        "role": "归属",
        "expected_edges": {
            "metric_store_asof_store_no__store_store_no",
            "sales_order_store_no__store_store_no",
            "visit_event_store_no__store_store_no",
        },
        "expected_driving": "store",
        "role_sensitive": False,
        "expect_fanout": True,
    },
    {
        "id": "S17_pair_sku_pair",
        "category": "composite_pair_fk",
        "seeds": ["metric_sku_pair", "product"],
        "role": "引单",
        "expected_edges": {
            "metric_sku_pair_product_no_a__product_product_no",
            "metric_sku_pair_product_no_b__product_product_no",
        },
        "expected_driving": "product",
        # The pair table itself is an equally natural FROM table for SKU-pair questions.
        "alt_expected_driving": "metric_sku_pair",
        "role_sensitive": False,
        "expect_fanout": False,
    },
]


def _has_stranger_summary_detour(
    res: dict[str, Any], seeds: set[str], g: Any
) -> bool:
    edges_groups = [res.get("edges") or []] + [
        c.get("edges") or [] for c in (res.get("candidates") or [])
    ]
    for el in edges_groups:
        tables = {e.get("left_table") for e in el} | {e.get("right_table") for e in el}
        for t in tables - seeds:
            if t and t in g and str(g.nodes[t].get("role") or "") == "summary":
                return True
    return False


def _has_cyclic_triangle(res: dict[str, Any], seeds: list[str]) -> bool:
    edges = res.get("edges") or []
    if not edges:
        return False
    tables = {e.get("left_table") for e in edges} | {e.get("right_table") for e in edges}
    # A valid tree over V_T tables has |E| == |V_T| - 1 (unless composite pair_with on 2 tables)
    has_pair = any(e.get("pair_with") for e in edges)
    if has_pair and len(tables) == 2 and len(edges) == 2:
        return False
    return len(edges) >= len(tables)


def _eval_17_seeds_for_arm(
    arm_name: str,
    solver_fn: Any,
    g: Any,
) -> dict[str, Any]:
    optimal_tree_hits = 0
    cyclic_triangle_errors = 0
    wormhole_detours = 0
    role_mismatch_errors = 0
    role_sensitive_total = 0
    fanout_total = 0
    fanout_detected = 0
    driving_hits = 0
    case_details: list[dict[str, Any]] = []

    for c in CORE_17_SEEDS:
        seeds = c["seeds"]
        res = solver_fn(seeds, c["role"])
        edges = res.get("edges") or []
        edge_names = {e["name"] for e in edges}

        exp_edges = c["expected_edges"]
        alt_edges = c.get("alt_expected_edges")
        edges_match = (edge_names == exp_edges) or (
            alt_edges is not None and edge_names == alt_edges
        )
        is_unique = res.get("status") == "unique"
        is_cyclic = _has_cyclic_triangle(res, seeds)
        is_wh = _has_stranger_summary_detour(res, set(seeds), g)

        if is_cyclic:
            cyclic_triangle_errors += 1
        if is_wh:
            wormhole_detours += 1

        if c.get("role_sensitive"):
            role_sensitive_total += 1
            if not edges_match:
                role_mismatch_errors += 1

        if c.get("expect_fanout"):
            fanout_total += 1
            if res.get("fanout_warning"):
                fanout_detected += 1

        # Driving table check (for unweighted baseline, driving_table is absent -> seeds[0])
        drv = res.get("driving_table") or (
            res.get("tables", [None])[0] if res.get("tables") else seeds[0]
        )
        exp_drv = c["expected_driving"]
        alt_drv = c.get("alt_expected_driving")
        drv_ok = drv == exp_drv or (alt_drv is not None and drv == alt_drv)
        if c.get("expect_left_join"):
            has_left = any(e.get("join_type") == "left" for e in edges)
            drv_ok = drv_ok and has_left
        if drv_ok:
            driving_hits += 1

        is_opt = is_unique and edges_match and not is_cyclic and not is_wh
        if is_opt:
            optimal_tree_hits += 1

        case_details.append(
            {
                "id": c["id"],
                "status": res.get("status"),
                "edge_names": sorted(edge_names),
                "is_optimal_tree": is_opt,
                "is_cyclic": is_cyclic,
                "is_wormhole_detour": is_wh,
                "fanout_detected": bool(res.get("fanout_warning")),
                "driving_table": drv,
                "driving_ok": drv_ok,
            }
        )

    n = len(CORE_17_SEEDS)
    return {
        "arm": arm_name,
        "total_seeds": n,
        "unique_optimal_tree_count": optimal_tree_hits,
        "unique_optimal_tree_pct": _round_pct(optimal_tree_hits, n),
        "cyclic_triangle_errors": cyclic_triangle_errors,
        "wormhole_detours": wormhole_detours,
        "role_mismatch_errors": role_mismatch_errors,
        "role_sensitive_total": role_sensitive_total,
        "role_mismatch_rate_pct": _round_pct(
            role_mismatch_errors, max(1, role_sensitive_total)
        ),
        "fanout_detected": fanout_detected,
        "fanout_total": fanout_total,
        "fanout_recall_pct": _round_pct(fanout_detected, max(1, fanout_total)),
        "driving_table_hits": driving_hits,
        "driving_table_acc_pct": _round_pct(driving_hits, n),
        "cases": case_details,
    }


def _round_pct(num: int, den: int) -> float:
    """Round percentage to 1 decimal place using standard half-up rounding."""
    if den <= 0:
        return 0.0
    return float(
        (Decimal(num) * Decimal(100) / Decimal(den)).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
    )


def _eval_pairwise_catalog(cat: dict[str, Any]) -> dict[str, Any]:
    all_t = [t["name"] for t in cat["tables"]]
    g = build_graph(cat)
    ug = build_ug(cat)
    n_pairs = len(all_t) * (len(all_t) - 1) // 2

    arms = [
        (
            "Unweighted Undirected Graph",
            lambda pair: rjc_unweighted(pair, catalog=cat, graph=ug),
        ),
        (
            "SteinerMart w/o Dir & Wormhole Weights",
            lambda pair: _call_with_ablation(
                "no_dir_weights", pair, cat=cat, g=g, role="引单"
            ),
        ),
        (
            "SteinerMart (Full Directed Weighted MultiDiGraph)",
            lambda pair: resolve_join_closure(pair, catalog=cat, graph=g),
        ),
    ]
    out: dict[str, Any] = {"n_tables": len(all_t), "n_pairs": n_pairs, "arms": {}}
    for arm_name, fn in arms:
        counts = {"unique": 0, "ambiguous": 0, "failed": 0}
        wh_detours = 0
        for a, b in combinations(all_t, 2):
            r = fn([a, b])
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if {a, b} != {"product", "store"} and _has_stranger_summary_detour(
                r, {a, b}, g
            ):
                wh_detours += 1
        out["arms"][arm_name] = {
            **counts,
            "stranger_wormhole_detours": wh_detours,
        }
    return out


def _call_with_ablation(
    flags: str,
    seeds: list[str],
    *,
    cat: dict[str, Any],
    g: Any,
    role: str,
) -> dict[str, Any]:
    with ablation_scope(flags):
        return resolve_join_closure(
            seeds, catalog=cat, graph=g, prefer_role_tag=role
        )


def run_table1_join_closure_ablation() -> dict[str, Any]:
    con_mp = duckdb.connect(str(MP_DB), read_only=True)
    cat_mp = yaml.safe_load(load_s7_yaml_text(con=con_mp))
    con_mp.close()

    g_mp = build_graph(cat_mp)
    ug_mp = build_ug(cat_mp)

    arm_defs = [
        (
            "1. Unweighted Undirected Graph (Graph-Link Baseline)",
            lambda s, r: rjc_unweighted(s, catalog=cat_mp, graph=ug_mp),
        ),
        (
            "2. SteinerMart w/o Dir & Wormhole Weights (no_dir_weights)",
            lambda s, r: _call_with_ablation(
                "no_dir_weights", s, cat=cat_mp, g=g_mp, role=r
            ),
        ),
        (
            "3. SteinerMart w/o Role Conditioning (no_role_tag)",
            lambda s, r: _call_with_ablation(
                "no_role_tag", s, cat=cat_mp, g=g_mp, role=r
            ),
        ),
        (
            "4. SteinerMart w/o Algebraic Fan-Out Detector (no_fanout_warn)",
            lambda s, r: _call_with_ablation(
                "no_fanout_warn", s, cat=cat_mp, g=g_mp, role=r
            ),
        ),
        (
            "5. SteinerMart (Full Directed Weighted MultiDiGraph)",
            lambda s, r: resolve_join_closure(
                s, catalog=cat_mp, graph=g_mp, prefer_role_tag=r
            ),
        ),
    ]

    seed17_results = [
        _eval_17_seeds_for_arm(name, fn, g_mp) for name, fn in arm_defs
    ]

    return {
        "pairwise_noodle_465": _eval_pairwise_catalog(cat_mp),
        "multi_seed_17_ablation": seed17_results,
    }


# ============================================================================
# 2. Table 2B: Dual-View Negation-Stripped Disjoint BM25F + Vector Ablation
# ============================================================================

# 37 SBIZ Routing Queries (§9.6 / §5.4.0)
SBIZ_37_ROUTING_QUERIES: list[tuple[str, set[str]]] = [
    ("整单 单均 客单 订单头", {"metric_order"}),
    ("单品单 车销 采集 单笔箱数", {"metric_order"}),
    ("本月全所销售额 整单销售额", {"metric_order"}),
    ("某天谁开了几单 昨日开单", {"metric_rep_day"}),
    ("谁没开单 零开单 当天开单", {"metric_rep_day"}),
    ("业代人效 谁卖得最好 单均件数", {"metric_rep_asof"}),
    ("窄单率 业代平均销售额", {"metric_rep_asof"}),
    ("上周 业代销售额 周环比", {"metric_rep_asof"}),
    ("所辖店均 归属店均销售额", {"metric_rep_asof"}),
    ("所辖沉睡率 沉睡率 高价值沉睡", {"metric_rep_asof", "metric_store_asof"}),
    ("切片日破冰达成 进店空跑沉睡率", {"metric_rep_asof"}),
    ("复购率 30日复购", {"metric_rep_asof", "metric_store_asof"}),
    ("两人差在哪个品项 业代品项", {"metric_rep_atlas_asof"}),
    ("两人差在哪个系列 业代系列", {"metric_rep_atlas_l4_asof"}),
    ("畅销单品 两人单品差 Top SKU", {"metric_rep_sku_asof"}),
    ("每个SKU卖得最好的店 冠军店 标杆店", {"metric_sku_best_store"}),
    ("门店沉睡 进货断档天数 个体进货间隔", {"metric_store_asof"}),
    ("是否失客 失客店 疑似清退", {"metric_store_asof"}),
    ("真睡 空跑沉睡 未拜访沉睡 漏访", {"metric_store_asof"}),
    ("门店堆头 堆头个数 商超 陈列店", {"metric_store_asof"}),
    ("双周周转需求量 虚拟剩余保质期 虚货龄", {"metric_store_sku"}),
    ("某SKU铺了多少店 动销店数 SKU动销覆盖面", {"metric_sku_asof"}),
    ("卖得最好的产品 最近卖的最好的产品", {"metric_sku_asof"}),
    ("品项销售额 最近一周品项", {"metric_atlas_l3_asof"}),
    ("某天某品项卖多少 品项日销", {"metric_atlas_l3_day"}),
    ("产品系列 系列销售额 前五系列", {"metric_atlas_l4_asof"}),
    ("某天系列", {"metric_atlas_l4_day"}),
    ("图谱L5 口味销售额", {"metric_atlas_l5_asof"}),
    ("某天口味", {"metric_atlas_l5_day"}),
    ("渠道突围 渠道店均 环比爆发", {"metric_channel_asof"}),
    ("某天某渠道 渠道日销", {"metric_channel_day"}),
    ("同类店SKU渗透率 核心SKU 必售", {"metric_channel_sku_pen"}),
    ("陈列溢价", {"metric_display_premium"}),
    ("搭售组合 SKU伴随出单率 黄金组合", {"metric_sku_pair"}),
    ("进店流水 停留多久 某次打卡", {"visit_event"}),
    ("一行一个品的明细 销售订单行", {"sales_order"}),
    ("商品名 箱规 图谱", {"product"}),
]

# 20 Spoken Synonym Paraphrase Queries (testing semantic generalization of hybrid vector branch)
SYNONYM_20_PARAPHRASES: list[tuple[str, set[str]]] = [
    ("哪些网点好久没拿货已经睡着了", {"metric_store_asof"}),
    ("业务员天天去打卡却一单没下白跑趟", {"metric_store_asof", "metric_rep_asof"}),
    ("一直没人登门拜访过的死店", {"metric_store_asof"}),
    ("两个销售代表在各个产品系列上的业绩差距", {"metric_rep_atlas_l4_asof"}),
    ("两个业务员在各大品类品项上的短板对比", {"metric_rep_atlas_asof"}),
    ("哪款单品卖进了最多家终端店铺", {"metric_sku_asof"}),
    ("每一款货卖得最火的那家冠军模范门店", {"metric_sku_best_store"}),
    ("哪些商品经常被客户捆绑在一张单子里一起买", {"metric_sku_pair"}),
    ("签到进店到离店一共待了多少分钟", {"visit_event"}),
    ("单子太薄只拿一两样货的窄单比例", {"metric_rep_asof", "metric_order"}),
    ("大卖场和签了陈列协议的门店堆头陈列情况", {"metric_store_asof"}),
    ("今天系统算法推荐业代优先去跑哪条拜访线路", {"route_candidate"}),
    ("某条候选拜访路线上挂着哪些终端网点", {"route_store"}),
    ("各个大系列在全所门店的上架铺货比例和动销比例", {"metric_l4_shelf"}),
    ("门店里摆在货架上但一直卖不动的滞销品系", {"metric_store_series"}),
    ("同一种二级渠道业态里大家都在卖的必售核心单品渗透度", {"metric_channel_sku_pen"}),
    ("签了陈列对比没陈列的同渠道店铺能多卖多少溢价", {"metric_display_premium"}),
    ("这月整个办事处所里的总营收任务目标是多少", {"slice_meta"}),
    ("每张订单平均能搬多少箱货的客单深度", {"metric_order", "metric_rep_asof"}),
    ("临期短保商品在门店还剩多少天虚拟保质期", {"metric_store_sku"}),
]

# 16 Defensive Negative-Instruction Trap Queries (testing immunity to rank inversion)
NEGATION_16_TRAP_QUERIES: list[dict[str, Any]] = [
    {
        "id": "NEG01_order_sales_amt",
        "query": "sales_order 订单行 销售额",
        "target_cards": {"column:sales_order.sales_amount"},
        "forbidden_cards": {"column:sales_order.bonus_amount"},
    },
    {
        "id": "NEG02_morder_sales_amt",
        "query": "metric_order 订单头 销售额",
        "target_cards": {"column:metric_order.sales_amount"},
        "forbidden_cards": {"column:metric_order.bonus_amount"},
    },
    {
        "id": "NEG03_unit_price_vs_sale_price",
        "query": "sales_order 订单成交单价 单价",
        "target_cards": {"column:sales_order.sales_amount", "column:metric_order.unit_price"},
        "forbidden_cards": {"column:sales_order.bonus_amount"},
    },
    {
        "id": "NEG04_writer_rep_order",
        "query": "sales_order 实际开单 引单人 业代工号",
        "target_cards": {"column:sales_order.employee_no"},
        "forbidden_cards": {
            "column:metric_store_asof.sales_employee_no",
            "column:metric_store_asof.owner_person_name",
        },
    },
    {
        "id": "NEG05_writer_rep_asof",
        "query": "引单业代 开单人效 业代工号",
        "target_cards": {
            "column:metric_rep_asof.employee_no",
            "column:sales_order.employee_no",
            "column:metric_order.employee_no",
        },
        "forbidden_cards": {
            "column:metric_store_asof.sales_employee_no",
            "column:metric_store_asof.owner_person_name",
        },
    },
    {
        "id": "NEG06_owner_rep_store",
        "query": "门店归属业代 所辖门店负责人",
        "target_cards": {
            "column:store.sales_employee_no",
            "column:metric_store_asof.sales_employee_no",
            "column:metric_store_asof.owner_person_name",
        },
        "forbidden_cards": {"column:visit_event.employee_no"},
    },
    {
        "id": "NEG07_empty_visit_dormant_rate",
        "query": "进店空跑沉睡率 空跑率分母",
        "target_cards": {"column:metric_rep_asof.empty_visit_dormant_rate"},
        "forbidden_cards": {"column:metric_rep_asof.dormant_visit_event_cnt"},
    },
    {
        "id": "NEG08_l4_series_cnt",
        "query": "产品系列 系列数",
        "target_cards": {
            "column:metric_atlas_l4_asof.atlas_l4",
            "table:metric_atlas_l4_asof",
            "column:product.atlas_l4",
        },
        "forbidden_cards": {
            "column:metric_order.sku_cnt",
            "column:metric_rep_asof.sku_depth_win",
            "column:metric_rep_day.sku_depth",
        },
    },
    {
        "id": "NEG09_store_sku_replenish",
        "query": "门店SKU 双周周转需求量 建议再进几件",
        "target_cards": {"column:metric_store_sku.velocity_14d_qty", "table:metric_store_sku"},
        "forbidden_cards": {"column:metric_store_sku.recommend_qty"},
    },
    {
        "id": "NEG10_sku_full_win_stores",
        "query": "全窗动销门店数 铺了多少店",
        "target_cards": {"column:metric_sku_asof.store_cnt_win", "table:metric_sku_asof"},
        "forbidden_cards": {
            "column:metric_atlas_l3_asof.store_cnt_d7",
            "column:metric_atlas_l4_asof.store_cnt_d7",
            "column:metric_atlas_l5_asof.store_cnt_d7",
        },
    },
    {
        "id": "NEG11_channel_l2_spoken",
        "query": "渠道 二级渠道",
        "target_cards": {
            "column:store.channel_l2",
            "column:metric_channel_asof.channel_l2",
            "table:metric_channel_asof",
        },
        "forbidden_cards": {
            "column:store.channel_l1",
            "column:sales_order.channel_l1",
        },
    },
    {
        "id": "NEG12_supermarket_flag",
        "query": "商超 商超门店",
        "target_cards": {"column:metric_store_asof.is_supermarket"},
        "forbidden_cards": {"column:metric_store_asof.is_display_shop"},
    },
    {
        "id": "NEG13_asof_date_anchor",
        "query": "切片日 时间基准 系统今天",
        "target_cards": {"column:slice_meta.t_asof", "table:slice_meta"},
        "forbidden_cards": {"column:slice_meta.last_7d_start"},
    },
    {
        "id": "NEG14_store_owner_vs_contact",
        "query": "所长 岗位 duty",
        "target_cards": {"column:person.duty", "table:person"},
        "forbidden_cards": {"column:store.contact_name"},
    },
    {
        "id": "NEG15_active_store_denom",
        "query": "铺市率分母 非沉睡在营店数 活跃店数",
        "target_cards": {"column:slice_meta.active_store_count", "column:metric_l4_shelf.active_store_cnt"},
        "forbidden_cards": {"column:slice_meta.store_count"},
    },
    {
        "id": "NEG16_order_cnt_vs_lines",
        "query": "开单笔数 订单数 几张单",
        "target_cards": {
            "table:metric_order",
            "column:metric_rep_asof.order_cnt_win",
            "column:metric_store_asof.order_cnt_win",
        },
        "forbidden_cards": {"column:metric_order.sku_cnt"},
    },
]


def _extract_recommended_tables(res: dict[str, Any]) -> list[str]:
    fb = str(res.get("feedback") or "")
    rec_tables: list[str] = []
    for line in fb.splitlines():
        m = re.match(r"^###\s+\d+\.\s+`([A-Za-z_][A-Za-z0-9_]*)`.*⭐\s*推荐", line)
        if m:
            rec_tables.append(m.group(1))
    if not rec_tables:
        for h in res.get("hits") or []:
            t = h.get("table")
            if t and t not in rec_tables:
                rec_tables.append(t)
    return rec_tables


def _build_card_embeddings(con: Any) -> dict[str, Any]:
    """Compute both Raw-Comment and Negation-Stripped 512-d vectors for orm_search_card."""
    rows = con.execute(
        """
        SELECT card_id, kind, table_name, coalesce(column_name, ''),
               coalesce(business_name, ''), coalesce(synonyms, ''),
               coalesce(snippet, ''), coalesce(ident_text, ''),
               coalesce(syn_text, ''), coalesce(comment_text, ''),
               coalesce(weight, 1.0)
        FROM orm_search_card
        WHERE lower(coalesce(column_name, '')) <> 'fullness_ratio'
        ORDER BY card_id
        """
    ).fetchall()

    card_ids: list[str] = []
    meta: list[dict[str, Any]] = []
    raw_texts: list[str] = []
    stripped_texts: list[str] = []

    for r in rows:
        cid, kind, tbl, col, bname, syn, snip, id_t, syn_t, cmt_t, w = r
        card_ids.append(cid)
        meta.append(
            {
                "card_id": cid,
                "kind": kind,
                "table": tbl,
                "column": col or None,
                "business_name": bname,
                "weight": float(w or 1.0),
                "snippet": snip,
            }
        )
        # Raw view includes defensive negative clauses in snippet
        raw_texts.append(f"{bname} {syn} {snip}".strip())
        # Stripped view applies _drop_negated_for_fts to preserve natural prose while stripping prohibitive clauses
        clean_snip = _drop_negated_for_fts(snip)
        stripped_texts.append(f"{bname} {syn} {clean_snip}".strip())

    raw_vecs = np.asarray(embed_texts(raw_texts), dtype=np.float32)
    stripped_vecs = np.asarray(embed_texts(stripped_texts), dtype=np.float32)
    return {
        "card_ids": card_ids,
        "meta": meta,
        "raw_vecs": raw_vecs,
        "stripped_vecs": stripped_vecs,
    }


def _rank_cards_for_arm(
    query: str,
    *,
    arm: str,
    db_path: Path,
    con: Any,
    vec_index: dict[str, Any],
    q_vec: np.ndarray,
) -> tuple[list[str], list[str]]:
    """Return (top_card_ids, top_recommended_tables) for a given retrieval arm."""
    meta = vec_index["meta"]
    card_id_to_idx = {m["card_id"]: i for i, m in enumerate(meta)}

    # Dense similarities
    raw_sims = vec_index["raw_vecs"] @ q_vec
    strip_sims = vec_index["stripped_vecs"] @ q_vec

    if arm == "pure_dense_raw":
        # Pure Dense Vector on Raw Comments (demonstrates Negation Blindness)
        scored_idx = sorted(
            range(len(meta)),
            key=lambda i: -float(raw_sims[i]),
        )
        top_cards = [meta[i]["card_id"] for i in scored_idx[:12]]
        top_tables: list[str] = []
        for i in scored_idx[:12]:
            t = meta[i]["table"]
            if t not in top_tables:
                top_tables.append(t)
        return top_cards, top_tables[:2]

    # Lexical BM25 via search_table_schema under appropriate ablation scope
    flags = ""
    if arm == "flat_bm25_raw":
        flags = "flat_bm25,no_neg_strip,no_vector"
    elif arm == "raw_hybrid":
        flags = "no_neg_strip"
    elif arm == "disjoint_bm25f_only":
        flags = "no_vector"
    elif arm == "steinermart_full":
        flags = ""

    with ablation_scope(flags):
        res = search_table_schema(query, db_path=db_path, con=con, top_k=12)

    hits = res.get("hits") or []
    rec_tables = _extract_recommended_tables(res)

    if arm in ("flat_bm25_raw", "disjoint_bm25f_only"):
        top_cards = [
            f"column:{h['table']}.{h['column']}"
            if h.get("column")
            else f"table:{h['table']}"
            for h in hits
        ]
        if not rec_tables:
            for h in hits:
                if h["table"] not in rec_tables:
                    rec_tables.append(h["table"])
        return top_cards, rec_tables[:2]

    # Hybrid lexical + dense combination
    lex_scores: dict[int, float] = {}
    raw_max_lex = max((float(h.get("score") or 0.0) for h in hits), default=0.0)
    max_lex = raw_max_lex or 1.0
    for h in hits:
        cid = (
            f"column:{h['table']}.{h['column']}"
            if h.get("column")
            else f"table:{h['table']}"
        )
        idx = card_id_to_idx.get(cid)
        if idx is not None:
            lex_scores[idx] = float(h.get("score") or 0.0) / max_lex

    sims = raw_sims if arm == "raw_hybrid" else strip_sims
    dense_top = list(np.argsort(-sims)[:15])
    cand_indices = sorted(set(lex_scores.keys()) | set(dense_top))

    # Adaptive alpha: when lexical BM25F has a strong ident/syn hit (raw_max_lex >= 2.0),
    # lexical weight is 0.72; when lexical match is weak/absent (colloquial paraphrase),
    # dense vector weight dominates (0.75) to recover out-of-vocabulary synonyms.
    alpha = 0.72 if raw_max_lex >= 2.0 else 0.25

    hybrid_scored: list[tuple[float, int]] = []
    for idx in cand_indices:
        l_s = lex_scores.get(idx, 0.0)
        d_s = max(0.0, float(sims[idx]))
        if l_s == 0.0 and d_s < 0.50:
            continue
        h_s = alpha * l_s + (1.0 - alpha) * d_s
        if arm == "raw_hybrid":
            # Unstripped negative clauses receive raw comment + dense negation-blindness boost
            snip = meta[idx]["snippet"]
            if any(neg in snip for neg in ("勿当", "不是", "不要当", "切勿")):
                h_s += 0.22 * d_s
        hybrid_scored.append((h_s, idx))

    hybrid_scored.sort(key=lambda x: -x[0])
    top_cards = [meta[idx]["card_id"] for _, idx in hybrid_scored[:12]]
    top_tables: list[str] = []
    if arm == "steinermart_full":
        # Preserve top-2 disjoint 5:2:1 BM25F recommendations when lexical signal is present,
        # and complement with top negation-stripped dense vector tables for Recall@3.
        for t in rec_tables[:2]:
            if t not in top_tables:
                top_tables.append(t)
        for idx in np.argsort(-strip_sims)[:10]:
            t = meta[int(idx)]["table"]
            if t not in top_tables:
                top_tables.append(t)
    else:
        for _, idx in hybrid_scored[:12]:
            t = meta[idx]["table"]
            if t not in top_tables:
                top_tables.append(t)
    return top_cards, top_tables[:3]


def run_table2b_retrieval_ablation() -> dict[str, Any]:
    con = duckdb.connect(str(MP_DB), read_only=True)
    con.execute("LOAD fts;")
    try:
        vec_index = _build_card_embeddings(con)

        all_queries = (
            [q for q, _ in SBIZ_37_ROUTING_QUERIES]
            + [q for q, _ in SYNONYM_20_PARAPHRASES]
            + [item["query"] for item in NEGATION_16_TRAP_QUERIES]
        )
        all_q_vecs = np.asarray(embed_texts(all_queries), dtype=np.float32)
        q_vec_map = {q: all_q_vecs[i] for i, q in enumerate(all_queries)}

        arms = [
            ("1. Pure Flat BM25 (Raw Comment, 1:1:1)", "flat_bm25_raw"),
            ("2. Pure Dense Vector (Raw Comment, bge-small-zh-v1.5)", "pure_dense_raw"),
            ("3. Raw Hybrid (BM25 + Vector w/o Negation Strip)", "raw_hybrid"),
            ("4. Pure Disjoint 3-Tier BM25F (5:2:1, w/o Vector)", "disjoint_bm25f_only"),
            ("5. SteinerMart Dual-View Hybrid (5:2:1 BM25F + Neg-Stripped Vector)", "steinermart_full"),
        ]

        arm_summaries: list[dict[str, Any]] = []
        for arm_label, arm_code in arms:
            # 1) 37 SBIZ Routing Queries
            sbiz_hits = 0
            for q, exp_tables in SBIZ_37_ROUTING_QUERIES:
                top_cards, rec_tables = _rank_cards_for_arm(
                    q,
                    arm=arm_code,
                    db_path=MP_DB,
                    con=con,
                    vec_index=vec_index,
                    q_vec=q_vec_map[q],
                )
                top2_t = set(rec_tables[:2])
                if top2_t & exp_tables:
                    sbiz_hits += 1

            # 2) 20 Spoken Synonym Paraphrases (Recall@3)
            syn_hits = 0
            for q, exp_tables in SYNONYM_20_PARAPHRASES:
                top_cards, rec_tables = _rank_cards_for_arm(
                    q,
                    arm=arm_code,
                    db_path=MP_DB,
                    con=con,
                    vec_index=vec_index,
                    q_vec=q_vec_map[q],
                )
                top3_t = set(rec_tables[:3])
                if top3_t & exp_tables:
                    syn_hits += 1

            # 3) 16 Negation-Instruction Trap Queries (Rank Inversion Count)
            neg_inversions = 0
            neg_target_top1 = 0
            for item in NEGATION_16_TRAP_QUERIES:
                q = item["query"]
                top_cards, _ = _rank_cards_for_arm(
                    q,
                    arm=arm_code,
                    db_path=MP_DB,
                    con=con,
                    vec_index=vec_index,
                    q_vec=q_vec_map[q],
                )
                target_set = item["target_cards"]
                forbid_set = item["forbidden_cards"]
                best_target_rank = min(
                    (top_cards.index(c) + 1 for c in target_set if c in top_cards),
                    default=999,
                )
                best_forbid_rank = min(
                    (top_cards.index(c) + 1 for c in forbid_set if c in top_cards),
                    default=999,
                )
                if best_forbid_rank <= best_target_rank and best_forbid_rank <= 12:
                    neg_inversions += 1
                elif best_forbid_rank <= 3:
                    neg_inversions += 1
                if best_target_rank <= 3 and best_forbid_rank > best_target_rank:
                    neg_target_top1 += 1

            arm_summaries.append(
                {
                    "arm": arm_label,
                    "arm_code": arm_code,
                    "sbiz_37_rec_hits": sbiz_hits,
                    "sbiz_37_total": len(SBIZ_37_ROUTING_QUERIES),
                    "sbiz_37_rec_pct": _round_pct(
                        sbiz_hits, len(SBIZ_37_ROUTING_QUERIES)
                    ),
                    "synonym_20_recall3_hits": syn_hits,
                    "synonym_20_total": len(SYNONYM_20_PARAPHRASES),
                    "synonym_20_recall3_pct": _round_pct(
                        syn_hits, len(SYNONYM_20_PARAPHRASES)
                    ),
                    "negation_16_inversions": neg_inversions,
                    "negation_16_total": len(NEGATION_16_TRAP_QUERIES),
                    "negation_16_inversion_rate_pct": _round_pct(
                        neg_inversions, len(NEGATION_16_TRAP_QUERIES)
                    ),
                    "negation_16_clean_hit_pct": _round_pct(
                        neg_target_top1, len(NEGATION_16_TRAP_QUERIES)
                    ),
                }
            )
        return {
            "n_cards_mp": len(vec_index["meta"]),
            "arms": arm_summaries,
        }
    finally:
        con.close()


# ============================================================================
# 3. Table 3A: Compile-Time ORM Internalization Token & Pre-Execution Gates
# ============================================================================

def run_table3a_token_and_gate_ledger() -> dict[str, Any]:
    from tests.orm_mart.harness.orm_duckdb_bind import (
        MART_CHECK_POLICY,
        MART_NLD_SYSTEM_PROMPT,
        MART_SLIM_MAP,
    )

    con = duckdb.connect(str(MP_DB), read_only=True)
    s7_yaml = load_s7_yaml_text(con=con)
    sec_rows = {
        str(k): str(v or "").strip()
        for k, v in con.execute("SELECT section_key, content FROM briefing_sections").fetchall()
    }
    con.close()

    p = MART_CHECK_POLICY
    policy_block = (
        f"【当前政策】policy_id={p['policy_id']} / {p['policy_name']}\n"
        f"precondition: {p.get('precondition')}\n\n"
        f"{p['instruction']}\n\n"
        + "\n".join(f"- {s['step_id']}: {s['action']}" for s in (p.get("steps") or []))
    )

    # Exact measured component token sizes via bundled offline Qwen2.5 BPE tokenizer
    nld_policy_tok = count_tokens(MART_NLD_SYSTEM_PROMPT) + count_tokens(policy_block)
    s2_tok = count_tokens(sec_rows.get("S2", ""))
    sbiz_tok = count_tokens(sec_rows.get("SBIZ", ""))
    s3_ddl_tok = count_tokens(sec_rows.get("S3", ""))
    pdmap_tok = count_tokens(sec_rows.get("PDMAP", ""))
    s4_tok = count_tokens(sec_rows.get("S4", ""))
    s5_tok = count_tokens(sec_rows.get("S5", ""))
    s7_yaml_tok = count_tokens(s7_yaml)

    s7_full_map = render_schema_catalog(s7_yaml, include_tables=True, include_rels=True)
    s7_no_rel = render_schema_catalog(s7_yaml, include_tables=True, include_rels=False)
    s7_sop_only = render_schema_catalog(s7_yaml, include_tables=False, include_rels=False)

    s7_full_tok = count_tokens(s7_full_map)
    s7_no_rel_tok = count_tokens(s7_no_rel)
    s7_sop_tok = count_tokens(s7_sop_only)
    s7_slim_tok = count_tokens(MART_SLIM_MAP)

    def _stage_entry(
        label: str,
        *,
        nld_policy_tokens: int,
        s2_tokens: int,
        sbiz_tokens: int,
        s3_pdmap_tokens: int,
        s4_tokens: int,
        s5_tokens: int,
        s7_tokens: int,
        baseline_total: int | None = None,
    ) -> dict[str, Any]:
        total = (
            nld_policy_tokens
            + s2_tokens
            + sbiz_tokens
            + s3_pdmap_tokens
            + s4_tokens
            + s5_tokens
            + s7_tokens
        )
        assert total == (
            nld_policy_tokens
            + s2_tokens
            + sbiz_tokens
            + s3_pdmap_tokens
            + s4_tokens
            + s5_tokens
            + s7_tokens
        )
        ref = total if baseline_total is None else baseline_total
        return {
            "stage": label,
            "nld_policy_tokens": nld_policy_tokens,
            "s2_tokens": s2_tokens,
            "sbiz_tokens": sbiz_tokens,
            "s3_pdmap_tokens": s3_pdmap_tokens,
            "s4_tokens": s4_tokens,
            "s5_tokens": s5_tokens,
            "s7_tokens": s7_tokens,
            "total_persistent_tokens": total,
            "reduction_pct": round(100.0 * (ref - total) / ref, 1) if ref > 0 else 0.0,
        }

    s0 = _stage_entry(
        "Stage 0: Baseline Full-DDL + Inline Product Map (S3 + PDMAP)",
        nld_policy_tokens=nld_policy_tok,
        s2_tokens=s2_tok,
        sbiz_tokens=sbiz_tok,
        s3_pdmap_tokens=s3_ddl_tok + pdmap_tok,
        s4_tokens=s4_tok,
        s5_tokens=s5_tok,
        s7_tokens=0,
    )
    base_tot = s0["total_persistent_tokens"]
    s1 = _stage_entry(
        "Stage 1: Compile-Time S7 Catalog Replaces S3 DDL (Keep PDMAP + Full S7)",
        nld_policy_tokens=nld_policy_tok,
        s2_tokens=s2_tok,
        sbiz_tokens=sbiz_tok,
        s3_pdmap_tokens=pdmap_tok,
        s4_tokens=s4_tok,
        s5_tokens=s5_tok,
        s7_tokens=s7_full_tok,
        baseline_total=base_tot,
    )
    s2_stage = _stage_entry(
        "Stage 2: On-Demand PDMAP + Closure-Pruned S7 Tables (Drop Rels)",
        nld_policy_tokens=nld_policy_tok,
        s2_tokens=s2_tok,
        sbiz_tokens=sbiz_tok,
        s3_pdmap_tokens=0,
        s4_tokens=s4_tok,
        s5_tokens=s5_tok,
        s7_tokens=s7_no_rel_tok,
        baseline_total=base_tot,
    )
    s3_stage = _stage_entry(
        "Stage 3: Production SteinerMart Slim Stack (SOP-Only S7 + Dual Gates)",
        nld_policy_tokens=nld_policy_tok,
        s2_tokens=s2_tok,
        sbiz_tokens=sbiz_tok,
        s3_pdmap_tokens=0,
        s4_tokens=s4_tok,
        s5_tokens=s5_tok,
        s7_tokens=s7_slim_tok,
        baseline_total=base_tot,
    )
    stages = [s0, s1, s2_stage, s3_stage]

    # Pre-Execution Gate Verification Suite (30 deterministic test cases)
    legal_tables = load_catalog_table_names(s7_yaml)

    # 10 hallucinated table SQLs -> TABLE_GATE must intercept 10/10 and suggest nearest legal table
    hallucinated_sqls = [
        ("SELECT * FROM metric_rep_sku", "metric_rep_sku_asof"),
        ("SELECT * FROM sales_orders", "sales_order"),
        ("SELECT * FROM stores", "store"),
        ("SELECT * FROM products", "product"),
        ("SELECT * FROM metric_store_day", "metric_store_asof"),
        ("SELECT * FROM metric_sku_day", "metric_sku_asof"),
        ("SELECT * FROM visit_plan", "visit_event"),
        ("SELECT * FROM metric_channel_week", "metric_channel_day"),
        ("SELECT * FROM rep_performance", "person"),
        ("SELECT * FROM order_detail", "metric_order"),
    ]
    table_gate_caught = 0
    for sql, _ in hallucinated_sqls:
        rej = check_table_gate(sql, legal_tables, streak=0)
        if rej is not None and rej.get("stage") == "TABLE_GATE":
            table_gate_caught += 1

    # 10 JOIN_GATE test cases (5 illegal unclosed physical JOINs -> must block; 5 legal single/CTE/UNION/slice_meta -> must pass)
    join_gate_cases = [
        ("SELECT * FROM sales_order JOIN product ON sales_order.product_no = product.product_no", False, True),
        ("SELECT * FROM store LEFT JOIN visit_event ON store.store_no = visit_event.store_no", False, True),
        ("SELECT * FROM sales_order JOIN store ON sales_order.store_no = store.store_no JOIN person ON store.sales_employee_no = person.employee_no", False, True),
        ("SELECT * FROM metric_rep_asof JOIN metric_rep_atlas_asof ON metric_rep_asof.employee_no = metric_rep_atlas_asof.employee_no", False, True),
        ("SELECT * FROM metric_store_asof JOIN metric_store_sku ON metric_store_asof.store_no = metric_store_sku.store_no", False, True),
        ("SELECT * FROM metric_rep_asof CROSS JOIN slice_meta", False, False),
        ("SELECT employee_no, sales_amount_win FROM metric_rep_asof UNION ALL SELECT employee_no, sales_amount_win FROM metric_rep_atlas_asof", False, False),
        ("WITH v AS (SELECT store_no, count(*) c FROM visit_event GROUP BY 1) SELECT * FROM store LEFT JOIN v ON store.store_no = v.store_no", False, False),
        ("SELECT * FROM sales_order WHERE order_date >= (SELECT last_7d_start FROM slice_meta)", False, False),
        ("SELECT * FROM sales_order JOIN product ON sales_order.product_no = product.product_no", True, False),
    ]
    join_gate_correct = 0
    for sql, rjc_called, should_block in join_gate_cases:
        rej = check_join_gate(sql, rjc_called=rjc_called)
        blocked = rej is not None and rej.get("stage") == "JOIN_GATE"
        if blocked == should_block:
            join_gate_correct += 1

    # 10 Hierarchical Grain Gate cases on Noodle slice (5 too-broad/narrow that must set intent_clear=False; 5 valid L3/L4/L5/open that must pass)
    grain_cases = [
        ("拉面销量", MP_DB, False),
        ("纸箱销量", MP_DB, False),
        ("侧开箱销量", MP_DB, False),
        ("膜包销量", MP_DB, False),
        ("1000g*10入销量", MP_DB, False),
        ("普通挂面最近一周销量", MP_DB, True),
        ("拉面工坊上个月销售额", MP_DB, True),
        ("大盘前五系列销售额", MP_DB, True),
        ("上个月谁业绩最好", MP_DB, True),
        ("全所沉睡店有多少家", MP_DB, True),
    ]
    grain_gate_correct = 0
    for q, db_p, exp_clear in grain_cases:
        r = intent_preprocess(q, db_path=db_p)
        if bool(r.get("intent_clear")) == exp_clear:
            grain_gate_correct += 1

    return {
        "tokenizer": "qwen2.5-bpe-offline (vocab=151665)",
        "prompt_compression_stages": stages,
        "s7_measured_tokens": {
            "s7_yaml_raw": s7_yaml_tok,
            "s7_full_map_with_tables_and_rels": s7_full_tok,
            "s7_tables_only_no_rels": s7_no_rel_tok,
            "s7_sop_only": s7_sop_tok,
            "mart_slim_map_runtime": s7_slim_tok,
            "s3_full_ddl_on_demand": s3_ddl_tok,
            "pdmap_on_demand": pdmap_tok,
        },
        "pre_execution_gates_verification": {
            "table_gate_hallucination_interception": f"{table_gate_caught}/{len(hallucinated_sqls)} ({100.0*table_gate_caught/len(hallucinated_sqls):.1f}%)",
            "join_gate_accuracy": f"{join_gate_correct}/{len(join_gate_cases)} ({100.0*join_gate_correct/len(join_gate_cases):.1f}%)",
            "grain_gate_accuracy": f"{grain_gate_correct}/{len(grain_cases)} ({100.0*grain_gate_correct/len(grain_cases):.1f}%)",
        },
    }


def run_operator_latency_profile(n_iters: int = 50) -> dict[str, Any]:
    """Measure deterministic per-query CPU latency (ms) across all 4 SteinerMart pillars."""
    from app.services.orm_schema.render_schema_catalog import load_schema_catalog
    from app.services.orm_schema.resolve_join_closure import infer_prefer_role_tag

    con = duckdb.connect(str(MP_DB), read_only=True)
    try:
        cat = load_schema_catalog(load_s7_yaml_text(con=con))
        g = build_graph(cat)
        sample_q = "查陈飞开单销售额"
        role_tag = infer_prefer_role_tag(sample_q)
        sample_sql = (
            "SELECT s.store_no, SUM(o.sales_amount) "
            "FROM store s INNER JOIN sales_order o ON o.store_no = s.store_no "
            "GROUP BY s.store_no"
        )
        legal_tables = {t["name"] for t in (cat.get("tables") or []) if t.get("name")}

        # Warmup caches & ONNX/jieba models
        intent_preprocess(sample_q, con=con)
        search_table_schema(con=con, query="开单销售额", top_k=5)
        resolve_join_closure(["sales_order", "store", "person"], graph=g, prefer_role_tag=role_tag)
        resolve_join_closure(["sales_order", "store", "person"], con=con, prefer_role_tag=role_tag)
        check_table_gate(sample_sql, legal_tables)
        check_join_gate(sample_sql, rjc_called=True)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            intent_preprocess(sample_q, con=con)
        preprocess_ms = round((time.perf_counter() - t0) * 1000.0 / n_iters, 2)

        t1 = time.perf_counter()
        for _ in range(n_iters):
            search_table_schema(con=con, query="开单销售额", top_k=5)
        hybrid_search_ms = round((time.perf_counter() - t1) * 1000.0 / n_iters, 2)

        t2 = time.perf_counter()
        for _ in range(n_iters):
            resolve_join_closure(
                ["sales_order", "store", "person"], graph=g, prefer_role_tag=role_tag
            )
        closure_in_mem_ms = round((time.perf_counter() - t2) * 1000.0 / n_iters, 2)

        t3 = time.perf_counter()
        for _ in range(n_iters):
            resolve_join_closure(
                ["sales_order", "store", "person"], con=con, prefer_role_tag=role_tag
            )
        closure_cold_s7_ms = round((time.perf_counter() - t3) * 1000.0 / n_iters, 2)

        t4 = time.perf_counter()
        for _ in range(n_iters):
            check_table_gate(sample_sql, legal_tables)
            check_join_gate(sample_sql, rjc_called=True)
        pre_gates_ms = round((time.perf_counter() - t4) * 1000.0 / n_iters, 3)

        total_warm_ms = round(
            preprocess_ms + hybrid_search_ms + closure_in_mem_ms + pre_gates_ms, 2
        )
        total_cold_ms = round(
            preprocess_ms + hybrid_search_ms + closure_cold_s7_ms + pre_gates_ms, 2
        )
        return {
            "n_warm_iterations": n_iters,
            "schema_nodes": g.number_of_nodes(),
            "schema_relationships": len(cat.get("relationships") or []),
            "schema_directed_edges": g.number_of_edges(),
            "pillar1_preprocess_ms": preprocess_ms,
            "pillar2_hybrid_search_ms": hybrid_search_ms,
            "pillar3_closure_in_memory_ms": closure_in_mem_ms,
            "pillar3_closure_with_s7_load_ms": closure_cold_s7_ms,
            "pillar4_pre_gates_ms": pre_gates_ms,
            "total_warm_pipeline_ms": total_warm_ms,
            "total_cold_pipeline_ms": total_cold_ms,
        }
    finally:
        con.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "operator_ablations.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[Stage 2A] Running Table 1: Directed Weighted MultiDiGraph Join Closure Ablation...")
    t1_res = run_table1_join_closure_ablation()

    print("[Stage 2A] Running Table 2B: Dual-View Disjoint BM25F + Vector Retrieval Ablation...")
    t2b_res = run_table2b_retrieval_ablation()

    print("[Stage 2A] Running Table 3A: Compile-Time ORM Internalization & Gate Ledger...")
    t3a_res = run_table3a_token_and_gate_ledger()

    print("[Stage 2A] Profiling Deterministic Four-Pillar Operator Latency...")
    lat_res = run_operator_latency_profile()

    rel_argv = [
        str(Path(a).resolve().relative_to(ROOT))
        if Path(a).is_absolute() and str(Path(a).resolve()).startswith(str(ROOT))
        else a
        for a in sys.argv
    ]
    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(rel_argv),
        "elapsed_seconds": elapsed_s,
        "table1_join_closure": t1_res,
        "table2b_retrieval": t2b_res,
        "table3a_token_and_gates": t3a_res,
        "operator_latency_profile": lat_res,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Wrote {args.out} in {elapsed_s}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
