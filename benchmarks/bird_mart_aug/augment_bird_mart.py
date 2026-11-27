#!/usr/bin/env python3
"""BIRD / Spider 2.0 Hybrid Fact-Mart & Defensive-Comment Augmentation Benchmark.

This module bridges the gap between normalized academic Text-to-SQL benchmarks
(BIRD / Spider) and real enterprise data warehouses by systematically injecting:
  1. Pre-aggregated Materialized Summary Marts (`metric_*`) with denormalized FKs
     (creating realistic "wormhole edges" and cross-grain fan-out traps).
  2. Defensive Negative Column Comments (e.g., "Do NOT use as sales revenue;
     use sales_amount instead" / "奖励积分；勿当销售额") to evaluate retriever
     immunity against Negative-Instruction Pollution.

Usage:
  python benchmarks/bird_mart_aug/augment_bird_mart.py --demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.orm_schema.resolve_join_closure import resolve_join_closure
from app.services.orm_schema.schema_graph import build_graph
from app.services.orm_schema.negation_strip import _drop_negated_for_fts
from tests.orm_code_graph.tools.resolve_join_closure import (
    resolve_join_closure as resolve_unweighted_baseline,
)
from tests.orm_code_graph.graph.build_schema_graph import (
    build_graph as build_unweighted_graph,
)


def build_synthetic_bird_hybrid_catalog() -> dict[str, Any]:
    """Construct a representative Hybrid Fact+Mart catalog modeled on BIRD retail/finance schemas."""
    return {
        "schema_version": 1,
        "dataset": {
            "id": "bird_retail_hybrid_mart",
            "description": "BIRD-style 3NF schema augmented with enterprise materialized metric_* marts",
        },
        "tables": [
            {
                "name": "person",
                "kind": "table",
                "role": "dim",
                "business_name": "Sales Representative",
                "primary_key": ["employee_no"],
                "can_drive": True,
            },
            {
                "name": "store",
                "kind": "table",
                "role": "dim",
                "business_name": "Retail Store",
                "primary_key": ["store_no"],
                "can_drive": True,
            },
            {
                "name": "product",
                "kind": "table",
                "role": "dim",
                "business_name": "Product SKU",
                "primary_key": ["product_no"],
            },
            {
                "name": "sales_order",
                "kind": "table",
                "role": "fact",
                "business_name": "Sales Order Line",
                "primary_key": ["order_no", "product_no"],
            },
            {
                "name": "visit_event",
                "kind": "table",
                "role": "fact",
                "business_name": "Store Visit Check-in",
                "primary_key": ["visit_id"],
            },
            {
                "name": "metric_rep_asof",
                "kind": "table",
                "role": "summary",
                "business_name": "Rep Window Summary Mart",
                "primary_key": ["employee_no"],
            },
            {
                "name": "metric_rep_atlas_asof",
                "kind": "table",
                "role": "summary",
                "business_name": "Rep x Category Summary Mart",
                "primary_key": ["employee_no", "atlas_l3"],
            },
            {
                "name": "metric_sku_best_store",
                "kind": "table",
                "role": "summary",
                "business_name": "SKU Champion Store Mart",
                "primary_key": ["product_no"],
            },
            {
                "name": "metric_store_sku",
                "kind": "table",
                "role": "summary",
                "business_name": "Store x SKU Replenishment Mart",
                "primary_key": ["store_no", "product_no"],
            },
        ],
        "relationships": [
            {
                "name": "sales_order_employee_no__person_employee_no",
                "from_table": "sales_order",
                "to_table": "person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Order writer (引单人)",
                "source": "fk",
                "role_tag": "引单",
                "path_label": "引单人",
            },
            {
                "name": "store_sales_employee_no__person_employee_no",
                "from_table": "store",
                "to_table": "person",
                "on": [["sales_employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Store owner rep (门店归属业代)",
                "source": "fk",
                "role_tag": "归属",
                "path_label": "门店归属业代",
            },
            {
                "name": "sales_order_store_no__store_store_no",
                "from_table": "sales_order",
                "to_table": "store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Order store",
                "source": "fk",
                "path_label": "谁买过",
            },
            {
                "name": "sales_order_product_no__product_product_no",
                "from_table": "sales_order",
                "to_table": "product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Order SKU",
                "source": "fk",
                "path_label": "谁买过",
            },
            {
                "name": "visit_event_store_no__store_store_no",
                "from_table": "visit_event",
                "to_table": "store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Visited store",
                "source": "fk",
                "role_tag": "门店维",
                "join_default": "left",
            },
            {
                "name": "metric_rep_asof_employee_no__person_employee_no",
                "from_table": "metric_rep_asof",
                "to_table": "person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Rep summary FK",
                "source": "fk",
            },
            {
                "name": "metric_rep_atlas_asof_employee_no__person_employee_no",
                "from_table": "metric_rep_atlas_asof",
                "to_table": "person",
                "on": [["employee_no", "employee_no"]],
                "cardinality": "n:1",
                "role": "Rep category summary FK",
                "source": "fk",
            },
            {
                "name": "metric_sku_best_store_product_no__product_product_no",
                "from_table": "metric_sku_best_store",
                "to_table": "product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Denormalized SKU wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "冠军店",
            },
            {
                "name": "metric_sku_best_store_best_store_no__store_store_no",
                "from_table": "metric_sku_best_store",
                "to_table": "store",
                "on": [["best_store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Champion store FK",
                "source": "fk",
                "path_label": "冠军店",
            },
            {
                "name": "metric_store_sku_product_no__product_product_no",
                "from_table": "metric_store_sku",
                "to_table": "product",
                "on": [["product_no", "product_no"]],
                "cardinality": "n:1",
                "role": "Denormalized SKU wormhole",
                "source": "fk",
                "role_tag": "虫洞",
                "wormhole": True,
                "path_label": "店×SKU周转",
            },
            {
                "name": "metric_store_sku_store_no__store_store_no",
                "from_table": "metric_store_sku",
                "to_table": "store",
                "on": [["store_no", "store_no"]],
                "cardinality": "n:1",
                "role": "Store replenishment FK",
                "source": "fk",
                "path_label": "店×SKU周转",
            },
        ],
    }


def run_ablation_demo() -> dict[str, Any]:
    """Compare Unweighted Undirected Closure vs. SteinerMart Directed Weighted Closure."""
    cat = build_synthetic_bird_hybrid_catalog()
    ug = build_unweighted_graph(cat)
    dg = build_graph(cat)

    cases = [
        {
            "id": "TRAP-1 (Dual-Key Cyclic Triangle)",
            "seeds": ["sales_order", "store", "person"],
            "prefer_role_tag": "引单",
        },
        {
            "id": "TRAP-2 (Materialized Wormhole Detour)",
            "seeds": ["sales_order", "product", "store"],
            "prefer_role_tag": "引单",
        },
        {
            "id": "TRAP-3 (Cross-Grain Mart Fan-Out)",
            "seeds": ["metric_rep_asof", "metric_rep_atlas_asof"],
            "prefer_role_tag": "引单",
        },
        {
            "id": "TRAP-4 (Zero-Visit Entity Preservation)",
            "seeds": ["visit_event", "store"],
            "prefer_role_tag": "归属",
        },
    ]

    report: list[dict[str, Any]] = []
    for c in cases:
        base_res = resolve_unweighted_baseline(c["seeds"], catalog=cat, graph=ug)
        our_res = resolve_join_closure(
            c["seeds"],
            catalog=cat,
            graph=dg,
            prefer_role_tag=c["prefer_role_tag"],
        )
        report.append(
            {
                "case": c["id"],
                "seeds": c["seeds"],
                "baseline_unweighted": {
                    "status": base_res["status"],
                    "edge_count": len(base_res.get("edges") or []),
                    "edges": [e["on_sql"] for e in (base_res.get("edges") or [])],
                    "fanout_warning": base_res.get("fanout_warning"),
                    "driving_table": base_res.get("driving_table"),
                },
                "steinermart_directed": {
                    "status": our_res["status"],
                    "edge_count": len(our_res.get("edges") or []),
                    "edges": [
                        f"{e['left_table']} {e['join_type'].upper()} JOIN {e['right_table']} ON {e['on_sql']}"
                        for e in (our_res.get("edges") or [])
                    ],
                    "fanout_warning": our_res.get("fanout_warning"),
                    "driving_table": our_res.get("driving_table"),
                },
            }
        )

    neg_samples = [
        "奖励积分金额；勿当销售额；非成交单价",
        "进店打卡人；不是门店归属业代；严禁把打卡当开单业代",
    ]
    neg_report = [
        {"raw_comment_for_llm": s, "stripped_for_fts_index": _drop_negated_for_fts(s)}
        for s in neg_samples
    ]
    return {"graph_closure_ablation": report, "negation_stripping_ablation": neg_report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run comparative ablation demo")
    args = parser.parse_args()
    if args.demo:
        res = run_ablation_demo()
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
