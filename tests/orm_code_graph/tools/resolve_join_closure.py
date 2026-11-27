#!/usr/bin/env python3
"""resolve_join_closure — JOIN path closure over schema_catalog relationships (§8).

LLM-facing: given seed tables, return unique JOIN edges or ≤3 ambiguous candidates.
Does not invent ON outside the catalog map. Does not execute SQL.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations, product
from pathlib import Path
from typing import Any, Literal

import networkx as nx

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tests.orm_code_graph.graph.build_schema_graph import build_graph  # noqa: E402
from tests.orm_code_graph.tools.render_schema_catalog import (  # noqa: E402
    load_schema_catalog,
)

DEFAULT_CATALOG = _ROOT / "tests/orm_code_graph/models/schema_catalog.yml"
TOOL_NAME = "resolve_join_closure"
TOOL_DESCRIPTION = """根据种子物理表名，在【关系地图】上补全 JOIN 中间表与 ON 条件。

输入：seeds=拟关联的物理表名列表（来自 search_table_schema 汇总）。

输出：
- status=unique：唯一路径，edges 为应采用的 JOIN；
- status=ambiguous：等长多路径，candidates 最多 3 条，由调用方按意图选且仅选一条；
- status=failed：不连通/未知表等，不可写 JOIN。

约束：不发明地图外关联；不返回业务数据行。"""

Prefer = Literal["shortest", "fk_first"]
MAX_CANDIDATES = 3


def on_sql_for_hop(
    rel: dict[str, Any], left_table: str, right_table: str
) -> str:
    """Render ON for traversing left→right using catalog edge orientation."""
    pairs: list[tuple[str, str]] = list(rel["on"])
    ft, tt = rel["from_table"], rel["to_table"]
    if left_table == ft and right_table == tt:
        return " AND ".join(f"{left_table}.{fc} = {right_table}.{tc}" for fc, tc in pairs)
    if left_table == tt and right_table == ft:
        return " AND ".join(f"{left_table}.{tc} = {right_table}.{fc}" for fc, tc in pairs)
    raise ValueError(
        f"edge {rel.get('name')} does not connect {left_table!r}-{right_table!r}"
    )


def _edge_use(rel: dict[str, Any], left: str, right: str) -> dict[str, Any]:
    return {
        "name": rel["name"],
        "left_table": left,
        "right_table": right,
        "on_sql": on_sql_for_hop(rel, left, right),
        "source": rel.get("source") or "",
        "role": rel.get("role") or "",
    }


def _prefer_rank_rel(rel: dict[str, Any], prefer: Prefer) -> tuple[int, int, str]:
    """Lower is better."""
    src = str(rel.get("source") or "")
    if prefer == "fk_first":
        fk_pen = 0 if src == "fk" else 1
    else:
        fk_pen = 0
    return (fk_pen, 0 if src == "fk" else 1, str(rel.get("name") or ""))


def _pick_alts(
    alts: list[dict[str, Any]], prefer: Prefer
) -> list[dict[str, Any]]:
    """Return uniquely preferred alt(s); multiple if prefer cannot break ties."""
    if not alts:
        return []
    if len(alts) == 1:
        return alts
    ranked = sorted(alts, key=lambda r: _prefer_rank_rel(r, prefer))
    best = _prefer_rank_rel(ranked[0], prefer)[:2]  # ignore name for tie of quality
    tied = [r for r in ranked if _prefer_rank_rel(r, prefer)[:2] == best]
    if prefer == "fk_first" and len(tied) > 1:
        # still tied on fk/business class → ambiguous among those
        return tied
    if len(tied) == 1:
        return tied
    return tied


def _path_score(edge_uses: list[dict[str, Any]], prefer: Prefer) -> tuple[int, ...]:
    """Lower is better for sorting candidates."""
    n_fk = sum(1 for e in edge_uses if e.get("source") == "fk")
    n = len(edge_uses)
    if prefer == "fk_first":
        return (-n_fk, n)  # more fk first, then shorter
    return (n, -n_fk)


def _node_paths(
    g: nx.Graph, src: str, dst: str, max_path_len: int
) -> list[list[str]]:
    if src == dst:
        return [[src]]
    try:
        paths = list(nx.all_shortest_paths(g, src, dst))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []
    out = [p for p in paths if len(p) - 1 <= max_path_len]
    return out


def _realize_node_path(
    g: nx.Graph, nodes: list[str], prefer: Prefer
) -> list[list[dict[str, Any]]]:
    """Expand a node path into edge-use sequences (cartesian of unresolved alts)."""
    if len(nodes) < 2:
        return [[]]
    hop_choices: list[list[dict[str, Any]]] = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        alts = list(g.edges[a, b]["alts"])
        picked = _pick_alts(alts, prefer)
        if not picked:
            return []
        hop_choices.append([_edge_use(rel, a, b) for rel in picked])
    # Cap explosion: if any hop has >3, keep top-3 by prefer rank of underlying rel
    capped: list[list[dict[str, Any]]] = []
    for choices in hop_choices:
        if len(choices) <= 3:
            capped.append(choices)
        else:
            capped.append(choices[:3])
    realizations = [list(x) for x in product(*capped)]
    return realizations[:12]  # hard cap before pair-level truncate


def _join_path_from_edges(
    nodes: list[str], edges: list[dict[str, Any]], score_hint: str | None
) -> dict[str, Any]:
    tables: list[str] = []
    seen: set[str] = set()
    for n in nodes:
        if n not in seen:
            seen.add(n)
            tables.append(n)
    return {"tables": tables, "edges": edges, "score_hint": score_hint}


def _bfs_join_order(seeds: list[str], edge_uses: list[dict[str, Any]]) -> list[str]:
    if not seeds:
        return []
    adj: dict[str, set[str]] = {}
    for e in edge_uses:
        a, b = e["left_table"], e["right_table"]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        adj.setdefault(a, set())
        adj.setdefault(b, set())
    start = seeds[0]
    order = [start]
    seen = {start}
    q = [start]
    while q:
        u = q.pop(0)
        for v in sorted(adj.get(u, ())):
            if v not in seen:
                seen.add(v)
                order.append(v)
                q.append(v)
    for s in seeds:
        if s not in seen:
            order.append(s)
            seen.add(s)
    return order


def resolve_join_closure(
    seeds: list[str] | None,
    *,
    catalog_path: Path | str | None = None,
    catalog: dict[str, Any] | None = None,
    graph: nx.Graph | None = None,
    max_path_len: int = 4,
    prefer: Prefer = "fk_first",
) -> dict[str, Any]:
    """Resolve JOIN closure for seed tables. See TOOL_DESCRIPTION / design §8."""
    raw = list(seeds or [])
    # normalize: strip, drop empty, dedupe preserve order
    norm: list[str] = []
    seen_s: set[str] = set()
    for s in raw:
        t = str(s or "").strip()
        if not t or t in seen_s:
            continue
        seen_s.add(t)
        norm.append(t)

    def failed(error: str, **extra: Any) -> dict[str, Any]:
        return {
            "ok": False,
            "status": "failed",
            "tool": TOOL_NAME,
            "seeds": norm,
            "tables": [],
            "edges": [],
            "candidates": [],
            "paths": [],
            "ambiguous": [],
            "error": error,
            "prefer": prefer,
            **extra,
        }

    if not norm:
        return failed("empty_seeds")

    if graph is not None:
        g = graph
        cat_obj: dict[str, Any] | None = catalog
    elif catalog is not None:
        cat_obj = catalog
        g = build_graph(catalog)
    else:
        path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG
        cat_obj = load_schema_catalog(path)
        g = build_graph(cat_obj)

    unknown = [t for t in norm if t not in g]
    if unknown:
        return failed("unknown_table", unknown_tables=unknown)

    if len(norm) == 1:
        return {
            "ok": True,
            "status": "unique",
            "tool": TOOL_NAME,
            "seeds": norm,
            "tables": list(norm),
            "edges": [],
            "candidates": [],
            "paths": [],
            "ambiguous": [],
            "error": None,
            "prefer": prefer,
        }

    # Per pair: list of (nodes, edge_uses) realizations that survive prefer,
    # or multiple if ambiguous.
    pair_results: list[dict[str, Any]] = []
    for a, b in combinations(norm, 2):
        node_paths = _node_paths(g, a, b, max_path_len)
        if not node_paths:
            # distinguish no path vs too long
            try:
                plen = nx.shortest_path_length(g, a, b)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return failed(
                    "disconnected",
                    disconnected_pairs=[{"from": a, "to": b}],
                )
            if plen > max_path_len:
                return failed(
                    "path_too_long",
                    path_too_long_pairs=[{"from": a, "to": b, "hops": plen}],
                )
            return failed(
                "disconnected",
                disconnected_pairs=[{"from": a, "to": b}],
            )

        realizations: list[tuple[list[str], list[dict[str, Any]]]] = []
        for np_ in node_paths:
            for edges in _realize_node_path(g, np_, prefer):
                realizations.append((np_, edges))

        if not realizations:
            return failed("disconnected", disconnected_pairs=[{"from": a, "to": b}])

        # Among same hop length (all_shortest already), rank by prefer path score
        best_score = min(_path_score(e, prefer) for _, e in realizations)
        best = [(n, e) for n, e in realizations if _path_score(e, prefer) == best_score]

        # Deduplicate by edge name sequence
        uniq: list[tuple[list[str], list[dict[str, Any]]]] = []
        seen_sig: set[tuple[str, ...]] = set()
        for n, e in best:
            sig = tuple(x["name"] for x in e)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            uniq.append((n, e))

        pair_results.append(
            {
                "from": a,
                "to": b,
                "options": uniq,
            }
        )

    ambiguous_meta = [
        {
            "from": pr["from"],
            "to": pr["to"],
            "n_options": len(pr["options"]),
            "reason": "equal_length_multi_path",
        }
        for pr in pair_results
        if len(pr["options"]) > 1
    ]

    if ambiguous_meta:
        # Build up to 3 full JoinPath candidates.
        # Strategy: take Cartesian of per-pair option indices but only expand
        # ambiguous pairs' alternatives; unique pairs fixed. Cap at MAX_CANDIDATES.
        fixed: dict[tuple[str, str], tuple[list[str], list[dict[str, Any]]]] = {}
        ambi_pairs: list[dict[str, Any]] = []
        for pr in pair_results:
            key = (pr["from"], pr["to"])
            if len(pr["options"]) == 1:
                fixed[key] = pr["options"][0]
            else:
                ambi_pairs.append(pr)

        candidates: list[dict[str, Any]] = []
        # Sort options within each ambiguous pair by path score
        for pr in ambi_pairs:
            pr["options"] = sorted(
                pr["options"], key=lambda ne: _path_score(ne[1], prefer)
            )

        if len(ambi_pairs) == 1:
            pr = ambi_pairs[0]
            for nodes, edges in pr["options"][:MAX_CANDIDATES]:
                # merge fixed edges
                merged_edges = list(edges)
                merged_nodes = list(nodes)
                for _k, (fn, fe) in fixed.items():
                    for e in fe:
                        if e["name"] not in {x["name"] for x in merged_edges}:
                            merged_edges.append(e)
                    for t in fn:
                        if t not in merged_nodes:
                            merged_nodes.append(t)
                hint = "fk_first" if prefer == "fk_first" else "shortest"
                candidates.append(
                    _join_path_from_edges(merged_nodes, merged_edges, hint)
                )
        else:
            # Multiple ambiguous pairs: enumerate limited product of top options
            option_lists = [pr["options"][:2] for pr in ambi_pairs]
            for combo in product(*option_lists):
                if len(candidates) >= MAX_CANDIDATES:
                    break
                merged_edges: list[dict[str, Any]] = []
                merged_nodes: list[str] = list(norm)
                names_seen: set[str] = set()
                for nodes, edges in combo:
                    for e in edges:
                        if e["name"] not in names_seen:
                            names_seen.add(e["name"])
                            merged_edges.append(e)
                    for t in nodes:
                        if t not in merged_nodes:
                            merged_nodes.append(t)
                for _k, (fn, fe) in fixed.items():
                    for e in fe:
                        if e["name"] not in names_seen:
                            names_seen.add(e["name"])
                            merged_edges.append(e)
                    for t in fn:
                        if t not in merged_nodes:
                            merged_nodes.append(t)
                candidates.append(
                    _join_path_from_edges(
                        merged_nodes,
                        merged_edges,
                        "fk_first" if prefer == "fk_first" else "shortest",
                    )
                )

        # Deduplicate candidates by edge-name frozenset
        dedup: list[dict[str, Any]] = []
        seen_c: set[frozenset[str]] = set()
        for c in candidates:
            sig = frozenset(e["name"] for e in c["edges"])
            if sig in seen_c:
                continue
            seen_c.add(sig)
            dedup.append(c)
        candidates = dedup[:MAX_CANDIDATES]

        return {
            "ok": True,
            "status": "ambiguous",
            "tool": TOOL_NAME,
            "seeds": norm,
            "tables": [],
            "edges": [],
            "candidates": candidates,
            "paths": [],
            "ambiguous": ambiguous_meta,
            "error": None,
            "prefer": prefer,
        }

    # Unique: union all pair edges
    edge_by_name: dict[str, dict[str, Any]] = {}
    for pr in pair_results:
        _nodes, edges = pr["options"][0]
        for e in edges:
            edge_by_name.setdefault(e["name"], e)
    edges_u = list(edge_by_name.values())
    tables_u = _bfs_join_order(norm, edges_u)

    return {
        "ok": True,
        "status": "unique",
        "tool": TOOL_NAME,
        "seeds": norm,
        "tables": tables_u,
        "edges": edges_u,
        "candidates": [],
        "paths": [],
        "ambiguous": [],
        "error": None,
        "prefer": prefer,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=TOOL_DESCRIPTION)
    p.add_argument("seeds", nargs="+", help="seed table names")
    p.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help="schema_catalog.yml path",
    )
    p.add_argument("--max-path-len", type=int, default=4)
    p.add_argument(
        "--prefer",
        choices=("fk_first", "shortest"),
        default="fk_first",
    )
    args = p.parse_args(argv)
    out = resolve_join_closure(
        args.seeds,
        catalog_path=args.catalog,
        max_path_len=args.max_path_len,
        prefer=args.prefer,  # type: ignore[arg-type]
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
