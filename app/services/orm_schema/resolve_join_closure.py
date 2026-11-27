"""resolve_join_closure — directed weighted JOIN closure over S7 catalog.

Catalog comes from DuckDB briefing_sections S7 YAML (or an explicit catalog dict).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import networkx as nx

from app.services.orm_schema.render_schema_catalog import (
    load_s7_yaml_text,
    load_schema_catalog,
)
from app.services.orm_schema.schema_graph import build_graph

TOOL_NAME = "resolve_join_closure"
TOOL_DESCRIPTION = """根据种子物理表名，在 catalog 关系上补全 JOIN 中间表与 ON 条件。

输入：seeds=拟关联的物理表名列表（来自 search_table_schema 汇总）。

输出：
- status=unique：唯一路径，edges 为应采用的 JOIN；
- status=ambiguous：等长多路径，candidates 最多 3 条，由调用方按意图选且仅选一条；
- status=failed：不连通/未知表等，不可写 JOIN。

约束：不发明地图外关联；ON 只使用返回的 on_sql；不返回业务数据行。"""

Prefer = Literal["shortest", "fk_first"]
MAX_CANDIDATES = 3
_STRANGER_SUMMARY = 10.0
_WORMHOLE_PEN = 5.0
_ROLE_MISMATCH = 8.0
_GUI_SHU_MARKERS = (
    "所辖",
    "沉睡",
    "失客",
    "地盘",
    "归属",
    "责任业代",
    "名下",
    "负责",
    "owned",
    "belonging",
    "managed by",
    "assigned to",
    "contracted lead",
    "territory owner",
    "relationship manager",
)


def infer_prefer_role_tag(text: str) -> str:
    t = (text or "").lower()
    if any(m in t for m in _GUI_SHU_MARKERS):
        return "归属"
    return "引单"


def on_sql_for_hop(rel: dict[str, Any], left_table: str, right_table: str) -> str:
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


def _edge_use(
    rel: dict[str, Any],
    left: str,
    right: str,
    *,
    direction: str,
    driving: str | None,
) -> dict[str, Any]:
    jd = str(rel.get("join_default") or "")
    if jd in ("left", "inner"):
        join_type = jd
    elif driving and left == driving and direction == "rev":
        join_type = "left"
    else:
        join_type = "inner"
    return {
        "name": rel["name"],
        "left_table": left,
        "right_table": right,
        "on_sql": on_sql_for_hop(rel, left, right),
        "source": rel.get("source") or "",
        "role": rel.get("role") or "",
        "role_tag": rel.get("role_tag") or "",
        "path_label": rel.get("path_label") or "",
        "wormhole": bool(rel.get("wormhole")),
        "pair_with": rel.get("pair_with") or "",
        "join_type": join_type,
        "direction": direction,
    }


def _norm_seeds(seeds: list[str] | None) -> list[str]:
    norm: list[str] = []
    seen: set[str] = set()
    for s in seeds or []:
        t = str(s or "").strip()
        if not t or t in seen:
            continue
        seen.add(t)
        norm.append(t)
    return norm


def _failed(norm: list[str], error: str, **extra: Any) -> dict[str, Any]:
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
        "fanout_warning": None,
        "delta_fanout": 0,
        "driving_table": None,
        **extra,
    }


def _ok(
    norm: list[str],
    *,
    status: str,
    tables: list[str],
    edges: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    driving: str | None,
    fanout: str | None,
    prefer_role_tag: str,
    prefer: str,
) -> dict[str, Any]:
    return {
        "ok": True,
        "status": status,
        "tool": TOOL_NAME,
        "seeds": norm,
        "tables": tables,
        "edges": edges,
        "candidates": candidates,
        "paths": [],
        "ambiguous": (
            [{"reason": "equal_length_multi_path", "n_options": len(candidates)}]
            if status == "ambiguous"
            else []
        ),
        "error": None,
        "prefer": prefer,
        "prefer_role_tag": prefer_role_tag,
        "driving_table": driving,
        "delta_fanout": compute_delta_fanout(edges),
        "fanout_warning": fanout,
    }


def _ug(g: nx.MultiDiGraph) -> nx.Graph:
    u = nx.Graph()
    u.add_nodes_from(g.nodes(data=True))
    for a, b in g.edges():
        if a != b:
            u.add_edge(a, b)
    return u


def _rels_ab(g: nx.MultiDiGraph, a: str, b: str) -> list[tuple[str, dict[str, Any]]]:
    if not g.has_edge(a, b):
        return []
    return [(k, d) for k, d in g[a][b].items()]


def _hop_cost(
    data: dict[str, Any],
    *,
    seeds: set[str],
    prefer_role_tag: str,
    from_n: str,
    to_n: str,
) -> float:
    del from_n, to_n
    from app.services.orm_schema.ablation_config import get_ablation_config

    ab = get_ablation_config()
    if ab.no_dir_weights:
        w = 1.0
    else:
        w = float(data.get("weight") or 1.0)
    rel = data.get("rel") or {}
    if not ab.no_role_tag:
        tag = str(rel.get("role_tag") or "")
        if prefer_role_tag == "引单" and tag == "归属":
            w += _ROLE_MISMATCH
        elif prefer_role_tag == "归属" and tag in ("引单", "打卡"):
            w += _ROLE_MISMATCH
        elif prefer_role_tag == "打卡" and tag in ("引单", "归属"):
            w += _ROLE_MISMATCH
    if not ab.no_dir_weights and rel.get("wormhole"):
        owner = str(rel.get("from_table") or "")
        if owner and owner not in seeds:
            w += _WORMHOLE_PEN
    return w


def _mid_penalty(g: nx.MultiDiGraph, node: str, seeds: set[str]) -> float:
    from app.services.orm_schema.ablation_config import get_ablation_config

    if get_ablation_config().no_dir_weights:
        return 0.0
    if node in seeds:
        return 0.0
    role = str(g.nodes[node].get("role") or "")
    if role == "summary":
        return _STRANGER_SUMMARY
    return 0.0


def _realize_nodes(
    g: nx.MultiDiGraph,
    nodes: list[str],
    *,
    seeds: set[str],
    prefer_role_tag: str,
    driving: str | None,
    pick_all_parallel: bool,
) -> tuple[float, list[dict[str, Any]]]:
    cost = 0.0
    uses: list[dict[str, Any]] = []
    for i in range(len(nodes) - 1):
        a, b = nodes[i], nodes[i + 1]
        hops = _rels_ab(g, a, b)
        if not hops:
            return float("inf"), []
        scored = sorted(
            (
                (
                    _hop_cost(
                        d, seeds=seeds, prefer_role_tag=prefer_role_tag, from_n=a, to_n=b
                    ),
                    k,
                    d,
                )
                for k, d in hops
            ),
            key=lambda x: (x[0], x[1]),
        )
        if pick_all_parallel:
            for w, _k, d in scored:
                cost += w
                uses.append(
                    _edge_use(
                        d["rel"], a, b, direction=d["direction"], driving=driving
                    )
                )
        else:
            w, _k, d = scored[0]
            cost += w
            uses.append(
                _edge_use(d["rel"], a, b, direction=d["direction"], driving=driving)
            )
    for n in nodes[1:-1]:
        cost += _mid_penalty(g, n, seeds)
    return cost, uses


def _node_paths_undirected(u: nx.Graph, src: str, dst: str, cutoff: int) -> list[list[str]]:
    if src == dst:
        return [[src]]
    try:
        return list(nx.all_simple_paths(u, src, dst, cutoff=cutoff))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def _tables_of(norm: list[str], edges: list[dict[str, Any]]) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()
    for n in norm:
        if n not in seen:
            seen.add(n)
            order.append(n)
    for e in edges:
        for t in (e.get("left_table"), e.get("right_table")):
            if t and t not in seen:
                seen.add(t)
                order.append(t)
    return order


def _driving_table(g: nx.MultiDiGraph, seeds: list[str]) -> str | None:
    from app.services.orm_schema.ablation_config import get_ablation_config

    if not seeds:
        return None
    if get_ablation_config().no_dir_weights:
        return seeds[0]
    sset = set(seeds)
    canon = sorted(sset, key=lambda n: (len(_pk(g, n)) or 99, n))
    can_drive_nodes = [n for n in canon if g.nodes[n].get("can_drive")]
    if can_drive_nodes:
        can_drive_nodes.sort(
            key=lambda n: (
                -sum(
                    1
                    for _, nbr, d in g.out_edges(n, data=True)
                    if d.get("direction") == "fwd" and g.nodes[nbr].get("can_drive")
                ),
                len(_pk(g, n)) or 99,
                n,
            )
        )
        return can_drive_nodes[0]
    for n in canon:
        if str(g.nodes[n].get("role") or "") == "dim":
            return n
    return canon[0]


def _pk(g: nx.MultiDiGraph, name: str) -> tuple[str, ...]:
    if name not in g:
        return ()
    return tuple(g.nodes[name].get("primary_key") or [])


def compute_delta_fanout(edges: list[dict[str, Any]]) -> int:
    """Algebraic fan-out excess: \\Delta_fanout(T) = sum_{e in E_T} w_dir(e) - |E_T| = |E_T \\cap E_rev|."""
    if not edges:
        return 0
    w_dir_sum = sum(2 if e.get("direction") == "rev" else 1 for e in edges)
    return w_dir_sum - len(edges)


def _orient_tree_from_root(
    g: nx.MultiDiGraph,
    edges: list[dict[str, Any]],
    driving: str | None,
) -> list[dict[str, Any]]:
    """Orient resolved tree edges consistently outward from canonical driving root *driving*."""
    from app.services.orm_schema.ablation_config import get_ablation_config

    if not edges or not driving or get_ablation_config().no_dir_weights:
        return edges

    # Handle composite parallel-FK pair on 2 tables (e.g., metric_sku_pair <-> product)
    tables = {str(e.get("left_table") or "") for e in edges} | {
        str(e.get("right_table") or "") for e in edges
    }
    tables.discard("")
    if len(tables) == 2 and len(edges) > 1 and driving in tables:
        other = next(t for t in tables if t != driving)
        oriented_pair: list[dict[str, Any]] = []
        hops = {d["rel"]["name"]: d for _k, d in _rels_ab(g, driving, other)}
        for e in sorted(edges, key=lambda x: str(x.get("name") or "")):
            d = hops.get(e["name"])
            if d is not None:
                oriented_pair.append(
                    _edge_use(d["rel"], driving, other, direction=d["direction"], driving=driving)
                )
            else:
                oriented_pair.append(e)
        return oriented_pair

    if driving not in tables:
        return edges

    adj: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for e in sorted(edges, key=lambda x: str(x.get("name") or "")):
        lt = str(e.get("left_table") or "")
        rt = str(e.get("right_table") or "")
        if lt and rt:
            adj.setdefault(lt, []).append((rt, e))
            adj.setdefault(rt, []).append((lt, e))

    visited: set[str] = {driving}
    queue: list[str] = [driving]
    used_names: set[str] = set()
    oriented: list[dict[str, Any]] = []

    while queue:
        parent = queue.pop(0)
        for child, orig_e in sorted(adj.get(parent, []), key=lambda item: (item[0], str(item[1].get("name") or ""))):
            ename = str(orig_e.get("name") or "")
            if ename in used_names:
                continue
            used_names.add(ename)
            hops = {d["rel"]["name"]: d for _k, d in _rels_ab(g, parent, child)}
            d = hops.get(ename)
            if d is not None:
                oriented.append(
                    _edge_use(d["rel"], parent, child, direction=d["direction"], driving=driving)
                )
            else:
                oriented.append(orig_e)
            if child not in visited:
                visited.add(child)
                queue.append(child)

    for e in sorted(edges, key=lambda x: str(x.get("name") or "")):
        if str(e.get("name") or "") not in used_names:
            oriented.append(e)
    return oriented


def _path_structural_tier(
    g: nx.MultiDiGraph, nodes: list[str], uses: list[dict[str, Any]]
) -> int:
    """Tie-breaker among equal-cost paths: 0 = 1:1 shared-PK, 1 = base dim/fact FK, 2 = summary FK."""
    if len(nodes) == 2 and len(uses) == 1:
        pk_a, pk_b = _pk(g, nodes[0]), _pk(g, nodes[1])
        if pk_a and pk_a == pk_b:
            return 0
    if all(str(g.nodes[n].get("role") or "") != "summary" for n in nodes):
        return 1
    return 2


def _edge_hub_child(e: dict[str, Any]) -> tuple[str, str] | None:
    left = str(e.get("left_table") or "")
    right = str(e.get("right_table") or "")
    if not left or not right or left == right:
        return None
    d = e.get("direction")
    if d == "rev":
        return left, right
    if d == "fwd":
        return right, left
    return None


def _two_arm_fanout(g: nx.MultiDiGraph, edges: list[dict[str, Any]]) -> str | None:
    kids: dict[str, list[str]] = {}
    for e in edges:
        pc = _edge_hub_child(e)
        if pc is None:
            continue
        hub, child = pc
        if _pk(g, hub) and _pk(g, hub) == _pk(g, child):
            continue
        bucket = kids.setdefault(hub, [])
        if child not in bucket:
            bucket.append(child)
    for hub, children in kids.items():
        if len(children) < 2:
            continue
        names = "、".join(f"`{c}`" for c in children)
        return (
            f"`{hub}` 上同时挂了 {names} 两条及以上 1:n。"
            "ON 仍用返回的 on_sql。"
            "不要在同一个 FROM 里同时 JOIN 这些表再 COUNT/SUM；"
            f"各按 `{hub}` 主键先聚成子查询再拼。不是丢掉其中一张表。"
        )
    return None


def _fanout_warning(
    g: nx.MultiDiGraph,
    seeds: list[str],
    edges: list[dict[str, Any]],
    driving: str | None,
) -> str | None:
    from app.services.orm_schema.ablation_config import get_ablation_config

    ab = get_ablation_config()
    if ab.no_fanout_warn or ab.no_dir_weights:
        return None
    if len(seeds) < 2:
        return None
    two = _two_arm_fanout(g, edges)
    if two:
        return two
    roles = [str(g.nodes[s].get("role") or "") for s in seeds]
    if not all(r == "summary" for r in roles):
        return None
    lens = [len(g.nodes[s].get("primary_key") or []) for s in seeds]
    if len(set(lens)) <= 1:
        return None
    hops = len(edges)
    if hops < 1:
        return None
    delta_fanout = compute_delta_fanout(edges)
    if delta_fanout < 1 and hops <= 1:
        return None
    drv = driving or seeds[0]
    return (
        f"跨粒度经维表对接（权重和大于跳数，Δ_fanout={delta_fanout}）。"
        f"按 `{drv}` 主键 GROUP BY 或先把 1:n 侧预聚合成子查询。"
    )


def _path_id_desc(nodes: list[str], edges: list[dict[str, Any]]) -> tuple[str, str]:
    mid = nodes[1] if len(nodes) == 3 else (nodes[0] if nodes else "")
    label = ""
    for e in edges:
        if e.get("path_label"):
            label = str(e["path_label"])
            break
    if not label and edges:
        label = str(edges[0].get("role") or "")
    pid_map = {
        "sales_order": "path_order",
        "metric_store_sku": "path_stock",
        "metric_sku_best_store": "path_champion",
    }
    pid = pid_map.get(mid, f"path_{mid}" if mid else "path")
    if len(nodes) == 3:
        desc = f"经 {mid} {label}".strip()
    else:
        desc = label or "直连"
    return pid, desc


def _candidate(nodes: list[str], edges: list[dict[str, Any]]) -> dict[str, Any]:
    pid, desc = _path_id_desc(nodes, edges)
    tables: list[str] = []
    seen: set[str] = set()
    for n in nodes:
        if n not in seen:
            seen.add(n)
            tables.append(n)
    return {
        "path_id": pid,
        "description": desc,
        "tables": tables,
        "edges": edges,
    }


def _load_graph(
    *,
    con: Any | None,
    catalog: dict[str, Any] | None,
    catalog_path: Path | str | None,
    graph: nx.MultiDiGraph | None,
) -> tuple[nx.MultiDiGraph, dict[str, Any] | None]:
    if graph is not None:
        return graph, catalog
    if catalog is not None:
        return build_graph(catalog), catalog
    if con is not None:
        cat = load_schema_catalog(load_s7_yaml_text(con=con))
        return build_graph(cat), cat
    if catalog_path is not None:
        cat = load_schema_catalog(Path(catalog_path))
        return build_graph(cat), cat
    raise TypeError("resolve_join_closure requires con=, catalog=, graph=, or catalog_path=")


def _direct_or_one_bridge(
    g: nx.MultiDiGraph,
    u: nx.Graph,
    a: str,
    b: str,
    *,
    seeds: set[str],
    prefer_role_tag: str,
    driving: str | None,
) -> list[tuple[list[str], list[dict[str, Any]], float]]:
    found: list[tuple[list[str], list[dict[str, Any]], float]] = []
    if u.has_edge(a, b):
        hops = _rels_ab(g, a, b)
        pair_names = {
            (d["rel"].get("pair_with") or "")
            for _k, d in hops
            if (d["rel"].get("pair_with") or "")
        }
        names = {d["rel"]["name"] for _k, d in hops}
        if pair_names & names:
            cost, uses = _realize_nodes(
                g,
                [a, b],
                seeds=seeds,
                prefer_role_tag=prefer_role_tag,
                driving=driving,
                pick_all_parallel=True,
            )
            found.append(([a, b], uses, cost))
            return found
        cost, uses = _realize_nodes(
            g,
            [a, b],
            seeds=seeds,
            prefer_role_tag=prefer_role_tag,
            driving=driving,
            pick_all_parallel=False,
        )
        if uses:
            found.append(([a, b], uses, cost))
            return found
    for nodes in _node_paths_undirected(u, a, b, cutoff=2):
        if len(nodes) != 3:
            continue
        cost, uses = _realize_nodes(
            g,
            nodes,
            seeds=seeds,
            prefer_role_tag=prefer_role_tag,
            driving=driving,
            pick_all_parallel=False,
        )
        if uses:
            found.append((nodes, uses, cost))
    if len(found) > 1:
        from app.services.orm_schema.ablation_config import get_ablation_config

        n_labeled_sum = sum(
            1
            for item in found
            if str(g.nodes[item[0][1]].get("role") or "") == "summary"
            and any(e.get("path_label") for e in item[1])
        )
        if not get_ablation_config().no_dir_weights and n_labeled_sum < 2:
            non_stranger = [
                item
                for item in found
                if str(g.nodes[item[0][1]].get("role") or "") != "summary"
            ]
            if non_stranger:
                found = non_stranger
        found.sort(key=lambda x: (x[2], x[0]))
    return found


def _best_pair_path(
    g: nx.MultiDiGraph,
    u: nx.Graph,
    a: str,
    b: str,
    *,
    seeds: set[str],
    prefer_role_tag: str,
    driving: str | None,
    max_path_len: int,
) -> tuple[float, list[str], list[dict[str, Any]]] | None:
    best: tuple[float, list[str], list[dict[str, Any]]] | None = None
    for nodes in _node_paths_undirected(u, a, b, cutoff=max_path_len):
        if len(nodes) < 2:
            continue
        cost, uses = _realize_nodes(
            g,
            nodes,
            seeds=seeds,
            prefer_role_tag=prefer_role_tag,
            driving=driving,
            pick_all_parallel=False,
        )
        if not uses:
            continue
        item = (cost, nodes, uses)
        if best is None or item[0] < best[0]:
            best = item
    return best


def resolve_join_closure(
    seeds: list[str] | None,
    *,
    con: Any | None = None,
    catalog_path: Path | str | None = None,
    catalog: dict[str, Any] | None = None,
    graph: nx.MultiDiGraph | None = None,
    max_path_len: int = 4,
    prefer: Prefer = "fk_first",
    prefer_role_tag: str = "引单",
) -> dict[str, Any]:
    """Resolve JOIN closure for seed tables. Load S7 from ``con`` when catalog omitted."""
    norm = _norm_seeds(seeds)
    if not norm:
        return _failed(norm, "empty_seeds")

    try:
        g, _cat = _load_graph(
            con=con, catalog=catalog, catalog_path=catalog_path, graph=graph
        )
    except Exception as exc:
        if con is not None and catalog is None and catalog_path is None and graph is None:
            return _failed(norm, f"s7_missing:{exc}")
        raise
    unknown = [t for t in norm if t not in g]
    if unknown:
        return _failed(norm, "unknown_table", unknown_tables=unknown)

    driving = _driving_table(g, norm)
    seed_set = set(norm)
    u = _ug(g)

    if len(norm) == 1:
        return _ok(
            norm,
            status="unique",
            tables=list(norm),
            edges=[],
            candidates=[],
            driving=driving,
            fanout=None,
            prefer_role_tag=prefer_role_tag,
            prefer=prefer,
        )

    from app.services.orm_schema.ablation_config import get_ablation_config

    no_dir = get_ablation_config().no_dir_weights

    if len(norm) == 2:
        a, b = (norm[0], norm[1]) if no_dir else tuple(sorted(seed_set))
        alts = _direct_or_one_bridge(
            g,
            u,
            a,
            b,
            seeds=seed_set,
            prefer_role_tag=prefer_role_tag,
            driving=driving,
        )
        if not no_dir and alts:
            # Symmetrize 2-seed cost as min(C(a->...->b), C(b->...->a)) so order never biases bridges
            sym_alts: list[tuple[list[str], list[dict[str, Any]], float]] = []
            for nodes, edges, cost_fwd in alts:
                cost_rev, uses_rev = _realize_nodes(
                    g,
                    list(reversed(nodes)),
                    seeds=seed_set,
                    prefer_role_tag=prefer_role_tag,
                    driving=driving,
                    pick_all_parallel=(len(nodes) == 2 and len(edges) > 1),
                )
                if uses_rev and cost_rev < cost_fwd:
                    sym_alts.append((nodes, uses_rev, cost_rev))
                else:
                    sym_alts.append((nodes, edges, cost_fwd))
            sym_alts.sort(
                key=lambda x: (
                    x[2],
                    _path_structural_tier(g, x[0], x[1]),
                    tuple(sorted(str(e.get("name") or "") for e in x[1])),
                )
            )
            alts = sym_alts
        if not alts:
            return _failed(norm, "disconnected", disconnected_pairs=[{"from": norm[0], "to": norm[1]}])
        if len(alts) == 1:
            nodes, edges, _c = alts[0]
            edges = _orient_tree_from_root(g, edges, driving)
            canon_tables = _tables_of([driving] if driving else norm, edges) if not no_dir else _tables_of(norm, edges)
            fan = _fanout_warning(g, norm, edges, driving)
            return _ok(
                norm,
                status="unique",
                tables=canon_tables,
                edges=edges,
                candidates=[],
                driving=driving,
                fanout=fan,
                prefer_role_tag=prefer_role_tag,
                prefer=prefer,
            )
        cands = [_candidate(n, _orient_tree_from_root(g, e, driving)) for n, e, _c in alts[:MAX_CANDIDATES]]
        return _ok(
            norm,
            status="ambiguous",
            tables=[],
            edges=[],
            candidates=cands,
            driving=driving,
            fanout=None,
            prefer_role_tag=prefer_role_tag,
            prefer=prefer,
        )

    ordered_seeds = norm if no_dir else sorted(seed_set)
    h = nx.Graph()
    h.add_nodes_from(ordered_seeds)
    pair_payload: dict[tuple[str, str], tuple[list[str], list[dict[str, Any]]]] = {}
    for a, b in combinations(ordered_seeds, 2):
        best_ab = _best_pair_path(
            g,
            u,
            a,
            b,
            seeds=seed_set,
            prefer_role_tag=prefer_role_tag,
            driving=driving,
            max_path_len=max_path_len,
        )
        if no_dir:
            best = best_ab
        else:
            best_ba = _best_pair_path(
                g,
                u,
                b,
                a,
                seeds=seed_set,
                prefer_role_tag=prefer_role_tag,
                driving=driving,
                max_path_len=max_path_len,
            )
            options = [opt for opt in (best_ab, best_ba) if opt is not None]
            best = (
                min(
                    options,
                    key=lambda item: (
                        item[0],
                        _path_structural_tier(g, item[1], item[2]),
                        tuple(sorted(str(e.get("name") or "") for e in item[2])),
                    ),
                )
                if options
                else None
            )
        if best is None:
            return _failed(norm, "disconnected", disconnected_pairs=[{"from": a, "to": b}])
        cost, nodes, uses = best
        tier = 0 if no_dir else _path_structural_tier(g, nodes, uses)
        ename_sig = tuple(sorted(str(e.get("name") or "") for e in uses))
        # Tuple weight gives exact deterministic Kruskal tie-breaking without altering primary path cost
        edge_weight: Any = cost if no_dir else (cost, tier, ename_sig)
        h.add_edge(a, b, weight=edge_weight)
        pair_payload[(a, b)] = (nodes, uses)
        pair_payload[(b, a)] = (nodes, uses)

    # Custom Kruskal over tuple/scalar weights for 100% deterministic permutation-invariant MST
    uf_parent = {v: v for v in ordered_seeds}

    def _find(x: str) -> str:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    sorted_h_edges = sorted(
        h.edges(data=True),
        key=lambda item: (item[2]["weight"], min(item[0], item[1]), max(item[0], item[1])),
    )
    mst_pairs: list[tuple[str, str]] = []
    for u_n, v_n, _edata in sorted_h_edges:
        ru, rv = _find(u_n), _find(v_n)
        if ru != rv:
            uf_parent[ru] = rv
            mst_pairs.append((u_n, v_n))

    merged: dict[str, dict[str, Any]] = {}
    for a, b in mst_pairs:
        _nodes, uses = pair_payload[(a, b)]
        for e in uses:
            merged.setdefault(e["name"], e)
    edges_u = _orient_tree_from_root(g, list(merged.values()), driving)
    canon_tables = _tables_of([driving] if driving else ordered_seeds, edges_u) if not no_dir else _tables_of(norm, edges_u)
    fan = _fanout_warning(g, norm, edges_u, driving)
    return _ok(
        norm,
        status="unique",
        tables=canon_tables,
        edges=edges_u,
        candidates=[],
        driving=driving,
        fanout=fan,
        prefer_role_tag=prefer_role_tag,
        prefer=prefer,
    )
