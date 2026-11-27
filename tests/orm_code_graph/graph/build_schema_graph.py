"""Build undirected NetworkX graph from schema_catalog relationships (§8.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from tests.orm_code_graph.tools.render_schema_catalog import load_schema_catalog

# Re-export for §8.2 naming
load_catalog = load_schema_catalog


def _normalize_on(on: Any) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in on or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid on pair: {item!r}")
        pairs.append((str(item[0]), str(item[1])))
    if not pairs:
        raise ValueError("relationship.on must be non-empty")
    return pairs


def _rel_record(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(r.get("name") or ""),
        "from_table": str(r.get("from_table") or ""),
        "to_table": str(r.get("to_table") or ""),
        "on": _normalize_on(r.get("on")),
        "cardinality": str(r.get("cardinality") or ""),
        "role": str(r.get("role") or ""),
        "source": str(r.get("source") or ""),
    }


def build_graph(catalog: Path | dict[str, Any] | str | nx.Graph) -> nx.Graph:
    """Project catalog.relationships[] to an undirected ``nx.Graph``.

    Parallel logical edges between the same table pair are stored in
    ``edge_attrs["alts"]`` (one Graph edge = one hop for shortest-path).
    """
    if isinstance(catalog, nx.Graph):
        return catalog

    cat = load_schema_catalog(catalog)
    g = nx.Graph()
    for t in cat.get("tables") or []:
        name = str(t.get("name") or "").strip()
        if name:
            g.add_node(name, **{k: t.get(k) for k in ("role", "kind", "business_name")})

    for r in cat.get("relationships") or []:
        rec = _rel_record(r)
        a, b = rec["from_table"], rec["to_table"]
        if not a or not b:
            raise ValueError(f"relationship missing endpoints: {rec.get('name')!r}")
        if a not in g or b not in g:
            raise ValueError(
                f"relationship {rec['name']!r} references unknown table "
                f"({a!r} / {b!r})"
            )
        if a == b:
            # Hierarchy self-edges (e.g. categories parent) are not used for
            # inter-table JOIN closure; skip rather than fail catalog load.
            continue
        if g.has_edge(a, b):
            g.edges[a, b]["alts"].append(rec)
        else:
            g.add_edge(a, b, alts=[rec])
    return g
