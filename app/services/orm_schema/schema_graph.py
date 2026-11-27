"""Build directed weighted MultiDiGraph from schema_catalog relationships."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from app.services.orm_schema.render_schema_catalog import load_schema_catalog

load_catalog = load_schema_catalog

_TAG_KEYS = (
    "role_tag",
    "wormhole",
    "join_default",
    "path_label",
    "pair_with",
)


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
    rec = {
        "name": str(r.get("name") or ""),
        "from_table": str(r.get("from_table") or ""),
        "to_table": str(r.get("to_table") or ""),
        "on": _normalize_on(r.get("on")),
        "cardinality": str(r.get("cardinality") or ""),
        "role": str(r.get("role") or ""),
        "source": str(r.get("source") or ""),
    }
    for k in _TAG_KEYS:
        if k in r:
            rec[k] = r[k]
    return rec


def build_graph(catalog: Path | dict[str, Any] | str | nx.Graph) -> nx.MultiDiGraph:
    """Project catalog.relationships[] to a directed ``nx.MultiDiGraph``.

    Forward n:1 weight 1.0, reverse 1:n weight 2.0. YAML tags pass through on ``rel``.
    """
    if isinstance(catalog, nx.MultiDiGraph):
        return catalog
    if isinstance(catalog, nx.Graph):
        raise TypeError("graph must be MultiDiGraph; rebuild from catalog")

    cat = load_schema_catalog(catalog)
    g = nx.MultiDiGraph()
    for t in cat.get("tables") or []:
        name = str(t.get("name") or "").strip()
        if not name:
            continue
        g.add_node(
            name,
            role=t.get("role") or "",
            kind=t.get("kind") or "table",
            business_name=t.get("business_name") or "",
            can_drive=bool(t.get("can_drive")),
            primary_key=list(t.get("primary_key") or []),
        )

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
            continue
        g.add_edge(a, b, key=rec["name"], weight=1.0, direction="fwd", rel=rec)
        g.add_edge(b, a, key=rec["name"] + "~rev", weight=2.0, direction="rev", rel=rec)
    return g
