"""Bind production linear_analysis DuckDB session to orm inventory_weekly.duckdb.

Does **not** modify production source; only sets engine module globals at runtime
so ``run_duckdb_query`` opens the orm file via ``get_duckdb``.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
ORM_DUCKDB = (_ROOT / "tests/orm_code_graph/inventory_weekly.duckdb").resolve()
WORKFLOW_ID = "orm_schema_tools_harness"


def orm_dataset_url() -> str:
    from app.services.linear_analysis.duckdb_session_cache import path_to_dataset_url

    if not ORM_DUCKDB.is_file():
        raise FileNotFoundError(f"orm duckdb missing: {ORM_DUCKDB}")
    return path_to_dataset_url(ORM_DUCKDB)


def assert_orm_dataset_url(url: str) -> None:
    """AG-B1: must resolve to tests/orm_code_graph/inventory_weekly.duckdb."""
    from app.services.linear_analysis.duckdb_session_cache import normalize_dataset_url
    from urllib.parse import unquote, urlparse

    norm = normalize_dataset_url(url)
    path = Path(unquote(urlparse(norm).path)).resolve()
    expect = ORM_DUCKDB.resolve()
    if path != expect:
        raise AssertionError(f"dataset_url must be {expect}, got {path}")
    parts = path.parts
    if "orm_code_graph" not in parts or path.name != "inventory_weekly.duckdb":
        raise AssertionError(f"dataset_url path not orm inventory_weekly: {path}")


def bind_production_engine_to_orm_db() -> str:
    """Return validated orm duckdb dataset url."""
    url = orm_dataset_url()
    assert_orm_dataset_url(url)
    return url
