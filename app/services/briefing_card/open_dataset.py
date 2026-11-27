"""按 URL 打开只读 DuckDB。自包含，不走问数 workflow 连接缓存。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from app.services.briefing_card.errors import BriefingCardError


def ensure_httpfs(con: Any) -> None:
    """本连接需要 httpfs 时再 LOAD；磁盘上还没有才 INSTALL。

    ``INSTALL`` 会打 ``extensions.duckdb.org``。无网机应事先把扩展拷进
    ``~/.duckdb/extensions``（见安装指南 §4.6）。每条新连接仍要 ``LOAD``。
    """
    row = con.execute(
        "SELECT installed, loaded FROM duckdb_extensions() "
        "WHERE extension_name = 'httpfs'"
    ).fetchone()
    installed = bool(row and row[0])
    loaded = bool(row and row[1])
    if not installed:
        con.execute("INSTALL httpfs;")
    if not loaded:
        con.execute("LOAD httpfs;")



def normalize_dataset_url(dataset_url: str) -> str:
    raw = (dataset_url or "").strip()
    if not raw:
        raise BriefingCardError("dataset_url 为空")
    if raw.startswith(("file://", "http://", "https://", "s3://")):
        return raw
    return Path(raw).expanduser().resolve().as_uri()


def _file_url_to_path(url: str) -> Path:
    parsed = urlparse(url)
    if parsed.scheme != "file":
        raise BriefingCardError(f"非 file URL: {url}")
    return Path(unquote(parsed.path))


def _open_readonly(dataset_url: str) -> Any:
    import duckdb

    url = normalize_dataset_url(dataset_url)
    if url.startswith("file://"):
        path = _file_url_to_path(url)
        if not path.is_file():
            raise FileNotFoundError(f"DuckDB 文件不存在: {path}")
        from app.services.linear_analysis.duckdb_session_cache import open_readonly_counted

        return open_readonly_counted(path)
    if url.startswith(("http://", "https://", "s3://")):
        con = duckdb.connect(":memory:")
        ensure_httpfs(con)
        safe = url.replace("'", "''")
        con.execute(f"ATTACH '{safe}' AS ds (READ_ONLY);")
        con.execute("USE ds;")
        return con
    raise BriefingCardError(f"不支持的 dataset_url: {url}")


@contextmanager
def open_dataset(dataset_url: str) -> Iterator[Any]:
    con = _open_readonly(dataset_url)
    try:
        yield con
    finally:
        con.close()
