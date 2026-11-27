"""DuckDB 只读连接缓存。

问数：键是 ``workflow_id``（生产即 task_id）。``dataset_url`` 只在未命中时用来打开。
看板：``slice_connection`` 按文件借出，退出时关闭。打开数按进程、按文件计。
``get_slice_duckdb`` 仍是按路径复用的缓存，调用方不要自行 close。

打开方式：生产 ``http(s)/s3`` ATTACH；单测/harness 可传 ``file://`` 或本地路径。
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import unquote, urlparse

from app.services.briefing_card.open_dataset import ensure_httpfs

DEFAULT_TTL_SECONDS = 900.0  # 15 minutes

_lock = threading.RLock()
_entries: dict[str, "_CacheEntry"] = {}
_slice_lock = threading.RLock()
_slice_by_path: dict[str, "_SliceEntry"] = {}
_slice_by_sha: dict[str, "_SliceEntry"] = {}
_open_count = 0  # 进程内真实 open 次数（测试断言共用 instance）
_file_opens: dict[str, int] = {}  # 用完即还的只读打开，按文件计


@dataclass
class _CacheEntry:
    con: Any
    dataset_url: str
    expires_at: float
    lock: threading.RLock


@dataclass
class _SliceEntry:
    con: Any
    path: str
    slice_id: str
    sig: tuple[int, int]
    expires_at: float


def path_to_dataset_url(path: Path | str) -> str:
    """本地路径 → file:// URI（单测 / CLI；不经 handoff）。"""
    p = Path(path).expanduser().resolve()
    return p.as_uri()


def normalize_dataset_url(dataset_url: str) -> str:
    raw = (dataset_url or "").strip()
    if not raw:
        raise ValueError("dataset_url 为空")
    if raw.startswith(("file://", "http://", "https://", "s3://")):
        return raw
    return path_to_dataset_url(raw)


def _file_url_to_path(url: str) -> Path:
    parsed = urlparse(url)
    if parsed.scheme != "file":
        raise ValueError(f"非 file URL: {url}")
    path = unquote(parsed.path)
    return Path(path)


def _open_readonly(dataset_url: str) -> Any:
    """按 URL 形态打开只读连接（不入缓存）。"""
    global _open_count
    import duckdb

    url = normalize_dataset_url(dataset_url)

    if url.startswith("file://"):
        path = _file_url_to_path(url)
        if not path.is_file():
            raise FileNotFoundError(f"DuckDB 文件不存在: {path}")
        con = duckdb.connect(str(path), read_only=True)
        _open_count += 1
        return con

    if url.startswith(("http://", "https://", "s3://")):
        con = duckdb.connect(":memory:")
        ensure_httpfs(con)
        safe = url.replace("'", "''")
        con.execute(f"ATTACH '{safe}' AS ds (READ_ONLY);")
        con.execute("USE ds;")
        _open_count += 1
        return con

    path = Path(url).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DuckDB 文件不存在: {path}")
    con = duckdb.connect(str(path), read_only=True)
    _open_count += 1
    return con


def get_open_count() -> int:
    return _open_count


def reset_open_count() -> None:
    global _open_count
    _open_count = 0
    _file_opens.clear()


class SliceBusy(RuntimeError):
    """本机工作文件仍有只读连接，这次不写、不删。"""


class _Counted:
    """close 时把这一文件的打开数减回去。"""

    def __init__(self, con: Any, key: str) -> None:
        self._con = con
        self._key = key
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._con.close()
        finally:
            _release_file(self._key)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._con, name)

    def __enter__(self) -> "_Counted":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _path_key(path: Path | str) -> str:
    return Path(path).expanduser().resolve().as_posix()


def _hold_file(key: str) -> None:
    global _open_count
    with _slice_lock:
        _file_opens[key] = _file_opens.get(key, 0) + 1
        _open_count += 1


def _release_file(key: str) -> None:
    global _open_count
    with _slice_lock:
        left = _file_opens.get(key, 0) - 1
        if left <= 0:
            _file_opens.pop(key, None)
        else:
            _file_opens[key] = left
        if _open_count > 0:
            _open_count -= 1


def file_open_count(path: Path | str) -> int:
    """这一进程里，这份文件还没归还的只读打开数。"""
    with _slice_lock:
        return _file_opens.get(_path_key(path), 0)


def refuse_if_busy(path: Path | str) -> None:
    """打开数大于 0 时拒绝写或删。"""
    if file_open_count(path) > 0:
        raise SliceBusy(f"切片仍被只读打开: {Path(path).name}")


def open_readonly_counted(path: Path | str) -> _Counted:
    """打开只读连接并计入这一文件。调用方 close 后打开数减一。"""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"DuckDB 文件不存在: {resolved}")
    import duckdb

    con = duckdb.connect(str(resolved), read_only=True)
    key = resolved.as_posix()
    _hold_file(key)
    return _Counted(con, key)


def get_duckdb(
    *,
    workflow_id: str,
    dataset_url: str,
    ttl_seconds: float | None = None,
) -> Any:
    """按 ``workflow_id`` 取只读连接；命中则滑动续期；未命中则按 ``dataset_url`` 打开。"""
    wid = (workflow_id or "").strip()
    if not wid:
        raise ValueError("workflow_id 为空")
    url = normalize_dataset_url(dataset_url)
    ttl = DEFAULT_TTL_SECONDS if ttl_seconds is None else float(ttl_seconds)
    now = time.monotonic()

    with _lock:
        entry = _entries.get(wid)
        if entry is not None:
            if now < entry.expires_at:
                entry.expires_at = now + ttl
                return entry.con
            try:
                entry.con.close()
            except Exception:
                pass
            del _entries[wid]

        con = _open_readonly(url)
        _entries[wid] = _CacheEntry(
            con=con,
            dataset_url=url,
            expires_at=now + ttl,
            lock=threading.RLock(),
        )
        return con


def release_duckdb(*, workflow_id: str) -> None:
    """强制释放该 workflow 的缓存连接。"""
    wid = (workflow_id or "").strip()
    if not wid:
        return
    with _lock:
        entry = _entries.pop(wid, None)
        if entry is None:
            return
        try:
            entry.con.close()
        except Exception:
            pass


def _slice_sig(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def _drop_slice(entry: _SliceEntry) -> None:
    if _slice_by_path.get(entry.path) is entry:
        _slice_by_path.pop(entry.path, None)
    if entry.slice_id and _slice_by_sha.get(entry.slice_id) is entry:
        _slice_by_sha.pop(entry.slice_id, None)
    try:
        entry.con.close()
    except Exception:
        pass


def get_slice_duckdb(path: Path | str, slice_id: str | None = None) -> Any:
    """按切片取只读连接。同一文件只打开一次，调用方不要 close。

    有 sha256 时挂个别名，方便下钻和门店档案按切片 id 命中。
    别名只在路径一致时复用：测试里多份临时切片共用占位 sha 时，不会串到第一份文件。
    文件大小或 mtime 变了就关掉旧连接再打开。
    """
    global _open_count
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"DuckDB 文件不存在: {resolved}")
    sid = (slice_id or "").strip()
    key = resolved.as_posix()
    sig = _slice_sig(resolved)
    now = time.monotonic()

    with _slice_lock:
        entry = _slice_by_path.get(key)
        if entry is not None and (now >= entry.expires_at or entry.sig != sig):
            _drop_slice(entry)
            entry = None
        if entry is None and sid:
            aliased = _slice_by_sha.get(sid)
            if aliased is not None and aliased.path == key and now < aliased.expires_at:
                entry = aliased
        if entry is not None:
            entry.expires_at = now + DEFAULT_TTL_SECONDS
            if sid and not entry.slice_id:
                entry.slice_id = sid
                _slice_by_sha[sid] = entry
            return entry.con

        import duckdb

        con = duckdb.connect(str(resolved), read_only=True)
        _open_count += 1
        entry = _SliceEntry(
            con=con,
            path=key,
            slice_id=sid,
            sig=sig,
            expires_at=now + DEFAULT_TTL_SECONDS,
        )
        _slice_by_path[key] = entry
        if sid and _slice_by_sha.get(sid) is None:
            _slice_by_sha[sid] = entry
        return con


@contextmanager
def slice_connection(
    path: Path | str, slice_id: str | None = None
) -> Iterator[Any]:
    """借出切片连接，退出时关闭。slice_id 只保留调用方签名。"""
    del slice_id
    held = open_readonly_counted(path)
    try:
        yield held
    finally:
        held.close()


def clear_all_duckdb() -> None:
    """测试 teardown：清空全部缓存连接。"""
    with _lock:
        for entry in _entries.values():
            try:
                entry.con.close()
            except Exception:
                pass
        _entries.clear()
    with _slice_lock:
        seen: set[int] = set()
        for entry in list(_slice_by_path.values()):
            if id(entry) in seen:
                continue
            seen.add(id(entry))
            try:
                entry.con.close()
            except Exception:
                pass
        _slice_by_path.clear()
        _slice_by_sha.clear()
