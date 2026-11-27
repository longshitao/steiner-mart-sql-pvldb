"""Process-level shared AsyncOpenAI client singleton (AO-M1-W2).

与 Redis 客户端单例（``app/core/redis_client.py``）的设计理念一致：
整个 FastAPI 进程 / 当前事件循环共享一个 ``AsyncOpenAI`` 实例，复用底层
``httpx.AsyncClient`` 的连接池，避免每次请求重复 TCP/TLS 握手。

为何不用 ``threading.local()``
------------------------------
uvicorn 默认单线程 + asyncio 多 Task 并发。``AsyncOpenAI`` / ``httpx.AsyncClient``
本身按「同一 event loop 上多协程共享」设计，**应当**跨 Task 复用同一实例。

``threading.local()`` 按 OS 线程隔离，在 asyncio 下既无必要（同线程多 Task
本就该共享连接池），也无法感知 event loop 更换（测试夹具 / reload 后旧
client 绑在已关闭的 loop 上会报错）。因此改为与 ``redis_client`` 相同的
进程级单例 + ``loop_id`` 检测。

HTTP 连接池调优（AO-M1-W2 审查改进）
--------------------------------------
- ``max_keepalive_connections=50`` — 保持 50 个长连接，零握手开销
- ``max_connections=100`` — 最大物理并发连接数
- ``keepalive_expiry=60.0`` — 60 秒无请求则释放连接，防止占用服务商端口
- ``http2=True`` — 启用 HTTP/2 多路复用，并发 Stream 共享同一 TCP 连接

HTTP/2 收益（vs HTTP/1.1）：
- 多个并发的 Agent 推理 Stream 完全复用一条 TCP 连接
- 消除 HTTP/1.1 的串行排队问题
- 极大减少 TIME_WAIT 端口耗尽风险

失败日志（AO-DOA-brief-http-log）
--------------------------------
SDK 内部 ``Retrying request to /chat/completions`` **不带 status**。
包装 ``httpx.AsyncClient.send``：4xx/5xx 打 status；无响应打 ``type=``。
调用方用 ``llm_http_role`` 区分 briefing / summarize。**不要**靠放大本池
缓解堵车（Agent 池 100 与 httpx 100 已经很大；瓶颈在上游）。
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib.util
from contextlib import contextmanager
from typing import Any, Iterator

import httpx
from openai import AsyncOpenAI

from app.core.config import get_settings

OPENAI_HTTP_MAX_CONNECTIONS = 100
OPENAI_HTTP_MAX_KEEPALIVE = 50
OPENAI_HTTP_POOL_TIMEOUT = 5.0
OPENAI_HTTP_KEEPALIVE_EXPIRY = 60.0

_async_client: AsyncOpenAI | None = None
_async_client_loop_id: int | None = None
_LLM_HTTP_ROLE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ao_llm_http_role", default=""
)


@contextmanager
def llm_http_role(role: str) -> Iterator[None]:
    """标记当前 Task 的 LLM HTTP 调用方（briefing / summarize / …）。"""
    token = _LLM_HTTP_ROLE.set(str(role or ""))
    try:
        yield
    finally:
        _LLM_HTTP_ROLE.reset(token)


def format_llm_http_fail_line(
    *,
    status: int | str | None = None,
    role: str = "",
    path: str = "",
    retry_after: str = "",
    req_id: str = "",
    exc_type: str = "",
    detail: str = "",
) -> str:
    """一行失败日志。briefing 用 ``[Briefing]``，其余 ``[LLM-HTTP]``。"""
    tag = "Briefing" if role == "briefing" else "LLM-HTTP"
    status_s = "-" if status is None or status == "" else str(status)
    parts = [f"[{tag}] http_fail status={status_s}"]
    if role:
        parts.append(f"role={role}")
    if path:
        parts.append(f"path={path}")
    if retry_after:
        parts.append(f"retry_after={retry_after}")
    if req_id:
        parts.append(f"req_id={req_id}")
    if exc_type:
        parts.append(f"type={exc_type}")
    if detail:
        parts.append(f"detail={detail}")
    return " ".join(parts)


def format_llm_http_fail_from_response(
    response: httpx.Response, *, role: str = ""
) -> str:
    headers = response.headers
    retry_after = (
        headers.get("retry-after")
        or headers.get("Retry-After")
        or ""
    )
    req_id = (
        headers.get("x-request-id")
        or headers.get("x-dashscope-request-id")
        or headers.get("request-id")
        or ""
    )
    path = ""
    try:
        path = response.request.url.path
    except Exception:
        path = ""
    return format_llm_http_fail_line(
        status=response.status_code,
        role=role,
        path=path,
        retry_after=str(retry_after),
        req_id=str(req_id),
    )


def http_pool_snapshot(*, agent_available: int | None = None, agent_size: int | None = None,
                       overflow: int = 0, max_retries: int | None = None) -> str:
    """``[Briefing] pool …`` 快照。"""
    if agent_size is None:
        agent_part = "agent=off"
    else:
        avail = "-" if agent_available is None else str(agent_available)
        agent_part = f"agent={avail}/{agent_size}"
    retries = "-" if max_retries is None else str(max_retries)
    return (
        f"[Briefing] pool {agent_part} overflow={overflow} "
        f"http_max_conn={OPENAI_HTTP_MAX_CONNECTIONS} "
        f"keepalive={OPENAI_HTTP_MAX_KEEPALIVE} "
        f"pool_wait={OPENAI_HTTP_POOL_TIMEOUT:.0f}s "
        f"max_retries={retries}"
    )


class _HttpxClientWithFailLog(httpx.AsyncClient):
    """在 SDK 重试之前打出失败 status / 异常类型。"""

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        role = _LLM_HTTP_ROLE.get() or ""
        try:
            response = await super().send(request, **kwargs)
        except Exception as exc:
            print(
                format_llm_http_fail_line(
                    status=None,
                    role=role,
                    path=getattr(request.url, "path", "") or "",
                    exc_type=type(exc).__name__,
                    detail=str(exc).replace("\n", " ")[:180],
                ),
                flush=True,
            )
            raise
        if response.status_code >= 400:
            print(
                format_llm_http_fail_from_response(response, role=role),
                flush=True,
            )
        return response


def get_async_openai_client() -> AsyncOpenAI:
    """返回进程级共享的 ``AsyncOpenAI`` 客户端（懒加载）。

    同一 event loop 上的所有 asyncio Task 共用一个实例（连接池复用是故意的）。
    检测到 running loop 变更时重建，避免绑在已关闭 loop 上的 httpx 客户端。
    """
    global _async_client, _async_client_loop_id
    try:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
    except RuntimeError:
        loop_id = None

    if _async_client is None or (
        _async_client_loop_id is not None and loop_id != _async_client_loop_id
    ):
        settings = get_settings()
        read_timeout = float(getattr(settings, "maf_run_timeout_seconds", 60))

        limits = httpx.Limits(
            max_keepalive_connections=OPENAI_HTTP_MAX_KEEPALIVE,
            max_connections=OPENAI_HTTP_MAX_CONNECTIONS,
            keepalive_expiry=OPENAI_HTTP_KEEPALIVE_EXPIRY,
        )
        http_client = _HttpxClientWithFailLog(
            limits=limits,
            http2=importlib.util.find_spec("h2") is not None,
            timeout=httpx.Timeout(
                connect=5.0,
                read=read_timeout,
                write=10.0,
                pool=OPENAI_HTTP_POOL_TIMEOUT,
            ),
        )

        _async_client = AsyncOpenAI(
            api_key=settings.agent_api_key,
            base_url=settings.agent_base_url,
            http_client=http_client,
        )
        _async_client_loop_id = loop_id

    return _async_client


def _reset_openai_client() -> None:
    """重置单例 — 仅供测试夹具使用。"""
    global _async_client, _async_client_loop_id
    _async_client = None
    _async_client_loop_id = None
