"""Lightweight native OpenAI tool-calling runtime for SteinerMart (zero agent framework deps).

Replaces external agent framework dependencies (Microsoft Agent Framework / MAF and structlog)
with minimal stdlib dataclasses + standard ``openai.AsyncOpenAI`` Chat Completions tool calling.
"""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class FunctionTool:
    """Declarative callable tool compatible with OpenAI Chat Completions ``tools``."""

    name: str
    description: str = ""
    func: Callable[..., Any] | None = None
    input_model: dict[str, Any] | None = None

    def to_openai_schema(self) -> dict[str, Any]:
        params = dict(
            self.input_model or {"type": "object", "properties": {}, "required": []}
        )
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }

    async def invoke(self, kwargs: dict[str, Any]) -> str:
        if self.func is None:
            return json.dumps(
                {"ok": False, "error": f"Tool {self.name} has no bound implementation"},
                ensure_ascii=False,
            )
        sig = inspect.signature(self.func)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        call_kwargs = (
            dict(kwargs)
            if accepts_var_kw
            else {k: v for k, v in kwargs.items() if k in sig.parameters}
        )
        res = self.func(**call_kwargs)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, str):
            return res
        return json.dumps(res, ensure_ascii=False, default=str)


@dataclass
class Content:
    """Structured message content item (text, function_call, or function_result)."""

    type: str = "text"
    text: str = ""
    name: str = ""
    arguments: Any = None
    call_id: str = ""
    result: Any = None

    @classmethod
    def from_text(cls, text: str) -> Content:
        return cls(type="text", text=str(text))


@dataclass
class Message:
    """Conversation turn message carrying one or more structured Content items."""

    role: str
    contents: list[Content] = field(default_factory=list)


@dataclass
class AgentRunResult:
    """Return value of ``run_openai_tool_loop``."""

    text: str
    messages: list[Message] = field(default_factory=list)


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert internal Message list into OpenAI Chat Completions wire messages."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.role or "user")
        contents = list(msg.contents or [])
        if role == "tool":
            for c in contents:
                if c.type == "function_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(c.call_id or ""),
                            "content": (
                                c.result
                                if isinstance(c.result, str)
                                else json.dumps(c.result, ensure_ascii=False, default=str)
                            ),
                        }
                    )
            continue

        text_parts = [c.text for c in contents if c.type == "text" and c.text]
        tool_calls = []
        for c in contents:
            if c.type == "function_call":
                args_str = (
                    c.arguments
                    if isinstance(c.arguments, str)
                    else json.dumps(c.arguments or {}, ensure_ascii=False, default=str)
                )
                tool_calls.append(
                    {
                        "id": str(c.call_id or ""),
                        "type": "function",
                        "function": {
                            "name": str(c.name or ""),
                            "arguments": args_str,
                        },
                    }
                )
        payload: dict[str, Any] = {
            "role": role,
            "content": "\n".join(text_parts) if text_parts else ("" if not tool_calls else None),
        }
        if tool_calls:
            payload["tool_calls"] = tool_calls
        out.append(payload)
    return out


async def run_openai_chat(
    *,
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None = None,
) -> str:
    """Single-turn OpenAI Chat Completions call using the shared AsyncOpenAI pool."""
    from app.core.openai_client import get_async_openai_client

    client = get_async_openai_client()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    resp = await client.chat.completions.create(**kwargs)
    choice = resp.choices[0] if resp.choices else None
    text = (choice.message.content if choice and choice.message else "") or ""
    return str(text).strip()


async def run_openai_tool_loop(
    *,
    messages: list[Message],
    tools: list[FunctionTool],
    model: str,
    temperature: float = 0.2,
    top_p: float | None = 0.3,
    stop_after_tool: Callable[[str, Any], bool] | None = None,
    max_rounds: int = 24,
) -> AgentRunResult:
    """Run an OpenAI Chat Completions tool-calling loop until text reply or stop guard."""
    from app.core.openai_client import get_async_openai_client

    client = get_async_openai_client()
    tool_map = {t.name: t for t in tools}
    tool_schemas = [t.to_openai_schema() for t in tools]
    wire_msgs = _to_openai_messages(messages)
    emitted: list[Message] = []
    last_text = ""

    for _round in range(max_rounds):
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": wire_msgs,
            "temperature": float(temperature),
        }
        if top_p is not None:
            req_kwargs["top_p"] = float(top_p)
        if tool_schemas:
            req_kwargs["tools"] = tool_schemas

        resp = await client.chat.completions.create(**req_kwargs)
        choice = resp.choices[0] if resp.choices else None
        if choice is None or choice.message is None:
            break

        msg = choice.message
        text = (msg.content or "").strip()
        if text:
            last_text = text

        raw_tcs = list(msg.tool_calls or [])
        assistant_contents: list[Content] = []
        if text:
            assistant_contents.append(Content.from_text(text))

        wire_tcs: list[dict[str, Any]] = []
        for tc in raw_tcs:
            fn = tc.function
            tc_id = str(tc.id or "")
            fn_name = str(fn.name or "")
            raw_args = fn.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = raw_args
            assistant_contents.append(
                Content(
                    type="function_call",
                    name=fn_name,
                    arguments=parsed_args,
                    call_id=tc_id,
                )
            )
            wire_tcs.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False),
                    },
                }
            )

        if assistant_contents:
            emitted.append(Message(role="assistant", contents=assistant_contents))
        wire_assistant: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content,
        }
        if wire_tcs:
            wire_assistant["tool_calls"] = wire_tcs
        wire_msgs.append(wire_assistant)

        if not raw_tcs:
            break

        should_stop = False
        for tc in raw_tcs:
            tc_id = str(tc.id or "")
            fn_name = str(tc.function.name or "")
            raw_args = tc.function.arguments or "{}"
            tool = tool_map.get(fn_name)
            if tool is None:
                result_str = json.dumps(
                    {"ok": False, "error": f"Unknown tool: {fn_name}"},
                    ensure_ascii=False,
                )
            else:
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                    if not isinstance(parsed, dict):
                        parsed = {}
                except json.JSONDecodeError as exc:
                    result_str = json.dumps(
                        {"ok": False, "error": f"Invalid JSON arguments for {fn_name}: {exc}"},
                        ensure_ascii=False,
                    )
                else:
                    try:
                        result_str = await tool.invoke(parsed)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("Tool %s raised exception: %s", fn_name, exc)
                        result_str = json.dumps(
                            {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                            ensure_ascii=False,
                        )

            emitted.append(
                Message(
                    role="tool",
                    contents=[
                        Content(
                            type="function_result",
                            name=fn_name,
                            call_id=tc_id,
                            result=result_str,
                        )
                    ],
                )
            )
            wire_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": result_str,
                }
            )
            if stop_after_tool is not None and stop_after_tool(fn_name, result_str):
                should_stop = True
                break

        if should_stop:
            break

    return AgentRunResult(text=last_text, messages=emitted)


__all__ = [
    "AgentRunResult",
    "Content",
    "FunctionTool",
    "Message",
    "run_openai_chat",
    "run_openai_tool_loop",
]
