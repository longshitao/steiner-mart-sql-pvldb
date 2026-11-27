#!/usr/bin/env python3
"""SteinerMart 面品切片 Agent harness（P2-AG）。

DuckDB 钉 ``tests/orm_mart/mart_slice_mp.duckdb``。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.services.orm_schema.table_gate import check_join_gate
from tests.orm_code_graph.harness.env_bootstrap import load_agent_env
from tests.orm_code_graph.harness.maf_tools import TurnContext
from tests.orm_code_graph.runtime.load_runtime import SKIP_BRIEFING_KEYS, iter_orm_briefing_sections
from tests.orm_mart.harness.maf_tools import build_mart_maf_tools, self_check_mart_tools
from tests.orm_mart.harness.orm_duckdb_bind import (
    MART_CHECK_POLICY,
    MART_NLD_SYSTEM_PROMPT,
    MART_SLIM_MAP,
    mart_dataset_url,
    resolve_mart_duckdb,
)
from tests.orm_mart.harness.sql_outer_from import outer_from_table, with_cte_names
from tests.orm_mart.harness.scenarios_mp import cases_by_id as mp_cases_by_id

MART_DIR = Path(__file__).resolve().parents[1]
MESSAGES_MD_DIR = MART_DIR / "models" / "_review_stack" / "messages"
SKIP_MART_BRIEFING = SKIP_BRIEFING_KEYS | {"S3", "PDMAP", "YPMAP", "YP_MAP", "MAP"}
SMOKE_CASES = mp_cases_by_id()
# LiteLLM 别名；MART_AGENT_MODEL 可覆盖。qwen-max 比 plus 少把工具写成口语。
MART_AGENT_MODEL_DEFAULT = "qwen-max"


def _make_msg(role: str, text: str) -> Any:
    from app.core.agent_runtime import Content, Message

    return Message(role=role, contents=[Content.from_text(text)])


def _content_type(c: Any) -> str:
    return str(getattr(c, "type", "") or "")


def _serialize_content(c: Any) -> dict[str, Any]:
    """Flatten one MAF Content for markdown dump."""
    ct = _content_type(c)
    out: dict[str, Any] = {"type": ct}
    text = getattr(c, "text", None)
    if text:
        out["text"] = str(text)
    name = getattr(c, "name", None)
    if name:
        out["name"] = str(name)
    args = getattr(c, "arguments", None)
    if args is not None:
        if hasattr(args, "items") or isinstance(args, (dict, list)):
            try:
                out["arguments"] = (
                    args if isinstance(args, (dict, list, str)) else str(args)
                )
            except Exception:  # noqa: BLE001
                out["arguments"] = str(args)
        else:
            out["arguments"] = str(args)
    for key in ("call_id", "tool_call_id", "result", "output"):
        val = getattr(c, key, None)
        if val is not None and val != "":
            out[key] = val if isinstance(val, (str, int, float, bool)) else str(val)
    return out


def serialize_maf_message(msg: Any) -> dict[str, Any]:
    role = str(getattr(msg, "role", "") or "")
    contents = []
    for c in getattr(msg, "contents", None) or []:
        contents.append(_serialize_content(c))
    return {"role": role, "contents": contents}


def serialize_maf_messages(messages: list[Any]) -> list[dict[str, Any]]:
    return [serialize_maf_message(m) for m in messages]


def write_messages_markdown(
    case_id: str,
    messages: list[Any],
    *,
    out_path: Path | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write full message chain to markdown; returns path."""
    path = out_path or (MESSAGES_MD_DIR / f"{case_id}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    ser = serialize_maf_messages(messages)
    lines: list[str] = [
        f"# Messages · `{case_id}`",
        "",
        f"- messages: **{len(ser)}**",
    ]
    if meta:
        for k, v in meta.items():
            lines.append(f"- {k}: {v}")
    lines += ["", "---", ""]

    for i, m in enumerate(ser):
        role = m.get("role") or "?"
        lines.append(f"## [{i}] role=`{role}`")
        lines.append("")
        contents = m.get("contents") or []
        if not contents:
            lines.append("_（无 contents）_")
            lines.append("")
            continue
        for j, c in enumerate(contents):
            ct = c.get("type") or "?"
            lines.append(f"### content[{j}] type=`{ct}`")
            lines.append("")
            if c.get("name"):
                lines.append(f"- **name**: `{c['name']}`")
            if c.get("call_id"):
                lines.append(f"- **call_id**: `{c['call_id']}`")
            if c.get("tool_call_id"):
                lines.append(f"- **tool_call_id**: `{c['tool_call_id']}`")
            if "arguments" in c:
                args = c["arguments"]
                arg_s = (
                    json.dumps(args, ensure_ascii=False, indent=2)
                    if isinstance(args, (dict, list))
                    else str(args)
                )
                lines.append("- **arguments**:")
                lines.append("")
                lines.append("```json")
                lines.append(arg_s)
                lines.append("```")
                lines.append("")
            body = c.get("text") or c.get("result") or c.get("output")
            if body is not None:
                body_s = str(body)
                fence = "json" if body_s.lstrip().startswith(("{", "[")) else "text"
                lines.append(f"```{fence}")
                lines.append(body_s)
                lines.append("```")
                lines.append("")
            if not any(
                k in c for k in ("text", "result", "output", "arguments", "name")
            ):
                lines.append("```json")
                lines.append(json.dumps(c, ensure_ascii=False, indent=2, default=str))
                lines.append("```")
                lines.append("")
        lines.append("---")
        lines.append("")

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _ensure_localhost_noproxy() -> None:
    """本机 LiteLLM 不要走系统 HTTP 代理（否则 127.0.0.1:4000 会被代理 502）。"""
    extra = ("127.0.0.1", "localhost", "::1")
    for key in ("NO_PROXY", "no_proxy"):
        bits = {x.strip() for x in (os.environ.get(key) or "").split(",") if x.strip()}
        bits.update(extra)
        os.environ[key] = ",".join(sorted(bits))


def apply_mart_agent_model() -> str:
    """钉 LiteLLM Proxy；请求级模型默认 qwen-max。

    池默认仍是 ``AGENT_MODEL=qwen-chat``；不要把请求级模型写进 ``AGENT_MODEL``，
    否则 ``create_agent(model=…)`` 会走 ephemeral。旧名 ``qwen3.7-max`` 不是
    LiteLLM 别名，网关 502。不改 ``app/`` Settings 默认值。
    """
    from app.core.config import get_settings
    from app.core.openai_client import _reset_openai_client

    s = get_settings()
    model = (
        os.environ.get("MART_AGENT_MODEL")
        or getattr(s, "mart_agent_model", "")
        or MART_AGENT_MODEL_DEFAULT
    ).strip()
    if model == "qwen3.7-max":
        model = MART_AGENT_MODEL_DEFAULT
    proxy_url = (
        os.environ.get("LITELLM_PROXY_BASE_URL")
        or s.litellm_proxy_base_url
        or "http://localhost:4000/v1"
    ).strip()
    proxy_key = (
        os.environ.get("LITELLM_PROXY_API_KEY")
        or s.litellm_proxy_api_key
        or "sk-litellm-master-key"
    ).strip()
    os.environ["AGENT_BASE_URL"] = proxy_url
    os.environ["AGENT_API_KEY"] = proxy_key
    os.environ.setdefault("BRIEFING_TIMEOUT_SECONDS", "45")
    _ensure_localhost_noproxy()
    get_settings.cache_clear()
    _reset_openai_client()
    return model


def build_mart_system_messages(*, slim_sbiz: bool = False) -> list[Any]:
    """NLD + 政策 JSON + 库内 briefing（跳过 S1/S3/S6/S7/PDMAP）+ 瘦地图。"""
    del slim_sbiz
    nld = MART_NLD_SYSTEM_PROMPT
    p = MART_CHECK_POLICY
    policy_block = (
        f"【当前政策】policy_id={p['policy_id']} / {p['policy_name']}\n"
        f"precondition: {p.get('precondition')}\n\n"
        f"{p['instruction']}\n\n"
        + "\n".join(f"- {s['step_id']}: {s['action']}" for s in (p.get("steps") or []))
    )
    msgs: list[Any] = [
        _make_msg("system", nld),
        _make_msg("system", policy_block),
    ]
    for _seq, _key, content in iter_orm_briefing_sections(
        resolve_mart_duckdb(), skip_keys=SKIP_MART_BRIEFING
    ):
        msgs.append(_make_msg("system", content))
    msgs.append(
        _make_msg("system", MART_SLIM_MAP)
    )
    board_ctx = _board_ask_context(resolve_mart_duckdb())
    if board_ctx:
        msgs.append(_make_msg("system", board_ctx))
    return msgs


def _board_ask_context(db_path: Path) -> str:
    if not db_path.is_file():
        return ""
    import duckdb

    from app.services.orm_intent.board_ask_context import load_board_ask_context

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return load_board_ask_context(con)
    finally:
        con.close()


EMPTY_TOOL_COUNTER_START = 2
EMPTY_TOOL_CONTINUE_TEXT = "请继续。"
SCHEMA_TOOLS = frozenset(
    {
        "search_table_schema",
        "get_table_schema",
        "get_full_schema_ddl",
        "resolve_join_closure",
    }
)
SCHEMA_STUCK_MAX = 2
SCHEMA_STUCK_NUDGE = (
    "Schema 已有结果。请立刻调用 query_duckdb_tool 执行查库，"
    "不要只把 SQL 写在正文里。"
)


def _brief_stop_guard(ctx: TurnContext | None):
    """简报已经交给用户之后，停掉内层 tool-calling 循环。"""
    if ctx is None:
        return None

    def _stop(tool_name: str, _result: Any) -> bool:
        return tool_name == "generate_brief_tool" and bool(ctx.session_ended)

    return _stop


def should_nudge_schema_stuck(
    tool_names: list[str],
    *,
    session_ended: bool,
    nudges_used: int,
) -> bool:
    """卡在定表/DDL、还没查库时再推一轮（MAF 把工具后正文当成结束）。"""
    if session_ended or nudges_used >= SCHEMA_STUCK_MAX:
        return False
    names = set(tool_names)
    if "query_duckdb_tool" in names:
        return False
    return bool(names & SCHEMA_TOOLS)


def messages_had_tool_call(msgs: list[Any] | None) -> bool:
    for msg in msgs or []:
        for content in getattr(msg, "contents", None) or []:
            if str(getattr(content, "type", "") or "").lower() == "function_call":
                return True
    return False


def step_empty_tool_counter(
    *,
    had_tools: bool,
    counter: int | None,
) -> tuple[int | None, bool]:
    """无 tool 才看计数器。返回 (新计数, 是否再跑一轮)。

    - 有 tool：结束计数（None），不再续。
    - 无 tool 且尚未启动：启动为 EMPTY_TOOL_COUNTER_START，再按下面两条。
    - 已启动且为 0：结束。
    - 已启动且不为 0：减一，继续。
    """
    if had_tools:
        return None, False
    if counter is None:
        counter = EMPTY_TOOL_COUNTER_START
    if counter == 0:
        return 0, False
    return counter - 1, True


def _append_agent_response(messages: list[Any], response: Any) -> str:
    resp_msgs = list(getattr(response, "messages", None) or [])
    if resp_msgs:
        messages.extend(resp_msgs)
    else:
        text = (getattr(response, "text", None) or "").strip()
        if text:
            messages.append(_make_msg("assistant", text))
    return (getattr(response, "text", None) or "").strip()


async def _run_turn(
    *,
    case_id: str,
    messages: list[Any],
    tools: list[Any],
    ctx: TurnContext | None = None,
) -> str:
    from app.core.agent_runtime import run_openai_tool_loop

    del case_id
    model = apply_mart_agent_model()
    last_text = ""
    counter: int | None = None
    schema_nudges = 0
    while True:
        response = await run_openai_tool_loop(
            messages=messages,
            tools=tools,
            model=model,
            temperature=0.2,
            top_p=0.3,
            stop_after_tool=_brief_stop_guard(ctx),
        )
        last_text = _append_agent_response(messages, response)
        if ctx is not None and ctx.session_ended:
            break
        if ctx is not None and should_nudge_schema_stuck(
            ctx.log.names(),
            session_ended=ctx.session_ended,
            nudges_used=schema_nudges,
        ):
            schema_nudges += 1
            messages.append(_make_msg("user", SCHEMA_STUCK_NUDGE))
            continue
        had_tools = messages_had_tool_call(getattr(response, "messages", None))
        counter, should_continue = step_empty_tool_counter(
            had_tools=had_tools, counter=counter
        )
        if not should_continue:
            break
        messages.append(_make_msg("user", EMPTY_TOOL_CONTINUE_TEXT))
    return last_text


def tables_from_schema_tools(logs: list[Any]) -> set[str]:
    """本轮 search hits ∪ get_table_schema 入参（小写）。JOIN 维表不算 invent。"""
    out: set[str] = set()
    for e in logs or []:
        tool = e.get("tool")
        if tool == "search_table_schema":
            for t in (e.get("ack") or {}).get("tables") or []:
                n = str(t).strip().lower()
                if n:
                    out.add(n)
            continue
        if tool != "get_table_schema":
            continue
        raw = (e.get("args") or {}).get("tables")
        if isinstance(raw, (list, tuple)):
            parts = [str(x).strip() for x in raw]
        else:
            s = str(raw or "").strip()
            parts = [
                x.strip()
                for x in s.replace("，", ",").replace(";", ",").split(",")
            ]
        for t in parts:
            n = t.lower()
            if n:
                out.add(n)
    return out


_AMT_COL = ("amount", "amt", "sales", "total")


def amounts_from_rows(rows: list[Any], *, tol: float = 0.05) -> list[float]:
    """Last query numeric measures. Prefer amount-like columns."""
    picked: list[float] = []
    loose: list[float] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        for k, v in r.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if any(tok in str(k).lower() for tok in _AMT_COL):
                picked.append(f)
            else:
                loose.append(f)
    vals = picked or loose
    out: list[float] = []
    for f in vals:
        if any(abs(f - x) <= tol for x in out):
            continue
        out.append(f)
    return sorted(out)


def amount_set_match(
    got: list[float], want: list[float], *, tol: float = 0.05
) -> bool:
    if len(got) != len(want):
        return False
    return all(abs(a - b) <= tol for a, b in zip(sorted(got), sorted(want)))


def scenario_ok(
    spec: dict[str, Any],
    result: dict[str, Any],
    *,
    require_from_in_search: bool = False,
) -> list[str]:
    problems: list[str] = []
    logs = result.get("tool_log") or []
    duck_logs = [e for e in logs if e.get("tool") == "query_duckdb_tool"]
    blob = "\n".join(result.get("texts") or [])
    for e in logs:
        blob += "\n" + str(e.get("result_preview") or "")
        blob += "\n" + json.dumps(e.get("ack") or {}, ensure_ascii=False)

    # 模型可能把 49450 写成 49,450：数字千分位不算差异。
    blob += "\n" + re.sub(r"(?<=\d),(?=\d)", "", blob)

    intent_logs = [e for e in logs if e.get("tool") == "intent_preprocess_tool"]
    if "expect_intent_clear" in spec:
        want = bool(spec["expect_intent_clear"])
        matched = any(
            (e.get("ack") or {}).get("ok") is True
            and bool((e.get("ack") or {}).get("intent_clear")) is want
            for e in intent_logs
        )
        if not matched:
            problems.append(f"intent_clear 未匹配期望 {want}")

    if spec.get("expect_no_duckdb") and duck_logs:
        # A9 不要设这个开关。吐槽查库看上文，不是幂等。A8（未知人）才用。
        problems.append("过宽/过窄场景不应调用 query_duckdb_tool")

    if spec.get("expect_duckdb"):
        if not intent_logs:
            problems.append("未调用 intent_preprocess_tool")
        ok_exec = any(
            (e.get("ack") or {}).get("ok") is True
            and (e.get("ack") or {}).get("stage") == "execute"
            for e in duck_logs
        )
        empty_ok = any(
            (e.get("ack") or {}).get("ok") is True
            and int((e.get("ack") or {}).get("row_count") or 0) == 0
            for e in duck_logs
        )
        if not ok_exec and not empty_ok:
            problems.append("未成功查库（需 ok+execute 或诚实空）")
        for e in duck_logs:
            url = str((e.get("args") or {}).get("dataset_url") or "")
            norm_url = unquote(url.replace("\\", "/"))
            if not any(
                frag in norm_url
                for frag in (
                    "orm_mart/mart_slice.duckdb",
                    "orm_mart/mart_slice_mp.duckdb",
                    "slices/mianpin_清源县级所_20261008.duckdb",
                )
            ):
                problems.append("query_duckdb dataset_url 未钉 mart 库")
                break
            sql = str((e.get("args") or {}).get("sql") or "")
            banned_outer = {t.lower() for t in (spec.get("expect_outer_from_none") or [])}
            if banned_outer:
                drv = outer_from_table(sql)
                if drv and drv.lower() in banned_outer:
                    problems.append(f"最外层 FROM 驱动表禁止: {drv}")
        if require_from_in_search:
            allowed = tables_from_schema_tools(logs)
            if not allowed:
                problems.append("本轮未从 search/get 得到任何表")
            else:
                seen_drv: set[str] = set()
                for e in duck_logs:
                    sql = str((e.get("args") or {}).get("sql") or "")
                    drv = outer_from_table(sql)
                    if not drv:
                        continue
                    key = drv.lower()
                    if key in seen_drv:
                        continue
                    seen_drv.add(key)
                    if key in with_cte_names(sql):
                        continue
                    if key not in allowed:
                        problems.append(
                            f"驱动表 {drv} 不在本轮 search/get 返回 {sorted(allowed)}"
                        )

    for e in duck_logs:
        sql = str((e.get("args") or {}).get("sql") or "")
        for pat in spec.get("expect_sql_none_re") or []:
            if re.search(pat, sql, flags=re.I):
                problems.append(f"SQL 出现禁止片段 /{pat}/")

    sql_blob = "\n".join(str((e.get("args") or {}).get("sql") or "") for e in duck_logs)
    if spec.get("expect_duckdb") and duck_logs:
        rjc_called = any(e.get("tool") == "resolve_join_closure" for e in logs)
        for e in duck_logs:
            sql = str((e.get("args") or {}).get("sql") or "")
            rej = check_join_gate(sql, rjc_called=rjc_called)
            if rej is not None:
                problems.append(str(rej.get("detail") or "JOIN_GATE"))
                break
    for pat in spec.get("expect_sql_any_re") or []:
        if not re.search(pat, sql_blob, flags=re.I):
            problems.append(f"SQL 未命中期望片段 /{pat}/")

    # 追问只看最后一条查库。前面几轮的所级 SQL 会混进 sql_blob，不能用来判断末轮有没有收到人、店。
    last_sql = str((duck_logs[-1].get("args") or {}).get("sql") or "") if duck_logs else ""
    for pat in spec.get("expect_last_sql_any_re") or []:
        if not re.search(pat, last_sql, flags=re.I):
            problems.append(f"末条 SQL 未命中期望片段 /{pat}/")
    for pat in spec.get("expect_last_sql_none_re") or []:
        if re.search(pat, last_sql, flags=re.I):
            problems.append(f"末条 SQL 出现禁止片段 /{pat}/")

    expect_any = spec.get("expect_text_any") or []
    if expect_any and not any(tok in blob for tok in expect_any):
        problems.append("未命中期望关键词: " + " / ".join(expect_any))
    for pat in spec.get("expect_text_none_re") or []:
        if re.search(pat, blob):
            problems.append(f"出现禁止文本 /{pat}/")
    expect_all = spec.get("expect_text_all") or []
    if expect_all:
        missing = [tok for tok in expect_all if tok not in blob]
        if missing:
            problems.append("缺少期望关键词: " + " / ".join(missing))
    for group in spec.get("expect_text_groups") or []:
        if group and not any(tok in blob for tok in group):
            problems.append("未命中期望组（任一）: " + " / ".join(group))
    want_sets = spec.get("expect_amount_sets") or []
    if want_sets:
        got = amounts_from_rows(result.get("last_rows") or [])
        if not any(amount_set_match(got, want) for want in want_sets):
            problems.append(f"SQL 结果金额 {got} 不在金标 {want_sets}")

    recs = _recommended_tables_from_blob(blob)
    want_first = spec.get("expect_search_recommend_first")
    if want_first:
        if not recs:
            problems.append("未解析到 search_table_schema 推荐表")
        elif recs[0] != want_first:
            problems.append(f"FTS 推荐第一表={recs[0]!r} 期望={want_first!r}")
    for bad in spec.get("expect_search_not_recommend") or []:
        if recs and recs[0] == bad:
            problems.append(f"FTS 推荐误中 {bad}")
    return problems


def _recommended_tables_from_blob(blob: str) -> list[str]:
    rec: list[str] = []
    for line in (blob or "").splitlines():
        if "⭐推荐" in line and "`" in line:
            rec.append(line.split("`")[1])
    return rec


async def _deliver_turn(
    ctx: TurnContext,
    text: str,
    texts: list[str] | None,
    messages: list[Any] | None,
) -> None:
    """查库成功后，用户可见文本只收简报。模型没调简报就补调一次。"""
    if ctx.query_executed and not ctx.session_ended:
        brief_fn = getattr(ctx, "brief_fn", None)
        if brief_fn is not None:
            await brief_fn()
    brief = (ctx.last_brief_markdown or "").strip()
    if ctx.query_executed and brief:
        if messages is not None:
            messages.append(_make_msg("assistant", brief))
        if texts is not None:
            texts.append(brief)
        print(brief[:600])
        ctx.last_brief_markdown = None
        return
    if text:
        if texts is not None:
            texts.append(text)
        print(text[:600])
    if brief:
        if messages is not None:
            messages.append(_make_msg("assistant", brief))
        if texts is not None:
            texts.append(brief)
        print(brief[:600])
        ctx.last_brief_markdown = None


def scenario_turn_continues(*, workflow_completed: bool, turns_left: bool) -> bool:
    """简报会把 session_ended 置上，那只结束本轮 agent 循环。

    后面还有脚本里的追问时要接着跑。workflow_completed 才结束整段会话。
    """
    return turns_left and not workflow_completed


async def run_scenario(spec: dict[str, Any], *, slim_sbiz: bool = False) -> dict[str, Any]:
    model = apply_mart_agent_model()
    mart_dataset_url()
    ctx = TurnContext()
    tools = build_mart_maf_tools(ctx)
    messages = build_mart_system_messages(slim_sbiz=slim_sbiz)
    texts: list[str] = []
    case_id = str(spec["id"])
    question_s: float | None = None

    turns = list(spec.get("turns") or [])
    for i, turn in enumerate(turns):
        print(f"\n── {case_id} turn {i + 1}: {turn[:60]}")
        ctx.empty_result_streak = 0
        ctx.query_executed = False
        ctx.term_notices = []
        ctx.user_text = turn
        messages.append(_make_msg("user", turn))
        t_q = time.perf_counter()
        text = await _run_turn(
            case_id=f"{case_id}_t{i + 1}",
            messages=messages,
            tools=tools,
            ctx=ctx,
        )
        turn_s = round(time.perf_counter() - t_q, 1)
        if i == 0:
            question_s = turn_s
        if spec.get("observe_question_s"):
            print(f"  question_s={turn_s}s（该轮墙钟；A9 查库非幂等，只记速度）")
        await _deliver_turn(ctx, text, texts, messages)
        if not scenario_turn_continues(
            workflow_completed="workflow_completed_tool" in ctx.log.names(),
            turns_left=i + 1 < len(turns),
        ):
            break
        ctx.session_ended = False

    from app.services.orm_schema.ablation_config import get_ablation_config

    ab_cfg = get_ablation_config()
    if ab_cfg.any_active() or model != MART_AGENT_MODEL_DEFAULT:
        ab_tag = "_".join(ab_cfg.active_flags()) or "full"
        target_md_dir = MESSAGES_MD_DIR / "_ablation" / f"{model}__{ab_tag}"
    else:
        target_md_dir = MESSAGES_MD_DIR
    target_md_dir.mkdir(parents=True, exist_ok=True)
    md_path = write_messages_markdown(
        case_id,
        messages,
        out_path=target_md_dir / f"{case_id}.md",
        meta={
            "label": spec.get("label"),
            "model": model,
            "called_tools": ", ".join(ctx.log.names()),
        },
    )
    result = {
        "case_id": case_id,
        "label": spec.get("label"),
        "texts": texts,
        "tool_log": ctx.log.calls,
        "called_tools": ctx.log.names(),
        "session_ended": ctx.session_ended,
        "mart_db": str(resolve_mart_duckdb()),
        "model": model,
        "messages_md": str(md_path),
        "question_s": question_s,
        "last_rows": list(ctx.last_rows or []),
        "last_sql": ctx.last_sql or "",
    }
    problems = scenario_ok(
        spec, result, require_from_in_search=slim_sbiz
    )
    result["problems"] = problems
    result["ok"] = not problems
    result["slim_sbiz"] = slim_sbiz
    return result


async def run_repl() -> int:
    model = apply_mart_agent_model()
    mart_dataset_url()
    ctx = TurnContext()
    tools = build_mart_maf_tools(ctx)
    messages = build_mart_system_messages()
    print(f"[mart harness] db={resolve_mart_duckdb()} model={model}")
    print("输入问题开始对话；exit / quit / 退出 结束。")
    turn_i = 0
    while True:
        try:
            line = input("mart> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit", ":q", "退出"}:
            break
        turn_i += 1
        ctx.empty_result_streak = 0
        ctx.query_executed = False
        ctx.term_notices = []
        ctx.user_text = line
        messages.append(_make_msg("user", line))
        text = await _run_turn(
            case_id=f"repl_t{turn_i}",
            messages=messages,
            tools=tools,
            ctx=ctx,
        )
        await _deliver_turn(ctx, text, None, None)
        if ctx.session_ended:
            print("[session ended]")
            break
    return 0


def _has_llm_key() -> bool:
    keys = (
        "AGENT_API_KEY",
        "OPENAI_API_KEY",
        "DASHSCOPE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    )
    if any(os.environ.get(k) for k in keys):
        return True
    try:
        from app.core.config import get_settings

        return bool(getattr(get_settings(), "agent_api_key", "") or "")
    except Exception:  # noqa: BLE001
        return False


def main(argv: list[str] | None = None) -> int:
    load_agent_env()
    p = argparse.ArgumentParser(description="华麦切片 Agent harness（P2-AG）")
    p.add_argument("--self-check", action="store_true")
    p.add_argument(
        "--from-obs",
        action="store_true",
        help="强制从远端存储拉取最新面品切片（默认使用本地脱敏切片）",
    )
    p.add_argument(
        "--db",
        default="",
        help="DuckDB path; sets MART_DUCKDB. Default tests/orm_mart/mart_slice_mp.duckdb",
    )
    p.add_argument(
        "--cases",
        default="",
        help="comma-separated ids: m1,m2,… or aliases",
    )
    p.add_argument("--repl", action="store_true", help="交互对话")
    p.add_argument(
        "--slim-sbiz",
        action="store_true",
        help="实验臂：slim SBIZ（§二口诀、无表目录）+ 实验政策（不改库内 briefing）",
    )
    p.add_argument(
        "--ablation",
        default="",
        help="逗号分隔的消融开关（如 no_dir_weights,no_role_tag,flat_bm25,no_neg_strip,no_pre_gates,no_grain_gate）",
    )
    p.add_argument(
        "--model",
        default="",
        help="覆盖默认评测模型（如 qwen-max / qwen-plus / qwen-chat）",
    )
    p.add_argument(
        "--out-json",
        default="",
        help="自定义结果 JSON 输出路径（默认 tests/orm_mart/models/_review_stack/mart_agent_last_run.json）",
    )
    args = p.parse_args(argv)
    case_map = SMOKE_CASES
    if args.db:
        os.environ["MART_DUCKDB"] = str(Path(args.db).expanduser().resolve())
        case_map = mp_cases_by_id()
    if args.model:
        os.environ["MART_AGENT_MODEL"] = args.model.strip()

    if args.self_check:
        self_check_mart_tools()
        print("[OK] P2-AG self-check")
        return 0

    if args.repl:
        return asyncio.run(run_repl())

    ids = [x.strip() for x in args.cases.split(",") if x.strip()]
    if not ids:
        p.print_help()
        print("\n需要 --self-check / --cases / --repl 之一。")
        return 2

    model = apply_mart_agent_model()
    if not _has_llm_key():
        print("[SKIP] 无模型密钥，无法跑 --cases；先 --self-check 或配 .env")
        return 2

    from app.core.config import get_settings
    from app.services.orm_schema.ablation_config import ablation_scope, parse_ablation_flags

    ab_flags = parse_ablation_flags(args.ablation)
    print(
        f"[mart harness] model={model} base_url={get_settings().agent_base_url}"
        + (f" ablation={','.join(ab_flags)}" if ab_flags else "")
    )

    results = []
    with ablation_scope(ab_flags):
        for cid in ids:
            spec = case_map.get(cid)
            if not spec:
                print(f"[SKIP] unknown case {cid}")
                continue
            print(f"\n===== {spec['id']} · {spec.get('label')} =====")
            try:
                res = asyncio.run(run_scenario(spec, slim_sbiz=args.slim_sbiz))
            except Exception as exc:
                print(f"[EXCEPTION] {spec['id']} crashed: {exc}")
                res = {
                    "case_id": str(spec["id"]),
                    "label": spec.get("label"),
                    "ok": False,
                    "problems": [f"Exception: {exc}"],
                    "called_tools": [],
                    "tool_log": [],
                }
            res["model"] = model
            res["ablation"] = list(ab_flags)
            results.append(res)
        status = "PASS" if res["ok"] else "FAIL"
        duck = [e for e in (res.get("tool_log") or []) if e.get("tool") == "query_duckdb_tool"]
        sqls = [str((e.get("args") or {}).get("sql") or "").strip() for e in duck]
        versions: list[str] = []
        for s in sqls:
            if not versions or versions[-1] != s:
                versions.append(s)
        n_rewrite = max(0, len(versions) - 1)
        print(f"[{status}] tools={res['called_tools']}")
        if res.get("question_s") is not None:
            print(f"  question_s={res['question_s']}s")
        print(
            f"  query_duckdb={len(duck)} sql_versions={len(versions)} "
            f"sql_rewrites={n_rewrite}"
        )
        for i, e in enumerate(res.get("tool_log") or [], start=1):
            name = e.get("tool")
            extra = ""
            if name == "query_duckdb_tool":
                ack = e.get("ack") or {}
                extra = (
                    f" stage={ack.get('stage')} ok={ack.get('ok')} "
                    f"rows={ack.get('row_count')}"
                )
            elif name == "resolve_join_closure":
                ack = e.get("ack") or {}
                extra = (
                    f" status={ack.get('status')} seeds={ack.get('seeds')} "
                    f"role={ack.get('prefer_role_tag')} drive={ack.get('driving_table')} "
                    f"edges={ack.get('edge_names')}"
                )
            print(f"  {i}. {name}{extra}")
        if res["problems"]:
            print("  problems:", res["problems"])

    out = (
        Path(args.out_json).expanduser().resolve()
        if args.out_json
        else MART_DIR / "models" / "_review_stack" / "mart_agent_last_run.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nWrote {out}")
    _print_rjc_monitor(results)
    if not results:
        return 1
    print(f"Summary: {sum(1 for r in results if r['ok'])}/{len(results)} PASS")
    return 0 if all(r["ok"] for r in results) else 1


def _print_rjc_monitor(results: list[dict[str, Any]]) -> None:
    print("\n===== resolve_join_closure 监控 =====")
    n_call = 0
    n_join_skip = 0
    for r in results:
        logs = r.get("tool_log") or []
        calls = [e for e in logs if e.get("tool") == "resolve_join_closure"]
        sql_blob = "\n".join(
            str((e.get("args") or {}).get("sql") or "")
            for e in logs
            if e.get("tool") == "query_duckdb_tool"
        )
        has_join = bool(re.search(r"\bJOIN\b", sql_blob, flags=re.I))
        if not calls:
            note = " （SQL 有 JOIN，未走闭包）" if has_join else ""
            print(f"  {r.get('case_id')}: 未调用{note}")
            if has_join:
                n_join_skip += 1
            continue
        n_call += len(calls)
        for e in calls:
            ack = e.get("ack") or {}
            print(
                f"  {r.get('case_id')}: status={ack.get('status')} "
                f"seeds={ack.get('seeds')} role={ack.get('prefer_role_tag')} "
                f"drive={ack.get('driving_table')} edges={ack.get('edge_names')} "
                f"cands={ack.get('n_candidates')}"
            )
    print(f"  调用 {n_call} 次 / {len(results)} 案；有 JOIN 却未调闭包 {n_join_skip} 案")


if __name__ == "__main__":
    raise SystemExit(main())
