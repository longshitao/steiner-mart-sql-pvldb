"""MAF-native FunctionTools for orm schema-tools Agent (func= implemented)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.core.agent_runtime import FunctionTool
from app.services.result_briefing_agent import run_briefing_pipeline


def _briefing_sql_basis_payload(sqls: list[str]) -> str:
    """附在助手简报末尾：标明数据依据 SQL，供后续补字段有底稿。"""
    parts = [
        "【简报数据依据】",
        "以上简报基于下述 SQL 执行获得的数据。"
        "若用户要求补充/追加/加上某字段，请以此 SQL 为底稿："
        "按外键 JOIN 维表，只追加 SELECT 列；不要改过滤、分组与排序意图。",
        "",
    ]
    if len(sqls) == 1:
        parts.append(sqls[0].strip())
    else:
        for i, s in enumerate(sqls, 1):
            parts.append(f"-- 查询 {i}")
            parts.append(s.strip())
            parts.append("")
    return "\n".join(parts).rstrip() + "\n"

from tests.orm_code_graph.harness.orm_duckdb_bind import (
    ORM_DUCKDB,
    WORKFLOW_ID,
    orm_dataset_url,
)
from tests.orm_code_graph.runtime.policy_inventory_check import INVENTORY_CHECK_POLICY
from tests.orm_code_graph.tools.get_full_schema_ddl import get_full_schema_ddl
from tests.orm_code_graph.tools.get_table_schema import (
    TOOL_DESCRIPTION as GET_TABLE_DESC,
)
from tests.orm_code_graph.tools.get_table_schema import get_table_schema
from tests.orm_code_graph.tools.query_duckdb import (
    TOOL_DESCRIPTION as QUERY_DUCKDB_DESC,
)
from tests.orm_code_graph.tools.query_duckdb import (
    duckdb_tool_result_feedback,
    normalize_sql,
    run_query_duckdb,
)
from tests.orm_code_graph.tools.resolve_join_closure import (
    TOOL_DESCRIPTION as CLOSURE_DESC,
)
from tests.orm_code_graph.tools.resolve_join_closure import resolve_join_closure
from tests.orm_code_graph.tools.search_table_schema import (
    TOOL_DESCRIPTION as SEARCH_DESC,
)
from tests.orm_code_graph.tools.search_table_schema import search_table_schema

_CATALOG = ORM_DUCKDB.parent / "models" / "schema_catalog.yml"
RESULT_ROW_GATE = 100


@dataclass
class ToolCallLog:
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        name: str,
        args: dict[str, Any],
        preview: str,
        *,
        ack: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "tool": name,
            "args": args,
            "result_preview": (preview or "")[:500],
        }
        if ack is not None:
            entry["ack"] = ack
        self.calls.append(entry)

    def names(self) -> list[str]:
        return [c["tool"] for c in self.calls]


@dataclass
class TurnContext:
    """Session state shared by tool closures (multi-turn)."""

    user_text: str = ""
    last_query_ok_rows: int = 0
    last_columns: list[str] = field(default_factory=list)
    last_rows: list[dict[str, Any]] = field(default_factory=list)
    last_sql: str = ""
    last_truncated: bool = False
    query_executed: bool = False
    prior_sql_basis: str | None = None
    last_brief_markdown: str | None = None
    session_ended: bool = False
    # AO-ORM-QD-empty-streak: consecutive empty execute results within a reasoning chain.
    empty_result_streak: int = 0
    log: ToolCallLog = field(default_factory=ToolCallLog)


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _render_rows_md(
    columns: list[str], rows: list[dict[str, Any]], *, limit: int = 40
) -> str:
    if not columns:
        return "（无列）"
    head = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [head, sep]
    for r in rows[:limit]:
        cells = [str(r.get(c, ""))[:80] for c in columns]
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > limit:
        lines.append(f"…共 {len(rows)} 行，已展示前 {limit} 行")
    return "\n".join(lines)


def build_orm_maf_tools(ctx: TurnContext) -> list[FunctionTool]:
    """Build native tools; all DuckDB IO pinned to orm inventory_weekly.duckdb."""

    async def intent_preprocess_tool(note: str = "") -> str:
        # AO-ORM-IP：实验精简出参（§11.5）；生产仍走 app.services.intent_preprocess_rules
        from tests.orm_code_graph.tools.intent_preprocess import intent_preprocess

        q = (ctx.user_text or "").strip() or (note or "").strip()
        prior = getattr(ctx, "prior_sql_basis", None) or None
        out = intent_preprocess(
            q, db_path=ORM_DUCKDB, prior_sql_basis=prior
        )
        if out.get("ok"):
            payload = dict(out.get("llm") or {})
            payload.setdefault("ok", True)
            payload.setdefault("feedback", out.get("feedback"))
            payload.setdefault("intent_clear", out.get("intent_clear"))
            payload["rule_id"] = out.get("rule_id")
        else:
            payload = {
                "ok": False,
                "feedback": out.get("feedback")
                or f"【意图预处理失败】{out.get('reason')}",
                "error": out.get("reason") or out.get("error"),
                "intent_clear": False,
            }
        s = _json(payload)
        ctx.log.record(
            "intent_preprocess_tool",
            {"note": note, "q": q[:80]},
            s,
            ack=payload,
        )
        return s

    async def search_table_schema_tool(query: str, kind: str = "all") -> str:
        resp = search_table_schema(
            query, db_path=ORM_DUCKDB, kind=kind or "all", catalog_path=_CATALOG
        )
        s = _json(resp)
        tables: list[str] = []
        for h in resp.get("hits") or []:
            t = str((h or {}).get("table") or "").strip()
            if t and t not in tables:
                tables.append(t)
        ctx.log.record(
            "search_table_schema",
            {"query": query, "kind": kind},
            resp.get("feedback") or s,
            ack={
                "ok": bool(resp.get("ok")),
                "query": query,
                "tables": tables,
                "hit_count": len(resp.get("hits") or []),
            },
        )
        return s

    async def resolve_join_closure_tool(seeds: Any) -> str:
        if isinstance(seeds, str):
            raw = seeds.strip()
            if raw.startswith("["):
                seed_list = json.loads(raw)
            else:
                seed_list = [
                    x.strip()
                    for x in raw.replace("，", ",").split(",")
                    if x.strip()
                ]
        elif isinstance(seeds, list):
            seed_list = seeds
        else:
            seed_list = [str(seeds)]
        resp = resolve_join_closure(seed_list, catalog_path=_CATALOG)
        s = _json(resp)
        ctx.log.record(
            "resolve_join_closure",
            {"seeds": seed_list},
            s[:500],
            ack={"ok": bool(resp.get("ok")), "status": resp.get("status")},
        )
        return s

    async def query_duckdb_tool(sql: str) -> str:
        # Experimental pipeline (AO-ORM-QD); does not mutate production engine globals.
        ds_url = orm_dataset_url()
        ack, user_payload, result_rows = run_query_duckdb(
            sql,
            db_path=ORM_DUCKDB,
            dataset_url=ds_url,
            workflow_id=WORKFLOW_ID,
        )
        out: dict[str, Any] = dict(ack or {})
        sql_n = normalize_sql(str(sql or ""))
        if (ack or {}).get("ok") is True and (ack or {}).get("stage") == "execute":
            rows = result_rows or []
            cols = list((ack or {}).get("columns") or [])
            if not cols and rows:
                cols = list(rows[0].keys())
            n = len(rows)
            # 只对空结果累加；有行探查不得清零（否则 S22 会用探查打断 streak）。
            # 清零仅在：新 user turn / 简报成功 / workflow_completed。
            if n == 0:
                ctx.empty_result_streak = int(ctx.empty_result_streak or 0) + 1
            out["empty_result_streak"] = int(ctx.empty_result_streak or 0)
            out["feedback"] = duckdb_tool_result_feedback(
                sql=sql_n,
                row_count=n,
                columns=cols,
                truncated=bool((ack or {}).get("truncated")),
                probed_rows=(ack or {}).get("probed_rows"),
                empty_streak=int(ctx.empty_result_streak or 0) if n == 0 else 0,
            )
            ctx.last_query_ok_rows = n
            ctx.query_executed = True
            ctx.last_columns = cols
            ctx.last_rows = list(rows)
            ctx.last_sql = sql_n
            ctx.last_truncated = bool((ack or {}).get("truncated"))
        else:
            if (ack or {}).get("stage") != "result_too_large":
                ctx.last_query_ok_rows = 0
            if user_payload:
                out["feedback"] = user_payload
        out["dataset_url"] = out.get("dataset_url") or ds_url
        out["workflow_id"] = out.get("workflow_id") or WORKFLOW_ID
        s = _json(out)
        ack_log = dict(ack or {})
        if "empty_result_streak" in out:
            ack_log["empty_result_streak"] = out["empty_result_streak"]
        ctx.log.record(
            "query_duckdb_tool",
            {"sql": sql or "", "dataset_url": ds_url},
            s[:500],
            ack=ack_log,
        )
        return s

    async def get_table_schema_tool(tables: Any = "") -> str:
        resp = get_table_schema(tables, db_path=ORM_DUCKDB)
        s = _json(resp)
        ctx.log.record(
            "get_table_schema",
            {"tables": tables},
            (resp.get("feedback") or s)[:300],
            ack={"ok": resp.get("ok"), "missing": resp.get("missing")},
        )
        return s

    async def get_full_schema_ddl_tool() -> str:
        resp = get_full_schema_ddl(db_path=ORM_DUCKDB)
        s = _json(resp)
        ctx.log.record("get_full_schema_ddl", {}, s[:200], ack={"ok": resp.get("ok")})
        return s

    async def generate_brief_tool(focus: str = "") -> str:
        """Production briefing pipeline + 【简报数据依据】 for keep_prior."""
        rows = list(ctx.last_rows or [])
        sql_n = (ctx.last_sql or "").strip()
        truncated = bool(ctx.last_truncated)
        if not ctx.query_executed:
            feedback = (
                "【简报未生成】引擎没有缓存的合格查询结果。"
                "请先成功调用 query_duckdb_tool（含 0 行），再调用 generate_brief_tool。"
            )
            payload = {
                "ok": False,
                "reason": "no_pending_result",
                "feedback": feedback,
                "mock": False,
            }
            s = _json(payload)
            ctx.log.record(
                "generate_brief_tool",
                {"focus": focus},
                feedback[:300],
                ack=payload,
            )
            return s

        q = (ctx.user_text or "").strip() or "请根据查询结果写简报"
        if (focus or "").strip():
            q = f"{q}\n（简报侧重：{focus.strip()}）"
        ds_url = orm_dataset_url()
        try:
            br = await run_briefing_pipeline(
                q,
                rows,
                workflow_id=WORKFLOW_ID,
                dataset_url=ds_url,
                truncated=bool(truncated),
                sql=sql_n,
                columns=list(ctx.last_columns or []),
            )
            briefing = (br.get("briefing") or "").strip()
        except Exception as exc:  # noqa: BLE001
            feedback = f"【简报未生成】result_briefing_agent 失败: {exc}"
            payload = {
                "ok": False,
                "reason": "briefing_failed",
                "feedback": feedback,
                "mock": False,
            }
            s = _json(payload)
            ctx.log.record(
                "generate_brief_tool",
                {"focus": focus},
                feedback[:300],
                ack=payload,
            )
            return s

        if not briefing:
            feedback = (
                f"【简报未生成】row_count={len(rows)}。"
                "请改写 SQL 后重试 query_duckdb_tool，或向用户说明暂无法出简报。"
            )
            payload = {
                "ok": False,
                "reason": "briefing_empty",
                "row_count": len(rows),
                "feedback": feedback,
                "mock": False,
            }
            s = _json(payload)
            ctx.log.record(
                "generate_brief_tool",
                {"focus": focus},
                feedback[:300],
                ack=payload,
            )
            return s

        note = ""
        if truncated:
            note = (
                f"（查询结果已按排序截断至 {len(rows)} 行；"
                "下列简报基于截断后数据，非全量。）\n\n"
            )
        content = note + briefing
        sql_basis = ""
        if sql_n:
            sql_basis = _briefing_sql_basis_payload([sql_n])
            content = content.rstrip() + "\n\n" + sql_basis
            # Intent keep_prior: full basis block (same shape production extracts).
            ctx.prior_sql_basis = sql_basis.strip()

        ctx.last_brief_markdown = content
        # 本轮推理交付完成：空结果计数清零，避免污染后续追问/换题。
        ctx.empty_result_streak = 0
        tool_feedback = (
            "【简报已生成】已根据引擎缓存的查询结果生成洞察简报并展示给用户；"
            "本轮分析交付完成，等待用户下一句（追问/补字段/换题/结束）。"
            f" row_count={len(rows)} truncated={'true' if truncated else 'false'}"
            f" briefing_chars={len(briefing)}"
        )
        payload = {
            "ok": True,
            "mock": False,
            "row_count": len(rows),
            "truncated": truncated,
            "briefing_chars": len(briefing),
            "feedback": tool_feedback,
            "brief_markdown": content,
            "has_sql_basis": bool(sql_basis),
        }
        s = _json(payload)
        ctx.log.record(
            "generate_brief_tool",
            {"focus": focus},
            content[:800],
            ack={
                "ok": True,
                "mock": False,
                "row_count": len(rows),
                "truncated": truncated,
                "has_sql_basis": bool(sql_basis),
                "briefing_chars": len(briefing),
            },
        )
        return s

    async def query_policy_kb_tool(
        business_type: str = "inventory_check", store_id: str = ""
    ) -> str:
        p = INVENTORY_CHECK_POLICY
        block = (
            f"【当前政策】policy_id={p['policy_id']} / {p['policy_name']}\n"
            f"precondition: {p.get('precondition')}\n\n"
            f"{p['instruction']}\n\n"
            + "\n".join(
                f"- {s['step_id']}: {s['action']}" for s in (p.get("steps") or [])
            )
        )
        payload = {
            "ok": True,
            "policy_id": p["policy_id"],
            "business_type": business_type,
            "store_id": store_id,
            "feedback": block,
        }
        s = _json(payload)
        ctx.log.record(
            "query_policy_kb_tool",
            {"business_type": business_type, "store_id": store_id},
            s[:300],
            ack={"ok": True},
        )
        return s

    async def workflow_completed_tool(
        conclusion: str = "completed",
        summary: str = "",
        policy_id: str = "inventory_check",
    ) -> str:
        ctx.session_ended = True
        ctx.empty_result_streak = 0
        payload = {
            "ok": True,
            "tool": "workflow_completed_tool",
            "conclusion": conclusion,
            "summary": summary,
            "policy_id": policy_id,
            "feedback": "【流程已完结】",
        }
        s = _json(payload)
        ctx.log.record(
            "workflow_completed_tool",
            {
                "conclusion": conclusion,
                "summary": summary[:200],
                "policy_id": policy_id,
            },
            s,
            ack={"ok": True},
        )
        return s

    return [
        FunctionTool(
            name="intent_preprocess_tool",
            description=(
                "锁定本轮统计分析意图（主体、指标、维度、时间）。"
                "结果含【意图已锁定】或【意图未明】；须在写 SQL 前调用。"
            ),
            func=intent_preprocess_tool,
            input_model={
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": [],
            },
        ),
        FunctionTool(
            name="search_table_schema",
            description=SEARCH_DESC,
            func=search_table_schema_tool,
            input_model={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "kind": {"type": "string"},
                },
                "required": ["query"],
            },
        ),
        FunctionTool(
            name="resolve_join_closure",
            description=CLOSURE_DESC,
            func=resolve_join_closure_tool,
            input_model={
                "type": "object",
                "properties": {
                    "seeds": {
                        "type": "string",
                        "description": "物理表名，逗号分隔或 JSON 数组字符串",
                    },
                },
                "required": ["seeds"],
            },
        ),
        FunctionTool(
            name="query_duckdb_tool",
            description=QUERY_DUCKDB_DESC,
            func=query_duckdb_tool,
            input_model={
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        ),
        FunctionTool(
            name="get_table_schema",
            description=GET_TABLE_DESC,
            func=get_table_schema_tool,
            input_model={
                "type": "object",
                "properties": {
                    "tables": {
                        "type": "string",
                        "description": "准确物理表/视图名，逗号分隔或 JSON 数组字符串",
                    },
                },
                "required": ["tables"],
            },
        ),
        FunctionTool(
            name="get_full_schema_ddl",
            description=(
                "返回完整库表 DDL。一般不必调用；"
                "仅当 query_duckdb_tool 反馈表不存在并建议本工具时再使用。"
            ),
            func=get_full_schema_ddl_tool,
            input_model={"type": "object", "properties": {}, "required": []},
        ),
        FunctionTool(
            name="generate_brief_tool",
            description=(
                "对引擎缓存的最近一次合格 DuckDB 查询结果生成 Markdown 洞察简报。"
                "须在 query_duckdb_tool 成功（有行）之后调用；宽表不在对话中。"
                "简报末尾含【简报数据依据】SQL，供补字段续问 keep_prior。"
            ),
            func=generate_brief_tool,
            input_model={
                "type": "object",
                "properties": {"focus": {"type": "string"}},
                "required": [],
            },
        ),
        FunctionTool(
            name="query_policy_kb_tool",
            description="查询业务政策。库存多维分析请传 business_type=inventory_check。",
            func=query_policy_kb_tool,
            input_model={
                "type": "object",
                "properties": {
                    "business_type": {"type": "string"},
                    "store_id": {"type": "string"},
                },
                "required": ["business_type"],
            },
        ),
        FunctionTool(
            name="workflow_completed_tool",
            description=(
                "用户明确结束/退出时调用，完结本会话。"
                "conclusion=completed，summary=会话要点，policy_id=inventory_check。"
            ),
            func=workflow_completed_tool,
            input_model={
                "type": "object",
                "properties": {
                    "conclusion": {"type": "string"},
                    "summary": {"type": "string"},
                    "policy_id": {"type": "string"},
                },
                "required": ["conclusion", "summary", "policy_id"],
            },
        ),
    ]


def self_check_tools() -> None:
    from tests.orm_code_graph.harness.orm_duckdb_bind import assert_orm_dataset_url

    url = orm_dataset_url()
    assert_orm_dataset_url(url)
    ddl = get_full_schema_ddl(db_path=ORM_DUCKDB)
    assert ddl.get("ok"), ddl
    assert "CREATE" in (ddl.get("content") or "").upper() or "TABLE" in (
        ddl.get("content") or ""
    ).upper()
    ack, _, _ = run_query_duckdb(
        "SELECT 1 AS n",
        db_path=ORM_DUCKDB,
        dataset_url=url,
        workflow_id=WORKFLOW_ID,
    )
    assert ack.get("ok") is True, ack
    _ = build_orm_maf_tools(TurnContext(user_text="ping"))
    print(f"[self-check OK] dataset_url={url} query_duckdb=experimental")
