"""华麦实验栈 MAF 工具表。

结构对齐库存 ``build_orm_maf_tools``，换 DuckDB / preprocess / 政策，并增挂产品地图。
**不改** ``tests.orm_code_graph.harness.maf_tools.build_orm_maf_tools``。
"""
from __future__ import annotations

from typing import Any

from app.core.agent_runtime import FunctionTool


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


LA_GENERATE_BRIEF_TOOL = FunctionTool(
    name="generate_brief_tool",
    func=None,
    description=(
        "对引擎缓存的最近一次合格 DuckDB 查询结果生成 Markdown 洞察简报。"
        "须在 query_duckdb_tool 成功（有行）之后调用；宽表不在对话中，由引擎转调结果简报 agent。"
        "调用成功后 tool 返回【简报已生成】，随后引擎展示简报并等待用户下一句。"
        "超时或失败时返回【简报未生成】；本工具不会自动重试，由你决定是否再次调用，或如实告知用户。"
        "禁止编造明细。"
    ),
    input_model={
        "type": "object",
        "properties": {
            "focus": {
                "type": "string",
                "description": "可选：本轮简报侧重点（一般可省略）",
            },
        },
        "required": [],
    },
)
from app.services.result_briefing_agent import (
    BriefingTimeoutError,
    briefing_failure_feedback,
    briefing_timeout_seconds,
    run_briefing_pipeline,
)

from tests.orm_code_graph.harness.maf_tools import (
    TurnContext,
    _json,
)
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
from app.services.mart.intent_golden import attach_golden_if_locked
from app.services.orm_intent.morning_board_intent import append_pillar_and_lost_hints
from app.services.orm_schema.render_schema_catalog import (
    load_s7_yaml_text,
    load_schema_catalog,
)
from app.services.orm_schema.resolve_join_closure import (
    TOOL_DESCRIPTION as CLOSURE_DESC,
    infer_prefer_role_tag,
    resolve_join_closure,
)
from app.services.orm_intent.term_notice import (
    build_search_term_notices,
    collapse_contained_notices,
    compose_brief_delivery,
)
from app.services.orm_schema.search_table_schema import (
    TOOL_DESCRIPTION as SEARCH_DESC,
    search_table_schema,
)
from app.services.orm_schema.table_gate import (
    check_join_gate,
    check_table_gate,
    load_catalog_table_names,
)
from tests.orm_mart.harness.orm_duckdb_bind import (
    MART_CHECK_POLICY,
    WORKFLOW_ID,
    assert_mart_dataset_url,
    get_mart_product_map,
    mart_dataset_url,
    resolve_mart_duckdb,
)
from tests.orm_mart.intent_preprocess_mart import intent_preprocess_mart


def slice_legal_tables() -> set[str]:
    """表名闸门认当前切片 S7。"""
    text = load_s7_yaml_text(db_path=resolve_mart_duckdb())
    return load_catalog_table_names(text)


def build_mart_maf_tools(ctx: TurnContext) -> list[FunctionTool]:
    """All DuckDB IO pinned to mart_slice.duckdb."""

    async def intent_preprocess_tool(note: str = "") -> str:
        from app.services.orm_schema.ablation_config import get_ablation_config

        ab = get_ablation_config()
        q = (ctx.user_text or "").strip() or (note or "").strip()
        if ab.no_preprocess:
            payload = {
                "ok": True,
                "intent_clear": True,
                "rule_id": "ABLATION_NO_PREPROCESS",
                "feedback": "【意图已锁定】请直接通过 search_table_schema 检索表结构并编写 SQL。",
            }
            s = _json(payload)
            ctx.log.record(
                "intent_preprocess_tool",
                {"note": note, "q": q[:80], "ablation": "no_preprocess"},
                s,
                ack=payload,
            )
            return s

        prior = getattr(ctx, "prior_sql_basis", None) or None
        out = intent_preprocess_mart(
            q, db_path=resolve_mart_duckdb(), prior_sql_basis=prior
        )
        if ab.no_grain_gate and out.get("ok"):
            out = dict(out)
            llm_d = dict(out.get("llm") or {})
            if not out.get("intent_clear"):
                out["intent_clear"] = True
                out.pop("next_tool", None)
                out["rule_id"] = "MART_open"
                llm_d["intent_clear"] = True
                llm_d.pop("next_tool", None)
                llm_d["rule_id"] = "MART_open"
            for d in (out, llm_d):
                fb = str(d.get("feedback") or "")
                fb = fb.replace("【意图未明】", "【意图已锁定】")
                kept = [
                    ln
                    for ln in fb.splitlines()
                    if not any(
                        kw in ln
                        for kw in ("货维过宽", "货维过窄", "get_product_map", "[货维粒度")
                    )
                ]
                d["feedback"] = "\n".join(kept)
            out["llm"] = llm_d
        if not ab.no_tier3_preprocess:
            out = append_pillar_and_lost_hints(out, q)
        if not ab.no_vector:
            out = attach_golden_if_locked(out, q, resolve_mart_duckdb())
        if out.get("ok"):
            payload = dict(out.get("llm") or {})
            payload.setdefault("ok", True)
            payload.setdefault("feedback", out.get("feedback"))
            payload.setdefault("intent_clear", out.get("intent_clear"))
            payload["rule_id"] = out.get("rule_id")
            if out.get("next_tool"):
                payload["next_tool"] = out.get("next_tool")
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

    async def get_product_map_tool() -> str:
        text = get_mart_product_map()
        payload = {"ok": True, "feedback": text}
        s = _json(payload)
        ctx.log.record("get_product_map", {}, text[:300], ack=payload)
        return s

    async def search_table_schema_tool(query: str, kind: str = "all") -> str:
        # 模型常把表 role（周汇总 summary / fact / dim）误当成 API kind。
        k = (kind or "all").strip().lower()
        if k not in ("", "all", "table", "column", "metric"):
            k = "all"
        db_p = resolve_mart_duckdb()
        resp = dict(
            search_table_schema(
                query, db_path=db_p, kind=k or "all"
            )
        )
        notices = list(resp.pop("term_notices", []) or [])
        import duckdb as _duckdb

        _con = _duckdb.connect(str(db_p), read_only=True)
        try:
            notices += build_search_term_notices(
                "",
                resp.get("hits") or [],
                question=ctx.user_text or "",
                con=_con,
            )
        finally:
            _con.close()
        bag = getattr(ctx, "term_notices", None)
        if not isinstance(bag, list):
            bag = []
            ctx.term_notices = bag
        for item in notices:
            if item and item not in bag:
                bag.append(item)
        ctx.term_notices = collapse_contained_notices(bag)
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
                "term_notices": [n for n in notices if n],
            },
        )
        return s

    async def resolve_join_closure_tool(seeds: Any) -> str:
        import json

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
        tag = infer_prefer_role_tag(getattr(ctx, "user_text", "") or "")
        cat = load_schema_catalog(load_s7_yaml_text(db_path=resolve_mart_duckdb()))
        resp = resolve_join_closure(
            seed_list, catalog=cat, prefer_role_tag=tag
        )
        if isinstance(resp, dict) and resp.get("on_clauses"):
            resp = dict(resp)
            resp["alias_notice"] = (
                "注意：on_clauses 使用原表名展示；若在 SQL 的 FROM/JOIN 中为表定义了别名"
                "（如 FROM sales_order so JOIN product p），ON 子句必须同步替换为对应别名"
                "（如 ON so.product_no = p.product_no），切勿混用原表名与别名。"
            )
        edges = list(resp.get("edges") or [])
        ack = {
            "ok": bool(resp.get("ok")),
            "status": resp.get("status"),
            "seeds": seed_list,
            "prefer_role_tag": tag,
            "driving_table": resp.get("driving_table"),
            "tables": resp.get("tables"),
            "edge_names": [e.get("name") for e in edges],
            "on_sql": [e.get("on_sql") for e in edges],
            "n_candidates": len(resp.get("candidates") or []),
            "fanout_warning": bool(resp.get("fanout_warning")),
        }
        s = _json(resp)
        ctx.log.record(
            "resolve_join_closure",
            {"seeds": seed_list, "prefer_role_tag": tag},
            s[:800],
            ack=ack,
        )
        return s

    async def query_duckdb_tool(sql: str, requested_rows: int | None = None) -> str:
        from app.services.orm_schema.ablation_config import get_ablation_config

        ab = get_ablation_config()
        ds_url = mart_dataset_url()
        if not ab.no_pre_gates:
            streak = int(getattr(ctx, "table_gate_streak", 0) or 0)
            reject = check_table_gate(str(sql or ""), slice_legal_tables(), streak=streak)
            if reject is not None:
                ctx.table_gate_streak = int(reject["table_gate_streak"])
                s = _json(reject)
                ctx.log.record(
                    "query_duckdb_tool",
                    {"sql": sql or "", "dataset_url": ds_url},
                    s[:500],
                    ack=reject,
                )
                return s
            ctx.table_gate_streak = 0
            rjc_called = "resolve_join_closure" in ctx.log.names()
            join_reject = check_join_gate(str(sql or ""), rjc_called=rjc_called)
            if join_reject is not None:
                s = _json(join_reject)
                ctx.log.record(
                    "query_duckdb_tool",
                    {"sql": sql or "", "dataset_url": ds_url},
                    s[:500],
                    ack=join_reject,
                )
                return s
        ack, user_payload, result_rows = run_query_duckdb(
            sql,
            db_path=resolve_mart_duckdb(),
            dataset_url=ds_url,
            workflow_id=WORKFLOW_ID,
            requested_rows=requested_rows,
        )
        out: dict[str, Any] = dict(ack or {})
        sql_n = normalize_sql(str(sql or ""))
        if (ack or {}).get("ok") is True and (ack or {}).get("stage") == "execute":
            rows = result_rows or []
            cols = list((ack or {}).get("columns") or [])
            if not cols and rows:
                cols = list(rows[0].keys())
            n = len(rows)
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
            {"sql": sql or "", "dataset_url": ds_url, "requested_rows": requested_rows},
            s[:500],
            ack=ack_log,
        )
        return s

    async def get_table_schema_tool(tables: Any = "") -> str:
        resp = get_table_schema(tables, db_path=resolve_mart_duckdb())
        s = _json(resp)
        ctx.log.record(
            "get_table_schema",
            {"tables": tables},
            (resp.get("feedback") or s)[:300],
            ack={"ok": resp.get("ok"), "missing": resp.get("missing")},
        )
        return s

    async def get_full_schema_ddl_tool() -> str:
        resp = get_full_schema_ddl(db_path=resolve_mart_duckdb())
        s = _json(resp)
        ctx.log.record("get_full_schema_ddl", {}, s[:200], ack={"ok": resp.get("ok")})
        return s

    async def generate_brief_tool(focus: str = "") -> str:
        """对齐 LA：短 ack 回主编排，简报挂 ctx，成功即阻塞（不把 markdown 回灌 qwen-max）。"""
        rows = list(ctx.last_rows or [])
        sql_n = (ctx.last_sql or "").strip()
        truncated = bool(ctx.last_truncated)

        def _fail(reason: str, feedback: str, **extra: Any) -> str:
            payload = {"ok": False, "reason": reason, "feedback": feedback, **extra}
            s = _json(payload)
            ctx.log.record(
                "generate_brief_tool",
                {"focus": focus},
                feedback[:300],
                ack=payload,
            )
            return s

        if not ctx.query_executed:
            return _fail(
                "no_pending_result",
                briefing_failure_feedback(kind="no_pending"),
            )

        q = (ctx.user_text or "").strip() or "请根据查询结果写简报"
        if (focus or "").strip():
            q = f"{q}\n（简报侧重：{focus.strip()}）"
        ds_url = mart_dataset_url()
        briefing = ""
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
        except BriefingTimeoutError as exc:
            return _fail(
                "briefing_timeout",
                briefing_failure_feedback(
                    kind="timeout",
                    detail=str(exc),
                    timeout_s=briefing_timeout_seconds(),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return _fail(
                "briefing_error",
                briefing_failure_feedback(kind="error", detail=str(exc)),
            )

        if not briefing:
            return _fail(
                "briefing_empty",
                briefing_failure_feedback(kind="empty", row_count=len(rows)),
                row_count=len(rows),
            )

        note = ""
        if truncated:
            note = (
                f"（查询结果已按排序截断至 {len(rows)} 行；"
                "下列简报基于截断后数据，非全量。）\n\n"
            )
        sql_basis = ""
        if sql_n:
            sql_basis = _briefing_sql_basis_payload([sql_n])
            ctx.prior_sql_basis = sql_basis.strip()
        notices = list(getattr(ctx, "term_notices", []) or [])
        content = compose_brief_delivery(
            note + briefing,
            notices,
            sql_basis,
            delivered=True,
        )
        bag = getattr(ctx, "term_notices", None)
        if isinstance(bag, list):
            bag.clear()

        ctx.last_brief_markdown = content
        ctx.empty_result_streak = 0
        ctx.session_ended = True
        feedback = (
            "【简报已生成】已根据引擎缓存的查询结果生成洞察简报并展示给用户；"
            "本轮分析交付完成，等待用户下一句（追问/补字段/换题/结束）。"
            f" row_count={len(rows)} truncated={'true' if truncated else 'false'}"
            f" briefing_chars={len(briefing)}"
        )
        ack = {
            "ok": True,
            "row_count": len(rows),
            "truncated": truncated,
            "briefing_chars": len(briefing),
            "feedback": feedback,
        }
        s = _json(ack)
        ctx.log.record(
            "generate_brief_tool",
            {"focus": focus},
            content[:800],
            ack=ack,
        )
        return s

    async def query_policy_kb_tool(
        business_type: str = "mart_slice_check", store_id: str = ""
    ) -> str:
        p = MART_CHECK_POLICY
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
            ack={"ok": True, "policy_id": p["policy_id"]},
        )
        return s

    async def workflow_completed_tool(
        conclusion: str = "completed",
        summary: str = "",
        policy_id: str = "mart_slice_check",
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

    ctx.brief_fn = generate_brief_tool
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
            name="get_product_map",
            description=(
                "返回本库产品地图（可锁口径菜单）。仅当 intent_preprocess_tool "
                "反馈货维过宽/过窄并点名本工具时调用；把地图展示给用户请其改口。"
                "禁止用地图口号编 SQL，禁止把卡号当 WHERE。"
            ),
            func=get_product_map_tool,
            input_model={"type": "object", "properties": {}, "required": []},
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
                "properties": {
                    "sql": {"type": "string"},
                    "requested_rows": {
                        "type": "integer",
                        "description": (
                            "用户问句明确写出的返回家数或行数。没写就省略。"
                            "不超过 100 时闸门仍是 100；100 以上按该数，超过 500 按 500。"
                        ),
                    },
                },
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
            name=LA_GENERATE_BRIEF_TOOL.name,
            description=LA_GENERATE_BRIEF_TOOL.description,
            func=generate_brief_tool,
            input_model={
                "type": "object",
                "properties": {
                    "focus": {
                        "type": "string",
                        "description": "可选：本轮简报侧重点（一般可省略）",
                    },
                },
                "required": [],
            },
        ),
        FunctionTool(
            name="query_policy_kb_tool",
            description="查询业务政策。华麦日订单分析请传 business_type=mart_slice_check。",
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
                "conclusion=completed，summary=会话要点，policy_id=mart_slice_check。"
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


def self_check_mart_tools() -> None:
    url = mart_dataset_url()
    assert_mart_dataset_url(url)
    ddl = get_full_schema_ddl(db_path=resolve_mart_duckdb())
    assert ddl.get("ok"), ddl
    body = (ddl.get("content") or "").upper()
    assert "METRIC_REP_ASOF" in body or "metric_rep_asof" in (ddl.get("content") or "")
    assert "BALANCES" not in body
    ack, _, _ = run_query_duckdb(
        "SELECT 1 AS n",
        db_path=resolve_mart_duckdb(),
        dataset_url=url,
        workflow_id=WORKFLOW_ID,
    )
    assert ack.get("ok") is True, ack
    tools = build_mart_maf_tools(TurnContext(user_text="ping"))
    names = {t.name for t in tools}
    assert "intent_preprocess_tool" in names
    assert "get_product_map" in names
    print(f"[self-check OK] dataset_url={url} tools={sorted(names)}")
