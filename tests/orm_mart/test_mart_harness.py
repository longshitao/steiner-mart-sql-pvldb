"""P2-AG：华麦 harness 换绑（无 LLM）。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tests.orm_code_graph.harness.maf_tools import TurnContext, build_orm_maf_tools
from tests.orm_mart.harness.maf_tools import build_mart_maf_tools, self_check_mart_tools
from tests.orm_mart.harness.orm_duckdb_bind import (
    assert_mart_dataset_url,
    get_mart_product_map as get_yp_product_map,
    mart_dataset_url,
)
from tests.orm_mart.harness.run_mart_agent import (
    messages_had_tool_call,
    should_nudge_schema_stuck,
    step_empty_tool_counter,
)

_BAN = "禁止 query_duckdb_tool"


def _tool_map(ctx: TurnContext) -> dict[str, object]:
    return {t.name: t for t in build_mart_maf_tools(ctx)}


def _invoke(tool: object, **kwargs) -> dict:
    raw = asyncio.run(tool.func(**kwargs))  # type: ignore[attr-defined]
    return json.loads(raw)


def test_harness_slice_defaults() -> None:
    from tests.orm_mart.harness.orm_duckdb_bind import HARNESS_SLICES

    mp_key, mp_path = HARNESS_SLICES["mianpin"]
    assert mp_key == "清源县级所" and mp_path.name == "mart_slice_mp.duckdb"


def test_slice_gate_uses_s7_route_and_shelf_tables(monkeypatch) -> None:
    from tests.orm_mart.harness.maf_tools import slice_legal_tables

    root = Path(__file__).resolve().parents[2]
    assert not (root / "hold").exists()
    mart_dir = Path(__file__).resolve().parent
    ban_from = "from " + "hold."
    ban_imp = "import " + "hold."
    ban_dir = "/" + "hold" + "/"
    for py in mart_dir.rglob("*.py"):
        src = py.read_text(encoding="utf-8")
        assert ban_from not in src and ban_imp not in src and ban_dir not in src, py

    db = Path(__file__).resolve().parent / "mart_slice_mp.duckdb"
    monkeypatch.setenv("MART_DUCKDB", str(db))
    names = slice_legal_tables()
    assert "route_candidate" in names
    assert "route_store" in names
    assert "metric_l4_shelf" in names
    assert "metric_store_series" in names

    ctx = TurnContext(user_text="全窗销售额排前五的系列，铺市率和动销率各是多少？")
    rjc = _invoke(
        _tool_map(ctx)["resolve_join_closure"],
        seeds="metric_atlas_l4_asof,metric_l4_shelf",
    )
    assert rjc.get("ok") is True, rjc
    assert rjc.get("status") == "unique", rjc


def test_raw_duckdb_is_not_postprocessed(tmp_path: Path) -> None:
    import duckdb

    from tests.orm_mart.harness.orm_duckdb_bind import is_postprocessed

    path = tmp_path / "mart_slice.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE store(store_no VARCHAR)")
    con.close()
    assert not is_postprocessed(path)


def test_ag_bind() -> None:
    url = mart_dataset_url()
    assert_mart_dataset_url(url)
    norm = url.replace("\\", "/")
    assert "orm_mart/mart_slice_mp.duckdb" in norm
    assert "inventory_weekly" not in norm


def test_ag_tools() -> None:
    mart = {t.name for t in build_mart_maf_tools(TurnContext())}
    inv = {t.name for t in build_orm_maf_tools(TurnContext())}
    assert "intent_preprocess_tool" in mart
    assert "get_product_map" in mart
    assert "query_duckdb_tool" in mart
    assert "get_product_map" not in inv
    assert "intent_preprocess_tool" in inv


def test_ag_pp_block() -> None:
    ctx = TurnContext(user_text="拉面销量")
    payload = _invoke(_tool_map(ctx)["intent_preprocess_tool"])
    assert payload.get("intent_clear") is False
    blob = json.dumps(payload, ensure_ascii=False)
    assert "get_product_map" in blob
    assert _BAN not in (payload.get("feedback") or "")


def test_ag_pp_ok() -> None:
    ctx = TurnContext(user_text="上个月谁业绩最好")
    payload = _invoke(_tool_map(ctx)["intent_preprocess_tool"])
    assert payload.get("intent_clear") is True
    blob = json.dumps(payload, ensure_ascii=False)
    assert "谁" in blob
    assert _BAN not in (payload.get("feedback") or "")


def test_ag_sql() -> None:
    ctx = TurnContext(user_text="ping")
    payload = _invoke(_tool_map(ctx)["query_duckdb_tool"], sql="SELECT 1 AS n")
    assert payload.get("ok") is True
    assert payload.get("stage") == "execute"
    url = str(payload.get("dataset_url") or "")
    assert "orm_mart/mart_slice_mp.duckdb" in url.replace("\\", "/")
    assert "inventory_weekly" not in url


def test_ag_map() -> None:
    body = get_yp_product_map()
    assert "拉面" in body or "挂面" in body
    ctx = TurnContext()
    payload = _invoke(_tool_map(ctx)["get_product_map"])
    fb = payload.get("feedback") or ""
    assert payload.get("ok") is True
    assert "拉面" in fb or "挂面" in fb


def test_ag_pol() -> None:
    ctx = TurnContext()
    payload = _invoke(
        _tool_map(ctx)["query_policy_kb_tool"],
        business_type="mart_slice_check",
    )
    assert payload.get("policy_id") == "mart_slice_check"
    assert "mart_slice_check" in (payload.get("feedback") or "")


def test_ag_self() -> None:
    self_check_mart_tools()
    from tests.orm_code_graph.tools.get_full_schema_ddl import get_full_schema_ddl
    from tests.orm_mart.harness.orm_duckdb_bind import MART_DUCKDB

    ddl = get_full_schema_ddl(db_path=MART_DUCKDB)
    body = ddl.get("content") or ""
    assert "metric_rep_asof" in body.lower()
    assert "balances" not in body.lower()


def test_ag_system_stack_skips_s3() -> None:
    from tests.orm_mart.harness.run_mart_agent import build_mart_system_messages

    msgs = build_mart_system_messages()
    blob = "\n".join(str(getattr(c, "text", "") or "") for m in msgs for c in (getattr(m, "contents", None) or []))
    if not blob:
        blob = "\n".join(str(m) for m in msgs)
    assert "华麦" in blob
    assert "mart_slice_check" in blob
    assert "【S7 · 表与关系地图】" in blob
    assert "metric_rep_asof" in blob or "metric_store_asof" in blob
    assert "schema_version:" not in blob
    assert "CREATE TABLE src_product" not in blob


class _C:
    def __init__(self, type: str) -> None:
        self.type = type


class _M:
    def __init__(self, *contents: _C) -> None:
        self.contents = list(contents)


def test_scenario_turn_continues_after_brief() -> None:
    from tests.orm_mart.harness.run_mart_agent import scenario_turn_continues

    assert scenario_turn_continues(workflow_completed=False, turns_left=True)
    assert not scenario_turn_continues(workflow_completed=False, turns_left=False)
    assert not scenario_turn_continues(workflow_completed=True, turns_left=True)


def test_ag_empty_tool_nudge() -> None:
    assert messages_had_tool_call(None) is False
    assert messages_had_tool_call([_M(_C("text"))]) is False
    assert messages_had_tool_call([_M(_C("function_call"))]) is True

    c, go = step_empty_tool_counter(had_tools=True, counter=None)
    assert c is None and go is False

    c, go = step_empty_tool_counter(had_tools=False, counter=None)
    assert (c, go) == (1, True)

    c, go = step_empty_tool_counter(had_tools=False, counter=1)
    assert (c, go) == (0, True)

    c, go = step_empty_tool_counter(had_tools=False, counter=0)
    assert (c, go) == (0, False)

    c, go = step_empty_tool_counter(had_tools=True, counter=1)
    assert c is None and go is False

    assert should_nudge_schema_stuck(
        ["intent_preprocess_tool", "search_table_schema"],
        session_ended=False,
        nudges_used=0,
    )
    assert not should_nudge_schema_stuck(
        ["intent_preprocess_tool"],
        session_ended=False,
        nudges_used=0,
    )
    assert not should_nudge_schema_stuck(
        ["search_table_schema", "query_duckdb_tool"],
        session_ended=False,
        nudges_used=0,
    )
    assert not should_nudge_schema_stuck(
        ["get_table_schema"],
        session_ended=False,
        nudges_used=2,
    )


def test_ag_brief_await_not_nested_run() -> None:
    src = Path(__file__).resolve().parent.joinpath("harness/maf_tools.py").read_text()
    assert "asyncio.run(" not in src
    assert "await run_briefing_pipeline(" in src
    ctx = TurnContext()
    payload = _invoke(_tool_map(ctx)["generate_brief_tool"])
    assert payload.get("ok") is False
    assert payload.get("reason") == "no_pending_result"
    assert "brief_markdown" not in payload
    assert "请先成功调用 query_duckdb_tool" in (payload.get("feedback") or "")
    assert ctx.session_ended is not True


def test_ag_brief_prod_ack_blocks(monkeypatch) -> None:
    """成功简报：回灌主编排的是生产短 ack，markdown 只挂 ctx，并阻塞。"""

    async def _fake_pipeline(*_a, **_k):
        return {"briefing": "陈航远 135"}

    monkeypatch.setattr(
        "tests.orm_mart.harness.maf_tools.run_briefing_pipeline",
        _fake_pipeline,
    )
    ctx = TurnContext()
    ctx.query_executed = True
    ctx.last_rows = [{"person_name": "陈航远", "n": 135}]
    ctx.last_sql = "SELECT 1"
    payload = _invoke(_tool_map(ctx)["generate_brief_tool"])
    assert payload.get("ok") is True
    assert "brief_markdown" not in payload
    assert "【简报已生成】" in (payload.get("feedback") or "")
    assert ctx.session_ended is True
    assert "陈航远" in (ctx.last_brief_markdown or "")
    assert "SELECT 1" in (ctx.last_brief_markdown or "")
    assert "【术语偏差与口径说明】" not in (ctx.last_brief_markdown or "")


def test_ag_brief_inserts_term_notice(monkeypatch) -> None:
    async def _fake_pipeline(*_a, **_k):
        return {"briefing": "本周陈列店铺市率上升。"}

    monkeypatch.setattr(
        "tests.orm_mart.harness.maf_tools.run_briefing_pipeline",
        _fake_pipeline,
    )
    ctx = TurnContext()
    ctx.query_executed = True
    ctx.last_rows = [{"n": 1}]
    ctx.last_sql = "SELECT 1"
    ctx.term_notices = ["检索词「特陈列店」不是标准术语。"]
    payload = _invoke(_tool_map(ctx)["generate_brief_tool"])
    brief = ctx.last_brief_markdown or ""
    assert payload.get("ok") is True
    assert "term_notices" not in payload
    assert brief.index("本周陈列店铺市率上升。") < brief.index("【术语偏差与口径说明】")
    assert brief.index("【术语偏差与口径说明】") < brief.index("【简报数据依据】")
    assert ctx.term_notices == []


def test_ag_search_hides_term_notices_from_model(monkeypatch) -> None:
    def _fake_search(query, **_kwargs):
        return {
            "ok": True,
            "query": query,
            "hits": [
                {
                    "table": "metric_store_asof",
                    "column": "is_display_shop",
                    "business_name": "陈列店",
                    "synonyms": "特陈店、有无陈列、陈列门店",
                    "snippet": "是否陈列店（是/否）",
                    "score": 4.0,
                    "rank": 1,
                }
            ],
            "term_notices": [
                "检索词「特陈列店」不是标准术语。检索把它对齐到了「是否陈列店（metric_store_asof.is_display_shop）」。"
            ],
            "feedback": "ok",
        }

    monkeypatch.setattr(
        "tests.orm_mart.harness.maf_tools.search_table_schema",
        _fake_search,
    )
    ctx = TurnContext(user_text="今天林浩主推路线上的特陈列店有哪些")
    payload = _invoke(_tool_map(ctx)["search_table_schema"], query="is_display_shop")
    assert "term_notices" not in payload
    assert ctx.term_notices
    assert any("特陈列店" in n for n in ctx.term_notices)


def test_ag_sql_log_keeps_full_sql() -> None:
    ctx = TurnContext()
    sql = "SELECT 1 AS n, '" + ("x" * 520) + "' AS pad"
    payload = _invoke(_tool_map(ctx)["query_duckdb_tool"], sql=sql)
    assert payload.get("ok") is True
    logged = [c for c in ctx.log.calls if c["tool"] == "query_duckdb_tool"]
    assert logged
    assert len(str(logged[0]["args"]["sql"])) > 500
    assert "pad" in str(logged[0]["args"]["sql"])


def test_ag_litellm_qwen_max() -> None:
    """harness 走 LiteLLM :4000 + qwen-max，不直连 DashScope。"""
    import os

    from app.core.config import get_settings
    from app.core.openai_client import _reset_openai_client
    from tests.orm_mart.harness.run_mart_agent import apply_mart_agent_model

    keys = ("AGENT_MODEL", "AGENT_BASE_URL", "AGENT_API_KEY", "MART_AGENT_MODEL")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.pop("MART_AGENT_MODEL", None)
    try:
        model = apply_mart_agent_model()
        s = get_settings()
        assert model == "qwen-max"
        assert "4000" in (s.agent_base_url or "")
        assert "dashscope" not in (s.agent_base_url or "").lower()
        noproxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
        assert "127.0.0.1" in noproxy
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_settings.cache_clear()
        _reset_openai_client()


def test_ag_search_kind_summary_is_all() -> None:
    ctx = TurnContext()
    payload = _invoke(
        _tool_map(ctx)["search_table_schema"],
        query="畅销产品 SKU",
        kind="summary",
    )
    assert payload.get("ok") is True
    assert payload.get("reason") != "bad_kind"
    assert int(payload.get("hit_count") or 0) > 0
