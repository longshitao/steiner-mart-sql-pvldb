"""Load orm-local NLD prompt + policy + briefing 注入序。

实验栈真相源均在 ``tests/orm_code_graph``，不读生产 Settings /
根目录 ``workflow_orchestration.json``。

注入纪律（务必遵守）
--------------------
* **不注入 S1**。历史 S1 与 policy / NLD 职责重叠（意图、查库、简报、结束），
  曾导致「双必须先」冲突；身份与「先查政策」已由 ``nld_system_prompt`` 承担，
  编排只在 policy。库内可仍保留 S1 行（兼容灌库/对照），但 ``build_orm_system_stack``
  **必须跳过**。
* **不注入 S6**：仅供 intent_preprocess agent。
* **不注入 S7 原文**：YAML 经 ``render_schema_catalog`` 成瘦地图后再注入（若启用）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from tests.orm_code_graph.runtime.nld_system_prompt import (
    LA_NLD_SYSTEM_PROMPT_TEMPLATE,
    format_la_nld_system_prompt,
)
from tests.orm_code_graph.runtime.policy_inventory_check import INVENTORY_CHECK_POLICY

_RUNTIME_DIR = Path(__file__).resolve().parent
_ORM_ROOT = _RUNTIME_DIR.parent  # tests/orm_code_graph
DEFAULT_ORM_DB = _ORM_ROOT / "inventory_weekly.duckdb"

# 主编排 briefing 注入时跳过的 section_key（大小写不敏感比较用 upper）
SKIP_BRIEFING_KEYS = frozenset(
    {
        "S1",  # 错位段：与 NLD+policy 重复，禁止注入
        "S6",  # 仅 intent_preprocess_agent
        "S7",  # catalog YAML 原文；用 render 瘦地图替代
    }
)


def load_runtime(
    *,
    city_hint: str = "深圳",
    agent_hint: str = "",
) -> dict[str, Any]:
    """Return self-contained runtime bundle for orm harness."""
    prompt = format_la_nld_system_prompt(city_hint=city_hint, agent_hint=agent_hint)
    policy = dict(INVENTORY_CHECK_POLICY)
    return {
        "nld_system_prompt": prompt,
        "nld_system_prompt_template": LA_NLD_SYSTEM_PROMPT_TEMPLATE,
        "policy": policy,
        "policy_id": policy["policy_id"],
        "runtime_dir": str(_RUNTIME_DIR),
        "skip_briefing_keys": sorted(SKIP_BRIEFING_KEYS),
    }


def iter_orm_briefing_sections(
    db_path: Path | None = None,
    *,
    skip_keys: Iterable[str] | None = None,
) -> list[tuple[int, str, str]]:
    """从实验库按 seq 读取 briefing；默认跳过 S1/S6/S7。"""
    import duckdb

    path = Path(db_path) if db_path else DEFAULT_ORM_DB
    skip = {str(k).upper() for k in (skip_keys if skip_keys is not None else SKIP_BRIEFING_KEYS)}
    con = duckdb.connect(str(path), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT seq, section_key, content
            FROM briefing_sections
            ORDER BY seq ASC
            """
        ).fetchall()
    finally:
        con.close()

    out: list[tuple[int, str, str]] = []
    for seq, key, content in rows:
        k = str(key)
        if k.upper() in skip:
            continue
        text = str(content or "").strip()
        if not text:
            continue
        out.append((int(seq), k, text))
    return out


def build_orm_system_stack(
    *,
    db_path: Path | None = None,
    city_hint: str = "深圳",
    agent_hint: str = "",
    include_policy_as_system: bool = False,
) -> list[dict[str, str]]:
    """组装实验栈 system 消息（**不含 S1**）。

    默认序：
      NLD → （可选：当前政策摘要）→ S2 → SBIZ → S3 → S4 → S5 …
    policy 正常应由 ``query_policy_kb_tool`` 回灌；若 harness 要预置，
    设 ``include_policy_as_system=True``。
    """
    bundle = load_runtime(city_hint=city_hint, agent_hint=agent_hint)
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": bundle["nld_system_prompt"]},
    ]
    if include_policy_as_system:
        p = bundle["policy"]
        block = (
            f"【当前政策】policy_id={p['policy_id']} / {p['policy_name']}\n"
            f"{p['instruction']}\n\n"
            + "\n".join(
                f"- {s['step_id']}: {s['action']}" for s in (p.get("steps") or [])
            )
        )
        msgs.append({"role": "system", "content": block})

    for seq, key, content in iter_orm_briefing_sections(db_path):
        # 防御：即使 skip 集被改坏，也绝不注入 S1
        if str(key).upper() == "S1":
            continue
        msgs.append({"role": "system", "content": content})
        _ = seq  # seq 仅用于库序；消息本身不带序号前缀
    return msgs


def assert_isolation_contract() -> None:
    """Static checks for P1-NLD / P1-POL / P1-ISO / 跳过 S1。"""
    bundle = load_runtime()
    nld = bundle["nld_system_prompt"]
    policy = bundle["policy"]
    pol_blob = policy["instruction"] + "".join(
        s.get("action", "") for s in (policy.get("steps") or [])
    )
    assert "query_policy_kb_tool" in nld
    assert "intent_preprocess_tool" not in nld
    assert "intent_preprocess_tool" in policy["instruction"]
    assert "query_duckdb_tool" in pol_blob
    assert "generate_brief_tool" in pol_blob
    assert "search_table_schema" in pol_blob
    assert "resolve_join_closure" in pol_blob
    assert "⊆" not in pol_blob
    assert "workflow_completed_tool" in policy["instruction"]
    assert "raise_missing_info_tool" not in pol_blob
    assert "S1" in bundle["skip_briefing_keys"]

    assert "orm_code_graph" in bundle["runtime_dir"].replace("\\", "/")
    from tests.orm_code_graph.runtime import nld_system_prompt as nld_mod

    assert nld_mod.__file__ and "orm_code_graph" in nld_mod.__file__.replace("\\", "/")

    # 注入栈不得出现 S1 正文特征（库内可有 S1，但 build 必须跳过）
    stack = build_orm_system_stack()
    keys_via_db = [k for _, k, _ in iter_orm_briefing_sections()]
    assert "S1" not in keys_via_db
    assert all("【S1" not in m["content"][:20] for m in stack if m["role"] == "system")
