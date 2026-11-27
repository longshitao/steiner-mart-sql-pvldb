#!/usr/bin/env python3
"""结果简报 Agent（与 Declaration-Only 主编排解耦）。

设计见：DuckDB库存多维分析-Declaration-Only验证程序.md §5.1

链路:
  1. 输入：用户问题 + 宽结果 list[dict]（已在手里，不再查库）
  2. 上下文：RB-S1 身份 +（写简报步）RB-Skills；**不灌**数据集 S3 DDL
  3. 列数 ≤ 6：跳过选列，直接写结论（1 次 LLM）
  4. 列数 > 6：表头 + 3 行样例 → 选 columns（重要靠左，最多 10 列）+ order_by，再投影（2 次 LLM）
  5. write_briefing 只出结论句；程序按同一份 narrow 渲 Markdown 表（AO-DOA-brief-fill）

接入主编排（test_inventory_duckdb_decl）：
  LLM 显式调用 generate_brief_tool → Engine 读缓存 rows → run_briefing_pipeline；
  宽表不灌 MAF；简报以 assistant 展示并阻塞停等（可附【简报数据依据】SQL）。

运行（conda steiner，无沙箱；须显式 --db）:
  cd <repo-root>
  python app/services/result_briefing_agent.py --db tests/orm_mart/mart_slice_mp.duckdb --self-test
  python app/services/result_briefing_agent.py \\
    --db datasets/director_ops.duckdb --question '…' --rows-json path/to/wide.json
  # LLM 经 AgentPool create_agent（不传 model）；请求 options.model=Settings.agent_briefing_model（默认 qwen-chat）
  # 思考开关由 LiteLLM 别名钉死；不加 /no_think
  #
  # ★ 事件循环（生产路径，务必遵守）：
  #   简报 LLM 必须跑在 uvicorn 同一个 loop 上（await create_agent / get_response）。
  #   禁止再开一个 loop（线程里 asyncio.run、同步 .result() 堵主循环等）。
  #   Agent 池的 AsyncOpenAI 绑在 uvicorn loop；另开 loop 会把 plus 调用挂死，
  #   超时后主编排下一轮仍卡在 generate_brief_tool（workflow 6cab73d8）。
  #   超时只用 asyncio.wait_for 在同一 loop 上 cancel Task。
  #   仅本文件 CLI（无 running loop）允许 asyncio.run。
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import re
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Awaitable, TypeVar

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_dotenv() -> None:
    env_path = _ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _settings():
    from app.core.config import get_settings

    return get_settings()


def _omit_sampling(model: str) -> bool:
    return os.getenv("AGENT_OMIT_SAMPLING", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ) or str(model).lower().startswith("kimi-k3")


SAMPLE_ROWS = 3
NARROW_ROW_CAP = None  # 选列后投影不再截行；None = 保留全部行
RESULT_ROW_SAMPLE = 100  # 未截断的简报提示词只附前 100 行明细，合计仍用全量
# 主编排约定：宽表行数 > 此阈值才调用本 agent（本文件只提供判定，不改声明式主链路）
BRIEFING_TRIGGER_ROWS = 10
# SQL 已投影到这么多列以内时，不再为选列打一次 LLM（<= 6 列跳过，不能为了截断而截断）
SKIP_SELECT_MAX_COLS = 6
# 选列结果最多保留这么多列（左→右 = 问句重要性）
SELECT_MAX_COLS = 10
BRIEFING_TIMEOUT_SECONDS = 20.0

T = TypeVar("T")


class BriefingTimeoutError(TimeoutError):
    """简报整段超过 briefing_timeout_seconds。"""


def briefing_timeout_seconds() -> float:
    try:
        v = float(getattr(_settings(), "briefing_timeout_seconds", BRIEFING_TIMEOUT_SECONDS))
    except Exception:
        v = BRIEFING_TIMEOUT_SECONDS
    return v if v > 0 else BRIEFING_TIMEOUT_SECONDS


def briefing_failure_feedback(
    *,
    kind: str,
    detail: str = "",
    row_count: int = 0,
    timeout_s: float | None = None,
) -> str:
    """主编排可见的简报失败说明。工具不自重试；是否再调 generate_brief_tool 由主编排决定。"""
    retry = (
        "本工具不会自动重试，下一步由你决定。"
        "查询结果仍在引擎缓存中，不必重跑 SQL。"
        "你可以再次调用 generate_brief_tool 尝试生成，或如实告知用户简报未生成。"
    )
    if kind == "timeout":
        sec = BRIEFING_TIMEOUT_SECONDS if timeout_s is None else float(timeout_s)
        return f"【简报未生成】生成简报超时（{sec:.0f}秒）。{retry}"
    if kind == "error":
        err = (detail or "未知错误").strip()[:200]
        return f"【简报未生成】生成简报失败：{err}。{retry}"
    if kind == "empty":
        return f"【简报未生成】简报正文为空（row_count={row_count}）。{retry}"
    if kind == "no_pending":
        return (
            "【简报未生成】引擎没有缓存的合格查询结果。"
            "请先成功调用 query_duckdb_tool（含 0 行），再调用 generate_brief_tool。"
        )
    return f"【简报未生成】生成简报失败。{retry}"


async def run_with_timeout(
    awaitable: Awaitable[T], *, timeout: float, label: str = "简报生成"
) -> T:
    """在 **当前** event loop 上跑协程；到期 cancel Task（打断简报 LLM）。

    必须与 uvicorn / 主编排同一 loop。禁止把协程丢到别的线程再新开 loop。
    """
    sec = float(timeout)
    if sec <= 0:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=sec)
    except asyncio.TimeoutError as exc:
        raise BriefingTimeoutError(f"{label}超时（{sec:.0f}秒）") from exc


async def _call_chat(messages: list[dict[str, str]]) -> str:
    """生产 ``_chat`` 为 async；单测可 mock 成同步函数。"""
    result = _chat(messages)
    if inspect.isawaitable(result):
        return await result
    return str(result)


def should_trigger_briefing_agent(wide_row_count: int) -> bool:
    """SQL 成功后的宽表行数是否应走本 agent（>10）。"""
    return int(wide_row_count) > BRIEFING_TRIGGER_ROWS


def should_skip_select_columns(wide_rows: list[dict[str, Any]]) -> bool:
    """列已经很少（SQL 已投影，<= 6 列）时跳过选列 LLM。"""
    return len(result_headers(wide_rows)) <= SKIP_SELECT_MAX_COLS


# ── 本 agent 专用 briefing（RB-*；勿直接复用主编排 S1/S2/S5 全文）────────────
# 对照：
#   主编排 S1 = SQL 专家 + 工具/政策/多轮结束 → 简报 agent **不需要**（会误导去查库）
#   主编排 S2 = DuckDB SQL 写法 → 简报 agent **不需要**
#   数据集 S3 = Schema + 业务背景 → **不灌**（写 SQL 用；简报只看表头/单元格）
#   主编排 S4 = SQL 示例 → 不需要
#   主编排 S5 Skills → 只抽与「写简报/照抄」相关的几条 → 本文件 RB-Skills
#   本文件原 select/write 的 system 段 ≈ 本 agent 自己的 S2（作业规范）

RB_S1_IDENTITY = """【RB-S1 · 结果简报身份】
你是「结果简报」助手：不写 SQL、不查库、不调业务工具。
上游已给出查询结果；你的工作只有两步之一：
（A）根据用户问题选出写简报所需的列与排序规则；或
（B）根据已投影的窄表，直接回答问题并写简报。
数字、姓名、店名、地址必须来自当轮给出的结果表，禁止编造或由 id 臆造展示名。"""

RB_S2_SELECT = """【RB-S2 · 选列与排序规范】
根据【用户问题】与【表头】（及【字段含义说明】）+ 少许样例行，只输出一个 JSON（不要 Markdown 围栏）：
{"columns": ["col_a", …], "order_by": [{"column": "col_x", "direction": "asc|desc"}], "reason": "一句话"}

规则：
- columns / order_by.column 必须是表头已有列名（逐字拷贝），禁止臆造。
- columns 按问句重要性从左到右排列（唯一标识列/分组键 + 越能直接回答问题的列越靠前）；最多 10 个。
- 必须保留能起到唯一标识行主体或分组作用的列（如对象的 id/编号、名称/姓名、日期/周期、分类/分组维度等），切勿仅选度量数值列或属性列而丢掉行主体的唯一标识列（导致多行无法区分是谁）；具体保留哪些列必须紧扣【用户问题】。
- 请严格对照【字段含义说明】选择与用户所问指标完全对应的列（如问「单均件数」必选 drop_size_qty*，勿仅选总箱数 qty* 替代；问「进货周期/间隔」必选 avg_adjacent_gap_days 等间隔列），保留判决/标签列（*verdict*、*_label）。
- 关于 order_by：若上游 SQL 已指定顶层 ORDER BY，请直接输出 "order_by": [] 保持上游 SQL 排序，禁止改排；仅当上游 SQL 未排序且【用户问题】有明确排序/排名/时间序列诉求时，才填写对应的 order_by。
- 不得选出表头以外的列。样例行只助理解列语义，不是分析结果。"""

RB_S2_BRIEF = """【RB-S2 · 写简报规范】
根据【用户问题】与【窄结果表】（及【字段含义说明】）只写结论：
- 用一两句直接回答问题。
- 严格对照【字段含义说明】区分相近指标（如 qty_win 是销售总箱数/件数，drop_size_qty_win 才是单均件数，切勿张冠李戴）。
- 若用户问及总数/合计，且输入给出了【程序预计算汇总】，直接引用该汇总值作总数，切勿将首行分项当作总数；若提示某列为同一主体的重复标量，直接引用单行值，严禁跨行累加。若同时给出各主体小计，各家只引用自己的小计，全表合计只称多主体合并总计，禁止写成每一家都是这个数。
- 窄表已是子维明细（一行一个系列、渠道、路线等）时，只引用各主体小计和表中已有的行值。禁止自行把多行合并成更大类，禁止自行计算占比。
- 比率列（列名含 ratio、rate、pct，原值在 0 到 1 之间）在窄表里已写成百分数，固定保留 2 位小数，末位四舍五入。正文照抄这个百分数，不要改位数。
- 其他带小数的数值固定保留小数点后 4 位，末位四舍五入。整数保持原样。正文照抄窄表中的这个写法，不要改位数。
- 不要输出 Markdown 表或表体；表格由程序根据窄表生成。
- 不要长篇套话；不要输出与问题无关的内容。"""

RB_EMPTY_ROWS = """【0 行怎么回答】
这一轮查询执行成功，窄表是空的（0 行）。这不是缺字段，也不是查询失败。
用「结果中无该记录」起句，紧接着一句否定，点明问句里的对象。不要复述 SELECT 列名，不要编造原因（例如全为 NULL、未录入、门店已倒闭），不要画空表。问句里没有「名为」就不要写「名为」。

例子：
- 问「查找名为福瑞德超市的门店」→「结果中无该记录：找不到名为福瑞德超市的门店。」
- 问「查看陈飞名下所有空跑沉睡双支柱店的清单」→「结果中无该记录：陈飞名下没有空跑沉睡双支柱店。」
- 问「查看全所临期预警门店的单品明细」→「结果中无该记录：全所没有临期预警单品。」"""

RB_SKILLS = """【RB-Skills · 简报纪律】
1. 判决照抄：若窄表有 improve_verdict / *_label / more_label 等判决列，结论句必须照抄原文，禁止改写或对着数字口算「谁更好/有没有进步」。
2. 展示名照抄：店名、姓名、地址、SKU 名必须来自窄表单元格；禁止由 store_id/person_id 生成「门店XA-128」一类名称。
3. 缺列则明说：只有窄表有行、但没有回答所需字段时，才说明「结果中无该字段」，禁止补造。结果表是 0 行时不要用这句。
4. 计量与口径：销量等单位与业务背景一致时用「箱」等库内口径，不引入外部知识改数。"""


# ── 数据集 S3（与主编排同源）──────────────────────────────────────────────


def load_dataset_s3(*, workflow_id: str, dataset_url: str) -> str:
    """从 DuckDB briefing_sections 读取数据集 S3（Schema + 业务背景）。"""
    from app.services.linear_analysis.duckdb_session_cache import get_duckdb

    con = get_duckdb(workflow_id=workflow_id, dataset_url=dataset_url)
    row = con.execute(
        """
        SELECT content FROM briefing_sections
        WHERE section_key = 'S3'
        ORDER BY seq ASC
        LIMIT 1
        """
    ).fetchone()
    if not row or not str(row[0]).strip():
        raise RuntimeError("briefing_sections 缺少 S3；请重建本数据集 DuckDB")
    return str(row[0]).strip()


def load_briefing_s1_s3(*, workflow_id: str, dataset_url: str) -> dict[str, str]:
    """兼容旧调用：返回 RB-S1 + 数据集 S3（不再注入主编排 S1）。"""
    return {
        "S1": RB_S1_IDENTITY.strip(),
        "S3": load_dataset_s3(workflow_id=workflow_id, dataset_url=dataset_url),
    }


def _context_messages(
    _briefing: dict[str, str] | None = None,
    *,
    include_skills: bool = False,
) -> list[dict[str, str]]:
    """组装本 agent 上下文：RB-S1 →（可选）RB-Skills。不灌数据集 S3。"""
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": RB_S1_IDENTITY.strip()},
    ]
    if include_skills:
        msgs.append({"role": "system", "content": RB_SKILLS.strip()})
    return msgs


# ── 纯函数：投影（无 LLM）────────────────────────────────────────────────


def result_headers(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    # 保序：首行键序 + 后续行新出现的键
    keys: list[str] = list(rows[0].keys())
    seen = set(keys)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    return keys


def sample_preview(rows: list[dict[str, Any]], n: int = SAMPLE_ROWS) -> list[dict[str, Any]]:
    return rows[: max(0, n)]


def project_rows(
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    row_cap: int | None = NARROW_ROW_CAP,
    order_by: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """从宽结果投影；按 order_by 排序；默认不截行（row_cap=None）。

    order_by 形如: [{"column": "rn", "direction": "asc"}, {"column": "total_sales", "direction": "desc"}]
    """
    headers = set(result_headers(rows))
    cols = [c for c in columns if c in headers]
    if not cols:
        return []
    working = list(rows)
    specs = _normalize_order_by(order_by, headers)
    if specs:
        # 多键：从次要键到主要键做稳定排序
        for col, direction in reversed(specs):
            reverse = direction == "desc"

            def _one_key(row: dict[str, Any], _c: str = col) -> tuple:
                val = row.get(_c)
                if val is None:
                    return (1, "")
                if isinstance(val, (int, float)):
                    return (0, val)
                try:
                    return (0, float(val))
                except (TypeError, ValueError):
                    return (0, str(val))

            working = sorted(working, key=_one_key, reverse=reverse)

    out = [{c: r.get(c) for c in cols} for r in working]
    if row_cap is not None and row_cap >= 0:
        out = out[:row_cap]
    return out


_RATIO_COL_MARKERS = ("ratio", "rate", "pct")


def _is_ratio_column(col_name: str) -> bool:
    lower = (col_name or "").strip().lower()
    if not lower:
        return False
    tokens = [t for t in re.split(r"[^a-z0-9]+", lower) if t]
    if set(tokens) & set(_RATIO_COL_MARKERS):
        return True
    return any(mark in lower for mark in _RATIO_COL_MARKERS)


def format_ratio_percent(val: Any) -> str | None:
    """0～1 的比率写成百分数：保留 2 位小数，末位四舍五入。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        dec = val
    elif isinstance(val, int):
        dec = Decimal(val)
    elif isinstance(val, float):
        if not math.isfinite(val):
            return None
        dec = Decimal(str(val))
    else:
        try:
            dec = Decimal(str(val).strip())
        except Exception:
            return None
    if not dec.is_finite() or dec < 0 or dec > 1:
        return None
    pct = (dec * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{pct}%"


def format_plain_decimal(val: Any) -> str | None:
    """带小数的普通数值：保留小数点后 4 位，末位四舍五入。整数不改。"""
    if val is None or isinstance(val, (bool, int)):
        return None
    if isinstance(val, Decimal):
        dec = val
    elif isinstance(val, float):
        if not math.isfinite(val):
            return None
        dec = Decimal(str(val))
    else:
        return None
    if not dec.is_finite() or dec == dec.to_integral_value():
        return None
    q = dec.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"{q:.4f}"


def _display_value(key: str, val: Any) -> Any:
    if _is_ratio_column(str(key)):
        pct = format_ratio_percent(val)
        if pct is not None:
            return pct
    plain = format_plain_decimal(val)
    return plain if plain is not None else val


def _ratio_display_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """写简报提示里的数字换成与表格相同的写法，正文才能照抄。"""
    return [{k: _display_value(str(k), v) for k, v in row.items()} for row in rows]


def _md_cell(val: Any, col: str = "") -> str:
    if val is None:
        return "-"
    shown = _display_value(col, val)
    return str(shown).replace("|", "\\|")


def render_narrow_markdown(
    columns: list[str],
    rows: list[dict[str, Any]],
) -> str:
    """按 columns 顺序渲 Markdown 表；None → '-'；单元格内 | 转义。"""
    cols = [c for c in columns if c]
    if not cols:
        return ""
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(_md_cell(r.get(c), c) for c in cols) + " |")
    return "\n".join(lines)


def _strip_markdown_tables(text: str) -> str:
    """剥掉 LLM 误吐的 Markdown 表块（整行 |…|）。"""
    kept: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            continue
        kept.append(line)
    return "\n".join(kept)


def _compose_briefing(
    brief_text: str,
    columns: list[str],
    narrow: list[dict[str, Any]],
) -> str:
    brief = _strip_markdown_tables(brief_text).strip()
    table = render_narrow_markdown(columns, narrow)
    if brief and table:
        return f"{brief}\n\n{table}"
    return brief or table


# ---------------------------------------------------------------------------
# 可加数值列程序预计算合计（防止分组查询无总计列时简报模型把首行分项误当总数）
# ---------------------------------------------------------------------------
# 背景说明（重要，勿轻易删改）：
# 1. 主模型在写 GROUP BY 分布查询（如「查看方谊名下未拜访沉睡门店的数量与路线分布」）时，
#    经常只 SELECT route_label, COUNT(*) AS unvisited_dormant_cnt GROUP BY route_id，
#    结果表只有 [19, 18, 17] 三行分项，没有总计列（54）。
# 2. 简报模型（RB_S1 / RB_SKILLS）被严格约束「禁止口算、只引用给定数字」。
#    当窄表没有总计列（甚至上下文中还残留主推线单条路线 19 家的干扰数字）时，
#    简报模型会直接把首行的 19 当作总数，写出“总数为19家，分布在3条路线：19家、18家、17家”的自相矛盾结论。
# 3. 因此在 Python 层对未截断的多行窄表做确定性的「可加列求和」，把精确合计显式喂给 write_briefing：
#    - 仅对明确代表计数、销量、金额等可累加指标的列名求和（_ADDITIVE_COL_TOKENS）；
#    - 严格排除比率、均量、单均、编号、工号、排名、天数、权重、经纬度等不可加列（_NON_ADDITIVE_COL_TOKENS）；
#    - 若 SQL 结果已被 LIMIT 截断（truncated=True），部分行之和不代表全量总数，此时不输出列合计。
_ADDITIVE_COL_TOKENS: tuple[str, ...] = (
    "cnt",
    "count",
    "qty",
    "amount",
    "sales",
    "sum",
    "total",
    "num",
    "stores",
    "boxes",
    "orders",
    "visits",
)

_NON_ADDITIVE_COL_TOKENS: tuple[str, ...] = (
    "rate",
    "ratio",
    "pct",
    "percent",
    "avg",
    "mean",
    "drop_size",
    "price",
    "id",
    "no",
    "code",
    "rank",
    "rn",
    "days",
    "gap",
    "weight",
    "score",
    "level",
    "lat",
    "lng",
    "date",
    "time",
    "year",
    "month",
    "week",
)


def _is_additive_metric_column(col_name: str) -> bool:
    """判断列名是否属于可跨行累加的度量列（计数 / 销量 / 金额）。"""
    lower = (col_name or "").strip().lower()
    if not lower:
        return False
    tokens = [t for t in re.split(r"[^a-z0-9]+", lower) if t]
    token_set = set(tokens)
    # 只要命中任何不可加词根（如 rate/ratio/avg/rank/no/id/drop_size），一律排除
    if token_set & set(_NON_ADDITIVE_COL_TOKENS):
        return False
    if any(bad in lower for bad in ("drop_size", "rate", "ratio", "pct", "avg")):
        return False
    return bool(token_set & set(_ADDITIVE_COL_TOKENS))


_PARENT_ENTITY_COLS: tuple[str, ...] = (
    "store_no",
    "store_name",
    "employee_no",
    "person_name",
    "owner_person_name",
    "rep_name",
    "sales_employee_no",
)

_PARENT_SCALAR_COLS: tuple[str, ...] = (
    "avg_adjacent_gap_days",
    "first_order_date",
    "last_order_date",
    "gap_days",
    "drop_size_qty_win",
    "drop_size_qty",
    "narrow_order_ratio_win",
    "pile_qty",
    "channel_l2",
    "store_level",
)

_CHILD_DIM_COLS: tuple[str, ...] = (
    "atlas_l3",
    "atlas_l4",
    "atlas_l5",
    "series_last_order_date",
    "is_stalled",
    "days_since",
    "visit_id",
    "event_date",
    "event_at",
    "dwell_sec",
    "dwell_minutes",
)


def _detect_broadcast_scalars(
    narrow_rows: list[dict[str, Any]],
) -> dict[str, int | float]:
    """识别 1:N JOIN 下同一主实体跨多行子维重复广播的汇总数值列（防翻倍累加）。"""
    if len(narrow_rows) < 2:
        return {}
    headers = result_headers(narrow_rows)
    header_set = set(headers)
    has_single_parent = False
    for ent_col in _PARENT_ENTITY_COLS:
        if ent_col not in header_set:
            continue
        ent_vals = {
            str(r.get(ent_col)).strip()
            for r in narrow_rows
            if r.get(ent_col) is not None and str(r.get(ent_col)).strip()
        }
        if len(ent_vals) == 1:
            has_single_parent = True
            break
    if not has_single_parent:
        return {}

    has_constant_parent_scalar = False
    for sc_col in _PARENT_SCALAR_COLS:
        if sc_col not in header_set:
            continue
        sc_vals = {
            str(r.get(sc_col)).strip()
            for r in narrow_rows
            if r.get(sc_col) is not None and str(r.get(sc_col)).strip()
        }
        if len(sc_vals) == 1:
            has_constant_parent_scalar = True
            break

    has_varying_child_dim = False
    for ch_col in _CHILD_DIM_COLS:
        if ch_col not in header_set:
            continue
        ch_vals = {
            str(r.get(ch_col)).strip()
            for r in narrow_rows
            if r.get(ch_col) is not None and str(r.get(ch_col)).strip()
        }
        if len(ch_vals) > 1:
            has_varying_child_dim = True
            break

    if not (has_constant_parent_scalar or has_varying_child_dim):
        return {}

    broadcast: dict[str, int | float] = {}
    for col in headers:
        if not _is_additive_metric_column(col):
            continue
        values: list[int | float] = []
        all_int = True
        valid_col = True
        for row in narrow_rows:
            val = row.get(col)
            if val is None or isinstance(val, bool):
                valid_col = False
                break
            if isinstance(val, int):
                values.append(val)
            elif isinstance(val, float):
                all_int = False
                values.append(val)
            else:
                try:
                    num_str = str(val).strip()
                    if not num_str:
                        valid_col = False
                        break
                    if "." in num_str:
                        all_int = False
                        values.append(float(num_str))
                    else:
                        values.append(int(num_str))
                except (TypeError, ValueError):
                    valid_col = False
                    break
        if valid_col and len(values) == len(narrow_rows) and len(set(values)) == 1:
            v0 = values[0]
            broadcast[col] = int(v0) if all_int else round(float(v0), 2)
    return broadcast


def summarize_additive_totals(
    narrow_rows: list[dict[str, Any]],
    *,
    truncated: bool = False,
) -> dict[str, int | float]:
    """对未截断的多行窄表（>= 2 行）计算可加数值列的精确合计（排除 1:N 重复广播标量列）。"""
    if truncated or len(narrow_rows) < 2:
        return {}
    headers = result_headers(narrow_rows)
    broadcast = _detect_broadcast_scalars(narrow_rows)
    totals: dict[str, int | float] = {}
    for col in headers:
        if col in broadcast or not _is_additive_metric_column(col):
            continue
        values: list[int | float] = []
        all_int = True
        valid_col = True
        for row in narrow_rows:
            val = row.get(col)
            if val is None:
                continue
            if isinstance(val, bool):
                valid_col = False
                break
            if isinstance(val, int):
                values.append(val)
            elif isinstance(val, float):
                all_int = False
                values.append(val)
            else:
                try:
                    num_str = str(val).strip()
                    if not num_str:
                        continue
                    if "." in num_str:
                        all_int = False
                        values.append(float(num_str))
                    else:
                        values.append(int(num_str))
                except (TypeError, ValueError):
                    valid_col = False
                    break
        if valid_col and len(values) >= 2:
            total_val = sum(values)
            totals[col] = int(total_val) if all_int else round(float(total_val), 2)
    return totals


_CATEGORY_DIST_COLS: tuple[str, ...] = (
    "owner_person_name",
    "person_name",
    "channel_l2",
    "store_level",
    "is_primary",
)


def _summarize_category_counts(
    narrow_rows: list[dict[str, Any]],
    *,
    truncated: bool = False,
) -> dict[str, list[tuple[str, int]]]:
    """对未截断的多行窄表（>= 2 行），统计低基数分类维度列及布尔标志列的精确分组行数（防大模型目测数错行数）。"""
    if truncated or len(narrow_rows) < 2:
        return {}
    headers = result_headers(narrow_rows)
    out: dict[str, list[tuple[str, int]]] = {}
    cand_cols = list(_CATEGORY_DIST_COLS)
    for h in headers:
        if h.startswith("is_") and h not in cand_cols:
            cand_cols.append(h)
    for col in cand_cols:
        if col not in headers:
            continue
        if col == "person_name" and "owner_person_name" in out:
            continue
        is_flag = col.startswith("is_")
        counts: dict[str, int] = {}
        for row in narrow_rows:
            val = row.get(col)
            if val is None:
                if is_flag:
                    s = "NULL（未命中/不在主推线）" if col == "is_primary" else "NULL"
                    counts[s] = counts.get(s, 0) + 1
                continue
            s = str(val).strip()
            if not s:
                continue
            counts[s] = counts.get(s, 0) + 1
        if 1 < len(counts) <= 12 and (is_flag or len(counts) < len(narrow_rows)):
            out[col] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return out


def _as_metric_number(val: Any) -> int | float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val
    try:
        num_str = str(val).strip()
    except (TypeError, ValueError):
        return None
    if not num_str:
        return None
    try:
        return float(num_str) if "." in num_str else int(num_str)
    except (TypeError, ValueError):
        return None


def _fmt_metric_sum(values: list[int | float]) -> int | float:
    total = sum(values)
    if all(isinstance(v, int) for v in values):
        return int(total)
    return round(float(total), 2)


def _entity_subtotal_note(narrow_rows: list[dict[str, Any]]) -> str:
    """多主体、且每个主体有多行子维时，按主体加总可加列。全表合计保持原样。"""
    if len(narrow_rows) < 3:
        return ""
    headers = result_headers(narrow_rows)
    header_set = set(headers)
    ent_col = ""
    ent_keys: list[str] = []
    for col in _PARENT_ENTITY_COLS:
        if col not in header_set:
            continue
        keys: list[str] = []
        seen: set[str] = set()
        for row in narrow_rows:
            key = str(row.get(col) or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            keys.append(key)
        if 2 <= len(keys) <= 8 and len(narrow_rows) > len(keys):
            ent_col = col
            ent_keys = keys
            break
    if not ent_col:
        return ""
    add_cols = [col for col in headers if _is_additive_metric_column(col)]
    if not add_cols:
        return ""
    label_col = ""
    if ent_col == "store_no" and "store_name" in header_set:
        label_col = "store_name"
    elif ent_col == "employee_no" and "person_name" in header_set:
        label_col = "person_name"
    parts: list[str] = []
    for key in ent_keys:
        group = [row for row in narrow_rows if str(row.get(ent_col) or "").strip() == key]
        label = key
        if label_col:
            names = {
                str(row.get(label_col) or "").strip()
                for row in group
                if str(row.get(label_col) or "").strip()
            }
            if len(names) == 1:
                label = next(iter(names))
        metrics: list[str] = []
        for col in add_cols:
            values: list[int | float] = []
            usable = True
            for row in group:
                raw = row.get(col)
                if raw is None or raw == "":
                    continue
                num = _as_metric_number(raw)
                if num is None:
                    usable = False
                    break
                values.append(num)
            if not usable or len(values) < 2 or len(set(values)) == 1:
                continue
            metrics.append(f"{col}={_fmt_metric_sum(values)}")
        if metrics:
            parts.append(f"{label}({key}) " + ", ".join(metrics) if label != key else f"{label} " + ", ".join(metrics))
    if not parts:
        return ""
    return (
        "；各主体小计（全表合计是这些主体合并后的数，禁止写成每一家都是全表合计）："
        + "；".join(parts)
    )


def format_additive_totals_hint(
    narrow_rows: list[dict[str, Any]],
    *,
    truncated: bool = False,
) -> str:
    """生成注入给 write_briefing 的程序预计算汇总提示行。"""
    totals = summarize_additive_totals(narrow_rows, truncated=truncated)
    broadcast = {} if truncated else _detect_broadcast_scalars(narrow_rows)
    cat_counts = _summarize_category_counts(narrow_rows, truncated=truncated)
    b_note = ""
    if broadcast:
        b_parts = [f"{col} = {val}" for col, val in broadcast.items()]
        b_note = (
            f"；同一主体跨子维行重复展示的汇总标量（实际值即为单行值，严禁跨行累加）：{', '.join(b_parts)}"
        )
    cat_note = ""
    if cat_counts:
        c_parts = [
            f"{col}（{', '.join(f'{k}: {v}' for k, v in items)}）"
            for col, items in cat_counts.items()
        ]
        cat_note = f"；维度分布行数统计：{'; '.join(c_parts)}"
    if not totals:
        if truncated:
            return (
                f"【程序预计算汇总】当前窄表仅展示按排序截断的前 {len(narrow_rows)} 行（非全量明细；"
                "切勿将截断行数当作符合条件的总家数/总行数，若【用户问题】已给出总家数可引用并说明此处展示前 "
                f"{len(narrow_rows)} 行，且因结果截断不计算全量列合计）\n\n"
            )
        if len(narrow_rows) < 2:
            return ""
        return (
            f"【程序预计算汇总】当前结果共 {len(narrow_rows)} 行{b_note}{cat_note}"
            f"（若用户问及命中家数/总行数或维度分布，请直接引用此精确统计值，切勿目测估数或照抄用户问题中的预期数字）\n\n"
        )
    parts = [f"{col} = {val}" for col, val in totals.items()]
    entity_note = "" if truncated else _entity_subtotal_note(narrow_rows)
    merged = "（多主体合并总计，不是每一家的数）" if entity_note else ""
    return (
        f"【程序预计算汇总】当前结果共 {len(narrow_rows)} 行；"
        f"可加指标列合计：{', '.join(parts)}{merged}{b_note}{entity_note}{cat_note}"
        "（若用户问及总数/合计或维度分布，请直接引用此精确汇总值，勿将单行分项当作总数）\n\n"
    )


_FALLBACK_COL_DESCRIPTIONS: dict[str, str] = {
    "store_no": "店号（门店编号）",
    "store_name": "店名（门店名称）",
    "sales_employee_no": "归属业代工号（门店归属业代，非引单人）",
    "owner_person_name": "归属姓名（门店归属业代姓名）",
    "employee_no": "工号（业代工号）",
    "person_name": "姓名（业代姓名）",
    "order_cnt_win": "单数（全窗口累计订单数）",
    "qty_win": "箱数（全窗口累计销售件数/箱数，非单均件数）",
    "sales_amount_win": "销售额（全窗口累计销售金额）",
    "drop_size_qty_win": "单均件数（全窗口单均件数 = 总箱数/总单数）",
    "drop_size_qty": "单均件数（件数/单数）",
    "first_order_date": "破冰日（窗口内首单日期）",
    "last_order_date": "最近一单日期（窗口内末单日期）",
    "avg_adjacent_gap_days": "个体进货间隔（有单日相邻两单平均间隔天数，即平均进货周期）",
    "gap_days": "进货断档天数（距切片日未进货天数）",
    "days_since": "距今未进天数（距该店该系列/SKU最近一单的天数）",
    "is_stalled": "滞销（该系列是否满 45 天未补货）",
    "is_on_shelf": "已铺市（该店该系列是否已铺市，排面识别满 2 次的非沉睡活跃店）",
    "is_moving": "已动销（该店该系列是否有效动销；FALSE 为未动销/系列断档流失）",
    "atlas_l3": "品项（图谱 L3 品项）",
    "atlas_l4": "系列（图谱 L4 产品系列/品系）",
    "atlas_l5": "口味（图谱 L5 口味/规格）",
    "is_primary": "是否在今日主推线上（TRUE 为在今日主推线上；LEFT JOIN 下 NULL/- 表示不在今日主推线上，切勿将 NULL 称为非主推候选线）",
}


def _clean_card_snippet(b_name: str, snip: str) -> str:
    s = re.sub(
        r"^(?:PRIMARY KEY(?:\s*组成列)?|FOREIGN KEY\s*→\s*[^；]+)\s*；\s*",
        "",
        (snip or "").strip(),
    )
    if len(s) > 64:
        s = s[:64].rstrip("；， ") + "…"
    b = (b_name or "").strip()
    if b and s and b not in s:
        return f"{b}（{s}）"
    return s or b


def load_column_descriptions(
    headers: list[str],
    *,
    workflow_id: str = "",
    dataset_url: str = "",
    con: Any | None = None,
) -> dict[str, str]:
    """按当前结果表头提取精简中文业务含义（优先读切片 orm_search_card，辅以标准别名兜底）。"""
    if not headers:
        return {}
    if con is None and dataset_url and dataset_url != "file:///unused":
        try:
            from app.services.linear_analysis.duckdb_session_cache import get_duckdb

            con = get_duckdb(workflow_id=workflow_id or "briefing", dataset_url=dataset_url)
        except Exception:
            con = None

    by_col: dict[str, str] = dict(_FALLBACK_COL_DESCRIPTIONS)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT column_name, table_name, business_name, snippet
                FROM orm_search_card
                WHERE kind = 'column' AND column_name IS NOT NULL AND column_name <> ''
                ORDER BY
                  CASE
                    WHEN table_name = 'metric_store_asof' THEN 0
                    WHEN table_name = 'metric_rep_asof' THEN 1
                    WHEN table_name LIKE 'metric_%' THEN 2
                    ELSE 3
                  END,
                  card_id ASC
                """
            ).fetchall()
            seen_db: set[str] = set()
            for c_name, _t_name, b_name, snip in rows:
                c_key = str(c_name or "").strip()
                if not c_key or c_key in seen_db:
                    continue
                desc = _clean_card_snippet(str(b_name or ""), str(snip or ""))
                if desc:
                    seen_db.add(c_key)
                    by_col[c_key] = desc
        except Exception:
            pass

    out: dict[str, str] = {}
    for h in headers:
        if h in by_col:
            out[h] = by_col[h]
            if h == "is_primary" and "NULL" not in out[h]:
                out[h] += "（LEFT JOIN 门店归属下：TRUE 为在今日主推线上，NULL/- 表示不在今日主推线上，切勿将 NULL 称为非主推候选线）"
            continue
        if h.startswith("store_") and h[6:] in by_col:
            out[h] = f"单店级·{by_col[h[6:]]}"
            continue
        if h.startswith("series_") and h[7:] in by_col:
            out[h] = f"品系级·{by_col[h[7:]]}"
            continue
        cands = [k for k in by_col if h.endswith("_" + k)]
        if cands:
            best = max(cands, key=len)
            out[h] = f"{by_col[best]}（别名，对应 {best}）"
    return out


def format_column_descriptions_hint(
    headers: list[str],
    col_descs: dict[str, str] | None,
) -> str:
    """将表头字段含义渲染为注入 select_columns / write_briefing 的说明块。"""
    if not headers or not col_descs:
        return ""
    lines = [f"- {h}: {col_descs[h]}" for h in headers if col_descs.get(h)]
    if not lines:
        return ""
    return "【字段含义说明】\n" + "\n".join(lines) + "\n\n"


def has_top_level_order_by(sql: str) -> bool:
    """判断 SQL 是否已在顶层显式包含 ORDER BY（括号深度为 0）。"""
    text = (sql or "").strip()
    if not text:
        return False
    depth = 0
    in_single = False
    in_double = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = re.match(r"order\s+by\b", text[i:], flags=re.IGNORECASE)
            if m:
                return True
        i += 1
    return False


def _normalize_order_by(
    order_by: list[dict[str, str]] | None,
    headers: set[str],
) -> list[tuple[str, str]]:
    if not order_by:
        return []
    out: list[tuple[str, str]] = []
    for item in order_by:
        if not isinstance(item, dict):
            continue
        col = str(item.get("column") or item.get("col") or "").strip()
        if not col or col not in headers:
            continue
        direction = str(item.get("direction") or item.get("dir") or "asc").strip().lower()
        if direction not in ("asc", "desc"):
            direction = "asc"
        out.append((col, direction))
    return out


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise ValueError("空响应")
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        raise ValueError(f"无法解析 JSON: {raw[:200]}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("JSON 根节点不是 object")
    return obj


# ── LLM 调用（AgentPool 租用 Client；无 MAF 工具面）─────────────────────────


def _briefing_chat_options(*, temperature: float, settings: Any) -> dict[str, Any]:
    """简报请求 options：租池 Client 后按请求覆盖 model。

    禁止把与池不同的模型传给 ``create_agent(model=…)``（会 ephemeral）。
    思考开关由 LiteLLM 别名钉死，业务 options 不传供应商协议字段。
    """
    opts: dict[str, Any] = {}
    briefing_model = str(getattr(settings, "agent_briefing_model", "") or "").strip()
    if briefing_model:
        opts["model"] = briefing_model
    if not _omit_sampling(str(getattr(settings, "agent_model", "") or "")):
        opts["temperature"] = float(temperature)
    return opts


async def _chat(messages: list[dict[str, str]]) -> str:
    """调用简报模型（复用进程级 AsyncOpenAI 连接池）。调用方必须已在 running loop 上。

    禁止：另开 loop、线程里同步等待 HTTP。必须直接 await 本函数。
    """
    from app.core.agent_runtime import run_openai_chat
    from app.core.openai_client import format_llm_http_fail_line, llm_http_role

    settings = _settings()
    if not (settings.agent_api_key or "").strip():
        raise RuntimeError("缺少 AGENT_API_KEY")

    temp = float(getattr(settings, "llm_temperature_briefing", 0.5))
    opts = _briefing_chat_options(temperature=temp, settings=settings)
    model = str(opts.get("model") or getattr(settings, "agent_model", "") or "qwen-chat").strip()
    try:
        with llm_http_role("briefing"):
            return await run_openai_chat(
                messages=messages,
                model=model,
                temperature=opts.get("temperature"),
            )
    except Exception as exc:
        print(
            format_llm_http_fail_line(
                status=getattr(exc, "status_code", None),
                role="briefing",
                exc_type=type(exc).__name__,
                detail=str(exc).replace("\n", " ")[:180],
            ),
            flush=True,
        )
        raise


async def select_columns(
    question: str,
    rows: list[dict[str, Any]],
    *,
    sample_n: int = SAMPLE_ROWS,
    briefing: dict[str, str] | None = None,
    col_descs: dict[str, str] | None = None,
    sql: str = "",
) -> dict[str, Any]:
    """表头 + 少样例 → 选出列与排序规则。返回 {columns, order_by, reason}。"""
    headers = result_headers(rows)
    preview = sample_preview(rows, sample_n)
    descs = col_descs if col_descs is not None else load_column_descriptions(headers)
    desc_hint = format_column_descriptions_hint(headers, descs)
    upstream_sorted = has_top_level_order_by(sql)
    sql_order_hint = (
        "【上游 SQL 排序状态】\n上游 SQL 已包含顶层 ORDER BY，请输出 \"order_by\": [] 保持上游 SQL 行序。\n\n"
        if upstream_sorted
        else ""
    )
    user = (
        f"【用户问题】\n{question}\n\n"
        f"{sql_order_hint}"
        f"【表头】\n{json.dumps(headers, ensure_ascii=False)}\n\n"
        f"{desc_hint}"
        f"【样例行（最多 {sample_n} 行）】\n"
        f"{json.dumps(preview, ensure_ascii=False, default=str)}\n"
    )
    text = await _call_chat(
        [
            *_context_messages(briefing, include_skills=False),
            {"role": "system", "content": RB_S2_SELECT.strip()},
            {"role": "user", "content": user},
        ]
    )
    obj = _extract_json_object(text)
    cols_raw = obj.get("columns") or []
    if not isinstance(cols_raw, list):
        raise ValueError("columns 必须是数组")
    header_set = set(headers)
    columns: list[str] = []
    seen: set[str] = set()
    for c in cols_raw:
        name = str(c)
        if name not in header_set or name in seen:
            continue
        seen.add(name)
        columns.append(name)
        if len(columns) >= SELECT_MAX_COLS:
            break
    if not columns:
        columns = headers[: min(SELECT_MAX_COLS, len(headers))]
    order_raw = obj.get("order_by") or obj.get("sort") or []
    if not isinstance(order_raw, list) or upstream_sorted:
        order_raw = []
    order_by = [
        {
            "column": str(it.get("column") or it.get("col") or ""),
            "direction": str(it.get("direction") or it.get("dir") or "asc").lower(),
        }
        for it in order_raw
        if isinstance(it, dict)
    ]
    order_by = [o for o in order_by if o["column"] in header_set]
    return {
        "columns": columns,
        "order_by": order_by,
        "reason": str(obj.get("reason") or ""),
        "raw": text,
    }


async def write_briefing(
    question: str,
    narrow_rows: list[dict[str, Any]],
    *,
    column_reason: str = "",
    order_by: list[dict[str, str]] | None = None,
    briefing: dict[str, str] | None = None,
    truncated: bool = False,
    col_descs: dict[str, str] | None = None,
    empty: bool = False,
    headers: list[str] | None = None,
    sql: str = "",
) -> str:
    """窄表 → 一两句结论。数字与标签必须来自窄表，禁止编造、禁止抄表。

    empty=True 只给 0 行成功查询：注入【0 行怎么回答】，不渲表、不说缺字段。
    """
    if empty:
        hdrs = [str(c).strip() for c in (headers or []) if str(c).strip()]
        user = (
            f"【用户问题】\n{question}\n\n"
            f"【执行成功的 SQL】\n{(sql or '').strip() or '（无）'}\n\n"
            f"【表头】\n{', '.join(hdrs) or '（无）'}\n\n"
            "【窄结果表】\n[]\n行数：0\n"
        )
        return await _call_chat(
            [
                *_context_messages(briefing, include_skills=True),
                {"role": "system", "content": RB_S2_BRIEF.strip()},
                {"role": "system", "content": RB_EMPTY_ROWS.strip()},
                {"role": "user", "content": user},
            ]
        )
    narrow_headers = result_headers(narrow_rows)
    descs = col_descs if col_descs is not None else load_column_descriptions(narrow_headers)
    desc_hint = format_column_descriptions_hint(narrow_headers, descs)
    totals_hint = format_additive_totals_hint(narrow_rows, truncated=truncated)
    shown = narrow_rows
    sample_note = ""
    if not truncated and len(narrow_rows) > RESULT_ROW_SAMPLE:
        shown = narrow_rows[:RESULT_ROW_SAMPLE]
        sample_note = (
            f"（全量共 {len(narrow_rows)} 行已由上方【程序预计算汇总】完成精确合计与维度分布统计；"
            f"下方窄结果表仅附前 {RESULT_ROW_SAMPLE} 行明细供行文举例，"
            f"切勿自行按此 {RESULT_ROW_SAMPLE} 行重数总数或分布）\n"
        )
    user = (
        f"【用户问题】\n{question}\n\n"
        f"【选列与排序说明】\n{column_reason or '（无）'}\n"
        f"【排序规则】\n{json.dumps(order_by or [], ensure_ascii=False)}\n\n"
        f"{desc_hint}"
        f"{totals_hint}"
        f"{sample_note}"
        f"【窄结果表】\n{json.dumps(_ratio_display_rows(shown), ensure_ascii=False, default=str)}\n"
    )
    return await _call_chat(
        [
            *_context_messages(briefing, include_skills=True),
            {"role": "system", "content": RB_S2_BRIEF.strip()},
            {"role": "user", "content": user},
        ]
    )


def _print_briefing_pool_snapshot() -> None:
    """超时前能对照：本地 httpx 连接池状态。"""
    from app.core import openai_client as oc

    existing = oc._async_client
    retries = int(getattr(existing, "max_retries", 2)) if existing is not None else 2
    print(oc.http_pool_snapshot(max_retries=retries), flush=True)


async def _run_briefing_pipeline_body(
    question: str,
    wide_rows: list[dict[str, Any]],
    *,
    workflow_id: str = "",
    dataset_url: str = "",
    sample_n: int,
    row_cap: int | None,
    briefing: dict[str, str] | None,
    truncated: bool = False,
    sql: str = "",
) -> dict[str, Any]:
    _print_briefing_pool_snapshot()
    headers = result_headers(wide_rows)
    col_descs = load_column_descriptions(
        headers,
        workflow_id=workflow_id,
        dataset_url=dataset_url,
    )
    skip_select = should_skip_select_columns(wide_rows)
    select_ms = 0.0
    llm_calls = 0
    if skip_select:
        selection = {
            "columns": headers,
            "order_by": [],
            "reason": "skip_select: already_narrow",
        }
    else:
        t_sel = time.perf_counter()
        selection = await select_columns(
            question,
            wide_rows,
            sample_n=sample_n,
            briefing=briefing,
            col_descs=col_descs,
            sql=sql,
        )
        select_ms = round((time.perf_counter() - t_sel) * 1000, 1)
        llm_calls += 1
    narrow = project_rows(
        wide_rows,
        selection["columns"],
        row_cap=row_cap,
        order_by=selection.get("order_by"),
    )
    t_write = time.perf_counter()
    raw_brief = await write_briefing(
        question,
        narrow,
        column_reason=selection.get("reason") or "",
        order_by=selection.get("order_by"),
        briefing=briefing,
        truncated=truncated,
        col_descs=col_descs,
    )
    write_ms = round((time.perf_counter() - t_write) * 1000, 1)
    llm_calls += 1
    text = _compose_briefing(raw_brief, selection["columns"], narrow)
    print(
        f"[Briefing] skip_select={skip_select} llm_calls={llm_calls} "
        f"select_ms={select_ms} write_ms={write_ms} "
        f"rows={len(wide_rows)} cols={len(headers)} s3=off "
        f"model={getattr(_settings(), 'agent_briefing_model', '')} "
        f"temp={getattr(_settings(), 'llm_temperature_briefing', '')} think=off"
    )
    return {
        "ok": True,
        "stage": "briefing",
        "headers": headers,
        "columns": selection["columns"],
        "order_by": selection.get("order_by") or [],
        "column_reason": selection.get("reason") or "",
        "wide_row_count": len(wide_rows),
        "narrow_row_count": len(narrow),
        "narrow_rows": narrow,
        "additive_totals": summarize_additive_totals(narrow, truncated=truncated),
        "briefing": text,
        "briefing_ctx_keys": ["RB-S1", "RB-Skills"],
        "skip_select": skip_select,
        "llm_calls": llm_calls,
        "select_ms": select_ms,
        "write_ms": write_ms,
    }


async def run_briefing_pipeline(
    question: str,
    wide_rows: list[dict[str, Any]],
    *,
    workflow_id: str,
    dataset_url: str,
    sample_n: int = SAMPLE_ROWS,
    row_cap: int | None = NARROW_ROW_CAP,
    briefing: dict[str, str] | None = None,
    truncated: bool = False,
    sql: str = "",
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """完整链路：必要时选列 → 投影 → 简报。wide_rows 已在手里，不查库、不灌 S3。

    含 LLM 的路径必须在 **uvicorn 当前 event loop** 上 await；
    ``briefing_timeout_seconds``（默认 20s）用 ``asyncio.wait_for`` cancel Task。
    禁止为超时另开 loop / 线程去跑 ``_chat``。
    0 行是执行成功：仍走写简报，不选列、不画空表。columns 只放进提示。
    """
    if not question.strip():
        raise ValueError("question 为空")
    if not wide_rows:
        cols = [str(c) for c in (columns or []) if str(c).strip()]

        async def _empty_brief() -> dict[str, Any]:
            t_write = time.perf_counter()
            raw = await write_briefing(
                question,
                [],
                empty=True,
                headers=cols,
                sql=sql,
                briefing=briefing,
            )
            write_ms = round((time.perf_counter() - t_write) * 1000, 1)
            text = _strip_markdown_tables(raw or "").strip()
            return {
                "ok": True,
                "stage": "briefing",
                "headers": cols,
                "columns": cols,
                "order_by": [],
                "column_reason": "empty_rows",
                "wide_row_count": 0,
                "narrow_row_count": 0,
                "narrow_rows": [],
                "briefing": text,
                "briefing_ctx_keys": ["RB-S1", "RB-Skills", "RB-EMPTY"],
                "skip_select": True,
                "llm_calls": 1,
                "select_ms": 0.0,
                "write_ms": write_ms,
            }

        return await run_with_timeout(
            _empty_brief(),
            timeout=briefing_timeout_seconds(),
            label="简报生成",
        )

    return await run_with_timeout(
        _run_briefing_pipeline_body(
            question,
            wide_rows,
            workflow_id=workflow_id,
            dataset_url=dataset_url,
            sample_n=sample_n,
            row_cap=row_cap,
            briefing=briefing,
            truncated=truncated,
            sql=sql,
        ),
        timeout=briefing_timeout_seconds(),
    )


# ── CLI / self-test ────────────────────────────────────────────────────────


def _demo_wide_rows() -> list[dict[str, Any]]:
    """模拟宽结果（含无关列），供 --self-test 与无文件演示。"""
    return [
        {
            "person_id": "REP-001",
            "rep_name": "李海涛",
            "iso_week": "2026-W30",
            "sales_qty_7d": 2100.5,
            "stockout_count": 12,
            "complaint_count": 3,
            "improve_verdict": "销量与供给均改善",
            "sales_vs_w28_label": "相对W28上升",
            "store_type": "traditional",
            "channel": "traditional_trade",
            "address": "深圳市宝安区新安街道某某路1号",
            "lat": 22.55,
            "lng": 113.88,
        },
        {
            "person_id": "REP-001",
            "rep_name": "李海涛",
            "iso_week": "2026-W29",
            "sales_qty_7d": 1980.0,
            "stockout_count": 15,
            "complaint_count": 4,
            "improve_verdict": "销量改善、供给健康未改善",
            "sales_vs_w28_label": "相对W28上升",
            "store_type": "convenience",
            "channel": "modern_trade",
            "address": "深圳市宝安区新安街道某某路2号",
            "lat": 22.56,
            "lng": 113.89,
        },
        {
            "person_id": "REP-001",
            "rep_name": "李海涛",
            "iso_week": "2026-W28",
            "sales_qty_7d": 1850.2,
            "stockout_count": 18,
            "complaint_count": 5,
            "improve_verdict": "销量与供给均未明显改善",
            "sales_vs_w28_label": "基期",
            "store_type": "supermarket",
            "channel": "modern_trade",
            "address": "深圳市宝安区新安街道某某路3号",
            "lat": 22.57,
            "lng": 113.90,
        },
    ]


def _self_test(*, dataset_url: str) -> None:
    rows = _demo_wide_rows()
    headers = result_headers(rows)
    assert "improve_verdict" in headers and "address" in headers
    projected = project_rows(
        rows,
        ["rep_name", "iso_week", "improve_verdict", "sales_qty_7d", "no_such"],
        row_cap=2,
    )
    assert len(projected) == 2
    assert set(projected[0].keys()) == {
        "rep_name",
        "iso_week",
        "improve_verdict",
        "sales_qty_7d",
    }
    assert "address" not in projected[0]
    # 排序后再截断：按 sales desc 应先拿到高销量行
    ranked = project_rows(
        rows,
        ["rep_name", "sales_qty_7d"],
        row_cap=1,
        order_by=[{"column": "sales_qty_7d", "direction": "desc"}],
    )
    assert ranked[0]["sales_qty_7d"] == 2100.5
    ordered = project_rows(rows, ["sales_qty_7d", "rep_name"], row_cap=1)
    assert list(ordered[0].keys()) == ["sales_qty_7d", "rep_name"]
    assert "结果简报" in RB_S1_IDENTITY and "不写 SQL" in RB_S1_IDENTITY
    assert "RB-Skills" in RB_SKILLS
    assert should_skip_select_columns([{"a": 1, "b": 2}]) is True
    assert should_skip_select_columns([{f"c{i}": i for i in range(6)}]) is True
    assert should_skip_select_columns([{f"c{i}": i for i in range(7)}]) is False
    assert should_skip_select_columns(rows) is False
    blob = json.dumps(_context_messages({"S3": "CREATE TABLE person (id INT)"}))
    assert "CREATE TABLE" not in blob
    print("✅ self-test（投影/表头/跳过选列/无S3）通过")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="结果简报 Agent：选列→投影→简报（不查库）")
    p.add_argument("--self-test", action="store_true", help="仅测投影逻辑与 S1/S3 加载，不调 LLM")
    p.add_argument("--question", default="李海涛最近的业绩怎么样了？")
    p.add_argument(
        "--rows-json",
        type=Path,
        help="宽结果 JSON 文件（list[dict]）；省略则用内置演示宽表",
    )
    p.add_argument(
        "--db",
        type=Path,
        required=True,
        help="DuckDB 数据文件路径（读取 briefing_sections S3；无默认库）",
    )
    p.add_argument("--no-briefing-ctx", action="store_true", help="不注入数据集 S3（仅调试）")
    p.add_argument("--sample-n", type=int, default=SAMPLE_ROWS)
    p.add_argument(
        "--row-cap",
        type=int,
        default=None,
        help="可选：投影后再截行；默认不截（保留排序后全部行）",
    )
    p.add_argument("--demo-llm", action="store_true", help="用内置宽表跑完整 LLM 链路")
    args = p.parse_args(argv)

    from app.services.linear_analysis.duckdb_session_cache import path_to_dataset_url

    _url = path_to_dataset_url(args.db)
    if args.self_test:
        _self_test(dataset_url=_url)
        return 0

    if args.rows_json:
        data = json.loads(args.rows_json.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise SystemExit("rows-json 须为 list[dict]")
        wide = data
    elif args.demo_llm:
        wide = _demo_wide_rows()
    else:
        print("请指定 --rows-json、--demo-llm 或 --self-test", file=sys.stderr)
        return 2

    briefing: dict[str, str] | None
    if args.no_briefing_ctx:
        briefing = {}
    else:
        briefing = {"S3": load_dataset_s3(workflow_id="cli-brief", dataset_url=_url)}
    ctx_note = "RB-S1 + 无S3" if not briefing.get("S3") else f"RB-S1 + S3={len(briefing['S3'])}c"
    print(f"模型: {_settings().agent_model}  宽行数: {len(wide)}  表头: {result_headers(wide)}  上下文: {ctx_note}")
    # CLI 入口无 running loop，才用 asyncio.run。生产 generate_brief_tool 禁止照抄。
    result = asyncio.run(
        run_briefing_pipeline(
            args.question,
            wide,
            sample_n=args.sample_n,
            row_cap=args.row_cap,
            briefing=briefing,
            workflow_id="cli-brief",
            dataset_url=_url,
        )
    )
    print("── 选列 / 排序 ──")
    print(json.dumps(
        {
            "columns": result.get("columns"),
            "order_by": result.get("order_by"),
            "reason": result.get("column_reason"),
        },
        ensure_ascii=False,
        indent=2,
    ))
    print("── 窄表 ──")
    print(json.dumps(result.get("narrow_rows"), ensure_ascii=False, indent=2, default=str))
    print("── 简报 ──")
    print(result.get("briefing") or "")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
