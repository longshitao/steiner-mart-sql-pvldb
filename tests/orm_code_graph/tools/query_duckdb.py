#!/usr/bin/env python3
"""Experimental query_duckdb pipeline — copied from production engine, isolated for orm refactor.

Source of truth for production remains ``app.services.linear_analysis.engine.run_duckdb_query``.
This module:

* takes explicit ``db_path`` / ``dataset_url`` / ``workflow_id`` (does not mutate engine globals);
* adds §1.5 feedback for **missing table** → suggest ``get_full_schema_ddl``.
* Missing-column auto inventory was removed: Binder error (+ Candidate bindings) is enough;
  known-table column DDL stays on ``get_table_schema``.

§12: sqlglot / M1–M3 / M4 are shelved; oversized results use the same regex dual-path
hints as production (no AST).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from app.services.linear_analysis.duckdb_session_cache import (
    get_duckdb,
    path_to_dataset_url,
)

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = _ROOT / "tests/orm_code_graph/inventory_weekly.duckdb"
DEFAULT_WORKFLOW_ID = "orm_query_duckdb"

RESULT_ROW_GATE = 100
PROBE_LIMIT = RESULT_ROW_GATE + 1

TOOL_NAME = "query_duckdb_tool"
TOOL_DESCRIPTION = (
    "对本地只读 DuckDB 执行分析 SQL。"
    "可选参数 requested_rows：仅当用户问句明确写出要返回的门店家数或结果行数时填写该整数；"
    "天数、金额、名次、以及技能里的 LIMIT 20 都不要填。"
    "省略或填写不超过 100 时，结果超过 100 行且已 ORDER BY 则截断前 100 行；"
    "填写超过 100 时按该数放行，上限 500，超过 500 按 500 截断。"
    "引擎先 EXPLAIN；未按序排序或带 QUALIFY 仍超过闸门时，要求二次聚合/QUALIFY Top-N 后重查；"
    "未填写 requested_rows 时禁止用裸 LIMIT≥100 冒充分析。"
    "合格结果的宽表不灌入对话，仅由引擎缓存；"
    "须再调用 generate_brief_tool 生成简报。"
    "错误与过大提示仍通过用户消息回灌。"
)

# Session-local streak (per process; harness may reset via reset_too_large_streak).
_too_large_streak = 0

def reset_too_large_streak() -> None:
    global _too_large_streak
    _too_large_streak = 0


def resolve_dataset_url(
    db_path: Path | str | None = None,
    dataset_url: str | None = None,
) -> str:
    if dataset_url and str(dataset_url).strip():
        return str(dataset_url).strip()
    path = Path(db_path) if db_path else DEFAULT_DB
    if not path.is_file():
        raise FileNotFoundError(f"orm duckdb missing: {path}")
    return path_to_dataset_url(path)


def analyze_sql_row_shape(sql: str) -> dict[str, Any]:
    """轻量 SQL 形态标签（正则启发式，不做完整解析）。"""
    s = sql or ""
    has_qualify = bool(re.search(r"(?is)\bQUALIFY\b", s))
    has_order_by = bool(re.search(r"(?is)\bORDER\s+BY\b", s))
    has_group_by = bool(re.search(r"(?is)\bGROUP\s+BY\b", s))
    limit_vals = [int(m.group(1)) for m in re.finditer(r"(?is)\bLIMIT\s+(\d+)\b", s)]
    limit_n = limit_vals[-1] if limit_vals else None
    bare_limit_skirt = (
        limit_n is not None and not has_qualify and limit_n >= RESULT_ROW_GATE
    )
    can_ordered_truncate = bool(
        has_order_by and not has_qualify and not bare_limit_skirt
    )
    return {
        "has_qualify": has_qualify,
        "has_order_by": has_order_by,
        "has_group_by": has_group_by,
        "limit_n": limit_n,
        "bare_limit_skirt": bare_limit_skirt,
        "can_ordered_truncate": can_ordered_truncate,
    }


_REQUESTED_ROWS_CAP = 500
_TRAILING_LIMIT_RE = re.compile(r"(?is)\blimit\s+(\d+)\s*;?\s*$")


def resolve_row_gate(requested_rows: Any) -> int:
    """问句点名的行数只抬高闸门。省略、非整、≤100 仍是 100；超过 500 收到 500。"""
    n = _coerce_requested_rows(requested_rows)
    if n is None or n <= RESULT_ROW_GATE:
        return RESULT_ROW_GATE
    return min(n, _REQUESTED_ROWS_CAP)


def _coerce_requested_rows(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if raw.is_integer() else None
    if isinstance(raw, str):
        text = raw.strip()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        return None
    return None


def strip_trailing_row_limit(sql: str, *, min_n: int = RESULT_ROW_GATE) -> str:
    """去掉语句末尾的 LIMIT M（M≥min_n，允许末尾分号）。子查询里的 LIMIT 不动。"""
    match = _TRAILING_LIMIT_RE.search(sql or "")
    if match is None or int(match.group(1)) < min_n:
        return sql
    return (sql or "")[: match.start()].rstrip()


def sql_for_row_probe(sql: str, gate: int) -> str:
    """闸门高于 100 且已 ORDER BY、无 QUALIFY 时，剥掉末尾裸 LIMIT，改由外层探测。"""
    if gate <= RESULT_ROW_GATE:
        return sql
    shape = analyze_sql_row_shape(sql)
    if not shape.get("has_order_by") or shape.get("has_qualify"):
        return sql
    return strip_trailing_row_limit(sql)


def _shape_hint_lines(shape: dict[str, Any], *, gate: int = RESULT_ROW_GATE) -> list[str]:
    lines: list[str] = [
        "【改写原则】保留用户意图中的分析维度与对比粒度（问品类/产品/门店就不要丢掉这些维），"
        "禁止为降行数删掉意图维度或改查无关汇总表/换主体。",
        "正确收窄 = 在原意图维度上聚合后，按差距或销量等排序键取有业务含义的 Top-N；"
        "错误收窄 = 过度上卷到与用户问题无关的更粗粒度，导致无法回答原问题。",
    ]
    if shape.get("bare_limit_skirt"):
        lines.append(
            "【形态诊断】检测到无 QUALIFY 的 `LIMIT "
            f"{shape.get('limit_n')}`（≥{gate}）。"
            "这是抽样冒充分析，引擎拒收。请去掉此类 LIMIT，改为："
            "`QUALIFY ROW_NUMBER() OVER (PARTITION BY <分组> ORDER BY <指标> DESC) <= N`"
            f"（N≤{gate}）。"
        )
    elif shape.get("has_qualify"):
        lines.append(
            "【形态诊断】已有 QUALIFY 但仍超过闸门：请把窗口 Top-N 的 N 降到 "
            f"≤{gate}，"
            "或先加一层 GROUP BY 再 QUALIFY；不要改用裸 LIMIT。"
        )
    elif shape.get("has_group_by") and not shape.get("has_order_by"):
        lines.append(
            "【形态诊断】已有 GROUP BY 但缺少 ORDER BY/QUALIFY 截断。"
            "请在聚合结果上按差距/销量等 `ORDER BY … DESC`，再用 "
            "`QUALIFY ROW_NUMBER() OVER (PARTITION BY … ORDER BY … DESC) <= N` 只留最大的若干行"
            "（二人差距：先算 ABS/差值再按差值 Top-N；贡献门店：按 SKU PARTITION 后取门店 Top-N）。"
        )
    elif not shape.get("has_order_by") and not shape.get("has_qualify"):
        lines.append(
            "【形态诊断】未见 ORDER BY / QUALIFY。请先按意图 GROUP BY，"
            "再算差或排序键，最后 QUALIFY/Top-N；不要无序堆明细，也不要用裸 LIMIT。"
        )
    else:
        lines.append(
            "【形态诊断】请继续在同一意图上用 GROUP BY + 排序键 + QUALIFY Top-N 收行；"
            "禁止裸 LIMIT 抽样。"
        )
    lines.append("【Skill D】引擎不会静默改写你的 SQL；改写须由你显式提交。")
    lines.append(
        "【S4 示例 7】过大≠查库失败：对照「❌全明细 → ✅二次聚合 / QUALIFY Top-N（示例 3/4）」后重查。"
    )
    lines.append(
        "【S2】改写须符合上文 S2 写法要求（QUALIFY Top-N、保留意图粒度；禁止裸 LIMIT）。"
    )
    return lines


def _too_large_user_payload(
    sql_n: str,
    streak: int,
    shape: dict[str, Any] | None = None,
    *,
    gate: int = RESULT_ROW_GATE,
) -> str:
    shape = shape or analyze_sql_row_shape(sql_n)
    base = (
        "【DuckDB 结果集过大 · 请二次聚合后再查询】\n"
        f"你提交的 SQL 执行后返回超过 {gate} 行。"
        "这是行数闸门拦截（tool 已短 ack），宽表明细未入对话，不是数据库故障。\n"
        "把明细大结果塞进上下文会浪费大量 token，且无法有效分析。\n\n"
        "请不要基于被拒/截断明细下结论。请按 S4 示例 7 改写 SQL 后再调用 query_duckdb_tool：\n"
        "- 意图看总量 → GROUP BY 业代/品类等二次聚合；\n"
        "- 意图要每组极值/差距 → 保留维度 + QUALIFY Top-N（见示例 3/4）；禁止裸 LIMIT。\n\n"
        + "\n".join(_shape_hint_lines(shape, gate=gate))
        + f"\n\n原 SQL:\n{sql_n}\n\n"
        f"目标：使结果集 ≤{gate} 行后再用于写简报。"
    )
    if streak >= 2:
        base += (
            "\n\n【再次过大】这是连续第 "
            f"{streak} 次结果集过大。请在**原 SQL / 同一用户意图**上继续收窄行数，不要换题：\n"
            "- 保留原有过滤条件（业代归属、周次、品类/SKU 等），不得无故丢掉或改成其他主体；\n"
            "- 优先：聚合后再按分组取有业务含义的 Top-N"
            "（如每个 SKU 只保留销量最高的若干门店：`QUALIFY ROW_NUMBER() OVER (PARTITION BY … ORDER BY … DESC) <= N`）；\n"
            "- 禁止为降行数改查无关汇总表、更换分析主体或改写用户问题。"
        )
    return base


def _limit_skirt_user_payload(
    sql_n: str,
    shape: dict[str, Any],
    row_count: int,
    *,
    gate: int = RESULT_ROW_GATE,
) -> str:
    return (
        "【DuckDB 结果被拒 · 裸 LIMIT 抽样】\n"
        f"检测到 SQL 使用 `LIMIT {shape.get('limit_n')}` 且无 QUALIFY，"
        f"返回行数={row_count} 已顶满该 LIMIT（≥{gate}）。"
        "这属于用 LIMIT 抽样冒充全量/Top-N 分析，引擎不接受为合格结果"
        "（对照 S4 示例 7 / 示例 3·4 的 QUALIFY 写法）。\n\n"
        + "\n".join(_shape_hint_lines(shape, gate=gate))
        + f"\n\n原 SQL:\n{sql_n}\n\n"
        "请去掉裸 LIMIT，改为按分析分组的 QUALIFY Top-N 后重查。"
    )


def _serialize_result_rows(cols: list[str], rows: list[Any]) -> list[dict[str, Any]]:
    def _ser(o: Any) -> Any:
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return o

    as_dicts = [dict(zip(cols, r)) for r in rows]
    return [{k: _ser(v) for k, v in row.items()} for row in as_dicts]


def extract_duckdb_core_error(exc: BaseException) -> tuple[str, str]:
    """提取纯净 DuckDB 核心错误，去掉 Python Traceback。"""
    parts: list[str] = []
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(str(cur))
        cur = cur.__cause__ or cur.__context__  # type: ignore[assignment]
    raw = "\n".join(parts)

    lines = raw.splitlines()
    cleaned: list[str] = []
    skipping = False
    for line in lines:
        if line.startswith("Traceback (most recent call last):"):
            skipping = True
            continue
        if skipping:
            if line.startswith("  File ") or line.startswith("    ") or line.strip() == "^":
                continue
            skipping = False
        if line.startswith('  File "'):
            continue
        cleaned.append(line)
    text = "\n".join(cleaned).strip() or raw.strip()

    pat = re.compile(
        r"(?P<type>"
        r"(?:Binder|Catalog|Parser|Invalid Input|Conversion|Out of Range|Internal|IO|"
        r"Permission|Serialization|Constraint|Transaction)\s+Error|"
        r"(?:Conversion|Out of Range)\s+Exception"
        r"):\s*(?P<msg>.*)",
        re.M,
    )
    m = pat.search(text)
    if m:
        et = m.group("type").strip()
        msg = m.group("msg").strip()
        return et, f"{et}: {msg}"[:2000]

    wide = re.search(r"^([A-Za-z ]+(?:Error|Exception)):\s*(.*)$", text, re.M)
    if wide:
        et = wide.group(1).strip()
        return et, f"{et}: {wide.group(2).strip()}"[:2000]

    return "DuckDB Error", text[:2000]


def normalize_sql(sql: str) -> str:
    s = (sql or "").strip().rstrip(";")
    if re.match(r"(?is)^\s*explain\s+", s):
        s = re.sub(r"(?is)^\s*explain\s+", "", s).strip()
    return s


def _shape_summary_line(shape: dict[str, Any]) -> str:
    lim = shape.get("limit_n")
    lim_s = str(lim) if lim is not None else "无"
    return (
        f"ORDER BY={'有' if shape.get('has_order_by') else '无'}；"
        f"GROUP BY={'有' if shape.get('has_group_by') else '无'}；"
        f"QUALIFY={'有' if shape.get('has_qualify') else '无'}；"
        f"LIMIT={lim_s}"
    )


def duckdb_tool_result_feedback(
    *,
    sql: str,
    row_count: int,
    columns: list[str],
    truncated: bool = False,
    probed_rows: int | None = None,
    empty_streak: int = 0,
) -> str:
    """写入 tool 结果正文的形态反馈（不灌宽表）。

    empty_streak：会话内连续空结果次数（由 harness 维护）。
    - 1：0 行已缓存，请调用 generate_brief_tool，不要自己向用户叙述
    - ≥2：停止改写 SQL，仍调用 generate_brief_tool 写简报
    """
    shape = analyze_sql_row_shape(sql)
    lines = [
        "【query_duckdb_tool 查询反馈】",
        "- 状态：执行成功",
    ]
    if row_count == 0:
        lines.append("- 行数：0（结果集为空）")
        if empty_streak >= 2:
            lines.append(f"- 连续空结果：第 {empty_streak} 次")
    else:
        row_note = f"- 行数：{row_count}"
        if truncated:
            row_note += (
                f"（已按排序截断至 {row_count}；探测至少 {probed_rows or row_count} 行，非全量）"
            )
        lines.append(row_note)
    if columns:
        col_preview = ", ".join(columns[:24])
        if len(columns) > 24:
            col_preview += f" …共{len(columns)}列"
        lines.append(f"- 列：{col_preview}")
    else:
        lines.append("- 列：（无）")
    lines.append(f"- SQL 形态：{_shape_summary_line(shape)}")
    lines.append("- 宽表明细未入对话，已由引擎缓存。")
    if row_count == 0:
        if empty_streak >= 2:
            lines.append(
                "- 说明：连续空结果。"
                "请结束本轮查库，不要再改写 SQL。"
                "调用 generate_brief_tool 按问句写简报。"
            )
        else:
            lines.append(
                "- 说明：0 行是执行成功，结果已缓存。"
                "请调用 generate_brief_tool 写简报。"
                "不要自己向用户叙述查询结果。"
            )
    elif truncated:
        lines.append(
            f"- 说明：结果已截断（引擎单次最多保留前 {row_count} 行），若出简报须声明未全量。"
            f"若用户已指定家数/行数或要求全量明细且当前 ORDER BY 合理，最多即截断前 {row_count} 行，可直接基于当前缓存出简报（注意再查库会覆盖缓存）；"
            "若大结果集下 ORDER BY 不够合理或需进一步收窄，亦可改写为更小 Top-N 再查。"
        )
    return "\n".join(lines)


def _looks_like_missing_table(err: str) -> bool:
    e = (err or "").lower()
    keys = (
        "does not exist",
        "table with name",
        "catalog error",
        "表不存在",
        "no such table",
        "not found in schema",
    )
    if not any(k in e for k in keys):
        return False
    # Prefer table-missing over bare column-missing
    if "column" in e and "table" not in e and "catalog" not in e:
        return False
    return "table" in e or "catalog error" in e or "view" in e or "表不存在" in e


def enrich_failure_feedback(
    *,
    err_type: str,
    err_text: str,
    base_user: str,
) -> str:
    """§1.5.2: missing table → suggest get_full_schema_ddl. Missing column: Binder only."""
    blob = f"{err_type}\n{err_text}"
    if not _looks_like_missing_table(blob):
        return base_user
    if "get_full_schema_ddl" in base_user:
        return base_user
    hint = (
        "【表目录】见 system 瘦地图；若仍无法对齐，"
        "请调用 get_full_schema_ddl（将返回完整 S3）后再改写 SQL。"
    )
    return base_user.rstrip() + "\n\n" + hint


def run_query_duckdb(
    sql: str,
    *,
    db_path: Path | str | None = None,
    dataset_url: str | None = None,
    workflow_id: str | None = None,
    requested_rows: Any = None,
) -> tuple[dict[str, Any], str | None, list[dict[str, Any]] | None]:
    """Execute query_duckdb pipeline (experimental copy of production).

    Returns:
        (tool_ack_dict, env_user_payload_or_None, result_rows_or_None)
    """
    global _too_large_streak

    sql_n = normalize_sql(sql)
    gate = resolve_row_gate(requested_rows)
    sql_exec = sql_for_row_probe(sql_n, gate)
    t_all = time.perf_counter()
    explain_ms = 0.0
    execute_ms = 0.0
    url = resolve_dataset_url(db_path=db_path, dataset_url=dataset_url)
    wid = (workflow_id or DEFAULT_WORKFLOW_ID).strip() or DEFAULT_WORKFLOW_ID

    def _with_timing(ack: dict[str, Any]) -> dict[str, Any]:
        ack = dict(ack)
        ack["timing"] = {
            "explain_ms": round(explain_ms, 1),
            "execute_ms": round(execute_ms, 1),
            "total_ms": round((time.perf_counter() - t_all) * 1000, 1),
        }
        ack["dataset_url"] = url
        ack["workflow_id"] = wid
        return ack

    if not sql_n:
        ack = _with_timing(
            {"ok": False, "stage": "validate", "error_type": "Invalid Input Error"}
        )
        user = (
            "【DuckDB 执行校验失败 · 请自我修复】\n"
            "阶段: validate\n错误类型: Invalid Input Error\n"
            "纯净错误: query_duckdb_tool 的参数 sql 为空。必须在 function call 的 arguments 中传入非空 SQL 字符串，"
            "例如 {\"sql\": \"SELECT ...\"}。不要编造数据。\n"
            "请重新调用 query_duckdb_tool。"
        )
        return ack, user, None

    con = get_duckdb(workflow_id=wid, dataset_url=url)
    try:
        try:
            t_ex = time.perf_counter()
            con.execute(f"EXPLAIN {sql_exec}").fetchall()
            explain_ms = (time.perf_counter() - t_ex) * 1000
        except Exception as exc:  # noqa: BLE001
            et, err = extract_duckdb_core_error(exc)
            ack = _with_timing({"ok": False, "stage": "explain", "error_type": et})
            user = (
                "【DuckDB 执行校验失败 · 请自我修复】\n"
                f"上一版 SQL 未通过（阶段: explain）。请根据下列【纯净数据库错误】修正 SQL 后再次调用 query_duckdb_tool，不要编造查询结果。\n\n"
                f"错误类型: {et}\n\n纯净错误:\n{err}\n\n原 SQL:\n{sql_n}\n\n"
                "修复提示:\n- 对照 DDL 检查表名、列名\n- Binder/Catalog：改对象名或 JOIN\n"
                "- Invalid Input / Conversion：检查类型与 CAST\n- 可改用 CTE 拆步"
            )
            user = enrich_failure_feedback(
                err_type=et, err_text=err, base_user=user
            )
            return ack, user, None

        probe_sql = f"SELECT * FROM ({sql_exec}) AS _q LIMIT {gate + 1}"
        try:
            t_ex = time.perf_counter()
            cur = con.execute(probe_sql)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            execute_ms = (time.perf_counter() - t_ex) * 1000
        except Exception as exc:  # noqa: BLE001
            et, err = extract_duckdb_core_error(exc)
            ack = _with_timing({"ok": False, "stage": "execute", "error_type": et})
            user = (
                "【DuckDB 执行校验失败 · 请自我修复】\n"
                f"上一版 SQL 未通过（阶段: execute）。请根据下列【纯净数据库错误】修正 SQL 后再次调用 query_duckdb_tool，不要编造查询结果。\n\n"
                f"错误类型: {et}\n\n纯净错误:\n{err}\n\n原 SQL:\n{sql_n}\n\n"
                "修复提示:\n- 对照 DDL 检查表名、列名\n- 检查类型转换与聚合\n- 可改用 CTE 拆步"
            )
            user = enrich_failure_feedback(
                err_type=et, err_text=err, base_user=user
            )
            return ack, user, None

        shape = analyze_sql_row_shape(sql_exec)
        if len(rows) > gate and shape.get("can_ordered_truncate"):
            _too_large_streak = 0
            kept = rows[:gate]
            payload = _serialize_result_rows(cols, kept)
            ack = _with_timing(
                {
                    "ok": True,
                    "stage": "execute",
                    "row_count": len(payload),
                    "truncated": True,
                    "probed_rows": len(rows),
                    "limit": gate,
                    "hint": "ordered_truncate",
                    "columns": list(cols),
                    "sql_shape": {
                        "has_qualify": shape.get("has_qualify"),
                        "has_order_by": shape.get("has_order_by"),
                        "has_group_by": shape.get("has_group_by"),
                        "limit_n": shape.get("limit_n"),
                    },
                }
            )
            return ack, None, payload

        if len(rows) > RESULT_ROW_GATE and not shape.get("can_ordered_truncate"):
            _too_large_streak += 1
            ack = _with_timing(
                {
                    "ok": False,
                    "stage": "result_too_large",
                    "hint": "aggregate_or_filter",
                    "probed_rows": len(rows),
                    "too_large_streak": _too_large_streak,
                    "sql_shape": {
                        k: shape[k]
                        for k in (
                            "has_qualify",
                            "has_order_by",
                            "has_group_by",
                            "limit_n",
                            "bare_limit_skirt",
                        )
                    },
                }
            )
            user = _too_large_user_payload(
                sql_n, _too_large_streak, shape, gate=RESULT_ROW_GATE
            )
            return ack, user, None

        if (
            shape.get("bare_limit_skirt")
            and shape.get("limit_n") is not None
            and len(rows) >= min(int(shape["limit_n"]), gate)
            and len(rows) == int(shape["limit_n"])
        ):
            _too_large_streak += 1
            ack = _with_timing(
                {
                    "ok": False,
                    "stage": "result_too_large",
                    "hint": "bare_limit_skirt",
                    "probed_rows": len(rows),
                    "too_large_streak": _too_large_streak,
                    "sql_shape": {
                        "bare_limit_skirt": True,
                        "limit_n": shape.get("limit_n"),
                        "has_qualify": False,
                    },
                }
            )
            user = _limit_skirt_user_payload(sql_n, shape, len(rows), gate=gate)
            return ack, user, None

        _too_large_streak = 0
        payload = _serialize_result_rows(cols, rows)
        ack = _with_timing(
            {
                "ok": True,
                "stage": "execute",
                "row_count": len(payload),
                "truncated": False,
                "limit": gate,
                "columns": list(cols),
                "sql_shape": {
                    "has_qualify": shape.get("has_qualify"),
                    "has_order_by": shape.get("has_order_by"),
                    "has_group_by": shape.get("has_group_by"),
                    "limit_n": shape.get("limit_n"),
                },
            }
        )
        return ack, None, payload
    finally:
        pass  # connection owned by get_duckdb cache
