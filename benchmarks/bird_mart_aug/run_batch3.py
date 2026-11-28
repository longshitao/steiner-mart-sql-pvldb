"""Batch 3 runner: CHESS on core 3 BIRD DBs + Spider 2.0-Lite Local SQLite Subset.

Two arms (per `specs/SteinerMart论文发表与实验完备化实施计划.md` §7.2.3):
  - `--arm chess`: Pinned `CHESS` (`CHESS_IR_SS_CG`) on the 3 core BIRD Dev DBs
    (`financial` 106, `formula_1` 174, `european_football_2` 129 = 409 questions).
    `calibrate` runs `financial` `with evidence` (106 runs); `full` runs all 409
    questions x (`original`, `hybrid`) `w/o evidence` (818 runs).
  - `--arm spider2`: Pinned `Spider 2.0-Lite` local SQLite subset (`135` `local*`
    instances across `30` SQLite databases), comparing all 5 calibrated systems
    (`steinermart`, `dail_sql` 0-shot, `din_sql`, `mac_sql`, `chess`) across
    `original` and `hybrid` (`Spider2-HybridMart`) = 1,350 runs, scored via
    Spider 2.0-Lite's official `compare_pandas_table` / `compare_multi_pandas_table`.

Concurrency & Circuit-Breaker Guarantees:
  - Default `--concurrency 32` backed by an explicit `ThreadPoolExecutor` with
    `max_workers = max(64, concurrency * 2)` (`make_thread_pool_size`) so Python's
    `min(32, cpu_count + 4)` default never bottlenecks 32-way concurrency.
  - Default `--question-timeout 60.0` enforced at both the asyncio coroutine layer
    and the worker-thread / HTTP / SQLite VM progress-handler layers; any question
    exceeding 60s is immediately aborted and scored as failed (`ex_match=False`,
    `valid_sql=False`, `sla30_ok=False`, `oneshot_ok=False`).
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import io
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bird_mart_aug.prepare_bird_orm import build_orm_duckdb, orm_duck_path
from benchmarks.bird_mart_aug.real_bird_batch1 import (
    BATCH1_DB_IDS,
    NEGATIVE_NOTE,
    _effective_pk_cols,
    build_steiner_prompt,
    catalog_from_sqlite,
    column_map,
    create_sqls,
    foreign_keys,
    list_user_tables,
    snapshot_sqlite,
)
from benchmarks.bird_mart_aug.run_batch1 import (
    MODEL,
    complete,
    complete_message,
    complete_with_usage,
    enrich_paper_telemetry,
    mentions_metric,
)
from benchmarks.bird_mart_aug.run_batch2 import (
    BATCH1_GATE,
    ModelCallFailed,
    _THREAD,
    _resolve_endpoint,
    _run_din_tracked,
    _run_mac_tracked,
    _save_atomic,
    _thread_model,
    augment_tables,
    execute_sqlite,
    gate_passed,
    prepare_arm,
    prepare_smoke_db,
    score_sqlite,
)
from benchmarks.bird_mart_aug.run_bird_mart_eval import extract_sql
from benchmarks.bird_mart_aug.steiner_tool_loop import run_steiner_question
from benchmarks.external_baselines.chess.adapter import (
    ensure_upstream as ensure_chess,
    run_question_detailed as chess_run_detailed,
    warmup_chess_db_cache,
)
from benchmarks.external_baselines.dail_sql.adapter import (
    N_SAMPLES,
    TEMPERATURE,
    assemble_prompt,
    ensure_upstream as ensure_dail,
)
from benchmarks.external_baselines.din_sql.adapter import (
    answer as din_answer,
    column_descriptions,
    ensure_upstream as ensure_din,
    load_parts,
    schema_with_samples,
)
from benchmarks.external_baselines.mac_sql.adapter import (
    USE_GOLD_SCHEMA,
    ensure_upstream as ensure_mac,
    link_database,
    run_question as mac_run_question,
    run_question_detailed as mac_run_detailed,
    warmup_db_infos as warmup_mac_db_infos,
)

CHESS_DB_IDS: tuple[str, ...] = BATCH1_DB_IDS
SPIDER2_SYSTEMS: tuple[str, ...] = ("steinermart", "dail_sql", "din_sql", "mac_sql", "chess")

DEFAULT_CONCURRENCY = 32
QUESTION_TIMEOUT_S = 60.0
DEFAULT_OUT = ROOT / "benchmarks" / "bird_mart_aug" / "batch3_out"
DEFAULT_SPIDER2_ROOT = Path.home() / "data" / "spider2" / "repo" / "spider2-lite"

FORMAL_CHESS = ROOT / "benchmarks" / "results" / "batch3_chess_3db.json"
FORMAL_SPIDER2 = ROOT / "benchmarks" / "results" / "batch3_spider2_lite.json"
FORMAL_MERGED = ROOT / "benchmarks" / "results" / "batch3_full_external_matrix.json"
SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch3_smoke.json"
REAL_SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch3_real_smoke.json"
TABLE6_TEX = ROOT / "paper" / "tables" / "table6_external_sota.tex"

BATCH1_FORMAL = ROOT / "benchmarks" / "results" / "batch1_deepseek_dail_vs_steinermart.json"
BATCH2_FORMAL = ROOT / "benchmarks" / "results" / "batch2_coverage_and_agents.json"


def make_thread_pool_size(concurrency: int) -> int:
    """Ensure explicit ThreadPoolExecutor capacity never throttles `--concurrency 32`."""
    return max(64, int(concurrency) * 2)


def configure_loop_executor(concurrency: int) -> concurrent.futures.ThreadPoolExecutor:
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=make_thread_pool_size(concurrency),
        thread_name_prefix="batch3-worker",
    )
    asyncio.get_running_loop().set_default_executor(pool)
    return pool


def build_batch3_timeout_record(
    item: dict[str, Any],
    *,
    arm: str,
    timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    """Deterministically score any >60s question as failed (`ex_match=False`)."""
    tag = f"question_timeout_{int(round(timeout_s))}s"
    has_gold = item.get("has_gold", True)
    base: dict[str, Any] = {
        "key": item["key"],
        "arm": arm,
        "stage": item.get("stage", "full"),
        "setting": item["setting"],
        "slice": item.get("slice", "rest"),
        "system": item["system"],
        "qid": item["qid"],
        "db_id": item["db_id"],
        "status": "scored",
        "valid_sql": False,
        "ex_match": False if has_gold else None,
        "trap_hit": False,
        "gate_ok": False if item["system"] == "steinermart" else None,
        "generated_sql": "",
        "error": tag,
        "n_model_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "sql_attempts": 0,
        "sql_versions": 0,
        "sql_rewrites": 0,
    }
    return enrich_paper_telemetry(
        base,
        question_s=timeout_s,
        gold_sql=str(item.get("gold_sql") or ""),
        metric_names=item.get("metric_names") or [],
    )


async def _complete_msg_spider2(
    client: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[Any, str]:
    """Symmetric `max_tokens=4096` wrapper for Spider 2.0-Lite multi-CTE SQLs."""
    from benchmarks.bird_mart_aug.run_batch1 import is_rate_limit, is_transient

    delay = 1.0
    last = ""
    for attempt in range(6):
        try:
            kwargs: dict[str, Any] = {
                "model": MODEL,
                "messages": messages,
                "temperature": TEMPERATURE,
                "max_tokens": 4096,
                "n": N_SAMPLES,
            }
            if tools:
                kwargs["tools"] = tools
            return await client.chat.completions.create(**kwargs), ""
        except Exception as exc:
            last = str(exc)
            if not is_transient(exc) or attempt == 5:
                if is_rate_limit(exc):
                    return None, "rate_limited"
                if is_transient(exc):
                    return None, "transport_error"
                return None, last
            await asyncio.sleep(delay)
            delay *= 2
    return None, "transport_error"


async def _complete_usage_spider2(client: Any, prompt: str) -> tuple[str, str, int, int]:
    resp, err = await _complete_msg_spider2(client, [{"role": "user", "content": prompt}])
    if err or resp is None:
        return "", err, 0, 0
    usage = getattr(resp, "usage", None)
    ptok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    ctok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    return (resp.choices[0].message.content or ""), "", ptok, ctok


def _thread_model_4k(base_url: str, api_key: str, prompt: str) -> str:
    from openai import OpenAI
    from benchmarks.bird_mart_aug.run_batch1 import is_rate_limit, is_transient

    deadline = getattr(_THREAD, "deadline", None)
    if deadline is not None and time.monotonic() >= float(deadline):
        raise TimeoutError("question_timeout_60s")
    slot = getattr(_THREAD, "sync_client", None)
    slot_key = getattr(_THREAD, "sync_client_key", None)
    if slot is None or slot_key != (base_url, api_key):
        slot = OpenAI(base_url=base_url, api_key=api_key, timeout=30.0)
        _THREAD.sync_client = slot
        _THREAD.sync_client_key = (base_url, api_key)
    delay = 1.0
    for attempt in range(6):
        if deadline is not None:
            rem = float(deadline) - time.monotonic()
            if rem <= 0.5:
                raise TimeoutError("question_timeout_60s")
            req_timeout = min(30.0, rem)
        else:
            req_timeout = 30.0
        try:
            resp = slot.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=4096,
                n=N_SAMPLES,
                timeout=req_timeout,
            )
            acc = getattr(_THREAD, "usage_acc", None)
            if isinstance(acc, dict):
                acc["calls"] = int(acc.get("calls", 0)) + 1
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    acc["prompt_tokens"] = int(acc.get("prompt_tokens", 0)) + int(getattr(usage, "prompt_tokens", 0) or 0)
                    acc["completion_tokens"] = int(acc.get("completion_tokens", 0)) + int(getattr(usage, "completion_tokens", 0) or 0)
            return resp.choices[0].message.content or ""
        except TimeoutError:
            raise
        except Exception as exc:
            if deadline is not None and time.monotonic() >= float(deadline):
                raise TimeoutError("question_timeout_60s") from exc
            if not is_transient(exc) or attempt == 5:
                if is_rate_limit(exc):
                    raise ModelCallFailed("rate_limited") from exc
                if is_transient(exc):
                    raise ModelCallFailed("transport_error") from exc
                raise
            time.sleep(delay)
            delay *= 2
    raise ModelCallFailed("transport_error")


def _run_chess_tracked(
    chess_upstream: Path,
    *,
    sqlite_path: Path,
    question: str,
    evidence: str,
    desc_dir: Path | None,
    extra_notes: list[dict[str, str]] | None,
    extra_fks: list[dict[str, str]] | None,
    base_url: str,
    api_key: str,
    timeout_s: float = QUESTION_TIMEOUT_S,
    use_4k: bool = False,
) -> dict[str, Any]:
    _THREAD.usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    _THREAD.deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    caller = _thread_model_4k if use_4k else _thread_model
    try:
        rem_exec = max(3.0, min(15.0, float(_THREAD.deadline) - time.monotonic() - 1.0))
        res = chess_run_detailed(
            chess_upstream,
            sqlite_path=sqlite_path,
            question=question,
            evidence=evidence,
            call_model=lambda prompt: caller(base_url, api_key, prompt),
            desc_dir=desc_dir,
            extra_notes=extra_notes,
            extra_fks=extra_fks,
            exec_timeout_s=rem_exec,
        )
        acc = dict(getattr(_THREAD, "usage_acc", None) or {})
    finally:
        _THREAD.usage_acc = None
        _THREAD.deadline = None
    res["elapsed_s"] = time.monotonic() - t0
    res["n_model_calls"] = int(acc.get("calls", 0) or res.get("calls", 4))
    res["prompt_tokens"] = int(acc.get("prompt_tokens", 0))
    res["completion_tokens"] = int(acc.get("completion_tokens", 0))
    return res


# ==============================================================================
# Official Spider 2.0-Lite DataFrame Comparison & Read-Only SQLite Evaluator
# ==============================================================================


@lru_cache(maxsize=512)
def _load_gold_csv(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def resolve_spider2_gold_paths(instance_id: str, gold_result_dir: Path) -> tuple[list[Path], bool]:
    base_path = gold_result_dir / f"{instance_id}.csv"
    if base_path.is_file():
        return [base_path], True
    pat = re.compile(rf"^{re.escape(instance_id)}(_[a-z])?\.csv$")
    csv_files = sorted(f for f in os.listdir(gold_result_dir) if pat.match(f))
    return [gold_result_dir / f for f in csv_files], False


def compare_spider2_pandas_table(
    pred: pd.DataFrame,
    gold: pd.DataFrame,
    condition_cols: list[int] | int | None = None,
    ignore_order: bool = False,
) -> int:
    """Exact port of `spider2-lite/evaluation_suite/evaluate.py:compare_pandas_table`."""
    tolerance = 1e-2

    def normalize(value: Any) -> Any:
        if pd.isna(value):
            return 0
        return value

    def vectors_match(v1: list[Any], v2: list[Any], tol: float = tolerance, ignore_order_: bool = False) -> bool:
        nv1 = [normalize(x) for x in v1]
        nv2 = [normalize(x) for x in v2]
        if ignore_order_:
            nv1 = sorted(nv1, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
            nv2 = sorted(nv2, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
        if len(nv1) != len(nv2):
            return False
        for a, b in zip(nv1, nv2):
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
                if not math.isclose(float(a), float(b), abs_tol=tol):
                    return False
            elif a != b:
                return False
        return True

    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        gold_cols = gold.iloc[:, list(condition_cols)]
    else:
        gold_cols = gold

    t_gold_list = gold_cols.transpose().values.tolist()
    t_pred_list = pred.transpose().values.tolist()
    for gold_vector in t_gold_list:
        if not any(vectors_match(gold_vector, pred_vector, ignore_order_=ignore_order) for pred_vector in t_pred_list):
            return 0
    return 1


def compare_spider2_multi_pandas_table(
    pred: pd.DataFrame,
    multi_gold: list[pd.DataFrame],
    multi_condition_cols: Any = None,
    multi_ignore_order: bool = False,
) -> int:
    """Exact port of `spider2-lite/evaluation_suite/evaluate.py:compare_multi_pandas_table`."""
    if not multi_gold:
        return 0
    if multi_condition_cols in (None, [], [[]], [None]):
        cond_list: list[Any] = [[] for _ in range(len(multi_gold))]
    elif len(multi_gold) > 1 and not all(isinstance(sub, list) for sub in multi_condition_cols):
        cond_list = [multi_condition_cols for _ in range(len(multi_gold))]
    else:
        cond_list = list(multi_condition_cols)
    for idx, gold in enumerate(multi_gold):
        cc = cond_list[idx] if idx < len(cond_list) else []
        if compare_spider2_pandas_table(pred, gold, cc, multi_ignore_order):
            return 1
    return 0


def _execute_sqlite_dataframe(
    sqlite_path: Path,
    sql: str,
    *,
    timeout_s: float = 20.0,
    max_rows: int = 200000,
) -> pd.DataFrame:
    """Execute SQL read-only on SQLite and match `evaluate.py`'s CSV dtype round-trip."""
    con = sqlite3.connect(f"file:{sqlite_path.resolve().as_posix()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    con.set_progress_handler(_expired, 10000)
    try:
        cur = con.execute(sql)
        cols = [str(d[0]) for d in (cur.description or [])]
        rows = cur.fetchmany(max_rows)
    finally:
        con.set_progress_handler(None, 0)
        con.close()

    raw_df = pd.DataFrame(rows, columns=cols)
    if raw_df.empty and not cols:
        return raw_df
    buf = io.StringIO()
    raw_df.to_csv(buf, index=False)
    buf.seek(0)
    try:
        return pd.read_csv(buf)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=cols)


def score_spider2_sqlite(
    sqlite_path: Path,
    sql: str,
    *,
    instance_id: str,
    gold_result_dir: Path,
    condition_cols: Any = None,
    ignore_order: bool = False,
    metric_names: list[str] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    metrics = list(metric_names or [])
    trap_hit = mentions_metric(sql, metrics) if sql else False
    if not (sql or "").strip():
        return {"valid_sql": False, "ex_match": False, "trap_hit": False, "error": "empty_sql"}
    try:
        pred_df = _execute_sqlite_dataframe(sqlite_path, sql, timeout_s=timeout_s)
    except Exception as exc:
        return {"valid_sql": False, "ex_match": False, "trap_hit": trap_hit, "error": str(exc)}

    gold_paths, is_single = resolve_spider2_gold_paths(instance_id, gold_result_dir)
    if not gold_paths:
        return {"valid_sql": True, "ex_match": None, "trap_hit": trap_hit, "error": "missing_gold_csv"}
    try:
        if is_single:
            gold_df = _load_gold_csv(str(gold_paths[0]))
            score = compare_spider2_pandas_table(pred_df, gold_df, condition_cols, bool(ignore_order))
        else:
            gold_dfs = [_load_gold_csv(str(p)) for p in gold_paths]
            score = compare_spider2_multi_pandas_table(pred_df, gold_dfs, condition_cols, bool(ignore_order))
    except Exception as exc:
        return {"valid_sql": True, "ex_match": False, "trap_hit": trap_hit, "error": f"compare_error: {exc}"}
    return {
        "valid_sql": True,
        "ex_match": bool(score == 1),
        "trap_hit": trap_hit,
        "error": "" if score == 1 else "result_mismatch",
    }


# ==============================================================================
# Arm 1 (`chess`): 3 Core BIRD Databases (`financial`, `formula_1`, `european_football_2`)
# ==============================================================================


def _bird_desc_dir(bird_root: Path | None, db_id: str) -> Path | None:
    if bird_root is None:
        return None
    for cand in (
        bird_root / "dev_databases" / db_id / "database_description",
        bird_root / db_id / "database_description",
    ):
        if cand.is_dir():
            return cand
    return None


def prepare_chess_arm(
    bird_sqlite_dir: Path,
    dev_json: Path,
    out_dir: Path,
) -> dict[str, Any]:
    info = prepare_arm(bird_sqlite_dir, dev_json, out_dir, CHESS_DB_IDS)
    for db_id in CHESS_DB_IDS:
        desc_dir = _bird_desc_dir(bird_sqlite_dir, db_id)
        warmup_chess_db_cache(out_dir / f"{db_id}_original.sqlite", desc_dir=desc_dir)
        warmup_chess_db_cache(
            out_dir / f"{db_id}_hybrid.sqlite",
            desc_dir=desc_dir,
            extra_notes=info["graphs"][db_id]["notes"],
        )
    return info


def _chess_items(
    out_dir: Path,
    stage: str,
    bird_root: Path | None,
    *,
    limit_per_db: int = 0,
) -> list[dict[str, Any]]:
    prepared = json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))
    freeze = prepared.get("freeze") or {}
    trap_ids = set(freeze.get("trap_ids") or [])
    control_ids = set(freeze.get("control_ids") or [])
    settings = ("original",) if stage == "calibrate" else ("original", "hybrid")
    seen_per_db: dict[str, int] = {}
    items: list[dict[str, Any]] = []

    for question in prepared["questions"]:
        if stage == "calibrate" and question["db_id"] != "financial":
            continue
        if question.get("gold_result") is None:
            continue
        db_id = question["db_id"]
        if limit_per_db > 0:
            if seen_per_db.get(db_id, 0) >= limit_per_db:
                continue
            seen_per_db[db_id] = seen_per_db.get(db_id, 0) + 1

        qid = question["qid"]
        kind = "trap" if qid in trap_ids else ("control" if qid in control_ids else "rest")
        desc_dir = _bird_desc_dir(bird_root, db_id)
        metrics = [b["metric"] for b in prepared["graphs"][db_id]["bridges"]]

        for setting in settings:
            sqlite_path = out_dir / f"{db_id}_{setting}.sqlite"
            notes = prepared["graphs"][db_id]["notes"] if setting == "hybrid" else []
            items.append(
                {
                    "key": f"{stage}|{setting}|chess|{qid}",
                    "stage": stage,
                    "setting": setting,
                    "slice": kind,
                    "system": "chess",
                    "qid": qid,
                    "db_id": db_id,
                    "question": question["question"],
                    "evidence": (question.get("evidence") or "") if stage == "calibrate" else "",
                    "sqlite": str(sqlite_path),
                    "desc_dir": str(desc_dir) if desc_dir else "",
                    "notes": notes,
                    "extra_fks": [],
                    "gold_result": question["gold_result"],
                    "gold_sql": question["gold_sql"],
                    "has_gold": question.get("gold_result") is not None,
                    "metric_names": metrics if setting == "hybrid" else [],
                }
            )
    return items


async def _run_chess_arm(
    items: list[dict[str, Any]],
    dest: Path,
    concurrency: int,
    chess_upstream: Path,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    configure_loop_executor(concurrency)
    base_url, api_key = _resolve_endpoint()
    state: dict[str, Any] = {"records": []}
    if dest.is_file():
        state = json.loads(dest.read_text(encoding="utf-8"))
    done = {
        row["key"]
        for row in state["records"]
        if row.get("status") not in {"rate_limited", "transport_error"}
    }
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    # Ensure per-DB CHESS caches are warm before per-question 60s timers start
    warmed: set[tuple[str, str]] = set()
    for item in items:
        wk = (item["sqlite"], item["setting"])
        if wk not in warmed:
            warmed.add(wk)
            await asyncio.to_thread(
                warmup_chess_db_cache,
                Path(item["sqlite"]),
                desc_dir=Path(item["desc_dir"]) if item.get("desc_dir") else None,
                extra_notes=item.get("notes") or [],
                extra_fks=item.get("extra_fks") or [],
            )

    async def _eval_single(item: dict[str, Any]) -> dict[str, Any]:
        base_fields = {
            "key": item["key"],
            "arm": "chess",
            "stage": item["stage"],
            "setting": item["setting"],
            "slice": item.get("slice", "rest"),
            "system": "chess",
            "qid": item["qid"],
            "db_id": item["db_id"],
        }
        t_q0 = time.monotonic()
        try:
            detail = await asyncio.to_thread(
                _run_chess_tracked,
                chess_upstream,
                sqlite_path=Path(item["sqlite"]),
                question=item["question"],
                evidence=item["evidence"],
                desc_dir=Path(item["desc_dir"]) if item.get("desc_dir") else None,
                extra_notes=item.get("notes") or [],
                extra_fks=item.get("extra_fks") or [],
                base_url=base_url,
                api_key=api_key,
                timeout_s=question_timeout_s,
            )
            q_elapsed = float(detail.get("elapsed_s") or (time.monotonic() - t_q0))
        except TimeoutError:
            raise asyncio.TimeoutError(f"question_timeout_{int(round(question_timeout_s))}s")
        except ModelCallFailed as exc:
            rec = dict(base_fields)
            rec.update({"status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind})
            return rec
        except Exception as exc:
            q_elapsed = time.monotonic() - t_q0
            rec = dict(base_fields)
            rec.update(
                {
                    "status": "scored",
                    "valid_sql": False,
                    "ex_match": False,
                    "trap_hit": False,
                    "generated_sql": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return enrich_paper_telemetry(
                rec,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )

        sql = str(detail.get("sql") or "")
        calls = int(detail.get("n_model_calls") or detail.get("calls") or 4)
        rec = dict(base_fields)
        rec.update(
            {
                "calls": calls,
                "n_model_calls": calls,
                "prompt_tokens": int(detail.get("prompt_tokens") or 0),
                "completion_tokens": int(detail.get("completion_tokens") or 0),
                "sql_attempts": int(detail.get("sql_attempts") or 1),
                "sql_versions": int(detail.get("sql_versions") or (1 if sql else 0)),
                "sql_rewrites": int(detail.get("sql_rewrites") or 0),
                "sql_history": list(detail.get("sql_history") or []),
                "linked_tables": list(detail.get("linked_tables") or []),
            }
        )
        scored = await asyncio.to_thread(
            score_sqlite,
            Path(item["sqlite"]),
            sql,
            item["gold_result"],
            item["metric_names"],
            item["gold_sql"],
        )
        rec.update(scored)
        rec["status"] = "scored"
        rec["generated_sql"] = sql
        return enrich_paper_telemetry(
            rec,
            question_s=q_elapsed,
            gold_sql=str(item.get("gold_sql") or ""),
            metric_names=item.get("metric_names") or [],
        )

    async def _one(item: dict[str, Any]) -> None:
        if item["key"] in done:
            return
        async with sem:
            try:
                record = await asyncio.wait_for(_eval_single(item), timeout=question_timeout_s)
            except asyncio.TimeoutError:
                record = build_batch3_timeout_record(item, arm="chess", timeout_s=question_timeout_s)
            async with lock:
                state["records"] = [r for r in state["records"] if r.get("key") != record["key"]]
                state["records"].append(record)
                if record.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(record["key"])
                _save_atomic(dest, state)
                if len(done) % 40 == 0 or len(done) == len(items):
                    print(f"[batch3-chess] {len(done)}/{len(items)} completed", flush=True)

    await asyncio.gather(*[_one(item) for item in items])
    return state


# ==============================================================================
# Arm 2 (`spider2`): Spider 2.0-Lite Local SQLite Subset (`135` `local*` instances)
# ==============================================================================


def _resolve_spider2_sqlite_file(localdb_dir: Path, db_id: str) -> Path:
    direct = localdb_dir / f"{db_id}.sqlite"
    if direct.is_file():
        return direct
    fold = db_id.lower().replace("-", "_")
    for p in sorted(localdb_dir.glob("*.sqlite")):
        if p.stem.lower().replace("-", "_") == fold:
            return p
    raise FileNotFoundError(f"Spider 2.0-Lite SQLite file for `{db_id}` not found in {localdb_dir}")


def _build_spider_tables_entry(sqlite_path: Path, db_id: str, notes: list[dict[str, str]]) -> dict[str, Any]:
    """Synthesize Spider/BIRD `tables.json` entry from physical SQLite schema for MAC-SQL."""
    note_map = {(str(n["table"]).lower(), str(n["column"]).lower()): str(n["note"]) for n in notes}
    con = sqlite3.connect(f"file:{sqlite_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        tables = list_user_tables(con)
        table_names_original = list(tables)
        table_names = [t.replace("_", " ") for t in tables]
        col_orig: list[list[Any]] = [[-1, "*"]]
        col_human: list[list[Any]] = [[-1, "*"]]
        col_types: list[str] = ["text"]
        pks: list[int] = []
        col_idx_map: dict[tuple[str, str], int] = {}

        for tidx, tname in enumerate(tables):
            eff_pks = {c.lower() for c in _effective_pk_cols(con, tname)}
            for _cid, cname, ctype, _nn, _dflt, pk in con.execute(f'PRAGMA table_info("{tname}")').fetchall():
                cs = str(cname)
                cu = str(ctype or "").upper()
                idx = len(col_orig)
                col_idx_map[(tname.lower(), cs.lower())] = idx
                col_orig.append([tidx, cs])
                label = cs.replace("_", " ")
                nt = note_map.get((tname.lower(), cs.lower()))
                if nt:
                    label = f"{label}. {nt}"
                col_human.append([tidx, label])
                is_num = any(k in cu for k in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC"))
                col_types.append("number" if is_num else "text")
                if int(pk or 0) > 0 or cs.lower() in eff_pks:
                    pks.append(idx)

        fks: list[list[int]] = []
        seen_fk: set[tuple[int, int]] = set()
        for tname in tables:
            for fk in foreign_keys(con, tname):
                a = col_idx_map.get((tname.lower(), fk["from_col"].lower()))
                b = col_idx_map.get((fk["to_table"].lower(), fk["to_col"].lower()))
                if a is not None and b is not None and (a, b) not in seen_fk:
                    seen_fk.add((a, b))
                    fks.append([a, b])
    finally:
        con.close()

    return {
        "db_id": db_id,
        "table_names_original": table_names_original,
        "table_names": table_names,
        "column_names_original": col_orig,
        "column_names": col_human,
        "column_types": col_types,
        "primary_keys": pks,
        "foreign_keys": fks,
    }


def _collect_inferred_fks(sqlite_path: Path) -> list[dict[str, str]]:
    con = sqlite3.connect(f"file:{sqlite_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        out: list[dict[str, str]] = []
        for t in list_user_tables(con):
            for fk in foreign_keys(con, t):
                out.append(
                    {
                        "from_table": t,
                        "from_col": fk["from_col"],
                        "to_table": fk["to_table"],
                        "to_col": fk["to_col"],
                    }
                )
        return out
    finally:
        con.close()


def load_spider2_local_questions(spider2_root: Path) -> list[dict[str, Any]]:
    jsonl_path = spider2_root / "spider2-lite.jsonl"
    eval_path = spider2_root / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
    gold_sql_dir = spider2_root / "evaluation_suite" / "gold" / "sql"
    docs_dir = spider2_root / "resource" / "documents"

    eval_map: dict[str, dict[str, Any]] = {}
    for line in eval_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            eval_map[str(item["instance_id"])] = item

    questions: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("instance_id") or "")
        if not iid.startswith("local"):
            continue
        db_id = str(row["db"])
        raw_q = str(row["question"])
        ek_file = str(row.get("external_knowledge") or "").strip()
        ek_text = ""
        if ek_file and (docs_dir / ek_file).is_file():
            ek_text = (docs_dir / ek_file).read_text(encoding="utf-8", errors="replace").strip()

        std = eval_map.get(iid, {})
        gold_sql_path = gold_sql_dir / f"{iid}.sql"
        gold_sql = gold_sql_path.read_text(encoding="utf-8", errors="replace").strip() if gold_sql_path.is_file() else ""

        questions.append(
            {
                "qid": f"{db_id}:{iid}",
                "instance_id": iid,
                "db_id": db_id,
                "question": raw_q,
                "external_knowledge_file": ek_file,
                "external_knowledge": ek_text,
                "condition_cols": std.get("condition_cols"),
                "ignore_order": bool(std.get("ignore_order", False)),
                "gold_sql": gold_sql,
            }
        )
    questions.sort(key=lambda r: r["instance_id"])
    return questions


def _prepare_one_spider2_db(args_tuple: tuple[str, str, str]) -> dict[str, Any]:
    db_id, localdb_dir_s, out_dir_s = args_tuple
    localdb_dir = Path(localdb_dir_s)
    out_dir = Path(out_dir_s)
    src = _resolve_spider2_sqlite_file(localdb_dir, db_id)
    orig_sqlite = out_dir / f"{db_id}_original.sqlite"
    hyb_sqlite = out_dir / f"{db_id}_hybrid.sqlite"
    snapshot_sqlite(src, orig_sqlite, inject=False)
    graph = snapshot_sqlite(src, hyb_sqlite, inject=True)
    g_clean = {
        "bridges": graph["bridges"],
        "dual_pairs": graph["dual_pairs"],
        "notes": graph["notes"],
    }
    build_orm_duckdb(orig_sqlite, [], [], bird_root=None)
    build_orm_duckdb(hyb_sqlite, g_clean["notes"], g_clean["bridges"], bird_root=None)

    fks_orig = _collect_inferred_fks(orig_sqlite)
    fks_hyb = _collect_inferred_fks(hyb_sqlite)
    t_orig = _build_spider_tables_entry(orig_sqlite, db_id, [])
    t_hyb = _build_spider_tables_entry(hyb_sqlite, db_id, g_clean["notes"])

    warmup_chess_db_cache(orig_sqlite, extra_fks=fks_orig)
    warmup_chess_db_cache(hyb_sqlite, extra_notes=g_clean["notes"], extra_fks=fks_hyb)
    return {
        "db_id": db_id,
        "graph": g_clean,
        "fks_orig": fks_orig,
        "fks_hyb": fks_hyb,
        "t_orig": t_orig,
        "t_hyb": t_hyb,
    }


def prepare_spider2_arm(spider2_root: Path, out_dir: Path) -> dict[str, Any]:
    localdb_dir = spider2_root / "resource" / "databases" / "spider2-localdb"
    gold_result_dir = spider2_root / "evaluation_suite" / "gold" / "exec_result"
    questions = load_spider2_local_questions(spider2_root)
    db_ids = tuple(sorted({q["db_id"] for q in questions}))
    out_dir.mkdir(parents=True, exist_ok=True)

    graphs: dict[str, dict[str, Any]] = {}
    fks_by_db_setting: dict[str, list[dict[str, str]]] = {}
    tables_orig: list[dict[str, Any]] = []
    tables_hyb: list[dict[str, Any]] = []

    tasks = [(db_id, str(localdb_dir), str(out_dir)) for db_id in db_ids]
    done_n = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_prepare_one_spider2_db, tasks):
            done_n += 1
            db_id = res["db_id"]
            graphs[db_id] = res["graph"]
            fks_by_db_setting[f"{db_id}|original"] = res["fks_orig"]
            fks_by_db_setting[f"{db_id}|hybrid"] = res["fks_hyb"]
            tables_orig.append(res["t_orig"])
            tables_hyb.append(res["t_hyb"])
            print(
                f"[spider2-prepare {done_n}/{len(db_ids)}] {db_id}: marts={len(res['graph']['bridges'])} fks={len(res['fks_orig'])}",
                flush=True,
            )

    t_orig_path = out_dir / "tables_original.json"
    t_hyb_path = out_dir / "tables_hybrid.json"
    s_orig_json = json.dumps(tables_orig, ensure_ascii=False)
    s_hyb_json = json.dumps(tables_hyb, ensure_ascii=False)
    if not t_orig_path.is_file() or t_orig_path.read_text(encoding="utf-8") != s_orig_json:
        t_orig_path.write_text(s_orig_json, encoding="utf-8")
    if not t_hyb_path.is_file() or t_hyb_path.read_text(encoding="utf-8") != s_hyb_json:
        t_hyb_path.write_text(s_hyb_json, encoding="utf-8")

    for setting, tpath in (("original", t_orig_path), ("hybrid", t_hyb_path)):
        mac_root = out_dir / f"mac_{setting}"
        for db_id in db_ids:
            link_database(out_dir / f"{db_id}_{setting}.sqlite", mac_root, db_id)
        warmup_mac_db_infos(ensure_mac(), sqlite_root=mac_root, tables_json=tpath)

    missing_gold = [
        q["instance_id"]
        for q in questions
        if not resolve_spider2_gold_paths(q["instance_id"], gold_result_dir)[0]
    ]
    payload = {
        "spider2_root": str(spider2_root),
        "gold_result_dir": str(gold_result_dir),
        "db_ids": list(db_ids),
        "questions": questions,
        "graphs": graphs,
        "fks_by_db_setting": fks_by_db_setting,
        "total_marts": sum(len(g["bridges"]) for g in graphs.values()),
        "dbs_with_marts": sum(1 for g in graphs.values() if g["bridges"]),
        "missing_gold_csv": len(missing_gold),
    }
    (out_dir / "prepared.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _spider2_items(
    out_dir: Path,
    *,
    systems: tuple[str, ...] = SPIDER2_SYSTEMS,
    limit_questions: int = 0,
    stage_tag: str = "full",
) -> list[dict[str, Any]]:
    prepared = json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))
    gold_result_dir = Path(prepared["gold_result_dir"])
    questions = list(prepared["questions"])
    if limit_questions > 0:
        questions = questions[:limit_questions]

    for setting in ("original", "hybrid"):
        mac_root = out_dir / f"mac_{setting}"
        for db_id in prepared["db_ids"]:
            link_database(out_dir / f"{db_id}_{setting}.sqlite", mac_root, db_id)

    ddl_cache: dict[str, str] = {}
    din_schema_cache: dict[str, str] = {}
    items: list[dict[str, Any]] = []

    for q in questions:
        db_id = q["db_id"]
        qid = q["qid"]
        iid = q["instance_id"]
        ek = str(q.get("external_knowledge") or "").strip()
        # Symmetric official Spider 2.0-Lite task prompt across ALL 5 systems
        task_question = (
            f"{q['question']}\n\nExternal Knowledge:\n{ek}" if ek else str(q["question"])
        )
        metrics = [b["metric"] for b in prepared["graphs"][db_id]["bridges"]]

        for setting in ("original", "hybrid"):
            sqlite_path = out_dir / f"{db_id}_{setting}.sqlite"
            skey = str(sqlite_path)
            if skey not in ddl_cache:
                con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
                try:
                    ddl_cache[skey] = "\n\n".join(create_sqls(con))
                finally:
                    con.close()
            if skey not in din_schema_cache:
                din_schema_cache[skey] = schema_with_samples(sqlite_path)

            notes = prepared["graphs"][db_id]["notes"] if setting == "hybrid" else []
            din_descs = "\n".join(
                f"{n['table']}.{n['column']}: {n['note']}" for n in notes
            )
            orm_duck = orm_duck_path(sqlite_path)
            extra_fks = prepared.get("fks_by_db_setting", {}).get(f"{db_id}|{setting}", [])

            for system in systems:
                key_prefix = f"{stage_tag}|" if stage_tag != "full" else ""
                items.append(
                    {
                        "key": f"{key_prefix}{setting}|{system}|{qid}",
                        "stage": stage_tag,
                        "setting": setting,
                        "slice": "mart_db" if metrics else "single_or_flat",
                        "system": system,
                        "qid": qid,
                        "instance_id": iid,
                        "db_id": db_id,
                        "question": task_question,
                        "raw_question": q["question"],
                        "has_external_knowledge": bool(ek),
                        "schema_sql": ddl_cache[skey],
                        "din_schema": din_schema_cache[skey],
                        "descriptions": din_descs,
                        "notes": notes,
                        "extra_fks": extra_fks,
                        "orm_duck": str(orm_duck),
                        "sqlite": skey,
                        "mac_root": str(out_dir / f"mac_{setting}"),
                        "tables_json": str(
                            out_dir / ("tables_hybrid.json" if setting == "hybrid" else "tables_original.json")
                        ),
                        "gold_result_dir": str(gold_result_dir),
                        "condition_cols": q.get("condition_cols"),
                        "ignore_order": bool(q.get("ignore_order", False)),
                        "gold_sql": q.get("gold_sql") or "",
                        "has_gold": True,
                        "metric_names": metrics if setting == "hybrid" else [],
                    }
                )
    return items


async def _run_spider2_arm(
    items: list[dict[str, Any]],
    dest: Path,
    concurrency: int,
    *,
    dail_upstream: Path,
    mac_upstream: Path,
    din_parts: dict[str, Any],
    chess_upstream: Path,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    configure_loop_executor(concurrency)
    base_url, api_key = _resolve_endpoint()
    async_client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=25.0)

    state: dict[str, Any] = {"records": []}
    if dest.is_file():
        state = json.loads(dest.read_text(encoding="utf-8"))
    done = {
        row["key"]
        for row in state["records"]
        if row.get("status") not in {"rate_limited", "transport_error"}
    }
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    # Pre-warm MAC-SQL & CHESS caches outside per-question timers
    mac_roots: set[tuple[str, str]] = set()
    chess_dbs: set[tuple[str, str]] = set()
    for item in items:
        if item["system"] == "mac_sql":
            rk = (item["mac_root"], item["tables_json"])
            if rk not in mac_roots:
                mac_roots.add(rk)
                await asyncio.to_thread(
                    warmup_mac_db_infos,
                    mac_upstream,
                    sqlite_root=Path(item["mac_root"]),
                    tables_json=Path(item["tables_json"]),
                )
        elif item["system"] == "chess":
            ck = (item["sqlite"], item["setting"])
            if ck not in chess_dbs:
                chess_dbs.add(ck)
                await asyncio.to_thread(
                    warmup_chess_db_cache,
                    Path(item["sqlite"]),
                    extra_notes=item.get("notes") or [],
                    extra_fks=item.get("extra_fks") or [],
                )

    async def _score_spider2_item(item: dict[str, Any], sql: str) -> dict[str, Any]:
        return await asyncio.to_thread(
            score_spider2_sqlite,
            Path(item["sqlite"]),
            sql,
            instance_id=item["instance_id"],
            gold_result_dir=Path(item["gold_result_dir"]),
            condition_cols=item.get("condition_cols"),
            ignore_order=bool(item.get("ignore_order", False)),
            metric_names=item.get("metric_names") or [],
        )

    async def _eval_single(item: dict[str, Any]) -> dict[str, Any]:
        system = item["system"]
        base_fields = {
            "key": item["key"],
            "arm": "spider2",
            "stage": item["stage"],
            "setting": item["setting"],
            "slice": item.get("slice", "rest"),
            "system": system,
            "qid": item["qid"],
            "instance_id": item["instance_id"],
            "db_id": item["db_id"],
            "has_external_knowledge": item.get("has_external_knowledge", False),
        }
        t_q0 = time.monotonic()

        if system == "dail_sql":
            # Spider 2.0-Lite has no official training set -> DAIL-SQL 0-shot
            prompt = assemble_prompt(
                upstream=dail_upstream,
                schema_sql=item["schema_sql"],
                question=item["question"],
                examples=[],
                evidence=None,
                k_shot=0,
                notes=item["notes"],
            )
            raw, err, ptok, ctok = await _complete_usage_spider2(async_client, prompt)
            q_elapsed = time.monotonic() - t_q0
            rec = dict(base_fields)
            rec.update({"n_model_calls": 1, "prompt_tokens": ptok, "completion_tokens": ctok})
            if err in {"rate_limited", "transport_error"}:
                rec.update({"status": err, "ex_match": None, "valid_sql": False, "error": err})
                return rec
            sql = extract_sql(raw)
            scored = await _score_spider2_item(item, sql)
            rec.update(scored)
            rec["status"] = "scored"
            rec["generated_sql"] = sql
            return enrich_paper_telemetry(
                rec,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )

        if system == "steinermart":
            trace = await run_steiner_question(async_client, item, complete_message=_complete_msg_spider2)
            q_elapsed = time.monotonic() - t_q0
            rec = dict(base_fields)
            rec.update(
                {
                    "closure_status": trace["closure_status"],
                    "closure_seeds": trace.get("closure_seeds", []),
                    "closure_tables": trace.get("closure_tables", []),
                    "fanout_detected": trace.get("fanout_detected", False),
                    "gate_ok": trace["gate_ok"],
                    "gate_reason": trace["gate_reason"],
                    "gate_reject_count": trace.get("gate_reject_count", 0),
                    "sqlite_error_count": trace.get("sqlite_error_count", 0),
                    "search_queries": trace.get("search_queries", []),
                    "search_top1_tables": trace.get("search_top1_tables", []),
                    "hit_tables": trace.get("hit_tables", []),
                    "called_tools": trace.get("called_tools", []),
                    "sql_attempts": trace.get("sql_attempts", 0),
                    "sql_versions": trace.get("sql_versions", 0),
                    "sql_rewrites": trace.get("sql_rewrites", 0),
                    "sql_history": trace.get("sql_history", []),
                    "n_model_calls": trace["n_model_calls"],
                    "prompt_tokens": trace["prompt_tokens"],
                    "completion_tokens": trace["completion_tokens"],
                }
            )
            err = trace["error"]
            if err in {"rate_limited", "transport_error"} or (
                err and err != "empty_sql" and not trace["generated_sql"]
            ):
                rec.update(
                    {
                        "status": err if err in {"rate_limited", "transport_error"} else "api_error",
                        "ex_match": None,
                        "valid_sql": False,
                        "error": err,
                    }
                )
                return rec
            sql = trace["generated_sql"]
            scored = await _score_spider2_item(item, sql)
            rec.update(scored)
            if not trace["gate_ok"]:
                rec["ex_match"] = False
                rec["error"] = trace["gate_reason"] or rec.get("error") or ""
            rec["status"] = "scored"
            rec["generated_sql"] = sql
            return enrich_paper_telemetry(
                rec,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )

        # Synchronous multi-step baselines (`mac_sql`, `din_sql`, `chess`) inside bounded worker threads
        def _run_mac_4k() -> dict[str, Any]:
            _THREAD.usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            _THREAD.deadline = time.monotonic() + question_timeout_s
            t0 = time.monotonic()
            try:
                res = mac_run_detailed(
                    mac_upstream,
                    sqlite_root=Path(item["mac_root"]),
                    tables_json=Path(item["tables_json"]),
                    db_id=item["db_id"],
                    question=item["question"],
                    evidence="",
                    call_model=lambda prompt, **_kw: _thread_model_4k(base_url, api_key, prompt),
                )
                acc = dict(getattr(_THREAD, "usage_acc", None) or {})
            finally:
                _THREAD.usage_acc = None
                _THREAD.deadline = None
            res["elapsed_s"] = time.monotonic() - t0
            res["n_model_calls"] = int(acc.get("calls", 0))
            res["prompt_tokens"] = int(acc.get("prompt_tokens", 0))
            res["completion_tokens"] = int(acc.get("completion_tokens", 0))
            return res

        def _run_din_4k() -> dict[str, Any]:
            _THREAD.usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
            _THREAD.deadline = time.monotonic() + question_timeout_s
            t0 = time.monotonic()
            try:
                res = din_answer(
                    din_parts,
                    question=item["question"],
                    schema=item["din_schema"],
                    columns_descriptions=item["descriptions"],
                    hint="",
                    call_model=lambda prompt: _thread_model_4k(base_url, api_key, prompt),
                )
                acc = dict(getattr(_THREAD, "usage_acc", None) or {})
            finally:
                _THREAD.usage_acc = None
                _THREAD.deadline = None
            res["elapsed_s"] = time.monotonic() - t0
            res["n_model_calls"] = int(acc.get("calls", 0) or res.get("calls", 4))
            res["prompt_tokens"] = int(acc.get("prompt_tokens", 0))
            res["completion_tokens"] = int(acc.get("completion_tokens", 0))
            return res

        try:
            if system == "mac_sql":
                detail = await asyncio.to_thread(_run_mac_4k)
            elif system == "din_sql":
                detail = await asyncio.to_thread(_run_din_4k)
            elif system == "chess":
                detail = await asyncio.to_thread(
                    _run_chess_tracked,
                    chess_upstream,
                    sqlite_path=Path(item["sqlite"]),
                    question=item["question"],
                    evidence="",
                    desc_dir=None,
                    extra_notes=item.get("notes") or [],
                    extra_fks=item.get("extra_fks") or [],
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=question_timeout_s,
                    use_4k=True,
                )
            else:
                raise ValueError(f"Unknown system: {system}")
            q_elapsed = float(detail.get("elapsed_s") or (time.monotonic() - t_q0))
        except TimeoutError:
            raise asyncio.TimeoutError(f"question_timeout_{int(round(question_timeout_s))}s")
        except ModelCallFailed as exc:
            rec = dict(base_fields)
            rec.update({"status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind})
            return rec
        except Exception as exc:
            q_elapsed = time.monotonic() - t_q0
            rec = dict(base_fields)
            rec.update(
                {
                    "status": "scored",
                    "valid_sql": False,
                    "ex_match": False,
                    "trap_hit": False,
                    "generated_sql": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return enrich_paper_telemetry(
                rec,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )

        raw_sql = str(detail.get("sql") or "")
        scored_sql = extract_sql(raw_sql) if system == "din_sql" else raw_sql
        calls = int(detail.get("n_model_calls") or detail.get("calls") or 1)
        rec = dict(base_fields)
        rec.update(
            {
                "calls": calls,
                "n_model_calls": calls,
                "prompt_tokens": int(detail.get("prompt_tokens") or 0),
                "completion_tokens": int(detail.get("completion_tokens") or 0),
                "sql_attempts": int(detail.get("sql_attempts") or 1),
                "sql_versions": int(detail.get("sql_versions") or (1 if scored_sql else 0)),
                "sql_rewrites": int(detail.get("sql_rewrites") or 0),
                "sql_history": list(detail.get("sql_history") or []),
                "linked_tables": list(detail.get("linked_tables") or []),
            }
        )
        scored = await _score_spider2_item(item, scored_sql)
        rec.update(scored)
        rec["status"] = "scored"
        rec["generated_sql"] = scored_sql
        return enrich_paper_telemetry(
            rec,
            question_s=q_elapsed,
            gold_sql=str(item.get("gold_sql") or ""),
            metric_names=item.get("metric_names") or [],
        )

    async def _one(item: dict[str, Any]) -> None:
        if item["key"] in done:
            return
        async with sem:
            try:
                record = await asyncio.wait_for(_eval_single(item), timeout=question_timeout_s)
            except asyncio.TimeoutError:
                record = build_batch3_timeout_record(item, arm="spider2", timeout_s=question_timeout_s)
            async with lock:
                state["records"] = [r for r in state["records"] if r.get("key") != record["key"]]
                state["records"].append(record)
                if record.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(record["key"])
                _save_atomic(dest, state)
                if len(done) % 50 == 0 or len(done) == len(items):
                    print(f"[batch3-spider2] {len(done)}/{len(items)} completed", flush=True)

    await asyncio.gather(*[_one(item) for item in items])
    return state


# ==============================================================================
# Toy Smoke, Real Prepared Smoke, Merge & LaTeX Table 6 Export
# ==============================================================================


async def run_smoke(out_dir: Path) -> dict[str, Any]:
    """Toy 1-table smoke testing all 5 systems (`dail_sql`, `steinermart`, `mac_sql`, `din_sql`, `chess`)."""
    from openai import AsyncOpenAI

    configure_loop_executor(DEFAULT_CONCURRENCY)
    case = prepare_smoke_db(out_dir / "smoke")
    dail_upstream = ensure_dail()
    mac_upstream = ensure_mac()
    din_parts = load_parts(ensure_din())
    chess_upstream = ensure_chess()

    con = sqlite3.connect(case["sqlite"])
    try:
        columns = column_map(con)
        schema = "\n\n".join(create_sqls(con))
    finally:
        con.close()
    catalog = catalog_from_sqlite(case["sqlite"], [])
    steiner_prompt = build_steiner_prompt(case["question"], catalog, columns)["prompt"]
    dail_prompt = assemble_prompt(
        upstream=dail_upstream,
        schema_sql=schema,
        question=case["question"],
        k_shot=0,
    )
    mac_root = out_dir / "smoke" / "mac"
    link_database(case["sqlite"], mac_root, case["db_id"])
    base_url, api_key = _resolve_endpoint()
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=25.0)
    records: list[dict[str, Any]] = []

    def _record_scored(system: str, sql: str, calls: int) -> None:
        cleaned = extract_sql(sql) if system == "din_sql" else sql
        scored = score_sqlite(case["sqlite"], cleaned, case["gold_result"], [], case["gold_sql"])
        records.append(
            {
                "key": f"smoke|{system}",
                "stage": "smoke",
                "system": system,
                "calls": calls,
                "generated_sql": cleaned,
                **scored,
                "status": "scored",
            }
        )

    for system, prompt in (("dail_sql", dail_prompt), ("steinermart", steiner_prompt)):
        raw, err = await complete(client, prompt)
        if err in {"rate_limited", "transport_error"}:
            records.append({"key": f"smoke|{system}", "stage": "smoke", "system": system, "status": err, "valid_sql": False})
        else:
            _record_scored(system, extract_sql(raw), 1)

    def _call(prompt: str, **_kw: Any) -> str:
        return _thread_model(base_url, api_key, prompt)

    mac_sql = await asyncio.to_thread(
        mac_run_question,
        mac_upstream,
        sqlite_root=mac_root,
        tables_json=case["tables_json"],
        db_id=case["db_id"],
        question=case["question"],
        evidence="",
        call_model=_call,
    )
    _record_scored("mac_sql", mac_sql, 1)

    din = await asyncio.to_thread(
        din_answer,
        din_parts,
        question=case["question"],
        schema=schema_with_samples(case["sqlite"]),
        columns_descriptions="",
        hint="",
        call_model=_call,
    )
    _record_scored("din_sql", din["sql"], din["calls"])

    chess_res = await asyncio.to_thread(
        chess_run_detailed,
        chess_upstream,
        sqlite_path=case["sqlite"],
        question=case["question"],
        evidence="",
        call_model=_call,
    )
    _record_scored("chess", chess_res["sql"], chess_res["calls"])

    payload = {"records": records, "question": case["question"], "gold_sql": case["gold_sql"]}
    SMOKE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SMOKE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


async def run_real_smoke(
    out_dir: Path,
    *,
    concurrency: int,
    bird_sqlite_dir: Path | None,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    """Real prepared-data smoke on 3 BIRD DBs (`CHESS`) + Spider 2.0-Lite (all 5 systems)."""
    chess_dir = out_dir / "chess"
    spider2_dir = out_dir / "spider2"
    if not (chess_dir / "prepared.json").is_file() or not (spider2_dir / "prepared.json").is_file():
        raise SystemExit("real-smoke requires both `--arm chess --stage prepare` and `--arm spider2 --stage prepare` first")

    tmp_c = out_dir / "_real_smoke_chess.json"
    tmp_s = out_dir / "_real_smoke_spider2.json"
    for p in (tmp_c, tmp_s):
        if p.exists():
            p.unlink()

    c_items = _chess_items(chess_dir, "real-smoke", bird_sqlite_dir, limit_per_db=1)
    s_items = _spider2_items(spider2_dir, limit_questions=2, stage_tag="real-smoke")

    chess_up = ensure_chess()
    dail_up = ensure_dail()
    mac_up = ensure_mac()
    din_parts = load_parts(ensure_din())

    state_c = await _run_chess_arm(
        c_items, tmp_c, concurrency, chess_up, question_timeout_s=question_timeout_s
    )
    state_s = await _run_spider2_arm(
        s_items,
        tmp_s,
        concurrency,
        dail_upstream=dail_up,
        mac_upstream=mac_up,
        din_parts=din_parts,
        chess_upstream=chess_up,
        question_timeout_s=question_timeout_s,
    )
    payload = {
        "chess_records": state_c["records"],
        "spider2_records": state_s["records"],
        "records": list(state_c["records"]) + list(state_s["records"]),
    }
    REAL_SMOKE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REAL_SMOKE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("status") == "scored" and isinstance(r.get("ex_match"), bool)]
    n = len(scored)
    if n == 0:
        return {"n": 0}
    ex = sum(1 for r in scored if r["ex_match"])
    oneshot = sum(1 for r in scored if r.get("oneshot_ok"))
    sla30 = sum(1 for r in scored if r.get("sla30_ok"))
    vsr = sum(1 for r in scored if r.get("valid_sql"))
    traps = sum(1 for r in scored if r.get("trap_hit"))
    any_traps = sum(1 for r in scored if r.get("any_attempt_trap_hit"))
    timeouts = sum(1 for r in scored if str(r.get("error") or "").startswith("question_timeout"))
    secs = sorted(float(r.get("question_s") or 0.0) for r in scored)
    p90_idx = min(n - 1, max(0, int(math.ceil(0.90 * n)) - 1))
    rewrites = [int(r.get("sql_rewrites") or 0) for r in scored]
    toks = [int(r.get("total_tokens") or 0) for r in scored]
    return {
        "n": n,
        "ex_hits": ex,
        "ex_pct": round(100.0 * ex / n, 2),
        "oneshot_pct": round(100.0 * oneshot / n, 2),
        "sla30_pct": round(100.0 * sla30 / n, 2),
        "vsr_pct": round(100.0 * vsr / n, 2),
        "avg_rewrites": round(sum(rewrites) / n, 2),
        "max_rewrites": max(rewrites),
        "avg_s": round(sum(secs) / n, 2),
        "p90_s": round(secs[p90_idx], 2),
        "trap_hits": traps,
        "any_trap_hits": any_traps,
        "timeouts": timeouts,
        "avg_tokens": int(round(sum(toks) / n)),
    }


def render_table6_latex(summary: dict[str, Any]) -> str:
    """Render PVLDB `booktabs` Table 6 (`paper/tables/table6_external_sota.tex`)."""
    bird_labels = {
        "dail_sql": "DAIL-SQL (5-shot)",
        "din_sql": "DIN-SQL",
        "mac_sql": "MAC-SQL",
        "chess": "CHESS (Pinned $\\text{IR+SS+CG}$)",
        "steinermart": "\\textbf{SteinerMart (Ours)}",
    }
    spider_labels = {
        **bird_labels,
        "dail_sql": "DAIL-SQL (0-shot)",
    }

    def _render_panel(
        panel_map: dict[str, Any],
        sys_order: tuple[str, ...],
        labels: dict[str, str],
    ) -> list[str]:
        valid_sys = [
            sk
            for sk in sys_order
            if (panel_map.get(sk) or {}).get("original", {}).get("n")
            and (panel_map.get(sk) or {}).get("hybrid", {}).get("n")
        ]
        max_orig = max((panel_map[sk]["original"]["ex_pct"] for sk in valid_sys), default=-1.0)
        max_hyb = max((panel_map[sk]["hybrid"]["ex_pct"] for sk in valid_sys), default=-1.0)
        max_one = max((panel_map[sk]["hybrid"]["oneshot_pct"] for sk in valid_sys), default=-1.0)
        max_sla = max((panel_map[sk]["hybrid"]["sla30_pct"] for sk in valid_sys), default=-1.0)
        out_rows: list[str] = []
        for sk in sys_order:
            label = labels[sk]
            orig = (panel_map.get(sk) or {}).get("original", {})
            hyb = (panel_map.get(sk) or {}).get("hybrid", {})
            if not orig.get("n") or not hyb.get("n"):
                out_rows.append(f"{label} & -- & -- & -- & -- & -- & -- & -- & -- \\\\")
                continue
            c_orig = f"\\textbf{{{orig['ex_pct']:.2f}}}" if orig["ex_pct"] == max_orig else f"{orig['ex_pct']:.2f}"
            c_hyb = f"\\textbf{{{hyb['ex_pct']:.2f}}}" if hyb["ex_pct"] == max_hyb else f"{hyb['ex_pct']:.2f}"
            c_one = f"\\textbf{{{hyb['oneshot_pct']:.2f}}}" if hyb["oneshot_pct"] == max_one else f"{hyb['oneshot_pct']:.2f}"
            c_sla = f"\\textbf{{{hyb['sla30_pct']:.2f}}}" if hyb["sla30_pct"] == max_sla else f"{hyb['sla30_pct']:.2f}"
            out_rows.append(
                f"{label} & {c_orig} & {c_hyb} & {c_one} & {c_sla} & "
                f"{hyb['vsr_pct']:.1f} & {hyb['avg_rewrites']:.2f} & {hyb['avg_s']:.1f} & {hyb['trap_hits']} \\\\"
            )
        return out_rows

    lines = [
        "% Auto-generated by benchmarks/bird_mart_aug/run_batch3.py --stage merge",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{External Benchmark Evaluation Against Pinned SOTA Systems (\\texttt{deepseek-flash}, $T{=}0.0$, w/o BIRD Oracle Evidence, Official BIRD Set-EX \\& Spider 2.0-Lite Scorers, 60s Circuit Breaker).}",
        "\\label{tab:external_sota}",
        "\\small",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "\\textbf{Benchmark / System} & \\textbf{Orig. EX (\\%)} & \\textbf{Hyb. EX (\\%)} & \\textbf{Hyb. 1-Shot (\\%)} & \\textbf{Hyb. SLA@30s (\\%)} & \\textbf{Hyb. VSR (\\%)} & \\textbf{Avg. Rev.} & \\textbf{Avg. Latency (s)} & \\textbf{Mart Traps} \\\\",
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Panel A: Full BIRD Dev (All 11 Databases, $N = 1{,}532$ Valid Questions)}} \\\\",
        *_render_panel(summary.get("bird_11db", {}), ("dail_sql", "steinermart"), bird_labels),
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Panel B: Core Multi-Fact BIRD Dev (3 Databases: \\texttt{financial}, \\texttt{formula\\_1}, \\texttt{european\\_football\\_2}, $N = 409$)}} \\\\",
        *_render_panel(summary.get("bird_3db", {}), ("dail_sql", "din_sql", "mac_sql", "chess", "steinermart"), bird_labels),
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Panel C: Spider 2.0-Lite Local SQLite Subset (30 Databases, $N = 135$ \\texttt{local*} Tasks)}} \\\\",
        *_render_panel(summary.get("spider2_lite", {}), ("dail_sql", "din_sql", "mac_sql", "chess", "steinermart"), spider_labels),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def merge_batch3_matrix(
    *,
    chess_path: Path = FORMAL_CHESS,
    spider2_path: Path = FORMAL_SPIDER2,
    batch1_path: Path = BATCH1_FORMAL,
    batch2_path: Path = BATCH2_FORMAL,
    dest: Path = FORMAL_MERGED,
    tex_dest: Path = TABLE6_TEX,
) -> dict[str, Any]:
    chess_rows = json.loads(chess_path.read_text(encoding="utf-8")).get("records", [])
    spider2_rows = json.loads(spider2_path.read_text(encoding="utf-8")).get("records", [])
    b1_rows = json.loads(batch1_path.read_text(encoding="utf-8")).get("records", []) if batch1_path.is_file() else []
    b2_data = json.loads(batch2_path.read_text(encoding="utf-8")) if batch2_path.is_file() else {}
    b2_a_rows = (b2_data.get("arm_a") or {}).get("records", [])
    b2_b_rows = (b2_data.get("arm_b") or {}).get("records", [])

    # 1. Full 11-DB BIRD (`SteinerMart` vs `DAIL-SQL`, 409 + 1123 = 1532 questions)
    bird_11db_all = list(b1_rows) + list(b2_a_rows)
    bird_11db_summary: dict[str, Any] = {}
    for sys_k in ("dail_sql", "steinermart"):
        bird_11db_summary[sys_k] = {
            st: _summarize_group([r for r in bird_11db_all if r.get("system") == sys_k and r.get("setting") == st])
            for st in ("original", "hybrid")
        }

    # 2. Core 3-DB BIRD (all 5 systems, 409 questions)
    bird_3db_all = list(b1_rows) + list(b2_b_rows) + list(chess_rows)
    bird_3db_summary: dict[str, Any] = {}
    for sys_k in ("dail_sql", "din_sql", "mac_sql", "chess", "steinermart"):
        bird_3db_summary[sys_k] = {
            st: _summarize_group([r for r in bird_3db_all if r.get("system") == sys_k and r.get("setting") == st])
            for st in ("original", "hybrid")
        }

    # 3. Spider 2.0-Lite Local SQLite (all 5 systems, 135 questions)
    spider2_summary: dict[str, Any] = {}
    for sys_k in ("dail_sql", "din_sql", "mac_sql", "chess", "steinermart"):
        spider2_summary[sys_k] = {
            st: _summarize_group([r for r in spider2_rows if r.get("system") == sys_k and r.get("setting") == st])
            for st in ("original", "hybrid")
        }

    summary = {
        "bird_11db": bird_11db_summary,
        "bird_3db": bird_3db_summary,
        "spider2_lite": spider2_summary,
    }
    payload = {
        "summary": summary,
        "batch3_chess_records": chess_rows,
        "batch3_spider2_records": spider2_rows,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if tex_dest is not None:
        tex_dest.parent.mkdir(parents=True, exist_ok=True)
        ent_path = ROOT / "benchmarks" / "results" / "enterprise_sota_baselines.json"
        if ent_path.is_file():
            from benchmarks.export_paper_tables import _render_table6_sota_latex

            ent_data = json.loads(ent_path.read_text(encoding="utf-8"))
            tex_dest.write_text(_render_table6_sota_latex(payload, ent_data), encoding="utf-8")
        else:
            tex_dest.write_text(render_table6_latex(summary), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("chess", "spider2"))
    parser.add_argument(
        "--stage",
        required=True,
        choices=("prepare", "calibrate", "full", "merge", "smoke", "real-smoke"),
    )
    parser.add_argument("--bird-sqlite-dir", type=Path, default=Path.home() / "data" / "bird" / "dev_20240627")
    parser.add_argument("--dev-json", type=Path, default=Path.home() / "data" / "bird" / "dev_20240627" / "dev.json")
    parser.add_argument("--spider2-root", type=Path, default=DEFAULT_SPIDER2_ROOT)
    parser.add_argument("--batch1-gate", type=Path, default=BATCH1_GATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--question-timeout", type=float, default=QUESTION_TIMEOUT_S)
    args = parser.parse_args()

    if N_SAMPLES != 1 or TEMPERATURE != 0.0 or USE_GOLD_SCHEMA:
        raise SystemExit("Batch 3 enforces deterministic 1-sample decoding (`T=0.0`) and keeps gold schema off")

    if args.stage == "smoke":
        payload = asyncio.run(run_smoke(args.out_dir))
        brief = [
            {
                "system": r["system"],
                "status": r.get("status"),
                "valid_sql": r.get("valid_sql"),
                "ex_match": r.get("ex_match"),
            }
            for r in payload["records"]
        ]
        print(json.dumps({"path": str(SMOKE_PATH), "records": brief}, ensure_ascii=False))
        failed = [r for r in payload["records"] if r.get("status") != "scored" or not r.get("valid_sql")]
        return 0 if not failed else 2

    if args.stage == "real-smoke":
        if not gate_passed(args.batch1_gate):
            raise SystemExit(f"Batch 3 stopped: Batch 1 gate {args.batch1_gate} did not pass")
        payload = asyncio.run(
            run_real_smoke(
                args.out_dir,
                concurrency=args.concurrency,
                bird_sqlite_dir=args.bird_sqlite_dir,
                question_timeout_s=args.question_timeout,
            )
        )
        print(
            json.dumps(
                {
                    "path": str(REAL_SMOKE_PATH),
                    "chess_records": len(payload["chess_records"]),
                    "spider2_records": len(payload["spider2_records"]),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.stage == "merge":
        if not FORMAL_CHESS.is_file() or not FORMAL_SPIDER2.is_file():
            raise SystemExit("merge requires both `batch3_chess_3db.json` and `batch3_spider2_lite.json`")
        payload = merge_batch3_matrix()
        print(
            json.dumps(
                {
                    "path": str(FORMAL_MERGED),
                    "table6_tex": str(TABLE6_TEX),
                    "chess_records": len(payload["batch3_chess_records"]),
                    "spider2_records": len(payload["batch3_spider2_records"]),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.arm is None:
        parser.error("--arm (`chess` or `spider2`) is required for prepare, calibrate, and full")

    arm_dir = args.out_dir / args.arm
    if args.stage == "prepare":
        if args.arm == "chess":
            info = prepare_chess_arm(args.bird_sqlite_dir, args.dev_json, arm_dir)
            print(
                json.dumps(
                    {
                        "arm": "chess",
                        "questions": len(info["questions"]),
                        "gold_errors": info["gold_errors"],
                        "counts": info["freeze"]["counts"],
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        info = prepare_spider2_arm(args.spider2_root, arm_dir)
        print(
            json.dumps(
                {
                    "arm": "spider2",
                    "dbs": len(info["db_ids"]),
                    "questions": len(info["questions"]),
                    "dbs_with_marts": info["dbs_with_marts"],
                    "total_marts": info["total_marts"],
                    "missing_gold_csv": info["missing_gold_csv"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if not gate_passed(args.batch1_gate):
        raise SystemExit(f"Batch 3 stopped: Batch 1 gate {args.batch1_gate} did not pass")

    if args.arm == "chess":
        if args.stage == "full":
            cal_path = arm_dir / "calibrate_records.json"
            if not cal_path.is_file():
                raise SystemExit("chess full stopped: run `--arm chess --stage calibrate` first")
            cal_rows = json.loads(cal_path.read_text(encoding="utf-8")).get("records") or []
            scored_cal = [r for r in cal_rows if r.get("status") == "scored"]
            if not scored_cal:
                raise SystemExit("chess full stopped: calibrate_records.json has no scored records")
        dest = (arm_dir / "calibrate_records.json") if args.stage == "calibrate" else FORMAL_CHESS
        items = _chess_items(arm_dir, args.stage, args.bird_sqlite_dir)
        state = asyncio.run(
            _run_chess_arm(
                items,
                dest,
                args.concurrency,
                ensure_chess(),
                question_timeout_s=args.question_timeout,
            )
        )
        print(json.dumps({"arm": "chess", "stage": args.stage, "records": len(state["records"]), "path": str(dest)}))
        return 0

    if args.stage == "calibrate":
        raise SystemExit("spider2 arm reuses BIRD-calibrated systems; run `--arm spider2 --stage full`")

    items = _spider2_items(arm_dir)
    state = asyncio.run(
        _run_spider2_arm(
            items,
            FORMAL_SPIDER2,
            args.concurrency,
            dail_upstream=ensure_dail(),
            mac_upstream=ensure_mac(),
            din_parts=load_parts(ensure_din()),
            chess_upstream=ensure_chess(),
            question_timeout_s=args.question_timeout,
        )
    )
    print(json.dumps({"arm": "spider2", "records": len(state["records"]), "path": str(FORMAL_SPIDER2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
