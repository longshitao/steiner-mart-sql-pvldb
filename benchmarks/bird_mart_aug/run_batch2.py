"""Batch 2 runner. Two arms, two machines. No model call until --stage asks for one.

Arm A is the other eight BIRD dev databases, SteinerMart versus DAIL-SQL, original
and hybrid, without evidence. Arm B is MAC-SQL and DIN-SQL on the Batch 1 three
databases, same two settings. Both refuse calibrate/full until Batch 1's pilot
gate file says pass. Scoring uses SQLite, the engine those systems already execute.

74 and 75, as checked on 2026-11-13, are Xeon 6982P-C (8 cores / 16 threads),
30Gi RAM, no swap, a 40G system disk and a 200G disk at /data. Night runs have
no production traffic, so the default concurrency is 32. Put outputs under /data.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bird_mart_aug.real_bird_batch1 import (
    BATCH1_DB_IDS,
    NEGATIVE_NOTE,
    _cell,
    build_steiner_prompt,
    catalog_from_sqlite,
    column_map,
    freeze_question_ids,
    load_bird_questions,
    snapshot_sqlite,
)
from benchmarks.bird_mart_aug.run_batch1 import (
    MODEL,
    _bag,
    complete,
    complete_with_usage,
    dail_examples,
    enrich_paper_telemetry,
    is_rate_limit,
    is_transient,
    mentions_metric,
)
from benchmarks.bird_mart_aug.run_batch1 import FEW_SHOT_K as DAIL_FEW_SHOT_K
from benchmarks.bird_mart_aug.run_bird_mart_eval import _result_matches, extract_sql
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

ARM_A_DB_IDS: tuple[str, ...] = (
    "debit_card_specializing",
    "card_games",
    "california_schools",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
    "student_club",
    "codebase_community",
)
ARM_B_DB_IDS = BATCH1_DB_IDS
FORMAL_A = ROOT / "benchmarks" / "results" / "batch2_arm_a_dail_vs_steinermart.json"
FORMAL_B = ROOT / "benchmarks" / "results" / "batch2_arm_b_mac_din.json"
FORMAL_MERGED = ROOT / "benchmarks" / "results" / "batch2_coverage_and_agents.json"
SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch2_smoke.json"
BIRD_SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch2_bird_smoke.json"
DEFAULT_OUT = ROOT / "benchmarks" / "bird_mart_aug" / "batch2_out"
BATCH1_GATE = ROOT / "benchmarks" / "bird_mart_aug" / "real_bird_out" / "pilot_gate_harness.json"
QUESTION_TIMEOUT_S = 60.0


def _resolve_endpoint() -> tuple[str, str]:
    import os
    from app.core.config import get_settings
    from tests.orm_code_graph.harness.env_bootstrap import load_agent_env

    for k in ("NO_PROXY", "no_proxy"):
        bits = {x.strip() for x in (os.environ.get(k) or "").split(",") if x.strip()}
        bits.update(("127.0.0.1", "localhost", "::1"))
        os.environ[k] = ",".join(sorted(bits))

    load_agent_env()
    settings = get_settings()
    base_url = os.environ.get("LITELLM_PROXY_BASE_URL") or settings.litellm_proxy_base_url or settings.agent_base_url
    api_key = os.environ.get("LITELLM_PROXY_API_KEY") or settings.litellm_proxy_api_key or settings.agent_api_key
    return base_url, api_key


def gate_passed(path: Path) -> bool:
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("pass"))


def execute_sqlite(path: Path, sql: str, timeout_s: float = 20.0) -> list[list[Any]]:
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    con.set_progress_handler(_expired, 10000)
    try:
        rows = con.execute(sql).fetchall()
    finally:
        con.set_progress_handler(None, 0)
        con.close()
    norm: list[list[Any]] = []
    for row in rows:
        item = []
        for value in row:
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            item.append(_cell(value))
        norm.append(item)
    return norm


def score_sqlite(
    sqlite_path: Path,
    sql: str,
    gold: list[list[Any]] | None,
    metric_names: list[str],
    gold_sql: str = "",
) -> dict[str, Any]:
    from benchmarks.bird_mart_aug.real_bird_batch1 import score_bird_official

    return score_bird_official(sqlite_path, sql, gold, metric_names, gold_sql)


def prepare_arm(sqlite_dir: Path, dev_json: Path, out_dir: Path, db_ids: tuple[str, ...]) -> dict[str, Any]:
    questions = load_bird_questions(dev_json, db_ids)
    graphs: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    from benchmarks.bird_mart_aug.real_bird_batch1 import find_sqlite

    for db_id in db_ids:
        src = find_sqlite(sqlite_dir, db_id)
        original = out_dir / f"{db_id}_original.sqlite"
        hybrid = out_dir / f"{db_id}_hybrid.sqlite"
        snapshot_sqlite(src, original, inject=False)
        graphs[db_id] = snapshot_sqlite(src, hybrid, inject=True)
        from benchmarks.bird_mart_aug.prepare_bird_orm import build_orm_duckdb

        build_orm_duckdb(original, [], [], bird_root=sqlite_dir)
        build_orm_duckdb(hybrid, graphs[db_id]["notes"], graphs[db_id]["bridges"], bird_root=sqlite_dir)
    freeze = freeze_question_ids(questions, graphs)
    for question in questions:
        try:
            question["gold_result"] = execute_sqlite(out_dir / f"{question['db_id']}_original.sqlite", question["gold_sql"])
            question["gold_error"] = ""
        except Exception as exc:
            question["gold_result"] = None
            question["gold_error"] = str(exc)
    payload = {
        "db_ids": list(db_ids),
        "questions": questions,
        "graphs": {
            db_id: {"bridges": graph["bridges"], "dual_pairs": graph["dual_pairs"], "notes": graph["notes"]}
            for db_id, graph in graphs.items()
        },
        "freeze": freeze,
        "gold_errors": sum(1 for q in questions if q.get("gold_error")),
    }
    (out_dir / "prepared.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (out_dir / "freeze_ids.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def augment_tables(tables_json: Path, prepared: dict[str, Any], out_path: Path) -> Path:
    """Official tables file plus injected metric tables, so MAC-SQL can see the marts."""
    rows = json.loads(tables_json.read_text(encoding="utf-8"))
    by_id = {row["db_id"]: json.loads(json.dumps(row)) for row in rows}
    for db_id, graph in prepared["graphs"].items():
        entry = by_id.get(db_id)
        if entry is None:
            continue
        known = set(entry["table_names_original"])
        for bridge in graph["bridges"]:
            metric = bridge["metric"]
            if metric in known:
                continue
            tidx = len(entry["table_names_original"])
            entry["table_names_original"].append(metric)
            entry["table_names"].append(metric)
            known.add(metric)
            entry.setdefault("foreign_keys", [])
            extra_names = [
                str(c["name"])
                for c in (bridge.get("extra_columns") or [])
                if isinstance(c, dict) and c.get("name")
            ]
            for col in (bridge["col_a"], bridge["col_b"], *extra_names, "metric_event_count"):
                entry["column_names_original"].append([tidx, col])
                label = col.replace("_", " ")
                if col == "metric_event_count":
                    label = f"{label}. {NEGATIVE_NOTE}"
                entry["column_names"].append([tidx, label])
                is_num = col == "metric_event_count" or col in extra_names
                entry["column_types"].append("number" if is_num else "text")
            for parent, col, parent_col in (
                (bridge["parent_a"], bridge["col_a"], bridge["parent_col_a"]),
                (bridge["parent_b"], bridge["col_b"], bridge["parent_col_b"]),
            ):
                from_idx = _column_index(entry, metric, col)
                to_idx = _column_index(entry, parent, parent_col)
                if from_idx is not None and to_idx is not None:
                    entry["foreign_keys"].append([from_idx, to_idx])
    out_path.write_text(json.dumps(list(by_id.values()), ensure_ascii=False), encoding="utf-8")
    return out_path


def _column_index(entry: dict[str, Any], table: str, column: str) -> int | None:
    try:
        tidx = entry["table_names_original"].index(table)
    except ValueError:
        return None
    for index, pair in enumerate(entry["column_names_original"]):
        if pair[0] == tidx and pair[1] == column:
            return index
    return None


def _require_gate(path: Path) -> None:
    if not gate_passed(path):
        raise SystemExit(f"Batch 2 stopped before any model call: {path} is missing or did not pass")


def _arm_a_items(out_dir: Path, *, limit_per_db: int = 0) -> list[dict[str, Any]]:
    prepared = json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))
    freeze = prepared.get("freeze") or {}
    trap_ids = set(freeze.get("trap_ids") or [])
    control_ids = set(freeze.get("control_ids") or [])
    seen_per_db: dict[str, int] = {}
    schema_cache: dict[str, str] = {}
    items = []
    for question in prepared["questions"]:
        if question.get("gold_result") is None:
            continue
        db_id = question["db_id"]
        if limit_per_db > 0:
            if seen_per_db.get(db_id, 0) >= limit_per_db:
                continue
            seen_per_db[db_id] = seen_per_db.get(db_id, 0) + 1
        qid = question["qid"]
        kind = "trap" if qid in trap_ids else ("control" if qid in control_ids else "rest")
        for setting in ("original", "hybrid"):
            sqlite_path = out_dir / f"{db_id}_{setting}.sqlite"
            notes = prepared["graphs"][db_id]["notes"] if setting == "hybrid" else []
            skey = str(sqlite_path)
            if skey not in schema_cache:
                con = sqlite3.connect(sqlite_path)
                try:
                    from benchmarks.bird_mart_aug.real_bird_batch1 import create_sqls

                    schema_cache[skey] = "\n\n".join(create_sqls(con))
                finally:
                    con.close()
            from benchmarks.bird_mart_aug.prepare_bird_orm import orm_duck_path

            orm_duck = orm_duck_path(sqlite_path)
            metrics = [bridge["metric"] for bridge in prepared["graphs"][db_id]["bridges"]]
            for system in ("dail_sql", "steinermart"):
                items.append(
                    {
                        "key": f"{setting}|{system}|{qid}",
                        "setting": setting,
                        "slice": kind,
                        "system": system,
                        "qid": qid,
                        "question_id": question["question_id"],
                        "db_id": db_id,
                        "question": question["question"],
                        "schema_sql": schema_cache[skey],
                        "notes": notes,
                        "orm_duck": str(orm_duck),
                        "sqlite": str(sqlite_path),
                        "gold_result": question["gold_result"],
                        "gold_sql": question["gold_sql"],
                        "metric_names": metrics if setting == "hybrid" else [],
                    }
                )
    return items


def _save_atomic(dest: Path, state: dict[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(dest)


async def _run_arm_a(
    items: list[dict[str, Any]],
    dest: Path,
    concurrency: int,
    upstream: Path,
    train_json: Path | None,
    dev_links: dict | None,
    prepared_examples: dict[str, list[dict[str, str]]] | None = None,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    import concurrent.futures
    from openai import AsyncOpenAI

    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=max(32, concurrency * 2))
    )
    base_url, api_key = _resolve_endpoint()
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=30.0)
    state = {"records": []}
    if dest.is_file():
        state = json.loads(dest.read_text(encoding="utf-8"))
    done = {row["key"] for row in state["records"] if row.get("status") not in {"rate_limited", "transport_error"}}
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def _eval_single(item: dict[str, Any]) -> dict[str, Any]:
        k_shot = (
            DAIL_FEW_SHOT_K
            if item["setting"] in {"original", "hybrid"} and item["system"] == "dail_sql"
            else 0
        )
        base_fields = {
            "key": item["key"],
            "setting": item["setting"],
            "slice": item.get("slice", "rest"),
            "system": item["system"],
            "qid": item["qid"],
            "db_id": item["db_id"],
            "arm": "a",
        }
        t_q0 = time.monotonic()
        if item["system"] == "dail_sql":
            prompt = assemble_prompt(
                upstream=upstream,
                schema_sql=item["schema_sql"],
                question=item["question"],
                examples=dail_examples(
                    upstream, train_json, item, k_shot, dev_links, prepared_examples
                )
                if k_shot
                else [],
                evidence=None,
                k_shot=k_shot,
                notes=item["notes"],
            )
            raw, err, ptok, ctok = await complete_with_usage(client, prompt)
            q_elapsed = time.monotonic() - t_q0
            record = dict(base_fields)
            record.update({"n_model_calls": 1, "prompt_tokens": ptok, "completion_tokens": ctok})
            if err in {"rate_limited", "transport_error"}:
                record.update({"status": err, "ex_match": None, "valid_sql": False, "error": err})
            else:
                sql = extract_sql(raw)
                scored = await asyncio.to_thread(
                    score_sqlite,
                    Path(item["sqlite"]),
                    sql,
                    item["gold_result"],
                    item["metric_names"],
                    item["gold_sql"],
                )
                record.update(scored)
                record["status"] = "scored"
                record["generated_sql"] = sql
            return enrich_paper_telemetry(
                record,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )

        from benchmarks.bird_mart_aug.run_batch1 import complete_message
        from benchmarks.bird_mart_aug.steiner_tool_loop import run_steiner_question

        trace = await run_steiner_question(client, item, complete_message=complete_message)
        q_elapsed = time.monotonic() - t_q0
        record = dict(base_fields)
        record.update(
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
            record.update(
                {
                    "status": err if err in {"rate_limited", "transport_error"} else "api_error",
                    "ex_match": None,
                    "valid_sql": False,
                    "error": err,
                }
            )
        else:
            sql = trace["generated_sql"]
            scored = await asyncio.to_thread(
                score_sqlite,
                Path(item["sqlite"]),
                sql,
                item["gold_result"],
                item["metric_names"],
                item["gold_sql"],
            )
            record.update(scored)
            if not trace["gate_ok"]:
                record["ex_match"] = False
                record["error"] = trace["gate_reason"] or record.get("error") or ""
            record["status"] = "scored"
            record["generated_sql"] = sql
        return enrich_paper_telemetry(
            record,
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
                tag = f"question_timeout_{int(round(question_timeout_s))}s"
                record = enrich_paper_telemetry(
                    {
                        "key": item["key"],
                        "setting": item["setting"],
                        "slice": item.get("slice", "rest"),
                        "system": item["system"],
                        "qid": item["qid"],
                        "db_id": item["db_id"],
                        "arm": "a",
                        "status": "scored",
                        "valid_sql": False,
                        "ex_match": None if item.get("gold_result") is None else False,
                        "trap_hit": False,
                        "gate_ok": False if item["system"] == "steinermart" else None,
                        "generated_sql": "",
                        "error": tag,
                    },
                    question_s=question_timeout_s,
                    gold_sql=str(item.get("gold_sql") or ""),
                    metric_names=item.get("metric_names") or [],
                )
            async with lock:
                state["records"] = [row for row in state["records"] if row.get("key") != record["key"]]
                state["records"].append(record)
                if record.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(record["key"])
                _save_atomic(dest, state)
                if len(done) % 40 == 0 or len(done) == len(items):
                    print(f"[arm-a progress] {len(done)}/{len(items)} completed", flush=True)

    await asyncio.gather(*[_one(item) for item in items])
    return state


class ModelCallFailed(RuntimeError):
    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


_THREAD = threading.local()


def _thread_model(base_url: str, api_key: str, prompt: str) -> str:
    from openai import OpenAI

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
                max_tokens=2048,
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
            return (resp.choices[0].message.content or "")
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


def _run_mac_tracked(
    mac_upstream: Path,
    *,
    sqlite_root: Path,
    tables_json: Path,
    db_id: str,
    question: str,
    evidence: str,
    base_url: str,
    api_key: str,
    timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    _THREAD.usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    _THREAD.deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    try:
        res = mac_run_detailed(
            mac_upstream,
            sqlite_root=sqlite_root,
            tables_json=tables_json,
            db_id=db_id,
            question=question,
            evidence=evidence,
            call_model=lambda prompt, **_kw: _thread_model(base_url, api_key, prompt),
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


def _run_din_tracked(
    din_parts: dict[str, Any],
    *,
    question: str,
    schema: str,
    columns_descriptions: str,
    hint: str,
    base_url: str,
    api_key: str,
    timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    _THREAD.usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    _THREAD.deadline = time.monotonic() + timeout_s
    t0 = time.monotonic()
    try:
        res = din_answer(
            din_parts,
            question=question,
            schema=schema,
            columns_descriptions=columns_descriptions,
            hint=hint,
            call_model=lambda prompt: _thread_model(base_url, api_key, prompt),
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


async def _run_arm_b(
    items: list[dict[str, Any]],
    dest: Path,
    concurrency: int,
    mac_upstream: Path,
    din_parts: dict[str, Any],
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    import concurrent.futures

    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=max(32, concurrency * 2))
    )
    base_url, api_key = _resolve_endpoint()
    state = {"records": []}
    if dest.is_file():
        state = json.loads(dest.read_text(encoding="utf-8"))
    done = {row["key"] for row in state["records"] if row.get("status") not in {"rate_limited", "transport_error"}}
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    seen_roots: set[tuple[str, str]] = set()
    for item in items:
        if item["system"] == "mac_sql":
            rk = (item["mac_root"], item["tables_json"])
            if rk not in seen_roots:
                seen_roots.add(rk)
                await asyncio.to_thread(
                    warmup_mac_db_infos,
                    mac_upstream,
                    sqlite_root=Path(item["mac_root"]),
                    tables_json=Path(item["tables_json"]),
                )

    async def _eval_single(item: dict[str, Any]) -> dict[str, Any]:
        evidence = item["evidence"] if item["stage"] == "calibrate" else ""
        base_fields = {
            "key": item["key"],
            "setting": item["setting"],
            "slice": item.get("slice", "rest"),
            "system": item["system"],
            "qid": item["qid"],
            "db_id": item["db_id"],
            "arm": "b",
            "stage": item["stage"],
        }
        t_q0 = time.monotonic()
        try:
            if item["system"] == "mac_sql":
                detail = await asyncio.to_thread(
                    _run_mac_tracked,
                    mac_upstream,
                    sqlite_root=Path(item["mac_root"]),
                    tables_json=Path(item["tables_json"]),
                    db_id=item["db_id"],
                    question=item["question"],
                    evidence=evidence,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=question_timeout_s,
                )
            else:
                detail = await asyncio.to_thread(
                    _run_din_tracked,
                    din_parts,
                    question=item["question"],
                    schema=item["din_schema"],
                    columns_descriptions=item["descriptions"],
                    hint=evidence,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=question_timeout_s,
                )
            q_elapsed = float(detail.get("elapsed_s") or (time.monotonic() - t_q0))
        except TimeoutError:
            raise asyncio.TimeoutError(f"question_timeout_{int(round(question_timeout_s))}s")
        except ModelCallFailed as exc:
            record = dict(base_fields)
            record.update({"status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind})
            return record
        except Exception as exc:
            q_elapsed = time.monotonic() - t_q0
            record = dict(base_fields)
            record.update(
                {
                    "status": "scored",
                    "valid_sql": False,
                    "ex_match": None if item.get("gold_result") is None else False,
                    "trap_hit": False,
                    "generated_sql": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return enrich_paper_telemetry(
                record,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )
        sql = str(detail.get("sql") or "")
        calls = int(detail.get("n_model_calls") or detail.get("calls") or 1)
        record = dict(base_fields)
        record.update(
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
                "descriptions_missing": item["descriptions_missing"],
            }
        )
        scored_sql = extract_sql(sql) if item["system"] == "din_sql" else sql
        scored = await asyncio.to_thread(
            score_sqlite,
            Path(item["sqlite"]),
            scored_sql,
            item["gold_result"],
            item["metric_names"],
            item["gold_sql"],
        )
        record.update(scored)
        record["status"] = "scored"
        record["generated_sql"] = scored_sql
        return enrich_paper_telemetry(
            record,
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
                tag = f"question_timeout_{int(round(question_timeout_s))}s"
                record = enrich_paper_telemetry(
                    {
                        "key": item["key"],
                        "setting": item["setting"],
                        "slice": item.get("slice", "rest"),
                        "system": item["system"],
                        "qid": item["qid"],
                        "db_id": item["db_id"],
                        "arm": "b",
                        "stage": item["stage"],
                        "status": "scored",
                        "valid_sql": False,
                        "ex_match": None if item.get("gold_result") is None else False,
                        "trap_hit": False,
                        "generated_sql": "",
                        "error": tag,
                    },
                    question_s=question_timeout_s,
                    gold_sql=str(item.get("gold_sql") or ""),
                    metric_names=item.get("metric_names") or [],
                )
            async with lock:
                state["records"] = [row for row in state["records"] if row.get("key") != record["key"]]
                state["records"].append(record)
                if record.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(record["key"])
                _save_atomic(dest, state)
                if len(done) % 40 == 0 or len(done) == len(items):
                    print(f"[arm-b progress] {len(done)}/{len(items)} completed", flush=True)

    await asyncio.gather(*[_one(item) for item in items])
    return state


def _arm_b_items(out_dir: Path, stage: str, bird_root: Path | None, *, limit_per_db: int = 0) -> list[dict[str, Any]]:
    prepared = json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))
    freeze = prepared.get("freeze") or {}
    trap_ids = set(freeze.get("trap_ids") or [])
    control_ids = set(freeze.get("control_ids") or [])
    settings = ("original",) if stage == "calibrate" else ("original", "hybrid")
    for setting in settings:
        mac_root = out_dir / f"mac_{setting}"
        for db_id in prepared["graphs"]:
            link_database(out_dir / f"{db_id}_{setting}.sqlite", mac_root, db_id)
    schema_cache: dict[str, str] = {}
    seen_per_db: dict[str, int] = {}
    items = []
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
        settings = ("original",) if stage == "calibrate" else ("original", "hybrid")
        for setting in settings:
            sqlite_path = out_dir / f"{db_id}_{setting}.sqlite"
            mac_root = out_dir / f"mac_{setting}"
            cache_key = str(sqlite_path)
            if cache_key not in schema_cache:
                schema_cache[cache_key] = schema_with_samples(sqlite_path)
            desc_dir = None
            if bird_root is not None:
                for candidate in (
                    bird_root / "dev_databases" / db_id / "database_description",
                    bird_root / db_id / "database_description",
                ):
                    if candidate.is_dir():
                        desc_dir = candidate
                        break
            metrics = [bridge["metric"] for bridge in prepared["graphs"][db_id]["bridges"]]
            descriptions = column_descriptions(desc_dir)
            if setting == "hybrid":
                extra = [
                    f"{note['table']}.{note['column']}: {note['note']}"
                    for note in prepared["graphs"][db_id]["notes"]
                ]
                if extra:
                    descriptions = (descriptions + "\n" if descriptions else "") + "\n".join(extra)
            for system in ("mac_sql", "din_sql"):
                items.append(
                    {
                        "key": f"{stage}|{setting}|{system}|{qid}",
                        "stage": stage,
                        "setting": setting,
                        "slice": kind,
                        "system": system,
                        "qid": qid,
                        "db_id": db_id,
                        "question": question["question"],
                        "evidence": question.get("evidence") or "",
                        "sqlite": str(sqlite_path),
                        "mac_root": str(mac_root),
                        "tables_json": str(out_dir / ("tables_hybrid.json" if setting == "hybrid" else "tables_original.json")),
                        "din_schema": schema_cache[cache_key],
                        "descriptions": descriptions,
                        "descriptions_missing": desc_dir is None,
                        "gold_result": question["gold_result"],
                        "gold_sql": question["gold_sql"],
                        "metric_names": metrics if setting == "hybrid" else [],
                    }
                )
    return items


def prepare_smoke_db(out_dir: Path) -> dict[str, Any]:
    """One-table SQLite used only to prove the four Batch 2 callers reach the model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "smoke.sqlite"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE account (account_id INTEGER PRIMARY KEY, district_id INTEGER)")
    con.executemany("INSERT INTO account VALUES (?, ?)", [(1, 10), (2, 10)])
    con.commit()
    con.close()
    tables = {
        "db_id": "smoke",
        "table_names_original": ["account"],
        "table_names": ["account"],
        "column_names_original": [[-1, "*"], [0, "account_id"], [0, "district_id"]],
        "column_names": [[-1, "*"], [0, "account id"], [0, "district id"]],
        "column_types": ["text", "number", "number"],
        "primary_keys": [1],
        "foreign_keys": [],
    }
    tables_path = out_dir / "tables.json"
    tables_path.write_text(json.dumps([tables], ensure_ascii=False), encoding="utf-8")
    gold_sql = "SELECT COUNT(*) FROM account"
    return {
        "db_id": "smoke",
        "question": "How many rows are in account?",
        "sqlite": db,
        "tables_json": tables_path,
        "gold_sql": gold_sql,
        "gold_result": execute_sqlite(db, gold_sql),
    }


async def run_smoke(out_dir: Path) -> dict[str, Any]:
    """Four calls on the toy database. Does not read the pilot gate or the formal files."""
    from openai import AsyncOpenAI

    case = prepare_smoke_db(out_dir / "smoke")
    dail_upstream = ensure_dail()
    mac_upstream = ensure_mac()
    din_parts = load_parts(ensure_din())
    con = sqlite3.connect(case["sqlite"])
    try:
        columns = column_map(con)
        from benchmarks.bird_mart_aug.real_bird_batch1 import create_sqls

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
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=30.0)
    records = []

    async def _score(system: str, sql: str, calls: int) -> None:
        scored = score_sqlite(
            case["sqlite"],
            extract_sql(sql) if system == "din_sql" else sql,
            case["gold_result"],
            [],
            case["gold_sql"],
        )
        records.append({"key": f"smoke|{system}", "stage": "smoke", "system": system, "calls": calls, "generated_sql": sql, **scored, "status": "scored"})

    for system, prompt in (("dail_sql", dail_prompt), ("steinermart", steiner_prompt)):
        raw, err = await complete(client, prompt)
        if err in {"rate_limited", "transport_error"}:
            records.append({"key": f"smoke|{system}", "stage": "smoke", "system": system, "status": err, "ex_match": None, "valid_sql": False, "error": err})
            continue
        await _score(system, extract_sql(raw), 1)

    def _call(prompt: str, **_kwargs: Any) -> str:
        return _thread_model(base_url, api_key, prompt)

    try:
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
    except ModelCallFailed as exc:
        records.append({"key": "smoke|mac_sql", "stage": "smoke", "system": "mac_sql", "status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind})
    except Exception as exc:
        records.append({"key": "smoke|mac_sql", "stage": "smoke", "system": "mac_sql", "status": "error", "ex_match": None, "valid_sql": False, "error": f"{type(exc).__name__}: {exc}"})
    else:
        await _score("mac_sql", mac_sql, 1)
    try:
        din = await asyncio.to_thread(
            din_answer,
            din_parts,
            question=case["question"],
            schema=schema_with_samples(case["sqlite"]),
            columns_descriptions="",
            hint="",
            call_model=_call,
        )
    except ModelCallFailed as exc:
        records.append({"key": "smoke|din_sql", "stage": "smoke", "system": "din_sql", "status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind})
    else:
        await _score("din_sql", din["sql"], din["calls"])
    payload = {"records": records, "question": case["question"], "gold_sql": case["gold_sql"]}
    SMOKE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SMOKE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


async def run_bird_smoke(
    out_dir: Path,
    *,
    concurrency: int,
    bird_sqlite_dir: Path | None,
    examples_json: Path | None,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    """Real prepared-BIRD smoke across Arm A (8 DBs x 1q) and Arm B (3 DBs x 2q). Does not touch formal files."""
    arm_a_dir = out_dir / "a"
    arm_b_dir = out_dir / "b"
    if not (arm_a_dir / "prepared.json").is_file() or not (arm_b_dir / "prepared.json").is_file():
        raise SystemExit("bird-smoke requires both --arm a --stage prepare and --arm b --stage prepare first")
    if examples_json is None or not examples_json.is_file():
        raise SystemExit("bird-smoke requires --examples-json covering the Arm A BIRD dev databases")

    prepared_examples = json.loads(examples_json.read_text(encoding="utf-8"))
    dail_upstream = ensure_dail()
    mac_upstream = ensure_mac()
    din_parts = load_parts(ensure_din())

    tmp_a = out_dir / "_bird_smoke_arm_a.json"
    tmp_b = out_dir / "_bird_smoke_arm_b.json"
    for p in (tmp_a, tmp_b):
        if p.exists():
            p.unlink()

    a_items = _arm_a_items(arm_a_dir, limit_per_db=1)
    for it in a_items:
        it["key"] = "bird-smoke|a|" + it["key"]
    b_items = _arm_b_items(arm_b_dir, "bird-smoke", bird_sqlite_dir, limit_per_db=2)

    state_a, state_b = await asyncio.gather(
        _run_arm_a(
            a_items,
            tmp_a,
            concurrency,
            dail_upstream,
            None,
            None,
            prepared_examples=prepared_examples,
            question_timeout_s=question_timeout_s,
        ),
        _run_arm_b(
            b_items,
            tmp_b,
            concurrency,
            mac_upstream,
            din_parts,
            question_timeout_s=question_timeout_s,
        ),
    )
    payload = {
        "arm_a_records": state_a["records"],
        "arm_b_records": state_b["records"],
        "records": list(state_a["records"]) + list(state_b["records"]),
    }
    BIRD_SMOKE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BIRD_SMOKE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def merge_results(arm_a: Path, arm_b: Path, dest: Path) -> dict[str, Any]:
    """Join the two server files into the single paper artifact. No model calls."""
    left = json.loads(arm_a.read_text(encoding="utf-8"))
    right = json.loads(arm_b.read_text(encoding="utf-8"))
    payload = {
        "arm_a": left,
        "arm_b": right,
        "records": list(left.get("records") or []) + list(right.get("records") or []),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("a", "b"))
    parser.add_argument("--stage", required=True, choices=("prepare", "calibrate", "full", "merge", "smoke", "bird-smoke"))
    parser.add_argument("--bird-sqlite-dir", type=Path)
    parser.add_argument("--dev-json", type=Path)
    parser.add_argument("--tables-json", type=Path)
    parser.add_argument("--train-json", type=Path)
    parser.add_argument("--dev-link-json", type=Path)
    parser.add_argument("--examples-json", type=Path)
    parser.add_argument("--batch1-gate", type=Path, default=BATCH1_GATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--question-timeout", type=float, default=QUESTION_TIMEOUT_S)
    args = parser.parse_args()
    if args.stage == "smoke":
        payload = asyncio.run(run_smoke(args.out_dir))
        brief = [
            {"system": row["system"], "status": row.get("status"), "valid_sql": row.get("valid_sql"), "ex_match": row.get("ex_match")}
            for row in payload["records"]
        ]
        print(json.dumps({"path": str(SMOKE_PATH), "records": brief}, ensure_ascii=False))
        failed = [row for row in payload["records"] if row.get("status") != "scored" or not row.get("valid_sql")]
        return 0 if not failed else 2
    if args.stage == "bird-smoke":
        _require_gate(args.batch1_gate)
        payload = asyncio.run(
            run_bird_smoke(
                args.out_dir,
                concurrency=args.concurrency,
                bird_sqlite_dir=args.bird_sqlite_dir,
                examples_json=args.examples_json,
                question_timeout_s=args.question_timeout,
            )
        )
        print(json.dumps({"path": str(BIRD_SMOKE_PATH), "records": len(payload["records"])}, ensure_ascii=False))
        return 0
    if args.stage == "merge":
        if not FORMAL_A.is_file() or not FORMAL_B.is_file():
            raise SystemExit("merge needs both arm result files")
        payload = merge_results(FORMAL_A, FORMAL_B, FORMAL_MERGED)
        print(json.dumps({"records": len(payload["records"]), "path": str(FORMAL_MERGED)}, ensure_ascii=False))
        return 0
    if args.arm is None:
        parser.error("--arm is required for prepare, calibrate, and full")
    if N_SAMPLES != 1 or TEMPERATURE != 0.0 or USE_GOLD_SCHEMA:
        raise SystemExit("Batch 2 keeps one sample and leaves MAC-SQL gold schema off")
    if args.arm == "a" and args.stage == "calibrate":
        raise SystemExit("arm A has no with-evidence calibration")
    out_dir = args.out_dir / args.arm
    if args.stage == "prepare":
        if args.bird_sqlite_dir is None or args.dev_json is None:
            parser.error("prepare requires --bird-sqlite-dir and --dev-json")
        db_ids = ARM_A_DB_IDS if args.arm == "a" else ARM_B_DB_IDS
        info = prepare_arm(args.bird_sqlite_dir, args.dev_json, out_dir, db_ids)
        if args.arm == "b":
            if args.tables_json is None:
                parser.error("arm B prepare requires --tables-json")
            raw = json.loads(args.tables_json.read_text(encoding="utf-8"))
            kept = [row for row in raw if row.get("db_id") in info["graphs"]]
            (out_dir / "tables_original.json").write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
            augment_tables(out_dir / "tables_original.json", info, out_dir / "tables_hybrid.json")
        print(
            json.dumps(
                {
                    "questions": len(info["questions"]),
                    "gold_errors": info["gold_errors"],
                    "counts": info["freeze"]["counts"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    _require_gate(args.batch1_gate)
    if args.arm == "a":
        items = _arm_a_items(out_dir)
        upstream = ensure_dail()
        dev_links = None
        prepared_examples = None
        if any(item["system"] == "dail_sql" and item["setting"] in {"original", "hybrid"} for item in items):
            sample = next(item for item in items if item["system"] == "dail_sql" and item["setting"] in {"original", "hybrid"})
            if args.examples_json is not None:
                loaded = json.loads(args.examples_json.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise SystemExit(f"{args.examples_json} is not a map of question id to examples")
                prepared_examples = loaded
                dail_examples(upstream, None, sample, DAIL_FEW_SHOT_K, prepared_examples=prepared_examples)
            elif args.train_json is None or args.dev_link_json is None:
                raise SystemExit(
                    "arm A original DAIL-SQL needs --examples-json, or --train-json and --dev-link-json"
                )
            else:
                dev_links = {}
                for row in json.loads(args.dev_link_json.read_text(encoding="utf-8")):
                    db_id = str(row.get("db_id"))
                    dev_links[(db_id, str(row.get("question")))] = row
                    if row.get("question_id") is not None:
                        dev_links[(db_id, f"id:{row['question_id']}")] = row
                dail_examples(upstream, args.train_json, sample, DAIL_FEW_SHOT_K, dev_links)
        state = asyncio.run(
            _run_arm_a(
                items,
                FORMAL_A,
                args.concurrency,
                upstream,
                args.train_json,
                dev_links,
                prepared_examples=prepared_examples,
                question_timeout_s=args.question_timeout,
            )
        )
        print(json.dumps({"records": len(state["records"]), "path": str(FORMAL_A)}, ensure_ascii=False))
        return 0
    if args.stage == "full":
        calibrate = out_dir / "calibrate_records.json"
        if not calibrate.is_file():
            raise SystemExit("arm B full stopped: run --stage calibrate first")
        rows = json.loads(calibrate.read_text(encoding="utf-8")).get("records") or []
        if not any(row.get("status") == "scored" for row in rows):
            raise SystemExit("arm B full stopped: calibrate has no scored records")
    dest = out_dir / "calibrate_records.json" if args.stage == "calibrate" else FORMAL_B
    items = _arm_b_items(out_dir, args.stage, args.bird_sqlite_dir)
    if not (out_dir / "tables_original.json").is_file():
        raise SystemExit("arm B needs tables_original.json from prepare")
    mac_upstream = ensure_mac()
    din_upstream = ensure_din()
    state = asyncio.run(
        _run_arm_b(
            items,
            dest,
            args.concurrency,
            mac_upstream,
            load_parts(din_upstream),
            question_timeout_s=args.question_timeout,
        )
    )
    print(json.dumps({"records": len(state["records"]), "path": str(dest)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
