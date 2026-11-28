"""Batch 1 runner. LLM stages run only when this file is invoked with --stage.

prepare builds snapshots and freezes ids. smoke, calibrate, pilot, and full call
DeepSeek through the local LiteLLM alias. Rate-limit exhaustions are not scored
as execution misses. full refuses to start unless the pilot gate passed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bird_mart_aug.build_bird_hybrid_db import QUERIES_JSON_PATH, _norm_rows
from benchmarks.bird_mart_aug.prepare_bird_orm import build_orm_duckdb, orm_duck_path
from benchmarks.bird_mart_aug.real_bird_batch1 import (
    BATCH1_DB_IDS,
    _cell,
    create_sqls,
    execute_sqlite,
    find_sqlite,
    freeze_question_ids,
    gold_tables,
    load_bird_questions,
    score_bird_official,
    snapshot_sqlite,
)
from benchmarks.bird_mart_aug.steiner_tool_loop import run_steiner_question
from benchmarks.bird_mart_aug.run_bird_mart_eval import _result_matches, extract_sql
from benchmarks.external_baselines.dail_sql.adapter import (
    FEW_SHOT_K,
    N_SAMPLES,
    TEMPERATURE,
    UpstreamPreprocessRequired,
    append_notes,
    assemble_prompt,
    ensure_upstream,
    select_few_shot,
)

FORMAL_PATH = ROOT / "benchmarks" / "results" / "batch1_deepseek_dail_vs_steinermart.json"
SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch1_smoke.json"
BIRD_SMOKE_PATH = ROOT / "benchmarks" / "results" / "batch1_bird_smoke.json"
DEFAULT_OUT = ROOT / "benchmarks" / "bird_mart_aug" / "real_bird_out"
HARNESS_PILOT = "pilot_records_harness.json"
HARNESS_GATE = "pilot_gate_harness.json"
MODEL = "deepseek-flash"
QUESTION_TIMEOUT_S = 60.0


def enrich_paper_telemetry(
    record: dict[str, Any],
    *,
    question_s: float,
    gold_sql: str = "",
    metric_names: list[str] | None = None,
) -> dict[str, Any]:
    """Attach the complete PVLDB paper telemetry suite uniformly across all systems."""
    metrics = list(metric_names or [])
    q_sec = round(max(0.0, float(question_s)), 3)
    ex_ok = record.get("ex_match") is True

    raw_sql = str(record.get("generated_sql") or "").strip()
    sql_hist = list(record.get("sql_history") or [])
    if raw_sql and (not sql_hist or " ".join(str(sql_hist[-1]).split()) != " ".join(raw_sql.split())):
        sql_hist.append(raw_sql)
    versions: list[str] = []
    for cand in sql_hist:
        norm = " ".join(str(cand).split())
        if norm and (not versions or versions[-1] != norm):
            versions.append(norm)

    sql_versions = int(record.get("sql_versions") if record.get("sql_versions") is not None else len(versions))
    sql_rewrites = int(
        record.get("sql_rewrites")
        if record.get("sql_rewrites") is not None
        else max(0, sql_versions - 1)
    )
    sql_attempts = int(
        record.get("sql_attempts")
        if record.get("sql_attempts") is not None
        else max(len(versions), 1 if raw_sql else 0)
    )
    ptok = int(record.get("prompt_tokens") or 0)
    ctok = int(record.get("completion_tokens") or 0)
    calls = int(record.get("n_model_calls") or record.get("calls") or (1 if raw_sql or record.get("status") == "scored" else 0))

    g_tbls = gold_tables(gold_sql or "")
    g_fold = {t.lower() for t in g_tbls}
    linked_raw = (
        record.get("linked_tables")
        or record.get("hit_tables")
        or gold_tables(raw_sql)
    )
    l_fold = {str(t).lower() for t in linked_raw if t and not str(t).lower().startswith("metric_")}
    schema_recall = round(len(l_fold & g_fold) / len(g_fold), 4) if g_fold else 1.0

    record["question_s"] = q_sec
    record["sla30_ok"] = bool(ex_ok and q_sec <= 30.0)
    record["oneshot_ok"] = bool(ex_ok and sql_rewrites == 0)
    record["sql_attempts"] = sql_attempts
    record["sql_versions"] = sql_versions
    record["sql_rewrites"] = sql_rewrites
    record["n_model_calls"] = calls
    record["prompt_tokens"] = ptok
    record["completion_tokens"] = ctok
    record["total_tokens"] = ptok + ctok
    record["gold_tables"] = g_tbls
    record["schema_recall"] = schema_recall
    record["any_attempt_trap_hit"] = bool(record.get("trap_hit")) or any(
        mentions_metric(str(s), metrics) for s in versions
    )

    if record.get("system") == "steinermart":
        gate_ok = bool(record.get("gate_ok", False))
        record["gate_violation"] = not gate_ok
        record.setdefault("gate_reject_count", 0)
        record.setdefault("fanout_detected", False)
        top1_tbls = record.get("search_top1_tables") or []
        record["neg_trap_in_search_top1"] = any(
            str(t).lower().startswith("metric_") for t in top1_tbls
        )
        if len(g_fold) >= 2:
            c_seeds = {str(t).lower() for t in (record.get("closure_seeds") or [])}
            c_tbls = {str(t).lower() for t in (record.get("closure_tables") or [])}
            record["seed_recall"] = round(len(c_seeds & g_fold) / len(g_fold), 4)
            record["jc_em"] = bool(
                g_fold <= c_tbls and not any(t.startswith("metric_") for t in c_tbls)
            )
        else:
            record["seed_recall"] = None
            record["jc_em"] = None
    else:
        record.setdefault("gate_ok", None)
        record["gate_violation"] = False
    return record


def build_timeout_record(item: dict[str, Any], timeout_s: float = QUESTION_TIMEOUT_S) -> dict[str, Any]:
    tag = f"question_timeout_{int(round(timeout_s))}s"
    record: dict[str, Any] = {
        "key": item["key"],
        "stage": item.get("stage", "full"),
        "setting": item["setting"],
        "slice": item.get("slice", "rest"),
        "system": item["system"],
        "qid": item["qid"],
        "db_id": item["db_id"],
        "status": "scored",
        "valid_sql": False,
        "ex_match": None if item.get("gold_result") is None else False,
        "trap_hit": False,
        "generated_sql": "",
        "error": tag,
    }
    if item.get("system") == "steinermart" and item.get("stage", "full") in {"bird-smoke", "pilot", "full"}:
        record.update(
            {
                "closure_status": "timeout",
                "gate_ok": False,
                "gate_reason": tag,
                "search_queries": [],
                "hit_tables": [],
                "called_tools": [],
                "sql_attempts": 0,
                "sql_versions": 0,
                "sql_rewrites": 0,
                "n_model_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        )
    return enrich_paper_telemetry(
        record,
        question_s=timeout_s,
        gold_sql=str(item.get("gold_sql") or ""),
        metric_names=item.get("metric_names") or [],
    )


def is_rate_limit(exc: BaseException) -> bool:
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    blob = (type(exc).__name__ + " " + str(exc)).lower()
    return "ratelimit" in blob or "too many requests" in blob or "error code: 429" in blob


def is_transient(exc: BaseException) -> bool:
    if is_rate_limit(exc):
        return True
    blob = (type(exc).__name__ + " " + str(exc)).lower()
    return any(
        token in blob
        for token in ("timeout", "timed out", "connection", "502", "503", "504", "temporarily")
    )


def pilot_decision(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _slice(setting: str, kind: str, system: str) -> dict[str, dict[str, Any]]:
        return {
            row["qid"]: row
            for row in records
            if row.get("setting") == setting
            and row.get("slice") == kind
            and row.get("system") == system
            and isinstance(row.get("ex_match"), bool)
        }

    def _paired(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        return [(left[qid], right[qid]) for qid in sorted(left) if qid in right]

    original = _paired(_slice("original", "control", "steinermart"), _slice("original", "control", "dail_sql"))
    hybrid = _paired(_slice("hybrid", "trap", "steinermart"), _slice("hybrid", "trap", "dail_sql"))
    reasons: list[str] = []
    if min(len(original), len(hybrid)) < 8:
        reasons.append("fewer than 8 paired scored questions in a gate slice")
    s_hit = sum(1 for s, _d in original if s["ex_match"])
    d_hit = sum(1 for _s, d in original if d["ex_match"])
    behind = d_hit - s_hit
    if original and behind > 2 and (s_hit / len(original)) < (d_hit / len(original)) - 0.10:
        reasons.append("original control slice trails by more than 10 points and more than 2 questions")
    hs = sum(1 for s, _d in hybrid if s["ex_match"])
    hd = sum(1 for _s, d in hybrid if d["ex_match"])
    steiner_traps = sum(1 for s, _d in hybrid if s.get("trap_hit"))
    dail_traps = sum(1 for _s, d in hybrid if d.get("trap_hit"))
    trap_worse = (steiner_traps > 0) if dail_traps == 0 else (steiner_traps >= dail_traps)
    if (hs - hd) < 3 or trap_worse:
        reasons.append("hybrid trap slice is not ahead by at least 3 questions with fewer/zero trap hits")
    return {
        "pass": not reasons,
        "reasons": reasons,
        "original_control_hits": [s_hit, len(original), d_hit, len(original)],
        "hybrid_trap_hits": [hs, len(hybrid), hd, len(hybrid)],
        "hybrid_trap_flags": [steiner_traps, dail_traps],
    }


def prepare(sqlite_dir: Path, dev_json: Path, out_dir: Path) -> dict[str, Any]:
    questions = load_bird_questions(dev_json)
    graphs: dict[str, dict[str, Any]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for db_id in BATCH1_DB_IDS:
        src = find_sqlite(sqlite_dir, db_id)
        original = out_dir / f"{db_id}_original.sqlite"
        hybrid = out_dir / f"{db_id}_hybrid.sqlite"
        snapshot_sqlite(src, original, inject=False)
        graphs[db_id] = snapshot_sqlite(src, hybrid, inject=True)
        build_orm_duckdb(original, [], [], bird_root=sqlite_dir)
        build_orm_duckdb(hybrid, graphs[db_id]["notes"], graphs[db_id]["bridges"], bird_root=sqlite_dir)
    freeze = freeze_question_ids(questions, graphs)
    for question in questions:
        sqlite_path = out_dir / f"{question['db_id']}_original.sqlite"
        try:
            question["gold_result"] = execute_sqlite(sqlite_path, question["gold_sql"])
            question["gold_error"] = ""
        except Exception as exc:
            question["gold_result"] = None
            question["gold_error"] = str(exc)
    payload = {
        "questions": questions,
        "graphs": {
            db_id: {
                "bridges": graph["bridges"],
                "dual_pairs": graph["dual_pairs"],
                "notes": graph["notes"],
            }
            for db_id, graph in graphs.items()
        },
        "freeze": freeze,
    }
    (out_dir / "batch1_prepared.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (out_dir / "freeze_ids.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def schema_text(sqlite_path: Path) -> str:
    con = sqlite3.connect(sqlite_path)
    try:
        return "\n\n".join(create_sqls(con))
    finally:
        con.close()


def mentions_metric(sql: str, metric_names: list[str]) -> bool:
    for name in metric_names:
        if re.search(rf"(?i)(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", sql):
            return True
    return False


def _bag(rows: list[list[Any]]) -> list[list[Any]]:
    def _key(row: list[Any]) -> tuple[Any, ...]:
        keyed: list[Any] = []
        for value in row:
            if value is None or isinstance(value, bool):
                keyed.append((0, "" if value is None else str(value)))
            elif isinstance(value, (int, float)):
                keyed.append((1, round(float(value), 4)))
            else:
                keyed.append((2, str(value).strip()))
        return tuple(keyed)

    return sorted(rows, key=_key)


def score_sql(
    duck_path: Path,
    sql: str,
    gold: list[list[Any]] | None,
    metric_names: list[str],
    gold_sql: str = "",
) -> dict[str, Any]:
    if duck_path.suffix == ".sqlite":
        return score_bird_official(duck_path, sql, gold, metric_names, gold_sql)
    trap_hit = mentions_metric(sql, metric_names) if sql else False
    if not sql:
        return {
            "valid_sql": False,
            "ex_match": None if gold is None else False,
            "trap_hit": False,
            "error": "empty_sql",
        }
    try:
        import duckdb

        con = duckdb.connect(str(duck_path), read_only=True)
        try:
            raw = [[_cell(value) for value in row] for row in con.execute(sql).fetchall()]
        finally:
            con.close()
    except Exception as exc:
        return {
            "valid_sql": False,
            "ex_match": None if gold is None else False,
            "trap_hit": trap_hit,
            "error": str(exc),
        }
    if gold is None:
        return {"valid_sql": True, "ex_match": None, "trap_hit": trap_hit, "error": "gold_failed"}
    actual = _norm_rows(raw)
    expected = gold
    if not re.search(r"(?i)\border\s+by\b", gold_sql or ""):
        actual = _bag(actual)
        expected = _bag(list(gold))
    return {
        "valid_sql": True,
        "ex_match": _result_matches(actual, expected),
        "trap_hit": trap_hit,
        "error": "",
    }


async def complete_message(
    client: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[Any, str]:
    delay = 1.0
    last = ""
    for attempt in range(6):
        try:
            kwargs: dict[str, Any] = {
                "model": MODEL,
                "messages": messages,
                "temperature": TEMPERATURE,
                "max_tokens": 2048,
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


async def complete_with_usage(client: Any, prompt: str) -> tuple[str, str, int, int]:
    resp, err = await complete_message(client, [{"role": "user", "content": prompt}])
    if err or resp is None:
        return "", err, 0, 0
    usage = getattr(resp, "usage", None)
    ptok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    ctok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    return (resp.choices[0].message.content or ""), "", ptok, ctok


async def complete(client: Any, prompt: str) -> tuple[str, str]:
    text, err, _ptok, _ctok = await complete_with_usage(client, prompt)
    return text, err


_TRAIN_ROWS: dict[str, list[dict[str, Any]]] = {}


def dail_k_shot_for_item(item: dict[str, Any]) -> int:
    """Return official 5-shot k for DAIL-SQL across BOTH original and hybrid BIRD settings."""
    if (
        item.get("system") == "dail_sql"
        and item.get("stage") in {"bird-smoke", "pilot", "full"}
        and item.get("setting") in {"original", "hybrid"}
    ):
        return FEW_SHOT_K
    return 0


def dail_examples(
    upstream: Path,
    train_json: Path | None,
    target: dict[str, Any],
    k_shot: int,
    dev_links: dict[tuple[str, str], dict[str, Any]] | None = None,
    prepared_examples: dict[str, list[dict[str, str]]] | None = None,
) -> list[dict[str, str]]:
    if k_shot <= 0:
        return []
    if prepared_examples is not None:
        key = f"{target.get('db_id')}:{target.get('question_id')}"
        chosen = prepared_examples.get(key)
        if not chosen:
            raise UpstreamPreprocessRequired(
                f"no official few-shot examples for {key}. "
                "Regenerate them with prepare_examples.py in the dail-sql environment."
            )
        return chosen
    if train_json is None or dev_links is None:
        raise UpstreamPreprocessRequired(
            "original-BIRD few-shot requires --train-json and --dev-link-json from DAIL-SQL data_preprocess.py"
        )
    key = str(train_json.resolve())
    rows = _TRAIN_ROWS.get(key)
    if rows is None:
        loaded = json.loads(train_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise UpstreamPreprocessRequired(f"{train_json} is not a train-row list")
        rows = loaded
        _TRAIN_ROWS[key] = rows
    linked = dev_links.get((str(target.get("db_id")), str(target.get("question"))))
    qid = target.get("question_id")
    if linked is None and qid is not None:
        linked = dev_links.get((str(target.get("db_id")), f"id:{qid}"))
    if linked is None:
        raise UpstreamPreprocessRequired(
            f"no preprocessed dev row for {target.get('db_id')} question {target.get('question')!r}"
        )
    chosen = select_few_shot(upstream, rows, linked, k_shot)
    return [{"question": row["question"], "query": row.get("query") or row.get("SQL")} for row in chosen]


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"records": []}
    return json.loads(path.read_text(encoding="utf-8"))


def seed_harness_records(dest: Path, legacy: Path) -> None:
    """Copy already scored original-setting DAIL-SQL rows. Do not copy legacy hybrid/SteinerMart."""
    if dest.is_file():
        return
    records: list[dict[str, Any]] = []
    if legacy.is_file():
        loaded = json.loads(legacy.read_text(encoding="utf-8"))
        records = [
            row
            for row in loaded.get("records", [])
            if row.get("system") == "dail_sql" and row.get("setting") == "original"
        ]
    save_state(dest, {"records": records})


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _merge_records(dest: Path, extra: Path) -> None:
    if not extra.is_file():
        return
    base = load_state(dest)
    incoming = load_state(extra)
    have = {row["key"] for row in base["records"]}
    added = [row for row in incoming["records"] if row.get("key") not in have]
    if added:
        base["records"].extend(added)
        save_state(dest, base)


async def run_items(
    items: list[dict[str, Any]],
    *,
    state_path: Path,
    concurrency: int,
    upstream: Path,
    train_json: Path | None,
    dev_links: dict[tuple[str, str], dict[str, Any]] | None = None,
    prepared_examples: dict[str, list[dict[str, str]]] | None = None,
    trace_dir: Path | None = None,
    question_timeout_s: float = QUESTION_TIMEOUT_S,
) -> dict[str, Any]:
    import concurrent.futures
    import os
    from openai import AsyncOpenAI
    from tests.orm_code_graph.harness.env_bootstrap import load_agent_env
    from app.core.config import get_settings

    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=max(32, concurrency * 2))
    )

    for k in ("NO_PROXY", "no_proxy"):
        bits = {x.strip() for x in (os.environ.get(k) or "").split(",") if x.strip()}
        bits.update(("127.0.0.1", "localhost", "::1"))
        os.environ[k] = ",".join(sorted(bits))

    load_agent_env()
    settings = get_settings()
    base_url = os.environ.get("LITELLM_PROXY_BASE_URL") or settings.litellm_proxy_base_url or settings.agent_base_url
    api_key = os.environ.get("LITELLM_PROXY_API_KEY") or settings.litellm_proxy_api_key or settings.agent_api_key
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=30.0)
    state = load_state(state_path)
    retryable = {"rate_limited", "transport_error"}
    done = {row["key"] for row in state["records"] if row.get("status") not in retryable}
    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()

    async def _eval_single(item: dict[str, Any]) -> dict[str, Any]:
        k_shot = dail_k_shot_for_item(item)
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
                evidence=item.get("evidence") if item["stage"] == "calibrate" else None,
                k_shot=k_shot,
                notes=item.get("notes") or [],
            )
        elif item["stage"] in {"bird-smoke", "pilot", "full"}:
            trace = await run_steiner_question(
                client,
                item,
                complete_message=complete_message,
                trace_dir=trace_dir,
            )
            q_elapsed = time.monotonic() - t_q0
            record = {
                "key": item["key"],
                "stage": item["stage"],
                "setting": item["setting"],
                "slice": item["slice"],
                "system": item["system"],
                "qid": item["qid"],
                "db_id": item["db_id"],
                "closure_status": trace["closure_status"],
                "closure_seeds": trace.get("closure_seeds", []),
                "closure_tables": trace.get("closure_tables", []),
                "fanout_detected": trace.get("fanout_detected", False),
                "gate_ok": trace["gate_ok"],
                "gate_reason": trace["gate_reason"],
                "gate_reject_count": trace.get("gate_reject_count", 0),
                "sqlite_error_count": trace.get("sqlite_error_count", 0),
                "search_queries": trace["search_queries"],
                "search_top1_tables": trace.get("search_top1_tables", []),
                "hit_tables": trace["hit_tables"],
                "called_tools": trace.get("called_tools", []),
                "sql_attempts": trace.get("sql_attempts", 0),
                "sql_versions": trace.get("sql_versions", 0),
                "sql_rewrites": trace.get("sql_rewrites", 0),
                "sql_history": trace.get("sql_history", []),
                "n_model_calls": trace["n_model_calls"],
                "prompt_tokens": trace["prompt_tokens"],
                "completion_tokens": trace["completion_tokens"],
            }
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
                    score_sql,
                    Path(item["duck"]),
                    sql,
                    item.get("gold_result"),
                    item.get("metric_names") or [],
                    item.get("gold_sql") or "",
                )
                if not trace["gate_ok"]:
                    scored["ex_match"] = False
                    scored["error"] = trace["gate_reason"] or scored.get("error") or ""
                record.update(scored)
                record["status"] = "scored"
                record["generated_sql"] = sql
            return enrich_paper_telemetry(
                record,
                question_s=q_elapsed,
                gold_sql=str(item.get("gold_sql") or ""),
                metric_names=item.get("metric_names") or [],
            )
        else:
            prompt = item["steiner_prompt"]
        raw, err, ptok, ctok = await complete_with_usage(client, prompt)
        q_elapsed = time.monotonic() - t_q0
        record = {
            "key": item["key"],
            "stage": item["stage"],
            "setting": item["setting"],
            "slice": item["slice"],
            "system": item["system"],
            "qid": item["qid"],
            "db_id": item["db_id"],
            "n_model_calls": 1,
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
        }
        if err in {"rate_limited", "transport_error"}:
            record.update({"status": err, "ex_match": None, "valid_sql": False, "error": err})
        else:
            sql = extract_sql(raw)
            scored = await asyncio.to_thread(
                score_sql,
                Path(item["duck"]),
                sql,
                item.get("gold_result"),
                item.get("metric_names") or [],
                item.get("gold_sql") or "",
            )
            record.update(scored)
            record["status"] = "scored"
            record["generated_sql"] = sql
            if err:
                record["error"] = err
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
                record = build_timeout_record(item, timeout_s=question_timeout_s)
            async with write_lock:
                state["records"] = [row for row in state["records"] if row.get("key") != record["key"]]
                state["records"].append(record)
                if record.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(record["key"])
                save_state(state_path, state)
                if len(done) % 40 == 0 or len(done) == len(items):
                    print(f"[progress] {len(done)}/{len(items)} completed", flush=True)

    await asyncio.gather(*[_one(item) for item in items])
    return state


def _items_for_stage(stage: str, out_dir: Path, queries_path: Path) -> tuple[list[dict[str, Any]], Path]:
    if stage == "smoke":
        import duckdb
        from benchmarks.bird_mart_aug.baselines import (
            build_prompt_for_baseline,
            evaluate_operator_metrics_for_query,
        )
        from benchmarks.bird_mart_aug.build_bird_hybrid_db import DB_PATH
        from benchmarks.bird_mart_aug.run_bird_mart_eval import load_domain_metadata

        rows = json.loads(queries_path.read_text(encoding="utf-8"))
        con = duckdb.connect(str(DB_PATH), read_only=True)
        try:
            catalogs, ddls, cards = load_domain_metadata(con)
        finally:
            con.close()
        items = []
        for row in rows:
            domain = row["domain"]
            op = evaluate_operator_metrics_for_query(
                "B5_steinermart_full",
                row,
                catalogs[domain],
                cards[domain],
                seed_mode="open_retrieval",
            )
            steiner_prompt = build_prompt_for_baseline(
                "B5_steinermart_full", row, ddls[domain], op
            )
            for system in ("dail_sql", "steinermart"):
                items.append(
                    {
                        "key": f"smoke|{row['id']}|{system}",
                        "stage": "smoke",
                        "setting": "synthetic",
                        "slice": "all",
                        "system": system,
                        "qid": row["id"],
                        "db_id": domain,
                        "question": row.get("question_nl") or row["question"],
                        "schema_sql": ddls[domain],
                        "notes": [],
                        "steiner_prompt": steiner_prompt,
                        "duck": str(DB_PATH),
                        "gold_result": row.get("gold_result"),
                        "gold_sql": row.get("gold_sql") or "",
                        "metric_names": [],
                    }
                )
        return items, SMOKE_PATH
    prepared = json.loads((out_dir / "batch1_prepared.json").read_text(encoding="utf-8"))
    freeze = prepared["freeze"]
    trap_ids = set(freeze["trap_ids"])
    control_ids = set(freeze["control_ids"])
    by_db_notes = {db_id: graph["notes"] for db_id, graph in prepared["graphs"].items()}
    by_db_metrics = {
        db_id: [bridge["metric"] for bridge in graph["bridges"]]
        for db_id, graph in prepared["graphs"].items()
    }
    smoke_selected: set[str] = set()
    if stage == "bird-smoke":
        per_bucket: dict[tuple[str, str], list[str]] = {}
        for question in prepared["questions"]:
            qid = question["qid"]
            if question.get("gold_result") is None:
                continue
            sl = "trap" if qid in trap_ids else ("control" if qid in control_ids else "rest")
            if sl in {"trap", "control"}:
                per_bucket.setdefault((question["db_id"], sl), []).append(qid)
        for (_db, _sl), qids in sorted(per_bucket.items()):
            smoke_selected.update(qids[:2])

    items = []
    for question in prepared["questions"]:
        qid = question["qid"]
        if question.get("gold_result") is None:
            continue
        if stage == "calibrate" and question["db_id"] != "financial":
            continue
        if stage == "bird-smoke" and qid not in smoke_selected:
            continue
        if stage == "pilot" and qid not in trap_ids and qid not in control_ids:
            continue
        settings = ("original",) if stage == "calibrate" else ("original", "hybrid")
        systems = ("dail_sql",) if stage == "calibrate" else ("dail_sql", "steinermart")
        kind = "trap" if qid in trap_ids else ("control" if qid in control_ids else "rest")
        for setting in settings:
            sqlite_path = out_dir / f"{question['db_id']}_{setting}.sqlite"
            duck = sqlite_path
            schema = schema_text(sqlite_path)
            notes = by_db_notes[question["db_id"]] if setting == "hybrid" else []
            for system in systems:
                items.append(
                    {
                        "key": (
                            f"{setting}|{system}|{qid}"
                            if stage in {"pilot", "full"}
                            else f"{stage}|{setting}|{system}|{qid}"
                        ),
                        "stage": stage,
                        "setting": setting,
                        "slice": kind,
                        "system": system,
                        "qid": qid,
                        "question_id": question["question_id"],
                        "db_id": question["db_id"],
                        "question": question["question"],
                        "evidence": question.get("evidence") or "",
                        "schema_sql": schema,
                        "notes": notes,
                        "orm_duck": str(orm_duck_path(sqlite_path)),
                        "duck": str(duck),
                        "gold_result": question.get("gold_result"),
                        "gold_sql": question.get("gold_sql") or "",
                        "metric_names": by_db_metrics[question["db_id"]] if setting == "hybrid" else [],
                    }
                )
    if stage == "pilot":
        dest = out_dir / HARNESS_PILOT
    elif stage == "full":
        dest = FORMAL_PATH
    elif stage == "bird-smoke":
        dest = BIRD_SMOKE_PATH
    else:
        dest = out_dir / f"{stage}_records.json"
    return items, dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "smoke", "bird-smoke", "calibrate", "pilot", "full"))
    parser.add_argument("--bird-sqlite-dir", type=Path)
    parser.add_argument("--dev-json", type=Path)
    parser.add_argument("--train-json", type=Path)
    parser.add_argument("--dev-link-json", type=Path)
    parser.add_argument("--examples-json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--question-timeout", type=float, default=QUESTION_TIMEOUT_S)
    parser.add_argument("--direct-full", action="store_true", help="Run all 409 Batch 1 questions directly")
    parser.add_argument("--queries", type=Path, default=QUERIES_JSON_PATH)
    args = parser.parse_args()
    if N_SAMPLES != 1 or TEMPERATURE != 0.0:
        raise SystemExit("Batch 1 keeps DAIL-SQL self-consistency off")
    if args.stage == "prepare":
        if args.bird_sqlite_dir is None or args.dev_json is None:
            parser.error("prepare requires --bird-sqlite-dir and --dev-json")
        info = prepare(args.bird_sqlite_dir, args.dev_json, args.out_dir)
        failed = sum(1 for q in info["questions"] if q.get("gold_error"))
        print(json.dumps({**info["freeze"]["counts"], "gold_errors": failed}, ensure_ascii=False))
        return 0
    if args.stage == "full" and not args.direct_full:
        gate_path = args.out_dir / HARNESS_GATE
        if not gate_path.is_file():
            raise SystemExit("full refused: pilot_gate_harness.json is missing")
        if not json.loads(gate_path.read_text(encoding="utf-8")).get("pass"):
            raise SystemExit("full refused: pilot gate did not pass")
    items, dest = _items_for_stage(args.stage, args.out_dir, args.queries)
    if args.stage == "pilot":
        seed_harness_records(dest, args.out_dir / "pilot_records.json")
    if args.stage == "full" and not args.direct_full:
        _merge_records(dest, args.out_dir / HARNESS_PILOT)
    upstream = ensure_upstream()
    needs_few_shot = any(dail_k_shot_for_item(item) > 0 for item in items)
    dev_links = None
    prepared_examples = None
    if needs_few_shot:
        sample = next(item for item in items if dail_k_shot_for_item(item) > 0)
        if args.examples_json is not None:
            loaded = json.loads(args.examples_json.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise SystemExit(f"{args.examples_json} is not a map of question id to examples")
            prepared_examples = loaded
            dail_examples(upstream, None, sample, FEW_SHOT_K, prepared_examples=prepared_examples)
        elif args.train_json is None or args.dev_link_json is None:
            raise SystemExit(
                "pilot/full stopped before any model call: original DAIL-SQL few-shot needs "
                "--examples-json from prepare_examples.py, or --train-json and --dev-link-json. "
                "Raw BIRD json has no sc_link. Batch 1 will not substitute another ranker."
            )
        else:
            dev_links = {}
            for row in json.loads(args.dev_link_json.read_text(encoding="utf-8")):
                db_id = str(row.get("db_id"))
                dev_links[(db_id, str(row.get("question")))] = row
                if row.get("question_id") is not None:
                    dev_links[(db_id, f"id:{row['question_id']}")] = row
            dail_examples(upstream, args.train_json, sample, FEW_SHOT_K, dev_links)
    trace_dir = (args.out_dir / "smoke_traces") if args.stage == "bird-smoke" else None
    state = asyncio.run(
        run_items(
            items,
            state_path=dest,
            concurrency=args.concurrency,
            upstream=upstream,
            train_json=args.train_json,
            dev_links=dev_links,
            prepared_examples=prepared_examples,
            trace_dir=trace_dir,
            question_timeout_s=args.question_timeout,
        )
    )
    if args.stage in {"pilot", "full"}:
        gate = pilot_decision(state["records"])
        (args.out_dir / HARNESS_GATE).write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.stage == "pilot":
            print(json.dumps(gate, ensure_ascii=False))
            return 0 if gate["pass"] else 2
    print(json.dumps({"records": len(state["records"]), "path": str(dest)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
