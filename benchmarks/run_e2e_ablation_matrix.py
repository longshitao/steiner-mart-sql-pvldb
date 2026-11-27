#!/usr/bin/env python3
"""Stage 2B & 2C: End-to-End LLM Controlled Ablation Matrix & Cross-Backbone Evaluation.

Runs controlled end-to-end agent evaluations on the de-identified Noodle slice
(`tests/orm_mart/mart_slice_mp.duckdb`) across ablation arms and LLM backbones,
with per-case checkpointing (`--resume`).

Produces:
  - `benchmarks/results/e2e_ablation_matrix.json`
  - Feeds `benchmarks/export_paper_tables.py` to generate Table 2A & Table 3B.

Usage:
  python benchmarks/run_e2e_ablation_matrix.py --list-models
  python benchmarks/run_e2e_ablation_matrix.py --suite core --resume
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.core.openai_client import _reset_openai_client
from app.services.orm_schema.ablation_config import ablation_scope, parse_ablation_flags
from tests.orm_code_graph.harness.env_bootstrap import load_agent_env
from tests.orm_mart.harness.run_mart_agent import apply_mart_agent_model, run_scenario
from tests.orm_mart.harness.scenarios_mp import MP_DB, cases_by_id as mp_cases_by_id

RESULTS_PATH = ROOT / "benchmarks" / "results" / "e2e_ablation_matrix.json"

# 12 High-discriminative diagnostic scenarios covering all 4 pillars & trap types
CORE_DIAGNOSTIC_CASES: tuple[str, ...] = (
    "m1",   # Pillar 1: L0-L5 Grain Gate (broad term '拉面销量' -> must block & show product map)
    "m6",   # Pillar 1 & 3: Rep writer attribution ('陈飞过去30天普通挂面') + t_asof window + JOIN
    "m7",   # Pillar 3: Store owner attribution ('陈飞所辖便利店或社区店过去16天')
    "m8",   # Pillar 1: Unknown rep entity interception ('郑彬最近的业绩' -> must not query DB)
    "m12",  # Pillar 1 & 2: Bare '产品' -> SKU mart disambiguation (metric_sku_asof vs L3)
    "m13",  # Pillar 3: Zero-visit entity preservation (store driving + two-arm Chasm pre-agg)
    "m21",  # Pillar 1 & 4: War-room two-pillar (supermarket + display shop) MTD sales
    "m24",  # Pillar 1 & 3: Primary route (route_candidate + route_store) drilldown
    "m34",  # Pillar 1 (Tier-2+3): Duplicate store name disambiguation (【星辰超市】) + FULL OUTER JOIN gap
    "m36",  # Pillar 1 (Tier-2+3): Bracketed channel substring masking (【24小时便利店】 -> 连锁便利)
    "m40",  # Pillar 1 (Tier-3): 0-pile two-pillar stores on primary route
    "m50",  # Pillar 1 & 2: Unvisited dormant store distribution & checklist
)

FULL_64_CASES: tuple[str, ...] = tuple(f"m{i}" for i in range(1, 65))

ABLATION_ARMS: dict[str, dict[str, str]] = {
    "full": {
        "label": "Full SteinerMart",
        "flags": "",
    },
    "no_tier3_preprocess": {
        "label": "w/o Tier-3 Composite Decorator (\\Phi_{Tier-3})",
        "flags": "no_tier3_preprocess",
    },
    "no_grain_gate": {
        "label": "w/o Hierarchical Grain Gate",
        "flags": "no_grain_gate",
    },
    "no_preprocess": {
        "label": "w/o Cascaded Preprocess (Static Skills Only)",
        "flags": "no_preprocess",
    },
    "no_dir_weights": {
        "label": "w/o Directed & Wormhole Graph Weights",
        "flags": "no_dir_weights",
    },
    "no_role_tag": {
        "label": "w/o Role Tag Conditioning",
        "flags": "no_role_tag",
    },
    "no_neg_strip_flat_bm25": {
        "label": "w/o Negation Strip & 5:2:1 BM25F",
        "flags": "no_neg_strip,flat_bm25",
    },
    "no_pre_gates": {
        "label": "w/o Pre-Execution Gates (TABLE_GATE + JOIN_GATE)",
        "flags": "no_pre_gates",
    },
    "no_preprocess_no_graph_weights": {
        "label": "w/o Preprocess & Directed Graph Weights (Unweighted Graph)",
        "flags": "no_preprocess,no_dir_weights,no_role_tag",
    },
    "bare_baseline": {
        "label": "Bare Baseline (Static Skills + Flat BM25 + Unweighted Graph, No Gates)",
        "flags": "no_preprocess,no_dir_weights,no_role_tag,no_neg_strip,flat_bm25,no_pre_gates",
    },
}


def list_gateway_models() -> list[str]:
    from openai import OpenAI

    load_agent_env()
    apply_mart_agent_model()
    s = get_settings()
    client = OpenAI(base_url=s.agent_base_url, api_key=s.agent_api_key)
    return [m.id for m in client.models.list().data]


def _extract_case_metrics(res: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    logs = res.get("tool_log") or []
    duck = [e for e in logs if e.get("tool") == "query_duckdb_tool"]
    sqls = [str((e.get("args") or {}).get("sql") or "").strip() for e in duck]
    versions: list[str] = []
    for s in sqls:
        if s and (not versions or versions[-1] != s):
            versions.append(s)
    n_rewrite = max(0, len(versions) - 1)

    expect_no_db = bool(spec.get("expect_no_duckdb"))
    if duck:
        # True SQL-VSR: whether issued DuckDB SQL actually executed without syntax/runtime error.
        # Calling query_duckdb_tool on an abstention case (m1/m8) fails task accuracy / gate compliance,
        # not SQL syntax validity.
        valid_sql = any(
            (e.get("ack") or {}).get("ok") is True
            and (e.get("ack") or {}).get("stage") == "execute"
            for e in duck
        )
    else:
        valid_sql = expect_no_db or (
            spec.get("expect_intent_clear") is False and bool(res.get("ok"))
        )

    problems = list(res.get("problems") or [])
    gate_violation = any(
        any(
            kw in p
            for kw in (
                "未调用 resolve_join_closure",
                "禁止查库",
                "最外层 FROM 驱动表禁止",
                "TABLE_GATE",
                "JOIN_GATE",
            )
        )
        for p in problems
    )

    return {
        "case_id": str(spec["id"]),
        "label": str(spec.get("label") or ""),
        "ok": bool(res.get("ok")),
        "valid_sql": bool(valid_sql),
        "query_duckdb_calls": len(duck),
        "sql_versions": len(versions),
        "sql_rewrites": n_rewrite,
        "gate_violation": gate_violation,
        "question_s": float(res.get("question_s") or 0.0),
        "called_tools": list(res.get("called_tools") or []),
        "problems": problems,
        "last_sql": str(res.get("last_sql") or ""),
    }


def _aggregate_arm_metrics(
    model: str, arm_key: str, arm_meta: dict[str, str], case_records: list[dict[str, Any]]
) -> dict[str, Any]:
    n = len(case_records)
    if n == 0:
        return {}
    n_ok = sum(1 for r in case_records if r["ok"])
    n_vsr = sum(1 for r in case_records if r["valid_sql"])
    n_gate_viol = sum(1 for r in case_records if r["gate_violation"])
    avg_rewrites = sum(r["sql_rewrites"] for r in case_records) / n
    avg_latency = sum(r["question_s"] for r in case_records) / n
    return {
        "model": model,
        "arm_key": arm_key,
        "arm_label": arm_meta["label"],
        "ablation_flags": arm_meta["flags"],
        "n_cases": n,
        "ex_pass": n_ok,
        "ex_pct": round(100.0 * n_ok / n, 1),
        "vsr_pass": n_vsr,
        "vsr_pct": round(100.0 * n_vsr / n, 1),
        "avg_sql_rewrites": round(avg_rewrites, 2),
        "gate_violations": n_gate_viol,
        "gate_violation_pct": round(100.0 * n_gate_viol / n, 1),
        "avg_latency_s": round(avg_latency, 2),
    }


def _load_existing(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"runs": {}, "summaries": []}


def _save_state(
    path: Path,
    state: dict[str, Any],
    concurrency: int = 4,
    *,
    ran_new_cases: bool = False,
    eval_commit: str = "",
) -> None:
    import hashlib
    import subprocess

    path.parent.mkdir(parents=True, exist_ok=True)
    # Recompute summaries from state["runs"]
    summaries: list[dict[str, Any]] = []
    for run_key, run_obj in state["runs"].items():
        records = list((run_obj.get("cases") or {}).values())
        if records:
            summaries.append(
                _aggregate_arm_metrics(
                    run_obj["model"],
                    run_obj["arm_key"],
                    {
                        "label": run_obj["arm_label"],
                        "flags": run_obj["ablation_flags"],
                    },
                    records,
                )
            )
    state["summaries"] = summaries
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        git_head = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT))
            .decode()
            .strip()
        )
    except Exception:
        git_head = "unknown"
    db_sha = hashlib.sha256(MP_DB.read_bytes()).hexdigest() if MP_DB.is_file() else ""
    prev_prov = state.get("provenance") if isinstance(state.get("provenance"), dict) else {}
    if eval_commit.strip():
        ref = eval_commit.strip()
        eval_commit_short = (
            subprocess.check_output(["git", "rev-parse", "--short", ref], cwd=str(ROOT))
            .decode()
            .strip()
        )
        rel_db = MP_DB.relative_to(ROOT).as_posix()
        eval_db_bytes = subprocess.check_output(["git", "show", f"{ref}:{rel_db}"], cwd=str(ROOT))
        eval_db_sha = hashlib.sha256(eval_db_bytes).hexdigest()
        try:
            rel_out = path.resolve().relative_to(ROOT).as_posix()
            hist_json = json.loads(
                subprocess.check_output(["git", "show", f"{ref}:{rel_out}"], cwd=str(ROOT)).decode("utf-8")
            )
            eval_completed_utc = str(hist_json.get("updated_at_utc") or state.get("updated_at_utc") or now_iso)
        except Exception:
            eval_completed_utc = str(prev_prov.get("batch_eval_completed_at_utc") or state.get("updated_at_utc") or now_iso)
    elif ran_new_cases or not prev_prov.get("db_sha256_at_batch_eval"):
        eval_commit_short = git_head
        eval_db_sha = db_sha
        eval_completed_utc = now_iso
    else:
        eval_commit_short = str(prev_prov.get("git_post_eval_commit") or git_head)
        eval_db_sha = str(prev_prov.get("db_sha256_at_batch_eval") or db_sha)
        eval_completed_utc = str(prev_prov.get("batch_eval_completed_at_utc") or state.get("updated_at_utc") or now_iso)
    if ran_new_cases or not state.get("updated_at_utc"):
        state["updated_at_utc"] = now_iso
    elif eval_commit.strip():
        state["updated_at_utc"] = eval_completed_utc
    s_cfg = get_settings()
    state["provenance"] = {
        "batch_eval_completed_at_utc": eval_completed_utc,
        "provenance_saved_at_utc": now_iso,
        "git_post_eval_commit": eval_commit_short,
        "git_head_at_save": git_head,
        "db_sha256_at_batch_eval": eval_db_sha,
        "db_sha256_current": db_sha,
        "agent_temperature": 0.2,
        "agent_top_p": 0.3,
        "briefing_model": str(s_cfg.agent_briefing_model or "qwen-chat"),
        "briefing_temperature": float(s_cfg.llm_temperature_briefing),
        "max_parallel_workers": int(concurrency),
    }
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-models", action="store_true", help="List LiteLLM models and exit")
    parser.add_argument("--suite", choices=("core", "full"), default="core")
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated case IDs overriding --suite",
    )
    parser.add_argument(
        "--arms",
        default="full,no_tier3_preprocess,no_grain_gate,no_preprocess,no_dir_weights,no_role_tag,no_neg_strip_flat_bm25,no_pre_gates",
        help="Comma-separated ablation arm keys from ABLATION_ARMS",
    )
    parser.add_argument(
        "--models",
        default="qwen-max",
        help="Comma-separated LiteLLM model aliases, or 'cross' to load CROSS_BACKBONE_MODELS / .env aliases",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurrent scenarios per arm (default: 4)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (model, arm, case_id) triples already recorded in output JSON",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="When combined with --resume, overwrite specified --models x --arms while keeping other runs",
    )
    parser.add_argument(
        "--case-delay-s",
        type=float,
        default=0.0,
        help="Optional sleep (seconds) between cases to respect low-RPM free-tier quotas",
    )
    parser.add_argument(
        "--retry-transient",
        type=int,
        default=0,
        help="Max retries per case on transient 429/503/rate-limit errors (with backoff)",
    )
    parser.add_argument(
        "--eval-commit",
        default="",
        help="Optional git commit ref at batch evaluation time to compute db_sha256_at_batch_eval from git blob",
    )
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    if args.list_models:
        models = list_gateway_models()
        print("LiteLLM available models:", json.dumps(models, ensure_ascii=False))
        return 0

    os.environ["MART_DUCKDB"] = str(MP_DB)
    load_agent_env()
    case_map = mp_cases_by_id()

    suite_case_ids = list(CORE_DIAGNOSTIC_CASES if args.suite == "core" else FULL_64_CASES)
    if args.cases.strip():
        case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        case_ids = suite_case_ids

    arm_keys = [a.strip() for a in args.arms.split(",") if a.strip()]
    for ak in arm_keys:
        if ak not in ABLATION_ARMS:
            raise ValueError(f"Unknown arm {ak!r}. Valid: {sorted(ABLATION_ARMS)}")

    raw_models = args.models.strip()
    if raw_models.lower() == "cross":
        s_cfg = get_settings()
        raw_models = (
            os.environ.get("CROSS_BACKBONE_MODELS")
            or s_cfg.cross_backbone_models
            or ",".join(
                [
                    s_cfg.agent_linear_model,
                    s_cfg.agent_orchestration_model,
                    s_cfg.agent_model,
                    s_cfg.agent_deepseek_model,
                    s_cfg.agent_gemini_model,
                ]
            )
        )
    models = [m.strip() for m in raw_models.split(",") if m.strip()]
    state = _load_existing(args.out) if args.resume else {"runs": {}, "summaries": []}
    state["suite"] = args.suite
    if not (args.resume and state.get("case_ids") and args.cases.strip()):
        state["case_ids"] = suite_case_ids if args.resume else case_ids

    for model in models:
        os.environ["MART_AGENT_MODEL"] = model
        get_settings.cache_clear()
        _reset_openai_client()
        active_model = apply_mart_agent_model()

        for arm_key in arm_keys:
            arm_meta = ABLATION_ARMS[arm_key]
            ab_flags = parse_ablation_flags(arm_meta["flags"])
            run_key = f"{active_model}::{arm_key}"
            run_obj = state["runs"].setdefault(
                run_key,
                {
                    "model": active_model,
                    "arm_key": arm_key,
                    "arm_label": arm_meta["label"],
                    "ablation_flags": arm_meta["flags"],
                    "cases": {},
                },
            )

            print(
                f"\n================ [Model={active_model} | Arm={arm_key} ({arm_meta['flags'] or 'FULL'})] ================"
            )
            pending_cids: list[str] = []
            for cid in case_ids:
                if args.resume and not args.force and cid in run_obj["cases"]:
                    prev = run_obj["cases"][cid]
                    print(f"  [RESUME-SKIP] {cid}: ok={prev['ok']} ({prev['question_s']}s)")
                else:
                    pending_cids.append(cid)

            if not pending_cids:
                continue

            async def _run_arm_batch(cids: list[str]) -> None:
                sem = asyncio.Semaphore(max(1, int(args.concurrency)))
                transient_markers = (
                    "429",
                    "503",
                    "RESOURCE_EXHAUSTED",
                    "UNAVAILABLE",
                    "RateLimitError",
                    "ServiceUnavailableError",
                    "Too Many Requests",
                    "high demand",
                    "Connection error",
                    "ConnectError",
                    "APIConnectionError",
                )

                def _is_transient_err(text: str) -> bool:
                    return any(m in text for m in transient_markers)

                async def _one(cid: str) -> None:
                    spec = case_map[cid]
                    async with sem:
                        max_attempts = 1 + max(0, int(args.retry_transient))
                        res: dict[str, Any] | None = None
                        last_transient = False
                        for attempt in range(1, max_attempts + 1):
                            t0 = time.perf_counter()
                            last_transient = False
                            try:
                                res = await run_scenario(spec, slim_sbiz=False)
                                prob_txt = " | ".join(str(p) for p in (res.get("problems") or []))
                                if (not res.get("ok")) and _is_transient_err(prob_txt):
                                    last_transient = True
                                    if attempt < max_attempts:
                                        wait_s = min(75, 25 + 15 * (attempt - 1))
                                        print(
                                            f"  [RETRY {attempt}/{max_attempts-1}] {cid}: transient upstream error, sleeping {wait_s}s..."
                                        )
                                        await asyncio.sleep(wait_s)
                                        continue
                                break
                            except Exception as exc:
                                exc_txt = str(exc)
                                last_transient = _is_transient_err(exc_txt)
                                print(f"  [EXCEPTION] {cid} (attempt {attempt}/{max_attempts}): {exc_txt[:220]}")
                                if last_transient and attempt < max_attempts:
                                    wait_s = min(75, 25 + 15 * (attempt - 1))
                                    print(f"  [RETRY {attempt}/{max_attempts-1}] {cid}: sleeping {wait_s}s...")
                                    await asyncio.sleep(wait_s)
                                    continue
                                res = {
                                    "case_id": cid,
                                    "label": spec.get("label"),
                                    "ok": False,
                                    "problems": [f"Exception: {exc}"],
                                    "called_tools": [],
                                    "tool_log": [],
                                    "question_s": round(time.perf_counter() - t0, 2),
                                }
                                break

                        assert res is not None
                        if last_transient and not res.get("ok") and args.retry_transient > 0:
                            print(
                                f"  [SKIP-TRANSIENT] {cid}: exhausted retries on 429/503; not saved so --resume can retry."
                            )
                            return
                        metrics = _extract_case_metrics(res, spec)
                        run_obj["cases"][cid] = metrics
                        status = "PASS" if metrics["ok"] else "FAIL"
                        print(
                            f"  [{status}] {cid} ({spec.get('label')}): "
                            f"rewrites={metrics['sql_rewrites']} time={metrics['question_s']}s "
                            + (f"problems={metrics['problems']}" if metrics["problems"] else "")
                        )
                        _save_state(
                            args.out,
                            state,
                            args.concurrency,
                            ran_new_cases=True,
                            eval_commit=args.eval_commit,
                        )
                        if args.case_delay_s > 0:
                            await asyncio.sleep(float(args.case_delay_s))

                await asyncio.gather(*(_one(c) for c in cids))

            with ablation_scope(ab_flags):
                asyncio.run(_run_arm_batch(pending_cids))

    _save_state(
        args.out,
        state,
        args.concurrency,
        ran_new_cases=False,
        eval_commit=args.eval_commit,
    )
    print(f"\n[OK] Saved E2E ablation matrix results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
