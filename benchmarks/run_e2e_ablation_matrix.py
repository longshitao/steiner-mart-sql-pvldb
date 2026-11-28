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
from tests.orm_mart.harness.scenarios_mp_heldout import (
    HELDOUT_24_IDS,
    compute_heldout_overlap_profile,
    evaluate_heldout_sql_ex,
    heldout_cases_by_id,
)

RESULTS_PATH = ROOT / "benchmarks" / "results" / "e2e_ablation_matrix.json"
HELDOUT_RESULTS_PATH = ROOT / "benchmarks" / "results" / "e2e_heldout.json"
DEEPWATER_RESULTS_PATH = ROOT / "benchmarks" / "results" / "e2e_deepwater_ablation.json"
FROZEN_TAG = "heldout-freeze"
FROZEN_COMMIT_SHA = "71f0059016fc2d4590749b77419b24278b62b368"
FROZEN_TREE_SHA256 = "525130cbef3321f7e553fdc0be7a921cbd5445b36377e576158599e6b4109a18"
FROZEN_PATHS: tuple[str, ...] = (
    "app",
    "tests/orm_code_graph/runtime/nld_system_prompt.py",
    "tests/orm_mart/harness/maf_tools.py",
    "tests/orm_mart/harness/run_mart_agent.py",
    "tests/orm_mart/mart_slice_mp.duckdb",
)


def _compute_frozen_tree_sha256() -> str:
    import hashlib

    h = hashlib.sha256()
    files: list[Path] = []
    for rel in FROZEN_PATHS:
        p = ROOT / rel
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for sub in sorted(p.rglob("*")):
                if (
                    sub.is_file()
                    and "__pycache__" not in sub.parts
                    and not sub.name.endswith((".pyc", ".pyo"))
                ):
                    files.append(sub)
    for fp in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
        r = fp.relative_to(ROOT).as_posix()
        fh = hashlib.sha256(fp.read_bytes()).hexdigest()
        h.update(f"{r}:{fh}\n".encode("utf-8"))
    return h.hexdigest()


def verify_heldout_freeze() -> dict[str, Any]:
    """Verify zero-byte diff on frozen engine paths via SHA-256 manifest + git tag when present."""
    import shutil
    import subprocess

    actual_tree_sha = _compute_frozen_tree_sha256()
    if actual_tree_sha != FROZEN_TREE_SHA256:
        raise RuntimeError(
            f"FROZEN ENGINE SHA-256 VIOLATION: expected {FROZEN_TREE_SHA256}, got {actual_tree_sha}"
        )

    freeze_sha = FROZEN_COMMIT_SHA
    if shutil.which("git") and (ROOT / ".git").exists():
        tag_check = subprocess.run(
            ["git", "rev-parse", "--verify", FROZEN_TAG],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if tag_check.returncode == 0:
            freeze_sha = tag_check.stdout.strip()
            cmd = ["git", "diff", "--exit-code", FROZEN_TAG, "--", *FROZEN_PATHS]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FROZEN ENGINE VIOLATION against tag {FROZEN_TAG} ({freeze_sha}):\n{proc.stdout}\n{proc.stderr}"
                )
    return {
        "freeze_tag": FROZEN_TAG,
        "freeze_commit_sha": freeze_sha,
        "freeze_tree_sha256": actual_tree_sha,
        "frozen_paths": list(FROZEN_PATHS),
        "freeze_diff_clean": True,
    }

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

# 12 High-complexity deep-water scenarios from M30-M64 testing multi-hop, homonym, substring, and stalling traps
DEEP_WATER_12_CASES: tuple[str, ...] = (
    "m30",  # Top-5 L4 series shelf/velocity excluding unmatched-atlas bucket
    "m34",  # Homonym store disambiguation + FULL OUTER JOIN gap vs Top-5 L4
    "m35",  # 45-day stalled series boundary & multi-turn rewrite trap
    "m36",  # Bracketed channel-substring masking + peer-channel UNION ALL
    "m37",  # Display/supermarket adhesion disclosure & SQL contract
    "m38",  # High-repeat high-potential small stores multi-table join (6 rewrites on Bare)
    "m40",  # Zero-pile two-pillar stores on primary route (LEFT JOIN closure)
    "m41",  # Rep narrow-order store checklist & SKU depth
    "m50",  # Unvisited dormant store route distribution & checklist
    "m54",  # Rep all-route vs primary-route dormant drilldown
    "m56",  # Rep lost-candidate store gap-days & sales
    "m62",  # Branch-wide lost-store breakdown & channel ranking
)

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
    "pillar1_only": {
        "label": "Pillar 1 Only (Cascaded Grounding w/o Directed Closure, Dual-View BM25F, or Gates)",
        "flags": "no_dir_weights,no_role_tag,no_neg_strip,flat_bm25,no_pre_gates",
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

    out = {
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
    if "stratum" in spec:
        sql_ex_ok, sql_ex_reason = evaluate_heldout_sql_ex(spec, res, MP_DB)
        out["stratum"] = str(spec["stratum"])
        out["sql_ex"] = bool(sql_ex_ok)
        out["sql_ex_reason"] = str(sql_ex_reason)
    return out


def _aggregate_arm_metrics(
    model: str,
    arm_key: str,
    arm_meta: dict[str, str],
    case_records: list[dict[str, Any]],
    *,
    rep_idx: int | None = None,
) -> dict[str, Any]:
    n = len(case_records)
    if n == 0:
        return {}
    n_ok = sum(1 for r in case_records if r["ok"])
    n_vsr = sum(1 for r in case_records if r["valid_sql"])
    n_gate_viol = sum(1 for r in case_records if r["gate_violation"])
    n_oneshot_ta = sum(1 for r in case_records if r["ok"] and int(r["sql_rewrites"]) == 0)
    n_sla30_ta = sum(1 for r in case_records if r["ok"] and float(r["question_s"]) <= 30.0)
    max_rewrites = max((int(r["sql_rewrites"]) for r in case_records), default=0)
    lats_sorted = sorted(float(r["question_s"]) for r in case_records)
    p90_lat = lats_sorted[min(n - 1, int(0.9 * n))]
    avg_rewrites = sum(r["sql_rewrites"] for r in case_records) / n
    avg_latency = sum(r["question_s"] for r in case_records) / n
    agg = {
        "model": model,
        "arm_key": arm_key,
        "arm_label": arm_meta["label"],
        "ablation_flags": arm_meta["flags"],
        "n_cases": n,
        "ex_pass": n_ok,
        "ex_pct": round(100.0 * n_ok / n, 1),
        "oneshot_pass": n_oneshot_ta,
        "oneshot_pct": round(100.0 * n_oneshot_ta / n, 1),
        "sla30_pass": n_sla30_ta,
        "sla30_pct": round(100.0 * n_sla30_ta / n, 1),
        "vsr_pass": n_vsr,
        "vsr_pct": round(100.0 * n_vsr / n, 1),
        "avg_sql_rewrites": round(avg_rewrites, 2),
        "max_sql_rewrites": int(max_rewrites),
        "gate_violations": n_gate_viol,
        "gate_violation_pct": round(100.0 * n_gate_viol / n, 1),
        "avg_latency_s": round(avg_latency, 2),
        "p90_latency_s": round(p90_lat, 2),
    }
    if rep_idx is not None:
        agg["rep_idx"] = int(rep_idx)
    if any("sql_ex" in r for r in case_records):
        n_sqlex = sum(1 for r in case_records if r.get("sql_ex"))
        n_oneshot_sqlex = sum(
            1 for r in case_records if r.get("sql_ex") and int(r["sql_rewrites"]) == 0
        )
        n_sla30_sqlex = sum(
            1 for r in case_records if r.get("sql_ex") and float(r["question_s"]) <= 30.0
        )
        agg["sql_ex_pass"] = n_sqlex
        agg["sql_ex_pct"] = round(100.0 * n_sqlex / n, 1)
        agg["oneshot_sql_ex_pass"] = n_oneshot_sqlex
        agg["oneshot_sql_ex_pct"] = round(100.0 * n_oneshot_sqlex / n, 1)
        agg["sla30_sql_ex_pass"] = n_sla30_sqlex
        agg["sla30_sql_ex_pct"] = round(100.0 * n_sla30_sqlex / n, 1)
    return agg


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
    import statistics

    summaries: list[dict[str, Any]] = []
    grouped_multi: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run_key, run_obj in state["runs"].items():
        records = list((run_obj.get("cases") or {}).values())
        if records:
            rep_idx = run_obj.get("rep_idx")
            agg = _aggregate_arm_metrics(
                run_obj["model"],
                run_obj["arm_key"],
                {
                    "label": run_obj["arm_label"],
                    "flags": run_obj["ablation_flags"],
                },
                records,
                rep_idx=rep_idx,
            )
            summaries.append(agg)
            grouped_multi.setdefault((run_obj["model"], run_obj["arm_key"]), []).append(agg)
    state["summaries"] = summaries
    multi_summaries: list[dict[str, Any]] = []
    for (m_name, a_key), aggs in grouped_multi.items():
        ex_vals = [float(a["ex_pct"]) for a in aggs]
        vsr_vals = [float(a["vsr_pct"]) for a in aggs]
        ms: dict[str, Any] = {
            "model": m_name,
            "arm_key": a_key,
            "arm_label": aggs[0]["arm_label"],
            "n_runs": len(aggs),
            "n_cases": aggs[0]["n_cases"],
            "ta_mean_pct": round(statistics.mean(ex_vals), 2),
            "ta_std_pct": round(statistics.stdev(ex_vals), 2) if len(ex_vals) >= 2 else 0.0,
            "ta_runs_pass": [int(a["ex_pass"]) for a in aggs],
            "oneshot_ta_mean_pct": round(statistics.mean(float(a["oneshot_pct"]) for a in aggs), 2),
            "sla30_ta_mean_pct": round(statistics.mean(float(a["sla30_pct"]) for a in aggs), 2),
            "vsr_mean_pct": round(statistics.mean(vsr_vals), 2),
            "avg_sql_rewrites_mean": round(statistics.mean(float(a["avg_sql_rewrites"]) for a in aggs), 2),
            "max_sql_rewrites_max": max(int(a["max_sql_rewrites"]) for a in aggs),
            "avg_latency_s_mean": round(statistics.mean(float(a["avg_latency_s"]) for a in aggs), 2),
            "p90_latency_s_mean": round(statistics.mean(float(a["p90_latency_s"]) for a in aggs), 2),
        }
        if all("sql_ex_pct" in a for a in aggs):
            sqlex_vals = [float(a["sql_ex_pct"]) for a in aggs]
            ms["sql_ex_mean_pct"] = round(statistics.mean(sqlex_vals), 2)
            ms["sql_ex_std_pct"] = round(statistics.stdev(sqlex_vals), 2) if len(sqlex_vals) >= 2 else 0.0
            ms["sql_ex_runs_pass"] = [int(a["sql_ex_pass"]) for a in aggs]
            ms["oneshot_sql_ex_mean_pct"] = round(
                statistics.mean(float(a["oneshot_sql_ex_pct"]) for a in aggs), 2
            )
            ms["sla30_sql_ex_mean_pct"] = round(
                statistics.mean(float(a["sla30_sql_ex_pct"]) for a in aggs), 2
            )
        multi_summaries.append(ms)
    state["multi_run_summaries"] = multi_summaries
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
    prov_dict: dict[str, Any] = {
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
    if state.get("freeze_verification"):
        prov_dict["freeze_verification"] = state["freeze_verification"]
    if state.get("heldout_overlap_profile"):
        prov_dict["heldout_overlap_profile"] = state["heldout_overlap_profile"]
    state["provenance"] = prov_dict
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-models", action="store_true", help="List LiteLLM models and exit")
    parser.add_argument("--suite", choices=("core", "full", "heldout", "deepwater"), default="core")
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of independent repetitions per (model, arm) (default: 1; use 3 for held-out variance)",
    )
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
        default=12,
        help="Number of concurrent scenarios per arm (default: 12)",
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
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        if args.suite == "heldout":
            args.out = HELDOUT_RESULTS_PATH
        elif args.suite == "deepwater":
            args.out = DEEPWATER_RESULTS_PATH
        else:
            args.out = RESULTS_PATH

    if args.list_models:
        models = list_gateway_models()
        print("LiteLLM available models:", json.dumps(models, ensure_ascii=False))
        return 0

    os.environ["MART_DUCKDB"] = str(MP_DB)
    load_agent_env()

    freeze_info: dict[str, Any] | None = None
    overlap_prof: dict[str, Any] | None = None
    if args.suite == "heldout":
        freeze_info = verify_heldout_freeze()
        print(
            f"[FREEZE-OK] Verified zero-byte diff against {freeze_info['freeze_tag']} ({freeze_info['freeze_commit_sha'][:8]})"
        )
        case_map = heldout_cases_by_id(MP_DB)
        overlap_prof = compute_heldout_overlap_profile(MP_DB)
        suite_case_ids = list(HELDOUT_24_IDS)
    elif args.suite == "deepwater":
        freeze_info = verify_heldout_freeze()
        print(
            f"[FREEZE-OK] Verified zero-byte diff against {freeze_info['freeze_tag']} ({freeze_info['freeze_commit_sha'][:8]})"
        )
        case_map = mp_cases_by_id()
        suite_case_ids = list(DEEP_WATER_12_CASES)
    else:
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
    if freeze_info is not None:
        state["freeze_verification"] = freeze_info
    if overlap_prof is not None:
        state["heldout_overlap_profile"] = overlap_prof
    if not (args.resume and state.get("case_ids") and args.cases.strip()):
        state["case_ids"] = suite_case_ids if args.resume else case_ids

    n_reps = max(1, int(args.runs))
    for model in models:
        os.environ["MART_AGENT_MODEL"] = model
        get_settings.cache_clear()
        _reset_openai_client()
        active_model = apply_mart_agent_model()

        for arm_key in arm_keys:
            arm_meta = ABLATION_ARMS[arm_key]
            ab_flags = parse_ablation_flags(arm_meta["flags"])
            for rep_i in range(1, n_reps + 1):
                run_key = f"{active_model}::{arm_key}" if n_reps == 1 else f"{active_model}::{arm_key}::r{rep_i}"
                run_obj = state["runs"].setdefault(
                    run_key,
                    {
                        "model": active_model,
                        "arm_key": arm_key,
                        "arm_label": arm_meta["label"],
                        "ablation_flags": arm_meta["flags"],
                        **({"rep_idx": rep_i} if n_reps > 1 else {}),
                        "cases": {},
                    },
                )

                rep_str = f" | Rep={rep_i}/{n_reps}" if n_reps > 1 else ""
                print(
                    f"\n================ [Model={active_model} | Arm={arm_key} ({arm_meta['flags'] or 'FULL'}){rep_str}] ================"
                )
                pending_cids: list[str] = []
                for cid in case_ids:
                    if args.resume and not args.force and cid in run_obj["cases"]:
                        prev = run_obj["cases"][cid]
                        sqlex_tag = f" sql_ex={prev.get('sql_ex')}" if "sql_ex" in prev else ""
                        print(f"  [RESUME-SKIP] {cid}: ok={prev['ok']}{sqlex_tag} ({prev['question_s']}s)")
                    else:
                        pending_cids.append(cid)

                if not pending_cids:
                    continue

                async def _run_arm_batch(cids: list[str], target_run_obj: dict[str, Any]) -> None:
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
                            target_run_obj["cases"][cid] = metrics
                            sqlex_info = (
                                f" sql_ex={metrics['sql_ex']}({metrics['sql_ex_reason']})"
                                if "sql_ex" in metrics
                                else ""
                            )
                            status = "PASS" if metrics.get("sql_ex", metrics["ok"]) else "FAIL"
                            print(
                                f"  [{status}] {cid} ({spec.get('label')}): ta={metrics['ok']}{sqlex_info} "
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
                    asyncio.run(_run_arm_batch(pending_cids, run_obj))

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
