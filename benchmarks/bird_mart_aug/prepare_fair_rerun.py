"""Rebuild clean spoiler-free ORM DuckDBs and prepare/rescore state for fair re-testing.

Zero LLM calls. Supports:
  1. `--rebuild-orm`: Recompiles all `*_orm.duckdb` slices in `real_bird_out/`,
     `batch2_out/{a,b}/`, and `batch3_out/{chess,spider2}/` from the frozen SQLite
     snapshots using the purified `prepare_bird_orm.py` (empty `SCHEMA_SYNONYM_LEXICON`,
     uniform card weights, zero prompt spoilers).
  2. `--audit` (read-only): Re-scores already-clean BIRD baseline records (`CHESS`,
     `MAC-SQL`, `DIN-SQL`, `DAIL-SQL original`) in memory under official BIRD
     `set(pred) == set(gold)` (`score_bird_official`) and prints exact counts of
     kept vs queued-for-rerun records without mutating `benchmarks/results/*.json`.
  3. `--apply-state`: Backs up `benchmarks/results/*.json` to
     `benchmarks/bird_mart_aug/pre_fair_fix_backup/`, writes the officially re-scored
     clean baseline rows, and strips contaminated rows (`dail_sql|hybrid` on BIRD and
     `steinermart` across BIRD & Spider 2.0-Lite) so `run_batch1.py`, `run_batch2.py`,
     and `run_batch3.py` immediately execute the exact `4,866` affected runs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bird_mart_aug.prepare_bird_orm import (
    SCHEMA_SYNONYM_LEXICON,
    build_orm_duckdb,
    orm_duck_path,
)
from benchmarks.bird_mart_aug.real_bird_batch1 import score_bird_official
from benchmarks.bird_mart_aug.run_batch1 import enrich_paper_telemetry

BIRD_ROOT_DEFAULT = Path.home() / "data" / "bird" / "dev_20240627"
BACKUP_DIR = ROOT / "benchmarks" / "bird_mart_aug" / "pre_fair_fix_backup"

RESULTS_DIR = ROOT / "benchmarks" / "results"
B1_PILOT_JSON = ROOT / "benchmarks" / "bird_mart_aug" / "real_bird_out" / "pilot_records_harness.json"
B1_JSON = RESULTS_DIR / "batch1_deepseek_dail_vs_steinermart.json"
B2A_JSON = RESULTS_DIR / "batch2_arm_a_dail_vs_steinermart.json"
B2B_JSON = RESULTS_DIR / "batch2_arm_b_mac_din.json"
B2M_JSON = RESULTS_DIR / "batch2_coverage_and_agents.json"
B3C_JSON = RESULTS_DIR / "batch3_chess_3db.json"
B3S_JSON = RESULTS_DIR / "batch3_spider2_lite.json"
B3M_JSON = RESULTS_DIR / "batch3_full_external_matrix.json"


def _rebuild_one_orm(task: tuple[str, list[dict[str, str]], list[dict[str, str]], str | None]) -> str:
    sqlite_s, notes, bridges, bird_root_s = task
    sq = Path(sqlite_s)
    b_root = Path(bird_root_s) if bird_root_s else None
    out = build_orm_duckdb(sq, notes, bridges, bird_root=b_root)
    return str(out)


def collect_orm_rebuild_tasks(bird_root: Path) -> list[tuple[str, list[dict[str, str]], list[dict[str, str]], str | None]]:
    tasks: list[tuple[str, list[dict[str, str]], list[dict[str, str]], str | None]] = []
    specs = [
        (ROOT / "benchmarks" / "bird_mart_aug" / "real_bird_out", "batch1_prepared.json", str(bird_root)),
        (ROOT / "benchmarks" / "bird_mart_aug" / "batch2_out" / "a", "prepared.json", str(bird_root)),
        (ROOT / "benchmarks" / "bird_mart_aug" / "batch2_out" / "b", "prepared.json", str(bird_root)),
        (ROOT / "benchmarks" / "bird_mart_aug" / "batch3_out" / "chess", "prepared.json", str(bird_root)),
        (ROOT / "benchmarks" / "bird_mart_aug" / "batch3_out" / "spider2", "prepared.json", None),
    ]
    for out_dir, prep_name, b_root_s in specs:
        prep_path = out_dir / prep_name
        if not prep_path.is_file():
            continue
        prep = json.loads(prep_path.read_text(encoding="utf-8"))
        graphs = prep.get("graphs") or {}
        for db_id, g in sorted(graphs.items()):
            orig_sq = out_dir / f"{db_id}_original.sqlite"
            hyb_sq = out_dir / f"{db_id}_hybrid.sqlite"
            if orig_sq.is_file():
                tasks.append((str(orig_sq), [], [], b_root_s))
            if hyb_sq.is_file():
                tasks.append((str(hyb_sq), list(g.get("notes") or []), list(g.get("bridges") or []), b_root_s))
    return tasks


def rebuild_all_orms(bird_root: Path, workers: int = 8) -> int:
    if SCHEMA_SYNONYM_LEXICON:
        raise RuntimeError("SCHEMA_SYNONYM_LEXICON must be empty before rebuilding clean ORMs")
    tasks = collect_orm_rebuild_tasks(bird_root)
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for out_path in pool.map(_rebuild_one_orm, tasks):
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(f"[rebuild-orm {done}/{len(tasks)}] {Path(out_path).name}", flush=True)
    return done


def _rescore_bird_records(
    records: list[dict[str, Any]],
    out_dir: Path,
    prepared_file: str,
    *,
    keep_predicate: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prep = json.loads((out_dir / prepared_file).read_text(encoding="utf-8"))
    q_by_id = {q["qid"]: q for q in prep["questions"]}
    metrics_by_db = {
        db_id: [b["metric"] for b in g.get("bridges", [])]
        for db_id, g in prep["graphs"].items()
    }
    kept: list[dict[str, Any]] = []
    dropped = 0
    flipped_up = 0
    flipped_down = 0
    for r in records:
        if not keep_predicate(r):
            dropped += 1
            continue
        row = dict(r)
        qid = row["qid"]
        q = q_by_id.get(qid)
        if q is not None and row.get("status") == "scored":
            setting = row["setting"]
            sq_path = out_dir / f"{row['db_id']}_{setting}.sqlite"
            metrics = metrics_by_db.get(row["db_id"], []) if setting == "hybrid" else []
            old_ex = row.get("ex_match")
            scored = score_bird_official(
                sq_path,
                str(row.get("generated_sql") or ""),
                q.get("gold_result"),
                metrics,
                str(q.get("gold_sql") or ""),
            )
            if str(row.get("error") or "").startswith("question_timeout"):
                scored = {
                    "valid_sql": False,
                    "ex_match": False if q.get("gold_result") is not None else None,
                    "trap_hit": False,
                    "error": row["error"],
                }
            row.update(scored)
            row = enrich_paper_telemetry(
                row,
                question_s=float(row.get("question_s") or 0.0),
                gold_sql=str(q.get("gold_sql") or ""),
                metric_names=metrics,
            )
            if old_ex is False and row.get("ex_match") is True:
                flipped_up += 1
            elif old_ex is True and row.get("ex_match") is False:
                flipped_down += 1
        kept.append(row)
    stats = {
        "total_before": len(records),
        "kept_clean": len(kept),
        "queued_for_rerun": dropped,
        "rescore_flipped_false_to_true": flipped_up,
        "rescore_flipped_true_to_false": flipped_down,
    }
    return kept, stats


def audit_or_apply_state(*, apply: bool) -> dict[str, Any]:
    report: dict[str, Any] = {"apply": apply, "files": {}}

    if apply:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        for p in (B1_PILOT_JSON, B1_JSON, B2A_JSON, B2B_JSON, B2M_JSON, B3C_JSON, B3S_JSON, B3M_JSON):
            if p.is_file() and not (BACKUP_DIR / p.name).is_file():
                shutil.copy2(p, BACKUP_DIR / p.name)
        if B1_PILOT_JSON.is_file():
            pilot_raw = json.loads(B1_PILOT_JSON.read_text(encoding="utf-8")).get("records", [])
            pilot_kept = [
                r
                for r in pilot_raw
                if r.get("system") == "dail_sql" and r.get("setting") == "original"
            ]
            B1_PILOT_JSON.write_text(
                json.dumps({"records": pilot_kept}, ensure_ascii=False),
                encoding="utf-8",
            )

    # 1. Batch 1: keep only `dail_sql` `original` (5-shot); rerun `dail_sql` `hybrid` + `steinermart`
    if B1_JSON.is_file():
        b1_raw = json.loads(B1_JSON.read_text(encoding="utf-8")).get("records", [])
        b1_kept, b1_stats = _rescore_bird_records(
            b1_raw,
            ROOT / "benchmarks" / "bird_mart_aug" / "real_bird_out",
            "batch1_prepared.json",
            keep_predicate=lambda r: r.get("system") == "dail_sql" and r.get("setting") == "original",
        )
        report["files"]["batch1"] = b1_stats
        if apply:
            B1_JSON.write_text(json.dumps({"records": b1_kept}, ensure_ascii=False), encoding="utf-8")

    # 2. Batch 2 Arm A: keep only `dail_sql` `original` (5-shot); rerun `dail_sql` `hybrid` + `steinermart`
    if B2A_JSON.is_file():
        b2a_raw = json.loads(B2A_JSON.read_text(encoding="utf-8")).get("records", [])
        b2a_kept, b2a_stats = _rescore_bird_records(
            b2a_raw,
            ROOT / "benchmarks" / "bird_mart_aug" / "batch2_out" / "a",
            "prepared.json",
            keep_predicate=lambda r: r.get("system") == "dail_sql" and r.get("setting") == "original",
        )
        report["files"]["batch2_arm_a"] = b2a_stats
        if apply:
            B2A_JSON.write_text(json.dumps({"records": b2a_kept}, ensure_ascii=False), encoding="utf-8")

    # 3. Batch 2 Arm B: keep & officially rescore all `mac_sql` + `din_sql`
    if B2B_JSON.is_file():
        b2b_raw = json.loads(B2B_JSON.read_text(encoding="utf-8")).get("records", [])
        b2b_kept, b2b_stats = _rescore_bird_records(
            b2b_raw,
            ROOT / "benchmarks" / "bird_mart_aug" / "batch2_out" / "b",
            "prepared.json",
            keep_predicate=lambda r: r.get("system") in {"mac_sql", "din_sql"},
        )
        report["files"]["batch2_arm_b"] = b2b_stats
        if apply:
            B2B_JSON.write_text(json.dumps({"records": b2b_kept}, ensure_ascii=False), encoding="utf-8")

    # 4. Batch 3 CHESS: keep & officially rescore all `chess`
    if B3C_JSON.is_file():
        b3c_raw = json.loads(B3C_JSON.read_text(encoding="utf-8")).get("records", [])
        b3c_kept, b3c_stats = _rescore_bird_records(
            b3c_raw,
            ROOT / "benchmarks" / "bird_mart_aug" / "batch3_out" / "chess",
            "prepared.json",
            keep_predicate=lambda r: r.get("system") == "chess",
        )
        report["files"]["batch3_chess"] = b3c_stats
        if apply:
            B3C_JSON.write_text(json.dumps({"records": b3c_kept}, ensure_ascii=False), encoding="utf-8")

    # 5. Batch 3 Spider 2.0-Lite: keep all 4 baselines (already scored via official compare_pandas_table); rerun `steinermart`
    if B3S_JSON.is_file():
        b3s_raw = json.loads(B3S_JSON.read_text(encoding="utf-8")).get("records", [])
        b3s_kept = [r for r in b3s_raw if r.get("system") != "steinermart"]
        report["files"]["batch3_spider2"] = {
            "total_before": len(b3s_raw),
            "kept_clean": len(b3s_kept),
            "queued_for_rerun": len(b3s_raw) - len(b3s_kept),
        }
        if apply:
            B3S_JSON.write_text(json.dumps({"records": b3s_kept}, ensure_ascii=False), encoding="utf-8")

    report["total_queued_llm_runs"] = sum(
        int(v.get("queued_for_rerun", 0)) for v in report["files"].values()
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-orm", action="store_true", help="Rebuild all *_orm.duckdb slices cleanly")
    parser.add_argument("--audit", action="store_true", help="Read-only audit of rescoring & rerun counts")
    parser.add_argument("--apply-state", action="store_true", help="Backup results, rescore clean baselines, strip affected rows")
    parser.add_argument("--bird-sqlite-dir", type=Path, default=BIRD_ROOT_DEFAULT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.rebuild_orm:
        rebuilt = rebuild_all_orms(args.bird_sqlite_dir, workers=args.workers)
        print(json.dumps({"rebuilt_orm_duckdbs": rebuilt}, ensure_ascii=False))

    if args.audit or args.apply_state:
        rep = audit_or_apply_state(apply=bool(args.apply_state))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
