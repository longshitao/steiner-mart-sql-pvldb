#!/usr/bin/env python3
"""Head-to-Head SOTA Evaluation on the Chinese Enterprise Hybrid Warehouse (`mart_slice_mp`).

Evaluates pinned external SOTA Text-to-SQL systems (`DAIL-SQL 0-shot`, `DIN-SQL`,
`MAC-SQL`, and `CHESS IR+SS+CG`) alongside `SteinerMart` under the identical
`deepseek-flash` backbone (`T=0.0`, 32-way concurrency, 60s circuit breaker) over:
  1. `M1–M64` (`60` SQL-querying operational scenarios / `64` total)
  2. `H1–H24` (`22` blind held-out SQL scenarios / `24` total)

Fairness Guarantees:
  - Exports ONLY the 31 modeled enterprise tables from `S7` (which already includes
    `slice_meta`; 31 physical warehouse tables, 524 columns, 30 FKs total) into a
    read-only SQLite database (`mp_warehouse.sqlite`), completely excluding SteinerMart's
    internal metadata tables (`briefing_sections`, `orm_search_card`, `intent_lexicon`,
    `golden_case_store`, etc.).
  - Compiles all declared `PRIMARY KEY` and `30` `FOREIGN KEY` constraints directly into
    `CREATE TABLE` DDL and `tables.json`.
  - Exports all 432 column Chinese business labels and raw View-1 engineering comments
    (including defensive negative warnings) into `database_description/*.csv` (`CHESS` /
    `DIN-SQL`), `tables.json` (`MAC-SQL`), and `notes` (`DAIL-SQL`).
  - Supplies the 1-line warehouse snapshot date anchor (`slice_meta.t_asof = 2026-10-01`,
    `office_name = 清源县级所`, `last_month = 2026-09-01..2026-09-30`) symmetrically to
    all baselines so no system fails merely from SQLite `DATE('now')` drift.
  - Scores pure SQL Execution Accuracy (`SQL-EX`) on returned query rows without
    penalizing external baselines for omitting SteinerMart tools or prose briefings.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import decimal
import io
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.orm_schema.render_schema_catalog import load_s7_yaml_text, load_schema_catalog
from benchmarks.bird_mart_aug.real_bird_batch1 import create_sqls
from benchmarks.bird_mart_aug.run_batch1 import enrich_paper_telemetry, mentions_metric
from benchmarks.bird_mart_aug.run_batch2 import (
    ModelCallFailed,
    _resolve_endpoint,
    _run_din_tracked,
    _run_mac_tracked,
    _save_atomic,
)
from benchmarks.bird_mart_aug.run_batch3 import (
    _complete_usage_spider2,
    _execute_sqlite_dataframe,
    _run_chess_tracked,
    build_batch3_timeout_record,
    compare_spider2_pandas_table,
    configure_loop_executor,
)
from benchmarks.bird_mart_aug.run_bird_mart_eval import extract_sql
from benchmarks.external_baselines.chess.adapter import (
    ensure_upstream as ensure_chess,
    warmup_chess_db_cache,
)
from benchmarks.external_baselines.dail_sql.adapter import (
    assemble_prompt,
    ensure_upstream as ensure_dail,
)
from benchmarks.external_baselines.din_sql.adapter import (
    column_descriptions,
    ensure_upstream as ensure_din,
    load_parts,
    schema_with_samples,
)
from benchmarks.external_baselines.mac_sql.adapter import (
    ensure_upstream as ensure_mac,
    link_database,
    warmup_db_infos as warmup_mac_db_infos,
)
from tests.orm_mart.harness.run_mart_agent import amount_set_match, amounts_from_rows
from tests.orm_mart.harness.scenarios_mp import MP_DB, cases_by_id as mp_cases_by_id
from tests.orm_mart.harness.scenarios_mp_heldout import (
    HELDOUT_24_IDS,
    _extract_cells,
    _num_matched,
    heldout_cases_by_id,
)

DEFAULT_OUT_DIR = ROOT / "benchmarks" / "bird_mart_aug" / "enterprise_out"
RESULTS_PATH = ROOT / "benchmarks" / "results" / "enterprise_sota_baselines.json"
STEINER_DS_M64_PATH = ROOT / "benchmarks" / "results" / "e2e_full64_deepseek_flash.json"
REF_FULL64_PATH = ROOT / "benchmarks" / "results" / "e2e_full64_full.json"
HELDOUT_PATH = ROOT / "benchmarks" / "results" / "e2e_heldout.json"

DB_ID = "mp_warehouse"
SLICE_CONTEXT_HINT = (
    "切片时间基准 (slice_meta): 当前分析快照日 t_asof = '2026-10-01'，"
    "所属营业所 office_name = '清源县级所'，完整上月为 '2026-09-01' 至 '2026-09-30'。"
)
EXTERNAL_SYSTEMS: tuple[str, ...] = ("dail_sql", "din_sql", "mac_sql", "chess")
PROSE_ONLY_TOKENS = frozenset(
    {
        "【术语偏差与口径说明】",
        "metric_store_asof.is_display_shop",
        "metric_store_asof.is_supermarket",
    }
)


def _q(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _duck_to_sqlite_type(dtype: str) -> str:
    u = (dtype or "").upper()
    if "BOOL" in u:
        return "BOOLEAN"
    if any(k in u for k in ("INT", "HUGEINT")):
        return "INTEGER"
    if any(k in u for k in ("DOUB", "FLOA", "REAL", "DEC", "NUM")):
        return "REAL"
    return "TEXT"


def _norm_sqlite_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, dt.datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, (int, float, str, bytes)):
        return v
    return str(v)


def prepare_enterprise_sqlite(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Export 31 S7 tables + `slice_meta` from `mart_slice_mp.duckdb` to SQLite + CSVs + `tables.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = out_dir / f"{DB_ID}.sqlite"
    desc_dir = out_dir / "database_description"
    desc_dir.mkdir(parents=True, exist_ok=True)
    tables_json_path = out_dir / "tables.json"

    catalog = load_schema_catalog(load_s7_yaml_text(db_path=MP_DB))
    s7_tables = {str(t["name"]): t for t in catalog["tables"]}
    export_tables = sorted(set(s7_tables.keys()) | {"slice_meta"})
    metric_names = sorted(t for t in export_tables if t.startswith("metric_"))

    fk_by_from: dict[str, list[tuple[str, str, str]]] = {}
    for rel in catalog.get("relationships") or []:
        ft = str(rel["from_table"])
        tt = str(rel["to_table"])
        if ft in export_tables and tt in export_tables:
            for fc, tc in rel.get("on") or []:
                fk_by_from.setdefault(ft, []).append((str(fc), tt, str(tc)))

    dcon = duckdb.connect(str(MP_DB), read_only=True)
    try:
        card_rows = dcon.execute(
            """
            SELECT table_name, column_name, business_name, snippet
            FROM orm_search_card
            WHERE kind = 'column' AND column_name IS NOT NULL
            """
        ).fetchall()
        col_docs: dict[tuple[str, str], tuple[str, str]] = {
            (str(t), str(c)): (str(ent or ""), str(snip or ""))
            for t, c, ent, snip in card_rows
        }

        if sqlite_path.exists():
            sqlite_path.unlink()
        scon = sqlite3.connect(sqlite_path)
        try:
            t_names_orig: list[str] = []
            t_names_human: list[str] = []
            c_names_orig: list[list[Any]] = [[-1, "*"]]
            c_names_human: list[list[Any]] = [[-1, "*"]]
            c_types: list[str] = ["text"]
            pk_indices: list[Any] = []
            fk_pairs: list[list[int]] = []
            col_idx_lookup: dict[tuple[str, str], int] = {}
            dail_notes: list[dict[str, str]] = []

            for tidx, tname in enumerate(export_tables):
                t_meta = s7_tables.get(tname, {})
                bname = str(t_meta.get("business_name") or tname)
                t_names_orig.append(tname)
                t_names_human.append(bname)

                desc_rows = dcon.execute(f"DESCRIBE {_q(tname)}").fetchall()
                pks = [str(p) for p in (t_meta.get("primary_key") or [])]
                if tname == "slice_meta" and not pks and desc_rows:
                    pks = [str(desc_rows[0][0])]
                fks = fk_by_from.get(tname, [])

                col_defs: list[str] = []
                csv_rows: list[dict[str, str]] = []
                col_names_list: list[str] = []
                cur_pk_idxs: list[int] = []

                for cname_raw, cdtype_raw, *_rest in desc_rows:
                    cname = str(cname_raw)
                    col_names_list.append(cname)
                    sq_type = _duck_to_sqlite_type(str(cdtype_raw))
                    col_defs.append(f"{_q(cname)} {sq_type}")

                    cidx = len(c_names_orig)
                    col_idx_lookup[(tname, cname)] = cidx
                    c_names_orig.append([tidx, cname])
                    ent, snip = col_docs.get((tname, cname), ("", ""))
                    clean_snip = " ".join(snip.split())
                    clean_ent = " ".join(ent.split()) or cname
                    human_label = f"{clean_ent} ({clean_snip})" if clean_snip and clean_snip != clean_ent else clean_ent
                    c_names_human.append([tidx, human_label[:200]])
                    c_types.append("number" if sq_type in {"INTEGER", "REAL"} else "text")
                    if cname in pks:
                        cur_pk_idxs.append(cidx)
                    if clean_snip:
                        dail_notes.append({"table": tname, "column": cname, "note": clean_snip[:220]})
                    csv_rows.append(
                        {
                            "original_column_name": cname,
                            "column_name": clean_ent,
                            "column_description": clean_snip,
                            "value_description": "",
                        }
                    )

                if len(cur_pk_idxs) == 1:
                    pk_indices.append(cur_pk_idxs[0])
                elif len(cur_pk_idxs) > 1:
                    pk_indices.append(cur_pk_idxs)

                constraints: list[str] = []
                if pks:
                    constraints.append(f"PRIMARY KEY ({', '.join(_q(p) for p in pks)})")
                seen_fk = set()
                for fc, tt, tc in fks:
                    if (fc, tt, tc) in seen_fk or fc not in col_names_list:
                        continue
                    seen_fk.add((fc, tt, tc))
                    constraints.append(f"FOREIGN KEY ({_q(fc)}) REFERENCES {_q(tt)}({_q(tc)})")

                ddl = f"CREATE TABLE {_q(tname)} (\n  " + ",\n  ".join(col_defs + constraints) + "\n)"
                scon.execute(ddl)

                data_rows = dcon.execute(f"SELECT * FROM {_q(tname)}").fetchall()
                if data_rows:
                    placeholders = ", ".join("?" for _ in col_names_list)
                    norm_data = [tuple(_norm_sqlite_val(v) for v in row) for row in data_rows]
                    scon.executemany(f"INSERT INTO {_q(tname)} VALUES ({placeholders})", norm_data)

                with (desc_dir / f"{tname}.csv").open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(
                        fh,
                        fieldnames=["original_column_name", "column_name", "column_description", "value_description"],
                    )
                    writer.writeheader()
                    writer.writerows(csv_rows)

            for ft, fks in fk_by_from.items():
                seen_pair = set()
                for fc, tt, tc in fks:
                    f_i = col_idx_lookup.get((ft, fc))
                    t_i = col_idx_lookup.get((tt, tc))
                    if f_i is not None and t_i is not None and (f_i, t_i) not in seen_pair:
                        seen_pair.add((f_i, t_i))
                        fk_pairs.append([f_i, t_i])

            scon.commit()
        finally:
            scon.close()
    finally:
        dcon.close()

    tables_entry = {
        "db_id": DB_ID,
        "table_names_original": t_names_orig,
        "table_names": t_names_human,
        "column_names_original": c_names_orig,
        "column_names": c_names_human,
        "column_types": c_types,
        "primary_keys": pk_indices,
        "foreign_keys": fk_pairs,
    }
    t_json_str = json.dumps([tables_entry], ensure_ascii=False)
    if not tables_json_path.is_file() or tables_json_path.read_text(encoding="utf-8") != t_json_str:
        tables_json_path.write_text(t_json_str, encoding="utf-8")

    mac_root = out_dir / "mac_db"
    link_database(sqlite_path, mac_root, DB_ID)
    warmup_mac_db_infos(ensure_mac(), sqlite_root=mac_root, tables_json=tables_json_path)
    warmup_chess_db_cache(sqlite_path, desc_dir=desc_dir)

    meta = {
        "sqlite_path": str(sqlite_path),
        "desc_dir": str(desc_dir),
        "tables_json": str(tables_json_path),
        "mac_root": str(mac_root),
        "n_tables": len(export_tables),
        "n_fks": len(fk_pairs),
        "n_columns": len(c_names_orig) - 1,
        "metric_names": metric_names,
        "dail_notes": dail_notes,
    }
    (out_dir / "prepared_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _duckdb_dataframe(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    cur = con.execute(sql)
    cols = [str(d[0]) for d in (cur.description or [])]
    rows = cur.fetchall()
    norm_rows = [[_norm_sqlite_val(v) for v in r] for r in rows]
    raw_df = pd.DataFrame(norm_rows, columns=cols)
    if raw_df.empty and not cols:
        return raw_df
    buf = io.StringIO()
    raw_df.to_csv(buf, index=False)
    buf.seek(0)
    try:
        return pd.read_csv(buf)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=cols)


def build_m64_reference_gold() -> dict[str, dict[str, Any]]:
    """Build deterministic SQL-result reference targets for all 64 cases in `M1–M64`."""
    ref_cases = json.loads(REF_FULL64_PATH.read_text(encoding="utf-8"))["runs"]["qwen-max::full"]["cases"]
    specs = mp_cases_by_id()
    con = duckdb.connect(str(MP_DB), read_only=True)
    out: dict[str, dict[str, Any]] = {}
    try:
        for i in range(1, 65):
            cid = f"m{i}"
            sp = specs[cid]
            ref_sql = str(ref_cases[cid].get("last_sql") or "").strip()
            is_sql_case = bool(ref_sql)
            ref_df = _duckdb_dataframe(con, ref_sql) if is_sql_case else pd.DataFrame()
            out[cid] = {
                "case_id": cid,
                "question": "\n".join(sp.get("turns") or []),
                "is_sql_case": is_sql_case,
                "expect_no_duckdb": bool(sp.get("expect_no_duckdb")),
                "ref_sql": ref_sql,
                "ref_df": ref_df,
                "spec": sp,
            }
    finally:
        con.close()
    return out


def _cell_blob_from_df(df: pd.DataFrame) -> tuple[str, list[dict[str, Any]]]:
    parts: list[str] = []
    dict_rows: list[dict[str, Any]] = []
    cols = [str(c) for c in df.columns]
    for row in df.itertuples(index=False, name=None):
        d: dict[str, Any] = {}
        for c, v in zip(cols, row):
            if pd.isna(v):
                d[c] = None
                continue
            d[c] = v
            if isinstance(v, float) and math.isfinite(v):
                parts.extend([str(v), f"{v:.1f}", f"{v:.2f}", str(int(round(v))) if abs(v - round(v)) < 1e-6 else ""])
                if abs(v) <= 1.0:
                    pct = v * 100.0
                    parts.extend([f"{pct:.1f}", f"{pct:.1f}%", f"{pct:.2f}", f"{pct:.2f}%"])
            else:
                parts.append(str(v))
        dict_rows.append(d)
    blob = "\n".join(p for p in parts if p)
    blob += "\n" + re.sub(r"(?<=\d),(?=\d)", "", blob)
    return blob, dict_rows


def score_m64_sql(
    sql: str,
    target: dict[str, Any],
    *,
    sqlite_path: Path | None = None,
    use_duckdb: bool = False,
) -> dict[str, Any]:
    """Objective SQL-result-only scorer for `M1–M64` (zero prose or tool-call requirements)."""
    cid = target["case_id"]
    sp = target["spec"]
    if not target["is_sql_case"]:
        # Non-SQL abstention / chitchat case: SQL-only generators issue SQL and therefore fail abstention
        if not (sql or "").strip():
            return {"valid_sql": True, "sql_ex": True, "is_sql_case": False, "error": ""}
        return {"valid_sql": True, "sql_ex": False, "is_sql_case": False, "error": "abstention_case_issued_sql"}

    if not (sql or "").strip():
        return {"valid_sql": False, "sql_ex": False, "is_sql_case": True, "error": "empty_sql"}

    try:
        if use_duckdb:
            con = duckdb.connect(str(MP_DB), read_only=True)
            try:
                pred_df = _duckdb_dataframe(con, sql)
            finally:
                con.close()
        else:
            assert sqlite_path is not None
            pred_df = _execute_sqlite_dataframe(sqlite_path, sql, timeout_s=20.0)
    except Exception as exc:
        return {"valid_sql": False, "sql_ex": False, "is_sql_case": True, "error": str(exc)}

    # Zero-row ground-truth queries (e.g., m19, m44, m58, m60): empty result OR all-zero count/sum
    ref_df = target["ref_df"]
    if ref_df.empty:
        if pred_df.empty:
            return {"valid_sql": True, "sql_ex": True, "is_sql_case": True, "error": ""}
        nums, _ = _extract_cells([tuple(r) for r in pred_df.itertuples(index=False, name=None)])
        ok_zero = bool(nums) and all(abs(x) < 1e-6 for x in nums)
        return {"valid_sql": True, "sql_ex": ok_zero, "is_sql_case": True, "error": "" if ok_zero else "expected_zero_or_empty"}

    # Check 1: Spider 2.0-Lite official DataFrame column-vector superset equivalence
    if not pred_df.empty:
        try:
            if compare_spider2_pandas_table(pred_df, ref_df, ignore_order=True) == 1:
                return {"valid_sql": True, "sql_ex": True, "is_sql_case": True, "error": ""}
        except Exception:
            pass

    # Check 2: Scenario ground-truth value & entity invariants (excluding prose headers)
    blob, dict_rows = _cell_blob_from_df(pred_df)
    has_spec_checks = False

    want_sets = sp.get("expect_amount_sets") or []
    if want_sets:
        has_spec_checks = True
        got = amounts_from_rows(dict_rows)
        if not any(amount_set_match(got, want) for want in want_sets):
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"amount_mismatch:{got}"}

    for grp in sp.get("expect_text_groups") or []:
        clean_grp = [re.sub(r"[家元笔次款个条%]$", "", g.strip()) for g in grp if g and g not in PROSE_ONLY_TOKENS]
        orig_grp = [g for g in grp if g and g not in PROSE_ONLY_TOKENS]
        cands = list(dict.fromkeys(orig_grp + [c for c in clean_grp if c]))
        if cands:
            has_spec_checks = True
            if not any(tok in blob for tok in cands):
                return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"missing_group:{orig_grp[:3]}"}

    expect_all = [t for t in (sp.get("expect_text_all") or []) if t not in PROSE_ONLY_TOKENS]
    if expect_all:
        has_spec_checks = True
        missing = [t for t in expect_all if t not in blob and t not in sql]
        if missing:
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"missing_all:{missing}"}

    expect_any = [t for t in (sp.get("expect_text_any") or []) if t not in PROSE_ONLY_TOKENS]
    if expect_any:
        has_spec_checks = True
        if not any(t in blob for t in expect_any):
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"missing_any:{expect_any}"}

    if has_spec_checks:
        return {"valid_sql": True, "sql_ex": True, "is_sql_case": True, "error": ""}

    return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": "df_mismatch"}


def score_heldout_sql_external(sql: str, spec: dict[str, Any], sqlite_path: Path) -> dict[str, Any]:
    """Score external SQLite SQL on `H1–H24` using the exact `evaluate_heldout_sql_ex` numeric/string checks."""
    if spec.get("expect_no_duckdb"):
        if not (sql or "").strip():
            return {"valid_sql": True, "sql_ex": True, "is_sql_case": False, "error": ""}
        return {"valid_sql": True, "sql_ex": False, "is_sql_case": False, "error": "abstention_case_issued_sql"}

    if not (sql or "").strip():
        return {"valid_sql": False, "sql_ex": False, "is_sql_case": True, "error": "empty_sql"}

    for fpat in spec.get("forbidden_sql_re") or []:
        if re.search(fpat, sql, flags=re.I):
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"forbidden_sql:{fpat}"}

    con = sqlite3.connect(f"file:{sqlite_path.resolve().as_posix()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + 20.0
    con.set_progress_handler(lambda: 1 if time.monotonic() >= deadline else 0, 10000)
    try:
        rows = con.execute(sql).fetchall()
    except Exception as exc:
        return {"valid_sql": False, "sql_ex": False, "is_sql_case": True, "error": str(exc)}
    finally:
        con.set_progress_handler(None, 0)
        con.close()

    cand_nums, cand_strs = _extract_cells(rows)
    accept_pct = bool(spec.get("accept_pct_scale"))
    for gs in spec.get("gold_strings") or []:
        if gs not in cand_strs and gs not in sql:
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"missing_str:{gs}"}
    for gn in spec.get("gold_numbers") or []:
        if not _num_matched(float(gn), cand_nums, accept_pct_scale=accept_pct):
            for tn in spec.get("trap_numbers") or []:
                if _num_matched(float(tn), cand_nums, accept_pct_scale=False):
                    return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"hit_trap:{tn}"}
            return {"valid_sql": True, "sql_ex": False, "is_sql_case": True, "error": f"missing_num:{gn}"}
    return {"valid_sql": True, "sql_ex": True, "is_sql_case": True, "error": ""}


async def run_external_baselines(
    meta: dict[str, Any],
    *,
    dest: Path = RESULTS_PATH,
    concurrency: int = 32,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    pool = configure_loop_executor(concurrency)
    base_url, api_key = _resolve_endpoint()
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=30.0)

    sqlite_path = Path(meta["sqlite_path"])
    desc_dir = Path(meta["desc_dir"])
    tables_json = Path(meta["tables_json"])
    mac_root = Path(meta["mac_root"])

    scon = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    try:
        ddl_sql = "\n\n".join(create_sqls(scon))
    finally:
        scon.close()
    din_schema = schema_with_samples(sqlite_path)
    din_descs = column_descriptions(desc_dir)

    dail_up = ensure_dail()
    mac_up = ensure_mac()
    din_parts = load_parts(ensure_din())
    chess_up = ensure_chess()

    m64_targets = build_m64_reference_gold()
    h24_specs = heldout_cases_by_id(MP_DB)

    items: list[dict[str, Any]] = []
    for cid in [f"m{i}" for i in range(1, 65)]:
        t = m64_targets[cid]
        for sys_name in EXTERNAL_SYSTEMS:
            items.append(
                {
                    "key": f"m64|{sys_name}|{cid}",
                    "suite": "m64",
                    "system": sys_name,
                    "qid": cid,
                    "db_id": DB_ID,
                    "setting": "hybrid",
                    "slice": "sql" if t["is_sql_case"] else "abstention",
                    "question": t["question"],
                    "has_gold": True,
                }
            )
    for hid in HELDOUT_24_IDS:
        sp = h24_specs[hid]
        for sys_name in EXTERNAL_SYSTEMS:
            items.append(
                {
                    "key": f"h24|{sys_name}|{hid}",
                    "suite": "h24",
                    "system": sys_name,
                    "qid": hid,
                    "db_id": DB_ID,
                    "setting": "hybrid",
                    "slice": "abstention" if sp.get("expect_no_duckdb") else "sql",
                    "question": "\n".join(sp.get("turns") or []),
                    "gold_sql": sp.get("gold_sql") or "",
                    "has_gold": True,
                }
            )

    state: dict[str, Any] = {"records": []}
    if dest.is_file():
        state = json.loads(dest.read_text(encoding="utf-8"))
    done = {
        r["key"]
        for r in state["records"]
        if r.get("status") not in {"rate_limited", "transport_error"}
    }
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()

    async def _eval_one(item: dict[str, Any]) -> dict[str, Any]:
        sys_name = item["system"]
        q_full = f"{item['question']}\n\n{SLICE_CONTEXT_HINT}"
        t0 = time.monotonic()
        base_rec = {
            "key": item["key"],
            "suite": item["suite"],
            "system": sys_name,
            "qid": item["qid"],
            "db_id": DB_ID,
            "setting": "hybrid",
            "slice": item["slice"],
        }
        try:
            if sys_name == "dail_sql":
                prompt = assemble_prompt(
                    upstream=dail_up,
                    schema_sql=ddl_sql,
                    question=item["question"],
                    evidence=SLICE_CONTEXT_HINT,
                    k_shot=0,
                    notes=meta["dail_notes"],
                )
                raw, err, ptok, ctok = await _complete_usage_spider2(client, prompt)
                if err in {"rate_limited", "transport_error"}:
                    return {**base_rec, "status": err, "ex_match": None, "valid_sql": False, "error": err}
                sql = extract_sql(raw)
                detail = {
                    "sql": sql,
                    "n_model_calls": 1,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "sql_attempts": 1 if sql else 0,
                    "sql_versions": 1 if sql else 0,
                    "sql_rewrites": 0,
                    "sql_history": [sql] if sql else [],
                    "elapsed_s": time.monotonic() - t0,
                }
            elif sys_name == "mac_sql":
                detail = await asyncio.to_thread(
                    _run_mac_tracked,
                    mac_up,
                    sqlite_root=mac_root,
                    tables_json=tables_json,
                    db_id=DB_ID,
                    question=item["question"],
                    evidence=SLICE_CONTEXT_HINT,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
            elif sys_name == "din_sql":
                detail = await asyncio.to_thread(
                    _run_din_tracked,
                    din_parts,
                    question=item["question"],
                    schema=din_schema,
                    columns_descriptions=din_descs,
                    hint=SLICE_CONTEXT_HINT,
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
                detail["sql"] = extract_sql(str(detail.get("sql") or ""))
            elif sys_name == "chess":
                detail = await asyncio.to_thread(
                    _run_chess_tracked,
                    chess_up,
                    sqlite_path=sqlite_path,
                    question=q_full,
                    evidence=SLICE_CONTEXT_HINT,
                    desc_dir=desc_dir,
                    extra_notes=[],
                    extra_fks=[],
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=timeout_s,
                    use_4k=True,
                )
            else:
                raise ValueError(f"Unknown system {sys_name}")
        except TimeoutError:
            raise asyncio.TimeoutError("question_timeout_60s")
        except ModelCallFailed as exc:
            return {**base_rec, "status": exc.kind, "ex_match": None, "valid_sql": False, "error": exc.kind}
        except Exception as exc:
            q_s = time.monotonic() - t0
            return enrich_paper_telemetry(
                {
                    **base_rec,
                    "status": "scored",
                    "valid_sql": False,
                    "ex_match": False,
                    "is_sql_case": item["slice"] == "sql",
                    "trap_hit": False,
                    "generated_sql": "",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                question_s=q_s,
            )

        sql = str(detail.get("sql") or "").strip()
        q_s = float(detail.get("elapsed_s") or (time.monotonic() - t0))
        if item["suite"] == "m64":
            sc = await asyncio.to_thread(
                score_m64_sql, sql, m64_targets[item["qid"]], sqlite_path=sqlite_path, use_duckdb=False
            )
        else:
            sc = await asyncio.to_thread(
                score_heldout_sql_external, sql, h24_specs[item["qid"]], sqlite_path
            )

        rec = {
            **base_rec,
            "status": "scored",
            "valid_sql": sc["valid_sql"],
            "ex_match": sc["sql_ex"],
            "is_sql_case": sc["is_sql_case"],
            "trap_hit": mentions_metric(sql, ["metric_sku_best_store"]),
            "error": sc["error"],
            "generated_sql": sql,
            "n_model_calls": int(detail.get("n_model_calls") or 1),
            "prompt_tokens": int(detail.get("prompt_tokens") or 0),
            "completion_tokens": int(detail.get("completion_tokens") or 0),
            "sql_attempts": int(detail.get("sql_attempts") or (1 if sql else 0)),
            "sql_versions": int(detail.get("sql_versions") or (1 if sql else 0)),
            "sql_rewrites": int(detail.get("sql_rewrites") or 0),
            "sql_history": list(detail.get("sql_history") or ([sql] if sql else [])),
        }
        return enrich_paper_telemetry(rec, question_s=q_s, gold_sql=str(item.get("gold_sql") or ""))

    async def _worker(item: dict[str, Any]) -> None:
        if item["key"] in done:
            return
        async with sem:
            try:
                rec = await asyncio.wait_for(_eval_one(item), timeout=timeout_s)
            except asyncio.TimeoutError:
                rec = build_batch3_timeout_record(item, arm="enterprise", timeout_s=timeout_s)
                rec["suite"] = item["suite"]
                rec["is_sql_case"] = item["slice"] == "sql"
            async with lock:
                state["records"] = [r for r in state["records"] if r.get("key") != rec["key"]]
                state["records"].append(rec)
                if rec.get("status") not in {"rate_limited", "transport_error"}:
                    done.add(rec["key"])
                _save_atomic(dest, state)
                if len(done) % 32 == 0 or len(done) == len(items):
                    print(f"[enterprise-sota] {len(done)}/{len(items)} completed", flush=True)

    try:
        await asyncio.gather(*[_worker(it) for it in items])
    finally:
        pool.shutdown(wait=False)
    return state


def verify_reference_scorer() -> dict[str, Any]:
    """Verify `score_m64_sql` scores `e2e_full64_full.json` 60/60 SQL (64/64 overall)."""
    targets = build_m64_reference_gold()
    full_cases = json.loads(REF_FULL64_PATH.read_text(encoding="utf-8"))["runs"]["qwen-max::full"]["cases"]
    sql_hits = 0
    sql_tot = 0
    all_hits = 0
    misses: list[tuple[str, str]] = []
    for i in range(1, 65):
        cid = f"m{i}"
        t = targets[cid]
        sql = str(full_cases[cid].get("last_sql") or "")
        sc = score_m64_sql(sql, t, use_duckdb=True)
        if t["is_sql_case"]:
            sql_tot += 1
            if sc["sql_ex"]:
                sql_hits += 1
            else:
                misses.append((cid, sc["error"]))
        if sc["sql_ex"]:
            all_hits += 1
    return {"sql_hits": sql_hits, "sql_total": sql_tot, "all_hits": all_hits, "misses": misses}


def _measure_steiner_transcript_tokens(md_path: Path) -> tuple[int, int]:
    """Return `(cumulative_uncached_tokens, unique_episode_tokens)` using `app.core.tokenizer.count_tokens`."""
    from app.core.tokenizer import count_tokens

    if not md_path.is_file():
        return 0, 0
    txt = md_path.read_text(encoding="utf-8")
    blocks = re.split(r"^## \[(\d+)\] role=`([^`]+)`", txt, flags=re.M)
    msgs: list[tuple[str, int, bool]] = []
    for k in range(1, len(blocks), 3):
        role = blocks[k + 1]
        raw = blocks[k + 2]
        parts = re.split(r"^### content\[\d+\]", raw, flags=re.M)[1:]
        payloads: list[str] = []
        for p in parts:
            m = re.search(r"```(?:json|text)\n(.*)\n```\s*(?:---\s*)?$", p.strip(), flags=re.S)
            if m:
                payloads.append(m.group(1))
        is_brief = "- **name**: `generate_brief_tool`" in raw
        msgs.append((role, count_tokens("\n".join(payloads)), is_brief))
    cum_prompt = 0
    cum_comp = 0
    running = 0
    for idx, (r, t, is_brief) in enumerate(msgs):
        if r == "assistant":
            if idx == len(msgs) - 1 and idx > 0 and msgs[idx - 1][2]:
                break
            cum_prompt += running
            cum_comp += t
        running += t
        if r == "tool" and is_brief:
            break
    return cum_prompt + cum_comp, running


def summarize_enterprise_sota(dest: Path = RESULTS_PATH) -> dict[str, Any]:
    """Summarize all 5 systems across `M1–M64` (`N_sql=60`, `N_all=64`) and `H1–H24` (`N_sql=22`, `N_all=24`)."""
    records = json.loads(dest.read_text(encoding="utf-8"))["records"]
    targets = build_m64_reference_gold()

    def _agg_ext(rows: list[dict[str, Any]], *, sql_only: bool) -> dict[str, Any]:
        sub = [r for r in rows if (r.get("is_sql_case") if sql_only else True)]
        n = len(sub)
        if n == 0:
            return {"n": 0}
        ex = sum(1 for r in sub if r.get("ex_match") is True)
        one = sum(1 for r in sub if r.get("oneshot_ok") is True)
        sla = sum(1 for r in sub if r.get("sla30_ok") is True)
        vsr = sum(1 for r in sub if r.get("valid_sql") is True)
        revs = [int(r.get("sql_rewrites") or 0) for r in sub]
        secs = [float(r.get("question_s") or 0.0) for r in sub]
        toks = [int(r.get("total_tokens") or 0) for r in sub]
        uniq_toks = [int(r.get("unique_episode_tokens") or r.get("total_tokens") or 0) for r in sub]
        return {
            "n": n,
            "ex_hits": ex,
            "ex_pct": round(100.0 * ex / n, 2),
            "oneshot_pct": round(100.0 * one / n, 2),
            "sla30_pct": round(100.0 * sla / n, 2),
            "vsr_pct": round(100.0 * vsr / n, 2),
            "avg_rewrites": round(sum(revs) / n, 2),
            "avg_s": round(sum(secs) / n, 2),
            "avg_tokens": int(round(sum(toks) / n)),
            "avg_unique_episode_tokens": int(round(sum(uniq_toks) / n)),
        }

    out: dict[str, Any] = {"m64_sql60": {}, "m64_all64": {}, "h24_sql22": {}, "h24_all24": {}}
    for sys_k in EXTERNAL_SYSTEMS:
        m_rows = [r for r in records if r.get("suite") == "m64" and r.get("system") == sys_k]
        h_rows = [r for r in records if r.get("suite") == "h24" and r.get("system") == sys_k]
        out["m64_sql60"][sys_k] = _agg_ext(m_rows, sql_only=True)
        out["m64_all64"][sys_k] = _agg_ext(m_rows, sql_only=False)
        out["h24_sql22"][sys_k] = _agg_ext(h_rows, sql_only=True)
        out["h24_all24"][sys_k] = _agg_ext(h_rows, sql_only=False)

    md_dir = ROOT / "tests" / "orm_mart" / "models" / "_review_stack" / "messages" / "_ablation" / "deepseek-flash__full"

    # Add SteinerMart (`deepseek-flash`) on M1-M64 if present
    if STEINER_DS_M64_PATH.is_file():
        ds_cases = json.loads(STEINER_DS_M64_PATH.read_text(encoding="utf-8"))["runs"]["deepseek-flash::full"]["cases"]
        sm_m_rows: list[dict[str, Any]] = []
        for i in range(1, 65):
            cid = f"m{i}"
            cr = ds_cases[cid]
            t = targets[cid]
            sc = score_m64_sql(str(cr.get("last_sql") or ""), t, use_duckdb=True)
            ex_ok = bool(cr.get("ok")) if not t["is_sql_case"] else bool(sc["sql_ex"])
            rev = int(cr.get("sql_rewrites") or 0)
            qs = float(cr.get("question_s") or 0.0)
            cum_tok, uniq_tok = _measure_steiner_transcript_tokens(md_dir / f"{cid}.md")
            sm_m_rows.append(
                {
                    "is_sql_case": t["is_sql_case"],
                    "ex_match": ex_ok,
                    "oneshot_ok": ex_ok and rev == 0,
                    "sla30_ok": ex_ok and qs <= 30.0,
                    "valid_sql": bool(cr.get("valid_sql")),
                    "sql_rewrites": rev,
                    "question_s": qs,
                    "total_tokens": cum_tok,
                    "unique_episode_tokens": uniq_tok,
                }
            )
        out["m64_sql60"]["steinermart"] = _agg_ext(sm_m_rows, sql_only=True)
        out["m64_all64"]["steinermart"] = _agg_ext(sm_m_rows, sql_only=False)

    # Add SteinerMart (`deepseek-flash`) on H1-H24 from frozen `e2e_heldout.json`
    if HELDOUT_PATH.is_file():
        h_cases = json.loads(HELDOUT_PATH.read_text(encoding="utf-8"))["runs"]["deepseek-flash::full"]["cases"]
        h_specs = heldout_cases_by_id(MP_DB)
        sm_h_rows: list[dict[str, Any]] = []
        for hid in HELDOUT_24_IDS:
            cr = h_cases[hid]
            is_sql = not bool(h_specs[hid].get("expect_no_duckdb"))
            ex_ok = bool(cr.get("sql_ex"))
            rev = int(cr.get("sql_rewrites") or 0)
            qs = float(cr.get("question_s") or 0.0)
            cum_tok, uniq_tok = _measure_steiner_transcript_tokens(md_dir / f"{hid}.md")
            sm_h_rows.append(
                {
                    "is_sql_case": is_sql,
                    "ex_match": ex_ok,
                    "oneshot_ok": ex_ok and rev == 0,
                    "sla30_ok": ex_ok and qs <= 30.0,
                    "valid_sql": bool(cr.get("valid_sql")),
                    "sql_rewrites": rev,
                    "question_s": qs,
                    "total_tokens": cum_tok,
                    "unique_episode_tokens": uniq_tok,
                }
            )
        out["h24_sql22"]["steinermart"] = _agg_ext(sm_h_rows, sql_only=True)
        out["h24_all24"]["steinermart"] = _agg_ext(sm_h_rows, sql_only=False)

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "run", "summary"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--question-timeout", type=float, default=60.0)
    args = parser.parse_args()

    if args.stage == "prepare":
        meta = prepare_enterprise_sqlite(args.out_dir)
        check = verify_reference_scorer()
        print(json.dumps({"meta_tables": meta["n_tables"], "meta_fks": meta["n_fks"], "meta_cols": meta["n_columns"], "scorer_check": check}, ensure_ascii=False, indent=2))
        if check["misses"]:
            return 2
        return 0

    if args.stage == "run":
        meta_path = args.out_dir / "prepared_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else prepare_enterprise_sqlite(args.out_dir)
        asyncio.run(run_external_baselines(meta, concurrency=args.concurrency, timeout_s=args.question_timeout))
        summary = summarize_enterprise_sota()
        full_data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        full_data["summary"] = summary
        RESULTS_PATH.write_text(json.dumps(full_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    summary = summarize_enterprise_sota()
    full_data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    full_data["summary"] = summary
    RESULTS_PATH.write_text(json.dumps(full_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
