"""Drive the pinned MAC-SQL agents. Prompts stay in the checkout.

``use_gold_schema`` stays false. The official LLM function is replaced so the
same Selector, Decomposer, and Refiner run against DeepSeek.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

PIN_PATH = Path(__file__).resolve().parent / "UPSTREAM.json"
UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"
USE_GOLD_SCHEMA = False
WITHOUT_SELECTOR = False


def load_pin() -> dict[str, Any]:
    return json.loads(PIN_PATH.read_text(encoding="utf-8"))


def ensure_upstream(dest: Path = UPSTREAM_DIR) -> Path:
    pin = load_pin()
    commit = str(pin["commit"])
    if dest.exists():
        current = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        if current != commit:
            raise RuntimeError(f"{dest} is {current}, pinned commit is {commit}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--filter=blob:none", str(pin["repo"]), str(dest)])
    subprocess.check_call(["git", "-C", str(dest), "checkout", commit])
    return dest


def link_database(sqlite_path: Path, root: Path, db_id: str) -> Path:
    """MAC-SQL opens ``{root}/{db_id}/{db_id}.sqlite``."""
    folder = root / db_id
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{db_id}.sqlite"
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    dest.symlink_to(sqlite_path.resolve())
    return dest


_MAC_TRACK = threading.local()


def _safe_refiner_execute_sql(self: Any, sql: str, db_id: str) -> dict[str, Any]:
    """Read-only, bounded-time SQLite execution for MAC-SQL Refiner across concurrent threads."""
    buf = getattr(_MAC_TRACK, "sqls", None)
    if isinstance(buf, list) and str(sql or "").strip():
        buf.append(str(sql).strip())
    db_path = Path(self.data_path) / db_id / f"{db_id}.sqlite"
    deadline = time.monotonic() + 15.0

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    try:
        conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as er:
        return {
            "sql": str(sql),
            "sqlite_error": str(" ".join(str(a) for a in er.args)),
            "exception_class": str(er.__class__),
        }
    conn.text_factory = lambda b: b.decode(errors="ignore")
    conn.set_progress_handler(_expired, 10000)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        return {
            "sql": str(sql),
            "data": result[:5],
            "sqlite_error": "",
            "exception_class": "",
        }
    except sqlite3.Error as er:
        return {
            "sql": str(sql),
            "sqlite_error": str(" ".join(str(a) for a in er.args)),
            "exception_class": str(er.__class__),
        }
    except Exception as exc:
        return {
            "sql": str(sql),
            "sqlite_error": str(exc.args),
            "exception_class": str(type(exc).__name__),
        }
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


_MANAGERS: dict[tuple[int, str, str], Any] = {}
_DB2INFOS_LOCK = threading.Lock()
_DB2INFOS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def warmup_db_infos(upstream: Path, *, sqlite_root: Path, tables_json: Path) -> dict[str, Any]:
    """Precompute or load cached MAC-SQL Selector.db2infos once outside per-question timers."""
    data_path = os.path.relpath(sqlite_root.resolve(), Path.cwd().resolve())
    cache_key = (data_path, str(tables_json.resolve()))
    with _DB2INFOS_LOCK:
        cached = _DB2INFOS_CACHE.get(cache_key)
        if cached is not None:
            return cached
        disk_cache = tables_json.with_suffix(".mac_db2infos.json")
        if disk_cache.is_file() and disk_cache.stat().st_mtime >= tables_json.stat().st_mtime:
            loaded = json.loads(disk_cache.read_text(encoding="utf-8"))
            # Convert fk_dict inner lists back to tuples as Selector expects
            for db_info in loaded.values():
                fk_d = db_info.get("fk_dict") or {}
                for tbl, fk_list in fk_d.items():
                    fk_d[tbl] = [tuple(x) for x in fk_list]
            _DB2INFOS_CACHE[cache_key] = loaded
            return loaded

        root = str(upstream)
        if root not in sys.path:
            sys.path.insert(0, root)
        from core import agents

        sibling_orig = tables_json.parent / "tables_original.mac_db2infos.json"
        orig_infos: dict[str, Any] = {}
        if tables_json.name == "tables_hybrid.json" and sibling_orig.is_file():
            orig_infos = json.loads(sibling_orig.read_text(encoding="utf-8"))

        if orig_infos:
            sel = agents.Selector(
                data_path=data_path,
                tables_json_path=str(tables_json),
                model_name="deepseek-flash",
                dataset_name="bird",
                lazy=True,
                without_selector=False,
            )
            built: dict[str, Any] = {}
            for db_id, db_dict in sel.db2dbjsons.items():
                prev_db = orig_infos.get(db_id) or {}
                prev_vals = prev_db.get("value_dict") or {}
                important_key_ids: set[int] = set()
                for cid in list(db_dict.get("primary_keys") or []) + list(db_dict.get("foreign_keys") or []):
                    if isinstance(cid, list):
                        important_key_ids.update(int(x) for x in cid)
                    else:
                        important_key_ids.add(int(cid))
                t_orig = db_dict["table_names_original"]
                c_orig = db_dict["column_names_original"]
                c_full = db_dict["column_names"]
                desc_d: dict[str, Any] = {}
                val_d: dict[str, Any] = {}
                pk_d: dict[str, list[str]] = {tb: [] for tb in t_orig}
                fk_d_out: dict[str, list[Any]] = {tb: [] for tb in t_orig}
                db_p = f"{sel.data_path}/{db_id}/{db_id}.sqlite"
                conn = sqlite3.connect(f"file:{Path(db_p).resolve().as_posix()}?mode=ro", uri=True)
                conn.text_factory = lambda b: b.decode(errors="ignore")
                cur = conn.cursor()
                try:
                    for tb_idx, tb_name in enumerate(t_orig):
                        col2dec = []
                        pure_cols = []
                        is_key_lst = []
                        for col_idx, (rt_idx, oc_name) in enumerate(c_orig):
                            if rt_idx != tb_idx:
                                continue
                            pure_cols.append(oc_name)
                            is_key_lst.append(col_idx in important_key_ids)
                            full_cn = str(c_full[col_idx][1]).replace("_", " ")
                            col2dec.append([oc_name, full_cn, ""])
                        desc_d[tb_name] = col2dec
                        if not tb_name.startswith("metric_") and tb_name in prev_vals:
                            val_d[tb_name] = prev_vals[tb_name]
                        else:
                            scols, stypes = sel._get_column_attributes(cur, tb_name)
                            val_d[tb_name] = sel._get_unique_column_values_str(
                                cur, tb_name, scols, stypes, pure_cols, is_key_lst
                            )
                finally:
                    cur.close()
                    conn.close()
                for f_idx, t_idx in db_dict.get("foreign_keys") or []:
                    ft = t_orig[c_orig[f_idx][0]]
                    fc = c_orig[f_idx][1]
                    tt = t_orig[c_orig[t_idx][0]]
                    tc = c_orig[t_idx][1]
                    fk_d_out[ft].append((fc, tt, tc))
                for pk_idx in db_dict.get("primary_keys") or []:
                    for cur_pk in (pk_idx if isinstance(pk_idx, list) else [pk_idx]):
                        pk_d[t_orig[c_orig[cur_pk][0]]].append(c_orig[cur_pk][1])
                built[db_id] = {
                    "desc_dict": desc_d,
                    "value_dict": val_d,
                    "pk_dict": pk_d,
                    "fk_dict": fk_d_out,
                }
            disk_cache.write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
            _DB2INFOS_CACHE[cache_key] = built
            return built

        sel = agents.Selector(
            data_path=data_path,
            tables_json_path=str(tables_json),
            model_name="deepseek-flash",
            dataset_name="bird",
            lazy=False,
            without_selector=False,
        )
        disk_cache.write_text(json.dumps(sel.db2infos, ensure_ascii=False), encoding="utf-8")
        _DB2INFOS_CACHE[cache_key] = sel.db2infos
        return sel.db2infos


def run_question_detailed(
    upstream: Path,
    *,
    sqlite_root: Path,
    tables_json: Path,
    db_id: str,
    question: str,
    evidence: str,
    call_model: Callable[..., str],
) -> dict[str, Any]:
    if USE_GOLD_SCHEMA or WITHOUT_SELECTOR:
        raise RuntimeError("Batch 2 does not enable MAC-SQL gold schema or skip the selector")
    root = str(upstream)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from core import agents, chat_manager
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MAC-SQL import failed. The pinned agents need func_timeout, pandas, and tiktoken "
            f"in the run environment ({exc})."
        ) from exc
    agents.LLM_API_FUC = call_model
    chat_manager.LLM_API_FUC = call_model
    chat_manager.ChatManager.ping_network = lambda self: None
    agents.Refiner._execute_sql = _safe_refiner_execute_sql
    shared_infos = warmup_db_infos(upstream, sqlite_root=sqlite_root, tables_json=tables_json)
    log_path = sqlite_root / "_mac_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Selector strips a leading slash, so an absolute path would miss the file.
    data_path = os.path.relpath(sqlite_root.resolve(), Path.cwd().resolve())
    key = (threading.get_ident(), data_path, str(tables_json.resolve()))
    manager = _MANAGERS.get(key)
    if manager is None:
        manager = chat_manager.ChatManager(
            data_path=data_path,
            tables_json_path=str(tables_json),
            log_path=str(log_path),
            model_name="deepseek-flash",
            dataset_name="bird",
            lazy=True,
            without_selector=False,
        )
        manager.chat_group[0].db2infos = shared_infos
        _MANAGERS[key] = manager
    message = {
        "idx": 0,
        "db_id": db_id,
        "query": question,
        "evidence": evidence,
        "extracted_schema": {},
        "ground_truth": "",
        "difficulty": "simple",
        "send_to": chat_manager.SYSTEM_NAME,
    }
    _MAC_TRACK.sqls = []
    try:
        manager.start(message)
        raw_sqls = list(getattr(_MAC_TRACK, "sqls", None) or [])
    finally:
        _MAC_TRACK.sqls = None
    pred_sql = str(message.get("pred") or message.get("final_sql") or "").strip()
    if pred_sql and (not raw_sqls or " ".join(raw_sqls[-1].split()) != " ".join(pred_sql.split())):
        raw_sqls.append(pred_sql)
    versions: list[str] = []
    for cand in raw_sqls:
        norm = " ".join(str(cand).split())
        if norm and (not versions or versions[-1] != norm):
            versions.append(norm)
    chosen = message.get("chosen_db_schem_dict") or {}
    return {
        "sql": pred_sql,
        "sql_attempts": max(len(raw_sqls), int(message.get("try_times") or 0)),
        "sql_versions": len(versions),
        "sql_rewrites": max(0, len(versions) - 1),
        "sql_history": versions,
        "linked_tables": sorted(str(k) for k in chosen.keys()) if isinstance(chosen, dict) else [],
        "pruned": bool(message.get("pruned")),
    }


def run_question(
    upstream: Path,
    *,
    sqlite_root: Path,
    tables_json: Path,
    db_id: str,
    question: str,
    evidence: str,
    call_model: Callable[..., str],
) -> str:
    return str(
        run_question_detailed(
            upstream,
            sqlite_root=sqlite_root,
            tables_json=tables_json,
            db_id=db_id,
            question=question,
            evidence=evidence,
            call_model=call_model,
        )["sql"]
    )
