"""Thread-safe, deterministic adapter for pinned CHESS (`CHESS_IR_SS_CG`).

Reads the five official prompt templates directly from the pinned CHESS checkout
(`3d6e835f858d26885d21d4bc0215aeecf855efbe`) without mutating upstream files or
using CHESS's process-global `DatabaseManager` singleton (unsafe under 32-way
multi-DB concurrency). Precomputes and caches per-database schema, sample values,
column value statistics, LSH 3-gram value index, and column descriptions once
before per-question timers start.

Pipeline stages match `run/configs/CHESS_IR_SS_CG.yaml` (`sampling_count=1`,
`temperature=0.0`):
  1. `extract_keywords` (`template_extract_keywords.txt`)
  2. `retrieve_entity` + `retrieve_context(top_k=5)`
  3. `select_tables` (`template_select_tables.txt`) + PK/FK connection closure
  4. `select_columns` (`template_select_columns.txt`) + PK/FK connection closure
  5. `generate_candidate_one` (`template_generate_candidate_one.txt`)
  6. Read-only SQLite execution check -> `revise_one` (`template_revise_one.txt`)
     when execution raises an error or returns an empty result `[]`.
"""
from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from benchmarks.bird_mart_aug.run_bird_mart_eval import extract_sql

PIN_PATH = Path(__file__).resolve().parent / "UPSTREAM.json"
UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"

_TEMPLATE_FILES: dict[str, str] = {
    "extract_keywords": "template_extract_keywords.txt",
    "select_tables": "template_select_tables.txt",
    "select_columns": "template_select_columns.txt",
    "generate_candidate_one": "template_generate_candidate_one.txt",
    "revise_one": "template_revise_one.txt",
}

_CACHE_LOCK = threading.Lock()
_DB_MEM_CACHE: dict[str, dict[str, Any]] = {}
_TEMPLATES_MEM: dict[str, dict[str, str]] = {}
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _tokenize_context_terms(text: str) -> set[str]:
    """Extract ASCII identifier/word tokens plus CJK character bigrams when present."""
    s = text or ""
    toks = {m.group(0).lower() for m in _WORD_RE.finditer(s) if len(m.group(0)) >= 2}
    for m in _CJK_RUN_RE.finditer(s):
        chunk = m.group(0)
        if len(chunk) >= 2:
            for i in range(len(chunk) - 1):
                toks.add(chunk[i : i + 2])
    return toks


def load_pin() -> dict[str, Any]:
    return json.loads(PIN_PATH.read_text(encoding="utf-8"))


def ensure_upstream(dest: Path = UPSTREAM_DIR) -> Path:
    pin = load_pin()
    commit = str(pin["commit"])
    if dest.exists():
        current = subprocess.check_output(
            ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
        ).strip()
        if current != commit:
            raise RuntimeError(f"{dest} is {current}, pinned commit is {commit}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--filter=blob:none", str(pin["repo"]), str(dest)])
    subprocess.check_call(["git", "-C", str(dest), "checkout", commit])
    return dest


def load_templates(upstream: Path = UPSTREAM_DIR) -> dict[str, str]:
    key = str(upstream.resolve())
    with _CACHE_LOCK:
        cached = _TEMPLATES_MEM.get(key)
        if cached is not None:
            return cached
        tdir = upstream / "templates"
        loaded: dict[str, str] = {}
        for name, filename in _TEMPLATE_FILES.items():
            p = tdir / filename
            if not p.is_file():
                raise RuntimeError(f"Missing pinned CHESS template: {p}")
            loaded[name] = p.read_text(encoding="utf-8")
        _TEMPLATES_MEM[key] = loaded
        return loaded


def _fill_chess_template(template: str, fields: dict[str, Any]) -> str:
    """Substitute CHESS `{PLACEHOLDER}` tokens while unescaping `{{` / `}}` literals."""
    out = template.replace("{{", "\x00OPEN_BRACE\x00").replace("}}", "\x00CLOSE_BRACE\x00")
    for k, v in fields.items():
        out = out.replace("{" + k + "}", "" if v is None else str(v))
    return out.replace("\x00OPEN_BRACE\x00", "{").replace("\x00CLOSE_BRACE\x00", "}")


def _q(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _ngrams(text: str, n: int = 3) -> frozenset[str]:
    s = (text or "").lower()
    if not s:
        return frozenset()
    eff_n = 2 if _CJK_RUN_RE.search(s) else n
    if len(s) < eff_n:
        return frozenset({s})
    return frozenset(s[i : i + eff_n] for i in range(len(s) - eff_n + 1))


def _load_csv_descriptions(desc_dir: Path | None) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = {}
    if desc_dir is None or not desc_dir.is_dir():
        return out
    for csv_path in sorted(desc_dir.glob("*.csv")):
        tlow = csv_path.stem.lower()
        raw = csv_path.read_bytes()
        text = ""
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        reader = csv.DictReader(text.splitlines())
        tmap: dict[str, dict[str, str]] = {}
        for row in reader:
            norm = {
                (k or "").strip().lower(): (v or "").strip()
                for k, v in (row or {}).items()
                if k is not None
            }
            orig = norm.get("original_column_name") or ""
            if not orig:
                continue
            tmap[orig.lower()] = {
                "column_name": " ".join((norm.get("column_name") or "").split()),
                "column_description": " ".join((norm.get("column_description") or "").split()),
                "value_description": " ".join((norm.get("value_description") or "").split()),
            }
        if tmap:
            out[tlow] = tmap
    return out


def warmup_chess_db_cache(
    sqlite_path: Path,
    *,
    desc_dir: Path | None = None,
    extra_notes: list[dict[str, str]] | None = None,
    extra_fks: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Precompute or load cached CHESS schema, value statistics, and entity index."""
    resolved = sqlite_path.resolve()
    notes_sig = hashlib.sha1(
        json.dumps(
            {
                "desc_dir": str(desc_dir.resolve()) if desc_dir and desc_dir.is_dir() else "",
                "notes": extra_notes or [],
                "fks": extra_fks or [],
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:12]
    mem_key = f"{resolved}#{notes_sig}"
    with _CACHE_LOCK:
        if mem_key in _DB_MEM_CACHE:
            return _DB_MEM_CACHE[mem_key]
        disk_path = sqlite_path.with_name(f"{sqlite_path.stem}.{notes_sig}.chess_cache.json")
        if disk_path.is_file() and disk_path.stat().st_mtime >= sqlite_path.stat().st_mtime:
            data = json.loads(disk_path.read_text(encoding="utf-8"))
            _DB_MEM_CACHE[mem_key] = data
            return data

    csv_descs = _load_csv_descriptions(desc_dir)
    note_lookup = {
        (str(n["table"]).lower(), str(n["column"]).lower()): str(n["note"])
        for n in (extra_notes or [])
        if n.get("table") and n.get("column") and n.get("note")
    }

    con = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        table_rows = con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables_meta: dict[str, Any] = {}
        actual_tname_by_low = {str(r[0]).lower(): str(r[0]) for r in table_rows}

        for raw_t, raw_ddl in table_rows:
            tname = str(raw_t)
            info = con.execute(f"PRAGMA table_info({_q(tname)})").fetchall()
            cols_meta: dict[str, Any] = {}
            pks: list[str] = []
            for _cid, cname, ctype, notnull, _dflt, pk in info:
                cs = str(cname)
                if int(pk or 0) > 0:
                    pks.append(cs)
                cols_meta[cs] = {
                    "type": str(ctype or "TEXT"),
                    "notnull": bool(notnull),
                    "primary_key": int(pk or 0) > 0,
                    "foreign_keys": [],
                    "referenced_by": [],
                    "examples": [],
                    "value_statics": "",
                    "column_name": "",
                    "column_description": "",
                    "value_description": "",
                    "lsh_values": [],
                }
            tables_meta[tname] = {
                "ddl": str(raw_ddl or ""),
                "pks": pks,
                "columns": cols_meta,
            }

        # Declared + extra FKs
        fk_triples: list[tuple[str, str, str, str]] = []
        for tname in tables_meta:
            for fk in con.execute(f"PRAGMA foreign_key_list({_q(tname)})").fetchall():
                if int(fk[1]) != 0:
                    continue
                ft_col = str(fk[3] or "")
                tt_raw = str(fk[2] or "")
                tt_name = actual_tname_by_low.get(tt_raw.lower())
                if not tt_name or not ft_col:
                    continue
                tt_col_raw = str(fk[4] or "")
                if not tt_col_raw:
                    tpks = tables_meta[tt_name]["pks"]
                    tt_col_raw = tpks[0] if tpks else ""
                tt_col = next(
                    (c for c in tables_meta[tt_name]["columns"] if c.lower() == tt_col_raw.lower()),
                    "",
                )
                ft_actual = next(
                    (c for c in tables_meta[tname]["columns"] if c.lower() == ft_col.lower()),
                    "",
                )
                if ft_actual and tt_col:
                    fk_triples.append((tname, ft_actual, tt_name, tt_col))

        for efk in extra_fks or []:
            st = actual_tname_by_low.get(str(efk.get("from_table") or "").lower())
            dt_t = actual_tname_by_low.get(str(efk.get("to_table") or "").lower())
            if not st or not dt_t:
                continue
            sc = next(
                (c for c in tables_meta[st]["columns"] if c.lower() == str(efk.get("from_col") or "").lower()),
                "",
            )
            dc = next(
                (c for c in tables_meta[dt_t]["columns"] if c.lower() == str(efk.get("to_col") or "").lower()),
                "",
            )
            if sc and dc:
                fk_triples.append((st, sc, dt_t, dc))

        seen_fks: set[tuple[str, str, str, str]] = set()
        for st, sc, dt_t, dc in fk_triples:
            if (st, sc, dt_t, dc) in seen_fks:
                continue
            seen_fks.add((st, sc, dt_t, dc))
            tables_meta[st]["columns"][sc]["foreign_keys"].append([dt_t, dc])
            tables_meta[dt_t]["columns"][dc]["referenced_by"].append([st, sc])
            if not tables_meta[dt_t]["pks"]:
                tables_meta[dt_t]["columns"][dc]["primary_key"] = True

        # Single-pass stats per table (chunked by 25 columns to stay fast & SQLite-safe)
        for tname, tdata in tables_meta.items():
            col_names = list(tdata["columns"].keys())
            if not col_names:
                continue
            qt = _q(tname)
            for start in range(0, len(col_names), 25):
                batch = col_names[start : start + 25]
                exprs: list[str] = []
                for c in batch:
                    qc = _q(c)
                    exprs.extend(
                        [
                            f"COUNT({qc})",
                            f"COUNT(DISTINCT {qc})",
                            f"SUM(CASE WHEN {qc} IS NULL THEN 1 ELSE 0 END)",
                        ]
                    )
                try:
                    stat_row = con.execute(
                        f"SELECT {', '.join(exprs)} FROM (SELECT * FROM {qt} LIMIT 100000)"
                    ).fetchone()
                except sqlite3.Error:
                    stat_row = None
                if stat_row:
                    for idx, c in enumerate(batch):
                        tot_c = int(stat_row[3 * idx] or 0)
                        dist_c = int(stat_row[3 * idx + 1] or 0)
                        null_c = int(stat_row[3 * idx + 2] or 0)
                        tdata["columns"][c]["value_statics"] = (
                            f"Total count {tot_c} - Distinct count {dist_c} - Null count {null_c}"
                        )
                        tdata["columns"][c]["_distinct_est"] = dist_c

            tdesc = csv_descs.get(tname.lower(), {})
            for c, cmeta in tdata["columns"].items():
                qc = _q(c)
                dist_est = int(cmeta.pop("_distinct_est", 0) or 0)
                ctype_u = cmeta["type"].upper()
                is_text_like = not any(
                    k in ctype_u for k in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC", "BLOB")
                )
                # Examples (categorical < 20 -> up to 5; else date/other -> up to 3 short examples)
                try:
                    lim = 5 if (0 < dist_est < 20) else 3
                    ex_rows = con.execute(
                        f"SELECT DISTINCT {qc} FROM (SELECT {qc} FROM {qt} LIMIT 50000) WHERE {qc} IS NOT NULL LIMIT {lim}"
                    ).fetchall()
                except sqlite3.Error:
                    ex_rows = []
                examples: list[str] = []
                for (val,) in ex_rows:
                    s = str(val)
                    if s and len(s) < 50:
                        examples.append(s)
                cmeta["examples"] = examples

                # Entity value index for text columns (capped at 400 distinct short strings)
                if is_text_like and dist_est > 0:
                    try:
                        vrows = con.execute(
                            f"SELECT DISTINCT {qc} FROM (SELECT {qc} FROM {qt} LIMIT 50000) WHERE {qc} IS NOT NULL LIMIT 400"
                        ).fetchall()
                    except sqlite3.Error:
                        vrows = []
                    lsh_vals: list[str] = []
                    for (val,) in vrows:
                        sv = str(val).strip()
                        if 1 <= len(sv) <= 64 and "\n" not in sv:
                            lsh_vals.append(sv)
                    cmeta["lsh_values"] = lsh_vals

                dentry = tdesc.get(c.lower(), {})
                cmeta["column_name"] = dentry.get("column_name", "")
                cdesc = dentry.get("column_description", "")
                note = note_lookup.get((tname.lower(), c.lower()), "")
                if note:
                    cdesc = f"{cdesc}; {note}" if cdesc else note
                cmeta["column_description"] = cdesc
                cmeta["value_description"] = dentry.get("value_description", "")
    finally:
        con.close()

    payload = {"db_path": str(resolved), "tables": tables_meta}
    with _CACHE_LOCK:
        disk_path = sqlite_path.with_name(f"{sqlite_path.stem}.{notes_sig}.chess_cache.json")
        tmp = disk_path.with_name(disk_path.name + f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(disk_path)
        _DB_MEM_CACHE[mem_key] = payload
    return payload


def _parse_python_list(raw: str) -> list[str]:
    text = (raw or "").strip()
    if "```python" in text:
        text = text.split("```python", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    cand = match.group(0) if match else text
    try:
        val = ast.literal_eval(cand)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        pass
    try:
        val = json.loads(cand)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        pass
    return list(_tokenize_context_terms(raw or ""))[:12]


def _parse_json_obj(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    for candidate in (text, re.sub(r"[\r\n\t]+", " ", text)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        blob = m.group(0)
        for candidate in (blob, re.sub(r"[\r\n\t]+", " ", blob)):
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return {}


def _parse_final_answer_sql(raw: str) -> str:
    text = raw or ""
    if "<FINAL_ANSWER>" in text and "</FINAL_ANSWER>" in text:
        inner = text.split("<FINAL_ANSWER>", 1)[1].split("</FINAL_ANSWER>", 1)[0]
        cleaned = inner.replace("```sql", "").replace("```", "").strip()
        cleaned = " ".join(cleaned.split())
        if cleaned:
            return cleaned
    if "<FINAL_ANSWER>" in text:
        inner = text.split("<FINAL_ANSWER>", 1)[1]
        cleaned = inner.replace("```sql", "").replace("```", "").strip()
        cleaned = " ".join(cleaned.split())
        if cleaned:
            return cleaned
    return extract_sql(text)


def _retrieve_entities_and_columns(
    db_cache: dict[str, Any],
    keywords: list[str],
    question: str,
    hint: str,
) -> tuple[dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Deterministic local CHESS `RetrieveEntity` (3-gram Jaccard LSH + SequenceMatcher)."""
    tables = db_cache["tables"]
    # 1. Similar column names
    pot_cols: list[str] = []
    for kw in keywords:
        kw_s = kw.strip()
        if not kw_s:
            continue
        pot_cols.append(kw_s)
        if "=" in kw_s:
            pot_cols.append(kw_s.split("=", 1)[0].strip())
        if " " in kw_s:
            pot_cols.extend(p.strip() for p in kw_s.split() if p.strip())

    similar_columns: dict[str, list[str]] = {}
    for tname, tdata in tables.items():
        for cname in tdata["columns"]:
            c_norm = cname.lower().replace(" ", "").replace("_", "").rstrip("s")
            if not c_norm:
                continue
            for pc in pot_cols:
                p_norm = pc.lower().replace(" ", "").replace("_", "").rstrip("s")
                if p_norm and difflib.SequenceMatcher(None, c_norm, p_norm).ratio() >= 0.9:
                    similar_columns.setdefault(tname, [])
                    if cname not in similar_columns[tname]:
                        similar_columns[tname].append(cname)
                    break

    # 2. Similar cell values (3-gram Jaccard top-10 -> edit distance >= 0.3 -> >= 0.9 * max)
    substrings: list[str] = []
    seen_sub: set[str] = set()
    for kw in keywords:
        kw_s = kw.strip()
        if not kw_s:
            continue
        cands = [kw_s]
        if "=" in kw_s:
            rhs = kw_s.split("=", 1)[1].strip().strip("'\"")
            if rhs:
                cands.append(rhs)
        if " " in kw_s:
            parts = [p.strip() for p in kw_s.split() if len(p.strip()) >= 2]
            cands.extend(parts[:6])
        for s in cands:
            sl = s.lower()
            if sl and sl not in seen_sub:
                seen_sub.add(sl)
                substrings.append(s)

    substrings = substrings[:24]
    per_col_hits: dict[tuple[str, str], list[tuple[float, str]]] = {}
    for sub in substrings:
        q_grams = _ngrams(sub, 3)
        if not q_grams:
            continue
        scored_lsh: list[tuple[float, str, str, str]] = []
        for tname, tdata in tables.items():
            for cname, cmeta in tdata["columns"].items():
                for val in cmeta.get("lsh_values") or ():
                    v_grams = _ngrams(val, 3)
                    if not v_grams:
                        continue
                    inter = len(q_grams & v_grams)
                    if inter == 0:
                        continue
                    jacc = inter / len(q_grams | v_grams)
                    if jacc >= 0.15:
                        scored_lsh.append((jacc, tname, cname, val))
        scored_lsh.sort(key=lambda x: x[0], reverse=True)
        for _jacc, tname, cname, val in scored_lsh[:10]:
            ed = difflib.SequenceMatcher(None, sub.lower(), val.lower()).ratio()
            if ed >= 0.3:
                per_col_hits.setdefault((tname, cname), []).append((ed, val))

    schema_with_examples: dict[str, dict[str, list[str]]] = {}
    for (tname, cname), items in per_col_hits.items():
        max_ed = max(ed for ed, _ in items)
        kept: list[str] = []
        for ed, val in sorted(items, key=lambda x: (-x[0], x[1])):
            if ed >= 0.9 * max_ed and val not in kept:
                kept.append(val)
            if len(kept) >= 5:
                break
        if kept:
            schema_with_examples.setdefault(tname, {})[cname] = kept

    return similar_columns, schema_with_examples


def _retrieve_context(
    db_cache: dict[str, Any],
    keywords: list[str],
    question: str,
    hint: str,
    top_k: int = 5,
) -> dict[str, dict[str, dict[str, str]]]:
    """Deterministic local CHESS `RetrieveContext` (lexical TF-IDF + SequenceMatcher top-k)."""
    docs: list[tuple[str, str, set[str], dict[str, str]]] = []
    df: dict[str, int] = {}
    for tname, tdata in db_cache["tables"].items():
        for cname, cmeta in tdata["columns"].items():
            blob = " ".join(
                [
                    tname,
                    cname,
                    cmeta.get("column_name") or "",
                    cmeta.get("column_description") or "",
                    cmeta.get("value_description") or "",
                ]
            )
            toks = _tokenize_context_terms(blob)
            for tok in toks:
                df[tok] = df.get(tok, 0) + 1
            docs.append(
                (
                    tname,
                    cname,
                    toks,
                    {
                        "column_name": cmeta.get("column_name") or "",
                        "column_description": cmeta.get("column_description") or "",
                        "value_description": cmeta.get("value_description") or "",
                    },
                )
            )
    if not docs:
        return {}
    n_docs = len(docs)
    queries = [f"{question} {kw}".strip() for kw in (keywords or [""])[:10]]
    if hint:
        queries.extend([f"{hint} {kw}".strip() for kw in (keywords or [""])[:6]])

    best_by_col: dict[tuple[str, str], tuple[float, dict[str, str]]] = {}
    for q in queries:
        q_toks = _tokenize_context_terms(q)
        if not q_toks:
            continue
        scored: list[tuple[float, str, str, dict[str, str]]] = []
        for tname, cname, d_toks, payload in docs:
            overlap = q_toks & d_toks
            score = sum(math.log(1.0 + n_docs / max(1, df.get(t, 1))) for t in overlap)
            if score > 0:
                scored.append((score, tname, cname, payload))
        scored.sort(key=lambda x: x[0], reverse=True)
        for sc, tname, cname, payload in scored[:top_k]:
            prev = best_by_col.get((tname, cname))
            if prev is None or sc > prev[0]:
                best_by_col[(tname, cname)] = (sc, payload)

    out: dict[str, dict[str, dict[str, str]]] = {}
    for (tname, cname), (_sc, payload) in best_by_col.items():
        if any(payload.values()):
            out.setdefault(tname, {})[cname] = dict(payload)
    return out


def _add_connections(db_cache: dict[str, Any], tentative: dict[str, list[str]]) -> dict[str, list[str]]:
    """CHESS `get_schema_with_connections`: retain PKs and cross-selected-table FK columns."""
    tables_meta = db_cache["tables"]
    selected_low = {t.lower(): t for t in tentative if t in tables_meta}
    updated: dict[str, list[str]] = {t: list(cols) for t, cols in tentative.items() if t in tables_meta}
    for tname in list(updated.keys()):
        existing_low = {c.lower() for c in updated[tname]}
        for cname, cmeta in tables_meta[tname]["columns"].items():
            is_conn = bool(cmeta.get("primary_key"))
            if not is_conn:
                for tgt_t, _ in cmeta.get("foreign_keys") or ():
                    if str(tgt_t).lower() in selected_low:
                        is_conn = True
                        break
            if not is_conn:
                for src_t, _ in cmeta.get("referenced_by") or ():
                    if str(src_t).lower() in selected_low:
                        is_conn = True
                        break
            if not is_conn:
                for other_t in updated:
                    if other_t.lower() == tname.lower():
                        continue
                    other_col = next(
                        (oc for oc in tables_meta[other_t]["columns"] if oc.lower() == cname.lower()),
                        None,
                    )
                    if other_col and tables_meta[other_t]["columns"][other_col].get("primary_key"):
                        is_conn = True
                        break
            if is_conn and cname.lower() not in existing_low:
                updated[tname].append(cname)
                existing_low.add(cname.lower())
    return updated


def render_chess_schema(
    db_cache: dict[str, Any],
    tentative_schema: dict[str, list[str]],
    schema_with_examples: dict[str, dict[str, list[str]]],
    schema_with_descriptions: dict[str, dict[str, dict[str, str]]],
    *,
    include_value_description: bool = True,
) -> str:
    """Render deterministic CHESS annotated DDL (`DatabaseSchemaGenerator.generate_schema_string`)."""
    tables_meta = db_cache["tables"]
    selected_tables = [t for t in tentative_schema if t in tables_meta]
    selected_low = {t.lower() for t in selected_tables}
    blocks: list[str] = []

    for tname in selected_tables:
        tdata = tables_meta[tname]
        wanted_low = {c.lower() for c in tentative_schema.get(tname, [])}
        lines = [f"CREATE TABLE {_q(tname)}", "("]
        pks: list[str] = []
        fk_lines: list[str] = []

        for cname, cmeta in tdata["columns"].items():
            if cmeta.get("primary_key"):
                pks.append(cname)
            if cname.lower() not in wanted_low and not cmeta.get("primary_key"):
                # Keep connection columns between selected tables
                has_rel = any(str(tt).lower() in selected_low for tt, _ in (cmeta.get("foreign_keys") or ())) or any(
                    str(st).lower() in selected_low for st, _ in (cmeta.get("referenced_by") or ())
                )
                if not has_rel:
                    continue

            col_type = cmeta.get("type") or "TEXT"
            nn = " NOT NULL" if cmeta.get("notnull") else ""
            col_def = f"\t`{cname}` {col_type}{nn},"

            exs = (schema_with_examples.get(tname, {}).get(cname)) or cmeta.get("examples") or []
            example_part = f" Example Values: {', '.join(f'`{x}`' for x in exs[:5])}" if exs else ""
            vstat = cmeta.get("value_statics") or ""
            value_statics_part = f" Value Statics: {vstat}" if vstat else ""

            desc_override = schema_with_descriptions.get(tname, {}).get(cname) or {}
            cname_meaning = desc_override.get("column_name") or cmeta.get("column_name") or ""
            cdesc = desc_override.get("column_description") or cmeta.get("column_description") or ""
            vdesc = desc_override.get("value_description") or cmeta.get("value_description") or ""

            desc_bits: list[str] = []
            if cname_meaning and cname_meaning.strip().lower() != cname.strip().lower():
                desc_bits.append(f"| Column Name Meaning: {cname_meaning}")
            if cdesc:
                desc_bits.append(f"| Column Description: {cdesc}")
            if vdesc and include_value_description:
                desc_bits.append(f"| Value Description: {vdesc}")
            desc_part = " ".join(desc_bits)

            if example_part and desc_part:
                comment = f" --{example_part} |{value_statics_part} {desc_part}"
            elif example_part or desc_part or value_statics_part:
                comment = f" --{example_part or desc_part or value_statics_part}"
            else:
                comment = ""
            lines.append(col_def + comment.replace("\n", " "))

            for tgt_t, tgt_c in cmeta.get("foreign_keys") or ():
                if str(tgt_t).lower() in selected_low:
                    fk_lines.append(f"\tFOREIGN KEY (`{cname}`) REFERENCES `{tgt_t}` (`{tgt_c}`),")

        if pks:
            pk_sql = ", ".join(f"`{p}`" for p in pks)
            lines.append(f"\tPRIMARY KEY ({pk_sql}),")
        lines.extend(fk_lines)
        lines.append(");")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def _safe_exec_check(sqlite_path: Path, sql: str, timeout_s: float = 15.0) -> tuple[bool, Any]:
    """Read-only bounded SQLite check for CHESS `Revise` trigger (error or empty result `[]`)."""
    if not (sql or "").strip():
        return False, "Error: empty SQL query"
    deadline = time.monotonic() + timeout_s

    def _expired() -> int:
        return 1 if time.monotonic() >= deadline else 0

    try:
        con = sqlite3.connect(f"file:{sqlite_path.resolve().as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return False, f"Error: {exc}"
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    con.set_progress_handler(_expired, 10000)
    try:
        rows = con.execute(sql).fetchmany(5)
        return True, rows
    except Exception as exc:
        return False, f"Error: {exc}"
    finally:
        con.set_progress_handler(None, 0)
        con.close()


def run_question_detailed(
    upstream: Path,
    *,
    sqlite_path: Path,
    question: str,
    evidence: str,
    call_model: Callable[[str], str],
    desc_dir: Path | None = None,
    extra_notes: list[dict[str, str]] | None = None,
    extra_fks: list[dict[str, str]] | None = None,
    exec_timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Execute official deterministic `CHESS_IR_SS_CG` stages and return full telemetry."""
    templates = load_templates(upstream)
    db_cache = warmup_chess_db_cache(
        sqlite_path,
        desc_dir=desc_dir,
        extra_notes=extra_notes,
        extra_fks=extra_fks,
    )
    all_tables_schema: dict[str, list[str]] = {
        t: list(tdata["columns"].keys()) for t, tdata in db_cache["tables"].items()
    }
    actual_by_low = {t.lower(): t for t in all_tables_schema}

    # Step 1: Information Retriever (`extract_keywords` + `retrieve_entity` + `retrieve_context`)
    kw_raw = call_model(
        _fill_chess_template(
            templates["extract_keywords"],
            {"QUESTION": question, "HINT": evidence},
        )
    )
    keywords = _parse_python_list(kw_raw)
    similar_columns, schema_with_examples = _retrieve_entities_and_columns(
        db_cache, keywords, question, evidence
    )
    schema_with_descriptions = _retrieve_context(
        db_cache, keywords, question, evidence, top_k=5
    )

    # Step 2: Schema Selector — `select_tables`
    full_schema_str = render_chess_schema(
        db_cache,
        all_tables_schema,
        schema_with_examples,
        schema_with_descriptions,
        include_value_description=True,
    )
    st_raw = call_model(
        _fill_chess_template(
            templates["select_tables"],
            {"DATABASE_SCHEMA": full_schema_str, "QUESTION": question, "HINT": evidence},
        )
    )
    st_obj = _parse_json_obj(st_raw)
    raw_tables = st_obj.get("table_names") if isinstance(st_obj.get("table_names"), list) else []
    selected_tables: list[str] = []
    for rt in raw_tables:
        clean_t = str(rt or "").strip().strip("`\"'")
        resolved_t = actual_by_low.get(clean_t.lower())
        if resolved_t and resolved_t not in selected_tables:
            selected_tables.append(resolved_t)
    if not selected_tables:
        selected_tables = list(all_tables_schema.keys())

    table_level_schema: dict[str, list[str]] = {
        t: list(all_tables_schema[t]) for t in selected_tables
    }
    for sim_t, _sim_cols in similar_columns.items():
        if sim_t in all_tables_schema and sim_t not in table_level_schema:
            table_level_schema[sim_t] = list(all_tables_schema[sim_t])

    # Step 3: Schema Selector — `select_columns`
    table_schema_str = render_chess_schema(
        db_cache,
        table_level_schema,
        schema_with_examples,
        schema_with_descriptions,
        include_value_description=True,
    )
    sc_raw = call_model(
        _fill_chess_template(
            templates["select_columns"],
            {"DATABASE_SCHEMA": table_schema_str, "QUESTION": question, "HINT": evidence},
        )
    )
    sc_obj = _parse_json_obj(sc_raw)
    tentative: dict[str, list[str]] = {}
    for k, v in sc_obj.items():
        if k == "chain_of_thought_reasoning" or not isinstance(v, list):
            continue
        clean_t = str(k).strip().strip("`\"'")
        resolved_t = actual_by_low.get(clean_t.lower())
        if not resolved_t or resolved_t not in table_level_schema:
            continue
        col_by_low = {c.lower(): c for c in all_tables_schema[resolved_t]}
        chosen_cols: list[str] = []
        for rc in v:
            clean_c = str(rc or "").strip().strip("`\"'")
            resolved_c = col_by_low.get(clean_c.lower())
            if resolved_c and resolved_c not in chosen_cols:
                chosen_cols.append(resolved_c)
        if chosen_cols:
            tentative[resolved_t] = chosen_cols

    if not tentative:
        tentative = dict(table_level_schema)
    else:
        for sim_t, sim_cols in similar_columns.items():
            if sim_t in tentative:
                for sc in sim_cols:
                    if sc not in tentative[sim_t]:
                        tentative[sim_t].append(sc)
        tentative = _add_connections(db_cache, tentative)

    # Step 4: Candidate Generator — `generate_candidate_one`
    pruned_schema_str = render_chess_schema(
        db_cache,
        tentative,
        schema_with_examples,
        schema_with_descriptions,
        include_value_description=True,
    )
    cg_raw = call_model(
        _fill_chess_template(
            templates["generate_candidate_one"],
            {"DATABASE_SCHEMA": pruned_schema_str, "QUESTION": question, "HINT": evidence},
        )
    )
    initial_sql = _parse_final_answer_sql(cg_raw)
    calls = 4
    sql_attempts = 1 if initial_sql else 0
    final_sql = initial_sql

    # Step 5: Candidate Generator — conditional `revise_one` on SQL error or empty result `[]`
    ok_exec, exec_out = _safe_exec_check(sqlite_path, initial_sql, timeout_s=exec_timeout_s)
    needs_revise = (not ok_exec) or (isinstance(exec_out, list) and len(exec_out) == 0)
    revised_sql = ""
    if needs_revise:
        result_str = "[]" if (ok_exec and exec_out == []) else str(exec_out)
        # Matches upstream `revise.py` line 774 (`schema_type="complete"` so missing columns can be recovered)
        rev_raw = call_model(
            _fill_chess_template(
                templates["revise_one"],
                {
                    "DATABASE_SCHEMA": full_schema_str,
                    "QUESTION": question,
                    "HINT": evidence,
                    "QUERY": initial_sql,
                    "RESULT": result_str,
                },
            )
        )
        calls += 1
        cand_rev = _parse_final_answer_sql(rev_raw)
        if cand_rev and re.search(r"(?i)\bselect\b", cand_rev):
            revised_sql = cand_rev
            final_sql = cand_rev
            sql_attempts += 1
        elif not initial_sql and cand_rev:
            revised_sql = cand_rev
            final_sql = cand_rev
            sql_attempts += 1

    versions: list[str] = []
    for cand in (initial_sql, final_sql):
        norm = " ".join(str(cand or "").split())
        if norm and (not versions or versions[-1] != norm):
            versions.append(norm)

    return {
        "sql": final_sql,
        "initial_sql": initial_sql,
        "revised_sql": revised_sql,
        "calls": calls,
        "sql_attempts": max(sql_attempts, len(versions)),
        "sql_versions": len(versions),
        "sql_rewrites": max(0, len(versions) - 1),
        "sql_history": versions,
        "linked_tables": list(tentative.keys()),
        "keywords": keywords,
    }
