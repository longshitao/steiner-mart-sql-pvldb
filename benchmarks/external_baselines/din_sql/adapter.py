"""Run the pinned DIN-SQL BIRD steps without importing DIN-SQL_BIRD.py.

That file sets an API key and reads ``dev/dev.json`` at import time. Templates
and the extractors are read from the file. The step order is the official one:
schema linking, classification, one of EASY / NON-NESTED / nested, then correction.
"""
from __future__ import annotations

import ast
import csv
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Callable

PIN_PATH = Path(__file__).resolve().parent / "UPSTREAM.json"
UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"

_TEMPLATE_NAMES = (
    "SYSTEM_SCHEMA_LINKING_TEMPLATE",
    "HUMAN_SCHEMA_LINKING_TEMPLATE",
    "SYSTEM_CLASSIFICATION_TEMPLATE",
    "HUMAN_CLASSIFICATION_TEMPLATE",
    "SYSTEM_EASY_CLASS_TEMPLATE",
    "HUMAN_EASY_CLASS_TEMPLATE",
    "SYSTEM_NON_NESTED_CLASS_TEMPLATE",
    "HUMAN_NON_NESTED_CLASS_TEMPLATE",
    "SYSTEM_NESTED_CLASS_TEMPLATE",
    "HUMAN_NESTED_CLASS_TEMPLATE",
    "SYSTEM_SELF_CORRECTION_PROMPT",
    "HUMAN_SELF_CORRECTION_PROMPT",
)
_FUNCS = (
    "extract_schema_links",
    "extract_label_and_sub_questions",
    "extract_sql_query",
    "extract_revised_sql_query",
)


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


def _const_str(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    raise ValueError("DIN-SQL template is not a string constant")


def load_parts(upstream: Path) -> dict[str, Any]:
    path = upstream / "DIN-SQL_BIRD.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body: list[ast.AST] = []
    templates: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _FUNCS:
            body.append(node)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _TEMPLATE_NAMES:
                    templates[target.id] = _const_str(node.value)
    missing = [name for name in _TEMPLATE_NAMES if name not in templates]
    if missing:
        raise RuntimeError(f"pinned DIN-SQL is missing {missing}")
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {"re": __import__("re")}
    exec(compile(module, str(path), "exec"), namespace)
    namespace["templates"] = templates
    return namespace


def column_descriptions(database_dir: Path | None) -> str:
    """Same columns as ``table_descriptions_parser``: name, description, value description."""
    if database_dir is None or not database_dir.is_dir():
        return ""
    chunks: list[str] = []
    for file_path in sorted(database_dir.glob("*.csv")):
        table_name = file_path.name[: -len(".csv")]
        chunks.append(f"Table: {table_name}")
        with file_path.open(encoding="latin-1", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 3 or not row[2].strip():
                    continue
                description = " ".join(row[2].split())
                value = " ".join(row[4].split()) if len(row) > 4 and row[4].strip() else ""
                if value:
                    chunks.append(
                        f"Column {row[0]}: column description -> {description}, value description -> {value}"
                    )
                else:
                    chunks.append(f"Column {row[0]}: column description -> {description}")
        chunks.append("")
    return "\n".join(chunks).strip()


def schema_with_samples(sqlite_path: Path, sample_rows: int = 3) -> str:
    """CREATE text plus sample rows, the layout ``SQLDatabase.get_table_info`` gives DIN-SQL."""
    con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    try:
        names = [
            str(row[0])
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        blocks: list[str] = []
        for name in names:
            create = con.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
                (name,),
            ).fetchone()
            header = str(create[0]) if create and create[0] else f"CREATE TABLE {name} ()"
            cols = [str(row[1]) for row in con.execute(f'PRAGMA table_info("{name}")')]
            lines = [header, "", "/*", f"{sample_rows} rows from {name} table:"]
            if cols:
                lines.append("\t".join(cols))
                quoted = ", ".join(f'"{col}"' for col in cols)
                try:
                    sample = con.execute(
                        f'SELECT {quoted} FROM "{name}" LIMIT {int(sample_rows)}'
                    ).fetchall()
                except sqlite3.Error:
                    sample = []
                for record in sample:
                    lines.append("\t".join("" if value is None else str(value) for value in record))
            lines.append("*/")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
    finally:
        con.close()


def fill(template: str, fields: dict[str, Any]) -> str:
    out = template
    for key, value in fields.items():
        out = out.replace("{" + key + "}", "" if value is None else str(value))
    return out


def _prompt(parts: dict[str, Any], system_name: str, human_name: str, fields: dict[str, Any]) -> str:
    templates = parts["templates"]
    return templates[system_name].rstrip() + "\n\n" + fill(templates[human_name], fields)


def _clean_din_sql(extracted: str | None, raw_text: str) -> str:
    from benchmarks.bird_mart_aug.run_bird_mart_eval import extract_sql

    cand = (extracted or "").strip()
    if cand:
        if "```" in cand:
            fenced = extract_sql(cand)
            if fenced:
                return fenced
        return cand
    return extract_sql(raw_text or "")


def answer(
    parts: dict[str, Any],
    *,
    question: str,
    schema: str,
    columns_descriptions: str,
    hint: str,
    call_model: Callable[[str], str],
) -> dict[str, Any]:
    """Four official calls. Returns the SQL string and the raw step texts."""
    common = {
        "question": question,
        "schema": schema,
        "columns_descriptions": columns_descriptions,
        "hint": hint,
    }
    linking = call_model(_prompt(parts, "SYSTEM_SCHEMA_LINKING_TEMPLATE", "HUMAN_SCHEMA_LINKING_TEMPLATE", common))
    schema_links = parts["extract_schema_links"](linking)
    classified = call_model(
        _prompt(
            parts,
            "SYSTEM_CLASSIFICATION_TEMPLATE",
            "HUMAN_CLASSIFICATION_TEMPLATE",
            {**common, "schema_links": schema_links},
        )
    )
    label, sub_questions = parts["extract_label_and_sub_questions"](classified)
    if "EASY" in str(label):
        system, human = "SYSTEM_EASY_CLASS_TEMPLATE", "HUMAN_EASY_CLASS_TEMPLATE"
        fields = {**common, "schema_links": schema_links}
    elif "NON-NESTED" in str(label):
        system, human = "SYSTEM_NON_NESTED_CLASS_TEMPLATE", "HUMAN_NON_NESTED_CLASS_TEMPLATE"
        fields = {**common, "schema_links": schema_links}
    else:
        system, human = "SYSTEM_NESTED_CLASS_TEMPLATE", "HUMAN_NESTED_CLASS_TEMPLATE"
        fields = {**common, "schema_links": schema_links, "sub_questions": sub_questions}
    generated = call_model(_prompt(parts, system, human, fields))
    sql_query = _clean_din_sql(parts["extract_sql_query"](generated), generated)
    corrected = call_model(
        _prompt(
            parts,
            "SYSTEM_SELF_CORRECTION_PROMPT",
            "HUMAN_SELF_CORRECTION_PROMPT",
            {**common, "sql_query": sql_query},
        )
    )
    revised = _clean_din_sql(parts["extract_revised_sql_query"](corrected), corrected)
    final_sql = revised if revised else sql_query
    versions: list[str] = []
    for cand in (sql_query, final_sql):
        norm = " ".join(str(cand or "").split())
        if norm and (not versions or versions[-1] != norm):
            versions.append(norm)
    import re as _re

    linked_tables = sorted(
        {m.group(1) for m in _re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\.", str(schema_links or ""))}
    )
    return {
        "sql": final_sql,
        "initial_sql": sql_query,
        "revised_sql": revised,
        "sql_attempts": 2 if (sql_query or final_sql) else 0,
        "sql_versions": len(versions),
        "sql_rewrites": max(0, len(versions) - 1),
        "sql_history": versions,
        "linked_tables": linked_tables,
        "label": label,
        "calls": 4,
        "schema_linking": linking,
        "classification": classified,
    }
