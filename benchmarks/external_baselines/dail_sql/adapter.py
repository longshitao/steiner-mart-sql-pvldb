"""Thin DAIL-SQL adapter. Upstream files stay in a pinned checkout and are not patched.

0-shot prompts use the SQLPrompt template strings at the pinned commit.
Few-shot selection imports EuclideanDistanceQuestionMaskSelector. Raw BIRD json has no
``sc_link`` fields, so that path stops instead of substituting a local ranker.
Self-consistency stays off (one sample, temperature 0).
"""
from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PIN_PATH = Path(__file__).resolve().parent / "UPSTREAM.json"
UPSTREAM_DIR = Path(__file__).resolve().parent / "upstream"
N_SAMPLES = 1
TEMPERATURE = 0.0
FEW_SHOT_K = 5


class UpstreamPreprocessRequired(RuntimeError):
    pass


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
    subprocess.check_call(
        ["git", "clone", "--filter=blob:none", str(pin["repo"]), str(dest)]
    )
    subprocess.check_call(["git", "-C", str(dest), "checkout", commit])
    return dest


def _const_str(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _const_str(node.left) + _const_str(node.right)
    raise ValueError("template is not a string constant")


def _class_string(path: Path, class_name: str, attr: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for stmt in node.body:
            if not isinstance(stmt, ast.Assign):
                continue
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if attr in names:
                return _const_str(stmt.value)
    raise RuntimeError(f"{class_name}.{attr} missing in {path}")


def sql_prompt_templates(upstream: Path) -> tuple[str, str]:
    path = upstream / "prompt" / "PromptReprTemplate.py"
    info = _class_string(path, "SQLPrompt", "template_info")
    question = _class_string(path, "SQLPrompt", "template_question")
    return info, question


def example_prefix(upstream: Path) -> str:
    path = upstream / "prompt" / "ExampleFormatTemplate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "QuestionSqlExampleStyle":
            continue
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "get_example_prefix":
                for inner in stmt.body:
                    if isinstance(inner, ast.Return) and inner.value is not None:
                        return _const_str(inner.value)
    raise RuntimeError("QuestionSqlExampleStyle.get_example_prefix missing")


def example_template(upstream: Path) -> str:
    path = upstream / "prompt" / "ExampleFormatTemplate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "QuestionSqlExampleStyle":
            continue
        for stmt in ast.walk(node):
            if (
                isinstance(stmt, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "template_qa" for t in stmt.targets)
            ):
                return _const_str(stmt.value)
    raise RuntimeError("QuestionSqlExampleStyle.template_qa missing")


def append_notes(schema_sql: str, notes: list[dict[str, str]]) -> str:
    if not notes:
        return schema_sql
    lines = [
        f"{row['table']}.{row['column']}: {row['note']}"
        for row in notes
    ]
    return schema_sql + "\n\n/* Column comments:\n" + "\n".join(lines) + "\n*/"


def assemble_prompt(
    *,
    upstream: Path,
    schema_sql: str,
    question: str,
    examples: list[dict[str, str]] | None = None,
    evidence: str | None = None,
    k_shot: int = 0,
    notes: list[dict[str, str]] | None = None,
) -> str:
    if k_shot <= 0:
        examples = []
    examples = list(examples or [])
    if len(examples) > k_shot:
        examples = examples[:k_shot]
    for example in examples:
        if example.get("question") == question:
            raise ValueError("few-shot example repeats the target question")
    info, qtmpl = sql_prompt_templates(upstream)
    ex_tmpl = example_template(upstream)
    chunks = [info.format(append_notes(schema_sql, notes or []))]
    if examples:
        rendered = [
            ex_tmpl.format(example["question"], example["query"])
            for example in examples
        ]
        chunks.append(example_prefix(upstream) + "\n\n".join(rendered))
    if evidence:
        chunks.append("/* Evidence: " + evidence + " */")
    chunks.append(qtmpl.format(question) + "\nSELECT ")
    return "\n\n".join(chunks)


_SELECTORS: dict[int, Any] = {}


def select_few_shot(upstream: Path, train_rows: list[dict[str, Any]], target: dict[str, Any], k: int = FEW_SHOT_K) -> list[dict[str, Any]]:
    missing = [i for i, row in enumerate(train_rows) if "sc_link" not in row or "cv_link" not in row]
    if missing:
        raise UpstreamPreprocessRequired(
            "DAIL-SQL EUCDISQUESTIONMASK needs sc_link and cv_link on every train row "
            f"({len(missing)} of {len(train_rows)} are missing). "
            "Run the pinned repo's data_preprocess.py and pass that JSON. "
            "Batch 1 will not replace this selector with a local ranker."
        )
    if any(key not in target for key in ("sc_link", "cv_link", "question_for_copying")):
        raise UpstreamPreprocessRequired(
            "The dev question also needs sc_link, cv_link, and question_for_copying. "
            "Pass --dev-link-json from the same data_preprocess.py run. "
            "Batch 1 does not compute schema linking itself."
        )
    import sys

    root = str(upstream)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from prompt.ExampleSelectorTemplate import EuclideanDistanceQuestionMaskSelector
    except ModuleNotFoundError as exc:
        raise UpstreamPreprocessRequired(
            "DAIL-SQL few-shot could not import the pinned selector "
            f"({exc}). Its dependencies stay in that checkout; Batch 1 does not stub them."
        ) from exc

    selector = _SELECTORS.get(id(train_rows))
    if selector is None:
        class _PreparedTrain:
            """Rows already produced by data_preprocess. Does not recompute schema linking."""

            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self._rows = rows

            def get_train_json(self) -> list[dict[str, Any]]:
                return self._rows

            def get_train_questions(self) -> list[str]:
                return [str(row["question"]) for row in self._rows]

        selector = EuclideanDistanceQuestionMaskSelector(_PreparedTrain(train_rows))
        _SELECTORS[id(train_rows)] = selector
    chosen = selector.get_examples(target, k, cross_domain=False)
    return [row for row in chosen if row.get("question") != target.get("question")]
