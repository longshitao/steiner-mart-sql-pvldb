"""Build the official DAIL-SQL schema-link files for BIRD, without evidence.

Uses the pinned SpiderEncoderV2Preproc, GloVe 42B, and CoreNLP lemmatizer.
Cell-value linking stays off, which is the official BIRD setting, so the sqlite
files are not opened. Run this with the dail-sql interpreter, not steiner.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parent / "upstream"
os.environ.setdefault("CACHE_DIR", str(UPSTREAM))
os.environ.setdefault(
    "CORENLP_HOME",
    str(UPSTREAM / "third_party" / "stanford-corenlp-full-2018-10-05"),
)
sys.path.insert(0, str(UPSTREAM))

from utils.datasets.spider import load_tables  # noqa: E402
from utils.linking_process import SpiderEncoderV2Preproc  # noqa: E402
from utils.pretrained_embeddings import GloVe  # noqa: E402


def _load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit(f"{path} is not a JSON list")
    return rows


def _done(path: Path) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    if not path.is_file():
        return seen
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        seen.add((str(row["db_id"]), str(row.get("question_id"))))
    return seen


def _link(
    rows: list[dict],
    schemas: dict,
    processor: SpiderEncoderV2Preproc,
    dest: Path,
    section: str,
) -> int:
    seen = _done(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with dest.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(rows):
            key = (str(item["db_id"]), str(item.get("question_id")))
            if key in seen:
                continue
            schema = schemas.get(item["db_id"])
            if schema is None:
                raise SystemExit(f"{section} row {index} has no schema for {item['db_id']}")
            prepared = dict(item)
            prepared["question_toks"] = str(item["question"]).split(" ")
            to_add, validation = processor.validate_item(prepared, schema, section)
            if not to_add:
                raise SystemExit(f"{section} row {index} rejected: {validation}")
            pre = processor.preprocess_item(prepared, schema, validation)
            out = {
                "db_id": item["db_id"],
                "question_id": item.get("question_id"),
                "question": item["question"],
                "query": item.get("SQL") or item.get("query"),
                "sc_link": pre["sc_link"],
                "cv_link": pre["cv_link"],
                "question_for_copying": pre["question_for_copying"],
            }
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if written % 100 == 0:
                print(f"{section} linked {written}", flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--dev-json", type=Path, required=True)
    parser.add_argument("--tables-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dev-db", action="append", default=[])
    args = parser.parse_args()
    train = _load(args.train_json)
    dev = _load(args.dev_json)
    if args.dev_db:
        wanted = set(args.dev_db)
        dev = [row for row in dev if row.get("db_id") in wanted]
    schemas, _ = load_tables([str(args.tables_json)])
    print(f"schemas {len(schemas)} train {len(train)} dev {len(dev)}", flush=True)
    processor = SpiderEncoderV2Preproc(
        str(args.out_dir),
        min_freq=4,
        max_count=5000,
        include_table_name_in_column=False,
        word_emb=GloVe(kind="42B", lemmatize=True),
        fix_issue_16_primary_keys=True,
        compute_sc_link=True,
        compute_cv_link=False,
    )
    train_n = _link(train, schemas, processor, args.out_dir / "train_linked.jsonl", "train")
    dev_n = _link(dev, schemas, processor, args.out_dir / "dev_linked.jsonl", "dev")
    for name in ("train_linked.jsonl", "dev_linked.jsonl"):
        rows = [json.loads(line) for line in (args.out_dir / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        (args.out_dir / name.replace(".jsonl", ".json")).write_text(
            json.dumps(rows, ensure_ascii=False),
            encoding="utf-8",
        )
    print(json.dumps({"train_new": train_n, "dev_new": dev_n}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
