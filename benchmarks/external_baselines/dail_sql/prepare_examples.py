"""Select official DAIL-SQL few-shot examples for the linked BIRD dev questions.

Runs EuclideanDistanceQuestionMaskSelector in the dail-sql environment and writes
the five examples each original-BIRD question will see. The runner reads that file
and does not rank examples itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.external_baselines.dail_sql.adapter import (  # noqa: E402
    FEW_SHOT_K,
    ensure_upstream,
    select_few_shot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--dev-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    upstream = ensure_upstream()
    train = json.loads(args.train_json.read_text(encoding="utf-8"))
    dev = json.loads(args.dev_json.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, str]]] = {}
    for index, row in enumerate(dev):
        chosen = select_few_shot(upstream, train, row, FEW_SHOT_K)
        key = f"{row['db_id']}:{row['question_id']}"
        out[key] = [
            {"question": item["question"], "query": item.get("query") or item.get("SQL")}
            for item in chosen
        ]
        if (index + 1) % 50 == 0:
            print(f"selected {index + 1}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    short = sum(1 for rows in out.values() if len(rows) < FEW_SHOT_K)
    print(json.dumps({"questions": len(out), "short": short, "k": FEW_SHOT_K}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
