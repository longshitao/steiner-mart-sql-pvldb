"""Unified offline BPE tokenizer utility (Qwen2.5 151,665-vocab byte-level BPE).

Ensures Track A (prompt compression ledger) and Track B (BIRD-HybridMart prompt costs)
use an identical, deterministic offline BPE tokenizer without heuristic estimates or
network calls.
"""
from __future__ import annotations

import gzip
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

_ASSET_PATH = Path(__file__).resolve().parent / "assets" / "qwen_bpe_tokenizer.json.gz"


@lru_cache(maxsize=1)
def get_qwen_tokenizer() -> Tokenizer:
    """Load the bundled gzipped Qwen2.5 BPE tokenizer definition completely offline."""
    if not _ASSET_PATH.is_file():
        raise FileNotFoundError(f"Bundled offline tokenizer missing: {_ASSET_PATH}")
    raw_json = gzip.decompress(_ASSET_PATH.read_bytes()).decode("utf-8")
    return Tokenizer.from_str(raw_json)


def count_tokens(text: str | None) -> int:
    """Return exact Qwen2.5 BPE token count for `text` (no special tokens added)."""
    if not text:
        return 0
    return len(get_qwen_tokenizer().encode(text, add_special_tokens=False).ids)
