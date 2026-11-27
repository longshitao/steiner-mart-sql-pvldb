"""Negation-clause stripping operator (Psi_neg) for Dual-View FTS & vector indexing.

Preserves raw defensive column comments in View 1 (LLM DDL view) while excising
prohibitive clauses (e.g., ``勿当销售额``, ``非成交单价``, ``不是...``) from View 2
(BM25F / dense retriever indexing view) to guarantee rank-inversion immunity.
"""

from __future__ import annotations

import re

SYN_SPLIT = re.compile(r"[,，、;/|]+")

# Prohibitive clause patterns: indexing "勿当销售额" would falsely match "销售额".
_NEG_HEAD = re.compile(
    r"^(?:勿当|勿把|不要当|不能当|严禁|禁止当|切勿|并非|不是)"
)
_NEG_INLINE = re.compile(
    r"(?:勿当|勿把|不要当|不能当|严禁把|禁止把|切勿)[^，,。；;）)]{1,24}"
)
_NEG_PAREN = re.compile(r"[（(](?:不是|勿|严禁|禁止)[^）)]{1,24}[）)]")
_NEG_PHRASES = ("勿当销售额", "非成交单价", "勿当终端单价")


def _drop_negated_for_fts(text: str | None) -> str:
    """Keep human comments intact; strip negation so BM25 does not index the banned term.

    「勿当销售额」 must not make bonus_amount a hit for query「销售额」。
    """
    if not text:
        return ""
    raw = str(text)
    for phrase in _NEG_PHRASES:
        raw = raw.replace(phrase, " ")
    kept: list[str] = []
    for chunk in re.split(r"[；;]", raw):
        c = chunk.strip()
        if not c:
            continue
        syn_m = re.match(r"同义词/近义词\s*[:：]\s*(.*)$", c)
        if syn_m:
            items = [
                x.strip()
                for x in SYN_SPLIT.split(syn_m.group(1) or "")
                if x.strip() and not _NEG_HEAD.search(x.strip())
            ]
            if items:
                kept.append("同义词/近义词: " + "、".join(items))
            continue
        if _NEG_HEAD.search(c):
            continue
        c = _NEG_PAREN.sub("", c)
        c = _NEG_INLINE.sub("", c)
        c = re.sub(r"不是[^，,。；;]{1,16}", "", c)
        c = re.sub(r"\s+", " ", c).strip(" ，,")
        if c:
            kept.append(c)
    return "；".join(kept)


__all__ = ["_drop_negated_for_fts", "SYN_SPLIT"]
