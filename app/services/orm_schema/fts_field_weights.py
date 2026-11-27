# -*- coding: utf-8 -*-
"""DuckDB 1.5.5 has no match_bm25 field_weights; query-time linear combo instead."""

from __future__ import annotations

FTS_FIELD_WEIGHTS = {
    "ident_text": 5.0,
    "syn_text": 2.0,
    "comment_text": 1.0,
}
FTS_INDEX_FIELDS = ("ident_text", "syn_text", "comment_text")


def match_bm25_score_sql(
    *,
    card: str = "c",
    fts: str = "fts_main_orm_search_card",
) -> str:
    from app.services.orm_schema.ablation_config import get_ablation_config

    if get_ablation_config().flat_bm25:
        return (
            f"("
            f"1.0 * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'ident_text'), 0) / (1.0 + 0.05 * length(coalesce({card}.comment_text, '')))"
            f" + 1.0 * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'syn_text'), 0) / (1.0 + 0.03 * length(coalesce({card}.comment_text, '')))"
            f" + 1.0 * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'comment_text'), 0)"
            f")"
        )
    w = FTS_FIELD_WEIGHTS
    return (
        f"("
        f"{w['ident_text']} * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'ident_text'), 0)"
        f" + {w['syn_text']} * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'syn_text'), 0)"
        f" + {w['comment_text']} * coalesce({fts}.match_bm25({card}.card_id, ?, fields := 'comment_text'), 0)"
        f") * {card}.weight"
    )


def create_fts_index_sql(
    *,
    table: str = "orm_search_card",
    doc: str = "card_id",
) -> str:
    fields = ",\n          ".join(f"'{f}'" for f in FTS_INDEX_FIELDS)
    # ignore='\s+' must survive the f-string as a single backslash for DuckDB.
    return (
        "PRAGMA create_fts_index(\n"
        f"          '{table}', '{doc}',\n"
        f"          {fields},\n"
        "          stemmer='none', stopwords='none',\n"
        r"          ignore='\s+'," + "\n"
        "          strip_accents=0, lower=1, overwrite=1\n"
        "        )"
    )
