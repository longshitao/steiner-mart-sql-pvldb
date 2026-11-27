"""Chinese FTS stopwords for schema cards and search_table_schema.

DuckDB FTS is built with stopwords='none' on already-tokenized search_text.
Chinese function words must be dropped in prep (_space_tokens) and at query
time (normalize_query). Keep 是否: it is a real schema token (is_display_*).
"""

from __future__ import annotations

# Never drop even if listed in FTS_STOPWORDS.
FTS_KEEP = frozenset({"是否"})

# Align with golden_case_store.STOPWORDS, plus query fillers (哪些/最好)
# and COMMENT boilerplate (同义词/近义词) that jieba cuts into every card.
FTS_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "吗",
        "呢",
        "啊",
        "吧",
        "是",
        "在",
        "和",
        "与",
        "个",
        "们",
        "这",
        "那",
        "什么",
        "哪些",
        "哪",
        "些",
        "有哪些",
        "最好",
        "最",
        "怎么",
        "怎么样",
        "如何",
        "多少",
        "帮我",
        "看看",
        "看一下",
        "拉一下",
        "查一下",
        "查询",
        "分别",
        "一下",
        "请",
        "麻烦",
        "有",
        "同义词",
        "近义词",
    }
)


def keep_fts_token(tok: str) -> bool:
    t = (tok or "").strip()
    if not t:
        return False
    if t in FTS_KEEP:
        return True
    return t not in FTS_STOPWORDS
