"""饮品货维粒度：过宽 / 过窄 / L1–L5。

供 intent_preprocess_mart 复用；不依赖 inventory balances。
过宽含口味原子与包材词；L2→L3 可从精简 YAML 补全。
图谱 L3/L4/L5 用 tag 指向 product.atlas_l3/l4/l5。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.services.orm_intent.product_grain import (
    STATUS_GROUP_L3,
    STATUS_GROUP_L4,
    STATUS_GROUP_L5,
    STATUS_LOCK_L1,
    STATUS_LOCK_L2,
    STATUS_LOCK_L3,
    STATUS_LOCK_L4,
    STATUS_LOCK_L5,
    STATUS_NONE,
    STATUS_TOO_BROAD,
    STATUS_TOO_NARROW,
    attach_finer_gbyl,
    classify_gbyl_axis,
    classify_product_grain,
    l3_for_l2,
    load_slim_drink_atlas,
    longest_catalog_hits,
    pack_suffix_of,
    pack_surfaces,
)


def l1_subject(surf: str) -> str:
    label = (surf or "").strip() or "本切片货"
    return f"L1「{label}」（本切片全部货）"


def load_slim_atlas(
    path: Path | None = None, *, noodle: bool = False
) -> dict[str, Any]:
    del path, noodle
    return {}

