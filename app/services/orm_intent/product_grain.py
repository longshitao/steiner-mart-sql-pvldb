"""货维四级标准关键字体系与粒度判定：过宽 / 过窄 / L1–L5。

第二层（Tier 2）货维标准关键字约定：
- ``品项`` = L3 (``atlas_l3``)
- ``品系 / 系列`` = L4 (``atlas_l4``)
- ``口味`` = L5 (``atlas_l5``)
- ``单品 / SKU`` = 商品明细 (``product_no / dist_sku_name``)，严禁将具体 SKU 混称为「品项」。

Production: packaging surfaces and L2→L3 come from ``intent_lexicon`` binds.
Do not read catalog JSON or atlas YAML files.

光杆「产品」不进词典（GBYL-13）：口语可指品项 L3、图谱 L5「产品/口味」、或开单 SKU。
锁成任何一档都会和另两档撞车。preprocess 因此 grain=none、feedback 不点名 search；
主编排若跳过 search_table_schema，会按 S4「最近一周某品项」例题写成 L3。已知缺口，先不改。
"""
from __future__ import annotations

from typing import Any

STATUS_TOO_BROAD = "too_broad"
STATUS_TOO_NARROW = "too_narrow"
STATUS_LOCK_L1 = "lock_l1"
STATUS_LOCK_L2 = "lock_l2"
STATUS_LOCK_L3 = "lock_l3"
STATUS_LOCK_L4 = "lock_l4"
STATUS_LOCK_L5 = "lock_l5"
STATUS_GROUP_L3 = "group_l3"
STATUS_GROUP_L4 = "group_l4"
STATUS_GROUP_L5 = "group_l5"
STATUS_NONE = "none"

_GBYL_SPEC = {
    "GBYL3": (STATUS_GROUP_L3, "atlas_l3", 3, "品项", "metric_atlas_l3_asof"),
    "GBYL4": (STATUS_GROUP_L4, "atlas_l4", 4, "产品系列", "metric_atlas_l4_asof"),
    "GBYL5": (STATUS_GROUP_L5, "atlas_l5", 5, "口味", "metric_atlas_l5_asof"),
}
_GROUP_KEYS = {
    "atlas_l3": "atlas_l3",
    "atlas_l4": "atlas_l3, atlas_l4",
    "atlas_l5": "atlas_l3, atlas_l4, atlas_l5",
}
_LOCK_LEVEL = {
    STATUS_LOCK_L1: 1,
    STATUS_LOCK_L2: 2,
    STATUS_LOCK_L3: 3,
    STATUS_LOCK_L4: 4,
    STATUS_LOCK_L5: 5,
}

_PRIORITY = {
    "CATALOG_NARROW": 50,
    "CATALOG_BROAD": 40,
    "CATALOG_L5": 36,
    "CATALOG_L4": 33,
    "CATALOG_L3": 30,
    "CATALOG": 30,
    "CATALOG_L2": 20,
    "CATALOG_L1": 10,
}

_NAMED_LOCK = {
    "CATALOG_L3": (STATUS_LOCK_L3, "atlas_l3"),
    "CATALOG_L4": (STATUS_LOCK_L4, "atlas_l4"),
    "CATALOG_L5": (STATUS_LOCK_L5, "atlas_l5"),
}


def _binds(item: dict[str, Any]) -> dict[str, Any]:
    raw = item.get("binds")
    if isinstance(raw, dict):
        return raw
    return {}


def pack_surfaces(lexicon: list[dict[str, Any]] | None = None) -> tuple[str, ...]:
    """Packaging forms from lexicon (binds.kind==packaging or pack_form)."""
    if not lexicon:
        return ()
    found: list[str] = []
    seen: set[str] = set()
    for item in lexicon:
        binds = _binds(item)
        tag = str(item.get("tag") or "")
        canonical = str(item.get("canonical") or "")
        if not (
            binds.get("kind") == "packaging"
            or canonical == "pack_form"
            or tag == "pack_form"
        ):
            continue
        surf = str(item.get("surface") or "")
        if not surf or surf in seen:
            continue
        seen.add(surf)
        found.append(surf)
    return tuple(sorted(found, key=len, reverse=True))


def pack_suffix_of(
    surf: str, lexicon: list[dict[str, Any]] | None = None
) -> str | None:
    """If L6 surface ends with a pack form (纸箱/膜包/…), return that form."""
    s = surf or ""
    for tail in pack_surfaces(lexicon):
        if s != tail and s.endswith(tail):
            return tail
    return None


def load_slim_drink_atlas(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    """L2→L3 comes from lexicon ``binds.l3``. Production never reads YAML."""
    return {}


def l3_for_l2(surf: str, binds: dict[str, Any], slim: dict[str, Any] | None = None) -> list[str]:
    raw = list(binds.get("l3") or [])
    if raw:
        return raw
    tree = slim if slim is not None else load_slim_drink_atlas()
    node = (tree.get("L2") or {}).get(surf) or {}
    return list(node.get("L3") or [])


def _is_packaging(item: dict[str, Any], binds: dict[str, Any]) -> bool:
    return binds.get("kind") == "packaging" or item.get("canonical") == "pack_form"


def _is_claim(item: dict[str, Any], binds: dict[str, Any]) -> bool:
    return binds.get("kind") == "claim" or item.get("canonical") == "nutrition_claim"


def longest_catalog_hits(text: str, lexicon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Longest-first; skip a surface contained in an already accepted longer hit."""
    t = text or ""
    ranked: list[dict[str, Any]] = []
    for item in lexicon:
        tag = str(item.get("tag") or "")
        if not tag.startswith("CATALOG"):
            continue
        surf = str(item.get("surface") or "")
        if len(surf) < 2 or surf not in t:
            continue
        ranked.append(item)
    ranked.sort(key=lambda x: len(str(x.get("surface") or "")), reverse=True)
    accepted: list[dict[str, Any]] = []
    used: list[str] = []
    for item in ranked:
        surf = str(item.get("surface") or "")
        if any(surf != u and surf in u for u in used):
            continue
        accepted.append(item)
        used.append(surf)
    return accepted


def longest_gbyl_hits(text: str, lexicon: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Longest-first GBYL3/4/5 axis words; skip a surface contained in a longer hit."""
    t = text or ""
    # 订单/门店计数指标（如「系列数 / 品系数 / 品项数 / 口味数」）是标量个数，不是按货维分组轴
    for count_word in ("系列数", "品系数", "品项数", "口味数"):
        t = t.replace(count_word, " ")
    ranked: list[dict[str, Any]] = []
    seen_surfs: set[str] = set()
    for item in lexicon:
        tag = str(item.get("tag") or "")
        if tag not in _GBYL_SPEC:
            continue
        surf = str(item.get("surface") or "")
        if len(surf) < 2 or surf not in t:
            continue
        ranked.append(item)
        seen_surfs.add(surf)
    if "品系" in t and "品系" not in seen_surfs:
        ranked.append(
            {
                "surface": "品系",
                "tag": "GBYL4",
                "canonical": "atlas_l4",
                "binds": {
                    "column": "atlas_l4",
                    "grain": "atlas_l4",
                    "table": "metric_atlas_l4_asof",
                },
            }
        )
    ranked.sort(key=lambda x: len(str(x.get("surface") or "")), reverse=True)
    accepted: list[dict[str, Any]] = []
    used: list[str] = []
    for item in ranked:
        surf = str(item.get("surface") or "")
        if any(surf != u and surf in u for u in used):
            continue
        accepted.append(item)
        used.append(surf)
    return accepted


def _gbyl_rank(item: dict[str, Any]) -> tuple[int, int]:
    tag = str(item.get("tag") or "")
    spec = _GBYL_SPEC.get(tag)
    level = spec[2] if spec else 0
    return (level, len(str(item.get("surface") or "")))


def gbyl_sql_hint(
    grain: dict[str, Any],
    *,
    has_store: bool = False,
    store_no: str = "",
) -> str:
    """Feedback line: GROUP BY axis; never WHERE the axis word as a catalog value."""
    col = str(grain.get("group_by") or grain.get("grain") or "")
    keys = _GROUP_KEYS.get(col, col)
    table = str(grain.get("group_by_table") or "")
    if not table and str(grain.get("status") or "").startswith("group_"):
        table = str(grain.get("table") or "")
    surf = str(grain.get("group_by_surface") or grain.get("surface") or "")
    label = str(grain.get("group_by_label") or grain.get("label") or col)
    bits = [f"货维粒度：GROUP BY {keys}（{label}）"]
    if col == "atlas_l4" and has_store:
        sno = store_no or "<store_no>"
        bits.append(
            "单店级品系/系列路由：metric_atlas_l4_asof 为全所汇总表（无 store_no 列）；"
            f"仅查单店已进货系列名录与未补货天距（last_order_date, days_since, is_stalled，无销量列）查 metric_store_series WHERE store_no = '{sno}'；"
            f"查单店偏好品系/主销品系/各品系销额与箱数须查 metric_store_sku JOIN product ON metric_store_sku.product_no = product.product_no WHERE metric_store_sku.store_no = '{sno}' GROUP BY product.atlas_l3, product.atlas_l4"
            "（按 SUM(metric_store_sku.qty_win) AS series_qty_win 或 SUM(metric_store_sku.sales_amount_win) AS series_amount_win DESC 排序；"
            "注意：不要给 metric_store_sku / product 起表别名 s/p 后又在 ON 中写原表名；"
            "若同查 metric_store_asof 单店总箱数/总单数，请显式区分列别名如 store_qty_win / store_order_cnt_win）"
        )
    elif table:
        bits.append(f"优先 {table}")
    if surf and col:
        bits.append(f"禁止 WHERE {col}='{surf}'（粒度口语不是库值）")
    if col == "atlas_l4":
        bits.append(
            "atlas_l4='未匹配图谱' 为无图谱 SKU 对账桶（非真实系列，metric_store_series 不含该值），"
            "查畅销/TOP-N 系列排名或门店系列对比时须过滤 TRIM(atlas_l3) <> '未匹配图谱' AND TRIM(atlas_l4) <> '未匹配图谱'"
            "（仅专门问对账/未匹配图谱本身时例外）"
        )
    if col == "atlas_l5":
        bits.append("同名 L5（如 550mL）须同时带 atlas_l3")
    return "；".join(bits) + "。"


def classify_gbyl_axis(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any]:
    hits = longest_gbyl_hits(text, lexicon)
    if not hits:
        return {"status": STATUS_NONE, "hits": []}
    top = max(hits, key=_gbyl_rank)
    tag = str(top.get("tag") or "")
    spec = _GBYL_SPEC[tag]
    status, col, _level, label, table = spec
    surf = str(top.get("surface") or "")
    binds = _binds(top)
    grain = str(binds.get("grain") or col)
    tbl = str(binds.get("table") or table)
    keys = _GROUP_KEYS.get(grain, grain)
    return {
        "status": status,
        "surface": surf,
        "tag": tag,
        "grain": grain,
        "group_by": grain,
        "group_by_surface": surf,
        "group_by_label": label,
        "table": tbl,
        "label": label,
        "hits": hits,
        "subject": f"按{label}分组（GROUP BY {keys}）",
    }


def attach_finer_gbyl(
    result: dict[str, Any],
    text: str,
    lexicon: list[dict[str, Any]],
) -> dict[str, Any]:
    """If a named catalog lock is coarser than a GBYL axis, also GROUP BY the finer axis."""
    lock_lv = _LOCK_LEVEL.get(str(result.get("status") or ""))
    if not lock_lv:
        return result
    hits = longest_gbyl_hits(text, lexicon)
    if not hits:
        return result
    top = max(hits, key=_gbyl_rank)
    tag = str(top.get("tag") or "")
    spec = _GBYL_SPEC.get(tag)
    if not spec:
        return result
    _status, col, level, label, table = spec
    if level <= lock_lv:
        return result
    surf = str(top.get("surface") or "")
    binds = _binds(top)
    grain = str(binds.get("grain") or col)
    tbl = str(binds.get("table") or table)
    out = dict(result)
    out["group_by"] = grain
    out["group_by_surface"] = surf
    out["group_by_label"] = label
    out["group_by_table"] = tbl
    return out


def classify_product_grain(
    text: str,
    lexicon: list[dict[str, Any]],
    *,
    slim: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hits = longest_catalog_hits(text, lexicon)
    if not hits:
        return classify_gbyl_axis(text, lexicon)

    def _rank(item: dict[str, Any]) -> tuple[int, int]:
        tag = str(item.get("tag") or "")
        return (_PRIORITY.get(tag, 0), len(str(item.get("surface") or "")))

    top = max(hits, key=_rank)
    tag = str(top.get("tag") or "")
    surf = str(top.get("surface") or "")
    binds = _binds(top)
    atlas = slim if slim is not None else load_slim_drink_atlas()

    if tag == "CATALOG_NARROW":
        tail = pack_suffix_of(surf, lexicon)
        if tail:
            kind = "spec_full"
            missing = (
                f"货维过窄：「{surf}」是完整箱规（容量×入数+包材「{tail}」，图谱 L6），"
                "不能按规格或包装查度量。请改问品项（茶果/晶标）或大类（茶饮）"
            )
        else:
            kind = "spec_core"
            missing = (
                f"货维过窄：「{surf}」是箱规核（容量×入数，图谱 L6），不是品项；"
                "单独的纸箱/膜包也过宽。请改问品项（茶果/晶标）或大类（茶饮）"
            )
        return {
            "status": STATUS_TOO_NARROW,
            "surface": surf,
            "tag": tag,
            "kind": kind,
            "pack_form": tail,
            "hits": hits,
            "missing": missing,
        }
    if tag == "CATALOG_BROAD":
        if _is_packaging(top, binds):
            return {
                "status": STATUS_TOO_BROAD,
                "surface": surf,
                "tag": tag,
                "kind": "packaging",
                "hits": hits,
                "missing": (
                    f"货维过宽：「{surf}」是包材/包装形态，不是品项，也不能当箱规。"
                    "请改问品项（茶果/晶标）或大类（茶饮/果味水/功能饮料）"
                ),
            }
        if _is_claim(top, binds):
            return {
                "status": STATUS_TOO_BROAD,
                "surface": surf,
                "tag": tag,
                "kind": "claim",
                "hits": hits,
                "missing": (
                    f"货维过宽：「{surf}」是营养声称（0糖/0脂/0卡/低糖），跨多个品项，不能当产品过滤。"
                    "请指定品项（无糖茶/茶果）或系列（0糖冷萃茶）"
                ),
            }
        cands = binds.get("candidates") or []
        extra = f"；本库 L5 候选：{' / '.join(cands[:8])}" if cands else ""
        return {
            "status": STATUS_TOO_BROAD,
            "surface": surf,
            "tag": tag,
            "candidates": cands,
            "hits": hits,
            "missing": f"货维过宽：「{surf}」对应多个品项{extra}。请指定品项或具体产品名",
        }
    if tag in _NAMED_LOCK:
        status, default_col = _NAMED_LOCK[tag]
        column = str(binds.get("column") or default_col)
        table = str(binds.get("table") or "product")
        value = str(binds.get("value") or surf)
        grain = str(binds.get("grain") or default_col)
        return attach_finer_gbyl(
            {
                "status": status,
                "surface": surf,
                "tag": tag,
                "grain": grain,
                "table": table,
                "column": column,
                "value": value,
                "hits": hits,
                "subject": f"{grain.replace('atlas_', '').upper()}「{surf}」→ {table}.{column} = '{value}'",
            },
            text,
            lexicon,
        )
    if tag in {"CATALOG"} and (binds.get("canonical") == "atlas_l3" or top.get("canonical") == "atlas_l3"):
        return attach_finer_gbyl(
            {
                "status": STATUS_LOCK_L3,
                "surface": surf,
                "tag": tag,
                "grain": "atlas_l3",
                "hits": hits,
                "subject": surf,
            },
            text,
            lexicon,
        )
    if tag == "CATALOG_L2":
        l3 = l3_for_l2(surf, binds, atlas)
        label = f"L2「{surf}」" + (f"（含 L3：{'、'.join(l3)}）" if l3 else "")
        return attach_finer_gbyl(
            {
                "status": STATUS_LOCK_L2,
                "surface": surf,
                "tag": tag,
                "grain": "atlas_l2",
                "l3": l3,
                "hits": hits,
                "subject": label,
            },
            text,
            lexicon,
        )
    if tag == "CATALOG_L1":
        return attach_finer_gbyl(
            {
                "status": STATUS_LOCK_L1,
                "surface": surf,
                "tag": tag,
                "grain": "atlas_l1",
                "hits": hits,
                "subject": f"L1「{(surf or '').strip() or '本切片货'}」（本切片全部货）",
            },
            text,
            lexicon,
        )
    gbyl = classify_gbyl_axis(text, lexicon)
    if gbyl.get("status") != STATUS_NONE:
        return gbyl
    # 含「产品」但无品项/系列/口味/品名：none。不提示 SKU 表，交给主编排（常跳过 search → S4 L3）。
    return {"status": STATUS_NONE, "hits": hits, "surface": surf, "tag": tag}
