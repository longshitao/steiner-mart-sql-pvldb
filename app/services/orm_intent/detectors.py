"""Intent preprocess detectors + LLM feedback format (no inventory week lock)."""

from __future__ import annotations

import json
import re
from typing import Any

_ISO_WEEK_RE = re.compile(r"(?i)20\d{2}-W(\d{2})")
_WEEK_NUM_RE = re.compile(
    r"(?<!\d)(?:20\d{2}-)?W?(?P<a>\d{1,2})\s*周?|(?<!\d)(?P<b>\d{1,2})\s*W(?!\d)",
    re.I,
)
_TOP_N_RE = re.compile(
    r"(?i)(?:top|TOP)\s*[-_]?\s*(\d+)|"
    r"前\s*(\d+)\s*[个名家条项]?|"
    r"后\s*(\d+)\s*[个名家条项]?"
)
_TOP_FEW_RE = re.compile(r"前\s*几|后\s*几")
_LAST_2_RE = re.compile(r"连续\s*两\s*周|近\s*两\s*周|两\s*周")

_ALL_WEEKS_SURFACES = frozenset(
    {
        "最近",
        "近期",
        "近几天",
        "这几天",
        "近几周",
        "这几周",
        "近三周",
        "近3周",
        "最近三周",
    }
)
_LATEST_SURFACES = frozenset(
    {"本周", "最近一周", "这周", "这一周", "latest_week", "this_week"}
)
_PREV_SURFACES = frozenset({"上周", "上一周", "prev_week"})


def _json_loads(s: str | None) -> dict[str, Any]:
    if not s:
        return {}
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else {}
    except json.JSONDecodeError:
        return {}


def load_lexicon(con: Any) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        SELECT surface, canonical, tag, binds_json
        FROM intent_lexicon
        ORDER BY length(surface) DESC, surface
        """
    ).fetchall()
    out: list[dict[str, Any]] = []
    for surface, canonical, tag, binds_json in rows:
        binds = binds_json
        if isinstance(binds, str):
            binds = _json_loads(binds)
        elif not isinstance(binds, dict):
            binds = {}
        out.append(
            {
                "surface": str(surface),
                "canonical": str(canonical or surface),
                "tag": str(tag or ""),
                "binds": binds if isinstance(binds, dict) else {},
            }
        )
    return out


def detect_top_n(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Regex for arbitrary N wins when digits present; else lexicon / 前几个."""
    m = _TOP_N_RE.search(text)
    if m:
        g0 = m.group(0)
        n_s = m.group(1) or m.group(2) or m.group(3)
        n = int(n_s)
        if re.match(r"(?i)top", g0.lstrip()):
            side = "top"
        elif g0.lstrip().startswith("后"):
            side = "bottom"
        else:
            side = "top"
        return {"n": n, "side": side, "surface": re.sub(r"\s+", "", g0)}

    best: dict[str, Any] | None = None
    best_len = -1
    for item in lexicon:
        binds = item.get("binds") or {}
        if binds.get("order") is not None:
            continue
        if binds.get("side") is None and binds.get("n") is None:
            continue
        if item.get("canonical") not in {"top_n", None} and "n" not in binds:
            if "side" not in binds:
                continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            best = {"surface": surf, "side": binds.get("side") or "top"}
            if binds.get("n") is not None:
                best["n"] = int(binds["n"])
    if best:
        return best
    m2 = _TOP_FEW_RE.search(text)
    if m2:
        side = "bottom" if "后" in m2.group(0) else "top"
        return {"side": side, "surface": re.sub(r"\s+", "", m2.group(0))}
    return None


def detect_sort_order(text: str, lexicon: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    best_len = -1
    for item in lexicon:
        binds = item.get("binds") or {}
        if "order" not in binds:
            continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            best = {"order": str(binds["order"]), "surface": surf}
    return best


def detect_time_mode(
    text: str,
    *,
    lexicon: list[dict[str, Any]],
    week_universe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Internal time-surface detection. Does not lock inventory weeks."""
    parsed: list[str] = []
    num_map: dict[int, str] = dict((week_universe or {}).get("week_num_to_iso") or {})

    for m in _ISO_WEEK_RE.finditer(text):
        w = re.sub(r"(?i)w", "W", m.group(0))
        if w not in parsed:
            parsed.append(w)
    for m in _WEEK_NUM_RE.finditer(text):
        raw = m.group("a") or m.group("b")
        if not raw:
            continue
        try:
            n = int(raw)
        except ValueError:
            continue
        iso = num_map.get(n)
        if iso and iso not in parsed:
            parsed.append(iso)

    surface = ""
    mode_from_lex: str | None = None
    best_len = -1
    for item in lexicon:
        tag = item["tag"]
        if not (tag.startswith("TIME") or tag == "TIME_REL" or tag == "TIME_WEEK"):
            continue
        surf = item["surface"]
        if surf in text and len(surf) > best_len:
            best_len = len(surf)
            surface = surf
            can = str(item.get("canonical") or "")
            if can in ("all_weeks", "last_3_weeks") or surf in _ALL_WEEKS_SURFACES:
                mode_from_lex = "all_weeks"
            elif can in _LATEST_SURFACES or surf in _LATEST_SURFACES:
                mode_from_lex = "latest_week"
            elif can in _PREV_SURFACES or surf in _PREV_SURFACES:
                mode_from_lex = "prev_week"
            elif tag == "TIME_WEEK" or can.startswith("2026-W"):
                mode_from_lex = "explicit"
                if can.startswith("2026-W") and can not in parsed:
                    parsed.append(can)

    for s in sorted(_ALL_WEEKS_SURFACES, key=len, reverse=True):
        if s in text and len(s) > best_len:
            surface = s
            mode_from_lex = "all_weeks"
            best_len = len(s)
            break
    for s in sorted(_LATEST_SURFACES, key=len, reverse=True):
        if s in text and s not in ("latest_week", "this_week") and len(s) > best_len:
            surface = s
            mode_from_lex = "latest_week"
            best_len = len(s)
            break

    last_2 = bool(_LAST_2_RE.search(text))
    has_time = bool(parsed) or bool(mode_from_lex) or last_2
    return {
        "has_time": has_time,
        "parsed_weeks": parsed,
        "surface": surface,
        "mode_from_lex": mode_from_lex,
        "last_2": last_2,
    }


def _format_subject(result: dict[str, Any]) -> str:
    parts: list[str] = []
    if result.get("phrase_subject"):
        parts.append(str(result["phrase_subject"]))
    ent = result.get("entities") or {}
    reps = ent.get("reps") or []
    if reps:
        bits = []
        for r in reps:
            pid = r.get("person_id") or r.get("employee_no") or ""
            bits.append(f"「{r['name']}」({pid})" if pid else f"「{r['name']}」")
        parts.append("业代" + "、".join(bits))
    cats = ent.get("catalogs") or []
    if cats:
        bits = [f"「{c['name']}」({c.get('catalog_id') or ''})" for c in cats]
        parts.append("品类" + "、".join(bits))
    stores = ent.get("stores") or []
    for st in stores:
        if st.get("unique") and st.get("store_id"):
            parts.append(f"门店「{st['name']}」({st['store_id']})")
        else:
            parts.append(f"门店「{st['name']}」")
    if result.get("universe_subject") and not parts:
        parts.append(str(result["universe_subject"]))
    return "；".join(parts) if parts else "（未点名实体）"


def format_intent_feedback(result: dict[str, Any]) -> str:
    if result.get("ok") is False:
        reason = result.get("reason") or result.get("missing") or "unknown"
        return (
            "【意图预处理失败】\n"
            f"- [风险提醒]：{reason}\n"
            "- 门闩：本轮未锁定；禁止 query_duckdb_tool / generate_brief_tool"
        )

    if not result.get("intent_clear"):
        miss = result.get("missing") or "意图不清"
        lines = [
            "【意图未明】",
            f"- [建议]：{miss}",
        ]
        return "\n".join(lines)

    lines = ["【意图已锁定】"]
    if result.get("keep_prior"):
        lines.append("- 模式：补字段续问（keep_prior）")
        for r in result.get("risks") or []:
            lines.append(f"- [风险提醒]：{r}")
        return "\n".join(lines)

    subj = _format_subject(result)
    if subj:
        lines.append(f"- 主体：{subj}")
    metric = result.get("metric")
    if metric:
        surf = str(metric.get("surface") or "")
        table = str(metric.get("table") or "")
        col = str(metric.get("column") or "")
        if surf and table and col:
            lines.append(f"- 指标：「{surf}」可能涉及 {table}.{col}")
        elif surf:
            lines.append(f"- 指标：「{surf}」")
        hint = str(metric.get("sql_hint") or "").strip()
        if hint:
            lines.append(f"- 口径：{hint}")
    if result.get("time_surface") or result.get("time_window"):
        surf = result.get("time_surface") or result.get("time_window")
        win = result.get("time_window") or ""
        line = f"- 时间：{surf}"
        if win:
            line += f" → {win}"
        hint = str(result.get("time_sql_hint") or "").strip()
        if hint:
            line += f"；{hint}"
        lines.append(line)
    advice = str(result.get("time_advice") or "").strip()
    if advice:
        lines.append(f"- [建议]：{advice}")
    top_n = result.get("top_n")
    if top_n:
        if top_n.get("n") is not None:
            side = "前" if top_n.get("side") != "bottom" else "后"
            lines.append(f"- Top-N：{side}{top_n['n']}")
        else:
            lines.append(f"- Top-N：{top_n.get('surface') or '前几个'}")
    sort_order = result.get("sort_order")
    if sort_order:
        lines.append(f"- 排序：{sort_order.get('surface') or sort_order.get('order')}")
    for r in result.get("risks") or []:
        lines.append(f"- [风险提醒]：{r}")
    return "\n".join(lines)


def slim_llm_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Fields visible to the main LLM. No week_mode / iso_weeks."""
    out: dict[str, Any] = {
        "ok": bool(result.get("ok", True)),
        "intent_clear": bool(result.get("intent_clear")),
        "feedback": str(result.get("feedback") or ""),
    }
    if result.get("keep_prior"):
        out["keep_prior"] = True
    if result.get("time_window") and not result.get("keep_prior"):
        out["time_window"] = result["time_window"]
    if result.get("time_surface") and not result.get("keep_prior"):
        out["time_surface"] = result["time_surface"]
    if result.get("time_sql_hint") and not result.get("keep_prior"):
        out["time_sql_hint"] = result["time_sql_hint"]
    if result.get("time_advice") and not result.get("keep_prior"):
        out["time_advice"] = result["time_advice"]
    if result.get("prior_period") and not result.get("keep_prior"):
        out["prior_period"] = result["prior_period"]
    metric = result.get("metric")
    if metric and not result.get("keep_prior"):
        out["metric"] = metric
    ent = result.get("entities") or {}
    if ent and not result.get("keep_prior"):
        out["entities"] = ent
    if result.get("top_n"):
        out["top_n"] = result["top_n"]
    if result.get("sort_order"):
        out["sort_order"] = result["sort_order"]
    if result.get("next_tool"):
        out["next_tool"] = result["next_tool"]
    return out
