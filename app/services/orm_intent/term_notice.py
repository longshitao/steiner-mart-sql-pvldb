"""检索粘连残段对齐说明。只在配上某一列时出文案，查不出结果时返回空列表。"""

from __future__ import annotations

import re
from typing import Any

from app.services.orm_schema.fts_stopwords import keep_fts_token

_SEP = re.compile(r"[\s,，、;/|？?。！!：:（）()【】「」]+")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_WEEK = re.compile(r"^\d{4}-W\d{2}$")
_KEEP = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)
_PARTICLE = frozenset("上下里中")
# 问数停用词表没收、但贴在标准词边上没有偏差意义的语法单字。
_GRAMMAR = frozenset("非不各每未同查看算按比占含从到对把被数为卖店但而及或已谁家因仍排去多")

# (展示标签, 用于互为子串的词面)。` / ` 拆成各自标签；无空格的 `/` 保留整标签。
_CANONICAL: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("铺市率", ("铺市率",)),
    ("铺市店数", ("铺市店数",)),
    ("铺市", ("铺市",)),
    ("已铺市", ("已铺市",)),
    ("动销率", ("动销率",)),
    ("动销店数", ("动销店数",)),
    ("动销", ("动销",)),
    ("已动销", ("已动销",)),
    ("未动销", ("未动销",)),
    ("滞销", ("滞销",)),
    ("滞销系列", ("滞销系列",)),
    ("系列滞销", ("系列滞销",)),
    ("滞销店", ("滞销店",)),
    ("窄单率", ("窄单率",)),
    ("系列数", ("系列数", "本单系列数")),
    ("是否窄单", ("是否窄单",)),
    ("复购率", ("复购率",)),
    ("首单复购", ("首单复购",)),
    ("可评复购店数", ("可评复购店数",)),
    ("到期已复购店数", ("到期已复购店数",)),
    ("堆头数", ("堆头数",)),
    ("堆头", ("堆头", "0堆头", "零堆头", "无堆头")),
    ("进货断档天数", ("进货断档天数",)),
    ("断档天数", ("断档天数",)),
    ("个体进货间隔", ("个体进货间隔",)),
    ("进货间隔", ("进货间隔",)),
    ("渠道活跃店均额", ("渠道活跃店均额",)),
    ("首单日期", ("首单日期",)),
    ("激活首单件数", ("激活首单件数",)),
    ("激活首单SKU数", ("激活首单SKU数",)),
    ("一锤子店", ("一锤子店",)),
    ("虚拟剩余保质期", ("虚拟剩余保质期",)),
    ("双周周转需求量", ("双周周转需求量",)),
    ("拜访记录", ("拜访记录",)),
    ("停留时长", ("停留时长",)),
    ("今日主推路线", ("今日主推路线",)),
    ("候选路线", ("候选路线",)),
    ("距上次跑线天数", ("距上次跑线天数",)),
    ("商超", ("商超",)),
    ("陈列店", ("陈列店",)),
    ("陈列专架", ("陈列专架",)),
    ("双支柱", ("双支柱",)),
    ("沉睡", ("沉睡",)),
    ("未拜访沉睡", ("未拜访沉睡",)),
    ("空跑沉睡", ("空跑沉睡",)),
    ("品项", ("品项",)),
    ("品系/系列", ("品系", "系列")),
    ("口味", ("口味",)),
    ("单品/SKU", ("单品", "SKU")),
    ("单均件数", ("单均件数",)),
    ("路线分布", ("路线分布",)),
    ("各路线", ("各路线",)),
    ("近7天", ("近7天",)),
    ("上周", ("上周",)),
    ("本月", ("本月",)),
    ("上个月", ("上个月", "上个月份")),
    ("上一期", ("上一期",)),
    ("失客", ("失客",)),
    ("失客门店", ("失客门店",)),
    ("今日主推线归属", ("今日主推线归属", "主推线归属")),
    ("特陈/窄单", ("特陈", "窄单")),
    ("缩量店", ("缩量店",)),
    ("薄铺店", ("薄铺店",)),
    ("高频复购高潜小店", ("高频复购高潜小店",)),
    ("陈列专架断档预警", ("陈列专架断档预警", "专架断档预警")),
    ("临期预警", ("临期预警",)),
    ("效期预警", ("效期预警",)),
    ("品效剪刀差", ("品效剪刀差",)),
    ("已进货系列与全所 TOP5 畅销系列的缺口对比", ("已进货系列与全所 TOP5 畅销系列的缺口对比",)),
    ("周边同渠道活跃店的主销品系", ("周边同渠道活跃店的主销品系",)),
    ("昨日拜访未开单门店", ("昨日拜访未开单门店",)),
    ("案卷流转状态", ("案卷流转状态",)),
    ("未核销或复发案卷", ("未核销或复发案卷",)),
    ("拍照识别", ("拍照识别",)),
    ("排面识别", ("排面识别",)),
)

_SURFACES = {s for _, surfaces in _CANONICAL for s in surfaces}


_RAW_TERM = re.compile(r"检索词「([^」]*)」")


def collapse_contained_notices(notices: list[str]) -> list[str]:
    """检索词互相包含时只留更长的那条。"""
    raws = []
    for text in notices:
        m = _RAW_TERM.search(text or "")
        raws.append(m.group(1) if m else "")
    kept: list[str] = []
    for text, raw in zip(notices, raws):
        if not text:
            continue
        if raw and any(
            other and other != raw and raw in other and len(other) > len(raw) for other in raws
        ):
            continue
        if text not in kept:
            kept.append(text)
    return kept


def render_brief_with_notice(body: str, notices: list[str], sql_basis: str = "") -> str:
    """简报成功后的可见正文。notices 为空时不出现术语标题。"""
    content = body or ""
    if notices:
        lines = "\n".join(f"- {item}" for item in notices)
        content = content.rstrip() + f"\n\n【术语偏差与口径说明】\n{lines}"
    if sql_basis:
        content = content.rstrip() + "\n\n" + sql_basis
    return content


def compose_brief_delivery(
    body: str,
    notices: list[str],
    sql_basis: str = "",
    *,
    delivered: bool,
) -> str:
    """无行或简报失败时 delivered=False，原样返回，不插术语标题。"""
    if not delivered:
        return body or ""
    return render_brief_with_notice(body, collapse_contained_notices(notices), sql_basis)


def build_search_term_notices(
    raw_query: str,
    hits: list[dict[str, Any]] | None,
    *,
    question: str = "",
    con: Any | None = None,
) -> list[str]:
    """粘连残段配上某一列才返回说明。hits 为空直接 []。"""
    rows = [h for h in (hits or []) if isinstance(h, dict)]
    if not rows:
        return []
    coverage = set(_SURFACES)
    coverage.update(_lexicon_surfaces(con))
    notices: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        if text and text not in seen:
            seen.add(text)
            notices.append(text)

    for part in _iter_parts(raw_query or ""):
        for span, token in _glued(part, rows, con, coverage):
            hit = _pick(rows, token)
            if hit is not None:
                add(_format(span, hit, token))

    for part in _iter_parts(question or ""):
        for span, token in _glued(part, rows, con, coverage):
            hit = _pick(rows, token)
            if hit is not None:
                add(_format(span, hit, token))
    return collapse_contained_notices(notices)


def _iter_parts(text: str):
    for part in _SEP.split(text or ""):
        part = part.strip()
        if not part or _IDENT.fullmatch(part) or _WEEK.fullmatch(part) or part.isdigit():
            continue
        yield part


def _noise(tok: str) -> bool:
    t = tok.strip()
    if not t or t.isdigit() or not keep_fts_token(t):
        return True
    return t in _PARTICLE or t in _GRAMMAR


def _glued(
    part: str,
    hits: list[dict[str, Any]],
    con: Any | None,
    coverage: set[str],
) -> list[tuple[str, str]]:
    """只保留原串中紧贴标准词的单字残段。被虚词隔开或多字残段不报。"""
    toks = _tokens(part, con, coverage)
    found: list[tuple[str, str]] = []
    for i, token in enumerate(toks):
        if token not in coverage or _pick(hits, token) is None:
            continue
        left = (
            toks[i - 1]
            if i > 0
            and toks[i - 1] not in coverage
            and (toks[i - 1] + token) in part
            and not (
                i >= 2
                and toks[i - 2] not in coverage
                and (toks[i - 2] + toks[i - 1]) in part
            )
            else ""
        )
        right = (
            toks[i + 1]
            if i + 1 < len(toks)
            and toks[i + 1] not in coverage
            and (token + toks[i + 1]) in part
            and not (
                i + 2 < len(toks)
                and toks[i + 2] not in coverage
                and (toks[i + 1] + toks[i + 2]) in part
            )
            else ""
        )
        sides = [s for s in (left, right) if s]
        if not sides or any(len(side) != 1 for side in sides):
            continue
        if any(_tail_fragment(side, part, coverage) for side in sides):
            continue
        pieces: list[str] = []
        if left:
            pieces.append(left)
        pieces.append(token)
        if right:
            pieces.append(right)
        found.append(("".join(pieces), token))
    found.extend(_raw_glued(part, hits, con, coverage))
    return found


def _tail_fragment(ch: str, part: str, coverage: set[str]) -> bool:
    """单字只是同块里另一个标准词的词尾，例如「专商超」切出的「超」。"""
    return any(len(s) >= 2 and s.endswith(ch) and s in part for s in coverage)


def _word_spans(part: str, con: Any | None, coverage: set[str]) -> list[tuple[str, int, int]]:
    pos = 0
    spans: list[tuple[str, int, int]] = []
    for word in _cut(part, con, coverage):
        w = str(word)
        i = part.find(w, pos)
        if i < 0:
            continue
        spans.append((w, i, i + len(w)))
        pos = i + len(w)
    return spans


def _raw_glued(
    part: str,
    hits: list[dict[str, Any]],
    con: Any | None,
    coverage: set[str],
) -> list[tuple[str, str]]:
    """标准词在原块里，左侧单字是所在切词的词首。jieba 把「专商超」切成「专商 / 超」时仍认「专商超」。"""
    names: list[str] = []
    for hit in hits:
        if not _column(hit):
            continue
        biz = str(hit.get("business_name") or "").strip()
        cands = ([biz] if biz else []) + _synonyms(hit)
        for name in cands:
            if len(name) >= 2 and name not in names and _pick(hits, name) is not None:
                names.append(name)
    names.sort(key=len, reverse=True)
    spans = _word_spans(part, con, coverage)
    found: list[tuple[str, str]] = []
    taken: list[tuple[int, int]] = []
    for name in names:
        start = 0
        while True:
            i = part.find(name, start)
            if i < 0:
                break
            start = i + len(name)
            if i == 0:
                continue
            left = part[i - 1]
            if _noise(left) or not ("\u4e00" <= left <= "\u9fff"):
                continue
            word = next((w for w, s, e in spans if s <= i - 1 < e), None)
            wstart = next((s for w, s, e in spans if s <= i - 1 < e), None)
            if word is None or wstart != i - 1:
                continue
            if _tail_fragment(left, part, coverage):
                continue
            raw = left + name
            if raw in coverage:
                continue
            end = i + len(name)
            if any(s <= i - 1 and end <= e for s, e in taken):
                continue
            found.append((raw, name))
            taken.append((i - 1, end))
    return found


def _lexicon_surfaces(con: Any | None) -> set[str]:
    if con is None:
        return set()
    try:
        rows = con.execute("SELECT surface FROM intent_lexicon").fetchall()
    except Exception:
        return set()
    return {str(r[0]).strip() for r in rows if r and str(r[0]).strip()}


def _tokens(text: str, con: Any | None, coverage: set[str]) -> list[str]:
    words = _cut(text, con, coverage)
    out: list[str] = []
    for w in words:
        t = w.strip()
        if not t or _noise(t) or not _KEEP.search(t):
            continue
        out.append(t)
    return out


def _cut(text: str, con: Any | None, coverage: set[str]) -> list[str]:
    if con is not None:
        try:
            from app.services.orm_intent.jieba_lexicon import tokenize

            words, _ = tokenize(text, con=con)
            return [str(w) for w in words if str(w).strip()]
        except Exception:
            pass
    import jieba

    tok = jieba.Tokenizer()
    for s in coverage:
        if "/" in s or " " in s or len(s) < 2:
            continue
        tok.add_word(s, len(s) * 1_000_000)
    return [str(w) for w in tok.cut(text) if str(w).strip()]


def _column(hit: dict[str, Any]) -> str:
    return str(hit.get("column") or "").strip()


def _synonyms(hit: dict[str, Any]) -> list[str]:
    raw = str(hit.get("synonyms") or "")
    return [s.strip() for s in raw.replace(",", "、").split("、") if s.strip()]


def _matches(hit: dict[str, Any], token: str) -> bool:
    if not _column(hit) or not token:
        return False
    biz = str(hit.get("business_name") or "").strip()
    return biz == token or token in _synonyms(hit)


def _pick(hits: list[dict[str, Any]], token: str) -> dict[str, Any] | None:
    cands = [h for h in hits if _matches(h, token)]
    if not cands:
        return None

    def key(h: dict[str, Any]) -> tuple:
        biz = str(h.get("business_name") or "").strip()
        table = str(h.get("table") or "")
        return (
            0 if biz == token else 1,
            0 if table == "metric_store_asof" else 1,
            0 if table.startswith("metric_") else 1,
            -float(h.get("score") or 0.0),
            int(h.get("rank") or 10**9),
        )

    return min(cands, key=key)


def _short_name(hit: dict[str, Any]) -> str:
    snippet = str(hit.get("snippet") or "")
    cut = len(snippet)
    for i, ch in enumerate(snippet):
        if ch in "（；":
            cut = i
            break
    name = snippet[:cut].strip()
    return name or str(hit.get("business_name") or "").strip()


def _suggest(raw: str) -> list[str]:
    scored: list[tuple[int, str]] = []
    for label, surfaces in _CANONICAL:
        best = 0
        for s in surfaces:
            if len(s) < 2 or len(raw) < 2:
                continue
            if s in raw or raw in s:
                best = max(best, min(len(s), len(raw)))
        if best:
            scored.append((best, label))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: list[str] = []
    for _, label in scored:
        if label not in out:
            out.append(label)
        if len(out) == 3:
            break
    return out


def _format(raw: str, hit: dict[str, Any], token: str) -> str:
    table = str(hit.get("table") or "")
    column = _column(hit)
    short = _short_name(hit) or token
    text = (
        f"检索词「{raw}」不是标准术语。"
        f"检索把它对齐到了「{short}（{table}.{column}）」。"
    )
    tips = _suggest(raw)
    if tips:
        joined = "、".join(f"「{s}」" for s in tips)
        text += f"更接近的标准词：{joined}。"
    return text
