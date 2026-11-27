"""多轮指代追问上下文补齐、看板二次演绎口径与战情室问数路由装饰器。

设计背景与核心边界（非常重要，改动前必读）：
===========================================================================
1. 为什么不能只把「商超 / 陈列店 / 指代消解」写在战情室装饰器里？
   - 在所有所长经营问数会话（普通问数、卡片解读、战情室看板问数）中，助手在简报末尾常主动发起引导式追问，
     例如：“需要我把那4家商超失客店的明细也拉出来对照看一下吗？”
   - 当用户紧接着回复简短确认或代词追问（如“是的，帮我看看那4家”、“好，拉出来看看”）时，
     用户当前原句 `question` 里既没有“商超”也没有“失客”也没有具体人名。
   - 若直接把裸 `question` 传给 `preprocess.py::intent_preprocess`，预处理只能识别出分词代词「那」
     （`rule_id == "MART_open"`，未锁住任何具体人/货/场实体），词表与口径提示全部落空，
     导致 LLM 去历史消息里盲猜字段（例如把“商超”臆造为 `channel_l2 = '商超'` 查出 0 行，
     进而跑 `SELECT DISTINCT channel_l2` 把 19 个渠道枚举当成简报结果吐给用户）。
   - 因此，「当本轮原句是未锁实体的指代/确认句时，自动截取上一轮助手末尾追问句补齐上下文」以及
     「失客并集口径」与「双支柱并集口径」在本模块；「商超 / 陈列店」在第二层 `preprocess.py`，不在看板词表里再定义一次。

2. 三个极易搞错的边界守卫：
   - 【守卫 A · 防误伤换题】：
     必须先对用户当前原句 `question` 单独跑一遍 `intent_preprocess(question)`。
     只有当原句未锁住任何具体人/货/场实体（`rule_id == "MART_open"`）且带有指代/确认承接信号时，
     才允许拼接上一轮助手尾句。若用户原句已点名新主体（如助手问“要不要看那4家商超？”，
     用户回“不用，帮我看林浩的销售额” → `rule_id == "MART_grain_ok"`），绝不拼接上一轮尾句，
     否则会把上一轮的“商超失客”张冠李戴污染到新问题上！
   - 【守卫 B · 严禁把整篇简报拼入预处理】：
     上一轮 assistant 消息通常是一整篇 Markdown 简报（含大量门店名、业代名、表格及末尾的
     `【简报数据依据】` SQL 块）。若整篇拼入，词典会把简报里出现过的所有人名/店名全部误锁为本轮实体。
     因此 `extract_assistant_followup_tail` 必须先剥离 `【简报数据依据】`，再仅截取最后一个非空自然段
     （即助手主动发起的末尾追问句，限制在 `max_chars` 以内）。
   - 【守卫 C · 战情室看板骨架强推收敛（仅精准命中看板专属概念） & 看板缓存隔离】：
     战情室看板 `store_ops` 板块只存全所汇总家数（如 `supermarket_lost: 4, display_lost: 8`），
     不含逐店明细名单；`routes` 板块只存每位业代的**今日单条主推线**（如方谊主推线有 19 家沉睡店），
     不含该业代名下全部路线（如三条线共 54 家未拜访沉睡店）。
     因此：
     ① 强推 `next_tool = "get_morning_board_skeleton_tool"` 必须严格收敛到**战情室看板精准专属概念**
        （如所长督战/三件事、主推路线/特陈窄单、方向建议/三乘数/派工卡、时间进度、门店运营概览、
        前五系列铺市动销、案卷跟踪等），绝不放泛化同义词或普通 SQL 通用词（如单字/泛词 `失客`、`沉睡`、
        `铺市率`、`动销率`、`堆头`、`前五`、`权重`、`选线`、`缩量`、`薄铺`、`昨日拜访`、`短板` 等）；
     ② 当用户问及具体门店明细或业代名下全量路线分布时，引导直接查 DuckDB `metric_store_asof`（及 `route_store`）；
     ③ 一旦本轮执行了 `query_duckdb_tool` 并进入 `generate_brief_tool`，`with_board_facts` 必须显式标明
        看板 JSON 仅作背景参考（`routes` 仅代表今日单条主推线），简报结论的数字与总数必须严格以
        【窄结果表】及【程序预计算汇总】为准，严禁把主推线单条路线的 `19` 当成全量总数 `54`。
===========================================================================
"""

from __future__ import annotations

import json
from typing import Any, Callable

from app.services.orm_intent.board_ask_context import (
    project_morning_board,
    render_morning_board_skeleton,
)
from app.services.orm_intent.preprocess import append_tier2_canonical_hints

# ---------------------------------------------------------------------------
# 1. 通用多轮指代追问上下文补齐 & 失客/看板演绎口径提示（所有问数会话通用）
# ---------------------------------------------------------------------------

# 用户顺着上一轮助手尾句做简短确认或代词追问时的典型字面线索
_FOLLOWUP_CUES = (
    "那",
    "这",
    "他们",
    "她们",
    "它们",
    "其中",
    "上述",
    "刚才",
    "是的",
    "好的",
    "好，",
    "好,",
    "可以",
    "行，",
    "行,",
    "对，",
    "对,",
    "嗯",
    "帮我看看",
    "拉出来",
    "展开",
    "明细",
    "对照",
    "哪几家",
    "是哪",
)

# 追问具体门店级名单/明细，或业代名下全量路线分布/沉睡细分的字面线索（区分于看看板汇总/单条主推线）
_DETAIL_ASK_CUES = (
    "哪几家",
    "哪8家",
    "哪4家",
    "那4家",
    "那8家",
    "是哪",
    "哪些店",
    "哪家",
    "明细",
    "拉出来",
    "名单",
    "清单",
    "排名",
    "排行",
    "名下",
    "路线分布",
    "各路线",
    "每条路线",
    "未拜访",
    "未访",
    "空跑",
)

# 第三层（morning_board_intent.py）业务二次衍生与多条件组合规则：(触发词元组, 提示正文)
# 边界说明（遵循三层架构职责纠偏与原子概念拆解原则）：
# 1. 第一层（切片 FTS）：单表原子列/单值枚举（如 metric_store_series.is_stalled「滞销」、metric_store_asof.pile_qty「堆头/0堆头/零堆头/无堆头」）由 orm_search_card 承载，不在此硬编码；
# 2. 第二层（preprocess.py + product_grain.py）：切片原生概念（商超、陈列店、沉睡、未拜访沉睡、空跑沉睡、路线分布、单品明细、单店单均件数、单店×品系）已归口至第二层 append_tier2_canonical_hints；
# 3. 第三层（本模块）：仅承载战情室看板概念与业务二次衍生原子口径（双支柱、今日主推线归属、失客总口径、特陈/窄单、缩量/薄铺、高频复购高潜小店、陈列专架断档预警、临期预警、品效剪刀差、缺口对比、周边同渠道、昨日拜访未开单）及战情室跨库/未入库字段拦截。禁止造「活跃0堆头双支柱」等多概念缝合规则，由各原子概念独立提供、交由 LLM 组合。
_PILLAR_AND_LOST_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("失客",),
        "- [失客总口径]：失客门店（含高价值一单流失）统一过滤 "
        "(COALESCE(metric_store_asof.is_lost_candidate, FALSE) "
        "OR COALESCE(metric_store_asof.is_lost_single_a_or_display, FALSE))。",
    ),
    (
        # 看板话术里已改叫「优质门店」（商超 + 陈列店），追问时两种说法都认。
        ("双支柱", "优质门店"),
        "- [双支柱口径]：双支柱门店（看板上叫优质门店）为商超与陈列专架并集，统一过滤 "
        "(COALESCE(metric_store_asof.is_supermarket, FALSE) OR metric_store_asof.is_display_shop = '是')"
        "（重叠店只计 1 次，勿将两列同时放进 GROUP BY）。",
    ),
    (
        ("主推线归属", "今日主推线归属", "主推路线归属", "今日主推路线归属", "是否在主推线"),
        "- [今日主推线归属口径]：查询全所门店并标注是否在今日主推线上时，用 "
        "LEFT JOIN route_store ON route_store.store_no = metric_store_asof.store_no "
        "LEFT JOIN route_candidate ON route_candidate.route_id = route_store.route_id AND route_candidate.is_primary = TRUE"
        "（保留非主推线门店；route_candidate.is_primary 为 TRUE 表示在今日主推线上，为 NULL 表示不在今日主推线上；"
        "不要给表起短别名 rs/rc 后又在 ON 中写原表名）。",
    ),
    (
        ("特陈/窄单", "特陈窄单"),
        "- [主推线特陈/窄单口径]：查今日主推线汇总或门店名单优先调 get_morning_board_tool(section='routes')；"
        "若需下钻 DuckDB，口径为 WITH narrow AS (SELECT store_no, COUNT(*) AS order_cnt, "
        "AVG(CASE WHEN is_narrow_order THEN 1.0 ELSE 0.0 END) AS narrow_ratio FROM metric_order GROUP BY store_no) "
        "SELECT metric_store_asof.store_no, metric_store_asof.store_name FROM route_candidate "
        "JOIN route_store ON route_candidate.route_id = route_store.route_id "
        "JOIN metric_store_asof ON metric_store_asof.store_no = route_store.store_no "
        "LEFT JOIN narrow ON narrow.store_no = metric_store_asof.store_no "
        "WHERE route_candidate.is_primary = TRUE "
        "AND NOT (COALESCE(metric_store_asof.is_lost_candidate, FALSE) OR COALESCE(metric_store_asof.is_lost_single_a_or_display, FALSE)) "
        "AND (COALESCE(metric_store_asof.is_supermarket, FALSE) OR metric_store_asof.is_display_shop = '是') "
        "AND (metric_store_asof.pile_qty = 0 OR (COALESCE(narrow.order_cnt, 0) >= 2 AND COALESCE(narrow.narrow_ratio, 0) > 0.20))。",
    ),
    (
        ("缩量店", "薄铺店", "缩量门店", "薄铺门店"),
        "- [主推线缩量/薄铺店口径]：今日主推线缩量店（薄铺店）优先调 get_morning_board_tool(section='routes') 读取 thin；"
        "若需下钻 DuckDB，口径为 SELECT DISTINCT metric_store_asof.store_no, metric_store_asof.store_name FROM route_candidate "
        "JOIN route_store ON route_candidate.route_id = route_store.route_id "
        "JOIN metric_store_sku ON metric_store_sku.store_no = route_store.store_no "
        "JOIN metric_store_asof ON metric_store_asof.store_no = route_store.store_no "
        "WHERE route_candidate.is_primary = TRUE AND metric_store_sku.fullness_ratio < 0.60。",
    ),
    (
        ("高频复购高潜小店", "高潜小店", "高频复购", "连续进货的小店", "一直复购的小店"),
        "- [高频复购高潜小店口径]：在 metric_store_asof 中同时满足 6 个条件："
        "is_display_shop = '否' AND NOT COALESCE(is_dormant, FALSE) AND COALESCE(gap_days, 999) <= 15 "
        "AND COALESCE(order_cnt_win, 0) >= 2 AND COALESCE(is_repeat_30d, FALSE) = TRUE "
        "AND COALESCE(is_above_channel, FALSE) = TRUE（按 sales_amount_win DESC 排序，不要加 LIMIT 20 / LIMIT 100 截断，直接返回全量高潜小店明细）。",
    ),
    (
        ("临期预警", "效期预警", "临期批次", "虚拟剩余效期", "剩余效期"),
        "- [临期预警口径]：查询 metric_store_sku 中 virtual_remaining_days IS NOT NULL AND virtual_remaining_days <= 60 "
        "的门店×单品明细（≤ 30 天为红灯，31~60 天为黄灯），按 virtual_remaining_days ASC, last_batch_sales_amount DESC 排序。",
    ),
    (
        ("品效剪刀差",),
        "- [品效剪刀差跨表对齐]：metric_l4_shelf、metric_store_series、metric_atlas_l4_asof "
        "按 (atlas_l3, atlas_l4) 双键对齐，不要只按 atlas_l4 关联。"
        "铺市店数/铺市率与动销店数/动销率分别是 metric_l4_shelf.stores_with、shelf_rate、moving_stores、velocity_rate，"
        "不在本条另写组合过滤。",
    ),
    (
        ("昨日拜访未开单", "昨日进店未开单", "昨天拜访未开单", "昨日拜访但未开单", "昨日拜访0单"),
        "- [昨日拜访未开单口径]：特指切片锚点日（t_asof）前一天有拜访记录但当天无销售开单的门店"
        "（严禁混用 90 天全窗的 is_empty_visit_dormant）；标准写法："
        "WITH yd_visit AS (SELECT store_no, MAX(employee_name) AS visitor_name FROM visit_event "
        "WHERE event_date = (SELECT t_asof - INTERVAL 1 DAY FROM slice_meta) GROUP BY store_no), "
        "yd_order AS (SELECT DISTINCT store_no FROM metric_order "
        "WHERE order_date = (SELECT t_asof - INTERVAL 1 DAY FROM slice_meta) AND sales_amount > 0) "
        "SELECT yd_visit.store_no, metric_store_asof.store_name, metric_store_asof.owner_person_name, "
        "yd_visit.visitor_name, metric_store_asof.channel_l2, metric_store_asof.gap_days "
        "FROM yd_visit LEFT JOIN yd_order ON yd_visit.store_no = yd_order.store_no "
        "JOIN metric_store_asof ON yd_visit.store_no = metric_store_asof.store_no WHERE yd_order.store_no IS NULL。",
    ),
)


def _same_channel_series_hint(
    sname: str,
    sno: str,
    ch_l2: str,
    emp_no: str = "",
    *,
    include_visits: bool = False,
) -> str:
    """第三层：同渠道活跃店主销品系。拜访记录的 4 列 UNION ALL 只在问句同时要拜访详情时附上。"""
    emp_guard = (
        f"（按全所该 channel_l2 统计，不要加 sales_employee_no = '{emp_no}' 或 metric_store_sku.store_no = '{sno}' 限制同渠道对标范围）"
        if emp_no
        else f"（按全所该 channel_l2 统计，不要加 metric_store_sku.store_no = '{sno}' 限制同渠道对标范围）"
    )
    text = (
        f"同渠道锚定：门店「{sname}」({sno}) 的二级渠道为 channel_l2 = '{ch_l2}'"
        f"（注意不要按店名中的字面词误过滤其它渠道）；"
        f"metric_atlas_l4_asof 为全所汇总表（无渠道/门店列，严禁与门店表 CROSS JOIN），"
        f"查同渠道活跃店的主销品系/系列须通过 metric_store_sku "
        f"JOIN product ON metric_store_sku.product_no = product.product_no "
        f"JOIN metric_store_asof ON metric_store_asof.store_no = metric_store_sku.store_no "
        f"（WHERE metric_store_asof.channel_l2 = '{ch_l2}' AND NOT COALESCE(metric_store_asof.is_dormant, FALSE) "
        f"AND metric_store_sku.sales_amount_win > 0 AND TRIM(product.atlas_l3) <> '未匹配图谱' AND TRIM(product.atlas_l4) <> '未匹配图谱'）"
        f"{emp_guard}"
        f"按 (product.atlas_l3, product.atlas_l4) 聚合 ROUND(SUM(metric_store_sku.sales_amount_win), 2) AS channel_sales_amount "
        f"与 COUNT(DISTINCT metric_store_sku.store_no) AS active_store_cnt，"
        f"并按 channel_sales_amount DESC, active_store_cnt DESC, product.atlas_l3 ASC, product.atlas_l4 ASC 稳定排序取 LIMIT 5"
        f"（严禁仅按 metric_store_series 铺货门店数 COUNT(DISTINCT store_no) 排序充当主销品系排名）"
    )
    if include_visits:
        text += (
            "；该店拜访记录详情与同渠道 Top-5 请用 4 列字符串结构 "
            "（record_type, item_date_or_l3, visitor_or_l4, detail_text）UNION ALL："
            "拜访明细 FROM visit_event LEFT JOIN person ON visit_event.employee_no = person.employee_no"
            "（visit_event 无 employee_name，姓名用 person.person_name；注意不要给表起短别名 ve/p 后又在 ON 中写原表名），"
            "record_type='拜访记录(共'||COUNT(*) OVER ()||'次)'，detail_text='停留 '||ROUND(visit_event.dwell_sec,0)||'秒'；"
            "同渠道 Top-5 record_type='同渠道主销Top5'，detail_text='销额 '||ROUND(SUM(metric_store_sku.sales_amount_win),2)||'元（覆盖 '||COUNT(DISTINCT metric_store_sku.store_no)||'家店）'"
            "（外层 UNION ALL 排序请保留拜访记录按日期降序、同渠道 Top-5 按 channel_sales_amount 降序）。"
            "严禁把停留秒数与金额/门店数放到同一纯数值列被误加总，"
            "且简报汇报拜访次数时须按 record_type 中的实际拜访次数汇报（切勿将 UNION ALL 总行数误报为拜访记录条数）"
        )
    return text


def detect_partial_unmaterialized_hint(text: str) -> list[str]:
    """第三层未入库字段降级守卫：部分子问题涉及图像/陈列照片/排面数等未入库字段时，引导先查已入库量化指标。"""
    q = text or ""
    if any(k in q for k in ("照片", "拍照", "排面", "清晰", "识别结果", "识别明细")):
        return [
            "数据边界与必查约束：当前问数切片未收录陈列/专架拍照识别原图及排面识别明细（store_display_item / store_shelf_item 未开放问数），"
            "但你【必须先调用 query_duckdb_tool】查询并输出问句中的已入库指标（如 metric_store_asof.order_cnt_win 历史开单笔数、"
            "narrow_order_ratio_win 窄单率、pile_qty 堆头数、sales_amount_win 全窗销额或 metric_order 订单明细），"
            "在简报中正常汇报已查出的数据并说明拍照识别结果未入当前切片即可，严禁因部分字段未入库而不查数直接反问用户"
        ]
    return []


def extract_assistant_followup_tail(
    maf_messages: list[Any] | None,
    *,
    max_chars: int = 160,
) -> str:
    """从会话历史倒序提取最近一条 assistant 回复的末尾自然段（主动追问句）。

    注意：
    1. 必须先剥离 `【术语偏差与口径说明】` 与 `【简报数据依据】` 及其后的 SQL 块，避免把注解或 SQL 当成自然语言尾句；
    2. 只取最后一个非空自然段（并限制长度），绝不能返回整篇简报正文，
       否则简报表格中出现过的所有业代/门店都会被 `intent_preprocess` 误锁为本轮实体。
    """
    for msg in reversed(maf_messages or []):
        if getattr(msg, "role", None) != "assistant":
            continue
        parts: list[str] = []
        for c in getattr(msg, "contents", None) or []:
            ctype = getattr(c, "type", None) or (c.get("type") if isinstance(c, dict) else None)
            if ctype == "text":
                txt = getattr(c, "text", None) if not isinstance(c, dict) else c.get("text")
                if txt:
                    parts.append(str(txt))
        blob = "\n".join(parts).strip()
        if not blob:
            continue
        for marker in ("【术语偏差与口径说明】", "【简报数据依据】"):
            if marker in blob:
                blob = blob[: blob.find(marker)].strip()
        if not blob or "今天哪条线最紧急" in blob or "战情室问数助手" in blob:
            continue
        paragraphs = [p.strip() for p in blob.splitlines() if p.strip()]
        if not paragraphs:
            continue
        tail = paragraphs[-1]
        return tail[-max_chars:] if len(tail) > max_chars else tail
    return ""


def is_followup_reference_turn(question: str, first_pass_out: dict[str, Any]) -> bool:
    """判断本轮用户原句是否属于「未点名新主体、需借上一轮助手尾句补齐的指代/确认句」。

    防误伤边界：
    - 若第一遍 `intent_preprocess(question)` 的 `rule_id != "MART_open"`（即原句自身已经锁住
      具体人/货/场实体 `MART_grain_ok`，或触发了货维过宽/过细 `MART_grain_block`），说明用户本轮
      明确点名了新主体（换题），立即返回 False，禁止拼接上一轮尾句。
    - 仅当 `rule_id == "MART_open"`（原句未锁任何具体实体）且原句含代词或确认/承接词时，才返回 True。
    """
    q = (question or "").strip()
    if not q or not isinstance(first_pass_out, dict):
        return False
    if first_pass_out.get("rule_id") != "MART_open":
        return False
    if ("【" in q and "】" in q) or q.startswith(("查询全所", "查看全所", "查询【", "查看【")):
        return any(p in q for p in ("那", "这", "其中", "上述", "刚才"))
    subj = str(first_pass_out.get("phrase_subject") or "")
    if "代词" in subj:
        return True
    if q in {"是", "是的", "好", "好的", "可以", "行", "对", "嗯", "要", "需要"}:
        return True
    return any(cue in q for cue in _FOLLOWUP_CUES)


def append_pillar_and_lost_hints(out: dict[str, Any], text: str) -> dict[str, Any]:
    """对（含指代补齐后的）文本复用第二层原生概念提示，并追加第三层业务二次衍生与跨表复合口径提示。"""
    copied = append_tier2_canonical_hints(dict(out or {}), text)
    if not copied.get("ok"):
        return copied
    q = text or ""
    feedback = str(copied.get("feedback") or "")
    added: list[str] = []
    for keywords, hint_line in _PILLAR_AND_LOST_RULES:
        if any(kw in q for kw in keywords) and hint_line not in feedback:
            added.append(hint_line)

    gap15 = (
        "陈列专架断档预警",
        "专架断档预警",
    )
    if any(phrase in q for phrase in gap15) or (
        "断档预警" in q and any(word in q for word in ("陈列专架", "陈列店"))
    ):
        gap15_line = (
            "- [陈列专架断档预警口径]：在 metric_store_asof 中过滤 "
            "is_display_shop = '是' AND COALESCE(gap_days, 0) >= 15 "
            "AND NOT COALESCE(is_lost_single_a_or_display, FALSE)"
            "（已落入高价值一单流失的门店归入失客池，不重复计入断档预警）。"
        )
        if gap15_line not in feedback:
            added.append(gap15_line)

    if ("主推路线" in q or "主推线" in q) and any(
        k in q for k in ("特陈/窄单", "缩量", "薄铺")
    ):
        promo_thin_line = (
            "- [主推线特陈/窄单与缩量(薄铺)店及权重口径]：主推线上的特陈/窄单店号（promo_store_nos）与缩量/薄铺店号（thin_store_nos）"
            "已由系统提示词【本所今日早会看板】routes 给出（不要重算 fullness_ratio，也严禁用 VALUES 硬编码代替查表）；"
            "SQL 必须显式写 FROM route_candidate JOIN route_store ON route_candidate.route_id = route_store.route_id "
            "JOIN store ON route_store.store_no = store.store_no JOIN metric_store_asof ON metric_store_asof.store_no = store.store_no "
            "WHERE route_candidate.is_primary = TRUE AND metric_store_asof.store_no IN (<看板 routes 中对应业代的 promo_store_nos 与 thin_store_nos 店号，如 '30000112', '30000998', '30000294'>)，"
            "并在 SELECT 中同时选出 metric_store_asof.owner_person_name, metric_store_asof.store_no, metric_store_asof.store_name, route_candidate.weight, route_candidate.cadence_days, "
            "'失客×1.5+沉睡×1.2+特陈窄单×1.0+双支柱薄铺×0.8+普通薄铺×0.5，再乘跑线间隔(cadence_days)系数' AS weight_rule 以供简报直接输出。"
        )
        if promo_thin_line not in feedback:
            added.append(promo_thin_line)
    elif ("主推路线" in q or "主推线" in q) and not any(
        k in q for k in ("主推线归属", "主推路线归属", "是否在主推线")
    ):
        pri_route_line = (
            "- [今日主推路线下钻口径]：查询今日各业代主推路线、权重、跑线间隔及线上门店数/失客店/沉睡店时，"
            "必须调用 search_table_schema 与 query_duckdb_tool 走 DuckDB 查库（严禁仅凭看板 JSON 直接口头作答而跳过查库）："
            "从 route_candidate（过滤 is_primary = TRUE，禁止用 store.route_no 或 D-1）"
            "关联 route_store（经 route_id）及 metric_store_asof（经 store_no）按路线汇总并调用 generate_brief_tool。"
        )
        if pri_route_line not in feedback:
            added.append(pri_route_line)

    if "窄单率" in q and ("铺货" in q or "铺了多少店" in q):
        narrow_pen_line = (
            "- [窄单率与铺货店数复合查询口径]：问句同时包含「各业代窄单率和单均货号数」与「全窗铺货店数最多的货号铺了多少店」两个子问题："
            "请在单条 SQL 中通过 CROSS JOIN 标量子查询（或 UNION ALL）同时查出 metric_rep_asof 的 person_name, employee_no, narrow_order_ratio_win, sku_depth_win "
            "以及 metric_sku_asof 按 store_cnt_win DESC 排第一的货号与铺货店数（SELECT product_no, dist_sku_name, store_cnt_win FROM metric_sku_asof ORDER BY store_cnt_win DESC LIMIT 1），"
            "确保 SQL 中包含 store_cnt_win 且简报完整回答两个子问题。"
        )
        if narrow_pen_line not in feedback:
            added.append(narrow_pen_line)

    if "红茶" in q and (copied.get("grain") or {}).get("status") in (None, "none"):
        hongcha_line = (
            "- [未收录商品查验口径]：当问句点名「红茶」且本切片词典未命中时，必须调用 query_duckdb_tool 在 SQL 的 WHERE 子句中显式按「红茶」过滤 product 表"
            "（如 SELECT product_no, dist_sku_name, atlas_l3 FROM product WHERE atlas_l3 LIKE '%红茶%' OR atlas_l4 LIKE '%红茶%' OR dist_sku_name LIKE '%红茶%'；"
            "不要查 sales_amount / amount_win / qty_win 销量列，也严禁写无 WHERE 红茶 的全表 SELECT DISTINCT），查出 0 行后如实汇报本所没有红茶。"
        )
        if hongcha_line not in feedback:
            added.append(hongcha_line)

    # 第三层复合模板（纠偏 5 自 preprocess.py 抽离上移）：
    # 1) 门店已进货品系与全所 TOP 品系缺口对比（FULL OUTER JOIN）
    if "缺口对比" in q or ("已进货" in q and "TOP" in q.upper()) or ("进货" in q and "前五" in q and "对比" in q):
        gap_line = (
            "- [门店品系与全所TOP品系缺口对比口径]：请用 FULL OUTER JOIN（或 UNION）同时包含"
            "「该门店全窗全部已进货系列（从 metric_store_series WHERE store_no = '...' 读取 atlas_l3, atlas_l4, days_since, last_order_date, is_stalled）」与"
            "「全所 TOP-N 畅销系列（从 metric_atlas_l4_asof 过滤 TRIM(atlas_l3) <> '未匹配图谱' AND TRIM(atlas_l4) <> '未匹配图谱' ORDER BY amount_win DESC LIMIT N）」，"
            "按 (atlas_l3, atlas_l4) 双键对齐输出统一对比表（含 gap_status 如「TOP5未进货缺口 / TOP5已进货 / 非TOP5已进货」），"
            "严禁仅从 top5_l4 LEFT JOIN 导致该店已进货但非全所 TOP-N 的系列被漏掉；"
            "展示时建议将全所 TOP-N 销额格式化为带单位文本（如 ROUND(top5_l4.amount_win, 2) || '元'）以避免把不同系列的全所大盘销额误加总。"
        )
        if gap_line not in feedback:
            added.append(gap_line)

    # 2) 周边同渠道活跃店的主销品系 + 拜访记录 UNION ALL 组合
    if "同渠道" in q or "周边" in q:
        stores = (copied.get("entities") or {}).get("stores") or []
        reps = (copied.get("entities") or {}).get("reps") or []
        emp_no = ""
        for r_ent in reps:
            if isinstance(r_ent, dict) and r_ent.get("employee_no"):
                emp_no = str(r_ent["employee_no"])
                break
        for s_ent in stores:
            if not isinstance(s_ent, dict):
                continue
            sname = str(s_ent.get("name") or "")
            sno = str(s_ent.get("anchor_store_id") or s_ent.get("store_id") or "")
            ch_l2 = str(s_ent.get("channel_l2") or "")
            if sname and sno:
                sc_raw = _same_channel_series_hint(
                    sname,
                    sno,
                    ch_l2,
                    emp_no=emp_no,
                    include_visits=("拜访" in q),
                )
                sc_line = f"- [风险提醒]：{sc_raw}。"
                if sc_raw not in feedback:
                    added.append(sc_line)
                risks = list(copied.get("risks") or [])
                if sc_raw not in risks:
                    risks.append(sc_raw)
                    copied["risks"] = risks
                break

    # 3) 未入库图像/陈列照片/排面数字段降级守卫
    for unmat in detect_partial_unmaterialized_hint(q):
        unmat_line = f"- {unmat}。"
        if unmat_line not in feedback:
            added.append(unmat_line)
        risks = list(copied.get("risks") or [])
        if unmat not in risks:
            risks.append(unmat)
            copied["risks"] = risks

    # 4) 人×货跨维自定义天窗：单维日面板 metric_rep_day / metric_atlas_*_day 不含交叉维，须下钻 sales_order JOIN product
    if (
        (copied.get("dims") or {}).get("has_person")
        and (copied.get("grain") or {}).get("column")
        and "metric_*_day" in feedback
    ):
        cross_day_line = (
            "- [人×货跨维天窗下钻口径]：metric_rep_day 无品项列、metric_atlas_*_day 无业代列；"
            "同时限定业代与品项/系列且为自定义天数窗口时，无对应多维日面板，须查 sales_order JOIN product（CROSS JOIN slice_meta 按 order_at 过滤）。"
        )
        if cross_day_line not in feedback:
            added.append(cross_day_line)

    if not added:
        return copied
    joined = "\n".join(added)
    copied["feedback"] = f"{feedback}\n{joined}" if feedback else joined
    llm = dict(copied.get("llm") or {})
    llm["feedback"] = copied["feedback"]
    if "risks" in copied and isinstance(llm.get("risks"), list):
        llm["risks"] = list(copied["risks"])
    copied["llm"] = llm
    return copied


def preprocess_with_followup_context(
    question: str,
    *,
    prior_sql_basis: str | None = None,
    con: Any = None,
    assistant_tail: str = "",
    entry: str = "",
    preprocess_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """通用多轮意图预处理入口：原句预处理 → 按需指代补齐 → 双支柱口径拦截 → 战情室路由装饰。

    执行顺序：
    1. 先对用户当前原句 `question` 跑一遍 `preprocess_fn`；
    2. 若原句未锁具体实体且属于指代/确认追问（`is_followup_reference_turn == True`），
       且 `assistant_tail` 非空，则将 `f"{assistant_tail}\\n{question}"` 送入 `preprocess_fn`
       重跑以提取上一轮尾句中的指标与实体，并在 `feedback` 中显式注明已结合上一轮尾句补齐；
    3. 对有效文本 `effective_q` 执行通用的 `append_pillar_and_lost_hints`（商超/陈列店/失客口径）；
    4. 若 `entry == "morning_board_ask"`，再执行战情室专属的 `apply_board_route`。
    """
    if preprocess_fn is None:
        from app.services.orm_intent.preprocess import intent_preprocess as preprocess_fn

    q = (question or "").strip()
    out = preprocess_fn(q, prior_sql_basis=prior_sql_basis, con=con)
    if not out.get("ok"):
        return out

    tail = (assistant_tail or "").strip()
    effective_q = q
    if tail and is_followup_reference_turn(q, out):
        combined_q = f"{tail}\n{q}"
        effective_q = combined_q
        combined_out = preprocess_fn(combined_q, prior_sql_basis=prior_sql_basis, con=con)
        if combined_out.get("ok") and combined_out.get("rule_id") != "MART_grain_block":
            out = dict(combined_out)
            out["text"] = q
        note = f"- [多轮指代补齐]：已结合上一轮助手尾句「{tail}」补齐本轮指代上下文。"
        fb = str(out.get("feedback") or "")
        if note not in fb:
            out["feedback"] = f"{fb}\n{note}" if fb else note
            llm = dict(out.get("llm") or {})
            llm["feedback"] = out["feedback"]
            out["llm"] = llm

    out = append_pillar_and_lost_hints(out, effective_q)
    out = apply_board_route(out, effective_q, entry)
    return out


# ---------------------------------------------------------------------------
# 2. 战情室看板专属路由装饰器（仅 entry == "morning_board_ask" 生效）
# ---------------------------------------------------------------------------
#
# 设计原则（非常重要）：
# 强推 `next_tool = "get_morning_board_skeleton_tool"` 的词表 `_HINTS` 必须严格收敛到
# **战情室看板专属的精准板块名或专有复合概念**，严禁放入泛化同义词或普通 SQL 高频词！
#
# 为什么要严格剔除泛词？
# - 诸如「失客」「沉睡」「铺市率」「动销率」「堆头」「前五」「昨日拜访」「昨日开单」「短板」
#   「选线」「权重」「跑线间隔」「缩量」「薄铺」等词，在绝大多数所长问数中都是要查底层
#   DuckDB 表（`metric_store_asof`、`metric_l4_shelf`、`route_candidate`、`metric_rep_asof`）
#   的常规分析问题（如“查看方谊名下未拜访沉睡门店的数量与路线分布”、“高筋粉铺市率为什么是0”、
#   “候选路线表里共有多少条路线”）。
# - 如果因为问句里带了一个泛词「沉睡」或「铺市率」就强推 `get_morning_board_skeleton_tool`，
#   会把需要查 DuckDB 全量数据的查询误导去读看板局部快照（例如把主推线单条路线的 19 家沉睡
#   当成名下全部 54 家）。
_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("directives", ("督战", "三件事", "所长批示")),
    ("routes", ("特陈/窄单", "特陈窄单", "主推路线", "主推线")),
    ("reps", ("方向建议", "三乘数", "动作包", "派工卡", "今日派工", "今日卡片")),
    ("charts", ("系列前五", "前五系列", "铺市与动销")),
    ("firm_progress", ("时间进度", "本月目标", "月目标")),
    ("store_ops", ("门店运营", "门店运营概览")),
    ("case_lifecycle", ("案卷", "督办案卷", "未核销", "复发案卷", "案卷流转")),
    ("header", ("战情室", "早会看板")),
)


def match_board_section(question: str) -> str:
    """精准命中战情室看板专属板块词时返回「板块（词）」；未命中返回空串。"""
    text = question or ""
    for section, phrases in _HINTS:
        for phrase in phrases:
            if phrase in text:
                return f"{section}（{phrase}）"
    return ""


def _is_detail_or_subdrill_query(question: str) -> bool:
    """判断问句是否在追问逐店明细或业代名下全量路线/沉睡分布（而非仅看看板板块汇总或单条主推线）。

    说明：
    - 即使问句同时带了看板词（如“门店运营里那4家商超失客店是哪几家”），只要带有 `_DETAIL_ASK_CUES`
      （如「哪几家 / 明细 / 名下 / 路线分布 / 未拜访」）且未特指「主推线 / 主推路线 / 督战」，
      就不应强推看板骨架工具充当全量答案，而应提示直接查 DuckDB `metric_store_asof`。
    - 若问句查询「全所…排名/明细/清单」且仅顺带询问「今日主推线归属」，看板 routes 仅含单条主推线 19 家，
      同样应走 DuckDB 全量查询。
    """
    text = question or ""
    if "主推线归属" in text or (
        "全所" in text and any(k in text for k in ("排名", "排行", "明细", "清单"))
    ):
        return True
    if any(r in text for r in ("主推线", "主推路线", "督战", "三件事", "所长批示")):
        return False
    return any(cue in text for cue in _DETAIL_ASK_CUES)


def append_morning_board_route(out: dict, question: str) -> dict:
    """复制预处理结果。精准命中战情室看板专属概念时追加取数提示，不改 intent_clear。"""
    copied = append_pillar_and_lost_hints(dict(out or {}), question)
    if not copied.get("ok"):
        return copied
    hint = match_board_section(question)
    if _is_detail_or_subdrill_query(question):
        line = (
            "- [战情室看板路由]："
            "注意看板 store_ops 仅含全所汇总家数，routes 仅含今日单条主推线；"
            "本轮追问具体门店明细或业代名下全量路线分布，请直接按上方口径查询 DuckDB metric_store_asof（勿用看板单条主推线代替名下全量）。"
        )
        feedback = str(copied.get("feedback") or "")
        if line not in feedback:
            copied["feedback"] = f"{feedback}\n{line}" if feedback else line
        llm = dict(copied.get("llm") or {})
        llm["feedback"] = copied["feedback"]
        copied["llm"] = llm
        return copied
    if not hint:
        return copied

    line = (
        "- [战情室看板路由]："
        f"命中 {hint}。先调 get_morning_board_skeleton_tool，"
        "再调 get_morning_board_tool(section=..., rep_names=...)。数字以工具返回为准。"
    )
    feedback = str(copied.get("feedback") or "")
    if line not in feedback:
        copied["feedback"] = f"{feedback}\n{line}" if feedback else line
    llm = dict(copied.get("llm") or {})
    llm["feedback"] = copied["feedback"]
    copied["llm"] = llm
    if not copied.get("next_tool"):
        copied["next_tool"] = "get_morning_board_skeleton_tool"
        llm["next_tool"] = copied["next_tool"]
    return copied


def apply_board_route(out: dict, question: str, entry: str) -> dict:
    """只有战情室问数会话才套装饰器。其他会话返回原对象。"""
    if entry != "morning_board_ask":
        return out
    return append_morning_board_route(out, question)


def obs_path_for_board_day(obs_path: str, office_name: str, as_of: str) -> str:
    """最新切片是另一天时，仍到同一目录找这一天的文件。"""
    stamp = (as_of or "").replace("-", "")
    office = (office_name or "").strip()
    folder = (obs_path or "").rsplit("/", 1)[0]
    if len(stamp) != 8 or not stamp.isdigit() or not office or not folder:
        return ""
    return f"{folder}/{office}_{stamp}.duckdb"


def dataset_matches_as_of(dataset_url: str, as_of: str) -> bool:
    """打开切片，确认 morning_board_mart 的锚点就是这场早会。"""
    path = _local_duckdb(dataset_url)
    if path is None:
        return False
    try:
        from app.services.linear_analysis.duckdb_session_cache import slice_connection

        with slice_connection(path) as con:
            row = con.execute(
                "SELECT skeleton_json FROM morning_board_mart LIMIT 1"
            ).fetchone()
    except Exception:
        return False
    if not row or not row[0]:
        return False
    raw = row[0]
    try:
        board = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return False
    header = board.get("header") if isinstance(board, dict) else None
    anchor = str((header or {}).get("as_of") or "")[:10]
    return anchor == as_of


def _local_duckdb(dataset_url: str):
    from pathlib import Path
    from urllib.parse import unquote, urlparse

    url = (dataset_url or "").strip()
    if not url:
        return None
    if url.startswith("file://"):
        return Path(unquote(urlparse(url).path))
    if url.startswith(("http://", "https://", "s3://")):
        return None
    return Path(url)


def board_ask_fields(payload: dict | None) -> dict[str, str]:
    """从 workflow input_payload 读问数身份。普通会话四字段皆空。"""
    raw = payload if isinstance(payload, dict) else {}
    entry = str(raw.get("entry") or "").strip()
    if entry != "morning_board_ask":
        return {"entry": "", "office_name": "", "as_of": "", "product_line": ""}
    return {
        "entry": entry,
        "office_name": str(raw.get("office_name") or "").strip(),
        "as_of": str(raw.get("as_of") or "")[:10],
        "product_line": str(raw.get("product_line") or "").strip(),
    }


def with_board_facts(
    question: str,
    outputs: list[str] | None,
    *,
    has_duckdb_rows: bool = False,
) -> str:
    """把本轮看板取数原文接到简报问题上。没有取数就原样返回。

    关键防污染说明（workflow aef09f93 复盘教训）：
    - 当模型在同一轮里先试探调用了 `get_morning_board_tool(section="routes")`（返回今日单条主推线
      `store_cnt: 19, dormant.count: 19`），随后发现看板只有单条主推线、又下钻调用 `query_duckdb_tool`
      查出名下全部 3 条路线 `[19, 18, 17]`（共 54 家）并调用 `generate_brief_tool` 时，
      `has_duckdb_rows` 为 True。
    - 若此时仍把看板 JSON 标为无条件权威事实塞进 `question`，简报模型会看到看板里的 `19`，
      从而把单条主推线的 `19` 误当成 3 条路线的总数（写出“总数为19家：19家、18家、17家”）。
    - 因此当 `has_duckdb_rows=True` 时，必须显式注明：本轮已执行 DuckDB 查询，简报结论的各项数字
      与总数必须严格以【窄结果表】及【程序预计算汇总】为准，下附看板数据（如 `routes` 仅代表今日单条主推线）
      仅作背景参考，严禁将看板局部数字当作 DuckDB 全量查询的总数。
    """
    blob = "\n".join(piece for piece in (outputs or []) if piece)
    if not blob:
        return question
    if has_duckdb_rows:
        return (
            f"{question}\n\n"
            "【重要口径边界：本轮已执行 DuckDB 下钻查询】\n"
            "请严格以下方【窄结果表】及【程序预计算汇总】中的数字回答本轮总数与分项分布；"
            "下附战情室看板 JSON（如 routes 仅代表今日单条主推线）仅作背景参考，"
            "切勿将看板单条主推线数字当作 DuckDB 全量查询的总数。\n"
            f"【本轮曾调取的战情室看板局部数据（仅作背景参考）】\n{blob}"
        )
    return f"{question}\n\n【本轮已调取的战情室看板精确数据与口径】\n{blob}"


def load_board_section(
    *,
    office_name: str,
    as_of: str,
    product_line: str,
    duckdb_path: str | None,
    section: str,
    rep_names: list[str] | None,
    loader: Callable[..., dict[str, Any]] | None = None,
) -> str:
    """调 get_morning_board（或测试替身），再按板块投影。"""
    if not office_name or not as_of:
        return json.dumps({"ok": False, "error": "缺少营业所或切片日"}, ensure_ascii=False)
    if loader is None:
        return json.dumps({"ok": False, "error": "独立问数仓需传入 loader 或看板 JSON fixture"}, ensure_ascii=False)
    try:
        packed = loader(
            office_name,
            as_of,
            product_line or "面品",
            duckdb_path=duckdb_path,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)[:300]}, ensure_ascii=False)
    board = packed.get("board") if isinstance(packed, dict) else None
    if not isinstance(board, dict):
        board = packed if isinstance(packed, dict) else {}
    store_names = _store_names(board, duckdb_path)
    projected = project_morning_board(
        board,
        section=section or "all",
        rep_names=rep_names,
        store_names=store_names,
    )
    return json.dumps(projected, ensure_ascii=False, default=str)


def _store_names(board: dict[str, Any], duckdb_path: str | None) -> dict[str, str]:
    found: dict[str, str] = {}
    peek = board.get("drill_peek") if isinstance(board.get("drill_peek"), dict) else {}
    raw = peek.get("store_names") if isinstance(peek, dict) else None
    if isinstance(raw, dict):
        found.update({str(k): str(v) for k, v in raw.items() if v})
    nos = _route_store_nos(board.get("routes"))
    missing = [no for no in nos if no not in found]
    if duckdb_path and missing:
        found.update(_lookup_store_names(duckdb_path, missing))
    return found


def _route_store_nos(routes: Any) -> list[str]:
    nos: list[str] = []
    for route in routes or []:
        if not isinstance(route, dict):
            continue
        for key in ("lost_store_nos", "dormant_store_nos", "thin_store_nos", "promo_store_nos"):
            nos.extend(str(no) for no in (route.get(key) or []))
    return nos


def _lookup_store_names(duckdb_path: str, store_nos: list[str]) -> dict[str, str]:
    try:
        from app.services.linear_analysis.duckdb_session_cache import slice_connection

        with slice_connection(duckdb_path) as con:
            marks = ",".join("?" for _ in store_nos)
            rows = con.execute(
                f"SELECT DISTINCT store_no, store_name FROM metric_store_asof "
                f"WHERE store_no IN ({marks})",
                store_nos,
            ).fetchall()
    except Exception:
        return {}
    return {str(no): str(name or "") for no, name in rows if name}
