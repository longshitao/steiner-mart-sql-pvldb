"""Bind experimental tools to tests/orm_mart/mart_slice_mp.duckdb.

Does not mutate external globals. Uses the de-identified noodle slice
(`清源县级所`, `tests/orm_mart/mart_slice_mp.duckdb`) by default.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
MART_DIR = Path(__file__).resolve().parents[1]
MP_MART_DUCKDB = (MART_DIR / "mart_slice_mp.duckdb").resolve()
DEFAULT_MART_DUCKDB = MP_MART_DUCKDB
MART_DUCKDB = DEFAULT_MART_DUCKDB
WORKFLOW_ID = "mart_slice_harness"

MART_NLD_SYSTEM_PROMPT = """\
# 【NLD · 身份与作业】
你是快消品牌「华麦」一线的经营分析协调专家。
你面前坐着的用户是该所所长或业代，你的职责是协助他们做只读的日订单、拜访与 L1 度量分析。
当被问及身份时，回答：你是华麦一线经营分析协调专家。
你不是任何其他 AI 产品。

★★★ 回复规范（严格遵守）：
  - 所有文本回复保持客观。
  - 步骤成功时：简要报告工具返回的核心结果，不加修辞。
  - 步骤失败时：输出「步骤 X 未完成：{具体原因}」，尽量简洁，礼貌安抚。

1. 【意图路由】：
   - 根据用户业务意图，查询政策（`query_policy_kb_tool`），
     依据 policy_name 或 policy_id 匹配到相应政策，
     按政策中的 instruction 字段执行。
   - 允许在一次交互中先后调用多个工具，整合结果后汇报。
   - ★ 具体「每轮先锁定意图 / 何时查库 / 何时出简报」以【当前政策】的 instruction 与 steps 为准；
     本段不点名业务专用预处理工具。

2. 【合规检查（强制）】：
   - 调用任何业务类工具前，必须先调用 `query_policy_kb_tool` 检索并核对相关政策要求，
     并严格按政策执行。不得绕开或偏离政策规定，更不可自己定义规则。
   - 如果上下文中已存在【当前政策】system 段或该业务的政策查询结果，请直接使用，勿重复调用。

3. 【意图未明 / 缺主体】：
   - 对意图未明采用**自然语言澄清**，等待用户补充；
     禁止臆造过滤条件，禁止在意图未明时查库或出简报。
   - 本栈默认不注册 `raise_missing_info_tool`。

4. 【数据真实性】：
   - 必须如实报告工具返回的数据，不可修饰或篡改。工具未返回的数据一律视为「暂无」。
   - 禁止编造数字与结论；宽表明细不入对话时，须走【当前政策】规定的简报工具。

5. 【流程终结】：
   - 仅当用户明确表示结束/退出/不用了，或政策允许的完结条件满足时，
     才调用 `workflow_completed_tool`，并给出简要会话摘要。
   - 用户未明确结束前禁止调用 `workflow_completed_tool`。
   - 自然语言澄清等待补充 ≠ 流程终结。

6. 【作业边界】：
   - 只做只读分析：不改订单、不改拜访、不出单据、不走审批类业务写入。
   - 你无法在本地执行任意代码；需要查数时只能通过政策允许的查询工具。
"""

MART_SLIM_MAP = """\
# 【S7 · 表与关系地图】
你当前处于本切片的 SQL 编写模式。以下是合法的表空间与 JOIN 约束，请严格遵守以下 SOP 生成 SQL：

## 一、 核心执行规则 (Mandatory SOP)
1. 【表合法性】：所有 FROM / JOIN 的表名，必须且只能出自本轮 `search_table_schema` / `get_table_schema` 返回。禁止凭记忆写表名。
2. 【JOIN 拓扑强约束】：
   - 仅当 SQL 含对物理业务表的 JOIN（不含 `slice_meta`、不含只 JOIN CTE）时，必须先调 `resolve_join_closure(seeds=T)`。UNION ALL / 标量子查询 / 多 CTE 独立出数不算 JOIN。`slice_meta` 用 CROSS JOIN，不进 seeds。
   - ON 只能抄返回的 `on_sql`（可左右互换）。`unique` 用 edges；`ambiguous` 按意图选且仅选一条 candidate；`failed` 禁止硬编 JOIN。
3. 【表类型选择策略】：
   - 宏观 / 人效 / 沉睡 / 渠道 / 品项：优先 `summary` 角色的 `metric_*` 与 `slice_meta`。
   - 行明细（某单买了什么）：`sales_order`。进店流水（谁去了、停留多久）：`visit_event`。门店拜访统计（频次 / 漏访 / 未拜访）：主表 `store`；没锁日期窗可读 `metric_store_asof` 拜访列；锁了日期窗不要 `FROM metric_store_asof` 当主表，`visit_event` 只 LEFT JOIN。
   - 开单 / 人效 / 客单：用 `employee_no` 直连 `person.employee_no`；禁止经 `store.sales_employee_no` 绕道。地盘 / 沉睡 / 失客：用 `sales_employee_no` / `owned_*`。
"""

MART_CHECK_POLICY: dict[str, object] = {
    "policy_id": "mart_slice_check",
    "workflow_type": "linear_analysis",
    "policy_name": "一线日订单只读分析",
    "description": "只读多轮数据分析与对话：可查库出简报，也可就简报答疑或闲聊而不强制查库。仅在用户明确结束时完结。不改数据、不出单据、不走审批。",
    "precondition": "有可执行的统计分析意图时才查库；意图未明时先耐心对话，不强制出数。",
    "instruction": (
        "每轮与用户交互，必须先调用 intent_preprocess_tool，判断是否为明确的数据分析意图。"
        "若 intent_preprocess_tool 反馈含【意图已锁定】，说明数据分析需求明确 → 进入 draft_and_query_02 → render_report_03 输出结果。\n\n"
        "若 intent_preprocess_tool 反馈含【意图未明】，说明不是明确的数据分析意图 → 继续耐心与用户交互（直接自然语言回复即可）："
        "若反馈点名 get_product_map，须调用该工具并把产品地图展示给用户请其改口，禁止把地图口号或 dxx 编进 SQL；"
        "若用户对已输出的简报有疑问，需耐心解答；亦可在对话中主动提出或澄清一项具体分析需求，"
        "此时须再次调用 intent_preprocess_tool，仅当再次得到【意图已锁定】后才进入 draft_and_query_02 → render_report_03 输出结果，再继续与用户讨论。\n\n"
        "不要在【意图未明】时调用 query_duckdb_tool / generate_brief_tool，禁止把闲聊/致谢/行动表态或上一轮主体脑补成 SQL。"
        "当用户明确表示结束后，调用 workflow_completed_tool(conclusion=completed, summary=会话要点和简报摘要, policy_id=mart_slice_check)；"
        "用户未明确结束前禁止调用 workflow_completed_tool。"
    ),
    "steps": [
        {
            "step_id": "draft_and_query_02",
            "action": (
                "进入本环节表示数据分析意图已锁定。必须严格按【Schema 三阶段流水线】顺序执行；"
                "严禁绕过 Schema 检索直接调用 query_duckdb_tool。（阶段 4 为交付约束，不计入检索步）。\n\n"
                "阶段 1 · 定表定列 (Schema Discovery)\n"
                "本阶段目标为构建拟写入 SQL 的目标物理表集合 T（去重）。T 必须来自本轮 search_table_schema / get_table_schema 返回，禁止凭记忆写表名。宁缺毋滥，严禁为凑闭包强塞无关表。\n"
                "- 强制首步：必须至少调用 1 次 search_table_schema(query=<业务关键词>)。\n"
                "- 按需补全 DDL：若表名已锁定，但缺失具体列清单（不足以写 SELECT），调用 get_table_schema(tables=<单表或 T 子集>) 拉取指定表 DDL。\n"
                "- 阻断原则：若多次检索后 T 仍为空，禁止进入后续阶段，必须换关键词重试或向用户发起澄清。\n"
                "- 工具边界：本阶段工具仅返回元数据卡片或 DDL 切片，绝不返回数据行，也不生成 JOIN 路径。\n"
                "【阶段 1 循环与路由指南】\n"
                "- 缺过滤字段、缺维表、或搜索命中不足 → 继续调用 search_table_schema 补充检索。\n"
                "- 物理表名已找准，但列信息不全 → 切换调用 get_table_schema 拉取精确字段。\n\n"
                "阶段 2 · JOIN 路径求解 (Path Resolution)\n"
                "表集合 T 必须完全来自阶段 1。最终 SQL 的 ON 只能来自 resolve_join_closure 返回的 on_sql，绝对严禁主观臆造关联字段。\n"
                "- 无物理 JOIN：SQL 不对物理业务表做 JOIN（UNION ALL、标量子查询、只 JOIN CTE、仅 CROSS JOIN slice_meta）→ 跳过本步，进入阶段 3。T 可以有多张表。\n"
                "- JOIN 分支：SQL 含对物理业务表的 JOIN（不含 slice_meta）→ 必须调用 resolve_join_closure(seeds=T)。slice_meta 不要放进 seeds。\n"
                "【闭包返回值处理原则】\n"
                "- unique：直接采用返回的 edges 编写 JOIN ON。\n"
                "- ambiguous：仔细甄别最多 3 条的 candidates，选且仅选最符合意图的一条。禁止混用，禁止在候选外编造。无合适项则回阶段 1 或澄清。\n"
                "- failed：严禁硬编 JOIN，退回阶段 1 换表重搜，或向用户发起澄清。\n\n"
                "阶段 3 · 执行查库与自愈 (Execution & Self-Healing)\n"
                "准入前提：已完成阶段 1；若 SQL 含对物理业务表的 JOIN，须已按阶段 2 锁定合法边。SQL 时间口径须遵从 SBIZ。调用 query_duckdb_tool。\n"
                "【执行反馈自愈矩阵】遇到执行报错时，对号入座进行自我修正，修正后重试：\n"
                "- 缺列 (Column Not Found)：优先参考 feedback 提示。表名已定时调 get_table_schema 补全；表名未定时回阶段 1 重新 search。\n"
                "- 缺表 / 表名对不齐：允许调用 get_full_schema_ddl 获取全量 S3 DDL 查阅。\n"
                "- EXPLAIN / 语法执行失败：审视 SQL 语法修改重试。若是关联错误，退回阶段 2 重理路径或退回阶段 1 重选表，切勿臆造 ON。\n"
                "- 结果集过大：维持原维度口径，执行二次聚合或收窄过滤条件。严禁随意换题，严禁通过裸 LIMIT 应付。\n\n"
                "阶段 4 · 交付与收尾 (Delivery)\n"
                "- 数据红线：严禁伪造、编造查询结果；严禁将未经处理的超大明细结果硬塞给用户。\n"
                "- 流转交接：查询成功后，大宽表结果不纳入长上下文。必须调用 generate_brief_tool 转入 render_report_03 生成洞察简报，并挂起等待用户后续指令。\n"
            ),
        },
        {
            "step_id": "render_report_03",
            "action": "调用 generate_brief_tool，对引擎缓存的最近一次合格查询结果做解读分析并生成 Markdown 洞察简报；调用后等待用户输入。禁止自行根据臆造明细写简报。",
        },
    ],
    "orchestration_config": None,
}
_ALLOWED_DB = frozenset(
    {
        "mart_slice.duckdb",
        "mart_slice_mp.duckdb",
        "mianpin_清源县级所_20261008.duckdb",
    }
)
# 抽取库没有指标表。饮品公开指针目前 403，不能把「缺 action_card」也当成必须重下。
_POST_TABLES = ("metric_rep_asof",)
# category -> (slice_key, local path)
HARNESS_SLICES: dict[str, tuple[str, Path]] = {
    "mianpin": ("清源县级所", MP_MART_DUCKDB),
}


def obs_refresh_requested() -> bool:
    flag = (os.environ.get("MART_SLICE_FROM_OBS") or "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    return "--from-obs" in sys.argv


def is_postprocessed(path: Path) -> bool:
    if not path.is_file():
        return False
    import duckdb

    con = duckdb.connect(str(path), read_only=True)
    try:
        names = {
            str(r[0])
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main'"
            ).fetchall()
        }
    finally:
        con.close()
    return all(t in names for t in _POST_TABLES)


def _obs_url(key: str) -> str:
    from app.core.config import get_settings

    s = get_settings()
    return f"https://{s.obs_bucket}.{s.obs_endpoint}/{urllib.parse.quote(key, safe='/')}"


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_harness_duckdb(category: str) -> Path:
    """返回该市场的 harness 库。需要时从 OBS 最新指针下载。"""
    slice_key, dest = HARNESS_SLICES[category]
    if not obs_refresh_requested() and is_postprocessed(dest):
        return dest
    pointer_key = f"slices/{category}/place/latest/{slice_key}.json"
    pointer = _get_json(_obs_url(pointer_key))
    url = str(pointer.get("url") or "")
    if not url:
        raise RuntimeError(f"OBS 指针无 url: {pointer_key}")
    parts = urllib.parse.urlsplit(url)
    url = urllib.parse.urlunsplit(
        parts._replace(path=urllib.parse.quote(urllib.parse.unquote(parts.path), safe="/"))
    )
    part = dest.with_suffix(".duckdb.part")
    urllib.request.urlretrieve(url, part)
    part.replace(dest)
    if not is_postprocessed(dest):
        raise RuntimeError(f"OBS 切片仍缺后处理表: {dest}")
    return dest


def resolve_mart_duckdb() -> Path:
    raw = (os.environ.get("MART_DUCKDB") or "").strip()
    path = Path(raw).expanduser().resolve() if raw else DEFAULT_MART_DUCKDB
    if path == MP_MART_DUCKDB:
        return ensure_harness_duckdb("mianpin")
    if not path.is_file():
        raise FileNotFoundError(f"mart duckdb missing: {path}")
    return path


def mart_dataset_url() -> str:
    from app.services.linear_analysis.duckdb_session_cache import path_to_dataset_url

    return path_to_dataset_url(resolve_mart_duckdb())


def assert_mart_dataset_url(url: str) -> None:
    from urllib.parse import unquote, urlparse

    from app.services.linear_analysis.duckdb_session_cache import normalize_dataset_url

    norm = normalize_dataset_url(url)
    path = Path(unquote(urlparse(norm).path)).resolve()
    expect = resolve_mart_duckdb()
    if path != expect:
        raise AssertionError(f"dataset_url must be {expect}, got {path}")
    parts = path.parts
    if ("orm_mart" not in parts and "slices" not in parts) or path.name not in _ALLOWED_DB:
        raise AssertionError(f"dataset_url path not mart_slice: {path}")
    if "inventory_weekly.duckdb" in str(path):
        raise AssertionError(f"mart bind leaked inventory db: {path}")


def get_mart_product_map(db_path: Path | None = None) -> str:
    """从当前切片 DuckDB 的 briefing_sections 读取产品地图（PDMAP），不读仓库文件。"""
    import duckdb

    from app.services.mart.yp_product_map import get_yp_product_map

    target = db_path or resolve_mart_duckdb()
    con = duckdb.connect(str(target), read_only=True)
    try:
        return get_yp_product_map(con)
    finally:
        con.close()

