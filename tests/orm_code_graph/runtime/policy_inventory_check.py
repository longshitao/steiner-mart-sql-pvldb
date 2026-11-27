"""orm 实验用 inventory_check policy。

实验栈自包含加载；instruction 编排与 inventory 对齐，
``draft_and_query_02`` 已按 Schema 三阶段流水线定稿（AO-ORM-P2），
与 ``tests/inventory/policy.py`` 可不同步。
"""

from __future__ import annotations

from typing import Any

_DRAFT_AND_QUERY_02_ACTION = """\
进入本环节表示数据分析意图已锁定。必须严格按【Schema 三阶段流水线】顺序执行；\
严禁绕过 Schema 检索直接调用 query_duckdb_tool。（阶段 4 为交付约束，不计入检索步）。

阶段 1 · 定表定列 (Schema Discovery)
本阶段目标为构建拟写入 SQL 的目标物理表集合 T（去重）。T 中所有表必须存在于 system【表目录】内。\
宁缺毋滥，严禁为凑闭包强塞无关表。
- 强制首步：必须至少调用 1 次 search_table_schema(query=<业务关键词>)。
- 按需补全 DDL：若表名已锁定，但缺失具体列清单（不足以写 SELECT），\
调用 get_table_schema(tables=<单表或 T 子集>) 拉取指定表 DDL。
- 阻断原则：若多次检索后 T 仍为空，禁止进入后续阶段，必须换关键词重试或向用户发起澄清。
- 工具边界：本阶段工具仅返回元数据卡片或 DDL 切片，绝不返回数据行，也不生成 JOIN 路径。
【阶段 1 循环与路由指南】
- 缺过滤字段、缺维表、或搜索命中不足 → 继续调用 search_table_schema 补充检索。
- 物理表名已找准，但列信息不全 → 切换调用 get_table_schema 拉取精确字段。

阶段 2 · JOIN 路径求解 (Path Resolution)
表集合 T 必须完全来自阶段 1。最终 SQL 的 ON 必须存在于【关系地图】或闭包合法边内，\
绝对严禁主观臆造关联字段。
- 单表分支：若 T 仅 1 张表，直接跳过本步，进入阶段 3。
- 多表分支：若 T 含 2 张及以上表，优先使用 system【关系地图】确定 JOIN 表序与 ON 条件。\
若根据地图已能写出合法关联，可直接进入阶段 3（可不调用 resolve_join_closure）。
- 疑难求助闭包：仅当缺桥接表、多路径拿不准或地图看不清时，调用 resolve_join_closure(seeds=T)。
【闭包返回值处理原则】
- unique：直接采用返回的 edges 编写 JOIN ON。
- ambiguous：仔细甄别最多 3 条的 candidates，选且仅选最符合意图的一条。\
禁止混用，禁止在候选外编造。无合适项则回阶段 1 或澄清。
- failed：严禁硬编 JOIN，退回阶段 1 换表重搜，或向用户发起澄清。

阶段 3 · 执行查库与自愈 (Execution & Self-Healing)
准入前提：已完成阶段 1，多表已按阶段 2 锁定合法 JOIN 边。SQL 时间口径须遵从 SBIZ。\
方可调用 query_duckdb_tool。
【执行反馈自愈矩阵】遇到执行报错时，对号入座进行自我修正，修正后重试：
- 缺列 (Column Not Found)：优先参考 feedback 提示。表名已定时调 get_table_schema 补全；\
表名未定时回阶段 1 重新 search。
- 缺表 / 表名对不齐：允许调用 get_full_schema_ddl 获取全量 S3 DDL 查阅。
- EXPLAIN / 语法执行失败：审视 SQL 语法修改重试。若是关联错误，退回阶段 2 重理路径或退回阶段 1 重选表，切勿臆造 ON。
- 结果集过大：维持原维度口径，执行二次聚合或收窄过滤条件。严禁随意换题，严禁通过裸 LIMIT 应付。

阶段 4 · 交付与收尾 (Delivery)
- 数据红线：严禁伪造、编造查询结果；严禁将未经处理的超大明细结果硬塞给用户。
- 流转交接：查询成功后，大宽表结果不纳入长上下文。必须调用 generate_brief_tool 转入 \
render_report_03 生成洞察简报，并挂起等待用户后续指令。
"""

INVENTORY_CHECK_POLICY: dict[str, Any] = {
    "policy_id": "inventory_check",
    "workflow_type": "linear_analysis",
    "policy_name": "库存多维分析",
    "description": (
        "只读多轮数据分析与对话：可查库出简报，也可就简报答疑或闲聊而不强制查库。"
        "仅在用户明确结束时完结。不改数据、不出单据、不走审批。"
    ),
    "precondition": "有可执行的统计分析意图时才查库；意图未明时先耐心对话，不强制出数。",
    "instruction": (
        "每轮与用户交互，必须先调用 intent_preprocess_tool，判断是否为明确的数据分析意图。"
        "若 intent_preprocess_tool 反馈含【意图已锁定】，说明数据分析需求明确 → 进入 draft_and_query_02 → "
        "render_report_03 输出结果。\n\n"
        "若 intent_preprocess_tool 反馈含【意图未明】，说明不是明确的数据分析意图 → 继续耐心与用户交互"
        "（直接自然语言回复即可）：若用户对已输出的简报有疑问，需耐心解答；"
        "亦可在对话中主动提出或澄清一项具体分析需求，此时须再次调用 intent_preprocess_tool，"
        "仅当再次得到【意图已锁定】后才进入 draft_and_query_02 → render_report_03 输出结果，"
        "再继续与用户讨论。\n\n"
        "禁止在【意图未明】时调用 query_duckdb_tool / generate_brief_tool，"
        "禁止把闲聊/致谢/行动表态或上一轮主体脑补成 SQL。"
        "当用户明确表示结束后，调用 workflow_completed_tool("
        "conclusion=completed, summary=会话要点和简报摘要, policy_id=inventory_check)；"
        "用户未明确结束前禁止调用 workflow_completed_tool。"
    ),
    "steps": [
        {
            "step_id": "draft_and_query_02",
            "action": _DRAFT_AND_QUERY_02_ACTION,
        },
        {
            "step_id": "render_report_03",
            "action": (
                "调用 generate_brief_tool，对引擎缓存的最近一次合格查询结果做解读分析"
                "并生成 Markdown 洞察简报；调用后等待用户输入。"
                "禁止自行根据臆造明细写简报。"
            ),
        },
    ],
    "orchestration_config": None,
}
