# Agent 设计：研究 5 个框架后的定稿

研究对象（均在 `/Users/a1/learn/repos/`，`--depth 1`）：
`deepagents`、`openai-agents-python`、`adk-python`、`mem0`、`langgraph`。

## 1. 五个框架的关键机制（读实现所得）

| 框架 | 循环控制 | 上下文压缩 | 记忆 | 自评/纠偏 | 证据 |
|---|---|---|---|---|---|
| **deepagents** | 无显式步数，靠中间件链 | **`trigger=("fraction", 0.85)`，`keep=("fraction", 0.10)`**：用到上下文 85% 就摘要压缩，保留最近 10% | `memory.py` 把记忆文件注入 system prompt | **`RubricMiddleware`**：模型想收尾时，由 grader 子代理按 rubric 评分，`needs_revision` 就把反馈塞回人类消息继续跑，直到 satisfied / failed / `max_iterations` | `middleware/summarization.py:34`、`middleware/rubric.py:1-13` |
| **openai-agents** | `DEFAULT_MAX_TURNS = 10` | 无内置压缩（靠 session 截断） | `Session` 协议：`get_items(limit)` / `add_items` / `pop_item` / `clear` | guardrails（输入/输出）拦截 | `run_config.py:45`、`memory/session.py:71-101` |
| **adk-python** | 由 Runner 驱动 | 无 | `memory_service`（sqlite / in-memory），`MemoryEntry` | **`PlanReActPlanner`**：先出计划再 ReAct，计划与行动分离 | `planners/plan_re_act_planner.py`、`memory/_sqlite_memory_service.py` |
| **mem0** | —（不是 agent） | — | `add(infer=True)` 用 LLM 抽事实入库；`search(top_k=20, threshold=0.1)` | — | `mem0/memory/main.py:770`、`:1397-1399` |
| **langgraph** | `recursion_limit`（可配，<1 报错）+ `step_timeout` | 无 | 由 checkpointer 管 | 由节点自行实现 | `pregel/main.py:2685`、`:734` |

共同点：
1. **步数/时间必须有硬上限**（agents 10 轮、langgraph recursion_limit、deepagents max_iterations）
2. **长任务必须压缩上下文**（deepagents 的 0.85/0.10 是最具体的一组参数）
3. **收尾前要自评**（rubric / guardrails / PlanReAct），而不是生成完直接发
4. **记忆与检索分离**（mem0 抽事实、adk 存 entry、agents 存 session items）

## 2. 我们的定稿：双层架构

```
L1/L2（单点、操作类）→  流水线（现状）      : 快、稳、便宜
L3/L4 + 含链接/含表格/多跳  →  Agent 循环
```

### 2.1 Agent 循环

```
计划（PlanReAct 式）：先写 1~3 个「要找的证据点」
循环（max_steps=8, timeout=150s）
  ├ 选工具 → 执行 → 观察
  ├ 观察压缩成「结论 + 来源 + 链接」写入证据台账
  ├ 连续 2 步无新增证据 → 判定「找不到更多」提前收口
  └ 上下文占用 > 85% → 摘要压缩，保留最近 10%（照 deepagents）
收尾前自评（Rubric 式）：
  逐条检查「子问题 ↔ 证据」是否配对
  ├ satisfied → 作答（只用台账证据）
  └ needs_revision → 反馈注入，最多再跑 2 轮
```

### 2.2 工具（7 个）

| 工具 | 状态 | 说明 |
|---|---|---|
| `search_notes` | 已有 | 混合检索（本地 embedding + BM25 + DBSF） |
| `open_section` | 已有 | 分页读整节 |
| `list_docs` | 已有 | 文档清单 |
| `follow_citation` | **新增** | 顺着 `<cite>` 找被引文档；语料外的抓一次 |
| `fetch_link` | **新增（已实现）** | 用户贴的 docx/wiki/base 链接 |
| `base_records` | **新增** | 读多维表格记录（190 条任务那种） |
| `search_conversations` | **新增** | 在历史对话里找（本会话先做） |

### 2.3 参数（我们 vs 参考）

| 项 | 参考 | 我们取值 | 理由 |
|---|---|---|---|
| 最大步数 | agents 10 / deepagents max_iterations | **8** | 你说可以慢，但 8 步足够覆盖 2–3 跳 |
| 单次超时 | langgraph `step_timeout` | **150s** | 含 LLM 与工具，留足 |
| 上下文压缩触发 | 0.85 占比 | **0.85** | 照抄；我们的上下文预算 32k 字 |
| 压缩后保留 | 0.10 占比 | **0.10** | 照抄 |
| 自评轮次 | rubric `max_iterations` | **2** | 再多收益低 |
| 记忆检索 | mem0 `top_k=20, threshold=0.1` | **top_k=5, 无阈值** | 我们的历史量小，宁多勿漏 |
| 工具重复调用 | agents 用 tool_call_id 去重 | **同名同参指纹去重** | 已实现 |

## 2.4 可行性验证（实测，不是估计）

我用隔离 venv 装 `openai-agents==0.27.0` 直接打我们的网关，**跑通了**：

| 试验 | 结果 |
|---|---|
| `OpenAIChatCompletionsModel` + 我们的 `base_url` | ✅ 可用 |
| `FunctionTool` 调我们自己的检索函数 | ✅ 触发工具调用并答对 |
| `SQLiteSession` 多轮记忆 | ✅ 第二问「那第二个数字是什么」正确回答了上一轮里的 11 |

**唯一坑**：SDK 默认给工具 schema 加 `"strict": true`，我们的网关会回 400
`upstream model rejected the request`。解决办法是构造工具时传 `strict_json_schema=False`
（结构化输出同理：`AgentOutputSchema(..., strict_json_schema=False)`）。

## 3. 结论修正：接得进来，用 openai-agents 当运行时

之前我说「框架接不进来」是错的。改为：

- **运行时**：`openai-agents`（轻、provider 无关、已实测）
- **不引入** deepagents/langchain：它们会拖进 langchain + langgraph，而我们只需要它的**机制**（rubric 自评、85%/10% 压缩、子代理），这部分自己写约 300 行更可控

## 3.1 抄机制不抄框架（原判断保留的部分）

理由：
- 我们的 LLM 走 OpenAI 兼容网关 + 本地 embedding，框架会带来额外依赖与调试成本
- 飞书侧的发送/卡片/事件已经自研，框架接不进来
- 需要抄的就是「循环 + 压缩 + 自评 + 台账」，约 400 行代码

## 4. 代码改动清单

```
agent/loop2.py         新增：带计划/台账/自评/压缩的循环（保留旧 loop 兜底）
agent/ledger.py        新增：证据台账（claim → sources → urls）
agent/rubric.py        新增：逐条自评（子问题 × 证据）
agent/compress.py      新增：85%/10% 摘要压缩
knowledge/citations.py 新增：follow_citation 工具实现
knowledge/convo.py     新增：历史对话索引与检索
answer/pipeline.py     路由：L3/L4/含链接 → agent2；失败回退流水线
```

## 5. 风险与回退

| 风险 | 对策 |
|---|---|
| 绕圈 | 步数上限 + 工具指纹去重 + 连续 2 步无新增即收口 |
| 上下文爆 | 85% 触发压缩，台账只存「结论+来源」，原文不进二轮 |
| 答歪 | 只允许用台账证据；无证据的点降级为「不确定」 |
| 变慢 | L1/L2 仍走流水线；agent 只在需要时启动 |
| 失败 | agent 异常自动回退旧流水线，保证有答案 |

## 6. 验收

1. 你那个例子：能从表格外的文档/对话找到「169 未导入 / 11 全缺」，并说明证据来源
2. 多跳题证据覆盖率 ≥ 80%
3. 单次 ≤ 8 步、≤150s，不绕圈
4. L1/L2 的 P50 不劣化（仍 ~5–7s）
5. 测试全绿（新增 ≥8）
