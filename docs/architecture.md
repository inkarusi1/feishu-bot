# 架构与决策记录

## 数据流

```
飞书消息
  → lark-oapi ws.Client（长连接；无 secret 时降级 lark-cli event consume）
  → Message（统一模型）
  → Router：去重 → 权限 → 限流 → 话题归属 → 命令/问答
  → AnswerPipeline
       ├ 敏感词拦截
       ├ 检索（jieba + bm25s，词覆盖率过滤）
       ├ 阈值判定（未命中 → 拒答 + 记 unresolved）
       ├ 上下文组装（chunk + 标题路径 + 链接，≤4000 字）
       ├ LLM（anthropic SDK → 模型网关；兜底 claude CLI）
       └ 追加来源（程序生成，非模型输出）
  → Sender（SDK / CLI）→ 回复 + 👍 reaction
  → SQLite（topics / memory / qa_log / feedback / unresolved）
```

离线：`make sync` → sso-login 注入用户令牌 → `lark-cli docs +fetch` → 脱敏 → 切块 → 入库 → 重启后加载索引。

## 关键决策

| 决策 | 选择 | 备选与否决理由 |
|---|---|---|
| 事件通道 | lark-oapi 官方 SDK 长连接 | 自写 WS：重复实现 ping/重连；lark-cli 事件流保留为无 secret 时的降级路径 |
| 文档抓取 | lark-cli `docs +fetch --doc-format markdown` | SDK `docx.raw_content` 只给纯文本，标题结构要自己重建；wiki 解包也要自己写 |
| 检索 | jieba + bm25s | 向量库（chroma/faiss）在 20 篇规模下收益低、还要 embedding 服务；接口留可替换 |
| 拒答策略 | 词覆盖率 + 分数双阈值 | 只用 BM25 绝对分时，无关问题也能拿 4~5 分（实测） |
| 生成 | anthropic SDK | `claude -p` 每次冷启动 ~7s；SDK 路径 P95 可到 2~4s |
| 存储 | SQLite | 单机服务，无需服务端数据库 |
| 守护 | launchd | 系统原生；无需额外 supervisor |

## 参考实现（学到的具体点）

- **FeishuCodexBridge**：话题 2 小时空闲切分、`/new` `/status` 命令集、群聊 @ 策略、launchd 目录布局、`state.sqlite` 命名
- **LangBot**：pipeline 分段、限流/敏感词/监控的产品化位置、`AGENTS.md` 作为 Agent 入口的约定
- **python-telegram-bot**：Handler 分组与优雅停机
- **openai-python**：指数退避 + 抖动 + 只在可重试错误上重试（`retry.py`）

## 难度分级（自适应作答）

| 级别 | 判定 | 上下文 | 步数 | 预算 | 长度 | 形态 |
|---|---|---|---|---|---|---|
| L1 单点 | 短问句/是什么/在哪 | 命中 1 节 | 1 | 15s | 200 | 一两句话 |
| L2 操作 | 哪几步/怎么配 | 整篇 | 2 | 30s | 560 | 结论+要点 |
| L3 分析 | 为什么/对比/差异 | 目录+3节 | 4 | 50s | 900 | 结论+依据+不确定 |
| L4 深度 | /deep、详细、整理 | map-reduce | 6 | 90s | 1800 | 分节 |

模型固定 `deepseek-v4.1-flash-mb`；靠级别调预算，不换模型。
参考：semantic-router（按意图分流）、Self-RAG（按需检索）、gpt-researcher（depth/breadth）。

## 长文档读取（解决「只读前几行」）

问题：9748 字的整节被 `open_section` 截到 2000 字、再被工具上限截到 1200 字 → 模型只看到 12%。

现在：
- `open_section(doc, heading, page)` **分页 3000 字**，返回 `page/total_pages/has_more/next_page`
- `outline_section(doc, heading)` 只给骨架（步骤行优先、代码注释不抢位）
- `search_notes` 每条命中**附带整节提纲**（最多 12 行）→ 一次检索就能看到「step 1/6 … 6/6」
- 第 3 步起把「已读清单」回灌，明确告诉模型「这些不算未覆盖」
- 工具结果上限：检索 2.6k / 读取 3k，避免上下文爆炸拖慢

## 检索管线（混合检索 + 重排）

```
问题 → BM25 top20 ┐
                 ├→ RRF 融合 → bge-reranker-v2-m3 精排 top4 → Agent 取证
     → bge-m3 top20 ┘
```

- 词法（BM25）擅长命令/路径/专有名词；语义（bge-m3）擅长换词提问；RRF 无需调权重
- 重排把「真能回答问题的」挑出来，比扩大召回更划算（实测 数据集平台 类问题命中率提升明显）
- 外部服务不可用：重排失败→用 RRF 顺序；嵌入失败→退回纯 BM25，链路不硬依赖
- 索引增量：按 chunk 文本 hash 比对，只重算变更部分
- 参考：LlamaIndex QueryFusionRetriever、BAAI FlagEmbedding、Anthropic Contextual Retrieval

## Agent 工作流

```
问题 → AgentLoop（最多 4 步 / 20s）
       模型输出 tool_calls → ToolBox 执行 → 结果回灌 → 继续
       工具：search_notes / open_section / grep_notes / neighbors / list_docs / recent_notes
     → 作答（[c123] 引用）→ 重编号为 [1][2] → 附来源
     → 失败自动降级到单轮检索管线
```

设计要点：
- `reasoning_effort=low` 用于工具步（实测 5s → 1.5s），最终作答用默认
- 最多 4 步，第 3 步起提示「够了就作答」，避免把工具调满
- 引用由程序重编号，模型只负责写 `[c123]`，用户看不到内部 id
- 参考：gpt-researcher 的 planner/executor、openai-agents 的 Runner 循环

## 多模态

- 图片：`im +messages-resources-download` 下载 → base64 data URI → 同一模型读图（实测能读出截图里的报错）→ 描述文本并入问题
- 文件：PDF/DOCX/XLSX/CSV/TXT 解析成文本，截断 6000 字后作为上下文
- 图片与文件都**不进长期索引**，处理完即删

## 进度反馈（为什么用卡片）

飞书**没有 typing indicator API**，且 `message.patch` 只支持 interactive 消息（纯文本改不了）。
所以采用「卡片占位 + 原地更新」：

```
收到消息 → 加 OK reaction → 发卡片「🔍 正在检索我的笔记…」
        → 检索完成 patch「📚 找到 N 段材料，正在组织回答…」
        → 生成完成 patch 成最终答案 + 来源（模板变蓝）
        → 失败 patch 成错误卡片（红色）
```

节流 1.2s，patch 失败会自动退回「另发一条消息」，保证用户始终能看到结果。
参考实现：FeishuCodexBridge 的 ACK + 进度卡片；LangBot 的流式更新位置。

## 已知限制

- 图片/文件/语音消息暂不处理（`Message` 已预留类型字段）
- 进度是「阶段级」而非逐字流式；要逐字需上 CardKit `batch_update`（方案 C，未做）
- 检索是纯关键词，同义改写能力有限；`Retriever` 接口可换成向量/混合
- 单实例假设：同一 app 只应跑一个长连接（多开会抢事件）
