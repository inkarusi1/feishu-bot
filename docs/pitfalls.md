# 踩坑记录（哪些能在参考仓库里找到，哪些不能）

> 参考仓库在 `/Users/a1/learn/repos/`。每条都标了「能否在仓库里查到」。

## 一、能在参考仓库里直接查到的

| # | 经验 | 仓库出处 |
|---|---|---|
| 1 | **先规划再执行**：模型只输出 JSON 计划，代码执行，避免模型「跳过工具」 | `gpt-researcher/gpt_researcher/skills/deep_research.py:272-300` |
| 2 | **强制工具调用**：`FunctionCallingConfigMode.ANY` / `tool_choice` | `adk-python/src/google/adk/models/anthropic_llm.py:305-319`、`openai-agents-python/src/agents/model_settings.py:111` |
| 3 | **上下文按 85% 压缩、保留 10%** | `deepagents/libs/.../middleware/summarization.py:34` |
| 4 | **收尾前自评（rubric）+ 最多 N 轮修订** | `deepagents/libs/.../middleware/rubric.py:1-13` |
| 5 | **历史回放窗口 `get_items(limit)`** | `openai-agents-python/src/agents/memory/session.py:81-101` |
| 6 | **滚动摘要记忆（token_limit=2000）** | `llama_index/llama-index-core/llama_index/core/memory/chat_summary_memory_buffer.py:26-48` |
| 7 | **需要澄清时向用户提问**（把澄清做成工具） | `adk-python/src/google/adk/tools/_request_input_tool.py:24-32` |
| 8 | **问句改写为独立问题**（condense） | `llama_index/.../chat_engine/condense_plus_context.py:73-82` |
| 9 | **按 id 去重 / 多路融合** | `haystack/haystack/components/joiners/document_joiner.py:104-168` |
| 10 | **切块默认参数**（1024 token / 200 重叠；4000 字符 / 200） | `llama_index/.../core/constants.py:10`、`langchain/.../text_splitters/base.py:65-66` |
| 11 | **忠实度 = 拆句 + 逐句 NLI** | `ragas/src/ragas/metrics/_faithfulness.py` |
| 12 | **长文本不截断，用转发/图片承载** | `LangBot/src/langbot/pkg/pipeline/longtext/strategies/{forward,image}.py` |

## 二、只能在「接口定义」里查到一半的

| # | 经验 | 为什么只算一半 |
|---|---|---|
| 13 | 飞书消息列表分页字段 | SDK 定义的是 `items`（`oapi-sdk-python/lark_oapi/api/im/v1/model/list_message_response_body.py:12`），但 **lark-cli 的 JSON 实际返回 `messages` + `content`**，和 SDK 不一致。只有真跑一次才能发现。 |

## 三、仓库里查不到、属于我们自己的实现错误

| # | 现象 | 根因 | 已修 |
|---|---|---|---|
| 14 | 回答「查不到聊天记录」 | 解析用了 `data.items`/`body`，实际是 `data.messages`/`content` | ✅ |
| 15 | 来源显示成《list_recent_conversations》 | 任何《》· 片段都被当成来源 | ✅（只接受能映射到文档链接的） |
| 16 | 看似没调工具 | 分类器把问题判成 chitchat，走了寒暄直出 | ✅（删掉该分支） |
| 17 | 改了代码但行为没变 | 答案缓存（300s）把旧结果直接返回 | ✅（迭代期关缓存 + 命中日志） |
| 18 | 工具报 `'when'` KeyError | 列名是 `when_label`，代码写成 `when` | ✅ |
| 19 | 枚举把「7 torch…」当成第 7 步 | 正则太宽（`^\d+[.、)]`） | ✅（只认 `step N/M`、`第N步`） |

## 三之二、后续补记

| # | 现象 | 根因 | 已修 |
|---|---|---|---|
| 20 | 看不到开头的多跳步骤面板 | 面板阈值是「≥3 步才显示」，而规划-执行常常只有 2 步；计划本身也没记进 trace | ✅ 计划记为第 1 步，阈值降到 2 |

| 21 | 引用标签对不上，来源为空 | 模型写的「文档 · 小节」与我们的 segment 标签不完全一致，精确匹配失败 | ✅ 改成「文档名必须匹配 + 小节相似度 ≥0.5」的模糊解析（通用做法，非特判） |

| 22 | 换种说法就走错路径 | 难度/形态用中文关键词表判断（为什么/几步/详细） | ✅ 规划调用顺带输出 shape/depth/entities，删掉关键词表与代词表 |

| 23 | 引用编号越界/丢失 | 从正文正则抠《文档》· 小节 | ✅ 改编号注册表：执行阶段给证据编号，模型只写 [n]，越界编号自动丢弃 |

| 24 | 换个说法就漏判「指代」 | 代词表 + 长度阈值 | ✅ 有历史即走四级解析（序号→关键词→LLM→澄清） |
| 25 | 历史消息角色判断写死 | `sender.endswith("beba")` | ✅ 按 bot 的 app_id 比对 |
| 26 | 错误分类靠文案 | 匹配 timeout/unauthorized 等英文 | ✅ 先按错误码（99991679 等）分类，文案只兜底 |

| 27 | 转发/富文本消息被整条拒答 | 只处理 text/image/file，其余走兜底拒答 | ✅ 加消息规范化层：post 遍历元素、引用/转发拉取、缺块降级说明（照 deepagents 能力降级思路） |

| 28 | 直接报错 `'Router' object has no attribute 'sender'` | 新代码引用了不存在的属性（sender 在 pipeline 上） | ✅ 改用 `pipeline.cli`；以后改 Router 先看构造参数 |

| 29 | 回答全是「没读到」/空回答 | pipeline 在 load_index 之前构造，searcher 拿到 0 个 chunk，之后再也不重建 | ✅ 索引加载后调用 `pipeline.refresh_index()`；日志出现 `searcher_refreshed chunks=881` |

| 30 | 正常问题被当成「敏感」拒答 | 安全关键词对**转发/引用的第三方内容**也生效（通知里出现敏感词） | ✅ 安全只看用户原话（`guard_text`），转发/引用不参与；规则表收窄为「代操作」动作 |

| 31 | 追问总接到错的轮次 | 用「改写 + 猜哪一轮」的规则 | ✅ 改为对话图（parent/root/thread 展开）+ 全量历史回放，由模型解析指代（照 openai-agents Session） |

| 32 | 发图不触发识图 | 图片消息的 content 是 `[Image: img_v3_x]` 占位符，`file_key` 为空，导致没下载 | ✅ 从占位符（或 `![Image](...)`）提取 image_key |
| 33 | 引用有时读不到 | 事件里不一定有 `reply_to`（只有部分消息带） | ⏳ 已记录 `event_keys`，待确认兜底来源（root_id/反查） |

| 34 | 「引用下面两条」答不了 | 只有整段历史，没有「按位置取邻域」与「按内容检索」两种能力 | ✅ 新增 `context_around` + `search_memory`（BM25 检索历史消息） |

## 四、结论

- **架构层面的做法**（规划-执行、强制工具、压缩、自评、记忆、澄清）→ 仓库里都有，且能直接抄参数。
- **平台对接的坑**（飞书 CLI 输出格式）→ 仓库只给 Schema，实际输出要靠跑一次验证；这类必须自己记。
- **自己代码的坑**（缓存、分支、正则、字段名）→ 仓库里找不到，只能靠日志和复现。

所以后面遇到问题，先做三件事：
1. 在 `/Users/a1/learn/repos` 里搜同类做法（多数有现成设计）
2. 对平台接口，先跑一条真实命令看返回结构，别照 SDK 猜
3. 修完把坑记进这份文档（`docs/pitfalls.md`）
