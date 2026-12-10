# 仓库研究：流程 / 功能 / 参数

> 仓库在 `/Users/a1/learn/repos/`（`--depth 1`）。每条结论都标了出处文件，方便复核。

## 1. 流程对比

### 1.1 深度研究（gpt-researcher）

出处：`gpt_researcher/skills/deep_research.py:247-262, 396-430`

```
generate_search_queries(query, num_queries=breadth)     # 默认 breadth=4
  → 对每个 query 并发检索（concurrency=2）
  → 每个结果派生后续 query，递归 depth 层（默认 depth=2）
  → ResearchProgress 记录 depth/breadth 进度
  → writer 汇总成报告
```

要点：
- **深度和广度是显式参数**，不是「无限追问」
- 有 `ResearchProgress` 进度对象 —— 对应我们的步骤卡片
- 并发上限单独配置（`concurrency=2`），避免把检索端打挂

**我们的差距**：L4 还没有 map-reduce；进度只有段落文案，没有结构化进度对象。

### 1.2 忠实度评估（RAGAS）

出处：`src/ragas/metrics/_faithfulness.py`（`_create_statements` / `_create_verdicts` / `_compute_score`）

```
answer → 拆成独立 statements（去掉代词）
       → 逐条与 contexts 做 NLI 判定（verdict: 0/1 + reason）
       → score = 支持条数 / 总条数
```

要点：
- **先拆句再判定**，不是「整段判断有没有依据」
- 判定要求输出 reason —— 便于人工复核
- 有 `max_retries=1`

**我们的差距**：现在是「每条要点配一句摘句」，只校验摘句存在，不校验摘句是否真能推出这条结论。

### 1.3 父子检索（LlamaIndex / LangChain）

出处：`llama-index-core/llama_index/core/retrievers/auto_merging_retriever.py`（`simple_ratio_thresh=0.5`）

```
子块召回 → 统计同一父节点下的命中比例
        → 比例 ≥ 0.5 则上卷为父节点（整节/整篇）返回
```

**我们的差距**：我们按「命中块数 ≥2 就合并」，没有比例概念，短节容易被过度合并、长节合并不足。

## 2. 功能矩阵（对方有 / 我们缺 / 要不要做）

| 能力 | 谁有 | 我们的现状 | 结论 |
|---|---|---|---|
| 显式 depth/breadth 的深研 | gpt-researcher | 无（L4 只是步数多） | **要做**（L4 用） |
| 结构化进度对象 | gpt-researcher (`ResearchProgress`) | 只有文案 | 做（步骤卡已铺好） |
| statement 级 NLI 校验 | RAGAS | 只有摘句存在性校验 | **要做**（引用质量核心） |
| 比例阈值自动上卷 | LlamaIndex | 固定「≥2 块」 | 改成 0.5 比例 |
| 上下文压缩/去重 | LangChain refine、Haystack joiner | 全文直塞 | 做（长文省 token） |
| 子问题拆解 | LlamaIndex SubQuestion、gpt-researcher | 无 | L3/L4 做 |
| 卡片流式更新 | larksuite cardkit | 只有整卡替换 | P2 |
| 插件/管线配置化 | LangBot、Haystack | 硬编码 | 暂不做（过度设计） |

## 3. 参数对照

| 维度 | 主流默认 | 我们的值 | 建议 |
|---|---|---|---|
| chunk_size | 1000（LangChain）/ 1024（LlamaIndex） | 700 | 调到 900，代码块不切 |
| chunk_overlap | 200 | 0 | 加 80~120 |
| top_k（召回） | 4~10 | 4 | L3/L4 提到 6 |
| 重排候选 | 10~20 | 16 | 保持 |
| RRF k | 60（通用） | 10（小候选集） | 保持 10 |
| 深研 depth/breadth | 2 / 4 | 无 | L4 用 2/3 |
| 并发 | 2（gpt-researcher） | 1（串行工具） | L4 提到 3 |
| agent 步数 | 10~15（ReAct 常见） | 4（L3）/6（L4） | L4 提到 6~8 |

## 4. 按收益排序的改动

| # | 改动 | 依据 | 预期 |
|---|---|---|---|
| 1 | **枚举模式**：提纲驱动列步骤，不让模型摘要 | 本仓库的提纲 + LlamaIndex TreeSummarize | 修「6 步只列 3 步」 |
| 2 | **statement 级 NLI 校验** | RAGAS | 引用准确率↑、编造↓ |
| 3 | 自动上卷改比例阈值 0.5 | LlamaIndex | 长节读全、短节不过度 |
| 4 | L4 深研（depth/breadth + 并发） | gpt-researcher | 深度题覆盖更全 |
| 5 | 上下文压缩 | LangChain refine | 长文省 token |

## 4.1 已落地

| 改动 | 依据 | 效果 |
|---|---|---|
| 枚举模式（提纲驱动列步骤） | gpt-researcher 的 depth 结构 + 我们的提纲 | 「6 步」从 3 步变 6 步全列 |
| statement 级 NLI 校验 | RAGAS faithfulness | 每条结论先判「资料能否推出」，判不出就丢 |
| 自动上卷改比例阈值 0.5 | LlamaIndex AutoMerging | 长节不再被 2 块误合并 |

## 4.2 三个框架的实测默认值

| 项 | 实测值 | 出处 |
|---|---|---|
| LlamaIndex 切块 | `DEFAULT_CHUNK_SIZE = 1024`（tokens）、overlap 200 | `llama-index-core/llama_index/core/constants.py:10`、`node_parser/text/sentence.py:43-48` |
| LangChain 切块 | `chunk_size=4000`、`chunk_overlap=200`（字符） | `libs/text-splitters/langchain_text_splitters/base.py:65-66` |
| ParentDocumentRetriever | **两级切分**：`parent_splitter` + `child_splitter` + `docstore`，子块检索、父块喂模型 | `libs/langchain/.../parent_document_retriever.py:39-67` |
| Haystack DocumentJoiner | `join_mode` 支持 CONCATENATE / MERGE / **RRF** / DISTRIBUTION_BASED_RRF，按文档 id 去重后再融合 | `haystack/components/joiners/document_joiner.py:104-168` |

对我们的结论：
- 我们 700 字/0 重叠偏小，改 900 + 100 重叠更接近主流；
- 两级切分我们靠「子块 + 整节注入」近似实现，方向一致；
- RRF 我们手写实现，功能等价，但**缺 Haystack 的去重**（同一段可能被注入两次）。

## 4.3 第二批落地（长文档策略）

| 改动 | 依据 | 效果 |
|---|---|---|
| token 分档 → stuff/refine/tree | LlamaIndex `response_synthesizers/`、LangChain `combine_documents/reduce.py` | 长文不再硬塞 |
| L4 全篇扫描 + tree | gpt-researcher `deep_research.py` + `context/compression.py` | `/deep o5 风洞` 从「只有目录」变成能答出「32 卡复现环境、配比 36.2/53.8/10.0%」 |
| 文档按最高命中分排序 | Haystack `DocumentJoiner` 的排序语义 | 最相关文档先注入，不被挤掉 |
| 单块超限二次硬切 | LangChain 在 reduce.py 直接抛错的教训 | 超长块不再撑爆提示词 |

## 4.4 入料阶段补齐嵌入资源（本轮）

发现：飞书文档导出的 markdown 里，嵌入表格是 `<sheet token>` 占位符（141 处）、文档引用是 `<cite>`（84 处），
数据从来没被读进索引——这是「答不完整」的最大单一原因。

按 LangChain/LlamaIndex 的「loader 先产文本 → splitter 再切」分层，加了一步 resolve：

| 占位符 | 处理 | 出处 |
|---|---|---|
| `<sheet>` | v2 values API 读 A1:H30 → markdown 表，富文本拍平，按 (token,sheet) 缓存 | 飞书 sheets v2 API |
| `<cite>` | 换成《标题》+ 链接 | — |

配套：chunk 700→900 + 100 重叠（对齐 Haystack/LangChain）；表格整体成块；文档 ≤20k 注入全文。

效果：《数据检查》从 7.5k 涨到 14.2k（表格进正文），回答能引用「更新：已找到源数据」并给出 98/59 行对照。

## 5. 待补

- `llama_index` / `langchain` / `haystack` 三个大仓库仍在下载（`--filter=blob:none` 拉取慢），到位后补：IngestionPipeline 的转换链、ParentDocumentRetriever 的父子映射、Haystack 的 joiner 去重策略。
