# 优化日志（每项都记前后数字）

基线口径：`eval/run.py`（30 题）+ `eval/retrieval.py`（检索层，不依赖裁判，可复现）。

## M1 本地 embedding —— ✅ 保留

| 项 | 改前 | 改后 |
|---|---|---|
| 模型 | SiliconFlow `bge-m3`（远端，1024 维） | 本地 `bge-small-zh-v1.5`（ONNX，512 维） |
| 查询嵌入耗时 | 10–27s（偶发失败降级） | **0.36s** |
| 可复现性 | 两次跑召回不同 | **两次完全一致** |
| context_recall | 0.944 | 0.944 |
| context_precision | 0.607 | 0.607 |
| hit_rate | 0.667 | **0.733** |
| latency_p50 | 8.0s | **6.6s** |

实现：`knowledge/embeddings.py` 的 `LocalEmbeddingClient` + `build_embedder()`；
索引维度改为动态（`vectors.json` 记录 `dim`），不匹配时直接退回 BM25 并报错。

## B1 可靠性 —— ✅ 采纳

| 项 | 改动 | 依据 |
|---|---|---|
| 凭证单飞续期 | 文件锁 + 距过期 5 分钟内只刷一次 | 13:25 那次失败即并发刷新 |
| 错误分层 | retryable / auth / permanent | langgraph `RetryPolicy`（只重试连接与 5xx） |
| 工具重试 | 可重试错误重试 1 次 | deepagents `ModelRetryMiddleware(3)` / `ToolRetryMiddleware(2)` |
| 同参熔断 | 同工具同参连续失败 2 次即停 | 避免 #381「试 4 种方式」 |

## B2 过程可见 —— ✅ 采纳

回答开头新增 `▸ 查看检索过程（N 步 · Xs）` 折叠面板，内容为步骤摘要（工具名/参数前 30 字/耗时/结果字数），不含原文；
流水线路径或 <3 步不显示。

## B3 计划与自评 —— ✅ 采纳

- 计划注入：先列 2–4 个证据点（adk PlanReAct）
- rubric 自评：收尾前 grader 逐条判「子问题 ↔ 证据」，不满足最多再跑 1 轮（deepagents RubricMiddleware）
- 渐进截断：工具结果 1200 → 800 → 500 字（近似 85%/10% 压缩）

实测：「为什么 24 rank 要降 lr」9 步、34s，自评 `satisfied=True`。

## B4 召回质量 —— ✅ 采纳

| 项 | 改前 | 改后 |
|---|---|---|
| 索引文本 | 正文 | 正文 + 每节生成的 2 个「可回答问题」（847 块 / 502 节） |
| hit_rate | 0.733 | **0.833** |
| context_recall | 0.944 | 0.924 |
| context_precision | 0.607 | **0.650** |

附带：trace 表（`request_trace`）+ 5 道多跳题。

## 全量评测（35 题，含 5 道多跳）

| 指标 | 会话初 | 现在 |
|---|---|---|
| hit_rate | 0.667 | **0.857** |
| faithful | 4.25 | 4.40 |
| complete | 3.83 | 3.54 |
| concise | 3.58 | 4.09 |
| P50 | 6.7s（流水线） | 9.6s（含 agent 路径） |

注：complete 未达 4.0，主要被多跳题拉低（agent 路径覆盖不全时会给「不确定」）。
下一步应针对多跳题单独看，而不是继续调全局参数。
