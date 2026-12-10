# 给 AI 助手的开发约定

## 项目结构

```
src/feishu_bot/
  config.py         # pydantic-settings，环境变量前缀 FEISHU_BOT_
  feishu/           # 飞书接入（client=发送, events=事件源, models=统一消息）
  knowledge/        # 文档层（chunker=切块, retriever=BM25, store=SQLite, sync=抓取, redact=脱敏）
  answer/           # 生成层（pipeline=编排, prompts=提示词, llm=模型客户端, citations=来源）
  bot/              # 交互层（router=路由, topics=话题, ratelimit=限流, service=装配）
```

## 改动规则

1. `feishu/` 之外不许直接依赖 lark-oapi 或 lark-cli；新增通道请实现 `send_text` 接口。
2. 任何进入索引的文本必须先过 `redact()`。
3. 提示词改动必须同步 `prompts.PROMPT_VERSION`，并在 `tests/` 加一条回归用例。
4. 检索策略改动要跑「应命中 / 应拒答」两组样例（见 `tests/test_retriever.py`）。
5. 新增配置项必须写进 `.env.example` 与 README 表格。
6. 提交前：`make test` 全绿；不要提交 `.env`、`data/`。
7. **每修完一个坑，必须追加到 `docs/pitfalls.md`**：写清现象 / 根因 / 依据（参考仓库路径或实测命令）/ 对策。
   同时在 `docs/optimization-log.md` 记录影响面（如果改了指标）。
8. 参考仓库在 `/Users/a1/learn/repos/`；遇到设计问题先在那里搜，再动手。

## 常用命令

```bash
make test
make sync                     # 需要 sso-login 登录态
make ask Q="问题"
./botctl status
```
