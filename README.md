# feishu-bot · 文档作者的文档替身

飞书上的个人文档机器人：通过长连接接收消息，**只依据我自己的飞书文档**回答问题，并给出来源。
答不上来时明确说「笔记里没有」，并汇总成日报推给我补文档。

## 能力

| 能力 | 说明 |
|---|---|
| 文档问答 | **混合检索**：BM25（词法）+ bge-m3 向量（语义）→ RRF 融合 → bge-reranker 精排；回答附「文档 · 小节 · 链接」 |
| 不乱编 | 词覆盖率 + 分数双阈值，未命中直接拒答，不调模型 |
| 隐私保护 | 薪酬/绩效/他人隐私等关键词一律不代答；索引前抹掉密钥 |
| 私聊/群聊 | 私聊必回；群聊只在被 @ 时回复，回复进话题串 |
| 多轮与话题 | 记住最近 6 轮；空闲 2 小时自动开新话题 |
| 命令 | `/help` `/stats` `/new` `/ping` `/sync`(仅本人) |
| 日报 | 每天 20:00 把答不上的问题私聊给管理员 |
| 反馈 | 有依据的回答自动挂 👍；问答全部入库可追溯 |
| **Agent 取证** | 规划 → 多轮工具调用（检索/展开小节/grep/邻居/文档清单/最近记录）→ 带引用作答，最多 4 步 / 20s |
| **图片理解** | 发截图/图表：下载 → 读图 → 用图里的报错/术语检索笔记再回答 |
| **文件理解** | PDF / DOCX / XLSX / CSV / TXT 解析后当作上下文 |
| **进度可见** | 收到消息先发「正在处理」卡片，检索完成/生成中/最终答案**原地更新**，不刷屏、不干等 |
| **快模型** | 默认接 模型网关 的 `deepseek-v4.1-flash-mb`（~3-5s），失败自动回退 |

## 快速开始

```bash
cd /Users/a1/learn/feishu-bot
make install                      # 建 venv + 装依赖（含 pytest）
cp .env.example .env && chmod 600 .env
$EDITOR .env                      # 填 App Secret / LLM key

make sync                         # 抓文档建索引（需要 sso-login 登录态）
make ask Q="FDB v2 的 adapter 怎么接"   # 本地试答
make run                          # 前台跑服务
./deploy/install.sh               # 装 launchd，开机自启
./botctl status                   # 看状态
```

## 配置（.env）

| 变量 | 说明 |
|---|---|
| `FEISHU_BOT_APP_ID` / `APP_SECRET` | 飞书自建应用（`cli_xxxxxxxxxxxxxxxx`）。不填则退回 lark-cli 通道 |
| `FEISHU_BOT_ADMIN_OPEN_IDS` | 管理员 open_id 列表，可用 `/sync`、收日报 |
| `FEISHU_BOT_INDEX_FOLDERS` | 要索引的文件夹 token（含一层子目录） |
| `FEISHU_BOT_LLM_BASE_URL` / `LLM_API_KEY` | 模型网关（Anthropic 兼容）。不填则用本机 `claude` CLI |
| `FEISHU_BOT_MIN_COVERAGE` | 词覆盖率阈值，默认 0.7；调高更保守 |
| `FEISHU_BOT_TRANSPORT` | `auto`（有 secret 用 SDK）/ `sdk` / `cli` |
| `FEISHU_BOT_LLM_MODEL` | 默认 `deepseek-v4.1-flash-mb`（OpenAI 兼容网关） |
| `FEISHU_BOT_EMBED_KEY` | SiliconFlow key（bge-m3 向量 + bge-reranker 重排，免费模型） |
| `FEISHU_BOT_HYBRID` | 是否启用混合检索（默认 `1`） |
| `FEISHU_BOT_RERANK_TOP_N` | 精排后保留条数，默认 4 |
| `FEISHU_BOT_AGENT_ENABLED` | 是否启用多步 Agent（默认 `1`） |
| `FEISHU_BOT_AGENT_MAX_STEPS` | 工具调用步数上限，默认 4（`/deep` 用 8） |
| `FEISHU_BOT_AGENT_TIMEOUT` | 单次问答时间预算，默认 20s |
| `FEISHU_BOT_PROGRESS` | `text`（卡片进度，默认）/ `off` |
| `FEISHU_BOT_PROGRESS_MIN_INTERVAL` | 卡片两次更新的最小间隔，默认 1.2s（防限流） |

## 运维

```bash
./botctl status        # launchd 状态 + 心跳 + 索引统计
./botctl logs 200      # 最近日志
./botctl restart
./botctl sync          # 重建索引
```

故障排查、密钥轮换、重建索引见 [docs/runbook.md](docs/runbook.md)。
控制台配置（权限 / 事件订阅 / 发版）见 [docs/feishu-setup.md](docs/feishu-setup.md)。

## 设计

- 事件：官方 `lark-oapi` 长连接（自动重连）；无 secret 时降级到 `lark-cli event consume`
- 文档抓取：`lark-cli docs +fetch --doc-format markdown`（以 sso-login 用户身份，应用身份读不到个人空间）
- 检索：`jieba` + `bm25s`；20 篇 / 20 万字规模下比向量库更划算，`Retriever` 接口可替换
- 生成：`anthropic` SDK 指向 模型网关；不可用时退回 `claude -p`
- 存储：SQLite（docs/chunks/topics/memory/qa_log/feedback/unresolved）
- 守护：launchd `KeepAlive`

详见 [docs/architecture.md](docs/architecture.md)。

## 评测

```bash
./.venv/bin/python eval/run.py            # 12 题，LLM 当裁判打分
./.venv/bin/python eval/run.py --no-judge # 只看命中/拒答，省钱
```

输出：命中率、拒答正确率、忠实度/完整性/简洁度（1-5）、P50 时延，存 `eval/last_result.json`。

## 测试

```bash
make embed    # 构建/增量更新向量索引（需要 SiliconFlow key）
make test     # 32 个用例：切块/脱敏/检索/流水线/路由/限流/话题/进度/媒体/黄金集
```

## 安全

- 密钥只在本机 `.env`（600），不入库、不进日志
- 索引前用正则脱敏（`sk-*` / `github_pat_*` / `ghp_*` / `tvly-*` / `AKIA*`）
- 问答留痕在 `data/bot.sqlite3` 的 `qa_log`，可导出审计
