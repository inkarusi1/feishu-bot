# 运维手册

## 日常

```bash
./botctl status      # launchd + 心跳 + 索引统计
./botctl logs 200    # 最近日志（~/Library/Logs/feishu-bot/）
./botctl restart
```

## 重建索引

```bash
./botctl sync        # 内部执行 sso-login lark exec -- python -m feishu_bot sync
```

索引来源在 `.env` 的 `INDEX_FOLDERS` / `INDEX_DOC_TOKENS`。新增目录后改配置再 sync。

## 常见故障

| 现象 | 排查 |
|---|---|
| 机器人不回消息 | `botctl status` 看进程；`botctl logs` 看是否收到 `message_in`；确认事件订阅里有 `im.message.receive_v1` |
| 一直拒答 | 索引为空（`botctl stats` 看 chunks）；或问题与文档用词差异过大，降低 `MIN_COVERAGE` |
| LLM 超时 | 检查 `LLM_BASE_URL` 与 key；临时把 `LLM_BACKEND=cli` 兜底 |
| 回答里出现密钥 | 立刻 `botctl sync`（索引期会脱敏），并检查 `data/docs/` 是否已更新 |
| launchd 反复重启 | 看 `err.log`，多为 `.env` 缺项或 venv 路径变化 |

## 密钥轮换

1. 控制台重置 App Secret → 更新 `.env` → `botctl restart`
2. LLM key 轮换同理；旧 key 在 模型网关 侧吊销
3. `.env` 权限保持 600，永不提交

## 升级

```bash
git pull && make install && ./botctl restart
```

## 回滚

`git log --oneline` 找到上个版本 → `git checkout <sha>` → `make install` → `./botctl restart`。
数据库结构变更需手工迁移（当前 schema 在 `knowledge/store.py`）。
