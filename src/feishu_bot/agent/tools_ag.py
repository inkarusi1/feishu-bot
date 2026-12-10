"""把我们的检索工具包装成 openai-agents 的 FunctionTool。

注意：网关不支持工具 schema 里的 `strict: true`（会 400），所以一律
`strict_json_schema=False`。
"""

from __future__ import annotations

import json
import time
from typing import Callable

from ..logging import get_logger

log = get_logger("agent.tools")

MAX_OBS = 1200  # 单条工具结果进上下文的上限


def _dynamic_cap(call_index: int) -> int:
    """渐进截断（近似 deepagents 的 85% 压缩）：越往后给的越少，避免上下文爆掉。"""
    if call_index <= 4:
        return MAX_OBS
    if call_index <= 8:
        return 2000
    return 1200


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


TOOL_SCHEMAS = {
    "search_notes": _schema({"query": {"type": "string", "description": "检索词"}}, ["query"]),
    "open_section": _schema({"doc_token": {"type": "string"}, "heading_contains": {"type": "string"},
                             "page": {"type": "integer"}}, ["doc_token", "heading_contains"]),
    "find_related": _schema({"entity": {"type": "string", "description": "实体名，如数据集名/项目名"}}, ["entity"]),
    "follow_citation": _schema({"query": {"type": "string", "description": "要找的被引文档或线索"}}, ["query"]),
    "fetch_link": _schema({"url": {"type": "string"}}, ["url"]),
    "base_records": _schema({"url_or_token": {"type": "string"}, "table_id": {"type": "string"}},
                            ["url_or_token"]),
    "search_conversations": _schema({"query": {"type": "string"}}, ["query"]),
    "search_memory": _schema({"query": {"type": "string"}, "limit": {"type": "integer"}}, ["query"]),
    "context_around": _schema({"message_id": {"type": "string", "description": "锚点消息 id"},
                               "before": {"type": "integer"}, "after": {"type": "integer"}},
                              ["message_id"]),
    "list_docs": _schema({}, []),
    "count_user_questions": _schema({"span": {"type": "string", "description": "时间范围：今天/昨天/全部"}}, []),
    "list_recent_conversations": _schema({"days": {"type": "integer", "description": "最近几天"}}, []),
    "ask_user": _schema({"question": {"type": "string"},
                         "options": {"type": "array", "items": {"type": "string"}}}, ["question"]),
}

TOOL_DESCRIPTIONS = {
    "search_notes": "在笔记里做混合检索，返回最相关的片段与出处",
    "open_section": "展开某篇文档的某一节，支持翻页；需要完整步骤/表格时用",
    "find_related": "按实体（数据集名、项目名、人名）找出其他文档里的相关内容",
    "follow_citation": "顺着文档里的引用去找被引用的文档内容",
    "fetch_link": "抓取用户贴的飞书 docx/wiki/sheets/base 链接内容",
    "base_records": "读取多维表格（Base）里的记录",
    "search_conversations": "在历史对话里查找之前说过的事情",
    "search_memory": "在历史聊天记录里按关键词检索（问「以前/上次/之前聊过」时用）",
    "context_around": "取某条消息前后各几条对话内容（用于「引用下面两条」这类问题）",
    "list_docs": "列出当前索引里的所有文档",
    "count_user_questions": "统计用户问过多少个问题（可按今天/昨天）",
    "list_recent_conversations": "列出最近几天的对话内容（本机器人记录）",
    "ask_user": "信息不足或指代不明时，向用户提问并给出编号选项",
}


def build_tools(handlers: dict[str, Callable], allowed: list[str] | None = None,
                trace: list[dict] | None = None):
    """handlers: 工具名 → 同步/异步函数（接收 dict 参数，返回字符串）。

    内置：错误分类、可重试错误重试一次、同参连续失败 2 次熔断、过程记录到 trace。
    """
    from agents import FunctionTool

    from ..feishu.credentials import classify_error, error_message

    failures: dict[str, int] = {}
    counter = {"n": 0}
    tools = []
    for name, handler in handlers.items():
        if allowed and name not in allowed:
            continue
        schema = TOOL_SCHEMAS.get(name) or _schema({"query": {"type": "string"}}, ["query"])

        async def _invoke(ctx, args, _handler=handler, _name=name):
            try:
                params = json.loads(args) if isinstance(args, str) else (args or {})
            except json.JSONDecodeError:
                params = {}
            fingerprint = f"{_name}:{sorted(params.items())}"
            if failures.get(fingerprint, 0) >= 2:
                return "同一个查询已经连续失败两次，停止重试。请直接告诉用户失败原因，不要换参数再试。"

            started = time.perf_counter()
            result = None
            for attempt in range(2):
                try:
                    result = _handler(params)
                    if hasattr(result, "__await__"):
                        result = await result
                    break
                except Exception as exc:  # noqa: BLE001
                    kind = classify_error(str(exc))
                    log.warning("tool_failed", tool=_name, kind=kind, attempt=attempt + 1,
                                error=str(exc)[:120])
                    if kind == "retryable" and attempt == 0:
                        continue
                    failures[fingerprint] = failures.get(fingerprint, 0) + 1
                    return error_message(kind, str(exc))

            failures.pop(fingerprint, None)
            counter["n"] += 1
            text = str(result)
            if trace is not None:
                trace.append({"tool": _name,
                              "args": {k: str(v)[:30] for k, v in params.items()},
                              "ms": int((time.perf_counter() - started) * 1000),
                              "chars": len(text)})
            return text  # 不做按调用次数的截断：截断会导致后几步看不到全文

        tools.append(FunctionTool(
            name=name,
            description=TOOL_DESCRIPTIONS.get(name, name),
            params_json_schema=schema,
            on_invoke_tool=_invoke,
            strict_json_schema=False,
        ))
    return tools
