"""规划：让模型输出 JSON 形式的工具调用计划，由代码执行。

参考 gpt-researcher `skills/deep_research.py:272-300`：模型只负责出计划
（`[{"query","researchGoal"}]`），执行由代码完成，模型没有「跳过」的机会。
"""

from __future__ import annotations

import json
import re

from ..logging import get_logger

log = get_logger("agent.planner")

MAX_STEPS = 4

PLAN_PROMPT = """你在为「回答用户问题」制定检索计划。只输出 JSON，不要解释。

可用工具：
{tools}

规则：
- 生成 1~{max_steps} 步；每步 {{"tool": "工具名", "args": {{...}}}}
- 只做「取资料」的事，不要在这里写答案
- 问「我以前问过你什么 / 之前聊过什么」→ 用 search_memory；问「这条消息前后几条」→ 用 context_around
- 如果用户只是打招呼、闲聊、道谢、说再见，**不要检索**：返回 {{"plan": [], "shape": "terse"}}
- 问题涉及「聊天记录/我们聊过/昨天说了什么/我问了几个问题」时，必须用对话类工具
- 问题涉及用户给的链接时，用 fetch_link 或 base_records

用户问题：{question}

输出格式：
{{"plan": [{{"tool": "...", "args": {{...}}}}],
 "shape": "terse|bullets|steps|analysis",
 "depth": "quick|deep",
 "entities": ["文中出现的项目名/数据集名/人名"],
 "reason": "一句话"}}

shape 说明：一句话能答完→terse；需要几条要点→bullets；问步骤/流程→steps；问原因/对比/影响→analysis。"""


def _extract_json(raw: str) -> dict | None:
    text = (raw or "").strip().removeprefix("```json").removesuffix("```").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def make_plan(question: str, tools_desc: str, valid_tools: set[str], llm) -> list[dict] | None:
    """返回校验过的计划；不合法返回 None（调用方回退）。"""
    if llm is None:
        return None
    try:
        reply = llm.chat([{"role": "user", "content": PLAN_PROMPT.format(
            tools=tools_desc, max_steps=MAX_STEPS, question=question[:400])}],
            reasoning_effort="none", max_tokens=400)
    except Exception as exc:  # noqa: BLE001
        log.warning("plan_call_failed", error=str(exc)[:120])
        return None

    data = _extract_json(reply.content or "")
    if not data:
        log.warning("plan_parse_failed", preview=(reply.content or "")[:80])
        return None

    shape = str(data.get("shape", "bullets"))[:12]
    depth = str(data.get("depth", "quick"))[:8]
    entities = [str(e)[:40] for e in (data.get("entities") or [])][:5]
    steps: list[dict] = []
    for item in (data.get("plan") or [])[:MAX_STEPS]:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool", "")).strip()
        args = item.get("args") or {}
        if tool not in valid_tools or not isinstance(args, dict):
            log.info("plan_step_rejected", tool=tool[:20])
            continue
        steps.append({"tool": tool, "args": args})
    if not steps:
        return None
    log.info("plan_made", steps=[s["tool"] for s in steps], shape=shape, depth=depth)
    return {"steps": steps, "shape": shape, "depth": depth, "entities": entities}
