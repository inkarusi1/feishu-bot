"""L1 分类层：把候选策略编号列出，让模型只选一个（照 LlamaIndex SingleSelector）。"""

from __future__ import annotations

import json
import re

from ..logging import get_logger

log = get_logger("router.classifier")

STRATEGIES = ["quick_fact", "how_to", "analysis", "deep_research", "chitchat"]

PROMPT = """判断用户问题该用哪种处理策略。只输出 JSON。

候选（只能选一个）：
1. quick_fact   —— 问某个事实/位置/是什么（一句话能答）
2. how_to       —— 问步骤/怎么配/怎么装/命令
3. analysis     —— 问为什么/区别/对比/影响/评估
4. deep_research—— 要跨多份文档甚至多跳查找、或明确要求详细梳理
5. chitchat     —— 寒暄、感谢、与知识无关

问题：{question}

输出：{{"choice": 1-5 的整数, "reason": "不超过 15 字", "confidence": 0-1 的小数}}"""


def _parse(raw: str) -> dict | None:
    text = (raw or "").strip().removeprefix("```json").removesuffix("```").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def classify(question: str, llm) -> dict:
    """返回 {strategy, confidence, reason, source}；失败回退到规则默认。"""
    if llm is None:
        return {"strategy": "how_to", "confidence": 0.5, "reason": "no-llm", "source": "default"}
    try:
        reply = llm.chat([{"role": "user", "content": PROMPT.format(question=question[:400])}],
                         reasoning_effort="none", max_tokens=120)
        data = _parse(reply.content or "")
    except Exception as exc:  # noqa: BLE001
        log.warning("classify_failed", error=str(exc)[:120])
        data = None

    if not data:
        return {"strategy": "how_to", "confidence": 0.5, "reason": "parse-failed", "source": "default"}

    try:
        index = int(data.get("choice", 2))
    except (TypeError, ValueError):
        index = 2
    index = min(max(index, 1), len(STRATEGIES))
    try:
        confidence = float(data.get("confidence", 0.6))
    except (TypeError, ValueError):
        confidence = 0.6
    return {
        "strategy": STRATEGIES[index - 1],
        "confidence": round(min(max(confidence, 0.0), 1.0), 2),
        "reason": str(data.get("reason", ""))[:40],
        "source": "llm",
    }
