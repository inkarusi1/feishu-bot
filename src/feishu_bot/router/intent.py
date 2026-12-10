"""LLM 路由：用分类选 label，低置信度走兜底。

参考 haystack `routers/llm_messages_router.py:20-23`（LLM 分类后路由）与
`openai_decisions_text_router.py:20-26`（choice + min_confidence + low_confidence 兜底）。
"""

from __future__ import annotations

import json
import re

from ..logging import get_logger

log = get_logger("router.intent")

LABELS = ("answer", "meta", "verify", "clarify", "chat")

PROMPT = """判断用户这句话属于哪一类，只输出 JSON。

label 取值：
- answer：要你根据资料回答某个问题（需要检索）
- meta：问的是「你能不能看到 / 我发的是什么 / 这是什么」这类关于对话本身的确认
- verify：是/否确认（对不对、可以吗、是不是这样）
- clarify：信息不足以判断
- chat：打招呼、寒暄、道谢、道别、纯情绪，没有信息诉求

注意：如果用户只是在确认你有没有看到某段内容（引用/图片/转发），选 meta，
不要把它当成要你回答内容里的问题。

用户说的话：{utterance}
（上下文里有：{context_hint}）

输出：{{"label":"answer|meta|verify|clarify|chat","confidence":0-1,"reason":"不超过15字"}}"""


def _parse(raw: str) -> dict | None:
    text = (raw or "").strip().removeprefix("```json").removesuffix("```").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def classify(utterance: str, context_hint: str, llm) -> dict:
    if llm is None or not utterance.strip():
        return {"label": "answer", "confidence": 0.5, "reason": "default"}
    try:
        reply = llm.chat([{"role": "user", "content": PROMPT.format(
            utterance=utterance[:300], context_hint=context_hint or "无")}],
            reasoning_effort="none", max_tokens=100)
        data = _parse(reply.content or "") or {}
    except Exception as exc:  # noqa: BLE001
        log.warning("intent_failed", error=str(exc)[:100])
        data = {}

    label = str(data.get("label", "answer")).lower()
    if label not in LABELS:
        label = "answer"
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5

    if confidence < 0.4:
        label = "clarify"
    log.info("intent_classified", label=label, confidence=round(confidence, 2))
    return {"label": label, "confidence": round(confidence, 2),
            "reason": str(data.get("reason", ""))[:40]}
