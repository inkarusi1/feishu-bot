"""自评：收尾前逐条检查「问题要点 ↔ 证据」是否配对。

照 deepagents 的 RubricMiddleware 思路：模型想收尾时由 grader 打一次分，
不满足就把「还缺什么」反馈回去继续。
"""

from __future__ import annotations

import json
import re

from ..logging import get_logger

log = get_logger("agent.rubric")

PROMPT = """判断这个回答是否足够回答用户问题。只输出 JSON。

用户问题：{question}

回答：
{answer}

已检索到的证据摘要：
{evidence}

逐条检查：
1. 回答里的结论是否都有证据支撑？
2. 用户问题的每个要点是否都被覆盖？
3. 有没有该说「不确定」却没说的？

输出：{{"satisfied": true/false, "missing": ["还缺什么，短句"], "reason": "一句话"}}"""


def _parse(raw: str) -> dict | None:
    text = (raw or "").strip().removeprefix("```json").removesuffix("```").strip()
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def grade(llm, question: str, answer: str, trace: list[dict]) -> dict:
    """返回 {satisfied, missing, reason}；失败时默认 satisfied（不阻塞作答）。"""
    if llm is None or not answer:
        return {"satisfied": True, "missing": [], "reason": "skip"}
    evidence = "\n".join(
        f"- {step.get('tool', '?')}({step.get('args', {})}) → {step.get('chars', 0)} 字"
        for step in (trace or [])[:10]
    ) or "（无工具调用记录）"
    try:
        reply = llm.chat([{"role": "user", "content": PROMPT.format(
            question=question[:400], answer=answer[:1500], evidence=evidence[:1500])}],
            reasoning_effort="none", max_tokens=200)
        data = _parse(reply.content or "")
    except Exception as exc:  # noqa: BLE001
        log.warning("rubric_failed", error=str(exc)[:120])
        return {"satisfied": True, "missing": [], "reason": "error"}

    if not data:
        return {"satisfied": True, "missing": [], "reason": "parse-failed"}
    missing = [str(m)[:60] for m in (data.get("missing") or [])][:4]
    satisfied = bool(data.get("satisfied", True))
    log.info("rubric_graded", satisfied=satisfied, missing=len(missing))
    return {"satisfied": satisfied, "missing": missing, "reason": str(data.get("reason", ""))[:80]}
