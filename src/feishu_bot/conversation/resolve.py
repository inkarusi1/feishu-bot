"""指代解析：不再猜「哪一轮」。

做法参考 openai-agents 的 Session 回放：把完整历史交给模型，让它自己解析指代；
这里只保留「第 N 个问题」这种可直接定位的便利解析。
"""

from __future__ import annotations

from ..logging import get_logger
from .store import list_turns, parse_ordinal

log = get_logger("conversation.resolve")


def resolve(question: str, store, chat_id: str, llm=None) -> dict:
    text = question.strip()
    turns = list_turns(store, chat_id, limit=12)
    if not turns:
        return {"question": text, "candidates": [], "clarify": False, "reason": "no-history"}

    ordinal = parse_ordinal(text)
    if ordinal:
        for turn in turns:
            if turn["turn_no"] == ordinal:
                return {"question": turn["question"], "candidates": [turn],
                        "clarify": False, "reason": "ordinal"}

    # 其余情况：原样交给模型（上下文里已包含完整历史），不做猜测式改写
    return {"question": text, "candidates": [], "clarify": False, "reason": "pass-through"}
