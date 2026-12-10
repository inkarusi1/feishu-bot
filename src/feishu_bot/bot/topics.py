"""话题切分：借鉴 FeishuCodexBridge 的「空闲 2 小时开新话题」机制。

目的：避免昨天的问题和今天的问题混在同一个上下文里，回答跑偏。
"""

from __future__ import annotations

from datetime import datetime, timezone

IDLE_SECONDS = 2 * 60 * 60


def _parse(ts: str) -> datetime:
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return datetime.now(timezone.utc)


class TopicManager:
    def __init__(self, store, idle_seconds: int = IDLE_SECONDS) -> None:
        self.store = store
        self.idle_seconds = idle_seconds

    def ensure_topic(self, chat_id: str) -> tuple[int, bool]:
        """返回 (topic_id, 是否新开话题)。"""
        current = self.store.current_topic(chat_id)
        now = datetime.now(timezone.utc)
        if current:
            idle = (now - _parse(current["last_active_at"])).total_seconds()
            if idle < self.idle_seconds:
                self.store.touch_topic(current["topic_id"])
                return current["topic_id"], False
            self.store.close_topic(current["topic_id"])
            return self.store.open_topic(chat_id), True
        return self.store.open_topic(chat_id), True
