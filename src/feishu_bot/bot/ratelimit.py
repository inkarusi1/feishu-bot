"""极简令牌桶：每用户每分钟 N 条，防刷。"""

from __future__ import annotations

import time
from collections import defaultdict


class RateLimiter:
    def __init__(self, per_minute: int = 10) -> None:
        self.per_minute = per_minute
        self._events: dict[str, list[float]] = defaultdict(list)

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = now if now is not None else time.time()
        window = [t for t in self._events[key] if now - t < 60]
        if len(window) >= self.per_minute:
            self._events[key] = window
            return False
        window.append(now)
        self._events[key] = window
        return True
