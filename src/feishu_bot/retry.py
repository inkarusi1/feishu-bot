"""重试策略：指数退避 + 抖动，只对瞬时错误重试。

策略参考 openai-python 的 _base_client 重试实现：可重试错误白名单 + 封顶退避。
"""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

RETRYABLE_MARKERS = (
    "rate limit", "too many requests", "429", "timeout", "timed out",
    "connection reset", "connection refused", "temporarily unavailable",
    "502", "503", "504", "internal error",
)


class TransientError(RuntimeError):
    """可重试的瞬时错误。"""


def is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (TransientError, TimeoutError, ConnectionError)):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in RETRYABLE_MARKERS)


def backoff_delay(attempt: int, base: float = 0.4, cap: float = 15.0) -> float:
    raw = min(cap, base * (2 ** max(0, attempt - 1)))
    return max(0.05, raw + raw * random.uniform(-0.25, 0.25))


def call_with_retry(
    fn: Callable[[], T],
    *,
    attempts: int = 4,
    base: float = 0.4,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001
            last = exc
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = backoff_delay(attempt, base=base)
            if on_retry:
                on_retry(attempt, exc, delay)
            sleep(delay)
    assert last is not None
    raise last
