"""进度反馈：先发一张「正在处理」卡片，之后原地更新成最终答案。

为什么用卡片：飞书 message.patch 只支持 interactive 消息；
纯文本只能重发，会刷屏。卡片还能带来源和按钮。
"""

from __future__ import annotations

import time

from ..feishu.cards import answer_card, error_card, progress_card
from ..logging import get_logger

log = get_logger("progress")


class ProgressReporter:
    def __init__(self, sender, chat_id: str, enabled: bool = True, min_interval: float = 1.2) -> None:
        self.sender = sender
        self.chat_id = chat_id
        self.enabled = enabled
        self.min_interval = min_interval
        self.message_id = ""
        self.started_at = time.perf_counter()
        self._last_update = 0.0

    # ---------- 生命周期 ----------
    def start(self, text: str = "🔍 正在检索我的笔记…", idempotency_key: str = "") -> None:
        if not self.enabled:
            return
        try:
            self.message_id = self.sender.send_card(
                self.chat_id, progress_card(text), idempotency_key=idempotency_key
            )
            self._last_update = time.perf_counter()
        except Exception as exc:  # noqa: BLE001
            log.warning("progress_start_failed", error=str(exc)[:160])
            self.enabled = False

    def update(self, stage: str, detail: str = "", force: bool = False) -> None:
        if not self.enabled or not self.message_id:
            return
        now = time.perf_counter()
        if not force and now - self._last_update < self.min_interval:
            return
        try:
            self.sender.patch_card(
                self.message_id,
                progress_card(stage, detail, elapsed=now - self.started_at),
            )
            self._last_update = now
        except Exception as exc:  # noqa: BLE001
            log.warning("progress_update_failed", error=str(exc)[:160])

    def finish(self, text: str, sources: list[str], grounded: bool,
               trace: list | None = None, route: str = "", elapsed_ms: int = 0) -> bool:
        """把占位卡片换成最终答案；失败时返回 False，由调用方退回发新消息。"""
        if not self.enabled or not self.message_id:
            return False
        try:
            self.sender.patch_card(self.message_id, answer_card(
                text, sources, grounded, trace=trace, route=route, elapsed_ms=elapsed_ms))
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("progress_finish_failed", error=str(exc)[:160])
            return False

    def fail(self, detail: str) -> bool:
        if not self.enabled or not self.message_id:
            return False
        try:
            self.sender.patch_card(self.message_id, error_card(detail))
            return True
        except Exception:  # noqa: BLE001
            return False
