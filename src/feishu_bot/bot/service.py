"""服务装配：索引、事件循环、进度反馈、串行队列、缓存、心跳、日报。"""

from __future__ import annotations

import json
import signal
import threading
import time
from collections import defaultdict
from datetime import datetime

from ..answer.llm import build_llm
from ..answer.pipeline import AnswerPipeline
from ..feishu.cards import answer_card, answer_cards, error_card
from ..feishu.client import build_sender
from ..feishu.events import build_event_source
from ..knowledge.retriever import Retriever
from ..knowledge.store import Store
from ..knowledge.sync import Syncer
from ..logging import get_logger
from .lock import InstanceLock
from .progress import ProgressReporter
from .router import Router
from .topics import TopicManager

log = get_logger("service")

ACK_EMOJI = "OK"


class BotService:
    def __init__(self, settings) -> None:
        settings.ensure_dirs()
        self.settings = settings
        self.store = Store(settings.db_path)
        self.retriever = Retriever(per_doc_limit=settings.per_doc_limit, min_coverage=settings.min_coverage)
        self.llm = build_llm(settings)
        self.sender = build_sender(settings)
        self.pipeline = AnswerPipeline(settings, self.store, self.retriever, self.llm)
        self.topics = TopicManager(self.store)
        self.router = Router(settings, self.store, self.pipeline, self.topics, llm=self.llm)
        self.syncer = Syncer(settings, self.store)
        self.events = build_event_source(settings)
        self.router.bind_sync(self._sync)
        self._stop = threading.Event()
        self._processed: set[str] = set()
        self._chat_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    # ---------- 生命周期 ----------
    def load_index(self) -> None:
        chunks = self.store.load_chunks()
        self.retriever.build(chunks)
        log.info("index_loaded", chunks=len(chunks), docs=self.store.stats()["docs"])
        if getattr(self, "pipeline", None) is not None:
            self.pipeline.refresh_index()

    def run(self) -> None:
        lock = InstanceLock(self.settings.data_dir / "bot.lock")
        if not lock.acquire():
            log.error("already_running", hint="已有实例在跑，先 ./botctl stop 或杀掉旧进程")
            return
        self._lock = lock
        self.load_index()
        self._install_signals()
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        threading.Thread(target=self._report_loop, daemon=True).start()
        log.info(
            "service_started",
            transport=self.settings.resolved_transport,
            llm=self.settings.resolved_llm,
            progress=self.settings.progress,
            chunks=len(self.retriever),
        )
        try:
            self.events.run(self._on_message)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        lock = getattr(self, "_lock", None)
        if lock:
            lock.release()
        self.events.stop()
        log.info("service_stopped")

    def _install_signals(self) -> None:
        def handler(signum, _frame):
            log.info("signal_received", signal=signum)
            self.stop()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, handler)
            except ValueError:
                pass

    # ---------- 消息 ----------
    def _on_message(self, message) -> None:
        if not self.store.mark_seen(message.message_id):
            log.info("duplicate_message_skipped", id=message.message_id[:16])
            return
        if message.message_id in self._processed:
            return
        self._processed.add(message.message_id)
        if len(self._processed) > 2000:
            self._processed.clear()

        log.info("message_in", chat_type=message.chat_type, sender=message.sender_id[:12],
                 chars=len(message.text))

        # 同一会话串行处理，避免进度卡片互相覆盖
        lock = self._chat_locks[message.chat_id]
        with lock:
            try:
                self._handle(message)
            except Exception as exc:  # noqa: BLE001
                log.error("handle_failed", error=str(exc)[:300])
                self._safe_error(message, str(exc)[:120])

    def _handle(self, message) -> None:
        is_command = message.text.strip().startswith("/")

        # 命令：直接回文本，不做进度
        if is_command:
            reply = self.router.handle(message)
            if reply:
                self.sender.send_text(message.chat_id, reply.text)
                log.info("command_replied", chars=len(reply.text))
            return

        # 问答：打点 → 占位卡片 → 进度更新 → 原地变答案
        self._react(message.message_id, ACK_EMOJI)

        reporter = ProgressReporter(
            self.sender,
            message.chat_id,
            enabled=self.settings.progress != "off",
            min_interval=self.settings.progress_min_interval,
        )
        reporter.start(idempotency_key=message.message_id)

        reply = self.router.handle(message, progress=reporter.update)
        if not reply:
            reporter.fail("我没能处理这条消息")
            return

        if not reporter.finish(reply.text, reply.sources or [], reply.grounded,
                               trace=getattr(reply, "trace", None),
                               route=getattr(reply, "route", ""),
                               elapsed_ms=getattr(reply, "latency_ms", 0)):
            # 卡片更新失败要有兜底，不能静默
            cards = answer_cards(reply.text, reply.sources or [], reply.grounded,
                                 trace=getattr(reply, "trace", None),
                                 route=getattr(reply, "route", ""),
                                 elapsed_ms=getattr(reply, "latency_ms", 0))
            self.sender.send_card(message.chat_id, cards[0])
            for extra in cards[1:]:
                self.sender.send_card(message.chat_id, extra)
        if reply.grounded:
            self._react(message.message_id, "THUMBSUP")
        log.info("message_out", chars=len(reply.text), grounded=reply.grounded, via="card")

    def _safe_error(self, message, detail: str) -> None:
        try:
            self.sender.send_card(message.chat_id, error_card(detail or "未知错误"))
        except Exception:  # noqa: BLE001
            try:
                self.sender.send_text(message.chat_id, f"我这边出错了：{detail}，稍后再试。")
            except Exception:  # noqa: BLE001
                log.error("error_reply_failed")

    def _react(self, message_id: str, emoji: str) -> None:
        try:
            self.sender.add_reaction(message_id, emoji)
        except Exception as exc:  # noqa: BLE001
            log.debug("reaction_failed", error=str(exc)[:100])

    # ---------- 索引 ----------
    def _sync(self) -> dict:
        result = self.syncer.run(full=True)
        self.load_index()
        return result

    # ---------- 后台任务 ----------
    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            payload = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "chunks": len(self.retriever),
                "docs": self.store.stats()["docs"],
                "transport": self.settings.resolved_transport,
                "llm": self.settings.resolved_llm,
            }
            self.settings.heartbeat_path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            self._stop.wait(self.settings.heartbeat_seconds)

    def _report_loop(self) -> None:
        if not self.settings.admin_open_ids:
            return
        while not self._stop.is_set():
            now = datetime.now()
            if now.hour == self.settings.daily_report_hour and now.minute < 5:
                self._send_unanswered_report()
                self._stop.wait(3600)
            else:
                self._stop.wait(60)

    def _send_unanswered_report(self) -> None:
        rows = self.store.pending_unresolved(limit=20)
        if not rows:
            return
        lines = [f"今天有 {len(rows)} 个问题我没答上来："]
        for row in rows[:10]:
            lines.append(f"- {row['question'][:60]}")
        lines.append("补完文档后我就能答了。")
        text = "\n".join(lines)
        for admin in self.settings.admin_open_ids:
            try:
                self.sender.send_text(admin, text)
            except Exception as exc:  # noqa: BLE001
                log.warning("report_failed", error=str(exc)[:160])
        self.store.mark_unresolved_delivered([row["id"] for row in rows])
