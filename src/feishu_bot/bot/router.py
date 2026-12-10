"""消息路由：命令优先，其次问答；群聊只在被 @ 时响应。"""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from ..answer.pipeline import AnswerPipeline
from ..media import files as media_files
from ..bot.envelope import build as build_envelope
from ..conversation.graph import add_node
from ..media import images as media_images
from ..feishu.models import Message
from ..logging import get_logger
from .ratelimit import RateLimiter
from .topics import TopicManager

log = get_logger("router")

HELP_TEXT = """我是文档作者的文档替身，只根据他的笔记回答。

/help   看这段说明
/stats  看索引和问答统计
/new    开启新话题（清空当前上下文）
/ping   测活
/sync   重建文档索引（仅本人）"""


@dataclass(slots=True)
class Reply:
    text: str
    grounded: bool = False
    sources: list[str] | None = None
    trace: list | None = None
    route: str = ""
    latency_ms: int = 0


class Router:
    def __init__(self, settings, store, pipeline: AnswerPipeline, topics: TopicManager, llm=None) -> None:
        self.settings = settings
        self.store = store
        self.pipeline = pipeline
        self.topics = topics
        self.llm = llm
        self.media_dir = Path(settings.data_dir) / "media"
        self.limiter = RateLimiter(settings.rate_limit_per_minute)
        self._on_sync = None  # 由 service 注入，避免双向依赖

    def bind_sync(self, fn) -> None:
        self._on_sync = fn

    def handle(self, message: Message, progress=None) -> Reply | None:
        if message.sender_type != "user":
            return None
        if message.chat_type == "group" and self.settings.reply_in_group_only_when_mentioned and not message.mentions_bot:
            return None

        text = message.text.strip()
        if not text:
            return None

        if text.startswith("/") and not text.startswith("/deep "):
            return self._command(text, message)

        if not self.limiter.allow(message.sender_id):
            return Reply("问得有点快，缓一分钟再来～")

        # 统一规范化：任意类型都尽量转成文本 + 内容块，读不到的降级说明
        envelope = build_envelope(message, getattr(self.pipeline, "cli", None))
        extra_parts: list[str] = []
        for block in envelope.blocks:
            if block.type == "image" and block.key:
                described = self._read_image_key(block.key, message)
                if described:
                    extra_parts.append(described)
                else:
                    extra_parts.append("【图片】这张图我没能读到（下载或识别失败）")
            elif block.type == "file" and block.key:
                parsed = self._read_file(message)
                if parsed:
                    extra_parts.append(parsed)
        envelope.blocks = []
        user_text = envelope.text or text
        blocks_text = "\n\n".join(extra_parts)
        # 顺序：用户问题 → 图片/文件内容 → 引用/转发（让模型把图片当作问题的一部分）
        envelope.text = (user_text + ("\n\n" + blocks_text if blocks_text else "")).strip()
        rendered = envelope.render()
        if not rendered.strip():
            log.warning("empty_message_content", msg_type=message.message_type,
                        raw_head=str(getattr(message, "raw", {}).get("content", ""))[:200])
            return Reply("这条消息里我没读到可用的文字或图片内容，可以补充一句说明吗？")
        speaker = "本人" if message.sender_id in (self.settings.admin_open_ids or []) else "同事"
        text = f"[说话人｜{speaker}]\n{rendered}" if rendered else rendered

        try:
            add_node(self.store, msg_id=message.message_id, chat_id=message.chat_id,
                     root_id=str(getattr(message, "raw", {}).get("root_id", "")),
                     parent_id=message.parent_id,
                     thread_id=str(getattr(message, "raw", {}).get("thread_id", "")),
                     sender="user", kind=message.message_type, text=text)
        except Exception:  # noqa: BLE001
            pass

        topic_id, is_new = self.topics.ensure_topic(message.chat_id)
        self.store.add_turn(message.chat_id, topic_id, "user", text)

        deep = text.startswith("/deep ")
        if deep:
            text = text[6:].strip()
        answer = self.pipeline.answer(
            text, message.chat_id, asker=message.sender_id, progress=progress, deep=deep,
            guard_text=(message.text or "").strip(),
        )
        self.store.add_turn(message.chat_id, topic_id, "assistant", answer.text)

        prefix = "（新话题）\n" if is_new and message.chat_type == "p2p" else ""
        return Reply(prefix + answer.text, answer.grounded, answer.sources,
                     trace=getattr(answer, "trace", None),
                     route=getattr(answer, "route", ""),
                     latency_ms=getattr(answer, "latency_ms", 0))

    # ---------- 媒体 ----------
    def _read_image(self, message: Message) -> str:
        if not self.llm:
            return ""
        path = media_images.download_image(
            message.message_id, message.file_key, self.media_dir,
            self.settings.lark_cli, self.settings.lark_profile,
        )
        if not path:
            return ""
        try:
            desc = media_images.describe_image(self.llm, path, message.text)
        finally:
            media_images.cleanup(path)
        return f"【图片内容】\n{desc}" if desc else ""

    def _read_image_key(self, file_key: str, message: Message) -> str:
        """按 image_key 读图（富文本里可能有多张）。"""
        if not self.llm or not file_key:
            return ""
        path = media_images.download_image(
            message.message_id, file_key, self.media_dir,
            self.settings.lark_cli, self.settings.lark_profile,
        )
        if not path:
            return ""
        try:
            desc = media_images.describe_image(self.llm, path, message.text)
        finally:
            media_images.cleanup(path)
        return f"【图片内容】\n{desc}" if desc else ""

    def _read_file(self, message: Message) -> str:
        import subprocess

        self.media_dir.mkdir(parents=True, exist_ok=True)
        target = self.media_dir / (message.file_name or f"{message.file_key}.bin")
        cmd = [self.settings.lark_cli, "im", "+messages-resources-download", "--as", "bot",
               "--message-id", message.message_id, "--file-key", message.file_key,
               "--type", "file", "--output", str(target), "--format", "json"]
        import os
        if not os.environ.get("LARKSUITE_CLI_USER_ACCESS_TOKEN"):
            cmd += ["--profile", self.settings.lark_profile]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            return ""
        if not target.exists():
            candidates = list(self.media_dir.glob(f"{message.file_key}*"))
            if not candidates:
                return ""
            target = candidates[0]
        try:
            return media_files.parse(target)
        finally:
            try:
                target.unlink()
            except OSError:
                pass

    # ---------- 命令 ----------
    def _command(self, text: str, message: Message) -> Reply:
        cmd = text.split()[0].lower()
        if cmd in ("/help", "/?", "/start"):
            return Reply(HELP_TEXT)
        if cmd == "/ping":
            return Reply("pong")
        if cmd == "/stats":
            stats = self.store.stats()
            detail = ""
            if self.settings.is_admin(message.sender_id):
                detail = (
                    f"\n文档 {stats['docs']} 篇 / 片段 {stats['chunks']} 块 / {stats['chars']:,} 字"
                    f"\n累计问答 {stats['qa']} 次，未答问题 {stats['unresolved']} 条"
                )
            return Reply("在线。" + detail)
        if cmd == "/new":
            current = self.store.current_topic(message.chat_id)
            if current:
                self.store.close_topic(current["topic_id"])
            self.store.open_topic(message.chat_id)
            return Reply("已开新话题，之前的上下文不再带入。")
        if cmd == "/sync":
            if not self.settings.is_admin(message.sender_id):
                return Reply("这个命令只有本人能用。")
            if not self._on_sync:
                return Reply("同步功能未就绪。")
            result = self._on_sync()
            return Reply(
                f"索引已重建：{result['docs']} 篇 / {result['chunks']} 块。"
                + (f"\n脱敏命中：{result['redacted']}" if result.get("redacted") else "")
            )
        return Reply("不认识的命令，发 /help 看看。")
