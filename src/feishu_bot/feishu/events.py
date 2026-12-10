"""事件源：官方 SDK 长连接（主）或 lark-cli 事件流（降级）。

两套都产出统一的 Message 对象，路由层不感知差异。
"""

from __future__ import annotations

import json
import subprocess
import threading
import time

from .models import Message
from ..logging import get_logger

log = get_logger("events")


def _text_from_content(content: str) -> str:
    """飞书 content 是 JSON 字符串，例如 {"text":"你好"}。"""
    if not content:
        return ""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return content
    return (payload.get("text") or "").strip()


def message_from_dict(event: dict) -> Message | None:
    """适配 lark-cli 的 NDJSON 事件。

    事件可能把字段放在顶层，也可能包在 message 对象里，两种都读。
    """
    if event.get("type") not in (None, "im.message.receive_v1", "message"):
        # 有些版本把原始事件放在 event["event"]
        if isinstance(event.get("event"), dict):
            event = event["event"]
        else:
            return None
    payload = event.get("message") if isinstance(event.get("message"), dict) else event
    log.info("event_keys", keys=",".join(sorted(payload.keys()))[:200])
    content = payload.get("content") or event.get("content", "")
    msg_type = payload.get("message_type") or event.get("message_type", "text")
    file_key, file_name = "", ""
    if msg_type in ("image", "file") and content.startswith("{"):
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            payload = {}
        file_key = payload.get("image_key", "") if msg_type == "image" else payload.get("file_key", "")
        file_name = payload.get("file_name", "")
    text = content if not content.startswith("{") else _text_from_content(content)
    return Message(
        message_id=payload.get("message_id") or event.get("message_id") or event.get("id", ""),
        chat_id=payload.get("chat_id") or event.get("chat_id", ""),
        chat_type=payload.get("chat_type") or event.get("chat_type", "p2p"),
        sender_id=(payload.get("sender") or {}).get("id", "") if isinstance(payload.get("sender"), dict)
        else (event.get("sender_id", "")),
        sender_type="user",
        text=text,
        mentions_bot=bool(payload.get("mentions_bot", False)),
        message_type=msg_type,
        file_key=file_key,
        file_name=payload.get("file_name", ""),
        parent_id=(payload.get("reply_to") or payload.get("parent_id")
                   or event.get("reply_to") or event.get("parent_id") or ""),
        raw={**payload, "content": content},
    )


class CliEventSource:
    """通过 lark-cli event consume 收事件（无需 app_secret）。"""

    def __init__(self, binary: str, profile: str, event_key: str) -> None:
        self.binary = binary
        self.profile = profile
        self.event_key = event_key
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None

    def run(self, on_message) -> None:
        backoff = 3
        while not self._stop.is_set():
            log.info("cli_source_starting", event_key=self.event_key)
            proc = subprocess.Popen(
                [self.binary, "event", "consume", self.event_key, "--as", "bot",
                 "--profile", self.profile],
                stdin=subprocess.PIPE,        # 保持打开：stdin EOF 会让 CLI 退出
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._proc = proc
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if self._stop.is_set():
                        break
                    line = line.strip()
                    if not line.startswith("{"):
                        if line:
                            if any(k in line for k in ("ready", "connected", "consuming", "exited")):
                                log.info("cli_source_state", line=line[:160])
                            else:
                                log.debug("cli_source_log", line=line[:160])
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = message_from_dict(event)
                    if message:
                        on_message(message)
            finally:
                if proc.poll() is None:
                    proc.terminate()
            log.warning("cli_source_disconnected", retry_in=backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)

    def stop(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()


class SdkEventSource:
    """官方 SDK 长连接：自带 ping 与指数退避重连。"""

    def __init__(self, app_id: str, app_secret: str) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self._client = None

    def run(self, on_message) -> None:
        import lark_oapi as lark
        from lark_oapi.api.im.v1 import P2ImMessageReceiveV1

        def handler(data: P2ImMessageReceiveV1) -> None:
            event = data.event
            if not event or not event.message:
                return
            msg = event.message
            mentioned = False
            for mention in msg.mentions or []:
                if getattr(mention, "name", "") and msg.mentions:
                    mentioned = True  # 事件里出现 @ 即视为被 @（单聊无 mentions）
                    break
            raw_content = msg.content or ""
            file_key, file_name = "", ""
            if msg.message_type in ("image", "file"):
                import json as _json
                try:
                    payload = _json.loads(raw_content or "{}")
                except _json.JSONDecodeError:
                    payload = {}
                file_key = payload.get("image_key", "") if msg.message_type == "image" else payload.get("file_key", "")
                file_name = payload.get("file_name", "")
            message = Message(
                message_id=msg.message_id or "",
                chat_id=msg.chat_id or "",
                chat_type=msg.chat_type or "p2p",
                sender_id=(event.sender.sender_id.open_id if event.sender and event.sender.sender_id else ""),
                sender_type=(event.sender.sender_type or "user") if event.sender else "user",
                text=_text_from_content(raw_content),
                mentions_bot=mentioned,
                thread_id=msg.thread_id or "",
                message_type=msg.message_type or "text",
                file_key=file_key,
                file_name=file_name,
                parent_id=getattr(msg, "parent_id", "") or "",
            )
            on_message(message)

        dispatcher = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(handler)
            .build()
        )
        client = lark.ws.Client(self.app_id, self.app_secret, event_handler=dispatcher)
        self._client = client
        log.info("sdk_source_starting")
        client.start()  # 阻塞，内部自动重连

    def stop(self) -> None:  # SDK 未暴露 stop，靠进程退出
        pass


def build_event_source(settings):
    if settings.resolved_transport == "sdk":
        return SdkEventSource(settings.app_id, settings.app_secret)
    return CliEventSource(settings.lark_cli, settings.lark_profile, settings.event_key)
