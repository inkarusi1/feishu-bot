"""消息规范化：把任意飞书消息类型转成「内容块」，缺失也不整条拒答。

参考：
- LangBot `platform/sources/lark.py:669-745`（按类型分发到提取器，post 遍历元素）
- deepagents `middleware/unsupported_content.py:28-45`（能力不支持的块替换为文字，而非拒答）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..logging import get_logger

log = get_logger("envelope")

TEXT_TYPES = ("text", "post")
MEDIA_TYPES = ("image", "file", "audio", "media")


@dataclass(slots=True)
class Block:
    type: str                 # text | image | file | unknown
    text: str = ""
    key: str = ""             # image_key / file_key
    name: str = ""


@dataclass(slots=True)
class Envelope:
    text: str = ""
    blocks: list[Block] = field(default_factory=list)
    quote: str = ""
    forward: str = ""
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        """拼成给下游的文本（保持顺序与标注）。"""
        parts = [self.text.strip()] if self.text.strip() else []
        if self.quote:
            parts.append(f"【引用的消息】\n{self.quote}")
        if self.forward:
            parts.append(f"【转发的消息】\n{self.forward}")
        for index, block in enumerate(self.blocks, 1):
            if block.type == "text" and block.text:
                parts.append(block.text)
            elif block.type == "image":
                parts.append(f"【图片{index}】{block.text or '（已下载，未解析）'}")
            elif block.type == "file":
                parts.append(f"【文件{index}：{block.name or block.key[:8]}】{block.text}")
        if self.notes:
            parts.append("【读取说明】" + "；".join(self.notes))
        return "\n\n".join(p for p in parts if p)


MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
BRACKET_IMAGE = re.compile(r"\[Image:\s*(img_[\w-]+)\]")
BRACKET_FILE = re.compile(r"\[File:\s*([^\]]+)\]")


def parse_markdown_images(text: str) -> tuple[str, list[str]]:
    """lark-cli 把富文本转成 markdown：![Image](img_v3_xxx)。"""
    keys = [m.group(2) for m in MD_IMAGE.finditer(text or "")]
    cleaned = MD_IMAGE.sub("", text or "").strip()
    return cleaned, keys


def parse_post(content: str) -> tuple[str, list[str]]:
    """飞书富文本：{"title":..., "content":[[{"tag":"text","text":".."},{"tag":"img","image_key":".."}]]}"""
    text_parts: list[str] = []
    image_keys: list[str] = []
    try:
        payload = json.loads(content)
    except Exception:  # noqa: BLE001
        return content[:500], image_keys
    if payload.get("title"):
        text_parts.append(str(payload["title"]))
    for paragraph in payload.get("content") or []:
        if not isinstance(paragraph, list):
            continue
        for element in paragraph:
            tag = element.get("tag")
            if tag in ("text", "a", "md"):
                text_parts.append(str(element.get("text") or element.get("href") or ""))
            elif tag == "at":
                text_parts.append("@" + str(element.get("user_name") or element.get("user_id", "")))
            elif tag == "img":
                image_keys.append(str(element.get("image_key", "")))
            elif tag == "media":
                text_parts.append("【视频】")
    return "".join(text_parts).strip(), [k for k in image_keys if k]


def build(message, cli=None) -> Envelope:
    """从 Message 构造 Envelope；尽量取全，取不到的记 notes。"""
    envelope = Envelope(text=(message.text or "").strip())
    msg_type = message.message_type or "text"

    log.info("envelope_build", msg_type=msg_type,
             content_head=str(getattr(message, "raw", {}).get("content", ""))[:120],
             parent=bool(getattr(message, "parent_id", "")))
    if msg_type == "post":
        raw_content = str(getattr(message, "raw", {}).get("content") or message.text or "")
        if raw_content.lstrip().startswith("{"):
            text, image_keys = parse_post(raw_content)
        else:
            text, image_keys = parse_markdown_images(raw_content)
        if text:
            envelope.text = text
        envelope.blocks.extend(Block("image", key=k) for k in image_keys)
        if not image_keys and not text:
            envelope.notes.append("富文本内容未解析出来")
    elif msg_type == "image":
        key = message.file_key or ""
        if not key:
            raw_content = str(getattr(message, "raw", {}).get("content") or message.text or "")
            found = BRACKET_IMAGE.search(raw_content) or MD_IMAGE.search(raw_content)
            key = found.group(1) if found else ""
        envelope.blocks.append(Block("image", key=key))
        if not key:
            envelope.notes.append("图片消息里没找到 image_key")
    elif msg_type == "file":
        key = message.file_key or ""
        name = message.file_name or ""
        if not key:
            raw_content = str(getattr(message, "raw", {}).get("content") or message.text or "")
            found = BRACKET_FILE.search(raw_content)
            if found:
                name = name or found.group(1).strip()
                if name.startswith("file_"):
                    key, name = name, ""
        envelope.blocks.append(Block("file", key=key, name=name))
        if not key:
            envelope.notes.append(f"文件「{name or '未命名'}」没拿到下载标识，暂时读不到内容")
    elif msg_type in ("audio", "media"):
        envelope.notes.append(f"{msg_type} 暂不能直接理解，如有文字描述请一并发来")

    # 引用
    parent_id = getattr(message, "parent_id", "")
    if not parent_id:
        raw = getattr(message, "raw", {}) or {}
        root = str(raw.get("root_id") or "")
        if root and root != getattr(message, "message_id", ""):
            parent_id = root
    log.info("quote_lookup", parent_id=parent_id[:24], has_cli=cli is not None,
             msg_type=getattr(message, "message_type", ""))
    def _clean_quoted(text: str) -> str:
        """去掉我们自己消息里的过程面板/来源块，只保留正文。"""
        body = re.sub(r"▶?\s*查看检索过程[\s\S]*?(?=\n\n|$)", "", text or "")
        body = re.split(r"\n来源：", body)[0]
        body = re.sub(r"\n{2,}", "\n", body).strip()
        return body

    if parent_id and cli is not None:
        try:
            quoted = cli.get_message(parent_id)
            log.info("quote_fetched", chars=len(quoted or ""),
                     head=(quoted or "")[:80].replace("\n", " "))
            if quoted:
                cleaned = _clean_quoted(quoted)
                envelope.quote = (cleaned or quoted)[:800]
            else:
                envelope.notes.append("引用的消息内容为空（可能是卡片/转发类型）")
        except Exception as exc:  # noqa: BLE001
            log.warning("quote_fetch_failed", error=str(exc)[:100])
            envelope.notes.append("引用的消息没读到")

    # 合并转发
    if msg_type in ("merge_forward", "forward") and cli is not None:
        try:
            forwarded = cli.get_message(message.message_id)
            if forwarded:
                envelope.forward = forwarded[:1500]
        except Exception as exc:  # noqa: BLE001
            log.warning("forward_fetch_failed", error=str(exc)[:100])
            envelope.notes.append("转发内容没读到")

    return envelope
