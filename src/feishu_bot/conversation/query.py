"""回答「关于对话本身」的问题：问了几轮、昨天聊了什么、关于 X 聊过什么。

这类问题不该去检索笔记（会给出无关来源），应查我们自己的对话记录。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from ..logging import get_logger
from .store import list_turns

log = get_logger("conversation.query")

CN_TZ = timezone(timedelta(hours=8))

COUNT_RE = re.compile(r"(几|多少)\s*(个|条|轮)?\s*(问题|轮次|次|条)")
WHEN_RE = re.compile(r"(今天|昨天|前天|最近|这周|上周)")
ABOUT_RE = re.compile(r"关于\s*([^\s，。？?]{2,20})\s*(?:的)?\s*(?:聊天|对话|问题|内容)?")


def _day_range(word: str) -> tuple[datetime, datetime]:
    now = datetime.now(CN_TZ)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if word == "今天":
        return today, now
    if word == "昨天":
        return today - timedelta(days=1), today
    if word == "前天":
        return today - timedelta(days=2), today - timedelta(days=1)
    if word == "上周":
        return today - timedelta(days=7), today
    return today - timedelta(days=1), now


def _turn_time(raw: str) -> datetime | None:
    try:
        return datetime.fromisoformat(raw).replace(tzinfo=timezone.utc).astimezone(CN_TZ)
    except Exception:  # noqa: BLE001
        return None


def answer_conversation_query(question: str, store, chat_id: str) -> dict | None:
    """命中对话类问题时返回 {text, kind}，否则 None。"""
    text = (question or "").strip()
    if not text:
        return None

    turns = list_turns(store, chat_id, limit=50)
    when = WHEN_RE.search(text)
    about = ABOUT_RE.search(text)
    is_count = bool(COUNT_RE.search(text)) and any(k in text for k in ("问", "聊", "说"))
    is_history = bool(when or about) and any(k in text for k in ("聊", "问", "对话", "记录", "内容"))

    if not (is_count or is_history):
        return None

    if when:
        start, end = _day_range(when.group(1))
        chosen = [t for t in turns
                  if (t.get("created_at") and (dt := _turn_time(t["created_at"])) and start <= dt < end)]
        label = when.group(1)
    else:
        chosen = turns
        label = ""

    if about:
        keyword = about.group(1)
        chosen = [t for t in chosen if keyword in t["question"]]

    if is_count and not chosen:
        return {"kind": "count", "text": f"我这边没有{label}的对话记录。", "count": 0}
    if is_count:
        lines = "\n".join(f"{i}. {t['question'][:40]}" for i, t in enumerate(chosen[-10:], 1))
        return {"kind": "count", "count": len(chosen),
                "text": f"{label + '我这边记录到' if label else '我这边一共记录到'} {len(chosen)} 个问题。\n\n"
                        f"{lines}"}

    if chosen:
        lines = "\n".join(
            f"{i}. {t['question'][:50]}" for i, t in enumerate(chosen[-10:], 1))
        head = f"{label}我们聊过 {len(chosen)} 个问题：" if label else f"我这边记录到 {len(chosen)} 个问题："
        return {"kind": "history", "count": len(chosen),
                "text": head + "\n\n" + lines + "\n\n（说明：只包含本机器人记录过的对话，更早的聊天我这边没有留存。）"}

    return {"kind": "history", "count": 0,
            "text": f"我这边没有{label or ''}的对话记录。我只能看到本机器人参与过的对话，更早的聊天没有留存。"}
