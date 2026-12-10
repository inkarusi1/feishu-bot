"""飞书聊天记录：按需拉取并落本地缓存，供 agent 的对话类工具查询。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from ..logging import get_logger

log = get_logger("feishu.history")

CN_TZ = timezone(timedelta(hours=8))


def _parse_body(body) -> str:
    if isinstance(body, str):
        text = body.strip()
        if text.startswith("<card>"):
            text = text[len("<card>"):].strip()
            text = text.replace("\n", " ").replace("  ", " ")
            return text[:300]
        try:
            body = json.loads(text)
        except json.JSONDecodeError:
            return text[:200]
    if not isinstance(body, dict):
        return ""
    content = body.get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return content[:200]
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])[:400]
        if "title" in content:
            return str(content["title"])[:200]
    return str(body.get("msg_type", ""))[:40]


def fetch_messages(cli, chat_id: str, days: int = 2, limit: int = 50,
                   bot_app_id: str = "") -> list[dict]:
    since = (datetime.now(CN_TZ) - timedelta(days=days)).astimezone(timezone.utc)
    payload = cli._run_as_user(
        ["im", "+chat-messages-list", "--chat-id", chat_id,
         "--start-time", since.strftime("%Y-%m-%dT%H:%M:%SZ"),
         "--page-size", str(min(limit, 50)), "--as", "user"],
        timeout=60,
    )
    data = payload.get("data") or {}
    items = data.get("messages") or data.get("items") or []
    out = []
    for item in items:
        raw_time = item.get("create_time")
        when = str(raw_time)[:16] if isinstance(raw_time, str) else ""
        try:
            ts = int(datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=CN_TZ).timestamp())
        except Exception:  # noqa: BLE001
            ts = 0
        sender_info = item.get("sender") or {}
        sender = str(sender_info.get("id", ""))[:24]
        text = _parse_body(item.get("content") or item.get("body"))
        if not text:
            continue
        role = "bot" if (bot_app_id and sender == bot_app_id) else "user"
        out.append({"chat_id": chat_id, "msg_id": item.get("message_id", ""),
                    "sender": sender, "text": text, "when": when, "ts": int(ts)})
    log.info("history_fetched", chat=chat_id[-6:], count=len(out))
    return out


def _ensure_table(store) -> None:
    with store._conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS im_messages ("
            " msg_id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, sender TEXT, text TEXT,"
            " ts INTEGER, when_label TEXT)")


def context_around(cli, chat_id: str, msg_id: str, before: int = 2, after: int = 2) -> list[dict]:
    """取某条消息前后各 N 条（用于「引用下面两条」这类定位）。"""
    import json as _json

    payload = cli._run_as_user(["im", "+messages-mget", "--message-id", msg_id, "--as", "user"], timeout=45)
    data = payload.get("data") or {}
    items = data.get("messages") or data.get("items") or []
    if not items:
        return []
    anchor_time = str(items[0].get("create_time") or "")
    if not anchor_time:
        return []
    page = cli._run_as_user(
        ["im", "+chat-messages-list", "--chat-id", chat_id,
         "--start-time", anchor_time.replace(" ", "T") + ":00Z",
         "--page-size", "30", "--as", "user"], timeout=60)
    msgs = (page.get("data") or {}).get("messages") or []
    if not msgs:
        return []
    index = next((i for i, m in enumerate(msgs) if m.get("message_id") == msg_id), None)
    if index is None:
        return []
    lo = max(0, index - before)
    hi = min(len(msgs), index + after + 1)
    out = []
    for m in msgs[lo:hi]:
        out.append({"message_id": m.get("message_id"), "when": str(m.get("create_time") or ""),
                    "text": _parse_body(m.get("content") or m.get("body"))})
    return out


def store_messages(store, messages: list[dict]) -> int:
    _ensure_table(store)
    with store._conn() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO im_messages(msg_id,chat_id,sender,text,ts,when_label)"
            " VALUES (?,?,?,?,?,?)",
            [(m["msg_id"], m["chat_id"], m["sender"], m["text"], m["ts"], m["when"]) for m in messages],
        )
    return len(messages)


def recent_messages(store, chat_id: str, days: int = 2, limit: int = 30) -> list[dict]:
    _ensure_table(store)
    cutoff = int((datetime.now(CN_TZ) - timedelta(days=days)).timestamp())
    with store._conn() as conn:
        rows = conn.execute(
            "SELECT text,when_label,ts FROM im_messages WHERE chat_id=? AND ts>=? ORDER BY ts ASC LIMIT ?",
            (chat_id, cutoff, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def search_messages(store, chat_id: str, query: str, limit: int = 8) -> list[dict]:
    _ensure_table(store)
    with store._conn() as conn:
        rows = conn.execute(
            "SELECT text,when_label FROM im_messages WHERE chat_id=? AND text LIKE ? ORDER BY ts DESC LIMIT ?",
            (chat_id, f"%{query}%", limit),
        ).fetchall()
    return [dict(r) for r in rows]
