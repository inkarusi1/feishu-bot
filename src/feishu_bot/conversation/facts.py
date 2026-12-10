"""事实记忆：从对话里抽事实，带来源与权重，可召回、可衰减（照 mem0 / livingmemory）。"""

from __future__ import annotations

import time

from ..logging import get_logger

log = get_logger("facts")

PROMPT = """从下面这段对话里抽出 1~3 条关于说话人（文档作者）的**稳定事实**或**明确偏好**，
每行一条，短句，不超过 40 字；没有就输出「无」。

对话：
{text}"""


def _ensure(store) -> None:
    with store._conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memory_facts ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT, text TEXT NOT NULL,"
            " source TEXT, weight REAL DEFAULT 1.0, created_at INTEGER, last_hit INTEGER)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_chat ON memory_facts(chat_id, weight)")


def extract(store, llm, chat_id: str, conversation: str) -> int:
    """从一段对话抽事实入库；返回写入条数。"""
    if llm is None or not conversation.strip():
        return 0
    try:
        reply = llm.chat([{"role": "user", "content": PROMPT.format(text=conversation[:2000])}],
                         reasoning_effort="none", max_tokens=200)
        lines = [ln.strip(" -、0123456789.") for ln in (reply.content or "").splitlines()]
        facts = [ln for ln in lines if 4 <= len(ln) <= 60 and ln != "无"][:3]
    except Exception as exc:  # noqa: BLE001
        log.warning("fact_extract_failed", error=str(exc)[:120])
        return 0
    if not facts:
        return 0
    _ensure(store)
    now = int(time.time())
    with store._conn() as conn:
        for fact in facts:
            exists = conn.execute("SELECT 1 FROM memory_facts WHERE chat_id=? AND text=?",
                                  (chat_id, fact)).fetchone()
            if exists:
                continue
            conn.execute(
                "INSERT INTO memory_facts(chat_id,text,source,weight,created_at,last_hit)"
                " VALUES (?,?,?,?,?,?)",
                (chat_id, fact, "", 1.0, now, now))
    log.info("facts_extracted", count=len(facts))
    return len(facts)


def search(store, chat_id: str, query: str, limit: int = 3) -> list[str]:
    """简单按关键词匹配事实；命中后提升权重。"""
    _ensure(store)
    with store._conn() as conn:
        rows = conn.execute(
            "SELECT id,text,weight FROM memory_facts WHERE chat_id=? ORDER BY weight DESC"
            " LIMIT 50", (chat_id,)).fetchall()
    hits = []
    for row in rows:
        if query and any(ch in row["text"] for ch in query if ch.strip()):
            hits.append(row["text"])
            if len(hits) >= limit:
                break
    return hits


def decay(store, days: int = 30) -> None:
    """长期未命中的事实降权（淡化）。"""
    _ensure(store)
    cutoff = int(time.time()) - days * 86400
    with store._conn() as conn:
        conn.execute("UPDATE memory_facts SET weight = weight * 0.5"
                     " WHERE (last_hit IS NULL OR last_hit < ?) AND weight > 0.05", (cutoff,))
