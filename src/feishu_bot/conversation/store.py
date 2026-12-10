"""对话状态：轮次、摘要、指代解析所需的编号信息。

设计参考：
- llama_index `memory/chat_summary_memory_buffer.py:26-48`（token_limit=2000，超限迭代摘要）
- openai-agents `memory/session.py:81-101`（按 limit 回放历史）
"""

from __future__ import annotations

import re

from ..logging import get_logger
from ..knowledge.store import Store

log = get_logger("conversation")

RECENT_TURNS = 6
MAX_CONTEXT_CHARS = 2000
SUMMARY_CHARS = 500
SUMMARIZE_AFTER_TURNS = 10

ORDINAL_RE = re.compile(r"第\s*([一二三四五六七八九十\d]+)\s*(?:个)?\s*(?:问题|问|条|个)")
CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _ensure_tables(store: Store) -> None:
    with store._conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chat_memory ("
            " chat_id TEXT PRIMARY KEY, summary TEXT NOT NULL, upto_id INTEGER NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS turn_index ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, turn_no INTEGER NOT NULL,"
            " question TEXT NOT NULL, answer_head TEXT NOT NULL, created_at TEXT NOT NULL)"
        )


def record_turn(store: Store, chat_id: str, question: str, answer_head: str) -> int:
    _ensure_tables(store)
    with store._conn() as conn:
        row = conn.execute("SELECT COALESCE(MAX(turn_no), 0) FROM turn_index WHERE chat_id=?",
                           (chat_id,)).fetchone()
        turn_no = int(row[0]) + 1
        conn.execute(
            "INSERT INTO turn_index(chat_id,turn_no,question,answer_head,created_at) VALUES (?,?,?,?,datetime('now'))",
            (chat_id, turn_no, question[:300], answer_head[:200]),
        )
    return turn_no


def list_turns(store: Store, chat_id: str, limit: int = 20) -> list[dict]:
    _ensure_tables(store)
    with store._conn() as conn:
        rows = conn.execute(
            "SELECT turn_no,question,answer_head,created_at FROM turn_index WHERE chat_id=? ORDER BY turn_no DESC LIMIT ?",
            (chat_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_summary(store: Store, chat_id: str) -> str:
    _ensure_tables(store)
    with store._conn() as conn:
        row = conn.execute("SELECT summary FROM chat_memory WHERE chat_id=?", (chat_id,)).fetchone()
    return row["summary"] if row else ""


def save_summary(store: Store, chat_id: str, summary: str) -> None:
    _ensure_tables(store)
    with store._conn() as conn:
        conn.execute(
            "INSERT INTO chat_memory(chat_id,summary,upto_id,updated_at) VALUES (?,?,?,datetime('now'))"
            " ON CONFLICT(chat_id) DO UPDATE SET summary=excluded.summary,"
            " upto_id=excluded.upto_id, updated_at=excluded.updated_at",
            (chat_id, summary[:SUMMARY_CHARS], len(summary)),
        )


def parse_ordinal(question: str) -> int | None:
    match = ORDINAL_RE.search(question or "")
    if not match:
        return None
    raw = match.group(1)
    return int(raw) if raw.isdigit() else CN_NUM.get(raw)
