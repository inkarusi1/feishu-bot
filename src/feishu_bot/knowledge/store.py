"""SQLite 持久化：文档、切块、话题、对话、问答日志、反馈、未答问题。"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .chunker import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    token TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    chars INTEGER NOT NULL DEFAULT 0,
    modified_at TEXT NOT NULL DEFAULT '',
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_token TEXT NOT NULL REFERENCES docs(token) ON DELETE CASCADE,
    doc_title TEXT NOT NULL,
    doc_url TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    ctx TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_token);

CREATE TABLE IF NOT EXISTS topics (
    topic_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    last_active_at TEXT NOT NULL,
    closed_at TEXT,
    state TEXT NOT NULL DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS idx_topics_chat ON topics(chat_id, state);

CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    topic_id INTEGER,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_chat ON memory(chat_id, id DESC);

CREATE TABLE IF NOT EXISTS qa_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    score REAL NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    retrieval_ms INTEGER NOT NULL DEFAULT 0,
    llm_ms INTEGER NOT NULL DEFAULT 0,
    message_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    emoji TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS unresolved (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    asker TEXT NOT NULL,
    question TEXT NOT NULL,
    created_at TEXT NOT NULL,
    delivered_at TEXT
);

CREATE TABLE IF NOT EXISTS request_trace (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    route TEXT,
    steps_json TEXT,
    step_count INTEGER,
    elapsed_ms INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS routing_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    rule TEXT,
    strategy TEXT,
    path TEXT,
    level TEXT,
    confidence REAL,
    reason TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seen_messages (
    message_id TEXT PRIMARY KEY,
    seen_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            # 兼容旧库：缺列时补上（SQLite 不支持 IF NOT EXISTS 加列）
            chunk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "ctx" not in chunk_cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN ctx TEXT NOT NULL DEFAULT ''")
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(qa_log)")}
            for column in ("retrieval_ms", "llm_ms"):
                if column not in cols:
                    conn.execute(f"ALTER TABLE qa_log ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")

    # ---------- 索引 ----------
    def replace_index(self, docs: list[dict], chunks: list[Chunk]) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM docs")
            conn.executemany(
                "INSERT INTO docs(token,title,url,chars,modified_at,fetched_at) VALUES (?,?,?,?,?,?)",
                [(d["token"], d["title"], d["url"], d["chars"], d.get("modified_at", ""), _now()) for d in docs],
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(chunks)")}
            if "ctx" not in cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN ctx TEXT NOT NULL DEFAULT ''")
            conn.executemany(
                "INSERT INTO chunks(doc_token,doc_title,doc_url,heading_path,text,ordinal,ctx)"
                " VALUES (?,?,?,?,?,?,?)",
                [(c.doc_token, c.doc_title, c.doc_url, c.heading_path, c.text, c.ordinal, c.ctx)
                 for c in chunks],
            )

    def load_chunks(self) -> list[Chunk]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT doc_token,doc_title,doc_url,heading_path,text,ordinal,ctx"
                " FROM chunks ORDER BY doc_token, ordinal"
            ).fetchall()
        return [Chunk(r["doc_token"], r["doc_title"], r["doc_url"], r["heading_path"],
                      r["text"], r["ordinal"], r["ctx"] or "") for r in rows]

    def save_chunks(self, chunks: list[Chunk]) -> int:
        """只更新 ctx（用于问题生成），不动其他字段。"""
        with self._conn() as conn:
            rows = [(c.ctx, c.doc_token, c.heading_path, c.ordinal) for c in chunks]
            conn.executemany(
                "UPDATE chunks SET ctx=? WHERE doc_token=? AND heading_path=? AND ordinal=?",
                rows,
            )
        return len(rows)

    def list_docs(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT token,title,chars,modified_at FROM docs ORDER BY chars DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._conn() as conn:
            docs = conn.execute("SELECT COUNT(*) n FROM docs").fetchone()["n"]
            chunks = conn.execute("SELECT COUNT(*) n FROM chunks").fetchone()["n"]
            chars = conn.execute("SELECT COALESCE(SUM(chars),0) n FROM docs").fetchone()["n"]
            qa = conn.execute("SELECT COUNT(*) n FROM qa_log").fetchone()["n"]
            bad = conn.execute("SELECT COUNT(*) n FROM unresolved").fetchone()["n"]
        return {"docs": docs, "chunks": chunks, "chars": chars, "qa": qa, "unresolved": bad}

    def search_turns(self, query: str, limit: int = 3) -> list[tuple[str, str]]:
        """在历史对话里做简单检索（先按关键词 LIKE，够用且零依赖）。"""
        terms = [t for t in (query or "").split() if len(t) >= 2][:4] or [query[:20]]
        clauses = " OR ".join("content LIKE ?" for _ in terms)
        params = [f"%{t}%" for t in terms]
        with self._conn() as conn:
            try:
                rows = conn.execute(
                    f"SELECT role, content FROM turns WHERE {clauses} ORDER BY id DESC LIMIT ?",
                    (*params, limit),
                ).fetchall()
            except sqlite3.Error:
                return []
        return [(row["role"], row["content"]) for row in rows]

    def log_trace(self, question: str, route: str, trace: list[dict], elapsed_ms: int) -> None:
        import json as _json

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO request_trace(question,route,steps_json,step_count,elapsed_ms,created_at)"
                " VALUES (?,?,?,?,?,?)",
                (question[:200], route, _json.dumps(trace, ensure_ascii=False)[:8000],
                 len(trace), elapsed_ms, _now()),
            )

    def log_routing(self, question: str, rule: str, strategy: str, path: str,
                    level: str, confidence: float, reason: str, latency_ms: int = 0) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO routing_log(question,rule,strategy,path,level,confidence,reason,latency_ms,created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (question[:200], rule, strategy, path, level, float(confidence), reason[:80], latency_ms, _now()),
            )

    def mark_seen(self, message_id: str) -> bool:
        """返回 True 表示首次见到；False 表示重复（飞书 at-least-once 投递）。"""
        with self._conn() as conn:
            try:
                conn.execute("INSERT INTO seen_messages(message_id, seen_at) VALUES (?,?)",
                             (message_id, _now()))
            except sqlite3.IntegrityError:
                return False
        return True

    def get_setting(self, key: str, default: str = "") -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO settings(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    # ---------- 话题 ----------
    def current_topic(self, chat_id: str) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM topics WHERE chat_id=? AND state='open' ORDER BY topic_id DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
        return dict(row) if row else None

    def open_topic(self, chat_id: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO topics(chat_id,started_at,last_active_at,state) VALUES (?,?,?,'open')",
                (chat_id, _now(), _now()),
            )
            return int(cur.lastrowid)

    def touch_topic(self, topic_id: int) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE topics SET last_active_at=? WHERE topic_id=?", (_now(), topic_id))

    def close_topic(self, topic_id: int) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE topics SET state='closed', closed_at=? WHERE topic_id=?", (_now(), topic_id))

    # ---------- 对话 ----------
    def add_turn(self, chat_id: str, topic_id: int | None, role: str, content: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO memory(chat_id,topic_id,role,content,created_at) VALUES (?,?,?,?,?)",
                (chat_id, topic_id, role, content[:2000], _now()),
            )
            conn.execute(
                "DELETE FROM memory WHERE chat_id=? AND id NOT IN"
                " (SELECT id FROM memory WHERE chat_id=? ORDER BY id DESC LIMIT 60)",
                (chat_id, chat_id),
            )

    def recent_turns(self, chat_id: str, limit: int = 8) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role,content FROM memory WHERE chat_id=? ORDER BY id DESC LIMIT ?",
                (chat_id, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---------- 问答与反馈 ----------
    def log_qa(
        self,
        *,
        chat_id: str,
        question: str,
        answer: str,
        sources: list[str],
        score: float,
        latency_ms: int,
        message_id: str,
        retrieval_ms: int = 0,
        llm_ms: int = 0,
    ) -> None:
        import json

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO qa_log(chat_id,question,answer,sources,score,latency_ms,"
                "retrieval_ms,llm_ms,message_id,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (chat_id, question[:1000], answer[:4000], json.dumps(sources, ensure_ascii=False),
                 score, latency_ms, retrieval_ms, llm_ms, message_id, _now()),
            )

    def add_unresolved(self, chat_id: str, asker: str, question: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO unresolved(chat_id,asker,question,created_at) VALUES (?,?,?,?)",
                (chat_id, asker, question[:500], _now()),
            )

    def pending_unresolved(self, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM unresolved WHERE delivered_at IS NULL ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_unresolved_delivered(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._conn() as conn:
            conn.executemany("UPDATE unresolved SET delivered_at=? WHERE id=?", [(_now(), i) for i in ids])

    def add_feedback(self, message_id: str, chat_id: str, emoji: str, user_id: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO feedback(message_id,chat_id,emoji,user_id,created_at) VALUES (?,?,?,?,?)",
                (message_id, chat_id, emoji, user_id, _now()),
            )
