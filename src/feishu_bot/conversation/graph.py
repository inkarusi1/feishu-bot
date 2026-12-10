"""对话图：把消息按 parent / root / thread 关系存起来，按预算展开成上下文。

参考 openai-agents `memory/session.py:78-101`（回放整段对话，由模型自己解析指代）
与飞书消息模型自带 `root_id / parent_id / thread_id`（oapi-sdk `im/v1/model/message.py:13-15`）。
"""

from __future__ import annotations

from ..logging import get_logger

log = get_logger("conversation.graph")

MAX_NODES = 8


def _ensure(store) -> None:
    with store._conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS conv_nodes ("
            " msg_id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, root_id TEXT, parent_id TEXT,"
            " thread_id TEXT, sender TEXT, kind TEXT, text TEXT, ts INTEGER)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_chat ON conv_nodes(chat_id, ts)")


def add_node(store, *, msg_id: str, chat_id: str, root_id: str = "", parent_id: str = "",
             thread_id: str = "", sender: str = "", kind: str = "text",
             text: str = "", ts: int = 0) -> None:
    _ensure(store)
    with store._conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO conv_nodes(msg_id,chat_id,root_id,parent_id,thread_id,sender,kind,text,ts)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (msg_id, chat_id, root_id, parent_id, thread_id, sender, kind, text[:4000], ts),
        )


def expand(store, chat_id: str, msg_id: str, budget: int = MAX_NODES) -> list[dict]:
    """展开：当前消息 → 引用链 → 同话题链，最多 budget 条。"""
    _ensure(store)
    with store._conn() as conn:
        node = conn.execute("SELECT * FROM conv_nodes WHERE msg_id=?", (msg_id,)).fetchone()
        if not node:
            return []
        rows: dict[str, dict] = {node["msg_id"]: dict(node)}
        # 引用链
        parent = node["parent_id"]
        hops = 0
        while parent and len(rows) < budget and hops < 3:
            with store._conn() as c2:
                parent_row = c2.execute("SELECT * FROM conv_nodes WHERE msg_id=?", (parent,)).fetchone()
            if not parent_row or parent_row["msg_id"] in rows:
                break
            rows[parent_row["msg_id"]] = dict(parent_row)
            parent = parent_row["parent_id"]
            hops += 1
        # 同话题链
        root = node["root_id"] or node["thread_id"]
        if root:
            with store._conn() as c3:
                siblings = c3.execute(
                    "SELECT * FROM conv_nodes WHERE chat_id=? AND (root_id=? OR thread_id=?)"
                    " ORDER BY ts DESC LIMIT ?",
                    (chat_id, root, root, budget),
                ).fetchall()
            for sibling in siblings:
                if len(rows) >= budget:
                    break
                rows.setdefault(sibling["msg_id"], dict(sibling))
    return sorted(rows.values(), key=lambda r: r.get("ts") or 0)


def render(nodes: list[dict]) -> str:
    if not nodes:
        return ""
    lines = []
    for node in nodes:
        who = "你" if node.get("sender") == "user" else "我"
        lines.append(f"[{who}] {str(node.get('text') or '')[:300]}")
    return "\n".join(lines)
