"""历史消息检索：把对话消息当语料，用 BM25 查（零新依赖）。

参考 mem0 `search(top_k, threshold)`、llama_index `VectorMemory`、adk `search_memory`
——通用做法是「对话历史建索引，按查询检索」，而不是猜「哪几条」。
"""

from __future__ import annotations

import jieba

from ..logging import get_logger

log = get_logger("memory_search")

_CACHE: dict[str, tuple[int, object, list[dict]]] = {}


def _tokens(text: str) -> list[str]:
    return [w for w in jieba.lcut(text or "") if w.strip()]


def search(store, chat_id: str, query: str, limit: int = 5) -> list[dict]:
    import bm25s

    with store._conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM im_messages WHERE chat_id=?",
                             (chat_id,)).fetchone()[0]
        rows = conn.execute(
            "SELECT msg_id,text,when_label,ts FROM im_messages WHERE chat_id=? ORDER BY ts",
            (chat_id,),
        ).fetchall()
    if not rows:
        return []

    cached = _CACHE.get(chat_id)
    if not cached or cached[0] != total:
        corpus = [dict(r) for r in rows]
        docs = [_tokens(item["text"]) for item in corpus]
        retriever = bm25s.BM25()
        retriever.index(docs)
        _CACHE[chat_id] = (total, retriever, corpus)
    else:
        _, retriever, corpus = cached

    tokens = _tokens(query)
    if not tokens:
        return []
    try:
        results, scores = retriever.retrieve([tokens], k=min(limit, len(corpus)))
    except Exception as exc:  # noqa: BLE001
        log.warning("memory_search_failed", error=str(exc)[:120])
        return []

    out = []
    for idx, score in zip(results[0], scores[0]):
        item = corpus[int(idx)]
        out.append({"when": item.get("when_label", ""), "text": item.get("text", ""),
                    "score": float(score)})
    return out
