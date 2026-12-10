"""把对话历史组织成注入用的文本块（pipeline 与 agent 共用同一份）。"""

from __future__ import annotations

from .store import (MAX_CONTEXT_CHARS, RECENT_TURNS, SUMMARIZE_AFTER_TURNS,
                    get_summary, list_turns, save_summary)


def build_context_block(store, chat_id: str, llm=None) -> str:
    """返回「对话摘要 + 最近若干轮」的文本块；过长时先摘要再裁剪。"""
    turns = list_turns(store, chat_id, limit=20)
    summary = get_summary(store, chat_id)

    if llm is not None and len(turns) > SUMMARIZE_AFTER_TURNS:
        older = turns[:-RECENT_TURNS]
        recent = turns[-RECENT_TURNS:]
        try:
            lines = "\n".join(f"Q{t['turn_no']}: {t['question']} → {t['answer_head']}" for t in older)
            reply = llm.chat([{"role": "user", "content": (
                "把下面这些历史问答压缩成 300 字以内的摘要，保留主题、结论、关键数字；只输出摘要。\n\n"
                + (summary + "\n" if summary else "") + lines
            )}], reasoning_effort="none", max_tokens=400)
            new_summary = (reply.content or "").strip()
            if new_summary:
                save_summary(store, chat_id, new_summary)
                summary = new_summary
                turns = recent
        except Exception:  # noqa: BLE001
            pass

    from .graph import expand, render

    graph_block = ""

    blocks: list[str] = []
    try:
        with store._conn() as conn:
            recent = conn.execute(
                "SELECT msg_id, parent_id, root_id, thread_id FROM conv_nodes"
                " WHERE chat_id=? ORDER BY ts DESC LIMIT 1", (chat_id,)).fetchone()
        if recent:
            nodes = expand(store, chat_id, recent["msg_id"], budget=6)
            graph_block = render(nodes)
    except Exception:  # noqa: BLE001
        graph_block = ""
    if summary:
        blocks.append(f"[对话摘要]\n{summary}")
    if turns:
        recent = turns[-RECENT_TURNS:]
        lines = [f"Q{t['turn_no']}: {t['question']}\nA: {t['answer_head']}" for t in recent]
        blocks.append("[最近对话]\n" + "\n".join(lines))

    if graph_block:
        blocks.append("[对话图（含引用/话题链）]\n" + graph_block)

    text = "\n\n".join(blocks)
    if len(text) > MAX_CONTEXT_CHARS:
        text = text[-MAX_CONTEXT_CHARS:]
    return text


def format_turns_for_prompt(store, chat_id: str, limit: int = 8) -> str:
    """给「第 N 个问题」类指代用的编号清单。"""
    turns = list_turns(store, chat_id, limit=limit)
    return "\n".join(f"{t['turn_no']}. {t['question']}" for t in turns)
