"""给每个小节生成「它能回答的问题」，写进 chunk.ctx，提升召回（QuestionsAnsweredExtractor 思路）。

用法：FEISHU_BOT_LOG_LEVEL=ERROR ./.venv/bin/python tools_gen_questions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from feishu_bot.answer.llm import build_llm          # noqa: E402
from feishu_bot.config import Settings              # noqa: E402
from feishu_bot.logging import setup                # noqa: E402
from feishu_bot.knowledge.store import Store        # noqa: E402

PROMPT = """从下面这段笔记里，生成 2 个「这段话能回答的问题」，用用户会问的口吻，每行一个，不要编号。
只要问题，不要答案。

标题：{heading}
正文：{body}"""


def main() -> int:
    settings = Settings()
    setup("ERROR", log_file=None)
    store = Store(settings.db_path)
    llm = build_llm(settings)
    chunks = store.load_chunks()

    sections: dict[tuple[str, str], list] = {}
    for chunk in chunks:
        sections.setdefault((chunk.doc_token, chunk.heading_path), []).append(chunk)

    updated = 0
    for (doc_token, heading), group in sections.items():
        body = "\n".join(c.text for c in group)[:1200]
        if len(body) < 60:
            continue
        try:
            reply = llm.chat([{"role": "user", "content": PROMPT.format(heading=heading or "正文", body=body)}],
                             reasoning_effort="none", max_tokens=160)
            questions = [ln.strip(" -、0123456789.") for ln in (reply.content or "").splitlines()]
            questions = [q for q in questions if 4 <= len(q) <= 60][:2]
        except Exception as exc:  # noqa: BLE001
            print("skip", heading[:30], str(exc)[:80])
            continue
        if not questions:
            continue
        extra = "可回答问题：" + " / ".join(questions)
        for chunk in group:
            ctx = chunk.ctx or ""
            if "可回答问题：" in ctx:
                ctx = ctx.split("可回答问题：")[0].strip()
            chunk.ctx = (ctx + " " + extra).strip()
            updated += 1

    store.save_chunks(chunks)
    print(f"updated {updated} chunks in {len(sections)} sections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
