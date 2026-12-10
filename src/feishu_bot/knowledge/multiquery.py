"""多查询检索：生成几条不同角度的问法，各自召回后融合。

出处：
- llama_index `retrievers/fusion_retriever.py:33-52`（num_queries=4，四种融合模式）
- langchain `retrievers/multi_query.py:49`（MultiQueryRetriever）

用户的问法和笔记写法常常对不上（「年假怎么请」vs「请假按半天」），
换几种说法各召回一次，并集比单条查询稳。
"""

from __future__ import annotations

from ..logging import get_logger

log = get_logger("multiquery")

EXPAND_PROMPT = (
    "把下面的问题改写成 {n} 个不同角度的检索问句，每行一个，不要编号，不要解释。"
    "要求：换用笔记里可能出现的说法（同义词、正式/口语、拆成子问题）。\n\n问题：{q}"
)


def expand(llm, question: str, n: int = 2) -> list[str]:
    """返回除原问题外的 n 条改写；失败返回空列表（不影响主流程）。"""
    if llm is None:
        return []
    try:
        reply = llm.chat(
            [{"role": "user", "content": EXPAND_PROMPT.format(n=n + 1, q=question)}],
            reasoning_effort="none",
            max_tokens=200,
        )
        raw = (reply.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("expand_failed", error=str(exc)[:100])
        return []

    out: list[str] = []
    for line in raw.splitlines():
        line = line.strip().lstrip("-•0123456789.、) ").strip()
        if not line or line == question or len(line) < 4:
            continue
        if line not in out:
            out.append(line[:120])
    return out[:n]
