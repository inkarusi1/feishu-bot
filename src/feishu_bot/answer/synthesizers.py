"""长文档合成策略：stuff / refine / tree。

对应 LlamaIndex `response_synthesizers/` 与 LangChain `combine_documents/` 的做法：
- stuff  ：装得下就一次给（我们现有的结构化作答）
- refine ：装不下但差得不多时，逐段在上一版答案上补充修正
- tree   ：差得远时，分段提炼（并发）再合并
单块超长时先二次切分（LangChain 在 reduce.py 里是直接报错的，我们做兜底）。
"""

from __future__ import annotations

import concurrent.futures

from ..logging import get_logger

log = get_logger("synth")

TOKEN_BUDGET = 8_000          # 单次喂给模型的 token 上限
CHAR_PER_TOKEN = 1.6          # 中文粗估


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHAR_PER_TOKEN)


def split_by_tokens(text: str, budget: int = TOKEN_BUDGET) -> list[str]:
    """按 token 预算切段；超长单段再按句号二次切。"""
    limit = int(budget * CHAR_PER_TOKEN)
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    buffer = ""
    for para in text.split("\n\n"):
        if len(para) > limit:
            sentences = para.replace("。", "。\n").splitlines()
            acc = ""
            for sentence in sentences:
                if len(acc) + len(sentence) > limit and acc:
                    pieces.append(acc)
                    acc = ""
                acc += sentence
            if acc:
                # 没有标点可切时硬切，保证每段不超限
                while len(acc) > limit:
                    pieces.append(acc[:limit])
                    acc = acc[limit:]
                if acc:
                    pieces.append(acc)
            continue
        if len(buffer) + len(para) > limit and buffer:
            pieces.append(buffer)
            buffer = ""
        buffer += ("\n\n" if buffer else "") + para
    if buffer:
        pieces.append(buffer)
    return [p for p in pieces if p.strip()]


def choose_strategy(text: str, budget: int = TOKEN_BUDGET) -> str:
    tokens = estimate_tokens(text)
    if tokens <= budget:
        return "stuff"
    if tokens <= budget * 3:
        return "refine"
    return "tree"


def refine(llm, question: str, text: str, budget: int = TOKEN_BUDGET) -> str:
    """逐段补充：每段在上一版答案基础上修订，保持连贯。"""
    segments = split_by_tokens(text, budget)
    answer = ""
    for index, segment in enumerate(segments, 1):
        prompt = (
            f"问题：{question}\n\n"
            + (f"已有回答（可能不完整）：\n{answer}\n\n" if answer else "")
            + f"新材料（第 {index}/{len(segments)} 段）：\n{segment}\n\n"
            "请输出修订后的完整回答：保留已有正确内容，补充新材料里的要点，"
            "不要重复、不要编造；材料没有的写进「不确定」。"
        )
        try:
            reply = llm.chat([{"role": "user", "content": prompt}], reasoning_effort="low")
            merged = (reply.content or "").strip()
            if merged:
                answer = merged
        except Exception as exc:  # noqa: BLE001
            log.warning("refine_step_failed", step=index, error=str(exc)[:120])
    return answer


def tree(llm, question: str, text: str, budget: int = TOKEN_BUDGET, workers: int = 2) -> str:
    """分段提炼（并发）→ 合并。"""
    segments = split_by_tokens(text, budget)
    if len(segments) <= 1:
        return ""

    def _map(segment: str) -> str:
        prompt = (
            f"问题：{question}\n\n"
            "从这段资料里提取与问题直接相关的要点，保留具体数字、命令、结论；"
            "没有相关内容就只回「无」。\n\n" + segment
        )
        try:
            reply = llm.chat([{"role": "user", "content": prompt}], reasoning_effort="low")
            return (reply.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("tree_map_failed", error=str(exc)[:120])
            return ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        partials = [p for p in pool.map(_map, segments) if p and p != "无"]
    if not partials:
        return ""

    merged = "\n\n".join(f"【第{i}段】\n{p}" for i, p in enumerate(partials, 1))
    prompt = (
        f"问题：{question}\n\n下面是分段精读的结果，请合并成一份完整回答：\n"
        "① 先给结论；② 按主题分节（背景/做法/关键数据/风险等），每节 2~4 句；"
        "③ 只用这些材料，材料没有的写进「不确定」。\n\n" + merged
    )
    try:
        reply = llm.chat([{"role": "user", "content": prompt}], reasoning_effort="low")
        return (reply.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        log.error("tree_reduce_failed", error=str(exc)[:160])
        return ""
