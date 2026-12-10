"""后置引用归因：答案生成后再给句子补来源编号。

参考 LlamaIndex `CitationQueryEngine`：引用不依赖模型自觉标注，
而是把答案句子与来源做匹配后由代码补上。
"""

from __future__ import annotations

import re

from ..logging import get_logger

log = get_logger("attribution")

SENT_SPLIT = re.compile(r"(?<=[。！？\n])")
HAS_CITE = re.compile(r"\[来源\d+\]|\[[0-9]{1,2}\]")


def _terms(text: str) -> set[str]:
    from ..knowledge.retriever import content_terms

    return set(content_terms(text or ""))


def attach(body: str, sources: list[str], limit_per_sentence: int = 1) -> tuple[str, list[str]]:
    """给没有引用的句子补 `（[来源n](url)）`；返回 (新正文, 实际用到的来源)。"""
    if not body or not sources:
        return body, sources

    labels = []
    for item in sources:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            labels.append((str(item[0]), str(item[1])))
            continue
        match = re.match(r"\[(.+?)\]\((https?://[^)]+)\)", str(item))
        if match:
            labels.append((match.group(1), match.group(2)))
    if not labels:
        return body, sources

    label_terms = [(label, _terms(label)) for label, _url in labels]
    used: set[int] = set()
    out: list[str] = []

    for chunk in SENT_SPLIT.split(body):
        if not chunk.strip() or HAS_CITE.search(chunk) or chunk.strip().startswith("|"):
            out.append(chunk)
            continue
        terms = _terms(chunk)
        if not terms:
            out.append(chunk)
            continue
        best_index, best_score = -1, 0.0
        for index, (_label, terms_of_label) in enumerate(label_terms):
            if not terms_of_label:
                continue
            score = len(terms & terms_of_label) / max(1, len(terms) or 1)
            if score > best_score:
                best_index, best_score = index, score
        if best_index >= 0 and best_score >= 0.2:
            url = labels[best_index][1]
            used.add(best_index + 1)
            body_chunk = re.sub(r"（《[^》]{1,40}》[^）]{0,80}）", "", chunk.rstrip("\n"))
            body_chunk = body_chunk.replace("。。", "。").replace("））", "）")
            body_chunk = re.sub(r"）\s*。\s*$", "。", body_chunk)
            body_chunk = body_chunk.rstrip("，,;；")
            out.append(body_chunk + f"（[来源{best_index + 1}]({url})）" + ("\n" if chunk.endswith("\n") else ""))
        else:
            out.append(chunk)

    picked = [[labels[i - 1][0], labels[i - 1][1]] for i in sorted(used)]
    log.info("attribution_done", sentences=len(out), cited=len(used))
    return "".join(out), picked or sources
