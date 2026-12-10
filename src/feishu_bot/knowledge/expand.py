"""关联扩展：从命中的内容里抽实体，再去其他文档找相关内容，可多跳。

参考 llama_index `retrievers/recursive_retriever.py`（顺着引用递归探索）
与 `indices/property_graph`（实体/关系扩展）。区别：这里带硬预算，避免发散失控。
"""

from __future__ import annotations

import re

from ..logging import get_logger

log = get_logger("expand")

MAX_ENTITIES = 3
MAX_HOPS = 2
MAX_EXTRA = 6

IDENT_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{3,}(?:[-_][A-Za-z0-9]{1,})*")
CJK_NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,8}(?:数据集|任务|风洞|采样器|模型|脚本|检查)")
CITE_RE = re.compile(r"《([^》]{2,40})》")


def extract_entities(text: str, limit: int = MAX_ENTITIES) -> list[str]:
    """抽实体：英文/数字标识符、中文名词短语、被引用的文档名。"""
    found: list[str] = []
    seen: set[str] = set()

    def _add(value: str) -> None:
        value = value.strip()
        if len(value) < 3 or value.lower() in seen:
            return
        seen.add(value.lower())
        found.append(value)

    for match in CITE_RE.finditer(text):
        _add(match.group(1))
    for match in IDENT_RE.finditer(text):
        token = match.group(0)
        if any(ch.isdigit() for ch in token) or "-" in token:
            _add(token)
    for match in CJK_NAME_RE.finditer(text):
        _add(match.group(0))
    return found[:limit]


def _substring_hits(chunks, entity: str, already: set[str], limit: int = 2):
    """在语料里直接按子串找（比语义检索精确，实体名这种就是要字面匹配）。"""
    needle = entity.lower()
    out = []
    for chunk in chunks:
        if needle not in chunk.text.lower() and needle not in (chunk.heading_path or "").lower():
            continue
        label = f"《{chunk.doc_title}》· {chunk.heading_path or '正文'}"
        if label in already:
            continue
        out.append((label, chunk.doc_url, chunk.text))
        if len(out) >= limit:
            break
    return out


def expand(bundle, searcher, question: str, budget: int = MAX_EXTRA,
           chunks=None) -> list[tuple[str, str, str]]:
    """返回补充的 [(标签, url, 正文)]；带预算，最多 2 跳。"""
    if searcher is None and not chunks:
        return []

    known = {seg[0] for seg in bundle.segments}
    corpus = " ".join(seg[2] for seg in bundle.segments)[:12000] + " " + question
    entities = extract_entities(corpus)
    if not entities:
        return []

    extra: list[tuple[str, str, str]] = []
    used_titles = set()
    for hop in range(1, MAX_HOPS + 1):
        if len(extra) >= budget or not entities:
            break
        next_entities: list[str] = []
        for entity in entities:
            if len(extra) >= budget:
                break
            found = _substring_hits(chunks or [], entity, known, limit=2)
            if not found and searcher is not None:
                try:
                    hits = searcher.search(entity, top_k=3)
                except Exception as exc:  # noqa: BLE001
                    log.warning("expand_search_failed", entity=entity[:20], error=str(exc)[:80])
                    hits = []
                for hit in hits or []:
                    chunk = getattr(hit, "chunk", None)
                    if chunk is None:
                        continue
                    label = f"《{chunk.doc_title}》· {chunk.heading_path or '正文'}"
                    found.append((label, chunk.doc_url, chunk.text))
            for label, url, body in found:
                if label in known or len(extra) >= budget:
                    continue
                known.add(label)
                extra.append((label, url, body))
                next_entities.extend(extract_entities(body[:1500], limit=2))
        entities = [e for e in dict.fromkeys(next_entities) if e not in seen_entities(entities)]

    if extra:
        log.info("expanded", hop=MAX_HOPS, chunks=len(extra), entities=len(entities))
    return extra[:budget]


def seen_entities(previous: list[str]) -> set[str]:
    return {p.lower() for p in previous}
