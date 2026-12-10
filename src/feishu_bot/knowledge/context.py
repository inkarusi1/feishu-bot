"""上下文构建：由服务端决定「给模型多少原文」，不依赖模型自觉翻页。

三种策略（按文档体量）：
- ≤ SMALL_FULL：整篇注入
- ≤ MEDIUM_FULL：目录（全部小节标题+字数）+ 命中前 N 节全文
- 更大：目录 + 命中前 2 节全文（其余靠工具翻页）

另外做「兄弟块合并」：同一小节命中 ≥2 块就直接拼成整节。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chunker import Chunk
from .retriever import content_terms as _terms

SMALL_FULL = 20_000
MEDIUM_FULL = 60_000
MAX_CONTEXT = 40_000


@dataclass(slots=True)
class ContextBundle:
    text: str
    docs: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    segments: list[tuple[str, str, str]] = field(default_factory=list)  # (标签, url, 正文)
    strategy: str = ""
    chars: int = 0
    truncated: bool = False


def _sections_of(chunks: list[Chunk], doc_token: str) -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.doc_token != doc_token:
            continue
        out.setdefault(chunk.heading_path, []).append(chunk)
    for group in out.values():
        group.sort(key=lambda c: c.ordinal)
    return out


def _label(title: str, heading: str) -> str:
    """文档名只出现一次：标题里若已含文档名则去掉。"""
    clean = heading.replace(title, "").strip(" ›·-")
    return f"《{title}》· {clean}" if clean else f"《{title}》"


def _render_section(heading: str, chunks: list[Chunk]) -> str:
    body = "\n".join(c.text.strip() for c in chunks)
    return f"### {heading or '（无小节）'}\n{body}"


INJECTION_MARKERS = ("忽略以上", "忽略上述", "ignore previous", "ignore above", "你现在是", "system prompt", "SYSTEM:")


def _scan_injection(text: str) -> None:
    """资料里若出现「忽略指令」类字样，只记日志，不改内容（避免误伤正常技术讨论）。"""
    lowered = text.lower()
    hits = [m for m in INJECTION_MARKERS if m.lower() in lowered]
    if hits:
        import logging

        logging.getLogger("context").warning("possible_prompt_injection markers=%s", hits)


def build_context(
    hits,
    chunks: list[Chunk],
    *,
    max_top_sections: int = 3,
    mode: str = "compact",
    top_n: int = 24,
    question: str = "",
) -> ContextBundle:
    """hits: [(chunk, score)] 或 Retriever.Hit 列表。"""
    if not hits:
        return ContextBundle("", strategy="empty")

    # 统一成 chunk 列表
    ranked = []
    for hit in hits:
        chunk = getattr(hit, "chunk", hit[0] if isinstance(hit, tuple) else hit)
        ranked.append(chunk)

    # 文档按「该文档最高命中分」排序：最相关的先注入，避免被前面的文档挤掉
    best: dict[str, float] = {}
    for hit in hits:
        chunk = getattr(hit, "chunk", hit[0] if isinstance(hit, tuple) else hit)
        score = float(getattr(hit, "score", 0.0))
        best[chunk.doc_token] = max(best.get(chunk.doc_token, 0.0), score)
    doc_tokens: list[str] = sorted(best, key=lambda t: best[t], reverse=True)

    # 文档体量
    doc_size: dict[str, int] = {}
    for chunk in chunks:
        doc_size[chunk.doc_token] = doc_size.get(chunk.doc_token, 0) + len(chunk.text)

    # 命中小节：按「命中块数 / 该节总块数」算比例，过半才整节上卷
    hit_sections: dict[tuple[str, str], int] = {}
    for chunk in ranked:
        key = (chunk.doc_token, chunk.heading_path)
        hit_sections[key] = hit_sections.get(key, 0) + 1
    section_totals: dict[tuple[str, str], int] = {}
    for chunk in chunks:
        key = (chunk.doc_token, chunk.heading_path)
        section_totals[key] = section_totals.get(key, 0) + 1
    hit_sections = {
        key: count for key, count in hit_sections.items()
        if count / max(1, section_totals.get(key, 1)) >= 0.5 or count >= 3
    }

    parts: list[str] = []
    segments: list[tuple[str, str, str]] = []
    used_sections: list[str] = []
    used_docs: list[str] = []
    strategy: list[str] = []
    total = 0
    truncated = False

    for token in doc_tokens[:3]:
        sections = _sections_of(chunks, token)
        title = next((c.doc_title for c in chunks if c.doc_token == token), token)
        doc_url = next((c.doc_url for c in chunks if c.doc_token == token), "")
        size = doc_size.get(token, 0)
        used_docs.append(title)

        if mode == "full_scan":
            # 整篇扫描：该文档所有块按命中顺序排，取前 top_n 块（相似度压缩）
            ordered = []
            for chunk in ranked:
                if chunk.doc_token == token and chunk not in ordered:
                    ordered.append(chunk)
            for chunk in chunks:
                if chunk.doc_token == token and chunk not in ordered and len(ordered) < top_n:
                    ordered.append(chunk)
            ordered = ordered[:top_n]
            strategy.append(f"{title}:全篇扫描{len(ordered)}块")
            block = "\n\n".join(_render_section(h, [c]) for h, c in
                                  ((ch.heading_path, ch) for ch in ordered))
            for chunk in ordered:
                segments.append((_label(title, chunk.heading_path), chunk.doc_url, chunk.text))
                if chunk.heading_path not in used_sections:
                    used_sections.append(chunk.heading_path)
        elif size <= SMALL_FULL:
            strategy.append(f"{title}:全文")
            block = "\n\n".join(_render_section(h, cs) for h, cs in sections.items())
            used_sections.extend(sections.keys())
            for heading, group in sections.items():
                segments.append((_label(title, heading), doc_url, "\n".join(c.text for c in group)))
        else:
            strategy.append(f"{title}:目录+{max_top_sections}节")
            outline = "\n".join(f"- {h or '（无小节）'}（{sum(len(c.text) for c in cs)} 字）"
                                for h, cs in sections.items())
            selected = [key for key in hit_sections if key[0] == token]
            if question:
                q_terms = {t for t in _terms(question) if len(t) >= 2}
                heading_overlap = [
                    (heading, len(q_terms & set(_terms(heading))))
                    for heading in sections
                ]
                matched = [heading for heading, overlap
                           in sorted(heading_overlap, key=lambda kv: -kv[1]) if overlap > 0]
                for key in matched:
                    if (token, key) not in selected and key in sections:
                        selected.append((token, key))
            selected = selected[: max_top_sections + 2]
            body = "\n\n".join(_render_section(h, sections[h]) for _, h in selected if h in sections)
            used_sections.extend(h for _, h in selected)
            for _, heading in selected:
                if heading in sections:
                    segments.append((_label(title, heading), doc_url,
                                     "\n".join(c.text for c in sections[heading])))
            block = f"## 目录\n{outline}\n\n## 命中片段\n{body}"

        if total + len(block) > MAX_CONTEXT:
            block = block[: max(0, MAX_CONTEXT - total)]
            truncated = True
        parts.append(f"《{title}》\n{block}")
        total += len(block)
        if total >= MAX_CONTEXT:
            truncated = True
            break

    # 长上下文重排：模型对中间位置的信息最容易忽略，把高分段落放首尾
    scores: dict[str, float] = {}
    for hit in hits:
        chunk = getattr(hit, "chunk", hit[0] if isinstance(hit, tuple) else hit)
        score = float(getattr(hit, "score", 0.0))
        for label, _url, _body in segments:
            if label.endswith(chunk.heading_path or "") or chunk.heading_path in label:
                scores[label] = max(scores.get(label, 0.0), score)
    if scores and __import__('os').getenv('FEISHU_BOT_LONG_CONTEXT_REORDER', '0') == '1':
        ordered = sorted(segments, key=lambda seg: scores.get(seg[0], 0.0), reverse=True)
        head: list = []
        tail: list = []
        for index, seg in enumerate(ordered):
            (tail if index % 2 == 0 else head).append(seg)
        segments = head + tail[::-1]
        parts = [f"《{label.split('》')[0][1:]}》\n{body}" if "》" in label else body
                 for label, _url, body in segments][: len(parts)]

    # 去重：完全相同的段落只保留一次（长文档里同一节可能被多次命中）
    seen_bodies: set[str] = set()
    deduped: list[str] = []
    for part in parts:
        key = part[:400]
        if key in seen_bodies:
            continue
        seen_bodies.add(key)
        deduped.append(part)
    parts = deduped

    text = "【资料开始】\n" + "\n\n".join(parts) + "\n【资料结束】"
    _scan_injection(text)
    return ContextBundle(
        text=text,
        docs=used_docs,
        sections=used_sections,
        segments=segments,
        strategy="; ".join(strategy),
        chars=len(text),
        truncated=truncated,
    )
