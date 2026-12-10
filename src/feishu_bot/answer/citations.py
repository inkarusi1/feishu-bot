"""来源清单：由检索结果生成，不交给模型，保证可核对。"""

from __future__ import annotations

from ..knowledge.retriever import Hit


def format_sources(hits: list[Hit], limit: int = 3) -> list[str]:
    seen: list[str] = []
    for hit in hits:
        label = hit.chunk.citation
        if label in seen:
            continue
        seen.append(label)
        if len(seen) >= limit:
            break
    return seen


def render_sources(labels: list[str], urls: dict[str, str] | None = None) -> str:
    if not labels:
        return ""
    lines = ["", "来源："]
    for index, label in enumerate(labels, 1):
        line = f"{index}. {label}"
        if urls and label in urls:
            line += f"（{urls[label]}）"
        lines.append(line)
    return "\n".join(lines)
