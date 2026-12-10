"""编号引用注册表：执行阶段给证据编号，模型只写 [n]，代码负责渲染链接。

参考 Claude 的 citations / gpt-researcher 的编号引用做法：不解析模型措辞，
只解析数字，从根本上消除「标签对不上」。
"""

from __future__ import annotations

import re

CITE_IN_TEXT = re.compile(r"【出处：《([^》]{1,40})》·\s*([^】]{0,60})】")
NUM_REF = re.compile(r"\[(\d{1,2})\]")
NUM_LINK_REF = re.compile(r"\[(\d{1,2})\]\(http[^)]*\)")
SOURCE_LINE = re.compile(r"^\d+\.\s*\[《[^\]]+》\]\(http")


def build_registry(results: list[dict], resolve) -> list[tuple[str, str]]:
    """从工具结果里的【出处：《doc》· section】收集编号来源。"""
    seen: dict[str, str] = {}
    order: list[str] = []
    for result in results:
        for doc, section in CITE_IN_TEXT.findall(result.get("output") or ""):
            label = f"《{doc}》· {section.strip()}".strip(" ·")
            if label in seen:
                continue
            seen[label] = resolve(label) or ""
            order.append(label)
    registry: list[tuple[str, str]] = []
    for label in order:
        url = seen[label]
        if not seen[label]:
            continue
        registry.append((label, url))
    return registry


def prompt_block(registry: list[tuple[str, str]]) -> str:
    if not registry:
        return ""
    lines = "\n".join(f"[{i}] {label}" for i, (label, _u) in enumerate(registry, 1))
    return ("\n【可用来源】引用时只能写编号，例如 [1]、[2]，不要写文档名：\n" + lines)


def render(text: str, registry: list[tuple[str, str]]) -> tuple[str, list[str]]:
    """把 [n] 替换成可点链接，返回 (文本, 来源列表)。"""
    if not registry:
        return text, []
    used: list[int] = []

    def _sub(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if not 1 <= index <= len(registry):
            return ""          # 越界编号直接去掉
        if index not in used:
            used.append(index)
        label, url = registry[index - 1]
        return f"[来源{index}]({url})"

    body = NUM_LINK_REF.sub(lambda m: m.group(0), text)  # 已带链接的不动
    body = NUM_REF.sub(_sub, NUM_LINK_REF.sub(lambda m: f"__keep{m.group(1)}__", body))
    body = re.sub(r"__keep(\d+)__", lambda m: f"[{m.group(1)}]", body)

    sources = [f"[{registry[i - 1][0]}]({registry[i - 1][1]})" for i in used]
    if sources:
        body += "\n\n来源：\n" + "\n".join(
            f"{n}. {s}" for n, s in enumerate(sources, 1))
    return body, sources
