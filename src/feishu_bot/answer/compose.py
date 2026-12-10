"""统一作答契约：pipeline 与 agent 都产出同一结构，再由同一渲染器输出。

结构：结论段 → 分析段（编号，带引用）→ 不确定 → 来源（编号 + 链接）
"""

from __future__ import annotations

import re

CITE_RE = re.compile(r"《[^》]{1,40}》\s*·\s*[^\n，。；）]{1,40}")


def split_agent_text(text: str) -> tuple[str, str, str]:
    """把 agent 的自由文本拆成 (结论, 分析, 不确定)。"""
    body = (text or "").strip()
    unknown = ""
    match = re.search(r"\n\s*(?:不确定|待确认|未覆盖)[：:]\s*", body)
    if match:
        unknown = body[match.end():].strip()
        body = body[: match.start()].strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if not paragraphs:
        return body, "", unknown
    if len(paragraphs) == 1:
        # 没有空行分隔时，按第一句/第一行当结论
        lines = paragraphs[0].split("\n", 1)
        return lines[0].strip(), (lines[1].strip() if len(lines) > 1 else ""), unknown
    return paragraphs[0], "\n\n".join(paragraphs[1:]), unknown


def collect_labels(text: str) -> list[str]:
    """从正文里抓出所有「文档 · 小节」式引用标签（去重保序）。"""
    out: list[str] = []
    for match in CITE_RE.finditer(text or ""):
        label = match.group(0).strip()
        if label not in out:
            out.append(label)
    return out


def compose(conclusion: str, analysis: str, unknown: str,
            label_urls, resolver=None) -> tuple[str, list[str]]:
    """产出最终文本与来源列表；正文里的标签会替换成编号+链接。"""
    used: list[tuple[str, str]] = []

    def _lookup(label: str) -> str:
        if callable(label_urls):
            return label_urls(label) or ""
        url = label_urls.get(label, "")
        if url:
            return url
        return resolver(label) if resolver else ""

    def _numbered(label: str) -> str:
        url = _lookup(label)
        if not url:
            # 找不到对应文档（例如模型把工具名写成《…》）→ 保持原文，不进来源列表
            return label
        for index, (known, _u) in enumerate(used, 1):
            if known == label:
                return f"[来源{index}]({url})"
        used.append((label, url))
        return f"[来源{len(used)}]({url})"

    def _rewrite(text: str) -> str:
        source = text or ""

        def _sub(match: re.Match[str]) -> str:
            label = match.group(0).strip()
            link = _numbered(label)
            before = source[match.start() - 1] if match.start() > 0 else ""
            after = source[match.end()] if match.end() < len(source) else ""
            # 原文已经套了括号就不要再套一层
            if before in "（(" and after in "）)":
                return link
            return f"（{link}）"

        return CITE_RE.sub(_sub, source)

    parts = [_rewrite(conclusion).strip()]
    if analysis.strip():
        parts.append(_rewrite(analysis).strip())
    if unknown.strip():
        parts.append("不确定：" + unknown.strip())

    body = "\n\n".join(p for p in parts if p)
    sources: list[str] = []
    if used:
        lines = []
        for index, (label, url) in enumerate(used, 1):
            pretty = label if label.startswith("《") else f"《{label}》"
            lines.append(f"{index}. [{pretty}]({url})" if url else f"{index}. {pretty}")
        sources = lines
        body += "\n\n来源：\n" + "\n".join(lines)
    return body, [f"[{l}]({u})" if u else l for l, u in used]
