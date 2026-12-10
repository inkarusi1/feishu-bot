"""文档内嵌表格还原。

飞书导出 markdown 时表格只剩 `[嵌入表格]` 占位；XML 里则是完整的
`<table>` / `<sheet sheet-id token>`。这里按文档顺序取出并渲染成 markdown 表格，
再依序替换占位符（通用做法，不依赖具体文档）。
"""

from __future__ import annotations

import re

from ..logging import get_logger

log = get_logger("doc_tables")

PLACEHOLDER = re.compile(r"\[嵌入表格\]")
TABLE_RE = re.compile(r"<table\b.*?</table>", re.S)
SHEET_RE = re.compile(r'<sheet\b[^>]*sheet-id="([^"]+)"[^>]*token="([^"]+)"[^>]*>')
ROW_RE = re.compile(r"<tr\b.*?</tr>", re.S)
CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.S)
TAG_RE = re.compile(r"<[^>]+>")


def _cell_text(html: str) -> str:
    text = TAG_RE.sub(" ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", "\\|")


def render_table(html: str) -> str:
    rows = ROW_RE.findall(html)
    if not rows:
        return ""
    lines: list[str] = []
    for index, row in enumerate(rows):
        cells = [_cell_text(c) for c in CELL_RE.findall(row)]
        if not cells:
            continue
        lines.append("| " + " | ".join(cells) + " |")
        if index == 0:
            lines.append("|" + "|".join(["---"] * len(cells)) + "|")
    return "\n".join(lines)


def collect_tables(xml: str, sheet_renderer=None) -> list[str]:
    """按出现顺序返回所有内嵌表格的 markdown。"""
    items: list[tuple[int, str]] = []
    for match in TABLE_RE.finditer(xml):
        rendered = render_table(match.group(0))
        if rendered:
            items.append((match.start(), rendered))
    for match in SHEET_RE.finditer(xml):
        if sheet_renderer is None:
            continue
        try:
            rendered = sheet_renderer(match.group(2), match.group(1))
        except Exception as exc:  # noqa: BLE001
            log.warning("sheet_render_failed", error=str(exc)[:100])
            continue
        if rendered and not rendered.startswith("（表格读取失败"):
            items.append((match.start(), rendered))
    items.sort(key=lambda pair: pair[0])
    return [text for _pos, text in items]


def fill_placeholders(markdown: str, tables: list[str]) -> str:
    """把占位符按顺序替换成渲染后的表格。"""
    if not tables:
        return markdown
    index = 0

    def _sub(_match: re.Match[str]) -> str:
        nonlocal index
        if index >= len(tables):
            return _match.group(0)
        text = tables[index]
        index += 1
        return "\n" + text + "\n"

    return PLACEHOLDER.sub(_sub, markdown)
