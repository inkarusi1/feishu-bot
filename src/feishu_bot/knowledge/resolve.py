"""入料解析：把文档里的嵌入资源占位符换成真内容。

飞书文档导出 markdown 时，嵌入表格与文档引用只剩占位符：
    <sheet sheet-id="Qk0VvA" token="WLSG..."></sheet>
    <cite doc-id="..." title="某文档" type="doc"></cite>
不解析就等于「文档里的数据从来没被读过」。解析放在切块之前（LangChain/LlamaIndex 都是
"reader 产出文本 → splitter 处理文本" 的分层）。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from ..logging import get_logger

log = get_logger("resolve")

SHEET_RE = re.compile(r'<sheet\s+sheet-id="([^"]+)"\s+token="([^"]+)"[^>]*>\s*</sheet>')
CITE_RE = re.compile(r"<cite\s+([^>]*)>\s*(?:</cite>)?")
ATTR_RE = re.compile(r'(\w[\w-]*)="([^"]*)"')

MAX_ROWS = 30
MAX_COLS = 8
RATE_PER_SEC = 2.0


def _flatten(cell) -> str:
    """单元格可能是字符串、数字、None，或富文本段落数组。"""
    if cell is None:
        return ""
    if isinstance(cell, str):
        return cell.strip()
    if isinstance(cell, (int, float)):
        return str(cell)
    if isinstance(cell, list):
        parts = []
        for seg in cell:
            if isinstance(seg, dict):
                parts.append(str(seg.get("text", "")))
            elif isinstance(seg, str):
                parts.append(seg)
        return "".join(parts).strip()
    return str(cell)


def _to_markdown(values: list[list]) -> str:
    rows = []
    for row in values[:MAX_ROWS]:
        rows.append([_flatten(c).replace("|", "\\|") for c in (row or [])[:MAX_COLS]])
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    for r in rows:
        r += [""] * (width - len(r))
    header, body = rows[0], rows[1:]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


class ResourceResolver:
    def __init__(self, cli, cache_dir: Path | None = None) -> None:
        self.cli = cli
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {"sheets": 0, "sheets_failed": 0, "cites": 0}
        self._last_call = 0.0

    # ---------- 缓存 ----------
    def _cache_path(self, token: str, sheet_id: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha1(f"{token}:{sheet_id}".encode()).hexdigest()[:16]
        return self.cache_dir / f"{key}.md"

    def _read_cache(self, token: str, sheet_id: str) -> str | None:
        path = self._cache_path(token, sheet_id)
        if path and path.exists():
            return path.read_text(encoding="utf-8")
        return None

    def _write_cache(self, token: str, sheet_id: str, text: str) -> None:
        path = self._cache_path(token, sheet_id)
        if path:
            path.write_text(text, encoding="utf-8")

    # ---------- 解析 ----------
    def _throttle(self) -> None:
        gap = 1.0 / RATE_PER_SEC
        wait = gap - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def _sheet_table(self, token: str, sheet_id: str) -> str:
        cached = self._read_cache(token, sheet_id)
        if cached is not None:
            return cached
        self._throttle()
        try:
            values = self.cli.read_sheet(token, sheet_id)
            table = _to_markdown(values)
        except Exception as exc:  # noqa: BLE001
            log.warning("sheet_read_failed", token=token[:8], error=str(exc)[:120])
            self.stats["sheets_failed"] += 1
            return "（表格读取失败）"
        if not table:
            return "（空表格）"
        self._write_cache(token, sheet_id, table)
        self.stats["sheets"] += 1
        return table

    def resolve(self, markdown: str) -> tuple[str, dict]:
        def _sheet_sub(match: re.Match[str]) -> str:
            sheet_id, token = match.group(1), match.group(2)
            return "\n\n[嵌入表格]\n" + self._sheet_table(token, sheet_id) + "\n\n"

        def _cite_sub(match: re.Match[str]) -> str:
            attrs = dict(ATTR_RE.findall(match.group(1) or ""))
            doc_id = attrs.get("doc-id", "")
            title = (attrs.get("title") or "").strip()
            self.stats["cites"] += 1
            if title:
                return f"《{title}》（引用文档：https://example.feishu.cn/docx/{doc_id}）"
            return f"（引用文档 {doc_id}）"

        text = SHEET_RE.sub(_sheet_sub, markdown)
        text = CITE_RE.sub(_cite_sub, text)
        return text, dict(self.stats)
