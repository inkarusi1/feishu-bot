"""文件解析：PDF / DOCX / XLSX / CSV / TXT → 纯文本上下文。"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from ..logging import get_logger

log = get_logger("media")

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 6000


def parse(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return f"（文件超过 {MAX_FILE_BYTES // 1024 // 1024}MB，暂不解析）"
    except OSError:
        return ""

    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            text = _pdf(path)
        elif suffix == ".docx":
            text = _docx(path)
        elif suffix in (".xlsx", ".xlsm"):
            text = _xlsx(path)
        elif suffix == ".csv":
            text = _csv(path)
        elif suffix in (".txt", ".md", ".json", ".yaml", ".yml", ".log"):
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            return f"（暂不支持解析 {suffix or '该格式'}，可以转成 PDF/图片再发我）"
    except Exception as exc:  # noqa: BLE001
        log.warning("parse_failed", suffix=suffix, error=str(exc)[:160])
        return f"（文件解析失败：{str(exc)[:80]}）"

    text = text.strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n…（内容过长，已截断）"
    return text


def _pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages[:20], 1):
        pages.append(f"[第{index}页]\n{page.extract_text() or ''}")
    return "\n\n".join(pages)


def _docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _xlsx(path: Path) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    out = []
    for sheet in wb.worksheets[:3]:
        out.append(f"## {sheet.title}")
        for row_index, row in enumerate(sheet.iter_rows(max_row=200, values_only=True)):
            cells = [str(c) for c in row if c is not None]
            if cells:
                out.append(" | ".join(cells))
    return "\n".join(out)


def _csv(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.reader(io.StringIO(raw))
    return "\n".join(" | ".join(r) for i, r in enumerate(reader) if i < 200)
