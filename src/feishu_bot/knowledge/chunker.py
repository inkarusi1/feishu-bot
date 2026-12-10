"""按标题把 markdown 切成可检索块，保留标题路径用于引用。

- 代码块内部不切（命令类内容必须完整）
- 超长小节按空行切段落，不硬断句子
- 保留日期型标题（如 20260611），本人笔记按日期组织
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
DATE_PREFIX = re.compile(r"^(\d{8})\b")


@dataclass(slots=True)
class Chunk:
    doc_token: str
    doc_title: str
    doc_url: str
    heading_path: str
    text: str
    ordinal: int = 0
    ctx: str = ""

    @property
    def date(self) -> str:
        match = DATE_PREFIX.match(self.heading_path or "")
        return match.group(1) if match else ""

    @property
    def citation(self) -> str:
        """文档名 + 小节路径；若标题路径以文档名开头则去重。"""
        path = self.heading_path
        prefix = f"{self.doc_title} › "
        if path.startswith(prefix):
            path = path[len(prefix):]
        if path == self.doc_title:
            path = ""
        return f"{self.doc_title} · {path}" if path else self.doc_title


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            pieces.append(buf.strip())
        buf = ""

    for para in paragraphs:
        if len(para) > max_chars:
            flush()
            acc = ""
            for sentence in re.split(r"(?<=[。！？；!?;])\s*", para):
                if len(acc) + len(sentence) > max_chars and acc:
                    pieces.append(acc.strip())
                    acc = ""
                acc += sentence
            if acc.strip():
                pieces.append(acc.strip())
            continue
        if len(buf) + len(para) + 2 > max_chars:
            flush()
        buf = f"{buf}\n\n{para}" if buf else para
    flush()
    return pieces or [text]


def split_markdown(
    markdown: str,
    *,
    doc_token: str,
    doc_title: str,
    doc_url: str,
    max_chars: int = 900,
    min_chars: int = 12,
    doc_ctx: str = "",
    overlap: int = 0,
) -> list[Chunk]:
    lines = markdown.splitlines()
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    chunks: list[Chunk] = []
    in_code = False
    ordinal = 0

    def heading_path() -> str:
        return " › ".join(text for _, text in stack)

    def flush() -> None:
        nonlocal buf, ordinal
        body = "\n".join(buf).strip()
        buf = []
        if len(body) < min_chars:
            return
        for piece in _split_long(body, max_chars):
            ordinal += 1
            chunks.append(Chunk(doc_token, doc_title, doc_url, heading_path(), piece, ordinal, doc_ctx))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        if not in_code:
            match = HEADING.match(stripped)
            if match:
                flush()
                level = len(match.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, match.group(2).strip()))
                continue
        buf.append(line)
    flush()
    return chunks
