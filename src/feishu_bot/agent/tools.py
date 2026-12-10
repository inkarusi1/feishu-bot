"""Agent 工具集：全部只读，直接跑在本地索引上。"""

from __future__ import annotations

import json
import re

from ..knowledge.chunker import Chunk
from ..knowledge.retriever import Retriever
from ..knowledge.store import Store

MAX_RESULT_CHARS = 2500

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_notes",
        "description": "检索文档作者的笔记，返回命中片段（含 chunk_id、文档、小节、摘要）",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索关键词，尽量用名词术语"},
            "k": {"type": "integer", "description": "返回条数，默认 5"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "open_section",
        "description": "分页展开某篇文档的某一整节。返回 total_pages/page/has_more，内容长时必须翻页读完，不要只看第一页",
        "parameters": {"type": "object", "properties": {
            "doc_token": {"type": "string"},
            "heading_contains": {"type": "string", "description": "小节标题关键词"},
            "page": {"type": "integer", "description": "页码，从 1 开始；默认 1"}},
            "required": ["doc_token", "heading_contains"]}}},
    {"type": "function", "function": {
        "name": "outline_section",
        "description": "只返回某节的结构提纲（标题行/编号步骤/代码块首行），用于先看骨架再决定读哪几页",
        "parameters": {"type": "object", "properties": {
            "doc_token": {"type": "string"},
            "heading_contains": {"type": "string"}},
            "required": ["doc_token", "heading_contains"]}}},
    {"type": "function", "function": {
        "name": "grep_notes",
        "description": "精确查找命令、路径、配置项（比检索更适合找具体字符串）",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "neighbors",
        "description": "取某个片段前后相邻内容，补上下文",
        "parameters": {"type": "object", "properties": {
            "chunk_id": {"type": "string"}}, "required": ["chunk_id"]}}},
    {"type": "function", "function": {
        "name": "list_docs",
        "description": "列出可检索的文档清单",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "recent_notes",
        "description": "查看最近几天的记录（按日期标题）",
        "parameters": {"type": "object", "properties": {
            "days": {"type": "integer", "description": "默认 30"}}}}},
]


class ToolBox:
    def __init__(self, store: Store, retriever: Retriever, searcher=None) -> None:
        self.store = store
        self.retriever = retriever
        self.searcher = searcher or retriever
        self.chunks: list[Chunk] = retriever.chunks
        self._by_id = {self.chunk_id(c): c for c in self.chunks}
        self.used: dict[str, Chunk] = {}

    # ---------- 工具 ----------
    def search_notes(self, query: str, k: int = 5) -> str:
        hits = self.searcher.search(query, top_k=max(1, min(int(k or 5), 8)))
        if not hits:
            hits = self.retriever.search_relaxed(query, top_k=3)
        items = []
        for hit in hits:
            cid = self.chunk_id(hit.chunk)
            self.used[cid] = hit.chunk
            item = {"chunk_id": cid, "doc": hit.chunk.doc_title,
                    "section": hit.chunk.heading_path,
                    "score": round(hit.score, 2),
                    "snippet": hit.chunk.text.strip()[:300]}
            outline = self._section_outline(hit.chunk, limit=12)
            if outline:
                item["section_outline"] = outline
                item["section_chars"] = self._section_size(hit.chunk)
            items.append(item)
        return self._dump({"count": len(items), "items": items}, "没有检索到相关内容", limit=2600)

    PAGE_CHARS = 3000

    def _section_outline(self, chunk: Chunk, limit: int = 12) -> list[str]:
        """优先抽步骤行（step "1/6"、第 1 步、1. ），再补标题和列表。

        长代码块里的注释以 # 开头，不能抢占提纲名额。
        """
        import re as _re

        same = [c for c in self.chunks
                if c.doc_token == chunk.doc_token and c.heading_path == chunk.heading_path]
        step_re = _re.compile(r'(step\s*"?\d+\s*/?\s*\d*"?|第\s*\d+\s*步|^\d+[.、)]\s)', _re.I)
        head_re = _re.compile(r"^#{1,4}\s")
        bullet_re = _re.compile(r"^[-*]\s")

        steps: list[str] = []
        heads: list[str] = []
        bullets: list[str] = []
        for c in sorted(same, key=lambda x: x.ordinal):
            for line in c.text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#!"):
                    continue
                if step_re.search(stripped):
                    if stripped not in steps:
                        steps.append(stripped[:100])
                elif head_re.match(stripped):
                    if stripped not in heads:
                        heads.append(stripped[:100])
                elif bullet_re.match(stripped):
                    if stripped not in bullets:
                        bullets.append(stripped[:100])
            if len(steps) >= limit:
                break

        merged = steps + heads + bullets
        return merged[:limit]

    def _section_size(self, chunk: Chunk) -> int:
        return sum(len(c.text) for c in self.chunks
                   if c.doc_token == chunk.doc_token and c.heading_path == chunk.heading_path)

    def _section_chunks(self, doc_token: str, heading_contains: str) -> list[Chunk]:
        matches = [c for c in self.chunks
                   if c.doc_token == doc_token and heading_contains in c.heading_path]
        if not matches:
            matches = [c for c in self.chunks
                       if doc_token in (c.doc_token, c.doc_title) and heading_contains in c.text]
        return sorted(matches, key=lambda c: c.ordinal)

    def open_section(self, doc_token: str, heading_contains: str, page: int = 1) -> str:
        """分页读整节：一次给 3500 字，并明确告知还有几页。"""
        matches = self._section_chunks(doc_token, heading_contains)
        if not matches:
            return json.dumps({"error": "没有找到该小节，请先用 search_notes 定位"}, ensure_ascii=False)
        full = "\n\n".join(c.text.strip() for c in matches)
        total_chars = len(full)
        pages = max(1, (total_chars + self.PAGE_CHARS - 1) // self.PAGE_CHARS)
        page = max(1, min(int(page or 1), pages))
        start = (page - 1) * self.PAGE_CHARS
        body = full[start:start + self.PAGE_CHARS]
        for chunk in matches:
            cid = self.chunk_id(chunk)
            if chunk.text[:40] and chunk.text[:40] in body:
                self.used[cid] = chunk
        head = matches[0]
        return json.dumps({
            "doc": head.doc_title,
            "section": head.heading_path,
            "page": page,
            "total_pages": pages,
            "total_chars": total_chars,
            "has_more": page < pages,
            "next_page": page + 1 if page < pages else None,
            "note": "内容较长时请继续翻页读完，不要只读第一页" if pages > 1 else "",
            "content": body,
        }, ensure_ascii=False)

    def outline_section(self, doc_token: str, heading_contains: str) -> str:
        """只给骨架：小标题、编号步骤、代码块首行。"""
        matches = self._section_chunks(doc_token, heading_contains)
        if not matches:
            return json.dumps({"error": "没有找到该小节"}, ensure_ascii=False)
        import re as _re
        lines: list[str] = []
        for chunk in matches:
            for line in chunk.text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if (_re.match(r"^#{1,4}\s", stripped)
                        or _re.match(r"^(step |\d+[.、)]|[-*]\s)", stripped)
                        or stripped.startswith("```")):
                    if stripped not in lines:
                        lines.append(stripped[:120])
                elif not lines or len(lines) < 3:
                    lines.append(stripped[:100])
        return json.dumps({
            "doc": matches[0].doc_title,
            "section": matches[0].heading_path,
            "total_chars": sum(len(c.text) for c in matches),
            "outline": lines[:40],
            "hint": "先看提纲，再用 open_section(page=N) 读具体页",
        }, ensure_ascii=False)

    def grep_notes(self, pattern: str) -> str:
        if not pattern.strip():
            return json.dumps({"count": 0, "items": []}, ensure_ascii=False)
        regex = re.compile(re.escape(pattern), re.IGNORECASE)
        items = []
        for chunk in self.chunks:
            if not regex.search(chunk.text):
                continue
            cid = self.chunk_id(chunk)
            self.used[cid] = chunk
            line = next((l.strip() for l in chunk.text.splitlines() if regex.search(l)), "")
            items.append({"chunk_id": cid, "doc": chunk.doc_title,
                          "section": chunk.heading_path, "line": line[:200]})
            if len(items) >= 8:
                break
        return self._dump({"count": len(items), "items": items}, "没有找到包含该字符串的内容")

    def neighbors(self, chunk_id: str) -> str:
        chunk = self._by_id.get(chunk_id)
        if not chunk:
            return json.dumps({"error": "未知 chunk_id"}, ensure_ascii=False)
        same = [c for c in self.chunks if c.doc_token == chunk.doc_token]
        idx = same.index(chunk)
        window = same[max(0, idx - 1): idx + 2]
        for c in window:
            self.used[self.chunk_id(c)] = c
        return json.dumps({"items": [{"chunk_id": self.chunk_id(c), "section": c.heading_path,
                                      "snippet": c.text.strip()[:400]} for c in window]},
                          ensure_ascii=False)

    def list_docs(self) -> str:
        rows = self.store.list_docs()
        return json.dumps({"docs": rows}, ensure_ascii=False)

    def recent_notes(self, days: int = 30) -> str:
        dated = [(c.date, c) for c in self.chunks if len(c.date) == 8 and c.date.isdigit()]
        dated.sort(key=lambda x: x[0], reverse=True)
        out, seen = [], set()
        for date, chunk in dated:
            cid = self.chunk_id(chunk)
            self.used[cid] = chunk
            out.append({"chunk_id": cid, "date": date, "doc": chunk.doc_title,
                        "section": chunk.heading_path, "snippet": chunk.text.strip()[:200]})
            seen.add(chunk.doc_title)
            if len(out) >= 8:
                break
        return self._dump({"count": len(out), "items": out}, "没有找到带日期的记录")

    # ---------- 调度 ----------
    def call(self, name: str, args: dict) -> str:
        key = f"{name}:{sorted((args or {}).items())}"
        cached = getattr(self, "_cache", None)
        if cached is None:
            cached = {}
            object.__setattr__(self, "_cache", cached)
        if key in cached:
            return cached[key]
        result = self._dispatch(name, args)
        cached[key] = result
        return result

    def _dispatch(self, name: str, args: dict) -> str:
        method = getattr(self, name, None)
        if method is None or name.startswith("_") or name in {"call", "chunk_id", "used"}:
            return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)
        try:
            return method(**(args or {}))
        except TypeError as exc:
            return json.dumps({"error": f"参数错误: {exc}"}, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"工具执行失败: {exc}"}, ensure_ascii=False)

    # ---------- 辅助 ----------
    @staticmethod
    def chunk_id(chunk: Chunk) -> str:
        return f"c{abs(hash((chunk.doc_token, chunk.ordinal))) % 100000}"

    @staticmethod
    def _dump(payload: dict, empty_hint: str, limit: int = 1400) -> str:
        """检索类结果保持精简；读类结果（open/outline）另走到 5000。"""
        if payload.get("count", 1) == 0:
            payload = {"count": 0, "hint": empty_hint}
        return json.dumps(payload, ensure_ascii=False)[:limit]
