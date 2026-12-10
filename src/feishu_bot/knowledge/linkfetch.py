"""按需抓取用户贴的飞书链接（docx / wiki / sheets / base）。

参考 gpt-researcher `skills/browser.py:37 browse_urls()`：用户给了链接就抓，
而不是只在自己的索引里找。wiki 链接要先解析成真实对象（可能是 docx，也可能是 base 表格）。
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from ..logging import get_logger

log = get_logger("linkfetch")

LINK_RE = re.compile(r"https?://[\w.\-]*feishu\.cn/(docx|wiki|sheets|base|docs)/([A-Za-z0-9]+)[^\s]*")
MAX_LINKS = 2
MAX_CHARS_PER_LINK = 200_000
MAX_RECORDS = 40


def extract_links(text: str) -> list[tuple[str, str, str]]:
    """返回 [(kind, token, url)]，去重保序。"""
    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for match in LINK_RE.finditer(text or ""):
        kind, token = match.group(1), match.group(2)
        if token in seen:
            continue
        seen.add(token)
        out.append((kind, token, match.group(0)))
    return out[:MAX_LINKS]


def _query(url: str) -> dict[str, str]:
    try:
        return {k: v[0] for k, v in parse_qs(urlparse(url).query).items() if v}
    except Exception:  # noqa: BLE001
        return {}


def _wiki_node(cli, token: str) -> dict:
    payload = cli._run_as_user(["wiki", "+node-get", "--node-token", token, "--as", "user"], timeout=45)
    return payload.get("data") or {}


def _render_records(payload: dict) -> str:
    """把 base 记录渲染成「字段: 值」的文本。

    lark-cli 的 +record-list 返回的是**矩阵**：data.data 是行数组，
    data.fields 是列名列表，需要 zip 起来还原成字段名。
    """
    data = payload.get("data") or {}
    matrix = data.get("data")
    fields = data.get("fields") or []
    if isinstance(matrix, list) and matrix:
        if isinstance(fields, dict):
            names = list(fields.keys())
        else:
            names = [str(f.get("name") if isinstance(f, dict) else f) for f in fields]
        lines = []
        for index, row in enumerate(matrix[:MAX_RECORDS], 1):
            cells = []
            for name, value in zip(names, row):
                if value in (None, "", []):
                    continue
                if isinstance(value, list):
                    value = " ".join(str(v.get("text", v)) if isinstance(v, dict) else str(v) for v in value)
                elif isinstance(value, dict):
                    value = value.get("text") or value.get("name") or ""
                cells.append(f"{name}={str(value)[:80]}")
            if cells:
                lines.append(f"{index}. " + "; ".join(cells))
        return "\n".join(lines)

    items = data.get("items") or data.get("records") or []
    if not items:
        return ""
    lines: list[str] = []
    for index, record in enumerate(items[:MAX_RECORDS], 1):
        fields = record.get("fields") or record
        cells = []
        for key, value in (fields or {}).items():
            if isinstance(value, list):
                value = " ".join(str(v.get("text", v)) if isinstance(v, dict) else str(v) for v in value)
            elif isinstance(value, dict):
                value = value.get("text") or value.get("name") or ""
            cells.append(f"{key}={value}")
        if cells:
            lines.append(f"{index}. " + "; ".join(cells))
    return "\n".join(lines)


def fetch_link(cli, kind: str, token: str, url: str) -> tuple[str, str]:
    """返回 (标题, 正文)；失败返回 ("", "")。"""
    query = _query(url)
    try:
        if kind == "wiki":
            node = _wiki_node(cli, token)
            obj_type, obj_token = node.get("obj_type"), node.get("obj_token")
            title = node.get("title") or "wiki 文档"
            if obj_type == "bitable" and obj_token:
                table_id = query.get("table") or ""
                payload = cli._run_as_user(
                    ["base", "+record-list", "--base-token", obj_token,
                     "--table-id", table_id, "--limit", str(MAX_RECORDS)],
                    timeout=90,
                )
                body = _render_records(payload)
                return (title, body[:MAX_CHARS_PER_LINK]) if body else ("", "")
            if obj_token:
                payload = cli._run_as_user(
                    ["docs", "+fetch", "--doc", obj_token, "--doc-format", "markdown", "--as", "user"],
                    timeout=90,
                )
                data = payload.get("data") or {}
                content = (data.get("markdown")
               or (data.get("document") or {}).get("content")
               or data.get("content") or "")
                return (str(data.get("title") or title), str(content)[:MAX_CHARS_PER_LINK])
            return "", ""

        if kind == "base":
            table_id = query.get("table") or ""
            payload = cli._run_as_user(
                ["base", "+record-list", "--base-token", token,
                 "--table-id", table_id, "--limit", str(MAX_RECORDS)],
                timeout=90,
            )
            body = _render_records(payload)
            return ("表格 " + token[:6], body[:MAX_CHARS_PER_LINK]) if body else ("", "")

        if kind in ("docx", "docs"):
            # 直接复用 client.fetch_markdown：它已包含内嵌表格/电子表格还原
            body = cli.fetch_markdown(token)
            return ("链接文档", _trim_both_ends(body)) if body.strip() else ("", "")
        elif kind == "sheets":
            return "", ""  # 表格由 resolve.py 的 sheet 解析负责
        else:
            return "", ""
    except Exception as exc:  # noqa: BLE001
        log.warning("link_fetch_failed", kind=kind, token=token[:8], error=str(exc)[:140])
        return "", ""

    data = payload.get("data") or {}
    content = (data.get("markdown")
               or (data.get("document") or {}).get("content")
               or data.get("content") or "")
    if isinstance(content, dict):
        content = content.get("markdown") or ""
    content = str(content)[:MAX_CHARS_PER_LINK]
    title = str(data.get("title") or "链接文档")
    if not content.strip():
        return "", ""
    log.info("link_fetched", kind=kind, title=title[:20], chars=len(content))
    return title, content


def _trim_both_ends(body: str, limit: int = MAX_CHARS_PER_LINK) -> str:
    """超长文档：保留开头 + 所有表格块。

    数字类问题几乎都在表格里，按"截头"或"截尾"都会丢，所以单独把表格行全部保留。
    """
    if len(body) <= limit:
        return body
    lines = body.splitlines()
    table_lines = [ln for ln in lines if ln.lstrip().startswith("|")]
    tables = "\n".join(table_lines) if table_lines else ""
    head_budget = max(2000, limit - len(tables) - 200)
    head = body[:head_budget]
    if not tables:
        return head + "\n\n…（正文过长，已截断）…"
    return head[:4000] + "\n\n…（正文省略，以下为文档内全部表格）…\n" + tables


def fetch_question_links(cli, question: str) -> list[tuple[str, str, str]]:
    if cli is None:
        return []
    results: list[tuple[str, str, str]] = []
    for kind, token, url in extract_links(question):
        title, content = fetch_link(cli, kind, token, url)
        if content:
            results.append((title, url, content))
    return results
