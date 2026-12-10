"""飞书卡片构造：进度提示与最终答案都用卡片，便于原地更新。

为什么用卡片：飞书 `message.patch` 只支持 interactive 消息，
纯文本消息无法原地修改，只能再发一条（刷屏）。
"""

from __future__ import annotations

import re

import json

TEMPLATES = {
    "progress": "grey",
    "answer": "blue",
    "refuse": "orange",
    "error": "red",
}


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\n")


def make_card(
    title: str,
    body: str,
    *,
    subtitle: str = "",
    footer: str = "",
    template: str = "blue",
    buttons: list[dict] | None = None,
) -> str:
    elements: list[dict] = []
    if subtitle:
        elements.append(
            {"tag": "div", "text": {"tag": "lark_md", "content": f"**{subtitle}**"}}
        )
    elements.append({"tag": "div", "text": {"tag": "lark_md", "content": body}})
    if buttons:
        elements.append(
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": btn.get("text", "按钮")},
                        "type": btn.get("type", "default"),
                        "value": btn.get("value", {}),
                    }
                    for btn in buttons
                ],
            }
        )
    if footer:
        elements.append({"tag": "note", "elements": [{"tag": "plain_text", "content": footer}]})

    card = {
        "config": {"wide_screen_mode": True, "update_multi": True},
        "header": {
            "template": TEMPLATES.get(template, "blue"),
            "title": {"tag": "plain_text", "content": title},
        },
        "elements": elements,
    }
    return json.dumps(card, ensure_ascii=False)


def progress_card(stage: str, detail: str = "", elapsed: float = 0) -> str:
    """处理中的卡片：不带标题/品牌，像同事随手发的一句。"""
    elapsed_text = f"（{elapsed:.0f}s）" if elapsed >= 5 else ""
    body = f"{stage}{elapsed_text}"
    if detail:
        body += f"\n\n<font color='grey'>{detail}</font>"
    return _plain_card(body, template="grey")


def _md(text: str) -> str:
    """卡片 2.0 的 markdown 元素支持完整 markdown，不再做降级清洗。"""
    return text


def _card(elements: list[dict]) -> str:
    return json.dumps({
        "schema": "2.0",
        "config": {"update_multi": True, "width_mode": "fill"},
        "body": {"elements": elements},
    }, ensure_ascii=False)


def _plain_card(body: str, template: str = "default") -> str:
    return _card([{"tag": "markdown", "element_id": "main", "content": _md(body)}])


def progress_card(stage: str, detail: str = "", elapsed: float = 0) -> str:
    elapsed_text = f"（{elapsed:.0f}s）" if elapsed >= 5 else ""
    body = f"{stage}{elapsed_text}"
    if detail:
        body += f"\n\n<font color='grey'>{detail}</font>"
    return _plain_card(body)


def _split_head_details(text: str) -> tuple[str, str]:
    """把答案拆成「结论段」和「细节」，细节进折叠面板。"""
    marker = "\n\n"
    idx = text.find(marker)
    if idx < 0 or idx > 400:
        return text, ""
    return text[:idx].strip(), text[idx:].strip()


def _process_block(trace: list[dict], route: str, elapsed_ms: int) -> dict | None:
    """回答开头的「查看检索过程」折叠面板（只放摘要，不放原文）。"""
    if not trace or len(trace) < 2:
        return None
    lines = [f"路线：{route or 'agent'} · {len(trace)} 步 · {elapsed_ms / 1000:.0f}s", ""]
    for index, step in enumerate(trace, 1):
        args = step.get("args") or {}
        brief = "，".join(f"{k}={v}" for k, v in list(args.items())[:2])[:60]
        lines.append(f"{index}. `{step.get('tool', '?')}`（{brief}） · {step.get('ms', 0)}ms · "
                     f"{step.get('chars', 0)} 字")
    return {
        "tag": "collapsible_panel",
        "expanded": False,
        "header": {"title": {"tag": "plain_text",
                             "content": f"查看检索过程（{len(trace)} 步 · {elapsed_ms / 1000:.0f}s）"},
                   "vertical_align": "center"},
        "elements": [{"tag": "markdown", "element_id": "process", "content": "\n".join(lines)}],
    }


def _split_answer(text: str) -> tuple[str, str, str]:
    """把答案拆成 (结论段, 详细分析, 来源块)。来源块单独放在卡片底部。"""
    body, sep, sources = text.partition("\n来源：")
    body = body.strip()
    if not sep:
        body, sep, sources = text.partition("\n\n来源：")
    source_block = ("来源：" + sources).strip() if sources.strip() else ""

    paragraphs = [p for p in body.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs[0].strip(), "\n\n".join(paragraphs[1:]).strip(), source_block
    # 单段但很长：在第一行之后切开，保证仍有「展开」可看
    if len(body) > 400:
        head, _, rest = body.partition("\n")
        if rest.strip():
            return head.strip(), rest.strip(), source_block
    return body, "", source_block


def answer_card(answer_text: str, sources: list[str], grounded: bool,
                trace: list[dict] | None = None, route: str = "", elapsed_ms: int = 0) -> str:
    """结构：过程（折叠）→ 结论 → 详细分析（折叠）→ 来源。"""
    head, details, source_block = _split_answer(answer_text or "")
    if not source_block and sources:
        source_block = "来源：\n" + "\n".join(sources[:6])

    elements: list[dict] = []
    process = _process_block(trace or [], route, elapsed_ms)
    if process:
        elements.append(process)

    # 表格放正文（折叠里看不见表，等于没用）；其余细节仍折叠
    body = head or "（无内容）"
    if details and re.search(r"^\s*\|.+\|", details, re.M):
        table_lines = [ln for ln in details.splitlines() if ln.strip().startswith("|")]
        rest = [ln for ln in details.splitlines() if not ln.strip().startswith("|")]
        body = body + "\n\n" + "\n".join(table_lines)
        details = "\n".join(rest).strip()
        if not details:
            details = ""

    elements.append({"tag": "markdown", "element_id": "head", "content": _md(body)})

    if details:
        elements.append({
            "tag": "collapsible_panel",
            "expanded": False,
            "header": {"title": {"tag": "plain_text", "content": "展开看详细分析"},
                       "vertical_align": "center"},
            "elements": [{"tag": "markdown", "element_id": "detail", "content": _md(details)}],
        })
    if source_block:
        elements.append({"tag": "markdown", "element_id": "sources", "content": _md(source_block)})
    return _card(elements)


def answer_cards(answer_text: str, sources: list[str], grounded: bool,
                 trace: list[dict] | None = None, route: str = "",
                 elapsed_ms: int = 0) -> list[str]:
    """超长答案拆成多张卡（标注 1/2），保证不丢内容。"""
    card = answer_card(answer_text, sources, grounded, trace=trace, route=route,
                       elapsed_ms=elapsed_ms)
    if len(card.encode("utf-8")) <= 28_000:
        return [card]
    limit = 5_000
    chunks: list[str] = []
    text = answer_text
    while text:
        cut = text[:limit]
        for mark in ("\n\n", "。", "\n"):
            idx = cut.rfind(mark)
            if idx > limit * 0.5:
                cut = cut[: idx + 1]
                break
        chunks.append(cut)
        text = text[len(cut):]
    total = len(chunks)
    return [answer_card(f"（{i}/{total}）\n\n{c}", sources if i == total else [], grounded)
            for i, c in enumerate(chunks, 1)]


def error_card(detail: str) -> str:
    return _plain_card(f"这边出错了：{detail}\n\n可以直接问他本人，或者稍后再试。")
