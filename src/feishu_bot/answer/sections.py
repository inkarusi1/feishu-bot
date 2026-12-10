"""按大节覆盖式提炼：保证多主题文档里每一大节都被照顾到。

背景：一篇文档里同时有「Audio 数据集」和「migration-v3」两条主线时，
模型会自己挑重点，只答一条。LlamaIndex 的 tree_summarize 与
gpt-researcher 的 depth 都是「先分块提炼再合并」，这里按「顶层小节」分块。
"""

from __future__ import annotations

from ..logging import get_logger

log = get_logger("sections")

MAX_GROUPS = 6
MIN_GROUP_CHARS = 300


def group_segments(segments: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, str, str]]]:
    """按「顶层小节」分组：标签形如《文档》· A › B › C，取 A 作为组名。"""
    groups: dict[str, list[tuple[str, str, str]]] = {}
    for label, url, body in segments:
        tail = label.split("》·", 1)[-1] if "》·" in label else label
        top = tail.split("›")[0].strip() or "正文"
        groups.setdefault(top, []).append((label, url, body))
    return groups


def _organize(llm, question: str, lines: list[str]) -> list[str]:
    """把分节结论重排成三段式；链接用占位符保护，避免模型改坏。"""
    import re as _re

    link_map: dict[str, str] = {}

    def _stash(match: _re.Match[str]) -> str:
        key = f"〔{len(link_map) + 1}〕"
        link_map[key] = match.group(0)
        return key

    protected = [_re.sub(r"（\[来源\d+\]\([^)]+\)）", _stash, line) for line in lines]
    prompt = (
        "把下面的分节结论重新组织成三块（只重组，不新增事实）：\n"
        "**已确认**：已经完成/确认的事实（带具体数字）\n"
        "**待办**：还没做、待补的\n"
        "**风险/不确定**：矛盾、缺失、需要留意的\n\n"
        "要求：每条一句话；必须原样保留 〔n〕 这类占位符；某一块没内容就不写这一块。\n\n"
        + "\n".join(protected)
    )
    try:
        reply = llm.chat([{"role": "user", "content": prompt}], reasoning_effort="low")
        text = (reply.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("organize_failed", error=str(exc)[:100])
        return []
    if not text:
        return []
    for key, original in link_map.items():
        text = text.replace(key, original)
    out = [ln for ln in text.splitlines() if ln.strip()]
    log.info("organized", lines=len(out), links=len(link_map))
    return out


def candidate(segments: list[tuple[str, str, str]]) -> bool:
    """按结构判定：至少 2 个顶层小节，且最大节不超过整体 80%（否则是单主题长文）。"""
    groups = group_segments(segments)
    sizes = {g: sum(len(b) for _, _, b in items) for g, items in groups.items()}
    total = sum(sizes.values()) or 1
    if len(sizes) < 2:
        return False
    return max(sizes.values()) / total <= 0.8


def coverage_answer(llm, question: str, segments: list[tuple[str, str, str]]) -> tuple[str, list[tuple[str, str]]]:
    """每个大节各提炼一次，再合并；返回 (答案, [(label, url)])。"""
    groups = group_segments(segments)
    # 只保留有实质内容的大节，避免把目录级/空节也拿去问
    groups = {g: items for g, items in groups.items()
              if sum(len(b) for _, _, b in items) >= MIN_GROUP_CHARS}
    items = sorted(groups.items(), key=lambda kv: -sum(len(b) for _, _, b in kv[1]))[:MAX_GROUPS]

    lines: list[str] = []
    used: list[tuple[str, str]] = []
    for name, group in items:
        body = "\n".join(b for _, _, b in group)[:8000]
        prompt = (
            f"问题：{question}\n\n"
            f"下面是笔记里「{name}」这一大节的内容。请提取这一节里与问题相关的**具体事实**：\n"
            "包括数字、对象名、做完/没做完的结论、待办。一到三句话，直接说内容，不要复述节名。\n"
            "只有这一节完全没有相关内容时，才回「无」。\n\n" + body
        )
        try:
            reply = llm.chat([{"role": "user", "content": prompt}], reasoning_effort="low")
            text = (reply.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            log.warning("section_extract_failed", section=name[:20], error=str(exc)[:100])
            continue
        cleaned = text.strip("。 ")
        if len(cleaned) > 260:  # 每条别太长，避免整体被截断
            cut = cleaned[:260]
            for mark in ("。", "；", "！"):
                idx = cut.rfind(mark)
                if idx > 120:
                    cut = cut[: idx + 1]
                    break
            cleaned = cut.rstrip()
        # 模型有时只把节名复述回来，视为没答
        if not cleaned or cleaned in ("无", name) or len(cleaned) < 6:
            lines.append(f"- {name}：这一节没有直接结论")
            continue
        url = group[0][1]
        label = group[0][0]
        if (label, url) not in used:
            used.append((label, url))
        number = used.index((label, url)) + 1
        lines.append(f"- {name}：{cleaned}（[来源{number}]({url})）" if url else f"- {name}：{cleaned}（来源{number}）")

    if not lines:
        return "", []

    # 总述：把这些分节结论压成一两句，读起来先有结论
    summary = ""
    try:
        reply = llm.chat([{"role": "user", "content": (
            f"问题：{question}\n\n以下是各分节的结论：\n" + "\n".join(lines) +
            "\n\n请用一两句话总结整体情况，直接说结论，不要罗列分节。"
        )}], reasoning_effort="low")
        summary = (reply.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("coverage_summary_failed", error=str(exc)[:100])
    # 结构重组：把分节结论压成「已确认 / 待办 / 风险」三块（模型只重组，不许改链接）
    organized = _organize(llm, question, lines)
    if organized:
        lines = [summary, ""] if summary else []
        lines += organized
    elif summary:
        lines = [summary, ""] + lines
    log.info("coverage_answer", sections=len(lines), used=len(used))
    return "\n".join(lines), used
