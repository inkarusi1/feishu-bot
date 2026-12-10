"""Agent 主循环：规划 → 工具调用 → 作答 → 引用校验。

参考 openai-agents-python 的 Runner 与 gpt-researcher 的 planner/executor：
- 模型决定调用哪个工具，我们执行并把结果回灌
- 有步数/时间预算，超了强制收尾
- 失败自动降级（返回 None，由上层回退到单轮管线）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..answer.citations import format_sources
from ..logging import get_logger
from . import prompts
from .tools import TOOL_SPECS, ToolBox

log = get_logger("agent")


@dataclass(slots=True)
class AgentResult:
    text: str
    sources: list[str]
    steps: int
    used_chunks: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


class AgentLoop:
    def __init__(self, llm, store, retriever, settings, searcher=None) -> None:
        self.llm = llm
        self.store = store
        self.retriever = retriever
        self.searcher = searcher
        self.settings = settings

    def run(
        self,
        question: str,
        *,
        history: list[dict] | None = None,
        progress=None,
        deep: bool = False,
        extra_context: str = "",
        max_steps_override: int | None = None,
        budget_override: int | None = None,
    ) -> AgentResult | None:
        started = time.perf_counter()
        max_steps = max_steps_override or (
            self.settings.agent_deep_max_steps if deep else self.settings.agent_max_steps
        )
        budget = budget_override or (self.settings.agent_timeout * (2 if deep else 1))
        box = ToolBox(self.store, self.retriever, self.searcher)

        messages: list[dict] = [{"role": "system", "content": prompts.SYSTEM}]
        for turn in (history or [])[-6:]:
            role = "user" if turn["role"] == "user" else "assistant"
            messages.append({"role": role, "content": turn["content"][:400]})
        user_content = question
        if extra_context:
            user_content = f"{question}\n\n以下是已经查到的资料（可能包含全文），请直接基于它作答：\n{extra_context[:28000]}"
        messages.append({"role": "user", "content": user_content})

        steps = 0
        last_content = ""
        for step in range(1, max_steps + 1):
            if step == 3:
                read_list = "、".join(f"《{c.citation}》" for _, c in list(box.used.items())[:8])
                hint = "如果已经能回答，请现在就作答，不要再检索。"
                if read_list:
                    hint += f"\n你已读：{read_list}；这些内容不算「未覆盖」。"
                messages.append({"role": "user", "content": hint})
            if (time.perf_counter() - started) > budget:
                messages.append({"role": "user", "content": prompts.FINALIZE_HINT})
                break
            step_started = time.perf_counter()
            try:
                reply = self.llm.chat(messages, tools=TOOL_SPECS, reasoning_effort="low")
            except Exception as exc:  # noqa: BLE001
                log.error("agent_llm_failed", error=str(exc)[:200], step=step)
                return None
            log.info("agent_step", step=step, ms=int((time.perf_counter() - step_started) * 1000),
                     tools=[c["name"] for c in reply.tool_calls], chars=len(reply.content or ""))

            if reply.tool_calls:
                steps = step
                messages.append({
                    "role": "assistant",
                    "content": reply.content or "",
                    "tool_calls": [
                        {"id": call["id"], "type": "function",
                         "function": {"name": call["name"], "arguments": _dumps(call["arguments"])}}
                        for call in reply.tool_calls
                    ],
                })
                for call in reply.tool_calls:
                    result = box.call(call["name"], call["arguments"])
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                    if progress:
                        _safe_progress(progress, call["name"], call["arguments"], result)
                continue

            last_content = reply.content
            break

        if not last_content:
            # 预算耗尽：把已读清单回灌，让模型就着已有材料作答
            read_list = "、".join(f"《{c.citation}》" for _, c in list(box.used.items())[:10])
            messages.append({"role": "user", "content": (
                prompts.FINALIZE_HINT
                + (f"\n\n你已经读过的内容：{read_list}\n这些内容里有的就不要说「未覆盖」。" if read_list else "")
            )})
            try:
                reply = self.llm.chat(messages, reasoning_effort="low")
                last_content = reply.content
            except Exception as exc:  # noqa: BLE001
                log.error("agent_finalize_failed", error=str(exc)[:200])
                return None

        if not last_content:
            return None

        cited = _extract_citations(last_content)
        used = list(box.used.items())
        sources: list[str] = []
        # 把内部 chunk_id 映射成对用户友好的 [1][2][3]
        index_of: dict[str, int] = {}
        for cid in cited:
            chunk = box.used.get(cid)
            if not chunk:
                continue
            if cid not in index_of and len(sources) < 5:
                sources.append(chunk.citation)
                index_of[cid] = len(sources)
            if cid in index_of:
                last_content = last_content.replace(f"[{cid}]", f"[{index_of[cid]}]")
        # 兜底：正文里残留的未映射 id 一律去掉
        import re as _re
        last_content = _re.sub(r"\[c\d{1,6}\]", "", last_content)
        if not sources:
            # 模型没标引用：退化成「用过的片段」前 3 条，并在正文标注
            sources = [c.citation for _, c in used[:3]]


        elapsed = int((time.perf_counter() - started) * 1000)
        log.info("agent_done", steps=steps, cited=len(cited), sources=len(sources), elapsed_ms=elapsed)
        return AgentResult(
            text=last_content,
            sources=sources,
            steps=steps,
            used_chunks=[cid for cid, _ in used],
            cited=cited,
            elapsed_ms=elapsed,
        )


def _dumps(value) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


def _extract_citations(text: str) -> list[str]:
    import re

    found = re.findall(r"\[(c\d{1,6})\]", text)
    seen: list[str] = []
    for cid in found:
        if cid not in seen:
            seen.append(cid)
    return seen


def _safe_progress(progress, name: str, args: dict, result: str) -> None:
    """把工具调用翻译成人话，推到进度卡片。"""
    try:
        count = result.count('"chunk_id"') or None
        if name == "search_notes":
            desc = f"检索「{str(args.get('query', ''))[:24]}」" + (f" → {count} 段" if count else "")
        elif name == "open_section":
            desc = f"展开《{str(args.get('heading_contains', ''))[:20]}》"
        elif name == "grep_notes":
            desc = f"grep「{str(args.get('pattern', ''))[:20]}」"
        elif name == "neighbors":
            desc = "补上下文"
        elif name == "list_docs":
            desc = "查看文档清单"
        elif name == "recent_notes":
            desc = "查看最近记录"
        else:
            desc = name
        progress(f"🔧 {desc}")
    except Exception:  # noqa: BLE001
        pass
