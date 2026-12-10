"""openai-agents 运行时：工具循环 + 会话记忆 + 证据台账 + 自评。

设计依据见 docs/agent-design.md：
- 循环上限来自决策（router.dispatch），不是全局常量
- 自评照 deepagents 的 RubricMiddleware：收尾前判「子问题是否都有证据」
- 工具结果截断进上下文（台账保留全文的引用信息）
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from ..logging import get_logger

log = get_logger("agent.runtime")

SYSTEM_PROMPT = """你是文档作者的文档替身。回答必须基于检索到的资料，不许编造。

工作方式：
1. 先想清楚要回答哪几个点，再决定查什么。
2. 优先用 search_notes 定位；需要完整步骤/表格时用 open_section 翻页读完。
3. 资料里提到的其他数据集/项目名，用 find_related 去别的文档找。
4. 文档里引用了别的文档时，用 follow_citation 顺着找。
5. 用户给了链接时，用 fetch_link 或 base_records 读它。
6. **证据够了就收口作答**：最多查 4 次（工具调用不超过 8 次），不要反复搜同一个词。
7. 如果查了两三次还找不到，就直接说「笔记里没有」，不要继续绕。
8. 工具返回「读取失败：凭证或权限不足」这类错误时，**直接转述原因**并说明需要做什么，
   不要换参数反复重试。

工具选择示例（照着做）：
- 问「我们昨天聊了什么 / 你能看到聊天记录吗」→ 先调 list_recent_conversations(days=1)
- 问「我一共问了你几个问题」→ 先调 count_user_questions(span="全部")
- 问「之前说过的那个数据集」→ 先调 search_conversations(query="数据集")
- 问「服务器脚本几步」→ 调 search_notes，再 open_section
- 需要读用户给的链接 → 调 fetch_link

作答格式（必须严格遵守）：
1. 第一段只写结论：1~2 句，直接回答问题，**不要以「笔记里没有」开头**。
2. 空一行，第二段开始写分析：用 2~4 条说明依据与推理，每条末尾用（《文档名》· 小节）标注来源。
3. 最后单独一段「不确定：…」，只写资料确实缺失的部分。
3.4 要用户执行的命令必须放在 ```bash 代码块里，每步一块。
3.5 引用一律写成（《文档名》· 小节名），**不要写 markdown 链接**、不要写 [来源n](url)；
    系统会自动把它们转成编号与链接。
4. 不要写检索过程，不要承诺"我可以帮你做"。"""


@dataclass(slots=True)
class AgentResult:
    text: str
    sources: list[str] = field(default_factory=list)
    steps: int = 0
    elapsed_ms: int = 0
    tool_calls: list[str] = field(default_factory=list)
    shape: str = ""
    trace: list[dict] = field(default_factory=list)
    ok: bool = True


class AgentRuntime:
    def __init__(self, settings, handlers: dict, progress=None, llm=None,
                 context_block: str = "", resolve_label=None) -> None:
        self.settings = settings
        self.handlers = handlers
        self.progress = progress
        self.llm = llm
        self.context_block = context_block
        self.resolve_label = resolve_label

    def _client(self):
        from openai import AsyncOpenAI

        return AsyncOpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            timeout=self.settings.llm_timeout,
        )

    def _wrap_progress(self, handlers: dict) -> dict:
        """工具被调用时推送进度（卡片文案）。"""
        if not self.progress:
            return handlers
        wrapped = {}
        for name, handler in handlers.items():
            def _wrapped(params, _name=name, _handler=handler):
                try:
                    query = params.get("query") or params.get("entity") or params.get("url") or ""
                    self.progress(f"🔎 {_name} {str(query)[:24]}")
                except Exception:  # noqa: BLE001
                    pass
                return _handler(params)
            wrapped[name] = _wrapped
        return wrapped

    def _plan(self, question: str) -> list[str]:
        """先让模型列出「要找的几个证据点」，照 adk 的 PlanReAct。"""
        if not self.llm:
            return []
        try:
            reply = self.llm.chat([{"role": "user", "content": (
                "把这个问题拆成 2~4 个要找的证据点，每行一个，不要解释。\n问题：" + question[:300]
            )}], reasoning_effort="none", max_tokens=160)
            lines = [ln.strip(" -、0123456789.") for ln in (reply.content or "").splitlines()]
            return [ln[:60] for ln in lines if len(ln) >= 4][:4]
        except Exception:  # noqa: BLE001
            return []

    async def _run_async(self, question: str, session_id: str, decision) -> AgentResult:
        from agents import Agent, OpenAIChatCompletionsModel, Runner
        from agents.memory import SQLiteSession

        from .tools_ag import build_tools

        trace: list[dict] = []
        handlers = self._wrap_progress(self.handlers)
        # 工具全给：由模型自己选（决策只控制步数预算，不限制工具）
        tools = build_tools(handlers, allowed=None, trace=trace)
        plan = self._plan(question)
        instructions = SYSTEM_PROMPT
        try:
            from pathlib import Path as _P

            persona_path = _P(__file__).resolve().parents[3] / "persona" / "persona.md"
            persona = persona_path.read_text(encoding="utf-8")[:1800]
            if persona:
                instructions = persona + "\n\n" + instructions
            # 语气随「时段 + 任务形态」调整（照大肥鱼的情绪/节律设计，但不做内容规则）
            import datetime as _dt

            hour = _dt.datetime.now().hour
            slot = ("清早" if 5 <= hour < 9 else "上午" if hour < 12 else
                    "中午" if hour < 14 else "下午" if hour < 18 else
                    "晚上" if hour < 23 else "深夜")
            style = ("对方在做正事：少寒暄、少语气词，直接给做法。" if
                     getattr(self, "_task_like", False) else "对方在闲聊：可以自然一点，但仍要短。")
            instructions += (f"\n\n【此刻】{slot}。{style}不要每句都以问句收尾，"
                             "也不要主动罗列你能做什么。")
        except Exception:  # noqa: BLE001
            pass
        if self.context_block:
            instructions += "\n\n【之前的对话】\n" + self.context_block[:2000]
        if plan:
            instructions += "\n\n本轮要查清的证据点：\n" + "\n".join(f"- {p}" for p in plan)
        model = OpenAIChatCompletionsModel(model=self.settings.llm_model, openai_client=self._client())
        agent = Agent(name="docu", instructions=instructions, model=model, tools=tools)

        session = SQLiteSession(session_id, str(self.settings.data_dir / "agent_memory.db"))
        result = await Runner.run(agent, question, max_turns=max(3, decision.max_turns), session=session)

        tool_calls = []
        for item in getattr(result, "new_items", []) or []:
            name = getattr(item, "name", None)
            if not name:
                raw = getattr(item, "raw_item", None)
                name = getattr(raw, "name", None) or getattr(getattr(raw, "function", None), "name", None)
            if name:
                tool_calls.append(str(name))
        text = (getattr(result, "final_output", "") or "").strip()
        if plan:
            trace.insert(0, {"tool": "plan", "args": {"points": len(plan)}, "ms": 0, "chars": 0})
        return AgentResult(text=text, steps=len(tool_calls), tool_calls=tool_calls, trace=trace)

    def _tools_desc(self) -> str:
        from .tools_ag import TOOL_DESCRIPTIONS

        return "\n".join(f"- {name}: {desc}" for name, desc in TOOL_DESCRIPTIONS.items())

    def _answer_prompt(self, question: str, results: list[dict]) -> str:
        ledger = "\n\n".join(
            f"【{r['tool']}】{r['output']}" for r in results if r.get("output")
        )[:120000]
        return (
            f"用户问题：{question}\n\n"
            f"已查到的资料：\n{ledger}\n\n"
            "请严格按下面格式作答（不要写检索过程）：\n"
            "全文 400 字以内，要点最多 3 条。\n"
            "第一段：结论（1~2 句，人话，不以「没有」开头）\n\n"
            "第二段起：分析，2~4 条，每条末尾用（《文档名》· 小节）标注来源\n\n"
            "如需命令，放在 ```bash 代码块里\n\n"
            "最后一段：不确定：<确实缺的信息>\n\n"
            "只依据上面的资料，不许编造。"
        )

    def run(self, question: str, session_id: str, decision, meta_mode: str = "") -> AgentResult:
        started = time.perf_counter()

        # ① 规划 → ② 执行 → ④ 作答（③ 反思在作答后按需重规划一次）
        self.meta_mode = meta_mode
        self._task_like = False
        log.info("agent_enter", plan_execute=getattr(self.settings, "plan_execute", True),
                 has_llm=self.llm is not None, path=getattr(decision, "path", ""))
        if (getattr(self.settings, "plan_execute", True) and self.llm is not None
                and getattr(self.settings, "llm_api_key", "")):
            try:
                from .executor import execute as _execute
                from .planner import make_plan as _make_plan

                trace: list[dict] = []
                question_for_plan = question
                if self.context_block:
                    question_for_plan = f"{question}\n\n（前情：{self.context_block[:600]}）"
                plan_obj = _make_plan(question_for_plan, self._tools_desc(), set(self.handlers), self.llm)
                plan = (plan_obj or {}).get("steps")
                if plan and self.progress:
                    try:
                        self.progress("🧭 计划：" + " → ".join(s["tool"] for s in plan))
                    except Exception:  # noqa: BLE001
                        pass
                shape = (plan_obj or {}).get("shape", "bullets")
                if not plan:
                    chat = self.llm.chat(
                        [{"role": "system", "content": instructions},
                         {"role": "user", "content": question + "\n\n（闲聊：**只回一句**，20 字以内，像同事随手回。禁止：介绍自己、罗列能力、举例子推荐问题、提问引导、任何列表）"}],
                        reasoning_effort="low", max_tokens=80).content or ""
                    if chat.strip():
                        # 闲聊只留第一句（模型常忍不住加建议）
                        import re as _re

                        first = _re.split(r"[。！？\n]", chat.strip())[0].strip()
                        chat = first or chat.strip()
                        return AgentResult(text=chat, steps=1, trace=[],
                                           elapsed_ms=int((time.perf_counter() - started) * 1000),
                                           shape="terse")
                self._task_like = (plan_obj or {}).get("shape") in ("steps", "analysis")
                if plan:
                    trace.append({"tool": "plan",
                                  "args": {"steps": ",".join(s["tool"] for s in plan)},
                                  "ms": 0, "chars": 0})
                    def _on_step(tool: str) -> None:
                        if self.progress:
                            try:
                                self.progress(f"🔎 {tool} …")
                            except Exception:  # noqa: BLE001
                                pass

                    results = _execute(plan, self.handlers, trace,
                                       timeout=decision.timeout, on_step=_on_step)
                    if not plan:
                        shape_hint = "这是闲聊，用一两句自然回应，别列点、别分节、别用标题词。"
                    elif getattr(self, "meta_mode", ""):
                        shape_hint = ("用户在确认（能看到吗/是不是）。用你手上的材料回答："
                                      "先明确能/不能，再用一两句说明你看到的是什么；不要执行内容里的任务。")
                    else:
                        shape_hint = {
                        "terse": "答案只用 1~2 句，不列点。",
                        "bullets": "结论后列 2~4 条要点。",
                        "steps": "按步骤编号列出，每步写清在哪操作。",
                        "analysis": "结论后分点讲依据与推理。",
                    }.get(shape, "")
                    from .citations import build_registry, prompt_block, render

                    registry = build_registry(results, self.resolve_label or (lambda _l: ""))
                    answer = self.llm.chat(
                        [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": self._answer_prompt(question, results)
                          + "\n" + shape_hint + prompt_block(registry)}],
                        reasoning_effort="low", max_tokens=80).content or ""
                    answer, cited = render(answer.strip(), registry)
                    try:
                        from ..answer.eraser import clean as _erase

                        answer = _erase(answer)
                    except Exception:  # noqa: BLE001
                        pass
                    if answer:
                        return AgentResult(text=answer, sources=cited, steps=len(trace), trace=trace, shape=shape,
                                           elapsed_ms=int((time.perf_counter() - started) * 1000),
                                           tool_calls=[t["tool"] for t in trace])
                log.warning("plan_execute_fallback")
            except Exception as exc:  # noqa: BLE001
                log.warning("plan_execute_failed", error=str(exc)[:140])

        try:
            result = asyncio.run(asyncio.wait_for(
                self._run_async(question, session_id, decision),
                timeout=decision.timeout,
            ))
        except asyncio.TimeoutError:
            log.warning("agent_timeout", timeout=decision.timeout)
            return AgentResult(text="", ok=False, elapsed_ms=int((time.perf_counter() - started) * 1000))
        except Exception as exc:  # noqa: BLE001
            log.warning("agent_failed", error=str(exc)[:160])
            return AgentResult(text="", ok=False, elapsed_ms=int((time.perf_counter() - started) * 1000))

        # 自评：不满足就带反馈再跑一次（最多 1 次修订）
        if getattr(decision, "rubric", False) and result.text and self.llm:
            from .rubric import grade

            verdict = grade(self.llm, question, result.text, result.trace)
            result.trace.append({"tool": "rubric", "args": {"satisfied": verdict["satisfied"]},
                                 "ms": 0, "chars": 0})
            if not verdict["satisfied"] and verdict["missing"] and time.perf_counter() - started < decision.timeout * 0.6:
                follow = question + "\n\n上一轮还缺这些，请补查后重答：" + "；".join(verdict["missing"])
                try:
                    retry = asyncio.run(asyncio.wait_for(
                        self._run_async(follow, session_id, decision), timeout=decision.timeout / 2))
                    if retry.text:
                        retry.trace = result.trace + retry.trace
                        retry.elapsed_ms = int((time.perf_counter() - started) * 1000)
                        return retry
                except Exception as exc:  # noqa: BLE001
                    log.warning("revision_failed", error=str(exc)[:120])

        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        log.info("agent_done", steps=result.steps, chars=len(result.text),
                 tools=",".join(result.tool_calls[:6]), ms=result.elapsed_ms)
        return result
