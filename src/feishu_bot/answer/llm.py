"""LLM 客户端：优先 anthropic SDK 直连 模型网关，失败可退回 claude CLI。"""

from __future__ import annotations

import shutil
import subprocess

from ..logging import get_logger
from ..retry import TransientError, call_with_retry

log = get_logger("llm")


class AnthropicLlm:
    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int, timeout: int) -> None:
        import anthropic

        self._client = anthropic.Anthropic(
            base_url=base_url.rstrip("/"), api_key=api_key, timeout=timeout, max_retries=0
        )
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        def _call():
            message = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(block.text for block in message.content if getattr(block, "type", "") == "text")

        return call_with_retry(_call, attempts=3)


class OpenAiCompatLlm:
    """OpenAI 兼容网关（模型网关）：官方 openai SDK，不自己拼 HTTP。

    该网关会返回 reasoning_content，这里只取 content；推理长度记日志用于成本观察。
    """

    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int, timeout: int) -> None:
        import httpx
        from openai import OpenAI

        # 内网网关不需要代理；走系统代理会偶发 APIConnectionError（实测 1/3 失败）
        self.temperature = 0.0
        self._client = OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
            http_client=httpx.Client(trust_env=False, timeout=timeout),
        )
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        def _call() -> str:
            response = self._client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            choice = response.choices[0].message
            reasoning = getattr(choice, "reasoning_content", None) or ""
            if reasoning:
                log.debug("llm_reasoning", chars=len(reasoning))
            text = (choice.content or "").strip()
            if not text:
                # 推理模型可能把预算都花在 reasoning 上，视为可重试
                raise TransientError("模型返回空内容（可能 max_tokens 太小）")
            return text

        return call_with_retry(_call, attempts=1)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str = "low",
    ) -> ToolMessage:
        """带工具的一轮对话：返回文本或 tool_calls。

        reasoning_effort 对时延影响极大（实测 low 1.5s vs 默认 5s），
        工具步用 low，最终作答用 medium。
        """
        import json as _json

        def _call() -> ToolMessage:
            kwargs = dict(
                model=self.model,
                max_tokens=max_tokens or self.max_tokens,
                messages=messages,
                temperature=float(getattr(self, "temperature", 0.0)),  # 确定性：同问题同答案
            )
            if reasoning_effort:
                kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            response = self._client.chat.completions.create(**kwargs)
            usage = getattr(response, "usage", None)
            if usage is not None:
                try:
                    from ..logging import get_logger as _gl
                    _gl("llm").info("llm_usage", prompt=getattr(usage, "prompt_tokens", 0),
                                    completion=getattr(usage, "completion_tokens", 0))
                except Exception:  # noqa: BLE001
                    pass
            choice = response.choices[0]
            message = choice.message
            calls = []
            for call in (getattr(message, "tool_calls", None) or []):
                try:
                    args = _json.loads(call.function.arguments or "{}")
                except _json.JSONDecodeError:
                    args = {}
                calls.append({"id": call.id, "name": call.function.name, "arguments": args})

            text = (message.content or "").strip()
            # 输出被 max_tokens 截断时自动续写（最多 2 次），保证答案完整
            rounds = 0
            while (getattr(choice, "finish_reason", None) == "length" and not calls
                   and rounds < 2 and text):
                rounds += 1
                try:
                    more = self._client.chat.completions.create(
                        model=self.model,
                        max_tokens=max_tokens or self.max_tokens,
                        temperature=float(getattr(self, "temperature", 0.0)),
                        messages=[*messages,
                                  {"role": "assistant", "content": text},
                                  {"role": "user", "content": "继续，从断点接着写，不要重复已写内容，不要加前言。"}],
                        **({"extra_body": {"reasoning_effort": reasoning_effort}} if reasoning_effort else {}),
                    )
                except Exception:  # noqa: BLE001
                    break
                tail = (more.choices[0].message.content or "").strip()
                if not tail:
                    break
                text = text + tail
                if more.choices[0].finish_reason != "length":
                    break
            return ToolMessage(text, calls)

        return call_with_retry(_call, attempts=1)


class ToolMessage:
    """工具调用结果的轻量结构。"""

    def __init__(self, content: str, tool_calls: list[dict]) -> None:
        self.content = content
        self.tool_calls = tool_calls


class CliLlm:
    """兜底：调用本机 claude CLI（冷启动约 7s，但可用）。"""

    def __init__(self, binary: str = "claude", timeout: int = 180) -> None:
        if not shutil.which(binary):
            raise TransientError(f"找不到 {binary}")
        self.binary = binary
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int | None = None) -> ToolMessage:
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user = "\n".join(m["content"] for m in messages if m.get("role") == "user")
        return ToolMessage(self.complete(system, user), [])

    def complete(self, system: str, user: str) -> str:
        proc = subprocess.run(
            [self.binary, "-p", user, "--append-system-prompt", system],
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if proc.returncode != 0:
            raise TransientError(f"claude CLI 失败 rc={proc.returncode}: {(proc.stderr or '')[:200]}")
        return (proc.stdout or "").strip()


def build_llm(settings):
    backend = settings.resolved_llm
    if backend == "openai":
        return OpenAiCompatLlm(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
    if backend == "anthropic":
        return AnthropicLlm(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
    log.warning("llm_fallback_cli", reason="未配置 llm_base_url / llm_api_key")
    return CliLlm(timeout=settings.llm_timeout)
