"""执行：并行跑计划里的工具步骤，结果进证据台账。"""

from __future__ import annotations

import concurrent.futures
import time

from ..logging import get_logger

log = get_logger("agent.executor")

MAX_RESULT_CHARS = 60000
# 抓资料类工具不轻易截断：表格/长文档需要完整内容才能答准
TOOL_LIMITS = {"open_section": 8000, "search_notes": 3000, "fetch_link": 60000,
               "base_records": 6000, "list_recent_conversations": 3000,
               "context_around": 4000, "search_memory": 4000}


def execute(steps: list[dict], handlers: dict, trace: list[dict],
            timeout: float = 60, on_step=None) -> list[dict]:
    """返回 [{tool, args, output}]；每步结果截断，失败也记录。"""

    def _run(step: dict) -> dict:
        tool = step["tool"]
        args = step.get("args") or {}
        started = time.perf_counter()
        if on_step:
            try:
                on_step(step["tool"])
            except Exception:  # noqa: BLE001
                pass
        output = ""
        try:
            handler = handlers.get(tool)
            if handler is None:
                raise RuntimeError(f"未知工具 {tool}")
            output = str(handler(args))
        except Exception as exc:  # noqa: BLE001
            from ..feishu.credentials import classify_error, error_message

            kind = classify_error(str(exc))
            output = error_message(kind, str(exc))
            log.warning("step_failed", tool=tool, kind=kind, error=str(exc)[:120])
        elapsed = int((time.perf_counter() - started) * 1000)
        trace.append({"tool": tool,
                      "args": {k: str(v)[:30] for k, v in args.items()},
                      "ms": elapsed, "chars": len(output)})
        limit = TOOL_LIMITS.get(tool, MAX_RESULT_CHARS)
        return {"tool": tool, "args": args, "output": output[:limit]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(_run, steps))
