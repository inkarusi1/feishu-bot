"""问题难度分级：先判类型，再决定查多少、答多长、花多久。

参考 semantic-router（按意图分流）与 gpt-researcher（depth/breadth 可配）的思路：
不是所有问题都值得同样的检索深度和答案长度。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Level:
    name: str
    max_chars: int      # 答案软上限
    max_steps: int      # Agent 最多工具步数
    budget_s: int       # 时间预算（超时不中断，只收口）
    context_mode: str   # single | full | outline | mapreduce
    shape: str          # terse | bullets | analysis | sections


LEVELS = {
    "L1": Level("L1", 200, 1, 15, "single", "terse"),
    "L2": Level("L2", 560, 2, 30, "full", "bullets"),
    "L3": Level("L3", 900, 4, 50, "outline", "analysis"),
    "L4": Level("L4", 1800, 6, 90, "mapreduce", "sections"),
}

def is_followup_expand(question: str) -> bool:
    return question.strip() in ("展开", "展开讲讲", "详细点", "说详细", "继续", "展开说说")
