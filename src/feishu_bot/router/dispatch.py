"""L2/L3：置信度判定 + 策略到路径/工具/预算的分发。"""

from __future__ import annotations

from dataclasses import dataclass, field

HIGH = 0.75
LOW = 0.50

# 策略 → 处理路径与预算（照 gpt-researcher 的 report_type 分档）
PLAN = {
    "quick_fact":   {"path": "pipeline", "level": "L1", "tools": ["search_notes", "open_section"],
                     "max_turns": 8, "timeout": 60, "rubric": False},
    "how_to":       {"path": "pipeline", "level": "L2", "tools": ["search_notes", "open_section", "find_related"],
                     "max_turns": 10, "timeout": 90, "rubric": False},
    "analysis":     {"path": "agent", "level": "L3",
                     "tools": ["search_notes", "open_section", "find_related", "follow_citation", "list_docs"],
                     "max_turns": 10, "timeout": 120, "rubric": True},
    "deep_research": {"path": "agent", "level": "L4",
                      "tools": ["search_notes", "open_section", "find_related", "follow_citation",
                                "fetch_link", "base_records", "search_conversations", "list_docs"],
                      "max_turns": 14, "timeout": 200, "rubric": True},
    "chitchat":     {"path": "reply", "level": "L1", "tools": [], "max_turns": 0, "timeout": 5, "rubric": False},
}


@dataclass(slots=True)
class Decision:
    strategy: str
    path: str
    level: str
    tools: list[str] = field(default_factory=list)
    max_turns: int = 4
    timeout: int = 60
    rubric: bool = False
    confidence: float = 0.0
    reason: str = ""
    rule: str = ""


def decide(rule_hit, classification: dict) -> Decision:
    """规则优先；没有规则时按分类置信度决定路径（低置信度直接上 agent）。"""
    if rule_hit is not None and rule_hit.action in ("refuse", "chitchat"):
        base = PLAN["chitchat"] if rule_hit.action == "chitchat" else PLAN["quick_fact"]
        return Decision(strategy=rule_hit.action, path=rule_hit.action, level=base["level"],
                        tools=[], max_turns=0, timeout=10, rubric=False,
                        confidence=1.0, reason=rule_hit.note or rule_hit.rule_id, rule=rule_hit.rule_id)

    if rule_hit is not None and rule_hit.action == "agent":
        strategy = rule_hit.strategy or "deep_research"
        plan = PLAN.get(strategy, PLAN["deep_research"])
        return Decision(strategy=strategy, path="agent", level=plan["level"], tools=plan["tools"],
                        max_turns=plan["max_turns"], timeout=plan["timeout"], rubric=plan["rubric"],
                        confidence=1.0, reason=rule_hit.note or rule_hit.rule_id, rule=rule_hit.rule_id)

    strategy = classification.get("strategy", "how_to")
    confidence = float(classification.get("confidence", 0.6))
    plan = PLAN.get(strategy, PLAN["how_to"])

    path = plan["path"]
    level = plan["level"]
    if path == "pipeline" and confidence < HIGH:
        # 不确定就给一次升级机会：走 agent，但预算按分析档
        path, level = "agent", "L3"
        plan = PLAN["analysis"]
    elif path == "agent" and confidence < LOW:
        path, level = "agent", "L4"
        plan = PLAN["deep_research"]

    return Decision(strategy=strategy, path=path, level=level, tools=plan["tools"],
                    max_turns=plan["max_turns"], timeout=plan["timeout"], rubric=plan["rubric"],
                    confidence=confidence, reason=classification.get("reason", ""),
                    rule=rule_hit.rule_id if rule_hit else "")
