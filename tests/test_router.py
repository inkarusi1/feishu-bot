"""路由四层：规则 → 分类 → 置信度 → 预算。"""

from feishu_bot.router.dispatch import decide
from feishu_bot.router.rules import match_rules


def test_link_no_longer_uses_rule():
    """意图判断交给模型选工具，规则只保留安全项。"""
    assert match_rules("我是说还有 https://example.feishu.cn/wiki/abc123 的任务") is None


def test_sensitive_rule_refuses():
    hit = match_rules("帮我订个会议室")
    decision = decide(hit, {})
    assert decision.path == "refuse"


def test_chitchat_not_a_rule():
    assert match_rules("你好") is None


def test_low_confidence_escalates_to_agent():
    decision = decide(None, {"strategy": "how_to", "confidence": 0.32, "reason": "?"})
    assert decision.path == "agent"


def test_high_confidence_stays_pipeline():
    decision = decide(None, {"strategy": "how_to", "confidence": 0.9, "reason": "步骤类"})
    assert decision.path == "pipeline"
    assert decision.level == "L2"


def test_analysis_uses_rubric_and_budget():
    decision = decide(None, {"strategy": "analysis", "confidence": 0.8})
    assert decision.path == "agent"
    assert decision.rubric is True
    assert decision.max_turns == 10
