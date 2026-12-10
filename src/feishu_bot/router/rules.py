"""L0 规则层：声明式规则，命中即短路（照 Haystack ConditionalRouter）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..logging import get_logger

log = get_logger("router.rules")


@dataclass(slots=True)
class RuleHit:
    rule_id: str
    action: str
    strategy: str = ""
    note: str = ""


def load_rules(path: Path | None = None) -> list[dict]:
    file = path or Path(__file__).with_name("rules.yaml")
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        return data.get("rules") or []
    except Exception as exc:  # noqa: BLE001
        log.warning("rules_load_failed", error=str(exc)[:120])
        return []


def match_rules(question: str, rules: list[dict] | None = None) -> RuleHit | None:
    text = question or ""
    for rule in rules if rules is not None else load_rules():
        if any(word in text for word in rule.get("when_any") or []):
            return RuleHit(rule["id"], rule.get("action", "pipeline"),
                           rule.get("strategy", ""), rule.get("note", ""))
        pattern = rule.get("when_regex")
        if pattern and re.search(pattern, text):
            return RuleHit(rule["id"], rule.get("action", "pipeline"),
                           rule.get("strategy", ""), rule.get("note", ""))
        if any(text.strip().startswith(prefix) for prefix in rule.get("when_prefix") or []):
            return RuleHit(rule["id"], rule.get("action", "pipeline"),
                           rule.get("strategy", ""), rule.get("note", ""))
        limit = rule.get("when_len_gt")
        if limit and len(text) > int(limit):
            return RuleHit(rule["id"], rule.get("action", "pipeline"),
                           rule.get("strategy", ""), rule.get("note", ""))
    return None
