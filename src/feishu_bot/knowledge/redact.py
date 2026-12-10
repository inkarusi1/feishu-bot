"""索引前脱敏：把文档里的密钥/令牌替换成占位符。

为什么放在索引前而不是输出前：一旦进了索引，模型就可能把它背出来；
只有在入库时抹掉，才能保证「永远不被检索到」。
"""

from __future__ import annotations

import re

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("llm_key", re.compile(r"sk-[0-9a-fA-F]{32}")),
    ("generic_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{40,}")),
    ("github_ghp", re.compile(r"ghp_[A-Za-z0-9]{30,}")),
    ("tavily", re.compile(r"tvly-[A-Za-z0-9_-]{20,}")),
    ("aws_ak", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("aliyun_ak", re.compile(r"LTAI[A-Za-z0-9]{12,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("bearer", re.compile(r"Bearer\s+[A-Za-z0-9_\-\.]{24,}")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """返回 (脱敏后文本, 各类命中次数)。"""
    counts: dict[str, int] = {}
    for name, pattern in PATTERNS:
        text, hits = pattern.subn(f"[REDACTED:{name}]", text)
        if hits:
            counts[name] = hits
    return text, counts
