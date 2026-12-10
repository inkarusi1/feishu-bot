"""出站清洗：去掉 AI 味的口癖句（照大肥鱼项目的「橡皮擦」思路）。"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

DEFAULT_PATTERNS = [
    r"作为(一个)?(AI|人工智能|语言模型)[，,]?",
    r"这是根据(他的|我的)?笔记整理的[：:，,]?",
    r"以上内容(取自|来自)下列笔记[^\n]*",
    r"希望(这|以上)(对|能帮到你|能对你有帮助)[^\n]*",
    r"如(有需要|需进一步)[^\n]*请(随时)?(告诉我|联系我)[。]?",
]


def _load_patterns() -> list[str]:
    path = Path(__file__).resolve().parents[3] / "persona" / "eraser.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        extra = [str(p) for p in (data.get("patterns") or [])]
        return DEFAULT_PATTERNS + extra
    except Exception:  # noqa: BLE001
        return DEFAULT_PATTERNS


def clean(text: str) -> str:
    if not text:
        return text
    body = text
    # 消息数组壳
    if body.strip().startswith("[") and body.strip().endswith("]"):
        try:
            import ast

            value = ast.literal_eval(body.strip())
            if isinstance(value, list) and all(isinstance(v, str) for v in value):
                body = "".join(value)
        except Exception:  # noqa: BLE001
            pass
    for pattern in _load_patterns():
        body = re.sub(pattern, "", body)
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body
