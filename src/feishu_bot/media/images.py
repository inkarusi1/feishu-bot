"""图片处理：下载 → base64 → 让模型读图。

只用一个模型（deepseek-v4.1-flash-mb）：实测能吃图；
若返回空（推理 token 吃光预算），提高 max_tokens 重试一次。
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

from ..logging import get_logger

log = get_logger("media")

MAX_IMAGE_BYTES = 5 * 1024 * 1024

DESCRIBE_PROMPT = (
    "这是一位同事发给我的图片，可能包含报错信息、代码、表格、白板或截图。\n"
    "请客观描述：① 图里有哪些关键文字（原样摘录报错、命令、标题）；② 这张图整体在讲什么。\n"
    "不要推测图片之外的信息，不要编造数字。用中文，200 字以内。"
)


def download_image(message_id: str, file_key: str, out_dir: Path, lark_cli: str = "lark-cli",
                   profile: str = "safari") -> Path | None:
    """用 lark-cli 下载消息里的图片，失败返回 None。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{file_key}.png"
    import os

    base = [lark_cli, "im", "+messages-resources-download",
            "--as", "user", "--message-id", message_id, "--file-key", file_key,
            "--type", "image", "--output", str(target), "--format", "json"]
    if os.environ.get("LARKSUITE_CLI_USER_ACCESS_TOKEN"):
        cmd = base
    else:
        # 走 sso-login 注入用户凭证（bot 身份读不到用户消息里的图片）
        cmd = ["sso-login", "lark", "exec", "--", *base]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            log.warning("download_failed", error=(proc.stderr or proc.stdout)[:160])
            return None
        if not target.exists():
            # CLI 可能按 Content-Disposition 改名
            for candidate in out_dir.glob(f"{file_key}*"):
                return candidate
            log.warning("download_missing_file", key=file_key)
            return None
        return target
    except Exception as exc:  # noqa: BLE001
        log.warning("download_error", error=str(exc)[:160])
        return None


def to_data_uri(path: Path) -> str:
    data = path.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"图片超过 {MAX_IMAGE_BYTES // 1024 // 1024}MB")
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def describe_image(llm, path: Path, extra_question: str = "") -> str:
    """让模型读图，返回文字描述；失败返回空串。"""
    try:
        data_uri = to_data_uri(path)
    except Exception as exc:  # noqa: BLE001
        log.warning("image_encode_failed", error=str(exc)[:120])
        return ""

    question = DESCRIBE_PROMPT
    if extra_question:
        question += f"\n\n用户随图问的是：{extra_question[:200]}"

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }]
    for attempt, tokens in enumerate((800, 1600), start=1):
        try:
            reply = llm.chat(messages, max_tokens=tokens, reasoning_effort="low")
            if reply.content.strip():
                log.info("image_described", chars=len(reply.content), attempt=attempt)
                return reply.content.strip()
            log.warning("image_empty_reply", attempt=attempt)
        except Exception as exc:  # noqa: BLE001
            log.warning("image_describe_failed", error=str(exc)[:160], attempt=attempt)
    return ""


def cleanup(path: Path | None) -> None:
    try:
        if path and path.exists():
            path.unlink()
    except OSError:
        pass
