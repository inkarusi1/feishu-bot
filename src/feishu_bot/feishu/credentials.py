"""sso-login 用户凭证的到期检查与单飞续期。

飞书 access_token 约 2 小时，refresh_token 约 30 天（每次刷新换发新的 30 天）。
问题不在有效期，而在**并发刷新**：一个线程正在轮换 refresh_token 时，
另一个线程拿旧 token 请求就会 auth 失败。
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ..logging import get_logger

log = get_logger("credentials")

_CONFIG_DIR = os.environ.get("FEISHU_BOT_SSO_CONFIG_DIR", "sso-login")
CRED_PATH = Path.home() / ".config" / _CONFIG_DIR / "lark-credentials.json"
LOCK_PATH = Path.home() / ".config" / _CONFIG_DIR / ".refresh.lock"
REFRESH_MARGIN = 300  # 距过期 <5 分钟就续期


def _read_expiry() -> float | None:
    try:
        data = json.loads(CRED_PATH.read_text(encoding="utf-8"))
        raw = data.get("expires_at") or ""
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        # Python 3.10 只认 3/6 位小数，飞书给 8 位，用正则规整
        import re as _re

        match = _re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.(\d+)(.*)$", raw)
        if match:
            head, frac, rest = match.groups()
            raw = f"{head}.{frac[:6].ljust(6, '0')}{rest}"
        return datetime.fromisoformat(raw).timestamp()
    except Exception:  # noqa: BLE001
        return None


def seconds_left() -> float | None:
    expiry = _read_expiry()
    return None if expiry is None else expiry - time.time()


def ensure_fresh(sso_login: str = "sso-login", force: bool = False) -> bool:
    """需要时续期；并发场景下只有一个线程真正刷新，其余等待。"""
    left = seconds_left()
    if not force and left is not None and left > REFRESH_MARGIN:
        return True

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        # 拿到锁后再看一眼：可能别的线程刚刷完
        left = seconds_left()
        if not force and left is not None and left > REFRESH_MARGIN:
            return True
        started = time.time()
        try:
            proc = subprocess.run(
                [sso_login, "lark", "--max-wait=5", "--format=json"],
                capture_output=True, text=True, timeout=120,
                env={**os.environ},
            )
            ok = '"ok":true' in (proc.stdout or "").replace(" ", "") or '"available":true' in (proc.stdout or "").replace(" ", "")
            log.info("credential_refreshed", ok=ok, ms=int((time.time() - started) * 1000))
            return ok
        except Exception as exc:  # noqa: BLE001
            log.warning("credential_refresh_failed", error=str(exc)[:120])
            return False
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


AUTH_HINTS = ("unauthorized", "missing_scope", "99991679", "expired", "401", "403", "token")
TRANSIENT_HINTS = ("timeout", "timed out", "connection", "502", "503", "504", "500")


AUTH_CODES = ("99991679", "99991672", "99991680", "99991681", "232025")
TRANSIENT_CODES = ("500", "502", "503", "504", "131016")
PERMANENT_CODES = ("3380002", "232001", "232002")


def classify_error(text: str) -> str:
    """优先按错误码分类，文案只做兜底。"""
    raw = str(text or "")
    if any(code in raw for code in AUTH_CODES):
        return "auth"
    if any(code in raw for code in PERMANENT_CODES):
        return "permanent"
    lowered = raw.lower()
    if any(hint in lowered for hint in AUTH_HINTS):
        return "auth"
    if any(hint in lowered for hint in TRANSIENT_HINTS):
        return "retryable"
    return "permanent"


def error_message(kind: str, detail: str) -> str:
    """给模型看的一句话，要能直接转述给用户。"""
    detail = (detail or "").strip()[:160]
    if kind == "auth":
        return f"读取失败：凭证或权限不足（{detail}）。需要重新授权，或让本人确认文档权限。"
    if kind == "retryable":
        return f"读取失败：服务暂时不可用（{detail}）。可以稍后重试。"
    return f"读取失败：{detail}"
