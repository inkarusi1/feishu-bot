"""飞书客户端：发消息 / 加表情 / 拉文档。

运行期用官方 SDK（lark-oapi），文档抓取用 lark-cli（它已解决 docx→markdown 与 wiki 解包，
且能以 sso-login 的用户身份读个人空间）。
"""

from __future__ import annotations

import re

import json
import shutil
import subprocess
from typing import Any

from ..logging import get_logger
from ..retry import TransientError, call_with_retry

log = get_logger("feishu")


class FeishuError(RuntimeError):
    pass


def _json_text(text: str) -> str:
    return json.dumps({"text": text}, ensure_ascii=False)


class SdkSender:
    """官方 SDK 发送通道（需要 app_id / app_secret）。"""

    def __init__(self, app_id: str, app_secret: str) -> None:
        import lark_oapi as lark

        self._lark = lark
        self._client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()

    def send_text(self, chat_id: str, text: str, *, idempotency_key: str = "") -> str:
        from lark_oapi.api.im.v1 import (
            CreateMessageRequest,
            CreateMessageRequestBody,
        )

        body = (
            CreateMessageRequestBody.builder()
            .receive_id(chat_id)
            .msg_type("text")
            .content(_json_text(text))
            .uuid(idempotency_key or None)
            .build()
        )
        request = CreateMessageRequest.builder().receive_id_type("chat_id").request_body(body).build()
        response = call_with_retry(lambda: self._client.im.v1.message.create(request), attempts=3)
        if not response.success():
            raise TransientError(f"发送失败 code={response.code} msg={response.msg}")
        return response.data.message_id

    def send_card(self, chat_id: str, card_json: str, *, idempotency_key: str = "") -> str:
        from lark_oapi.api.im.v1 import CreateMessageRequest, CreateMessageRequestBody

        body = (
            CreateMessageRequestBody.builder()
            .receive_id(chat_id)
            .msg_type("interactive")
            .content(card_json)
            .uuid(idempotency_key or None)
            .build()
        )
        request = CreateMessageRequest.builder().receive_id_type("chat_id").request_body(body).build()
        response = call_with_retry(lambda: self._client.im.v1.message.create(request), attempts=3)
        if not response.success():
            raise TransientError(f"发卡片失败 code={response.code} msg={response.msg}")
        return response.data.message_id

    def patch_card(self, message_id: str, card_json: str) -> None:
        from lark_oapi.api.im.v1 import PatchMessageRequest, PatchMessageRequestBody

        body = PatchMessageRequestBody.builder().content(card_json).build()
        request = PatchMessageRequest.builder().message_id(message_id).request_body(body).build()
        response = call_with_retry(lambda: self._client.im.v1.message.patch(request), attempts=3)
        if not response.success():
            raise TransientError(f"更新卡片失败 code={response.code} msg={response.msg}")

    def add_reaction(self, message_id: str, emoji: str = "THUMBSUP") -> None:
        from lark_oapi.api.im.v1 import (
            CreateMessageReactionRequest,
            CreateMessageReactionRequestBody,
            Emoji,
        )

        body = (
            CreateMessageReactionRequestBody.builder()
            .reaction_type(Emoji.builder().emoji_type(emoji).build())
            .build()
        )
        request = (
            CreateMessageReactionRequest.builder()
            .message_id(message_id)
            .request_body(body)
            .build()
        )
        response = self._client.im.v1.message_reaction.create(request)
        if not response.success():
            log.warning("reaction_failed", code=response.code, msg=response.msg)


class CliSender:
    """lark-cli 发送通道（无需 secret，降级路径）。"""

    def __init__(self, binary: str = "lark-cli", profile: str = "safari",
                 sso_login: str = "sso-login") -> None:
        if not shutil.which(binary):
            raise FeishuError(f"找不到 {binary}")
        self.binary = binary
        self.profile = profile
        self.sso_login = sso_login
        # 在 sso-login 环境里跑时，CLI 用注入的外部凭证（应用 + 用户令牌），
        # 此时不能再传 --profile，否则会覆盖成 CLI 自己的登录态。
        import os

        self.external_credential = bool(os.environ.get("LARKSUITE_CLI_USER_ACCESS_TOKEN"))

    def _run(self, args: list[str], timeout: float = 45) -> dict[str, Any]:
        cmd = [self.binary, *args, "--format", "json"]
        if not self.external_credential:
            cmd += ["--profile", self.profile]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        raw = (proc.stdout or "").strip()
        if not raw:
            raise TransientError(f"lark-cli 无输出 rc={proc.returncode}: {(proc.stderr or '')[:200]}")
        payload = json.loads(raw)
        if not payload.get("ok"):
            error = payload.get("error") or {}
            raise TransientError(f"{error.get('code')}: {error.get('message', '')[:200]}")
        return payload

    def send_text(self, chat_id: str, text: str, *, idempotency_key: str = "") -> str:
        args = ["im", "+messages-send", "--as", "bot", "--chat-id", chat_id, "--text", text]
        if idempotency_key:
            args += ["--idempotency-key", idempotency_key[:50]]
        payload = call_with_retry(lambda: self._run(args), attempts=3)
        return payload.get("data", {}).get("message_id", "")

    def send_card(self, chat_id: str, card_json: str, *, idempotency_key: str = "") -> str:
        args = ["im", "+messages-send", "--as", "bot", "--chat-id", chat_id,
                "--msg-type", "interactive", "--content", card_json]
        if idempotency_key:
            args += ["--idempotency-key", idempotency_key[:50]]
        payload = call_with_retry(lambda: self._run(args), attempts=3)
        return payload.get("data", {}).get("message_id", "")

    def patch_card(self, message_id: str, card_json: str) -> None:
        data = json.dumps({"content": card_json}, ensure_ascii=False)
        call_with_retry(
            lambda: self._run(["im", "messages", "patch", "--message-id", message_id, "--data", data]),
            attempts=2,
        )

    def add_reaction(self, message_id: str, emoji: str = "THUMBSUP") -> None:
        try:
            self._run(["im", "reactions", "create", "--message-id", message_id,
                       "--reaction-type", emoji], timeout=30)
        except Exception as exc:  # noqa: BLE001
            log.warning("reaction_failed", error=str(exc)[:120])

    def _run_as_user(self, args: list[str], timeout: float = 90) -> dict[str, Any]:
        """通过 sso-login 注入用户凭证执行；到期先续期，auth 失败再续期重试一次。"""
        from .credentials import classify_error, ensure_fresh, error_message

        def _once() -> dict[str, Any]:
            cmd = [self.sso_login, "lark", "exec", "--", self.binary, *args, "--format", "json"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            raw = (proc.stdout or "").strip()
            start = raw.find("{")
            if start < 0:
                raise TransientError(f"sso-login 无输出 rc={proc.returncode}: {(proc.stderr or '')[:160]}")
            payload = json.loads(raw[start:])
            if not payload.get("ok"):
                error = payload.get("error") or {}
                message = f"{error.get('code')}: {error.get('message', '')[:160]}"
                kind = classify_error(message)
                if kind == "auth":
                    raise PermissionError(error_message(kind, message))
                raise TransientError(error_message(kind, message))
            return payload

        try:
            ensure_fresh(self.sso_login)
            return _once()
        except PermissionError:
            # 凭证刚被并发轮换或过期：强制续期后重试一次
            ensure_fresh(self.sso_login, force=True)
            return _once()

    def get_message(self, message_id: str) -> str:
        """取单条消息的正文（用于引用/转发）；取不到返回空。"""
        payload = call_with_retry(
            lambda: self._run_as_user(["im", "+messages-mget", "--message-id", message_id,
                                       "--as", "user"], timeout=45),
            attempts=3,
        )
        items = (payload.get("data") or {}).get("items") or (payload.get("data") or {}).get("messages") or []
        for item in items:
            body = item.get("body") or {}
            content = body.get("content") or item.get("content") or ""
            if isinstance(content, str) and content.startswith("<card>"):
                content = content[len("<card>"):].strip()
                # lark-cli 把卡片渲染成纯文本：去掉开头的「查看检索过程」面板
                lines = content.splitlines()
                start = 0
                while start < len(lines):
                    line = lines[start].strip()
                    if (not line or line.startswith("▶") or "查看检索过程" in line
                            or line.startswith("路线：") or re.match(r"^\d+\.\s", line)
                            or line.startswith("`") or "步 ·" in line or line.startswith("▲")):
                        start += 1
                        continue
                    break
                # 只去掉开头的检索过程面板；「展开看详细分析」提示与「来源：」块保留
                content = "\n".join(lines[start:]).strip()
                content = content.replace("</card>", "").rstrip(" ▲\n")
                # 卡片 JSON：抽出所有 markdown/plain_text 的文本，拼成可读正文
                try:
                    import json as _json
                    card = _json.loads(content)
                    texts = []

                    def _walk(node):
                        if isinstance(node, dict):
                            for key in ("content", "text"):
                                value = node.get(key)
                                if isinstance(value, str) and value.strip() and key in ("content", "text"):
                                    if node.get("tag") in ("markdown", "plain_text", "lark_md", "div", None):
                                        texts.append(value)
                                        break
                            for value in node.values():
                                _walk(value)
                        elif isinstance(node, list):
                            for item in node:
                                _walk(item)

                    _walk(card)
                    if texts:
                        kept = []
                        for t in dict.fromkeys(x.strip() for x in texts):
                            if not t:
                                continue
                            # 跳过我们自己的过程面板
                            if "查看检索过程" in t or t.startswith("▶") or t.startswith("路线："):
                                continue
                            kept.append(t)
                        content = "\n".join(kept) if kept else ""
                except Exception:  # noqa: BLE001
                    pass
            if content:
                return str(content)[:1500]
        return ""

    def read_sheet(self, token: str, sheet_id: str, cell_range: str = "A1:Z400") -> list[list]:
        """读嵌入表格：官方 +cells-get（自带分页与 500k 上限）。"""
        try:
            payload = self._run_as_user(
                ["sheets", "+cells-get", "--spreadsheet-token", token,
                 "--sheet-id", sheet_id, "--range", cell_range,
                 "--max-chars", "500000", "--format", "json"],
                timeout=90,
            )
            data = payload.get("data") or {}
            rows = data.get("values") or data.get("rows") or []
            if rows and isinstance(rows[0], dict):
                rows = [list(r.values()) for r in rows]
            if rows:
                return rows
        except Exception as exc:  # noqa: BLE001
            log.warning("cells_get_failed", sheet=sheet_id[:6], error=str(exc)[:100])

        # 兜底：按 100 行分页读（旧接口在部分环境权限更宽）
        rows: list[list] = []
        for page in range(4):
            start = page * 100 + 1
            path = (f"/open-apis/sheets/v2/spreadsheets/{token}/values/"
                    f"{sheet_id}!A{start}:Z{start + 99}")
            payload = self._run_as_user(["api", "GET", path], timeout=45)
            values = ((payload.get("data") or {}).get("valueRange") or {}).get("values") or []
            if not values:
                break
            rows.extend(values)
            if len(values) < 100:
                break
        return rows

    # ---------- 文档抓取（仅 CLI 通道提供） ----------
    def list_folder(self, folder_token: str) -> list[dict[str, Any]]:
        payload = self._run(
            ["drive", "files", "list",
             "--params", json.dumps({"folder_token": folder_token, "page_size": 200}, ensure_ascii=False)]
        )
        return payload.get("data", {}).get("files", []) or []

    def fetch_markdown(self, doc_token: str) -> str:
        payload = self._run_as_user(
            ["docs", "+fetch", "--doc", doc_token, "--doc-format", "markdown"], timeout=120
        )
        content = payload.get("data", {}).get("document", {}).get("content", "") or ""
        content = self._resolve_sheets(content)
        return self._enrich_tables(doc_token, content)

    def _resolve_sheets(self, markdown: str) -> str:
        """把 <sheet sheet-id token></sheet> 占位替换成真实表格。"""
        import re as _re

        def _sub(match: "_re.Match[str]") -> str:
            rendered = self._sheet_markdown(match.group(2), match.group(1))
            return "\n" + rendered + "\n" if rendered else ""

        return _re.sub(r'<sheet\s+sheet-id="([^"]+)"\s+token="([^"]+)"[^>]*>\s*</sheet>', _sub, markdown)

    def _enrich_tables(self, doc_token: str, markdown: str) -> str:
        """markdown 里内嵌表格只剩 `[嵌入表格]`；用 XML 导出还原成真表格。"""
        if "[嵌入表格]" not in markdown:
            return markdown
        try:
            from ..knowledge.doc_tables import collect_tables, fill_placeholders

            payload = self._run_as_user(
                ["docs", "+fetch", "--doc", doc_token, "--doc-format", "xml"], timeout=120
            )
            xml = str(payload.get("data", {}).get("document", {}).get("content", ""))
            tables = collect_tables(xml, sheet_renderer=self._sheet_markdown)
            if not tables:
                return markdown
            enriched = fill_placeholders(markdown, tables)
            log.info("tables_restored", doc=doc_token[:8], tables=len(tables))
            return enriched
        except Exception as exc:  # noqa: BLE001
            log.warning("table_enrich_failed", doc=doc_token[:8], error=str(exc)[:120])
            return markdown

    def _sheet_markdown(self, token: str, sheet_id: str) -> str:
        """把内嵌电子表格渲染成 markdown 表格。"""
        try:
            rows = self.read_sheet(token, sheet_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("sheet_read_failed", sheet=sheet_id[:6], error=str(exc)[:100])
            return ""
        rows = [r for r in rows if any(str(c or "").strip() for c in r)]
        if not rows:
            return ""
        lines = []
        for index, row in enumerate(rows):
            cells = []
            for cell in row:
                if isinstance(cell, dict):
                    cell = cell.get("text") or cell.get("link") or ""
                elif isinstance(cell, list):
                    parts = []
                    for item in cell:
                        if isinstance(item, dict):
                            item = item.get("text") or ""
                        parts.append(str(item))
                    cell = "".join(parts)
                cells.append(str(cell if cell is not None else "").replace("|", "\\|"))
            lines.append("| " + " | ".join(cells) + " |")
            if index == 0:
                lines.append("|" + "|".join(["---"] * len(cells)) + "|")
        return "\n".join(lines)


def build_sender(settings) -> SdkSender | CliSender:
    if settings.resolved_transport == "sdk":
        return SdkSender(settings.app_id, settings.app_secret)
    return CliSender(settings.lark_cli, settings.lark_profile,
                     sso_login=getattr(settings, "sso_login", "sso-login"))
