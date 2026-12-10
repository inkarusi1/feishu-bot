"""文档同步：发现 → 抓取 → 脱敏 → 切块 → 入库。

用 lark-cli 以「用户身份」（sso-login 注入的 token）读个人空间，
因为文档归属个人，应用身份看不到；这一步是离线批处理，不走长连接。
"""

from __future__ import annotations

from ..feishu.client import CliSender
from ..logging import get_logger
from .chunker import split_markdown
from .redact import redact
from .resolve import ResourceResolver

log = get_logger("sync")

DOC_TYPES = {"docx", "doc"}


class Syncer:
    def __init__(self, settings, store, cli: CliSender | None = None) -> None:
        self.settings = settings
        self.store = store
        self.cli = cli or CliSender(settings.lark_cli, settings.lark_profile)
        self.resolver = ResourceResolver(self.cli, settings.data_dir / "sheet_cache")

    # ---------- 发现 ----------
    def discover(self) -> list[dict]:
        found: dict[str, dict] = {}

        def add(token: str, title: str, url: str, doc_type: str, modified: str = "") -> None:
            if not token or doc_type not in DOC_TYPES:
                return
            found[token] = {
                "token": token,
                "title": title or token,
                "url": url,
                "type": doc_type,
                "modified_at": modified,
            }

        for folder in self.settings.index_folders:
            try:
                items = self.cli.list_folder(folder)
            except Exception as exc:  # noqa: BLE001
                log.warning("list_folder_failed", folder=folder, error=str(exc)[:160])
                continue
            for item in items:
                add(
                    item.get("token", ""),
                    item.get("name", ""),
                    item.get("url", ""),
                    item.get("type", ""),
                    str(item.get("modified_time", "")),
                )
                # 二级文件夹：只下钻一层，避免误抓别人的共享目录
                if item.get("type") == "folder" and item.get("token"):
                    try:
                        for child in self.cli.list_folder(item["token"]):
                            add(
                                child.get("token", ""),
                                child.get("name", ""),
                                child.get("url", ""),
                                child.get("type", ""),
                                str(child.get("modified_time", "")),
                            )
                    except Exception as exc:  # noqa: BLE001
                        log.warning("list_subfolder_failed", token=item["token"], error=str(exc)[:120])

        for token in self.settings.index_doc_tokens:
            add(token, token, f"https://example.feishu.cn/docx/{token}", "docx")

        return list(found.values())

    @staticmethod
    def _doc_context(title: str, markdown: str) -> str:
        """文档级语境：标题 + 去掉标题后的首段，用于给每个切片补上下文。"""
        lines = [ln.strip() for ln in markdown.splitlines() if ln.strip() and not ln.startswith("#")]
        summary = " ".join(lines[:2])[:90]
        return f"《{title}》{summary}"

    # ---------- 同步 ----------
    def run(self, full: bool = False) -> dict:
        docs = self.discover()
        if not docs:
            log.warning("no_docs_found")
            return {"docs": 0, "chunks": 0, "redacted": {}}

        records: list[dict] = []
        all_chunks = []
        redacted_total: dict[str, int] = {}

        for doc in docs:
            try:
                markdown = self.cli.fetch_markdown(doc["token"])
            except Exception as exc:  # noqa: BLE001
                log.warning("fetch_failed", token=doc["token"], title=doc["title"], error=str(exc)[:160])
                continue
            if not markdown.strip():
                continue
            if getattr(self.settings, "resolve_resources", True):
                markdown, rstats = self.resolver.resolve(markdown)
                if rstats.get("sheets") or rstats.get("cites"):
                    log.info("resources_resolved", doc=doc["title"][:20], **rstats)
            clean, hits = redact(markdown)
            for name, count in hits.items():
                redacted_total[name] = redacted_total.get(name, 0) + count

            path = self.settings.raw_dir / f"{doc['token']}.md"
            path.write_text(clean, encoding="utf-8")

            doc_ctx = self._doc_context(doc["title"], clean)
            chunks = split_markdown(
                clean,
                doc_token=doc["token"],
                doc_title=doc["title"],
                doc_url=doc["url"],
                max_chars=self.settings.chunk_max_chars,
                doc_ctx=doc_ctx,
                overlap=getattr(self.settings, "chunk_overlap", 0),
            )
            all_chunks.extend(chunks)
            records.append({**doc, "chars": len(clean)})
            log.info("doc_indexed", title=doc["title"], chunks=len(chunks), chars=len(clean))

        self.store.replace_index(records, all_chunks)
        self.store.set_setting("last_sync_at", str(len(records)))
        stats = {"docs": len(records), "chunks": len(all_chunks), "redacted": redacted_total}
        log.info("sync_done", **{k: v for k, v in stats.items() if k != "redacted"}, redacted=redacted_total)
        return stats
