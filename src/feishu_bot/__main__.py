"""命令行入口：run / sync / ask / stats / reindex。"""

from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .logging import get_logger, setup


def _load_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def cmd_run(_args) -> int:
    from .bot.service import BotService

    settings = _load_settings()
    setup(settings.log_level, settings.log_json, log_file=str(settings.data_dir / "bot.log"))
    try:
        import subprocess as _sp

        build = _sp.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                        timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        build = "unknown"
    print(f"[build] {build}", file=sys.stderr)
    get_logger("main").info("build", commit=build)
    get_logger("main").info("config", transport=settings.resolved_transport, llm=settings.resolved_llm)
    BotService(settings).run()
    return 0


def cmd_sync(_args) -> int:
    from .knowledge.store import Store
    from .knowledge.sync import Syncer

    settings = _load_settings()
    setup(settings.log_level, settings.log_json)
    store = Store(settings.db_path)
    result = Syncer(settings, store).run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_ask(args) -> int:
    from .answer.llm import build_llm
    from .answer.pipeline import AnswerPipeline
    from .knowledge.retriever import Retriever
    from .knowledge.store import Store

    settings = _load_settings()
    setup(settings.log_level, settings.log_json)
    store = Store(settings.db_path)
    retriever = Retriever(settings.per_doc_limit)
    retriever.build(store.load_chunks())
    if len(retriever) == 0:
        print("索引为空，先跑 `feishu-bot sync`。", file=sys.stderr)
        return 2
    pipeline = AnswerPipeline(settings, store, retriever, build_llm(settings))
    answer = pipeline.answer(args.question, chat_id="cli", asker="cli")
    print(answer.text)
    print(f"\n---\ngrounded={answer.grounded} score={answer.score:.3f} {answer.latency_ms}ms")
    return 0


def cmd_embed(_args) -> int:
    from .knowledge.embeddings import EmbeddingClient, VectorIndex
    from .knowledge.store import Store

    settings = _load_settings()
    setup(settings.log_level, settings.log_json)
    if not settings.embed_key and getattr(settings, "embed_backend", "local") != "local":
        print("未配置 FEISHU_BOT_EMBED_KEY", file=sys.stderr)
        return 2
    store = Store(settings.db_path)
    chunks = store.load_chunks()
    if not chunks:
        print("索引为空，先跑 sync", file=sys.stderr)
        return 2
    from feishu_bot.knowledge.embeddings import build_embedder

    client = build_embedder(settings)
    index = VectorIndex(settings.data_dir / "vectors.npy", settings.data_dir / "vectors.json")
    index.load()
    ok = index.build(chunks, client)
    if ok:
        print(json.dumps({"vectors": len(index), "model": settings.embed_model}, ensure_ascii=False))
        return 0
    print("嵌入失败", file=sys.stderr)
    return 1


def cmd_stats(_args) -> int:
    from .knowledge.store import Store

    settings = _load_settings()
    store = Store(settings.db_path)
    print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="feishu-bot", description="飞书文档替身")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("run", help="启动长连接服务").set_defaults(func=cmd_run)
    sub.add_parser("sync", help="抓取文档并重建索引").set_defaults(func=cmd_sync)
    ask = sub.add_parser("ask", help="本地提问（调试用）")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)
    sub.add_parser("embed", help="构建/增量更新向量索引").set_defaults(func=cmd_embed)
    sub.add_parser("stats", help="查看索引与问答统计").set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
