#!/usr/bin/env python
"""只评检索层：context_recall / context_precision（不调用裁判，稳定可复现）。

口径参考 RAGAS：
- context_recall：问题要求的关键词，有多少能在召回上下文里找到
- context_precision：召回上下文里，与问题相关的段落占比（用关键词命中段落数 / 总段落数）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feishu_bot.config import Settings            # noqa: E402
from feishu_bot.knowledge.context import build_context  # noqa: E402
from feishu_bot.knowledge.retriever import Retriever    # noqa: E402
from feishu_bot.knowledge.store import Store      # noqa: E402


def main() -> int:
    settings = Settings()
    store = Store(settings.db_path)
    chunks = store.load_chunks()
    retriever = Retriever(settings.top_k, settings.min_coverage)
    retriever.build(chunks)

    questions = [json.loads(line) for line in
                 (Path(__file__).parent / "questions.jsonl").read_text().splitlines() if line.strip()]

    recalls, precisions = [], []
    for row in questions:
        hits = retriever.search(row["q"], top_k=8)
        bundle = build_context(hits, chunks)
        context = bundle.text.lower()
        raw_must = row.get("must") or []
        must = [(m if isinstance(m, list) else [m]) for m in raw_must]
        must = [[str(opt).lower() for opt in group] for group in must]
        recall = (sum(1 for group in must if any(opt in context for opt in group))
                  / len(must)) if must else None

        segments = [seg[2] for seg in bundle.segments] or [context]
        relevant = [s for s in segments
                    if any(opt in s.lower() for group in must for opt in group)] if must else []
        precision = (len(relevant) / len(segments)) if segments and must else None

        if recall is not None:
            recalls.append(recall)
        if precision is not None:
            precisions.append(precision)
        print(f"{row['id']:<4} recall={'-' if recall is None else f'{recall:.2f}'} "
              f"precision={'-' if precision is None else f'{precision:.2f}'} | {row['q'][:40]}")

    print("\n== 检索层汇总 ==")
    print(json.dumps({
        "questions": len(questions),
        "context_recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "context_precision": round(sum(precisions) / len(precisions), 3) if precisions else None,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
