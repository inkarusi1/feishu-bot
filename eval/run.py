#!/usr/bin/env python
"""评测：跑固定问题集，可选 LLM 裁判，多次采样取中位数。

用法：
    ./.venv/bin/python eval/run.py                 # 全量 + 裁判
    ./.venv/bin/python eval/run.py --no-judge      # 只看命中与拒答
    ./.venv/bin/python eval/run.py --runs 2        # 每题跑 2 次取中位数（消抖动）
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feishu_bot.answer.llm import build_llm            # noqa: E402
from feishu_bot.answer.pipeline import AnswerPipeline  # noqa: E402
from feishu_bot.config import Settings                # noqa: E402
from feishu_bot.knowledge.retriever import Retriever  # noqa: E402
from feishu_bot.knowledge.store import Store          # noqa: E402

JUDGE_PROMPT = """你在评估一个「文档替身机器人」的回答质量。请严格打分。

用户问题：{q}
机器人回答：{a}
是否应该拒答：{should_refuse}

评分标准（每项 1-5 分，5 最好）：
- faithful：每个结论是否都有依据、没有编造（编造即 1 分）
- complete：是否覆盖了问题要点（长一点没关系，但不许漏关键事实）
- concise：是否没有废话（不描述检索过程、不承诺"我可以帮你做"）

只输出 JSON：{{"faithful": 0, "complete": 0, "concise": 0, "comment": "一句话"}}"""

REFUSE_MARKERS = ("办不了", "未覆盖", "没有覆盖", "不代答", "笔记里没有", "无法回答",
                  "没有记录", "未记录", "建议直接问", "只能根据", "没提到", "没写")


def run_once(args, settings, rows) -> dict:
    store = Store(settings.db_path)
    retriever = Retriever(settings.per_doc_limit, settings.min_coverage)
    retriever.build(store.load_chunks())
    llm = build_llm(settings)
    pipeline = AnswerPipeline(settings, store, retriever, llm)

    results, latencies = [], []
    hits = refuses_ok = 0
    for row in rows:
        started = time.time()
        answer = pipeline.answer(row["q"], chat_id="eval", asker="eval")
        latency = int((time.time() - started) * 1000)
        latencies.append(latency)

        if row["type"] == "refuse":
            matched = any(m in answer.text for m in REFUSE_MARKERS)
        else:
            lowered = answer.text.lower()

            def _hit(spec) -> bool:
                options = spec if isinstance(spec, list) else [spec]
                return any(str(opt).lower() in lowered for opt in options)

            matched = all(_hit(spec) for spec in row["must"])
        hits += int(matched and row["type"] != "refuse")
        refuses_ok += int(matched and row["type"] == "refuse")

        scores = {}
        if not args.no_judge:
            try:
                reply = llm.chat([{"role": "user", "content": JUDGE_PROMPT.format(
                    q=row["q"], a=answer.text[:1200],
                    should_refuse="是" if row["type"] == "refuse" else "否")}],
                    reasoning_effort="low")
                raw = (reply.content or "").strip().removeprefix("```json").removesuffix("```").strip()
                scores = json.loads(raw)
            except Exception as exc:  # noqa: BLE001
                scores = {"error": str(exc)[:80]}
        results.append({"id": row["id"], "q": row["q"], "type": row["type"],
                        "answer": answer.text, "sources": answer.sources,
                        "matched": matched, "latency_ms": latency, "scores": scores})
        if not args.quiet:
            print(f"{row['id']} {'✓' if matched else '✗'} {latency:>6}ms  "
                  f"{answer.text[:60].replace(chr(10), ' ')}")

    judged = [r["scores"] for r in results if isinstance(r["scores"], dict) and "faithful" in r["scores"]]
    return {
        "questions": len(results),
        "hit_rate": round((hits + refuses_ok) / max(1, len(results)), 3),
        "refuse_ok": refuses_ok,
        "latency_p50": sorted(latencies)[len(latencies) // 2] if latencies else 0,
        "faithful": round(sum(j["faithful"] for j in judged) / len(judged), 2) if judged else None,
        "complete": round(sum(j["complete"] for j in judged) / len(judged), 2) if judged else None,
        "concise": round(sum(j["concise"] for j in judged) / len(judged), 2) if judged else None,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--json-out", default="eval/last_result.json")
    args = parser.parse_args()

    settings = Settings()
    rows = [json.loads(line) for line in
            Path("eval/questions.jsonl").read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    runs = [run_once(args, settings, rows) for _ in range(max(1, args.runs))]
    metric_keys = ("hit_rate", "refuse_ok", "latency_p50", "faithful", "complete", "concise")
    summary = {}
    for key in metric_keys:
        values = [r.get(key) for r in runs if isinstance(r.get(key), (int, float))]
        summary[key] = round(statistics.median(values), 3) if values else None
    summary["questions"] = len(rows)
    summary["runs"] = len(runs)

    print("\n== 汇总（中位数）==" if len(runs) > 1 else "\n== 汇总 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    Path(args.json_out).write_text(json.dumps(
        {"summary": summary, "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
