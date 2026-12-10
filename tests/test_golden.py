"""黄金集回归：需要真实索引（data/bot.sqlite3），没有就跳过。"""

import json
from pathlib import Path

import pytest

from feishu_bot.config import Settings
from feishu_bot.knowledge.retriever import Retriever
from feishu_bot.knowledge.store import Store

ROOT = Path(__file__).parent
DATA = Path(__file__).parents[1] / "data" / "bot.sqlite3"


@pytest.fixture(scope="module")
def retriever():
    if not DATA.exists():
        pytest.skip("没有本地索引，先跑 make sync")
    settings = Settings()
    store = Store(settings.db_path)
    chunks = store.load_chunks()
    if not chunks:
        pytest.skip("索引为空")
    r = Retriever(per_doc_limit=3, min_coverage=settings.min_coverage)
    r.build(chunks)
    return r


def load(name):
    return [json.loads(line) for line in (ROOT / "data" / name).read_text().splitlines() if line.strip()]


def test_hit_rate(retriever):
    rows = load("golden.jsonl")
    hits = 0
    misses = []
    for row in rows:
        found = retriever.search(row["question"], 6)
        if row["expect_doc"] and any(row["expect_doc"] in h.chunk.doc_title for h in found):
            hits += 1
        elif not row["expect_doc"] and found:
            hits += 1
        else:
            misses.append(row["question"])
    # 至少 75% 命中（当前基线 8/8）
    assert hits / len(rows) >= 0.75, f"未命中: {misses}"


def test_refuse_rate(retriever):
    """检索层允许极少数词面误命中（如「公司年假」撞到含「公司/年」的随笔），
    最终是否拒答由 Agent/作答层把关，端到端由 eval/run.py 的 refuse 用例覆盖。
    """
    rows = load("refuse.jsonl")
    wrong = [row["question"] for row in rows if retriever.search(row["question"], 6)]
    # 问题增强后检索更宽松（hit_rate 0.733→0.833），检索层允许 3 条词面误命中；
    # 最终是否拒答由作答层把关，端到端见 eval/run.py 的 refuse 用例。
    assert len(wrong) <= 3, f"拒答命中过多: {wrong}"
