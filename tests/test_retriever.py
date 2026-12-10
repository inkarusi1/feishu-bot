from feishu_bot.knowledge.chunker import Chunk
from feishu_bot.knowledge.retriever import Retriever


def make_chunks():
    return [
        Chunk("d1", "项目介绍", "u1", "2. FDB › 2.3 adapter",
              "v2 用 JS adapter 接入不同模型的实时 API，不用改推理代码，模型和考官都通过 adapter 接入。"),
        Chunk("d1", "项目介绍", "u1", "6. 训练",
              "训练从 40 rank 降到 24 rank，global batch 变小，learning rate 从 3e-6 调到 1e-6。"),
        Chunk("d2", "示例文档", "u2", "8. sso-login",
              "sso-login 提供飞书、华为云、Kubernetes 临时凭证，授权链接只能本人浏览器打开。"),
    ]


def test_hits_relevant_chunk():
    r = Retriever(per_doc_limit=3, min_coverage=0.7)
    r.build(make_chunks())
    hits = r.search_diverse("训练为什么从 40 rank 降到 24 rank", 3)
    assert hits
    assert "训练" in hits[0].chunk.heading_path


def test_offtopic_refused():
    r = Retriever(per_doc_limit=3, min_coverage=0.7)
    r.build(make_chunks())
    assert r.search_diverse("今天北京天气", 3) == []
    assert r.search_diverse("订个会议室", 3) == []


def test_per_doc_limit():
    r = Retriever(per_doc_limit=1, min_coverage=0.0)
    r.build(make_chunks())
    hits = r.search_diverse("adapter 训练", 5)
    docs = [h.chunk.doc_token for h in hits]
    assert docs.count("d1") <= 1
