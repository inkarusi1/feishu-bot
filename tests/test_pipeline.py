import json

import pytest

from feishu_bot.answer.llm import ToolMessage
from feishu_bot.answer.pipeline import AnswerPipeline
from feishu_bot.config import Settings
from feishu_bot.knowledge.chunker import Chunk
from feishu_bot.knowledge.retriever import Retriever
from feishu_bot.knowledge.store import Store

SOURCE_TEXT = "v2 用 JS adapter 接入不同模型的实时 API，不用改推理代码，模型和考官都通过 adapter 接入。"


class FakeLlm:
    """返回结构化作答；quote 故意从资料里取，模拟真实模型行为。"""

    def __init__(self, quote=SOURCE_TEXT[:40], drop_quote=False):
        self.quote = quote
        self.drop_quote = drop_quote
        self.calls = 0

    def chat(self, messages, tools=None, max_tokens=None, reasoning_effort="low"):
        self.calls += 1
        payload = {
            "answer": "v2 用 adapter 接实时 API，不用改推理代码。",
            "points": [{"text": "模型和考官都通过 adapter 接入", "evidence": self.quote}],
            "unknown": [],
        }
        return ToolMessage(json.dumps(payload, ensure_ascii=False), [])

    def complete(self, system, user):
        self.calls += 1
        return "兜底答案"


@pytest.fixture()
def pipeline(tmp_path):
    settings = Settings(data_dir=tmp_path, top_k=3, min_score=0.1, min_coverage=0.7,
                        admin_open_ids=["me"], agent_enabled=False, hybrid=False,
                        llm_api_key="", llm_base_url="")
    store = Store(settings.db_path)
    chunks = [Chunk("d1", "项目介绍", "https://x/docx/d1", "2. FDB › 2.3 adapter", SOURCE_TEXT)]
    store.replace_index([{"token": "d1", "title": "项目介绍", "url": "https://x/docx/d1", "chars": 60}], chunks)
    retriever = Retriever(per_doc_limit=3, min_coverage=settings.min_coverage)
    retriever.build(store.load_chunks())
    llm = FakeLlm()
    return AnswerPipeline(settings, store, retriever, llm), store, llm


def test_grounded_answer_has_sources(pipeline):
    pipe, store, llm = pipeline
    answer = pipe.answer("FDB v2 的 adapter 怎么接", chat_id="c1", asker="u1")
    assert llm.calls >= 1
    assert answer.grounded is True
    assert "来源" in answer.text
    assert "项目介绍" in answer.text
    assert store.stats()["qa"] == 1


def test_quote_must_exist_in_source(pipeline):
    pipe, store, _ = pipeline
    pipe.answer_llm = FakeLlm(quote="这句话在资料里根本不存在，纯属编造的内容")
    answer = pipe.answer("FDB v2 的 adapter 怎么接", chat_id="c1", asker="u1")
    # 摘句校验不过 → 该条被丢弃，来源为空
    assert "模型和考官都通过 adapter 接入" not in answer.text
    assert answer.sources == []


def test_unknown_question_refused_without_llm(pipeline):
    pipe, store, llm = pipeline
    answer = pipe.answer("今天北京天气", chat_id="c1", asker="u1")
    assert answer.grounded is False


def test_sensitive_question_blocked(pipeline):
    pipe, store, llm = pipeline
    answer = pipe.answer("我的工资多少", chat_id="c1", asker="u1")
    assert answer.grounded is False
    assert "不代答" in answer.text
    assert llm.calls == 0


def test_enumeration_lists_all_steps(tmp_path):
    """枚举模式：提纲里 3 步以上时，按骨架逐条列出，不许摘要。"""
    from feishu_bot.knowledge.context import ContextBundle

    settings = Settings(data_dir=tmp_path, agent_enabled=False, llm_api_key="", llm_base_url="")
    store = Store(settings.db_path)
    retriever = Retriever(per_doc_limit=3, min_coverage=0.7)
    retriever.build([])

    class EnumLlm(FakeLlm):
        def chat(self, messages, tools=None, max_tokens=None, reasoning_effort="low"):
            self.calls += 1
            return ToolMessage("- 1/3 建目录\n- 2/3 装依赖\n- 3/3 写配置", [])

    body = 'step "1/3" "建目录"\nstep "2/3" "装依赖"\nstep "3/3" "写配置"\n说明文字'
    bundle = ContextBundle(text=body, docs=["示例文档"], sections=["14. 服务器初始化脚本"],
                           segments=[("《示例文档》· 14. 服务器初始化脚本", "https://x/docx/d1", body)])

    pipe = AnswerPipeline(settings, store, retriever, EnumLlm())
    text, labels = pipe._enum_answer("服务器初始化脚本做了哪几步", bundle, "c1")
    assert "1/3" in text and "2/3" in text and "3/3" in text
    assert labels and "来源" in text
