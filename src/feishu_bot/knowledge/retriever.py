"""检索：jieba 分词 + bm25s 打分。

选型理由：语料是 20 篇、20 万字符量级的中文技术笔记，关键词检索够用且零推理成本；
bm25s 是 numpy 实现的稀疏检索（比纯 Python 的 rank_bm25 快一个量级），
分词交给 jieba，避免自己写中文切分。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import bm25s
import jieba
from bm25s.tokenization import Tokenizer

from .chunker import Chunk


STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "也", "都", "就", "而", "但", "还",
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这个", "那个", "这些", "那些",
    "怎么", "怎样", "如何", "什么", "为什么", "哪些", "哪个", "多少", "是否", "能不能",
    "可以", "请问", "帮我", "麻烦", "一下", "介绍", "说说", "讲讲", "告诉", "我一下",
    "今天", "明天", "昨天", "现在", "目前", "然后", "因为", "所以", "如果", "就是",
    "有", "没有", "要", "会", "能", "把", "被", "让", "给", "对", "从", "到", "里",
    "应该", "需要", "想", "想要", "我该", "该怎么", "是否", "大概", "具体", "详细",
    "一般", "通常", "目前", "最近", "现在", "时候", "情况", "相关", "东西", "一种",
}


_RUN = re.compile(r"[a-z0-9][a-z0-9_.:/+#-]*|[\u4e00-\u9fff]+", re.IGNORECASE)


def _split(text: str) -> list[str]:
    """ASCII 复合词整体保留（bge-m3 / minicpm-o / v2），中文段交给 jieba。"""
    text = text.lower()
    out: list[str] = []
    for match in _RUN.finditer(text):
        piece = match.group(0)
        if piece.isascii():
            out.append(piece.strip(".-_/:"))
        else:
            out.extend(w for w in jieba.lcut(piece) if w.strip())
    return [w for w in out if w]


STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "也", "都", "就", "而", "但", "还",
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这个", "那个", "这些", "那些",
    "怎么", "怎样", "如何", "什么", "为什么", "哪些", "哪个", "多少", "是否", "能不能",
    "可以", "请问", "帮我", "麻烦", "一下", "介绍", "说说", "讲讲", "告诉", "我一下",
    "今天", "明天", "昨天", "现在", "目前", "然后", "因为", "所以", "如果", "就是",
    "有", "没有", "要", "会", "能", "把", "被", "让", "给", "对", "从", "到", "里",
    "应该", "需要", "想", "想要", "我该", "该怎么", "是否", "大概", "具体", "详细",
    "一般", "通常", "目前", "最近", "现在", "时候", "情况", "相关", "东西", "一种",
}


# 动作词：参与打分，但不作为「必须命中」的硬要求
ACTION_TERMS = {"新建", "配置", "安装", "使用", "查看", "找到", "运行", "提交", "修改", "写"}

SYNONYMS = {
    "开新": "新建", "新开": "新建", "创建": "新建", "搞个": "新建",
    "notebooks": "notebook", "nb": "notebook",
    "咋": "", "怎样": "", "咋样": "",
    "配一下": "配置", "配好": "配置",
    "报错": "错误", "挂了": "失败", "跑不起来": "失败",
}


def normalize_terms(terms: list[str]) -> list[str]:
    out: list[str] = []
    for term in terms:
        mapped = SYNONYMS.get(term, term)
        if mapped and mapped not in out:
            out.append(mapped)
    return out


def content_terms(text: str) -> list[str]:
    """查询里的实词：去停用词、去单字虚词、去重保序。"""
    terms: list[str] = []
    for word in _split(text):
        word = word.strip()
        if not word or word in STOPWORDS:
            continue
        if len(word) == 1 and not word.isalnum():
            continue
        if word not in terms:
            terms.append(word)
    return normalize_terms(terms)


@dataclass(slots=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, per_doc_limit: int = 3, min_coverage: float = 0.5) -> None:
        self.per_doc_limit = per_doc_limit
        self.min_coverage = min_coverage
        self._chunks: list[Chunk] = []
        self._chunk_terms: list[set[str]] = []
        self._tokenizer: Tokenizer | None = None
        self._bm25: bm25s.BM25 | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._chunk_terms = [
            set(_split(f"{c.ctx} {c.heading_path} {c.text}")) for c in self._chunks
        ]
        if not self._chunks:
            self._tokenizer = None
            self._bm25 = None
            return
        self._tokenizer = Tokenizer(splitter=_split, stopwords=None, lower=True)
        corpus_tokens = self._tokenizer.tokenize(
            [f"{c.ctx} {c.heading_path} {c.text}" for c in self._chunks],
            show_progress=False,
        )
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)

    def coverage(self, index: int, terms: list[str]) -> float:
        """覆盖率：动作词不参与硬性要求，避免「新建 X」这类问法被形式卡死。"""
        required = [t for t in terms if t not in ACTION_TERMS] or terms
        if not required:
            return 0.0
        chunk_terms = self._chunk_terms[index]
        matched = 0
        for term in required:
            if term in chunk_terms:
                matched += 1
                continue
            if any(term in token or token in term for token in chunk_terms if len(token) >= 2):
                matched += 1
        return matched / len(required)

    def index_of(self, chunk: Chunk) -> int:
        try:
            return self._chunks.index(chunk)
        except ValueError:
            return -1

    def search(self, query: str, top_k: int = 6) -> list[Hit]:
        """BM25 召回 + 词覆盖率过滤：覆盖率不足的块直接丢掉。

        只靠 BM25 绝对分没用——无关问题（如「今天天气」）也能靠常见词拿到 4~5 分。
        """
        if not self._bm25 or not self._tokenizer or not query.strip():
            return []
        terms = content_terms(query)
        # 用归一化后的词去检索，而不是原始问句：同义词（开新→新建）才能命中
        query_for_bm25 = " ".join(terms) if terms else query
        query_tokens = self._tokenizer.tokenize([query_for_bm25], update_vocab="never", show_progress=False)
        fetch = min(max(top_k * 3, top_k), len(self._chunks))
        results, scores = self._bm25.retrieve(query_tokens, k=fetch, show_progress=False)

        hits: list[Hit] = []
        loose: list[Hit] = []
        loose_cov: list[float] = []
        for index, score in zip(results[0], scores[0]):
            idx = int(index)
            if score <= 0:
                continue
            loose.append(Hit(self._chunks[idx], float(score)))
            loose_cov.append(self.coverage(idx, terms)) if terms else None
            if terms:
                cov = self.coverage(idx, terms)
                # 词少时要求全覆盖，词多时允许一定缺口（同义改写常见）
                need = 1.0 if len(terms) <= 2 else self.min_coverage
                if cov < need:
                    continue
            hits.append(Hit(self._chunks[idx], float(score)))
            if len(hits) >= top_k:
                break
        if hits:
            return hits
        # 覆盖率过滤过严时（口语化问法）才退回未过滤结果；
        # 词很少或分数太低时不兜底，避免把无关问题放进来
        best_cov = max(loose_cov) if loose_cov else 0.0
        if len(terms) >= 3 and loose and loose[0].score >= 2.5 and best_cov >= 0.5:
            return loose[:top_k]
        return []

    def search_relaxed(self, query: str, top_k: int = 3, min_score: float = 1.5) -> list[Hit]:
        """放宽检索：不做覆盖率过滤，只按分数取前几条，用于拒答时给「可能相关」线索。"""
        if not self._bm25 or not self._tokenizer or not query.strip():
            return []
        query_tokens = self._tokenizer.tokenize([query], update_vocab="never", show_progress=False)
        results, scores = self._bm25.retrieve(
            query_tokens, k=min(top_k * 3, len(self._chunks)), show_progress=False
        )
        hits: list[Hit] = []
        for index, score in zip(results[0], scores[0]):
            if float(score) < min_score:
                continue
            hits.append(Hit(self._chunks[int(index)], float(score)))
            if len(hits) >= top_k:
                break
        return hits

    def search_diverse(self, query: str, top_k: int = 6) -> list[Hit]:
        """同一篇文档最多取 per_doc_limit 块，避免答案全来自同一天。"""
        raw = self.search(query, top_k=top_k * 4)
        picked: list[Hit] = []
        counter: Counter[str] = Counter()
        for hit in raw:
            if counter[hit.chunk.doc_token] >= self.per_doc_limit:
                continue
            counter[hit.chunk.doc_token] += 1
            picked.append(hit)
            if len(picked) >= top_k:
                break
        return picked
