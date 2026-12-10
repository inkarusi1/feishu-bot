"""混合检索：BM25 + 向量 + RRF 融合 + 重排。

参考：
- LlamaIndex QueryFusionRetriever 的 RRF 融合
- BAAI FlagEmbedding 推荐的「embedding 召回 + reranker 精排」两段式
- Anthropic Contextual Retrieval：切片自带上下文后召回质量显著提升
"""

from __future__ import annotations

from dataclasses import dataclass

from ..logging import get_logger
from .chunker import Chunk
from .embeddings import EmbeddingClient, VectorIndex
from .rerank import RerankClient
from .retriever import Hit, Retriever

log = get_logger("hybrid")

RRF_K = 10


def dbsf_fuse(ranked_lists: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Distribution-Based Score Fusion：按分布重标定各路分数后再合并。

    出处：haystack/components/joiners/document_joiner.py:274-294。
    比裸 RRF 稳，因为不假设各路分数同尺度（BM25 分数可到几十，余弦只有 0.6）。
    """
    if not ranked_lists:
        return []
    rescaled: list[list[tuple[str, float]]] = []
    for items in ranked_lists:
        if not items:
            rescaled.append([])
            continue
        scores = [score for _, score in items]
        high = max(scores)
        low = min(scores)
        mean = sum(scores) / len(scores)
        std = (sum((x - mean) ** 2 for x in scores) / len(scores)) ** 0.5
        span = high - low if high != low else 0.0
        if span == 0 or std == 0:
            rescaled.append([(cid, 1.0) for cid, _ in items])
            continue
        # 把本路分数映射到 [0,1] 后再叠加上 3σ 归一
        rescaled.append([
            (cid, (score - low) / span * 0.7 + max(0.0, (score - (mean - 3 * std)) / (6 * std)) * 0.3)
            for cid, score in items
        ])

    merged: dict[str, float] = {}
    for items in rescaled:
        for cid, score in items:
            merged[cid] = max(merged.get(cid, 0.0), score)
    return sorted(merged.items(), key=lambda kv: kv[1], reverse=True)


@dataclass(slots=True)
class Trace:
    bm25: list[tuple[str, float]]
    dense: list[tuple[str, float]]
    fused: list[str]
    reranked: list[str]
    embed_ms: int = 0
    rerank_ms: int = 0
    degraded: str = ""


class HybridRetriever:
    def __init__(
        self,
        retriever: Retriever,
        vectors: VectorIndex,
        embedder: EmbeddingClient | None,
        reranker: RerankClient | None,
        *,
        top_n: int = 4,
        enabled: bool = True,
    ) -> None:
        self.retriever = retriever
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.top_n = top_n
        self.enabled = enabled and embedder is not None
        self.last_trace: Trace | None = None

    # ---------- 主入口 ----------
    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        top_k = top_k or self.top_n
        chunks = self.retriever.chunks

        bm25_hits = self.retriever.search(query, top_k=20)
        if not bm25_hits:
            relaxed = self.retriever.search_relaxed(query, top_k=10)
            # 只在分数够高时兜底，否则交给向量路（或整体拒答）
            bm25_hits = [h for h in relaxed if h.score >= 2.5]
        bm25_ranked = [(h.chunk, h.score) for h in bm25_hits]

        dense_ranked: list[tuple[Chunk, float]] = []
        embed_ms = 0
        degraded = ""
        if self.enabled and self.vectors.load() and len(self.vectors) == len(chunks):
            import time as _time

            started = _time.perf_counter()
            query_vector = self.embedder.embed_one(query) if self.embedder else None
            embed_ms = int((_time.perf_counter() - started) * 1000)
            if query_vector is not None:
                for index, score in self.vectors.search(query_vector, top_k=20):
                    if 0 <= index < len(chunks):
                        dense_ranked.append((chunks[index], score))
            else:
                degraded = "embed_failed"
        elif self.enabled:
            degraded = "vector_index_missing"

        fused = self._rrf(bm25_ranked, dense_ranked)
        if not fused:
            return []

        # 重排：把候选文本一起丢给 reranker
        rerank_ms = 0
        final: list[tuple[Chunk, float]] = []
        if self.reranker and len(fused) > top_k:
            import time as _time

            started = _time.perf_counter()
            order = self.reranker.rerank(query, [c.text for c, _ in fused[:16]], top_n=max(top_k, 6))
            rerank_ms = int((_time.perf_counter() - started) * 1000)
            if order:
                final = [(fused[i][0], score) for i, score in order if 0 <= i < len(fused)]
            else:
                degraded = degraded or "rerank_failed"
        if not final:
            final = fused[:top_k]

        final = self._diversify(final, fused, top_k)
        self.last_trace = Trace(
            bm25=[(c.citation, round(s, 2)) for c, s in bm25_ranked[:10]],
            dense=[(c.citation, round(s, 3)) for c, s in dense_ranked[:10]],
            fused=[c.citation for c, _ in fused[:10]],
            reranked=[c.citation for c, _ in final],
            embed_ms=embed_ms,
            rerank_ms=rerank_ms,
            degraded=degraded,
        )
        log.info(
            "hybrid_search",
            bm25=len(bm25_ranked),
            dense=len(dense_ranked),
            fused=len(fused),
            final=len(final),
            embed_ms=embed_ms,
            rerank_ms=rerank_ms,
            degraded=degraded,
        )
        return [Hit(chunk, score) for chunk, score in final]

    @staticmethod
    def _diversify(final: list[tuple[Chunk, float]], fused: list[tuple[Chunk, float]],
                   top_k: int, per_doc: int = 2) -> list[tuple[Chunk, float]]:
        """每篇文档最多取 per_doc 条，避免一篇笔记挤占所有名额。"""
        picked: list[tuple[Chunk, float]] = []
        counts: dict[str, int] = {}
        for chunk, score in final:
            if counts.get(chunk.doc_token, 0) >= per_doc:
                continue
            counts[chunk.doc_token] = counts.get(chunk.doc_token, 0) + 1
            picked.append((chunk, score))
        if len(picked) < top_k:
            for chunk, score in fused:
                if len(picked) >= top_k:
                    break
                if any(chunk is c for c, _ in picked):
                    continue
                if counts.get(chunk.doc_token, 0) >= per_doc:
                    continue
                counts[chunk.doc_token] = counts.get(chunk.doc_token, 0) + 1
                picked.append((chunk, score))
        return picked[:top_k]

    # ---------- RRF ----------
    @staticmethod
    def _rrf(
        bm25: list[tuple[Chunk, float]],
        dense: list[tuple[Chunk, float]],
    ) -> list[tuple[Chunk, float]]:
        scores: dict[int, float] = {}
        by_id: dict[int, Chunk] = {}
        for ranked in (bm25, dense):
            for rank, (chunk, _score) in enumerate(ranked, start=1):
                key = id(chunk)
                by_id[key] = chunk
                scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(by_id[key], score) for key, score in ordered]
