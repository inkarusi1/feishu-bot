"""重排：bge-reranker-v2-m3，把「真能回答问题的」片段挑出来。

外部服务不可用时返回空，上层用 RRF 顺序兜底。
"""

from __future__ import annotations

from ..logging import get_logger
from ..retry import TransientError, call_with_retry

log = get_logger("rerank")


class RerankClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 8) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = httpx.Client(trust_env=False, timeout=timeout)

    def rerank(self, query: str, documents: list[str], top_n: int = 4) -> list[tuple[int, float]]:
        if not documents:
            return []

        def _call() -> dict:
            response = self._client.post(
                f"{self.base_url}/rerank",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "query": query[:500],
                    "documents": [d[:1200] for d in documents],
                    "top_n": min(top_n, len(documents)),
                    "return_documents": False,
                },
            )
            if response.status_code == 429:
                raise TransientError("429 rate limited")
            if response.status_code >= 500:
                raise TransientError(f"{response.status_code}")
            if response.status_code >= 400:
                raise RuntimeError(f"{response.status_code}: {response.text[:160]}")
            return response.json()

        try:
            payload = call_with_retry(_call, attempts=3, base=0.8)
        except Exception as exc:  # noqa: BLE001
            log.warning("rerank_failed", error=str(exc)[:160])
            return []
        results = payload.get("results") or []
        return [(int(r["index"]), float(r.get("relevance_score", 0.0))) for r in results]
