"""向量层：SiliconFlow bge-m3 嵌入 + 本地 numpy 索引。

设计：
- 切片向量按文本 hash 缓存，文档改了只重算变化的部分
- 批量 32 条，429/超时自动退避重试
- 外部服务不可用时返回空，上层自动退化为纯 BM25
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..logging import get_logger
from ..retry import TransientError, call_with_retry
from .chunker import Chunk

log = get_logger("embed")

BATCH = 32


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class EmbeddingClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 8) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = httpx.Client(trust_env=False, timeout=timeout)
        self._query_cache: dict[str, np.ndarray] = {}

    def _post(self, path: str, payload: dict) -> dict:
        def _call() -> dict:
            response = self._client.post(
                f"{self.base_url}{path}",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            if response.status_code == 429:
                raise TransientError("429 rate limited")
            if response.status_code >= 500:
                raise TransientError(f"{response.status_code} server error")
            if response.status_code >= 400:
                raise RuntimeError(f"{response.status_code}: {response.text[:200]}")
            return response.json()

        return call_with_retry(_call, attempts=4, base=1.0)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for start in range(0, len(texts), BATCH):
            batch = texts[start:start + BATCH]
            payload = self._post("/embeddings", {"model": self.model, "input": batch})
            data = payload.get("data") or []
            if len(data) != len(batch):
                raise RuntimeError(f"嵌入返回数量不符: {len(data)} != {len(batch)}")
            out.extend(item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0)))
            time.sleep(0.15)  # 温和限速，避免触发免费额度限制
        return out

    def embed_one(self, text: str) -> np.ndarray | None:
        key = text.strip()[:200]
        if key in self._query_cache:
            return self._query_cache[key]
        try:
            vectors = self.embed([text])
            vector = np.asarray(vectors[0], dtype=np.float32)
            if len(self._query_cache) > 200:
                self._query_cache.clear()
            self._query_cache[key] = vector
            return vector
        except Exception as exc:  # noqa: BLE001
            log.warning("embed_failed", error=str(exc)[:160])
            return None


class LocalEmbeddingClient:
    """本地 ONNX 推理（fastembed），确定性、毫秒级、不受外部服务抖动影响。

    模型体积约 100MB，首次使用会下载并缓存；之后冷启动约 2s。
    """

    def __init__(self, model: str = "BAAI/bge-small-zh-v1.5") -> None:
        self.model_name = model
        self.model = None
        self._query_cache: dict[str, np.ndarray] = {}
        self._dim = 0

    def _ensure(self) -> None:
        if self.model is not None:
            return
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=self.model_name)
        probe = list(self.model.embed(["dimension probe"]))[0]
        self._dim = len(probe)

    @property
    def dim(self) -> int:
        self._ensure()
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure()
        return [list(map(float, vec)) for vec in self.model.embed(texts)]

    def embed_one(self, text: str) -> np.ndarray | None:
        key = text.strip()[:200]
        if key in self._query_cache:
            return self._query_cache[key]
        try:
            vector = np.asarray(self.embed([text])[0], dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            log.warning("local_embed_failed", error=str(exc)[:160])
            return None
        if len(self._query_cache) > 500:
            self._query_cache.clear()
        self._query_cache[key] = vector
        return vector


def build_embedder(settings):
    """按配置返回本地或远端嵌入客户端。"""
    backend = getattr(settings, "embed_backend", "local")
    if backend == "local":
        try:
            return LocalEmbeddingClient(getattr(settings, "embed_model_local", "BAAI/bge-small-zh-v1.5"))
        except Exception as exc:  # noqa: BLE001
            log.warning("local_embedder_unavailable_fallback_remote", error=str(exc)[:120])
    return EmbeddingClient(settings.embed_base, settings.embed_key, settings.embed_model,
                           timeout=getattr(settings, "embed_timeout", 25))


class VectorIndex:
    """内存向量索引：918 块的余弦检索是毫秒级，不需要向量数据库。"""

    def __init__(self, index_path: Path, meta_path: Path) -> None:
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.matrix: np.ndarray | None = None
        self.hashes: list[str] = []
        self._loaded = False

    def __len__(self) -> int:
        return 0 if self.matrix is None else int(self.matrix.shape[0])

    def load(self) -> bool:
        if self._loaded:
            return self.matrix is not None
        self._loaded = True
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self.matrix = np.load(self.index_path)
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.hashes = meta.get("hashes", [])
                log.info("vector_index_loaded", vectors=len(self.hashes))
                return True
            except Exception as exc:  # noqa: BLE001
                log.warning("vector_load_failed", error=str(exc)[:120])
        return False

    def build(self, chunks: list[Chunk], client: EmbeddingClient) -> bool:
        texts = [f"{c.ctx} {c.heading_path}\n{c.text}" for c in chunks]
        hashes = [text_hash(t) for t in texts]

        # 增量：能复用旧向量就只嵌入变化的
        old: dict[str, np.ndarray] = {}
        if self.matrix is not None and self.hashes and len(self.hashes) == self.matrix.shape[0]:
            old = {h: self.matrix[i] for i, h in enumerate(self.hashes)}

        todo = [i for i, h in enumerate(hashes) if h not in old]
        log.info("embed_todo", total=len(texts), reuse=len(texts) - len(todo), need=len(todo))
        fresh: dict[str, np.ndarray] = {}
        if todo:
            try:
                vectors = client.embed([texts[i] for i in todo])
            except Exception as exc:  # noqa: BLE001
                log.error("embed_build_failed", error=str(exc)[:200])
                return False
            for idx, vector in zip(todo, vectors):
                fresh[hashes[idx]] = np.asarray(vector, dtype=np.float32)

        dim = len(next(iter(fresh.values()))) if fresh else (
            self.matrix.shape[1] if self.matrix is not None else 512)
        matrix = np.zeros((len(texts), dim), dtype=np.float32)
        for i, h in enumerate(hashes):
            vector = old.get(h) if h in old else fresh.get(h)
            if vector is None:
                return False
            matrix[i] = vector
        # 归一化，检索时用内积即余弦
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.clip(norms, 1e-8, None)

        self.matrix = matrix
        self.hashes = hashes
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.index_path, matrix)
        self.meta_path.write_text(
            json.dumps({
                "hashes": hashes,
                "model": getattr(client, "model_name", None) or getattr(client, "model", "unknown"),
                "dim": int(dim),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        log.info("vector_index_built", vectors=len(texts), embedded=len(fresh))
        return True

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        if self.matrix is None or len(self.hashes) == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]
