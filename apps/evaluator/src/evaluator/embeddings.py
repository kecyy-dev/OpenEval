"""OpenAI 兼容嵌入客户端；显式配置、有限重试与有界内存缓存。"""

from __future__ import annotations

import asyncio
import math
from collections import OrderedDict
from collections.abc import Sequence

import httpx

from .inference import InferenceError


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """同维有限非零向量的余弦；不把负值截成零。"""
    if not left or len(left) != len(right):
        raise InferenceError("嵌入向量为空或维度不一致")
    if not all(math.isfinite(value) for value in (*left, *right)):
        raise InferenceError("嵌入向量含非有限值")
    denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
    if not denominator or not math.isfinite(denominator):
        raise InferenceError("嵌入向量范数无效")
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(left, right, strict=True)) / denominator))


class EmbeddingClient:
    """服务地址可含 /v1；模型与端点在该客户端生命周期内固定。"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "text-embedding-3-small",
        *,
        api_key: str = "",
        timeout: float = 60,
        retries: int = 2,
        cache_size: int = 2048,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self.retries = min(5, max(0, retries))
        self.cache_size = max(0, cache_size)
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._client = client
        self._owns_client = client is None

    def validate(self) -> None:
        """在生成文本之前校验配置；不发请求、不自动下载模型。"""
        url = httpx.URL(self.base_url)
        if (
            url.scheme not in {"http", "https"} or not url.host or not self.model
            or url.username or url.password or url.query or url.fragment
        ):
            raise InferenceError("cosine_sim 需要 embedding_base_url 和 embedding_model")

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._cache.clear()

    async def similarity(self, reference: str, prediction: str) -> float:
        """参考口径：先截取前 4000 字符再 strip，任一为空得零。"""
        self.validate()
        texts = [reference[:4000].strip(), prediction[:4000].strip()]
        if not all(texts):
            return 0.0
        vectors = await self._vectors(texts)
        return cosine(vectors[0], vectors[1])

    async def vector_pair(self, reference: str, prediction: str) -> list[tuple[float, ...]]:
        """提供脚本所需向量，凭据与网络请求仍由客户端管理。"""
        self.validate()
        texts = [reference[:4000].strip(), prediction[:4000].strip()]
        return await self._vectors(texts) if all(texts) else []

    async def _vectors(self, texts: list[str]) -> list[tuple[float, ...]]:
        vectors = {text: self._cache[text] for text in texts if text in self._cache}
        missing = list(dict.fromkeys(text for text in texts if text not in vectors))
        if missing:
            fresh = await self._request(missing)
            vectors.update(zip(missing, fresh, strict=True))
        for text in texts:
            self._cache[text] = vectors[text]
            self._cache.move_to_end(text)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return [vectors[text] for text in texts]

    async def _request(self, texts: list[str]) -> list[tuple[float, ...]]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        prefix = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        for attempt in range(self.retries + 1):
            try:
                response = await self._client.post(
                    f"{prefix}/embeddings",
                    json={"model": self.model, "input": texts},
                    headers=headers,
                    timeout=self.timeout,
                )
            except httpx.HTTPError as exc:
                if attempt == self.retries:
                    raise InferenceError("嵌入服务连接失败或超时") from exc
            else:
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == self.retries:
                        raise InferenceError(f"嵌入服务返回 {response.status_code}")
                elif response.is_error:
                    raise InferenceError(f"嵌入服务返回 {response.status_code}")
                else:
                    try:
                        data = response.json()["data"]
                        if len(data) != len(texts):
                            raise ValueError("数量不符")
                        indexed = {item["index"]: item["embedding"] for item in data}
                        if any(type(item["index"]) is not int for item in data):
                            raise ValueError("index 类型不符")
                        if set(indexed) != set(range(len(texts))):
                            raise ValueError("index 不符")
                        if any(
                            not isinstance(vector, list)
                            or any(type(x) not in {int, float} for x in vector)
                            for vector in indexed.values()
                        ):
                            raise ValueError("向量类型不符")
                        vectors = [tuple(float(x) for x in indexed[i]) for i in range(len(texts))]
                        for vector in vectors:
                            cosine(vector, vector)
                        return vectors
                    except (ValueError, TypeError, KeyError, OverflowError) as exc:
                        raise InferenceError("嵌入服务响应格式无效") from exc
            await asyncio.sleep(0.1 * 2**attempt)
        raise InferenceError("嵌入请求失败")
