"""Swappable embedding providers for indexing code, docs, and issues."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol

from pr_guardian.config import Settings

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EmbeddingError(Exception):
    """Raised when embedding configuration or generation fails."""


class EmbeddingProvider(Protocol):
    """Interface implemented by any text embedding backend."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one float embedding vector per input text."""


class HashingEmbeddingProvider:
    """Lightweight offline bag-of-tokens embedder for local tests and dry runs."""

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be at least 16.")
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimensions
            tokens = _TOKEN_RE.findall(text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[idx] += sign

            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class GeminiEmbeddingProvider:
    """Embedding backend using Google Gemini's embed_content API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        client: Any = None,
        batch_size: int = 50,
    ) -> None:
        if client is None and not api_key:
            raise EmbeddingError(
                "GEMINI_API_KEY is required when using EMBEDDING_PROVIDER='gemini'."
            )
        self.model = model
        self.batch_size = batch_size
        if client is not None:
            self._client = client
        else:
            from google import genai

            self._client = genai.Client(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
            except Exception as exc:
                raise EmbeddingError(f"Gemini embedding request failed: {exc}") from exc

            embeddings = getattr(response, "embeddings", None) or []
            for item in embeddings:
                values = list(getattr(item, "values", []) or [])
                vectors.append([float(v) for v in values])

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embedding vectors, received {len(vectors)}."
            )
        return vectors


class SentenceTransformerEmbeddingProvider:
    """Optional local embedding backend using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", model: Any = None) -> None:
        if model is not None:
            self._model = model
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Install it or set EMBEDDING_PROVIDER=gemini."
            ) from exc

        self._model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, row)) for row in encoded]


def create_embedding_provider(
    settings: Settings,
    *,
    provider: EmbeddingProvider | None = None,
) -> EmbeddingProvider:
    """Build an EmbeddingProvider from Settings."""
    if provider is not None:
        return provider

    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
        )
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbeddingProvider(model_name=settings.local_embedding_model)
    if settings.embedding_provider == "hashing":
        return HashingEmbeddingProvider()

    raise EmbeddingError(
        f"Unsupported EMBEDDING_PROVIDER={settings.embedding_provider!r}. "
        "Choose 'gemini', 'sentence-transformers', or 'hashing'."
    )
