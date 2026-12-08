"""Chroma vector store managing code_chunks, docs, and issues collections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel

from pr_guardian.indexing.embeddings import EmbeddingProvider
from pr_guardian.models import CodeChunk, DocChunk


class RetrievedCodeChunk(BaseModel):
    """Code chunk returned from a Chroma similarity search."""

    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    line_start: int
    line_end: int
    content: str
    distance: float = 0.0


class RetrievedDocChunk(BaseModel):
    """Documentation chunk returned from a Chroma similarity search."""

    chunk_id: str
    file_path: str
    section: str
    line_start: int
    line_end: int
    content: str
    distance: float = 0.0


def _format_code_for_embedding(chunk: CodeChunk) -> str:
    header = (
        f"File: {chunk.file_path}\n"
        f"Symbol: {chunk.symbol_name} ({chunk.symbol_type})\n"
        f"Lines: {chunk.line_start}-{chunk.line_end}\n"
    )
    return f"{header}{chunk.content}"


def _format_doc_for_embedding(chunk: DocChunk) -> str:
    return f"Doc: {chunk.file_path}\nSection: {chunk.section}\n{chunk.content}"


class RepoVectorStore:
    """Wrapper over Chroma collections for repository code, docs, and issues."""

    CODE_COLLECTION = "code_chunks"
    DOCS_COLLECTION = "docs"
    ISSUES_COLLECTION = "issues"

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        *,
        persist_dir: str | Path | None = None,
        client: Any = None,
    ) -> None:
        self._embedder = embedding_provider
        if client is not None:
            self._client = client
        elif persist_dir is not None:
            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        else:
            self._client = chromadb.EphemeralClient()

        self._code = self._client.get_or_create_collection(name=self.CODE_COLLECTION)
        self._docs = self._client.get_or_create_collection(name=self.DOCS_COLLECTION)
        self._issues = self._client.get_or_create_collection(name=self.ISSUES_COLLECTION)

    def index_code_chunks(self, chunks: list[CodeChunk]) -> int:
        """Upsert AST code chunks into the code_chunks Chroma collection."""
        if not chunks:
            return 0

        texts = [_format_code_for_embedding(chunk) for chunk in chunks]
        embeddings = self._embedder.embed_texts(texts)

        self._code.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "file_path": chunk.file_path,
                    "language": chunk.language,
                    "symbol_name": chunk.symbol_name,
                    "symbol_type": chunk.symbol_type,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                    "file_hash": chunk.file_hash,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def index_doc_chunks(self, chunks: list[DocChunk]) -> int:
        """Upsert documentation section chunks into the docs Chroma collection."""
        if not chunks:
            return 0

        texts = [_format_doc_for_embedding(chunk) for chunk in chunks]
        embeddings = self._embedder.embed_texts(texts)

        self._docs.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "file_path": chunk.file_path,
                    "section": chunk.section,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                    "file_hash": chunk.file_hash,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def delete_code_by_file(self, file_path: str) -> None:
        """Remove all indexed code chunks belonging to file_path."""
        if self._code.count() == 0:
            return
        self._code.delete(where={"file_path": file_path})

    def delete_docs_by_file(self, file_path: str) -> None:
        """Remove all indexed doc chunks belonging to file_path."""
        if self._docs.count() == 0:
            return
        self._docs.delete(where={"file_path": file_path})

    def query_code(
        self,
        query: str,
        *,
        top_k: int = 5,
        file_filter: str | None = None,
    ) -> list[RetrievedCodeChunk]:
        """Return the top_k most relevant code chunks for a query."""
        total = self._code.count()
        if total == 0 or not query.strip():
            return []

        n_results = min(top_k, total)
        query_vec = self._embedder.embed_texts([query])[0]
        where = {"file_path": file_filter} if file_filter else None

        result = self._code.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        items: list[RetrievedCodeChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] or {}
            items.append(
                RetrievedCodeChunk(
                    chunk_id=chunk_id,
                    file_path=str(meta.get("file_path", "")),
                    symbol_name=str(meta.get("symbol_name", "")),
                    symbol_type=str(meta.get("symbol_type", "")),
                    line_start=int(meta.get("line_start", 1)),
                    line_end=int(meta.get("line_end", 1)),
                    content=docs[idx] or "",
                    distance=float(dists[idx]) if idx < len(dists) else 0.0,
                )
            )
        return items

    def query_docs(self, query: str, *, top_k: int = 5) -> list[RetrievedDocChunk]:
        """Return the top_k most relevant documentation sections for a query."""
        total = self._docs.count()
        if total == 0 or not query.strip():
            return []

        n_results = min(top_k, total)
        query_vec = self._embedder.embed_texts([query])[0]
        result = self._docs.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        items: list[RetrievedDocChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] or {}
            items.append(
                RetrievedDocChunk(
                    chunk_id=chunk_id,
                    file_path=str(meta.get("file_path", "")),
                    section=str(meta.get("section", "")),
                    line_start=int(meta.get("line_start", 1)),
                    line_end=int(meta.get("line_end", 1)),
                    content=docs[idx] or "",
                    distance=float(dists[idx]) if idx < len(dists) else 0.0,
                )
            )
        return items

    def counts(self) -> dict[str, int]:
        """Return item counts across all managed Chroma collections."""
        return {
            self.CODE_COLLECTION: self._code.count(),
            self.DOCS_COLLECTION: self._docs.count(),
            self.ISSUES_COLLECTION: self._issues.count(),
        }
