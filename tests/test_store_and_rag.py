"""Unit tests for embeddings, Chroma vector store, and RAG contributor answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pr_guardian import cli
from pr_guardian.analysis.contributor import (
    RawCitation,
    RawRAGResponse,
    answer_repo_question,
    index_and_explain_repo,
)
from pr_guardian.config import Settings
from pr_guardian.indexing.chunker import chunk_repository
from pr_guardian.indexing.docs_index import index_repository_docs
from pr_guardian.indexing.embeddings import (
    EmbeddingError,
    GeminiEmbeddingProvider,
    HashingEmbeddingProvider,
    create_embedding_provider,
)
from pr_guardian.indexing.store import RepoVectorStore
from pr_guardian.llm import LLMClient


def test_hashing_embedding_provider_and_factory() -> None:
    embedder = HashingEmbeddingProvider(dimensions=64)
    vecs = embedder.embed_texts(["def verify_token(token): pass", ""])

    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    assert sum(v * v for v in vecs[0]) == pytest.approx(1.0)
    assert vecs[1] == [0.0] * 64

    with pytest.raises(EmbeddingError):
        create_embedding_provider(Settings(embedding_provider="gemini", gemini_api_key=""))

    with pytest.raises(EmbeddingError):
        create_embedding_provider(Settings(embedding_provider="invalid"))


def test_gemini_embedding_provider_with_mocked_sdk(mocker: Any) -> None:
    fake_sdk = mocker.MagicMock()
    item1 = mocker.MagicMock(values=[0.1, 0.2, 0.3])
    item2 = mocker.MagicMock(values=[0.4, 0.5, 0.6])
    fake_sdk.models.embed_content.return_value = mocker.MagicMock(embeddings=[item1, item2])

    provider = GeminiEmbeddingProvider(api_key="", client=fake_sdk)
    vectors = provider.embed_texts(["hello", "world"])

    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_repo_vector_store_index_query_and_delete(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text(
        "def verify_password(password: str) -> bool:\n"
        "    return len(password) >= 8\n",
        encoding="utf-8",
    )
    (tmp_path / "math_utils.py").write_text(
        "def add_numbers(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# App\n## Contributing\nRun pytest before opening a pull request.\n",
        encoding="utf-8",
    )

    store = RepoVectorStore(
        HashingEmbeddingProvider(dimensions=64),
        persist_dir=tmp_path / "chroma",
    )

    code_chunks, _ = chunk_repository(tmp_path)
    doc_chunks = index_repository_docs(tmp_path)

    assert store.index_code_chunks(code_chunks) == 2
    assert store.index_doc_chunks(doc_chunks) == 2
    assert store.counts()["code_chunks"] == 2
    assert store.counts()["docs"] == 2

    code_hits = store.query_code("verify password length", top_k=2)
    assert len(code_hits) == 2
    assert code_hits[0].file_path == "auth.py"

    filtered = store.query_code("add numbers", top_k=2, file_filter="math_utils.py")
    assert len(filtered) == 1
    assert filtered[0].symbol_name == "add_numbers"

    doc_hits = store.query_docs("contributing pytest", top_k=2)
    assert len(doc_hits) == 2
    assert any("Contributing" in hit.section for hit in doc_hits)

    store.delete_code_by_file("auth.py")
    store.delete_docs_by_file("README.md")
    assert store.counts()["code_chunks"] == 1
    assert store.counts()["docs"] == 0


def test_answer_repo_question_and_fallback_citations(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def start_server():\n    return True\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# MyApp\n## Usage\nRun start_server.\n", encoding="utf-8")

    store = RepoVectorStore(
        HashingEmbeddingProvider(dimensions=64),
        persist_dir=tmp_path / "chroma_rag",
    )

    class FakeProvider:
        def __init__(self, with_citations: bool) -> None:
            self.with_citations = with_citations

        def generate_structured(
            self,
            prompt: str,
            response_schema: type[RawRAGResponse],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[RawRAGResponse, str, int, int]:
            cites = (
                [
                    RawCitation(
                        source_type="code",
                        file_path="app.py",
                        location="L1-L2",
                        snippet="start_server",
                    )
                ]
                if self.with_citations
                else []
            )
            parsed = response_schema(answer="start_server boots the app.", citations=cites)
            return parsed, parsed.model_dump_json(), 80, 25

    empty_answer = answer_repo_question(
        "How does it start?",
        store,
        LLMClient(FakeProvider(True), "gemini", "gemini-2.5-flash"),
    )
    assert "empty" in empty_answer.answer.lower()

    cited_answer = index_and_explain_repo(
        tmp_path,
        store,
        LLMClient(FakeProvider(True), "gemini", "gemini-2.5-flash"),
        question="How do I start the server?",
    )
    assert "start_server" in cited_answer.answer
    assert cited_answer.citations[0].file_path == "app.py"
    assert cited_answer.citations[0].location == "L1-L2"

    # When model omits citations, fallback attaches retrieved code/doc pointers.
    fallback_answer = answer_repo_question(
        "How do I start the server?",
        store,
        LLMClient(FakeProvider(False), "gemini", "gemini-2.5-flash"),
    )
    assert len(fallback_answer.citations) >= 1
    assert any("omitted explicit citations" in w for w in fallback_answer.warnings)


def test_cli_explain_repo_command(tmp_path: Path, mocker: Any, capsys: Any) -> None:
    (tmp_path / "main.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    class FakeProvider:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type[RawRAGResponse],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[RawRAGResponse, str, int, int]:
            parsed = response_schema(
                answer="main.py defines greet().",
                citations=[
                    RawCitation(source_type="code", file_path="main.py", location="L1-L2")
                ],
            )
            return parsed, parsed.model_dump_json(), 30, 15

    mocker.patch.object(
        cli,
        "create_embedding_provider",
        return_value=HashingEmbeddingProvider(dimensions=64),
    )
    mocker.patch.object(
        cli,
        "create_llm_client",
        return_value=LLMClient(FakeProvider(), "gemini", "gemini-2.5-flash"),
    )

    persist_dir = tmp_path / ".chroma_test"
    code = cli.main(
        [
            "explain-repo",
            str(tmp_path),
            "--question",
            "What does main.py do?",
            "--persist-dir",
            str(persist_dir),
        ]
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "main.py defines greet()." in out
    assert "[code] main.py (L1-L2)" in out
