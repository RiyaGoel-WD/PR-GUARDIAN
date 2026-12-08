"""RAG-powered repository explanation and contributor guidance with citations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from pr_guardian.indexing.chunker import chunk_repository
from pr_guardian.indexing.docs_index import index_repository_docs, summarize_repo_tree
from pr_guardian.indexing.store import RepoVectorStore, RetrievedCodeChunk, RetrievedDocChunk
from pr_guardian.llm import LLMClient
from pr_guardian.models import Citation, RAGAnswer

_DEFAULT_EXPLAIN_QUESTION = (
    "Explain the repository architecture, main modules, entry points, and how to run tests "
    "or contribute."
)

_SYSTEM_PROMPT = """You are PR Guardian's contributor assistant.
Answer questions about a repository using ONLY the provided directory tree, code chunks,
and documentation sections.

Rules:
1. Cite exact file paths and line ranges (e.g. L12-L34) for code, or file path and section
   heading for docs.
2. Explain conventions and responsibilities clearly for someone new to the codebase.
3. If the retrieved context does not cover part of the question, say what is missing rather
   than guessing.
"""


class RawCitation(BaseModel):
    """Structured citation returned by the LLM."""

    source_type: Literal["code", "doc"]
    file_path: str
    location: str
    snippet: str = ""


class RawRAGResponse(BaseModel):
    """Structured RAG response schema before citation verification."""

    answer: str
    citations: list[RawCitation] = Field(default_factory=list)


def _format_retrieved_context(
    code_hits: list[RetrievedCodeChunk],
    doc_hits: list[RetrievedDocChunk],
    repo_tree: str,
) -> str:
    sections: list[str] = []
    if repo_tree.strip():
        sections.append(f"## Repository Tree\n```text\n{repo_tree}\n```")

    if doc_hits:
        doc_blocks = []
        for hit in doc_hits:
            doc_blocks.append(
                f"### [DOC] {hit.file_path} | Section: {hit.section} "
                f"(L{hit.line_start}-L{hit.line_end})\n{hit.content}"
            )
        sections.append("## Retrieved Documentation\n" + "\n\n".join(doc_blocks))

    if code_hits:
        code_blocks = []
        for hit in code_hits:
            code_blocks.append(
                f"### [CODE] {hit.file_path}:L{hit.line_start}-L{hit.line_end} "
                f"({hit.symbol_name})\n```python\n{hit.content}\n```"
            )
        sections.append("## Retrieved Code\n" + "\n\n".join(code_blocks))

    return "\n\n".join(sections)


def _fallback_citations(
    code_hits: list[RetrievedCodeChunk],
    doc_hits: list[RetrievedDocChunk],
) -> list[Citation]:
    citations: list[Citation] = []
    for hit in code_hits[:3]:
        citations.append(
            Citation(
                source_type="code",
                file_path=hit.file_path,
                location=f"L{hit.line_start}-L{hit.line_end}",
                snippet=hit.symbol_name,
            )
        )
    for hit in doc_hits[:2]:
        citations.append(
            Citation(
                source_type="doc",
                file_path=hit.file_path,
                location=hit.section,
            )
        )
    return citations


def answer_repo_question(
    question: str,
    store: RepoVectorStore,
    llm_client: LLMClient,
    *,
    repo_tree: str = "",
    code_top_k: int = 6,
    doc_top_k: int = 4,
) -> RAGAnswer:
    """Retrieve relevant code and doc chunks from Chroma and synthesize a cited answer."""
    clean_question = question.strip() or _DEFAULT_EXPLAIN_QUESTION
    code_hits = store.query_code(clean_question, top_k=code_top_k)
    doc_hits = store.query_docs(clean_question, top_k=doc_top_k)

    warnings: list[str] = []
    if not code_hits and not doc_hits and not repo_tree.strip():
        return RAGAnswer(
            answer="The repository index is empty; index code or docs before asking questions.",
            warnings=["No indexed code or documentation chunks found."],
        )

    context = _format_retrieved_context(code_hits, doc_hits, repo_tree)
    prompt = f"Question:\n{clean_question}\n\nContext:\n{context}"

    result = llm_client.call_structured(
        prompt=prompt,
        response_schema=RawRAGResponse,
        system_prompt=_SYSTEM_PROMPT,
    )

    citations = [
        Citation(
            source_type=c.source_type,
            file_path=c.file_path.strip(),
            location=c.location.strip(),
            snippet=c.snippet.strip(),
        )
        for c in result.parsed.citations
        if c.file_path.strip()
    ]
    # Guarantee grounded pointers whenever retrieved chunks exist.
    if not citations and (code_hits or doc_hits):
        citations = _fallback_citations(code_hits, doc_hits)
        warnings.append("Model omitted explicit citations; attached top retrieved sources.")

    return RAGAnswer(
        answer=result.parsed.answer.strip(),
        citations=citations,
        warnings=warnings,
        usage=result.usage,
    )


def index_and_explain_repo(
    repo_root: Path,
    store: RepoVectorStore,
    llm_client: LLMClient,
    *,
    question: str | None = None,
) -> RAGAnswer:
    """Index code and docs for repo_root into Chroma and answer a contributor question."""
    code_chunks, parse_warnings = chunk_repository(repo_root)
    doc_chunks = index_repository_docs(repo_root)

    store.index_code_chunks(code_chunks)
    store.index_doc_chunks(doc_chunks)

    repo_tree = summarize_repo_tree(repo_root)
    answer = answer_repo_question(
        question or _DEFAULT_EXPLAIN_QUESTION,
        store,
        llm_client,
        repo_tree=repo_tree,
    )
    if parse_warnings:
        answer.warnings.extend(parse_warnings)
    return answer
