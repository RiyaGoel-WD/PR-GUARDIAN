"""Unit tests for repo walking, AST parsing, code chunking, and docs indexing."""

from __future__ import annotations

from pathlib import Path

import pytest

from pr_guardian.indexing.chunker import chunk_parsed_file, chunk_repository
from pr_guardian.indexing.docs_index import (
    chunk_markdown_doc,
    index_repository_docs,
    summarize_repo_tree,
)
from pr_guardian.indexing.parser import PythonASTParser, parse_repository, walk_repo_files


def test_walk_repo_files_skips_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def run():\n    pass\n", encoding="utf-8")

    # Ignored directories should never be returned.
    for ignored in (".venv", "__pycache__", ".git", "node_modules"):
        (tmp_path / ignored).mkdir()
        (tmp_path / ignored / "skip.py").write_text("y = 2\n", encoding="utf-8")

    found = walk_repo_files(tmp_path, extensions={".py"})
    rel_paths = [p.relative_to(tmp_path).as_posix() for p in found]

    assert rel_paths == ["app.py", "pkg/mod.py"]


def test_python_ast_parser_extracts_symbols_and_handles_syntax_error(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        '"""Auth service."""\n\n'
        "def verify_token(token: str) -> bool:\n"
        '    """Check non-empty token."""\n'
        "    return helper(token)\n\n"
        "class AuthClient:\n"
        "    async def login(self, user: str) -> str:\n"
        "        return verify_token(user)\n\n"
        "class EmptyConfig:\n"
        "    TIMEOUT = 30\n",
        encoding="utf-8",
    )
    (tmp_path / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")

    parsed_files, warnings = parse_repository(tmp_path)

    assert len(parsed_files) == 2
    assert len(warnings) == 1
    assert "SyntaxError in broken.py" in warnings[0]

    service = next(p for p in parsed_files if p.rel_path == "service.py")
    qualnames = [s.qualname for s in service.symbols]
    assert qualnames == ["verify_token", "AuthClient.login", "EmptyConfig"]
    assert service.symbols[0].docstring == "Check non-empty token."
    assert "helper" in service.symbols[0].calls
    assert "verify_token" in service.symbols[1].calls


def test_chunk_repository_handles_modules_and_oversized_functions(tmp_path: Path) -> None:
    (tmp_path / "constants.py").write_text("API_URL = 'https://example.com'\n", encoding="utf-8")
    big_body = "\n".join(f"    total += {i}" for i in range(40))
    (tmp_path / "big_fn.py").write_text(
        f"def compute():\n    total = 0\n{big_body}\n    return total\n",
        encoding="utf-8",
    )

    chunks, warnings = chunk_repository(tmp_path, max_chunk_chars=220)

    assert warnings == []
    module_chunks = [c for c in chunks if c.file_path == "constants.py"]
    assert len(module_chunks) == 1
    assert module_chunks[0].symbol_type == "module"

    big_chunks = [c for c in chunks if c.file_path == "big_fn.py"]
    assert len(big_chunks) > 1
    assert all(c.symbol_name == "compute" for c in big_chunks)
    assert len({c.chunk_id for c in big_chunks}) == len(big_chunks)


def test_chunk_parsed_file_rejects_tiny_limit() -> None:
    parsed = PythonASTParser().parse_source("x = 1\n", "a.py")
    with pytest.raises(ValueError):
        chunk_parsed_file(parsed, max_chunk_chars=50)


def test_docs_indexer_and_repo_tree(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(
        "# Demo Repo\nIntro text.\n\n## Setup\nRun pytest.\n\n### Local Env\nCopy .env.\n",
        encoding="utf-8",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "GUIDE.md").write_text("# Guide\nDetails.\n", encoding="utf-8")

    doc_chunks = index_repository_docs(tmp_path)
    sections = [c.section for c in doc_chunks]

    assert "Demo Repo" in sections
    assert "Demo Repo > Setup" in sections
    assert "Demo Repo > Setup > Local Env" in sections
    assert "Guide" in sections

    assert chunk_markdown_doc("   \n", "empty.md") == []

    tree = summarize_repo_tree(tmp_path)
    assert "README.md" in tree
    assert "GUIDE.md" in tree
