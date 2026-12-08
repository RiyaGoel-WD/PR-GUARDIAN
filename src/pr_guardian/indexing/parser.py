"""Repository walker and language-extensible AST parser (Python v1)."""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".chroma",
        "chroma_db",
        "node_modules",
        "dist",
        "build",
        ".eggs",
    }
)


class ParsedSymbol(BaseModel):
    """Single function, method, or class extracted from source code."""

    name: str
    qualname: str
    symbol_type: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    docstring: str = ""
    source: str
    calls: list[str] = Field(default_factory=list)


class ParsedFile(BaseModel):
    """Parsed representation of one source file."""

    rel_path: str
    language: str
    file_hash: str
    symbols: list[ParsedSymbol] = Field(default_factory=list)
    source: str = ""
    parse_error: str | None = None


class LanguageParser(Protocol):
    """Protocol so tree-sitter parsers for other languages can plug in later."""

    language: str

    def supports_extension(self, suffix: str) -> bool:
        """Return True if this parser handles the given file extension."""

    def parse_source(self, source: str, rel_path: str) -> ParsedFile:
        """Parse source text into a ParsedFile without raising on syntax errors."""


def compute_sha256(text: str) -> str:
    """Return a stable SHA-256 hex digest for file contents."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _extract_call_names(node: ast.AST) -> list[str]:
    """Collect unique callee names inside an AST subtree."""
    calls: list[str] = []
    seen: set[str] = set()

    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        name = ""
        if isinstance(child.func, ast.Name):
            name = child.func.id
        elif isinstance(child.func, ast.Attribute):
            name = child.func.attr

        if name and name not in seen:
            seen.add(name)
            calls.append(name)
    return calls


def _slice_lines(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[max(start - 1, 0) : end])


class PythonASTParser:
    """Deterministic Python parser built on the standard library ast module."""

    language = "python"

    def supports_extension(self, suffix: str) -> bool:
        return suffix.lower() == ".py"

    def parse_source(self, source: str, rel_path: str) -> ParsedFile:
        file_hash = compute_sha256(source)
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            # Never crash a repo index run because one file has invalid Python syntax.
            return ParsedFile(
                rel_path=rel_path,
                language=self.language,
                file_hash=file_hash,
                source=source,
                parse_error=f"SyntaxError in {rel_path} at line {exc.lineno}: {exc.msg}",
            )

        lines = source.splitlines()
        symbols: list[ParsedSymbol] = []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                line_start = node.lineno
                line_end = getattr(node, "end_lineno", line_start) or line_start
                symbol_type = (
                    "async_function"
                    if isinstance(node, ast.AsyncFunctionDef)
                    else "function"
                )
                symbols.append(
                    ParsedSymbol(
                        name=node.name,
                        qualname=node.name,
                        symbol_type=symbol_type,
                        line_start=line_start,
                        line_end=line_end,
                        docstring=ast.get_docstring(node) or "",
                        source=_slice_lines(lines, line_start, line_end),
                        calls=_extract_call_names(node),
                    )
                )
            elif isinstance(node, ast.ClassDef):
                class_start = node.lineno
                class_end = getattr(node, "end_lineno", class_start) or class_start
                methods = [
                    child
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                for method in methods:
                    m_start = method.lineno
                    m_end = getattr(method, "end_lineno", m_start) or m_start
                    symbols.append(
                        ParsedSymbol(
                            name=method.name,
                            qualname=f"{node.name}.{method.name}",
                            symbol_type="method",
                            line_start=m_start,
                            line_end=m_end,
                            docstring=ast.get_docstring(method) or "",
                            source=_slice_lines(lines, m_start, m_end),
                            calls=_extract_call_names(method),
                        )
                    )
                # Keep class-only definitions (e.g., Pydantic models, dataclasses, enums).
                if not methods:
                    symbols.append(
                        ParsedSymbol(
                            name=node.name,
                            qualname=node.name,
                            symbol_type="class",
                            line_start=class_start,
                            line_end=class_end,
                            docstring=ast.get_docstring(node) or "",
                            source=_slice_lines(lines, class_start, class_end),
                            calls=_extract_call_names(node),
                        )
                    )

        return ParsedFile(
            rel_path=rel_path,
            language=self.language,
            file_hash=file_hash,
            symbols=symbols,
            source=source,
        )


def walk_repo_files(
    repo_root: Path,
    *,
    extensions: set[str] | None = None,
    ignore_dirs: set[str] | None = None,
) -> list[Path]:
    """Walk repo_root deterministically, skipping build, cache, and venv directories."""
    root = repo_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {repo_root}")

    ignored = set(DEFAULT_IGNORE_DIRS)
    if ignore_dirs:
        ignored.update(ignore_dirs)

    allowed_exts = {ext.lower() for ext in extensions} if extensions else None
    matched: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in place so os.walk skips their subtrees.
        dirnames[:] = sorted(
            d for d in dirnames if d not in ignored and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            file_path = Path(dirpath) / filename
            if allowed_exts is not None and file_path.suffix.lower() not in allowed_exts:
                continue
            matched.append(file_path)

    matched.sort(key=lambda p: p.relative_to(root).as_posix())
    return matched


def parse_repository(
    repo_root: Path,
    *,
    parsers: list[LanguageParser] | None = None,
    ignore_dirs: set[str] | None = None,
) -> tuple[list[ParsedFile], list[str]]:
    """Parse all supported source files in repo_root and collect any parse warnings."""
    active_parsers: list[LanguageParser] = parsers or [PythonASTParser()]
    root = repo_root.resolve()
    files = walk_repo_files(root, ignore_dirs=ignore_dirs)

    parsed_files: list[ParsedFile] = []
    warnings: list[str] = []

    for file_path in files:
        parser = next(
            (
                candidate
                for candidate in active_parsers
                if candidate.supports_extension(file_path.suffix)
            ),
            None,
        )
        if parser is None:
            continue

        rel_path = file_path.relative_to(root).as_posix()
        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            warnings.append(f"Could not read {rel_path}: {exc}")
            continue

        parsed = parser.parse_source(source, rel_path)
        if parsed.parse_error:
            warnings.append(parsed.parse_error)
        parsed_files.append(parsed)

    return parsed_files, warnings
