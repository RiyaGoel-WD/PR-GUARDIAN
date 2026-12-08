"""AST-based code chunker turning ParsedFile symbols into CodeChunk records."""

from __future__ import annotations

from pathlib import Path

from pr_guardian.indexing.parser import LanguageParser, ParsedFile, parse_repository
from pr_guardian.models import CodeChunk


def _split_text_with_lines(
    text: str,
    *,
    base_line: int,
    max_chunk_chars: int,
) -> list[tuple[int, int, str]]:
    """Split oversized symbol or module text along line boundaries."""
    lines = text.splitlines()
    if not lines:
        return [(base_line, base_line, "")]

    slices: list[tuple[int, int, str]] = []
    buf: list[str] = []
    buf_len = 0
    slice_start = base_line

    for offset, line in enumerate(lines):
        current_line = base_line + offset
        line_cost = len(line) + 1
        if buf and buf_len + line_cost > max_chunk_chars:
            slices.append((slice_start, current_line - 1, "\n".join(buf)))
            buf = []
            buf_len = 0
            slice_start = current_line
        buf.append(line)
        buf_len += line_cost

    if buf:
        slices.append((slice_start, base_line + len(lines) - 1, "\n".join(buf)))

    return slices


def chunk_parsed_file(
    parsed: ParsedFile,
    *,
    max_chunk_chars: int = 4000,
) -> list[CodeChunk]:
    """Convert one ParsedFile into size-bounded CodeChunk objects."""
    if max_chunk_chars < 200:
        raise ValueError("max_chunk_chars must be at least 200.")

    chunks: list[CodeChunk] = []

    if parsed.symbols:
        for symbol in parsed.symbols:
            slices = _split_text_with_lines(
                symbol.source,
                base_line=symbol.line_start,
                max_chunk_chars=max_chunk_chars,
            )
            for part_idx, (line_start, line_end, content) in enumerate(slices):
                suffix = f"#part{part_idx}" if len(slices) > 1 else ""
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{parsed.rel_path}::{symbol.qualname}:{line_start}{suffix}",
                        file_path=parsed.rel_path,
                        language=parsed.language,
                        symbol_name=symbol.qualname,
                        symbol_type=symbol.symbol_type,
                        line_start=line_start,
                        line_end=line_end,
                        content=content,
                        docstring=symbol.docstring,
                        calls=symbol.calls,
                        file_hash=parsed.file_hash,
                    )
                )
        return chunks

    # Fallback for module-only files (constants/config) or files with syntax errors.
    stripped = parsed.source.strip()
    if not stripped:
        return []

    slices = _split_text_with_lines(
        parsed.source,
        base_line=1,
        max_chunk_chars=max_chunk_chars,
    )
    for part_idx, (line_start, line_end, content) in enumerate(slices):
        suffix = f"#part{part_idx}" if len(slices) > 1 else ""
        chunks.append(
            CodeChunk(
                chunk_id=f"{parsed.rel_path}::<module>:{line_start}{suffix}",
                file_path=parsed.rel_path,
                language=parsed.language,
                symbol_name="<module>",
                symbol_type="module",
                line_start=line_start,
                line_end=line_end,
                content=content,
                file_hash=parsed.file_hash,
            )
        )
    return chunks


def chunk_repository(
    repo_root: Path,
    *,
    max_chunk_chars: int = 4000,
    parsers: list[LanguageParser] | None = None,
) -> tuple[list[CodeChunk], list[str]]:
    """Parse and chunk an entire repository into CodeChunk objects and warnings."""
    parsed_files, warnings = parse_repository(repo_root, parsers=parsers)
    all_chunks: list[CodeChunk] = []
    for parsed in parsed_files:
        all_chunks.extend(chunk_parsed_file(parsed, max_chunk_chars=max_chunk_chars))
    return all_chunks, warnings
