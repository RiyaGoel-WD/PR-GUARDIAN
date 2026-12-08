"""Documentation indexer for Markdown, RST, and plain-text project docs."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pr_guardian.indexing.chunker import _split_text_with_lines
from pr_guardian.indexing.parser import DEFAULT_IGNORE_DIRS, compute_sha256, walk_repo_files
from pr_guardian.models import DocChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DOC_EXTENSIONS: set[str] = {".md", ".rst", ".txt"}


def _build_breadcrumb(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack) or "Document"


def chunk_markdown_doc(
    text: str,
    rel_path: str,
    *,
    max_chunk_chars: int = 3000,
) -> list[DocChunk]:
    """Split a Markdown/text document by heading sections while tracking line numbers."""
    if not text or not text.strip():
        return []

    file_hash = compute_sha256(text)
    lines = text.splitlines()

    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, int, int, str]] = []

    current_lines: list[str] = []
    section_start = 1
    current_section = "Overview"

    for idx, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match:
            if current_lines and "\n".join(current_lines).strip():
                sections.append(
                    (current_section, section_start, idx - 1, "\n".join(current_lines))
                )
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_section = _build_breadcrumb(heading_stack)
            section_start = idx
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_section, section_start, len(lines), "\n".join(current_lines)))

    chunks: list[DocChunk] = []
    for section_name, start_line, end_line, body in sections:
        slices = _split_text_with_lines(
            body,
            base_line=start_line,
            max_chunk_chars=max_chunk_chars,
        )
        for part_idx, (part_start, part_end, part_text) in enumerate(slices):
            suffix = f"#part{part_idx}" if len(slices) > 1 else ""
            chunks.append(
                DocChunk(
                    chunk_id=f"{rel_path}::{section_name}:{part_start}{suffix}",
                    file_path=rel_path,
                    section=section_name,
                    line_start=part_start,
                    line_end=part_end,
                    content=part_text,
                    file_hash=file_hash,
                )
            )
    return chunks


def index_repository_docs(
    repo_root: Path,
    *,
    max_chunk_chars: int = 3000,
) -> list[DocChunk]:
    """Discover and chunk all documentation files in a repository."""
    root = repo_root.resolve()
    doc_files = walk_repo_files(root, extensions=_DOC_EXTENSIONS)

    chunks: list[DocChunk] = []
    for doc_path in doc_files:
        rel_path = doc_path.relative_to(root).as_posix()
        try:
            text = doc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        chunks.extend(chunk_markdown_doc(text, rel_path, max_chunk_chars=max_chunk_chars))
    return chunks


def summarize_repo_tree(repo_root: Path, *, max_depth: int = 3, max_entries: int = 120) -> str:
    """Produce a compact directory tree string for repo-explanation prompts."""
    root = repo_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {repo_root}")

    lines: list[str] = [f"{root.name}/"]
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)

        dirnames[:] = sorted(
            d for d in dirnames if d not in DEFAULT_IGNORE_DIRS and not d.endswith(".egg-info")
        )
        if depth >= max_depth:
            dirnames[:] = []

        if depth > 0:
            indent = "  " * depth
            lines.append(f"{indent}{rel.name}/")

        file_indent = "  " * (depth + 1)
        for filename in sorted(filenames):
            if len(lines) >= max_entries:
                lines.append("  ... (tree truncated)")
                return "\n".join(lines)
            lines.append(f"{file_indent}{filename}")

    return "\n".join(lines)
