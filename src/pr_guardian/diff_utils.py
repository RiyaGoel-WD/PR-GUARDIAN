"""Deterministic unified diff parser and big-diff chunker."""

from __future__ import annotations

import re

from pr_guardian.models import DiffChunk, DiffHunk

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$"
)
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def _strip_diff_prefix(path_token: str) -> str:
    path_token = path_token.strip()
    if path_token.startswith(("a/", "b/")):
        return path_token[2:]
    return path_token


def parse_unified_diff(diff_text: str) -> list[DiffHunk]:
    """Parse a unified git diff string into structured DiffHunk objects.

    Tracks exact new-file line numbers for added lines and old-file line numbers
    for removed lines so downstream findings can cite accurate line ranges.
    """
    if not diff_text or not diff_text.strip():
        return []

    hunks: list[DiffHunk] = []
    lines = diff_text.splitlines()
    current_file = ""
    old_file = ""
    i = 0

    while i < len(lines):
        line = lines[i]

        git_match = _DIFF_GIT_RE.match(line)
        if git_match:
            old_file = git_match.group(1)
            current_file = git_match.group(2)
            i += 1
            continue

        if line.startswith("--- "):
            raw_old = line[4:].strip()
            if raw_old != "/dev/null":
                old_file = _strip_diff_prefix(raw_old)
            i += 1
            continue

        if line.startswith("+++ "):
            raw_new = line[4:].strip()
            # Keep the old path for deleted files instead of recording "/dev/null".
            if raw_new == "/dev/null":
                current_file = old_file or current_file
            else:
                current_file = _strip_diff_prefix(raw_new)
            i += 1
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2) or "1")
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4) or "1")

            hunk_lines = [line]
            added_lines: list[tuple[int, str]] = []
            removed_lines: list[tuple[int, str]] = []

            old_cursor = old_start
            new_cursor = new_start
            i += 1

            while i < len(lines):
                body_line = lines[i]
                if (
                    body_line.startswith("diff --git ")
                    or body_line.startswith("--- ")
                    or _HUNK_HEADER_RE.match(body_line)
                ):
                    break

                hunk_lines.append(body_line)
                if body_line.startswith("+") and not body_line.startswith("+++"):
                    added_lines.append((new_cursor, body_line[1:]))
                    new_cursor += 1
                elif body_line.startswith("-") and not body_line.startswith("---"):
                    removed_lines.append((old_cursor, body_line[1:]))
                    old_cursor += 1
                elif body_line.startswith(" "):
                    old_cursor += 1
                    new_cursor += 1
                # "\ No newline at end of file" stays in content without advancing line counters.
                i += 1

            hunks.append(
                DiffHunk(
                    file_path=current_file,
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    header=line,
                    content="\n".join(hunk_lines),
                    added_lines=added_lines,
                    removed_lines=removed_lines,
                )
            )
            continue

        i += 1

    return hunks


def _hunk_end_line(hunk: DiffHunk) -> int:
    if hunk.new_count == 0:
        return hunk.new_start
    return max(hunk.new_start, hunk.new_start + hunk.new_count - 1)


def _split_oversized_hunk(hunk: DiffHunk, max_chars: int) -> list[tuple[int, int, str]]:
    """Split a single large hunk along line boundaries while keeping file/hunk context."""
    lines = hunk.content.splitlines()
    header = lines[0] if lines else hunk.header
    body_lines = lines[1:] if len(lines) > 1 else []
    prefix = f"# File: {hunk.file_path}\n{header}\n"

    # Guard against tiny max_chars values in tests or caller configs.
    available = max(max_chars - len(prefix), 120)

    pieces: list[tuple[int, int, str]] = []
    current_lines: list[str] = []
    current_len = 0
    piece_start = hunk.new_start
    line_cursor = hunk.new_start
    piece_end = hunk.new_start

    for body_line in body_lines:
        line_cost = len(body_line) + 1
        if current_lines and current_len + line_cost > available:
            pieces.append(
                (piece_start, max(piece_start, piece_end), prefix + "\n".join(current_lines))
            )
            current_lines = []
            current_len = 0
            piece_start = line_cursor

        current_lines.append(body_line)
        current_len += line_cost

        if body_line.startswith("+") or body_line.startswith(" "):
            piece_end = line_cursor
            line_cursor += 1

    if current_lines or not pieces:
        pieces.append(
            (piece_start, max(piece_start, piece_end), prefix + "\n".join(current_lines))
        )

    return pieces


def chunk_diff(
    diff_text: str,
    *,
    max_chars_per_chunk: int = 8000,
) -> list[DiffChunk]:
    """Group or split parsed diff hunks into size-bounded DiffChunk slices.

    Hunks from the same file are packed together until adding the next hunk
    would exceed max_chars_per_chunk. Single hunks larger than the limit are
    split cleanly along line boundaries.
    """
    if max_chars_per_chunk < 200:
        raise ValueError("max_chars_per_chunk must be at least 200 characters.")

    hunks = parse_unified_diff(diff_text)
    if not hunks:
        return []

    chunks: list[DiffChunk] = []
    buffer_file: str | None = None
    buffer_parts: list[str] = []
    buffer_start = 0
    buffer_end = 0
    buffer_len = 0

    def _flush_buffer() -> None:
        nonlocal buffer_file, buffer_parts, buffer_start, buffer_end, buffer_len
        if buffer_file is None or not buffer_parts:
            return
        body = "\n".join(buffer_parts)
        chunks.append(
            DiffChunk(
                chunk_index=len(chunks),
                file_path=buffer_file,
                line_start=buffer_start,
                line_end=buffer_end,
                content=body,
                char_count=len(body),
            )
        )
        buffer_file = None
        buffer_parts = []
        buffer_start = 0
        buffer_end = 0
        buffer_len = 0

    for hunk in hunks:
        file_banner = f"# File: {hunk.file_path}\n"
        formatted_hunk = f"{file_banner}{hunk.content}"

        # Split oversized single hunks rather than exceeding the LLM context budget.
        if len(formatted_hunk) > max_chars_per_chunk:
            _flush_buffer()
            for piece_start, piece_end, piece_content in _split_oversized_hunk(
                hunk, max_chars_per_chunk
            ):
                chunks.append(
                    DiffChunk(
                        chunk_index=len(chunks),
                        file_path=hunk.file_path,
                        line_start=piece_start,
                        line_end=piece_end,
                        content=piece_content,
                        char_count=len(piece_content),
                    )
                )
            continue

        hunk_end = _hunk_end_line(hunk)
        addition_len = len(hunk.content) + 1

        if buffer_file == hunk.file_path and buffer_len + addition_len <= max_chars_per_chunk:
            buffer_parts.append(hunk.content)
            buffer_end = max(buffer_end, hunk_end)
            buffer_len += addition_len
        else:
            _flush_buffer()
            buffer_file = hunk.file_path
            buffer_parts = [formatted_hunk]
            buffer_start = hunk.new_start
            buffer_end = hunk_end
            buffer_len = len(formatted_hunk)

    _flush_buffer()
    return chunks
