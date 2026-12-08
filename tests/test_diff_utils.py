"""Unit tests for unified diff parsing and big-diff chunking."""

from __future__ import annotations

import pytest

from pr_guardian.diff_utils import chunk_diff, parse_unified_diff

_SAMPLE_DIFF = """diff --git a/auth.py b/auth.py
index 1111111..2222222 100644
--- a/auth.py
+++ b/auth.py
@@ -10,3 +10,4 @@ def verify(token):
     if not token:
         return False
+    return check_expiry(token)
     return True
@@ -30,2 +31,3 @@ def logout(user):
     clear_session(user)
+    audit_log(user)
diff --git a/old_module.py b/old_module.py
deleted file mode 100644
--- a/old_module.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def unused():
-    pass
"""


def test_parse_unified_diff_tracks_lines_and_deleted_files() -> None:
    hunks = parse_unified_diff(_SAMPLE_DIFF)

    assert len(hunks) == 3
    assert hunks[0].file_path == "auth.py"
    assert hunks[0].added_lines == [(12, "    return check_expiry(token)")]
    assert hunks[1].file_path == "auth.py"
    assert hunks[1].added_lines == [(32, "    audit_log(user)")]

    # Deleted file should keep old path instead of /dev/null.
    assert hunks[2].file_path == "old_module.py"
    assert hunks[2].removed_lines == [(1, "def unused():"), (2, "    pass")]


def test_parse_unified_diff_empty() -> None:
    assert parse_unified_diff("") == []
    assert parse_unified_diff("   \n  ") == []


def test_chunk_diff_packs_same_file_hunks_and_separates_files() -> None:
    chunks = chunk_diff(_SAMPLE_DIFF, max_chars_per_chunk=2000)

    assert len(chunks) == 2
    assert chunks[0].file_path == "auth.py"
    assert chunks[0].line_start == 10
    assert chunks[0].line_end == 33
    assert "check_expiry" in chunks[0].content
    assert "audit_log" in chunks[0].content

    assert chunks[1].file_path == "old_module.py"


def test_chunk_diff_splits_oversized_single_hunk() -> None:
    many_lines = "\n".join(f"+line_{i} = {i}" for i in range(40))
    big_diff = (
        "diff --git a/big.py b/big.py\n"
        "--- a/big.py\n"
        "+++ b/big.py\n"
        "@@ -1,0 +1,40 @@\n"
        f"{many_lines}\n"
    )

    chunks = chunk_diff(big_diff, max_chars_per_chunk=250)

    assert len(chunks) > 1
    assert all(chunk.file_path == "big.py" for chunk in chunks)
    assert all("# File: big.py" in chunk.content for chunk in chunks)
    assert all(chunk.char_count <= 250 for chunk in chunks)


def test_chunk_diff_rejects_tiny_budget() -> None:
    with pytest.raises(ValueError):
        chunk_diff(_SAMPLE_DIFF, max_chars_per_chunk=50)
