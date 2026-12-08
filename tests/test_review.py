"""Unit tests for the basic diff review analyzer."""

from __future__ import annotations

from typing import Any

from pr_guardian.analysis.review import RawReviewFinding, RawReviewResponse, review_diff
from pr_guardian.llm import LLMClient
from pr_guardian.models import PRData


def _make_pr(diff: str) -> PRData:
    return PRData(
        owner="acme",
        repo="app",
        number=14,
        title="Update token check",
        body="Fixes #5",
        diff=diff,
    )


def test_review_diff_empty_skips_llm(mocker: Any) -> None:
    fake_provider = mocker.MagicMock()
    client = LLMClient(fake_provider, provider_name="gemini", model_name="gemini-2.5-flash")

    output = review_diff(_make_pr(""), client)

    assert output.findings == []
    assert output.usages == []
    fake_provider.generate_structured.assert_not_called()


def test_review_diff_downgrades_verified_and_drops_empty_evidence() -> None:
    class FakeProvider:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type[RawReviewResponse],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[RawReviewResponse, str, int, int]:
            parsed = response_schema(
                findings=[
                    RawReviewFinding(
                        file="auth.py",
                        line_start=12,
                        line_end=12,
                        severity="high",
                        category="logic_error",
                        message="Missing null check before reading token.",
                        evidence="+    return check_expiry(token)",
                        label="verified",
                        suggestion="Check `if not token:` first.",
                    ),
                    RawReviewFinding(
                        file="auth.py",
                        line_start=15,
                        line_end=15,
                        severity="low",
                        category="style",
                        message="Ungrounded claim without evidence.",
                        evidence="   ",
                        label="suggestion",
                    ),
                    RawReviewFinding(
                        file="auth.py",
                        line_start=20,
                        line_end=18,
                        severity="low",
                        category="maintainability",
                        message="Consider extracting helper.",
                        evidence="+    audit_log(user)",
                        label="suggestion",
                    ),
                ]
            )
            return parsed, parsed.model_dump_json(), 100, 40

    client = LLMClient(FakeProvider(), provider_name="gemini", model_name="gemini-2.5-flash")
    diff = (
        "diff --git a/auth.py b/auth.py\n"
        "--- a/auth.py\n"
        "+++ b/auth.py\n"
        "@@ -10,2 +10,3 @@\n"
        "+    return check_expiry(token)\n"
    )

    output = review_diff(_make_pr(diff), client)

    assert len(output.findings) == 2
    assert output.findings[0].id == "F-001"
    # Diff-only LLM predictions must never stay labeled "verified".
    assert output.findings[0].label == "potential"
    assert output.findings[0].source_node == "code_review"

    assert output.findings[1].id == "F-002"
    assert output.findings[1].line_start == 20
    assert output.findings[1].line_end == 20
    assert output.findings[1].label == "suggestion"

    assert len(output.usages) == 1
    assert output.usages[0].total_tokens == 140


def test_review_diff_warns_when_chunk_limit_exceeded() -> None:
    calls = 0

    class FakeProvider:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type[RawReviewResponse],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[RawReviewResponse, str, int, int]:
            nonlocal calls
            calls += 1
            parsed = response_schema(findings=[])
            return parsed, parsed.model_dump_json(), 50, 10

    diff_parts = []
    for idx in range(4):
        diff_parts.append(
            f"diff --git a/mod_{idx}.py b/mod_{idx}.py\n"
            f"--- a/mod_{idx}.py\n"
            f"+++ b/mod_{idx}.py\n"
            f"@@ -1,1 +1,2 @@\n"
            f"+x_{idx} = {idx}\n"
        )

    client = LLMClient(FakeProvider(), provider_name="gemini", model_name="gemini-2.5-flash")
    output = review_diff(_make_pr("\n".join(diff_parts)), client, max_chunks=2)

    assert calls == 2
    assert len(output.usages) == 2
    assert any("first 2 chunks" in w for w in output.warnings)
