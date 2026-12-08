"""Unit tests for the Markdown report renderer."""

from __future__ import annotations

from pr_guardian.models import ChangedFile, Finding, LLMUsage, PRData
from pr_guardian.report.render import render_markdown_report


def _sample_pr() -> PRData:
    return PRData(
        owner="acme",
        repo="app",
        number=42,
        title="Fix reset token validation",
        author="riya",
        base_branch="main",
        head_branch="fix/token",
        changed_files=[ChangedFile(filename="auth.py", status="modified")],
        warnings=["No linked issue reference found in PR title or description."],
    )


def test_render_markdown_report_with_findings_and_telemetry() -> None:
    findings = [
        Finding(
            id="F-001",
            file="auth.py",
            line_start=12,
            line_end=15,
            severity="high",
            category="logic_error",
            message="Expired tokens are accepted when timestamp is None.",
            evidence="+    return token.expires_at is None or token.expires_at > now()",
            label="potential",
            suggestion="Reject tokens with missing expiry.",
        ),
        Finding(
            id="F-002",
            file="auth.py",
            line_start=30,
            line_end=30,
            severity="low",
            category="maintainability",
            message="Use a constant for timeout seconds.",
            evidence="+    timeout = 300",
            label="suggestion",
        ),
    ]
    usages = [
        LLMUsage(
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            latency_ms=250.5,
            estimated_cost_usd=0.000045,
        )
    ]

    md = render_markdown_report(
        _sample_pr(),
        findings,
        warnings=["No linked issue reference found in PR title or description.", "Diff truncated."],
        usages=usages,
    )

    assert "# PR Guardian Report: #42 Fix reset token validation" in md
    assert "**Repo:** `acme/app` | **Author:** `@riya`" in md
    assert "**Total findings:** 2 (Verified: 0, Potential risk: 1, Suggestion: 1)" in md
    # Duplicate warning from PRData and extra warnings should appear only once.
    assert md.count("No linked issue reference found") == 1
    assert "### [Potential risk] F-001: `auth.py:L12-L15` (high · logic_error)" in md
    assert "### [Suggestion] F-002: `auth.py:L30` (low · maintainability)" in md
    assert "**Suggested fix:** Reject tokens with missing expiry." in md
    assert "150 tokens, 250.5 ms" in md


def test_render_markdown_report_empty_findings() -> None:
    md = render_markdown_report(_sample_pr(), [])

    assert "**Total findings:** 0" in md
    assert "_No code review issues detected in the analyzed diff._" in md
