"""Markdown report renderer for PR Guardian findings."""

from __future__ import annotations

from collections import Counter

from pr_guardian.models import Finding, LLMUsage, PRData

_LABEL_DISPLAY: dict[str, str] = {
    "verified": "Verified",
    "potential": "Potential risk",
    "suggestion": "Suggestion",
}


def _format_line_range(line_start: int, line_end: int) -> str:
    if line_start == line_end:
        return f"L{line_start}"
    return f"L{line_start}-L{line_end}"


def render_markdown_report(
    pr: PRData,
    findings: list[Finding],
    *,
    warnings: list[str] | None = None,
    usages: list[LLMUsage] | None = None,
) -> str:
    """Render a pull request review into a readable Markdown report."""
    lines: list[str] = [f"# PR Guardian Report: #{pr.number} {pr.title}"]

    meta_parts = [f"**Repo:** `{pr.owner}/{pr.repo}`"]
    if pr.author:
        meta_parts.append(f"**Author:** `@{pr.author}`")
    if pr.head_branch and pr.base_branch:
        meta_parts.append(f"**Branch:** `{pr.head_branch}` -> `{pr.base_branch}`")
    meta_parts.append(f"**Changed files:** {len(pr.changed_files)}")
    lines.append(" | ".join(meta_parts))
    lines.append("")

    label_counts = Counter(finding.label for finding in findings)
    lines.append("## Summary")
    lines.append(
        f"- **Total findings:** {len(findings)} "
        f"({_LABEL_DISPLAY['verified']}: {label_counts['verified']}, "
        f"{_LABEL_DISPLAY['potential']}: {label_counts['potential']}, "
        f"{_LABEL_DISPLAY['suggestion']}: {label_counts['suggestion']})"
    )
    lines.append("")

    all_warnings: list[str] = []
    for warning in [*(pr.warnings or []), *(warnings or [])]:
        if warning and warning not in all_warnings:
            all_warnings.append(warning)

    if all_warnings:
        lines.append("## Warnings")
        for warning in all_warnings:
            lines.append(f"- {warning}")
        lines.append("")

    lines.append("## Code Review")
    if not findings:
        lines.append("_No code review issues detected in the analyzed diff._")
    else:
        for finding in findings:
            label_text = _LABEL_DISPLAY.get(finding.label, finding.label)
            line_range = _format_line_range(finding.line_start, finding.line_end)
            lines.append(
                f"### [{label_text}] {finding.id}: "
                f"`{finding.file}:{line_range}` ({finding.severity} · {finding.category})"
            )
            lines.append(finding.message)
            lines.append("")
            lines.append("**Evidence:**")
            lines.append("```text")
            lines.append(finding.evidence)
            lines.append("```")
            if finding.suggestion:
                lines.append(f"**Suggested fix:** {finding.suggestion}")
            lines.append("")

    if usages:
        total_tokens = sum(u.total_tokens for u in usages)
        total_latency = sum(u.latency_ms for u in usages)
        total_cost = sum(u.estimated_cost_usd for u in usages)
        lines.append("---")
        lines.append(
            f"_Analysis telemetry: {len(usages)} LLM call(s), "
            f"{total_tokens} tokens, {total_latency:.1f} ms, ~${total_cost:.6f}_"
        )

    return "\n".join(lines).rstrip() + "\n"
