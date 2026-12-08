"""Basic diff review analyzer built on chunked diffs and the single LLM wrapper."""

from __future__ import annotations

from pydantic import BaseModel, Field

from pr_guardian.diff_utils import chunk_diff
from pr_guardian.llm import LLMClient
from pr_guardian.models import (
    Finding,
    FindingLabel,
    FindingSeverity,
    LLMUsage,
    PRData,
)

_SYSTEM_PROMPT = """You are a senior Python code reviewer reviewing a pull request diff.
Focus on:
- Logic errors, edge cases, and subtle bugs
- Duplicated or unnecessary code
- Suspicious patterns or missing error handling

Rules:
1. Every finding MUST cite concrete `evidence` directly from the diff (exact code/lines).
2. Explain WHY the issue matters and provide a concrete `suggestion` alternative.
3. Use `label="potential"` for possible bugs/risks inferred from the diff, and
   `label="suggestion"` for code quality advice. Never use `label="verified"` from diff
   reading alone because you have not run tools or tests.
4. If the diff chunk has no real issues, return an empty findings list.
"""


class RawReviewFinding(BaseModel):
    """Schema requested directly from the LLM before deterministic normalization."""

    file: str = ""
    line_start: int = Field(default=1, ge=0)
    line_end: int = Field(default=1, ge=0)
    severity: FindingSeverity = "medium"
    category: str = "bug_risk"
    message: str
    evidence: str
    label: FindingLabel = "potential"
    suggestion: str = ""


class RawReviewResponse(BaseModel):
    """Structured LLM output for a single diff chunk."""

    findings: list[RawReviewFinding] = Field(default_factory=list)


class ReviewOutput(BaseModel):
    """Normalized diff review results including per-call LLM usage and warnings."""

    findings: list[Finding] = Field(default_factory=list)
    usages: list[LLMUsage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _build_chunk_prompt(
    pr: PRData,
    file_path: str,
    line_start: int,
    line_end: int,
    body: str,
) -> str:
    description = (pr.body or "").strip()[:1500] or "(none)"
    return (
        f"Pull Request #{pr.number}: {pr.title}\n"
        f"PR Description:\n{description}\n\n"
        f"Diff Chunk for `{file_path}` (approx. lines {line_start}-{line_end}):\n"
        f"```diff\n{body}\n```"
    )


def review_diff(
    pr: PRData,
    llm_client: LLMClient,
    *,
    max_chars_per_chunk: int = 8000,
    max_chunks: int = 20,
) -> ReviewOutput:
    """Review a PR diff in size-bounded chunks and return evidence-backed findings."""
    if not pr.diff or not pr.diff.strip():
        return ReviewOutput()

    chunks = chunk_diff(pr.diff, max_chars_per_chunk=max_chars_per_chunk)
    if not chunks:
        return ReviewOutput()

    warnings: list[str] = []
    if len(chunks) > max_chunks:
        warnings.append(
            f"Diff produced {len(chunks)} chunks; reviewed only the first {max_chunks} chunks."
        )
        chunks = chunks[:max_chunks]

    findings: list[Finding] = []
    usages: list[LLMUsage] = []
    seen_keys: set[tuple[str, int, int, str, str]] = set()

    for chunk in chunks:
        prompt = _build_chunk_prompt(
            pr=pr,
            file_path=chunk.file_path,
            line_start=chunk.line_start,
            line_end=chunk.line_end,
            body=chunk.content,
        )
        result = llm_client.call_structured(
            prompt=prompt,
            response_schema=RawReviewResponse,
            system_prompt=_SYSTEM_PROMPT,
        )
        usages.append(result.usage)

        for raw in result.parsed.findings:
            evidence = raw.evidence.strip()
            # Drop ungrounded claims so every reported finding carries concrete evidence.
            if not evidence:
                continue

            file_path = raw.file.strip() or chunk.file_path
            line_start = raw.line_start
            line_end = max(line_start, raw.line_end)

            # LLM diff inspection alone cannot verify a bug without tool/graph/test proof.
            label: FindingLabel = "potential" if raw.label == "verified" else raw.label

            dedup_key = (
                file_path,
                line_start,
                line_end,
                raw.category.strip(),
                raw.message.strip(),
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            findings.append(
                Finding(
                    id=f"F-{len(findings) + 1:03d}",
                    file=file_path,
                    line_start=line_start,
                    line_end=line_end,
                    severity=raw.severity,
                    category=raw.category.strip() or "general",
                    message=raw.message.strip(),
                    evidence=evidence,
                    label=label,
                    source_node="code_review",
                    suggestion=raw.suggestion.strip(),
                )
            )

    return ReviewOutput(findings=findings, usages=usages, warnings=warnings)
