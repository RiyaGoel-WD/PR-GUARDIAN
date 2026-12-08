"""Core Pydantic data models shared across PR Guardian."""

from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field, model_validator

T = TypeVar("T", bound=BaseModel)

FindingLabel = Literal["verified", "potential", "suggestion"]
FindingSeverity = Literal["critical", "high", "medium", "low", "info"]


class ChangedFile(BaseModel):
    """Metadata and patch for a single file modified in a pull request."""

    filename: str
    status: str
    additions: int = 0
    deletions: int = 0
    patch: str = ""


class IssueData(BaseModel):
    """GitHub issue details linked to a pull request."""

    number: int
    title: str
    body: str = ""
    state: str = "open"
    labels: list[str] = Field(default_factory=list)
    url: str = ""


class PRData(BaseModel):
    """Normalized pull request payload fetched from GitHub."""

    owner: str
    repo: str
    number: int
    title: str
    body: str = ""
    author: str = ""
    state: str = "open"
    base_branch: str = ""
    head_branch: str = ""
    head_sha: str = ""
    url: str = ""
    diff: str = ""
    changed_files: list[ChangedFile] = Field(default_factory=list)
    linked_issue_numbers: list[int] = Field(default_factory=list)
    linked_issues: list[IssueData] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LLMUsage(BaseModel):
    """Token, latency, and cost metrics captured for one LLM call."""

    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class LLMResult(BaseModel, Generic[T]):
    """Structured LLM response paired with usage metrics."""

    parsed: T
    raw_text: str
    usage: LLMUsage


class Finding(BaseModel):
    """Single review or analysis finding backed by concrete evidence."""

    id: str
    file: str
    line_start: int = Field(ge=0)
    line_end: int = Field(ge=0)
    severity: FindingSeverity
    category: str
    message: str
    evidence: str
    label: FindingLabel
    source_node: str = "code_review"
    suggestion: str = ""

    @model_validator(mode="after")
    def _ensure_valid_line_range(self) -> Finding:
        if self.line_end < self.line_start:
            self.line_end = self.line_start
        return self


class DiffHunk(BaseModel):
    """One parsed hunk from a unified git diff."""

    file_path: str
    old_start: int = Field(ge=0)
    old_count: int = Field(ge=0)
    new_start: int = Field(ge=0)
    new_count: int = Field(ge=0)
    header: str
    content: str
    added_lines: list[tuple[int, str]] = Field(default_factory=list)
    removed_lines: list[tuple[int, str]] = Field(default_factory=list)


class DiffChunk(BaseModel):
    """Sized diff slice ready to pass to an LLM within a character budget."""

    chunk_index: int = Field(ge=0)
    file_path: str
    line_start: int = Field(ge=0)
    line_end: int = Field(ge=0)
    content: str
    char_count: int = Field(ge=0)
