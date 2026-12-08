"""Core Pydantic data models shared across PR Guardian."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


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
