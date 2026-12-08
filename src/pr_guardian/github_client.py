"""GitHub REST API client for fetching pull requests, diffs, and linked issues."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import requests

from pr_guardian.models import ChangedFile, IssueData, PRData

# GitHub recognizes these keywords before #<issue_number> as closing references.
_ISSUE_REF_PATTERN = re.compile(
    r"\b(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s*:?\s*#(\d+)\b",
    re.IGNORECASE,
)


class GitHubClientError(Exception):
    """Base exception raised when a GitHub API request fails."""


class GitHubNotFoundError(GitHubClientError):
    """Raised when a requested pull request or issue does not exist (HTTP 404)."""


class GitHubRateLimitError(GitHubClientError):
    """Raised when the GitHub API rejects a request due to rate limiting."""

    def __init__(self, message: str, reset_at: str | None = None) -> None:
        super().__init__(message)
        self.reset_at = reset_at


def parse_pr_url(pr_url: str) -> tuple[str, str, int]:
    """Extract (owner, repo, pr_number) from a GitHub pull request URL."""
    parsed = urlparse(pr_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid GitHub pull request URL: {pr_url!r}")

    parts = [part for part in parsed.path.split("/") if part]
    # Standard GitHub PR paths look like /<owner>/<repo>/pull/<number>(/...).
    if len(parts) < 4 or parts[2] != "pull" or not parts[3].isdigit():
        raise ValueError(f"URL does not point to a GitHub pull request: {pr_url!r}")

    return parts[0], parts[1], int(parts[3])


def extract_linked_issue_numbers(text: str) -> list[int]:
    """Return unique issue numbers referenced with GitHub closing keywords."""
    if not text:
        return []

    seen: set[int] = set()
    ordered: list[int] = []
    for match in _ISSUE_REF_PATTERN.finditer(text):
        issue_number = int(match.group(1))
        if issue_number not in seen:
            seen.add(issue_number)
            ordered.append(issue_number)
    return ordered


class GitHubClient:
    """Thin REST client for reading PRs, diffs, changed files, and issues."""

    def __init__(
        self,
        token: str = "",
        base_url: str = "https://api.github.com",
        timeout: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()
        self._headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        accept: str | None = None,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> requests.Response:
        url = f"{self.base_url}{path}"
        headers = dict(self._headers)
        if accept:
            headers["Accept"] = accept

        request_kwargs: dict[str, Any] = {
            "method": method,
            "url": url,
            "headers": headers,
            "params": params,
            "timeout": self.timeout,
        }
        if json_body is not None:
            request_kwargs["json"] = json_body

        try:
            response = self._session.request(**request_kwargs)
        except requests.RequestException as exc:
            raise GitHubClientError(f"GitHub request failed for {url}: {exc}") from exc

        if response.status_code == 404:
            raise GitHubNotFoundError(f"GitHub resource not found: {url}")

        # GitHub signals rate limits via 429 or 403 with X-RateLimit-Remaining: 0.
        if response.status_code == 429 or (
            response.status_code == 403
            and response.headers.get("X-RateLimit-Remaining") == "0"
        ):
            reset_at = response.headers.get("X-RateLimit-Reset")
            raise GitHubRateLimitError(
                f"GitHub API rate limit exceeded when requesting {url}.",
                reset_at=reset_at,
            )

        if response.status_code >= 400:
            detail = response.text.strip()[:300]
            raise GitHubClientError(
                f"GitHub API returned {response.status_code} for {url}: {detail}"
            )

        return response

    def fetch_issue(self, owner: str, repo: str, issue_number: int) -> IssueData:
        """Fetch metadata and body for a single GitHub issue."""
        data = self._request("GET", f"/repos/{owner}/{repo}/issues/{issue_number}").json()
        raw_labels = data.get("labels", [])
        labels = [
            label["name"] if isinstance(label, dict) else str(label)
            for label in raw_labels
        ]
        return IssueData(
            number=data["number"],
            title=data.get("title") or "",
            body=data.get("body") or "",
            state=data.get("state") or "open",
            labels=labels,
            url=data.get("html_url") or "",
        )

    def fetch_pr_files(self, owner: str, repo: str, pr_number: int) -> list[ChangedFile]:
        """Fetch all changed files in a pull request, handling pagination."""
        changed_files: list[ChangedFile] = []
        page = 1
        per_page = 100

        while True:
            items = self._request(
                "GET",
                f"/repos/{owner}/{repo}/pulls/{pr_number}/files",
                params={"per_page": per_page, "page": page},
            ).json()

            for item in items:
                changed_files.append(
                    ChangedFile(
                        filename=item["filename"],
                        status=item.get("status") or "modified",
                        additions=item.get("additions", 0),
                        deletions=item.get("deletions", 0),
                        patch=item.get("patch") or "",
                    )
                )

            if len(items) < per_page:
                break
            page += 1

        return changed_files

    def fetch_pr(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        *,
        include_issues: bool = True,
    ) -> PRData:
        """Fetch pull request metadata, unified diff, changed files, and linked issues."""
        pr_json = self._request("GET", f"/repos/{owner}/{repo}/pulls/{pr_number}").json()
        diff_text = self._request(
            "GET",
            f"/repos/{owner}/{repo}/pulls/{pr_number}",
            accept="application/vnd.github.v3.diff",
        ).text
        changed_files = self.fetch_pr_files(owner, repo, pr_number)

        title = pr_json.get("title") or ""
        body = pr_json.get("body") or ""
        linked_numbers = extract_linked_issue_numbers(f"{title}\n{body}")

        linked_issues: list[IssueData] = []
        warnings: list[str] = []

        if include_issues:
            if not linked_numbers:
                warnings.append("No linked issue reference found in PR title or description.")
            for issue_num in linked_numbers:
                try:
                    linked_issues.append(self.fetch_issue(owner, repo, issue_num))
                except GitHubNotFoundError:
                    # Keep the PR analysis moving even if an issue link is stale or private.
                    warnings.append(f"Linked issue #{issue_num} was not found.")

        user_info = pr_json.get("user") or {}
        base_info = pr_json.get("base") or {}
        head_info = pr_json.get("head") or {}

        return PRData(
            owner=owner,
            repo=repo,
            number=pr_json["number"],
            title=title,
            body=body,
            author=user_info.get("login") or "",
            state=pr_json.get("state") or "open",
            base_branch=base_info.get("ref") or "",
            head_branch=head_info.get("ref") or "",
            head_sha=head_info.get("sha") or "",
            url=pr_json.get("html_url") or "",
            diff=diff_text,
            changed_files=changed_files,
            linked_issue_numbers=linked_numbers,
            linked_issues=linked_issues,
            warnings=warnings,
        )

    def fetch_pr_from_url(self, pr_url: str, *, include_issues: bool = True) -> PRData:
        """Parse a pull request URL and fetch its full PRData payload."""
        owner, repo, pr_number = parse_pr_url(pr_url)
        return self.fetch_pr(owner, repo, pr_number, include_issues=include_issues)

    def post_pr_comment(
        self,
        owner: str,
        repo: str,
        pr_number: int,
        body: str,
        *,
        max_length: int = 65000,
    ) -> dict[str, Any]:
        """Post a Markdown review comment to a GitHub pull request."""
        if not body or not body.strip():
            raise ValueError("Comment body cannot be empty.")

        payload_body = body
        if len(payload_body) > max_length:
            notice = "\n\n---\n_Report truncated to fit GitHub's comment size limit._"
            payload_body = payload_body[: max_length - len(notice)] + notice

        # GitHub treats PR comments as issue comments on the pull request number.
        response = self._request(
            "POST",
            f"/repos/{owner}/{repo}/issues/{pr_number}/comments",
            json_body={"body": payload_body},
        )
        return dict(response.json())
