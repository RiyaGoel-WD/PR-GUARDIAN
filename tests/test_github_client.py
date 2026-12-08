"""Unit tests for the GitHub PR and issue fetcher."""

from __future__ import annotations

from typing import Any

import pytest

from pr_guardian.github_client import (
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
    extract_linked_issue_numbers,
    parse_pr_url,
)


def _make_response(
    mocker: Any,
    *,
    status_code: int = 200,
    json_data: Any = None,
    text: str = "",
    headers: dict[str, str] | None = None,
) -> Any:
    resp = mocker.MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.text = text
    resp.headers = headers or {}
    return resp


def test_parse_pr_url_valid_and_invalid() -> None:
    assert parse_pr_url("https://github.com/octocat/hello-world/pull/42") == (
        "octocat",
        "hello-world",
        42,
    )
    assert parse_pr_url("https://github.com/octocat/hello-world/pull/42/files") == (
        "octocat",
        "hello-world",
        42,
    )

    with pytest.raises(ValueError):
        parse_pr_url("https://github.com/octocat/hello-world/issues/42")

    with pytest.raises(ValueError):
        parse_pr_url("not-a-url")


def test_extract_linked_issue_numbers() -> None:
    text = "Fixes #12, also closes: #34 and resolved #12. Related to #99."
    assert extract_linked_issue_numbers(text) == [12, 34]
    assert extract_linked_issue_numbers("") == []


def test_fetch_pr_with_linked_issue(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.side_effect = [
        _make_response(
            mocker,
            json_data={
                "number": 7,
                "title": "Add token validation",
                "body": "Fixes #12",
                "state": "open",
                "html_url": "https://github.com/acme/app/pull/7",
                "user": {"login": "alice"},
                "base": {"ref": "main"},
                "head": {"ref": "feat/auth", "sha": "abc123"},
            },
        ),
        _make_response(mocker, text="diff --git a/auth.py b/auth.py\n+check()\n"),
        _make_response(
            mocker,
            json_data=[
                {
                    "filename": "auth.py",
                    "status": "modified",
                    "additions": 1,
                    "deletions": 0,
                    "patch": "@@ -1 +1 @@\n+check()",
                }
            ],
        ),
        _make_response(
            mocker,
            json_data={
                "number": 12,
                "title": "Validate reset token",
                "body": "Must reject expired tokens.",
                "state": "open",
                "labels": [{"name": "bug"}],
                "html_url": "https://github.com/acme/app/issues/12",
            },
        ),
    ]

    client = GitHubClient(token="ghp_test", session=session)
    pr = client.fetch_pr_from_url("https://github.com/acme/app/pull/7")

    assert pr.owner == "acme"
    assert pr.repo == "app"
    assert pr.number == 7
    assert pr.author == "alice"
    assert pr.linked_issue_numbers == [12]
    assert len(pr.linked_issues) == 1
    assert pr.linked_issues[0].title == "Validate reset token"
    assert pr.linked_issues[0].labels == ["bug"]
    assert pr.changed_files[0].filename == "auth.py"
    assert pr.warnings == []


def test_fetch_pr_without_issue_link_adds_warning(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.side_effect = [
        _make_response(
            mocker,
            json_data={
                "number": 8,
                "title": "Refactor helper",
                "body": "Cleanup only",
                "state": "open",
                "html_url": "https://github.com/acme/app/pull/8",
            },
        ),
        _make_response(mocker, text="diff --git a/a.py b/a.py\n"),
        _make_response(mocker, json_data=[]),
    ]

    client = GitHubClient(session=session)
    pr = client.fetch_pr("acme", "app", 8)

    assert pr.linked_issues == []
    assert any("No linked issue" in warning for warning in pr.warnings)


def test_fetch_pr_stale_linked_issue_adds_warning(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.side_effect = [
        _make_response(
            mocker,
            json_data={
                "number": 9,
                "title": "Fix crash",
                "body": "Closes #999",
                "state": "open",
            },
        ),
        _make_response(mocker, text="diff"),
        _make_response(mocker, json_data=[]),
        _make_response(mocker, status_code=404, text="Not Found"),
    ]

    client = GitHubClient(session=session)
    pr = client.fetch_pr("acme", "app", 9)

    assert pr.linked_issues == []
    assert any("#999" in warning for warning in pr.warnings)


def test_fetch_pr_rate_limit_raises(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.return_value = _make_response(
        mocker,
        status_code=403,
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
    )

    client = GitHubClient(session=session)
    with pytest.raises(GitHubRateLimitError) as exc_info:
        client.fetch_pr("acme", "app", 1)

    assert exc_info.value.reset_at == "1700000000"


def test_fetch_pr_not_found_raises(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.return_value = _make_response(mocker, status_code=404)

    client = GitHubClient(session=session)
    with pytest.raises(GitHubNotFoundError):
        client.fetch_pr("acme", "app", 404)


def test_post_pr_comment_and_truncation(mocker: Any) -> None:
    session = mocker.MagicMock()
    session.request.return_value = _make_response(
        mocker,
        status_code=201,
        json_data={"id": 101, "html_url": "https://github.com/acme/app/pull/7#issuecomment-101"},
    )

    client = GitHubClient(token="ghp_test", session=session)
    result = client.post_pr_comment("acme", "app", 7, "Looks great!")

    assert result["id"] == 101
    call_kwargs = session.request.call_args.kwargs
    assert call_kwargs["method"] == "POST"
    assert call_kwargs["url"] == "https://api.github.com/repos/acme/app/issues/7/comments"
    assert call_kwargs["json"] == {"body": "Looks great!"}

    # Oversized body should be truncated cleanly within max_length.
    huge_body = "x" * 200
    client.post_pr_comment("acme", "app", 7, huge_body, max_length=120)
    sent_body = session.request.call_args.kwargs["json"]["body"]
    assert len(sent_body) <= 120
    assert "truncated" in sent_body


def test_post_pr_comment_empty_raises(mocker: Any) -> None:
    client = GitHubClient(session=mocker.MagicMock())
    with pytest.raises(ValueError):
        client.post_pr_comment("acme", "app", 7, "   ")
