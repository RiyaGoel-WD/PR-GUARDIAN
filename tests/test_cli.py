"""Unit tests for the CLI entry point."""

from __future__ import annotations

from typing import Any

from pr_guardian import cli
from pr_guardian.analysis.review import RawReviewResponse
from pr_guardian.llm import LLMClient
from pr_guardian.models import PRData


def test_cli_review_prints_report_and_posts_when_requested(
    mocker: Any,
    capsys: Any,
) -> None:
    fake_pr = PRData(
        owner="acme",
        repo="app",
        number=7,
        title="Add input check",
        diff="diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n+x = 1\n",
    )

    fake_gh = mocker.MagicMock()
    fake_gh.fetch_pr_from_url.return_value = fake_pr
    fake_gh.post_pr_comment.return_value = {
        "html_url": "https://github.com/acme/app/pull/7#issuecomment-1"
    }
    mocker.patch.object(cli, "GitHubClient", return_value=fake_gh)

    class FakeProvider:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type[RawReviewResponse],
            *,
            system_prompt: str | None = None,
            temperature: float = 0.0,
        ) -> tuple[RawReviewResponse, str, int, int]:
            parsed = response_schema(findings=[])
            return parsed, parsed.model_dump_json(), 10, 5

    fake_llm = LLMClient(FakeProvider(), provider_name="gemini", model_name="gemini-2.5-flash")
    mocker.patch.object(cli, "create_llm_client", return_value=fake_llm)

    exit_code = cli.main(["review", "https://github.com/acme/app/pull/7", "--post"])

    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "# PR Guardian Report: #7 Add input check" in captured
    assert "Posted PR comment: https://github.com/acme/app/pull/7#issuecomment-1" in captured
    fake_gh.post_pr_comment.assert_called_once()
