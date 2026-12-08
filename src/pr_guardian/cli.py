"""Command-line entry point for running PR Guardian locally."""

from __future__ import annotations

import argparse
import logging
import sys

from pr_guardian.analysis.review import review_diff
from pr_guardian.config import load_settings
from pr_guardian.github_client import GitHubClient
from pr_guardian.llm import create_llm_client
from pr_guardian.report.render import render_markdown_report


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pr-guardian",
        description="Analyze GitHub pull requests with PR Guardian.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    review_parser = subparsers.add_parser(
        "review",
        help="Run a diff review on a GitHub pull request URL.",
    )
    review_parser.add_argument("pr_url", help="Full GitHub pull request URL.")
    review_parser.add_argument(
        "--post",
        action="store_true",
        help="Post the generated Markdown report as a PR comment on GitHub.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the PR Guardian CLI and return an exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "review":
        gh = GitHubClient(
            token=settings.github_token,
            base_url=settings.github_api_url,
            timeout=settings.request_timeout_seconds,
        )
        pr = gh.fetch_pr_from_url(args.pr_url)
        llm_client = create_llm_client(settings)
        review_output = review_diff(pr, llm_client)
        report = render_markdown_report(
            pr,
            review_output.findings,
            warnings=review_output.warnings,
            usages=review_output.usages,
        )
        print(report)

        if args.post:
            posted = gh.post_pr_comment(pr.owner, pr.repo, pr.number, report)
            comment_url = posted.get("html_url", "")
            print(f"Posted PR comment: {comment_url}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
