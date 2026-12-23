"""CLI entry point for ai-code-review (local git diff and GitHub PR review)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from ai_code_review.config import load_config
from ai_code_review.context import load_local_git_diff, parse_unified_diff
from ai_code_review.formatters import print_review_report
from ai_code_review.github import GitHubClient
from ai_code_review.pipeline import ReviewPipeline

app = typer.Typer(
    name="ai-review",
    help="Multi-agent AI code review for GitHub PRs (Semgrep + Tree-sitter + Ctags + NetworkX + LiteLLM).",
    no_args_is_help=True,
)
console = Console()


def _load_github_event_pr() -> tuple[str | None, int | None]:
    event_path = os.getenv("GITHUB_EVENT_PATH")
    if not event_path:
        return None, None
    p = Path(event_path)
    if not p.is_file():
        return None, None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        repo = (data.get("repository") or {}).get("full_name") or os.getenv("GITHUB_REPOSITORY")
        pr_num = (data.get("pull_request") or {}).get("number")
        return repo, int(pr_num) if pr_num is not None else None
    except Exception:
        return None, None


def _configure_logging(level: str) -> None:
    """Show this package's decision log without turning on third-party debug output."""
    logger = logging.getLogger("ai_code_review")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False


def _report_incomplete(reasons: list[str]) -> None:
    console.print("[red]Review incomplete:[/red]")
    for reason in reasons:
        console.print(f"  - {reason}", markup=False)


@app.command("review-local")
def review_local(
    repo: Annotated[Path, typer.Option("--repo", help="Path to git repository.")] = Path("."),
    base: Annotated[str | None, typer.Option("--base", help="Base git ref (e.g. main).")] = None,
    head: Annotated[str | None, typer.Option("--head", help="Head git ref (e.g. HEAD).")] = None,
    staged: Annotated[bool, typer.Option("--staged", help="Review staged changes.")] = False,
    diff_file: Annotated[
        Path | None,
        typer.Option("--diff-file", help="Read unified diff from a file instead of git."),
    ] = None,
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="YAML config file path.")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override default LiteLLM model.")
    ] = None,
    mock_llm: Annotated[
        bool, typer.Option("--mock-llm", help="Run with mock LLM responses (no API calls).")
    ] = False,
    no_semgrep: Annotated[bool, typer.Option("--no-semgrep", help="Disable Semgrep scan.")] = False,
    no_ctags: Annotated[bool, typer.Option("--no-ctags", help="Disable Universal Ctags.")] = False,
    output_json: Annotated[
        Path | None, typer.Option("--output-json", help="Write full ReviewResult JSON to path.")
    ] = None,
    output_markdown: Annotated[
        Path | None,
        typer.Option("--output-markdown", help="Write GitHub review body Markdown to path."),
    ] = None,
) -> None:
    """Run the full multi-agent AI code review pipeline against a local git diff."""
    cfg = load_config(config_path)
    _configure_logging(cfg.log_level)
    if model:
        cfg.models.default = model
    if mock_llm:
        cfg.litellm.mock_mode = True
    if no_semgrep:
        cfg.context.enable_semgrep = False
    if no_ctags:
        cfg.context.enable_ctags = False

    if diff_file is not None:
        pr_diff = parse_unified_diff(
            diff_file.read_text(encoding="utf-8"),
            title=f"Diff file: {diff_file.name}",
            ignored_patterns=cfg.ignored_file_patterns,
        )
    else:
        pr_diff = load_local_git_diff(
            repo.resolve(),
            base=base,
            head=head,
            staged=staged,
            ignored_patterns=cfg.ignored_file_patterns,
        )

    if not pr_diff.files:
        console.print("[yellow]No changed reviewable files found in diff.[/yellow]")
        raise typer.Exit(0)

    pipeline = ReviewPipeline(cfg)
    result = asyncio.run(pipeline.run(repo.resolve(), pr_diff))

    print_review_report(result, console=console)

    if output_json is not None:
        output_json.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"Saved JSON report to [cyan]{output_json}[/cyan]")
    if output_markdown is not None:
        output_markdown.write_text(result.review_payload.body, encoding="utf-8")
        console.print(f"Saved Markdown review to [cyan]{output_markdown}[/cyan]")
    if result.incomplete:
        _report_incomplete(result.incomplete_reasons)
        raise typer.Exit(1)


@app.command("review-pr")
def review_pr(
    repository: Annotated[
        str | None, typer.Option("--repo-slug", help="GitHub repository slug (owner/repo).")
    ] = None,
    pr_number: Annotated[
        int | None, typer.Option("--pr", help="GitHub Pull Request number.")
    ] = None,
    repo_root: Annotated[
        Path, typer.Option("--repo-root", help="Local checkout path for static/AST/graph context.")
    ] = Path("."),
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="YAML config file path.")
    ] = None,
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Override default LiteLLM model.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Skip posting review to GitHub API.")
    ] = False,
    mock_llm: Annotated[
        bool, typer.Option("--mock-llm", help="Run with mock LLM responses (no API calls).")
    ] = False,
    no_semgrep: Annotated[bool, typer.Option("--no-semgrep", help="Disable Semgrep scan.")] = False,
    no_ctags: Annotated[bool, typer.Option("--no-ctags", help="Disable Universal Ctags.")] = False,
    output_json: Annotated[
        Path | None, typer.Option("--output-json", help="Write full ReviewResult JSON to path.")
    ] = None,
    output_markdown: Annotated[
        Path | None,
        typer.Option("--output-markdown", help="Write GitHub review body Markdown to path."),
    ] = None,
) -> None:
    """Fetch a GitHub PR diff, run multi-agent review, and post inline comments + metrics."""
    cfg = load_config(config_path)
    _configure_logging(cfg.log_level)
    if model:
        cfg.models.default = model
    if dry_run:
        cfg.github.dry_run = True
    if mock_llm:
        cfg.litellm.mock_mode = True
    if no_semgrep:
        cfg.context.enable_semgrep = False
    if no_ctags:
        cfg.context.enable_ctags = False

    ev_repo, ev_pr = _load_github_event_pr()
    slug = repository or cfg.github.repository or ev_repo
    pr_num = pr_number or cfg.github.pr_number or ev_pr
    if not slug or not pr_num:
        console.print(
            "[red]Missing repository slug or PR number. Pass --repo-slug owner/repo --pr 123 "
            "or run inside a GitHub Actions pull_request workflow.[/red]"
        )
        raise typer.Exit(2)

    async def _execute() -> int:
        gh = GitHubClient(cfg.github)
        pr_diff = await gh.fetch_pr_diff(slug, pr_num, ignored_patterns=cfg.ignored_file_patterns)
        if not pr_diff.files:
            console.print("[yellow]PR has no reviewable changed files.[/yellow]")
            return 0

        pipeline = ReviewPipeline(cfg)
        result = await pipeline.run(repo_root.resolve(), pr_diff)

        post_start = time.perf_counter()
        post_result = await gh.post_review(
            slug,
            pr_num,
            result.review_payload,
            out_of_diff_count=len(result.out_of_diff_findings),
            incomplete=result.incomplete,
        )
        result.metrics.github_post_ms = round((time.perf_counter() - post_start) * 1000.0, 2)

        print_review_report(result, console=console)
        if post_result.posted:
            console.print(
                f"[green]Posted GitHub review[/green] "
                f"({post_result.inline_comments_count} new, "
                f"{post_result.updated_comments_count} updated inline comments): "
                f"{post_result.html_url}"
            )
            if post_result.removed_comments_count or post_result.hidden_reviews_count:
                console.print(
                    f"Removed {post_result.removed_comments_count} old inline comments, "
                    f"hid {post_result.hidden_reviews_count} old reviews."
                )
            if post_result.warning:
                console.print(post_result.warning, style="yellow", markup=False)
        else:
            console.print(f"[yellow]Review not posted:[/yellow] {post_result.error}")

        if output_json is not None:
            output_json.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        if output_markdown is not None:
            output_markdown.write_text(result.review_payload.body, encoding="utf-8")

        # Also write to GitHub Actions Step Summary if available
        if step_summary := os.getenv("GITHUB_STEP_SUMMARY"):
            with Path(step_summary).open("a", encoding="utf-8") as fh:
                fh.write("\n" + result.review_payload.body + "\n")

        if result.incomplete:
            _report_incomplete(result.incomplete_reasons)
            return 1
        return 0 if post_result.posted or cfg.github.dry_run else 1

    if code := asyncio.run(_execute()):
        raise typer.Exit(code)
