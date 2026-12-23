"""GitHub REST API client and inline review payload builder."""

from __future__ import annotations

import httpx

from ai_code_review.config import GitHubConfig
from ai_code_review.context.diff_parser import parse_file_patch, should_ignore_file
from ai_code_review.github.sync import finding_marker, has_marker, is_own, plan_comment_sync
from ai_code_review.models.diff import ChangedFile, DiffSide, PullRequestDiff
from ai_code_review.models.findings import ReviewFinding
from ai_code_review.models.github import (
    InlineCommentPayload,
    PostedReviewResult,
    ReviewPayload,
)
from ai_code_review.models.metrics import ReviewMetrics

SEVERITY_BADGE = {
    "critical": "CRITICAL",
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
    "info": "INFO",
}

SUMMARY_MARKER = "<!-- ai-code-review-summary -->"
FOLLOW_UP_BODY = "New findings since the last run. The summary above is updated."

MINIMIZE_MUTATION = """
mutation($id: ID!) {
  minimizeComment(input: {subjectId: $id, classifier: OUTDATED}) { clientMutationId }
}
"""


def format_inline_comment_body(finding: ReviewFinding) -> str:
    """Format a finding as a crisp GitHub inline comment with optional suggestion block."""
    badge = SEVERITY_BADGE.get(finding.severity.value, finding.severity.value.upper())
    agents = ", ".join(a.value.replace("_agent", "") for a in finding.detected_by_agents)
    header = f"**[{badge}] [{finding.category.value.upper()}] {finding.title}**"
    lines = [header, "", finding.comment]

    if finding.evidence:
        lines.extend(["", f"**Evidence:** {finding.evidence}"])

    if finding.semgrep_rule_ids:
        rules = ", ".join(f"`{r}`" for r in finding.semgrep_rule_ids)
        lines.extend(["", f"**Semgrep:** {rules}"])

    if finding.suggested_fix:
        lines.extend(["", f"**Suggested fix:** {finding.suggested_fix.description}"])
        if finding.suggested_fix.replacement_code is not None:
            # Strip stray triple backticks if an LLM accidentally included them
            code = finding.suggested_fix.replacement_code.replace("```suggestion", "").replace(
                "```", ""
            )
            lines.extend(["```suggestion", code.rstrip("\n"), "```"])

    lines.extend(
        [
            "",
            f"<sub>Agents: `{agents}` | Confidence: `{finding.confidence:.0%}` | "
            f"Line: `{finding.path}:{finding.line}`</sub>",
        ]
    )
    return "\n".join(lines)


def _resolve_inline_range(
    finding: ReviewFinding,
    changed_file: ChangedFile | None,
) -> tuple[int, DiffSide, int | None, DiffSide | None] | None:
    """Validate that a finding maps cleanly onto a GitHub diff hunk line/range."""
    if changed_file is None or changed_file.is_binary:
        return None
    if not changed_file.has_valid_inline_line(finding.line, finding.side):
        return None

    # Check optional multi-line range (GitHub requires start_line < line inside same side)
    start_line: int | None = None
    end_line = finding.line
    if (
        finding.suggested_fix
        and finding.suggested_fix.start_line
        and finding.suggested_fix.end_line
    ):
        s = finding.suggested_fix.start_line
        e = finding.suggested_fix.end_line
        if s < e and all(changed_file.has_valid_inline_line(ln, finding.side) for ln in (s, e)):
            start_line = s
            end_line = e
    elif (
        finding.end_line
        and finding.end_line > finding.line
        and changed_file.has_valid_inline_line(finding.end_line, finding.side)
    ):
        start_line = finding.line
        end_line = finding.end_line

    if start_line is not None:
        return end_line, finding.side, start_line, finding.side
    return finding.line, finding.side, None, None


def format_metrics_markdown(metrics: ReviewMetrics) -> str:
    """Render agent metrics, tokens, cost, latency, context stats, and findings funnel."""
    ctx = metrics.context
    f = metrics.funnel
    lines = [
        "### Metrics Dashboard",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total tokens | `{metrics.total_tokens:,}` (prompt `{metrics.total_prompt_tokens:,}` / completion `{metrics.total_completion_tokens:,}` / cached `{metrics.total_cached_tokens:,}`) |",
        f"| Total estimated cost | `${metrics.total_cost_usd:.6f}` |",
        f"| Total wall time | `{metrics.total_wall_ms / 1000:.2f}s` (parallel speedup: `{metrics.parallel_speedup_ratio:.2f}x`) |",
        f"| LLM calls / retries / errors | `{metrics.total_calls}` / `{metrics.total_retries}` / `{metrics.total_errors}` |",
        f"| Findings funnel | raw `{f.raw_findings}` -> dedup `{f.after_deterministic_dedup}` -> filtered `{f.after_filter_agent}` (inline `{f.inline_comments_posted}`, summary `{f.out_of_diff_findings}`) |",
        f"| Multi-agent consensus | `{f.multi_agent_consensus_findings}` |",
        "",
        "#### Per-Agent Breakdown",
        "",
        "| Agent | Model | Status | Latency | Tokens (P/C/Total) | Cost (USD) | Findings | Retries |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a in metrics.agents:
        lines.append(
            f"| `{a.agent_name}` | `{a.model}` | {a.status} | `{a.latency_ms:.0f}ms` | "
            f"`{a.prompt_tokens:,}/{a.completion_tokens:,}/{a.total_tokens:,}` | "
            f"`${a.cost_usd:.6f}` | `{a.findings_produced}` | `{a.retries}` |"
        )

    lines.extend(
        [
            "",
            "#### Context Pipeline",
            "",
            f"- **Diff:** `{ctx.files_changed}` files, `{ctx.hunks_count}` hunks (`+{ctx.lines_added}/-{ctx.lines_deleted}`)",
            f"- **Semgrep:** `{'ok' if ctx.semgrep_available else 'unavailable'}` (`{ctx.semgrep_findings}` hits, `{ctx.semgrep_latency_ms:.0f}ms`)",
            f"- **Tree-sitter:** `{ctx.tree_sitter_files_parsed}` files (`{ctx.tree_sitter_changed_files}` changed + `{ctx.tree_sitter_neighbor_files}` neighbors), `{ctx.tree_sitter_symbols}` symbols (`{ctx.tree_sitter_latency_ms:.0f}ms`)",
            f"- **Universal Ctags:** `{'ok' if ctx.ctags_available else 'unavailable'}` (`{ctx.ctags_entries}` entries, `{ctx.ctags_latency_ms:.0f}ms`)",
            f"- **NetworkX graph:** `{ctx.graph_nodes}` nodes, `{ctx.graph_edges}` edges, `{ctx.graph_cycles}` cycles, `{ctx.impacted_callers}` impacted callers (`{ctx.graph_latency_ms:.0f}ms`, context speedup `{ctx.context_speedup_ratio:.2f}x`)",
        ]
    )
    if ctx.warnings:
        lines.append("")
        lines.append("<details><summary>Context warnings</summary>")
        lines.append("")
        for w in ctx.warnings:
            lines.append(f"- {w}")
        lines.append("</details>")
    agent_errors = [a for a in metrics.agents if a.error]
    if agent_errors:
        lines.append("")
        lines.append("<details><summary>Agent errors</summary>")
        lines.append("")
        for a in agent_errors:
            lines.append(f"- `{a.agent_name}` (`{a.model}`): {a.error}")
        lines.append("</details>")
    return "\n".join(lines)


def build_review_payload(
    pr_diff: PullRequestDiff,
    findings: list[ReviewFinding],
    metrics: ReviewMetrics,
    summary_text: str,
    config: GitHubConfig,
    incomplete_reasons: list[str] | None = None,
) -> tuple[ReviewPayload, list[ReviewFinding], list[ReviewFinding]]:
    """Build a GitHub ReviewPayload splitting valid inline findings vs out-of-diff findings."""
    inline_comments: list[InlineCommentPayload] = []
    inline_findings: list[ReviewFinding] = []
    out_of_diff: list[ReviewFinding] = []

    for finding in findings:
        cf = pr_diff.get_file(finding.path)
        resolved = _resolve_inline_range(finding, cf)
        if resolved is None:
            finding.is_inline_valid = False
            out_of_diff.append(finding)
            continue

        line, side, start_line, start_side = resolved
        finding.is_inline_valid = True
        inline_findings.append(finding)
        inline_comments.append(
            InlineCommentPayload(
                path=finding.path,
                line=line,
                side=side,
                start_line=start_line,
                start_side=start_side,
                body=f"{format_inline_comment_body(finding)}\n{finding_marker(finding)}",
            )
        )

    metrics.funnel.inline_comments_posted = len(inline_comments)
    metrics.funnel.out_of_diff_findings = len(out_of_diff)

    body_parts = [
        SUMMARY_MARKER,
        "## AI Code Review",
        "",
    ]
    if incomplete_reasons:
        body_parts.append("> [!WARNING]")
        body_parts.append("> **This review is incomplete.** Do not treat it as a clean result.")
        body_parts.extend(f"> - {reason}" for reason in incomplete_reasons)
        body_parts.append("")
    body_parts += [
        summary_text.strip() or "Automated multi-agent review complete.",
    ]

    if not findings and not incomplete_reasons:
        body_parts.extend(["", "No actionable issues survived deduplication and filtering."])

    if out_of_diff and config.include_out_of_diff_in_summary:
        body_parts.extend(["", "### Additional Findings (Outside Diff Hunks)", ""])
        for f in out_of_diff:
            body_parts.append(
                f"- **[{f.severity.value.upper()}] `{f.path}:{f.line}` — {f.title}**  \n"
                f"  {f.comment}"
            )
            if f.suggested_fix and f.suggested_fix.description:
                body_parts.append(f"  *Suggested fix:* {f.suggested_fix.description}")

    body_parts.extend(["", format_metrics_markdown(metrics)])

    payload = ReviewPayload(
        commit_id=pr_diff.head_sha,
        # An incomplete review must never approve a pull request
        event="COMMENT"
        if incomplete_reasons and config.review_event == "APPROVE"
        else config.review_event,
        body="\n".join(body_parts),
        comments=inline_comments,
    )
    return payload, inline_findings, out_of_diff


class GitHubClient:
    """Async GitHub REST API client for reading PR diffs and posting inline reviews."""

    def __init__(
        self, config: GitHubConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.config = config
        self.transport = transport
        if not config.token and not config.dry_run:
            raise ValueError("GITHUB_TOKEN is required to call the GitHub API.")

    @property
    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.config.token:
            headers["Authorization"] = f"Bearer {self.config.token}"
        return headers

    async def fetch_pr_diff(
        self,
        repository: str,
        pr_number: int,
        ignored_patterns: list[str] | None = None,
    ) -> PullRequestDiff:
        """Fetch PR metadata and changed files/patches from GitHub."""
        base_url = f"{self.config.api_url.rstrip('/')}/repos/{repository}/pulls/{pr_number}"
        async with httpx.AsyncClient(
            headers=self._headers,
            timeout=self.config.request_timeout_seconds,
        ) as client:
            pr_resp = await client.get(base_url)
            pr_resp.raise_for_status()
            pr_data = pr_resp.json()

            changed_files: list[ChangedFile] = []
            page = 1
            while True:
                files_resp = await client.get(
                    f"{base_url}/files",
                    params={"per_page": 100, "page": page},
                )
                files_resp.raise_for_status()
                batch = files_resp.json()
                if not batch:
                    break
                for item in batch:
                    filename = str(item["filename"])
                    if should_ignore_file(filename, ignored_patterns):
                        continue
                    status = str(item.get("status", "modified"))
                    if status not in (
                        "added",
                        "modified",
                        "removed",
                        "renamed",
                        "copied",
                        "unchanged",
                    ):
                        status = "modified"
                    patch = item.get("patch")
                    if patch:
                        cf = parse_file_patch(filename, patch, status=status)  # type: ignore[arg-type]
                        cf.previous_path = item.get("previous_filename")
                    else:
                        cf = ChangedFile(
                            path=filename,
                            previous_path=item.get("previous_filename"),
                            status=status,  # type: ignore[arg-type]
                            additions=item.get("additions", 0),
                            deletions=item.get("deletions", 0),
                            is_binary=item.get("changes", 0) == 0 and not item.get("patch"),
                        )
                    changed_files.append(cf)
                if len(batch) < 100:
                    break
                page += 1

        return PullRequestDiff(
            title=pr_data.get("title") or f"PR #{pr_number}",
            description=pr_data.get("body") or "",
            base_ref=(pr_data.get("base") or {}).get("ref", ""),
            head_ref=(pr_data.get("head") or {}).get("ref", ""),
            base_sha=(pr_data.get("base") or {}).get("sha"),
            head_sha=(pr_data.get("head") or {}).get("sha"),
            repository=repository,
            pr_number=pr_number,
            files=changed_files,
        )

    async def post_review(
        self,
        repository: str,
        pr_number: int,
        payload: ReviewPayload,
        out_of_diff_count: int = 0,
        incomplete: bool = False,
    ) -> PostedReviewResult:
        """Submit a GitHub PR review containing inline comments and metrics summary."""
        if self.config.dry_run:
            return PostedReviewResult(
                posted=False,
                inline_comments_count=len(payload.comments),
                summary_only_findings_count=out_of_diff_count,
                error="dry_run enabled; skipped HTTP POST",
            )

        repo_url = f"{self.config.api_url.rstrip('/')}/repos/{repository}"
        reviews_url = f"{repo_url}/pulls/{pr_number}/reviews"
        try:
            async with httpx.AsyncClient(
                headers=self._headers,
                timeout=self.config.request_timeout_seconds,
                transport=self.transport,
            ) as client:
                existing_summary = None
                new_comments = list(payload.comments)
                updated = 0
                old_reviews: list[dict] = []
                old_comments: list[dict] = []
                replace = self.config.rerun_mode == "replace"

                if self.config.update_existing_summary and replace:
                    login = await self._bot_login(client)
                    reviews = await self._list_all(client, reviews_url)
                    comments = await self._list_all(client, f"{repo_url}/pulls/{pr_number}/comments")
                    own = [c for c in comments if is_own(c, login) and has_marker(c)]
                    if incomplete:
                        # Keep everything: a partial run must not erase earlier findings
                        new_comments, _ = plan_comment_sync(payload.comments, own)
                    else:
                        replied = {c.get("in_reply_to_id") for c in comments}
                        kept = [c for c in own if c["id"] in replied]
                        old_comments = [
                            c for c in own if c["id"] not in replied and not c.get("in_reply_to_id")
                        ]
                        # Do not repeat a finding that stays because it is being discussed
                        new_comments, _ = plan_comment_sync(payload.comments, kept)
                        old_reviews = [
                            r
                            for r in reviews
                            if is_own(r, login)
                            and (
                                SUMMARY_MARKER in (r.get("body") or "")
                                or r.get("body") == FOLLOW_UP_BODY
                            )
                        ]

                elif self.config.update_existing_summary:
                    login = await self._bot_login(client)
                    reviews = await self._list_all(client, reviews_url)
                    existing_summary = next(
                        (
                            r
                            for r in reversed(reviews)
                            if is_own(r, login) and SUMMARY_MARKER in (r.get("body") or "")
                        ),
                        None,
                    )
                    comments = await self._list_all(client, f"{repo_url}/pulls/{pr_number}/comments")
                    new_comments, updates = plan_comment_sync(
                        payload.comments, [c for c in comments if is_own(c, login)]
                    )
                    for comment_id, body in updates:
                        resp = await client.patch(
                            f"{repo_url}/pulls/comments/{comment_id}", json={"body": body}
                        )
                        resp.raise_for_status()
                        updated += 1

                review = payload.model_copy(update={"comments": new_comments})
                data: dict = {}
                if existing_summary is not None:
                    resp = await client.put(
                        f"{reviews_url}/{existing_summary['id']}", json={"body": payload.body}
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    review.body = FOLLOW_UP_BODY

                # A follow-up review is only needed for new comments or a non-comment verdict
                if existing_summary is None or new_comments or payload.event != "COMMENT":
                    resp = await client.post(reviews_url, json=review.model_dump(exclude_none=True))
                    resp.raise_for_status()
                    data = data or resp.json()

                # Remove the old review only after the new one is safely posted
                removed, hidden, warning = await self._remove_previous(
                    client, repo_url, old_comments, old_reviews
                )
        except httpx.HTTPStatusError as exc:
            error = f"GitHub API {exc.response.status_code}: {exc.response.text[:500]}"
        except httpx.HTTPError as exc:
            error = f"GitHub request failed: {exc}"
        else:
            return PostedReviewResult(
                posted=True,
                review_id=data.get("id"),
                html_url=data.get("html_url"),
                inline_comments_count=len(new_comments),
                updated_comments_count=updated,
                removed_comments_count=removed,
                hidden_reviews_count=hidden,
                warning=warning,
                summary_only_findings_count=out_of_diff_count,
            )
        return PostedReviewResult(
            posted=False,
            inline_comments_count=0,
            summary_only_findings_count=out_of_diff_count,
            error=error,
        )

    @property
    def _graphql_url(self) -> str:
        # GitHub Enterprise serves REST at /api/v3 and GraphQL at /api/graphql
        return f"{self.config.api_url.rstrip('/').removesuffix('/v3')}/graphql"

    async def _remove_previous(
        self,
        client: httpx.AsyncClient,
        repo_url: str,
        comments: list[dict],
        reviews: list[dict],
    ) -> tuple[int, int, str | None]:
        """Delete old inline comments and hide old summaries (reviews cannot be deleted).

        Failures are reported, not raised: the new review is already posted.
        """
        removed = hidden = 0
        errors: list[str] = []
        for comment in comments:
            try:
                resp = await client.delete(f"{repo_url}/pulls/comments/{comment['id']}")
                if resp.status_code != 404:
                    resp.raise_for_status()
                removed += 1
            except httpx.HTTPError as exc:
                errors.append(f"delete comment {comment['id']}: {exc}")
        for review in reviews:
            try:
                resp = await client.post(
                    self._graphql_url,
                    json={"query": MINIMIZE_MUTATION, "variables": {"id": review["node_id"]}},
                )
                resp.raise_for_status()
                if problems := resp.json().get("errors"):
                    errors.append(f"hide review {review['id']}: {problems[0].get('message')}")
                else:
                    hidden += 1
            except httpx.HTTPError as exc:
                errors.append(f"hide review {review['id']}: {exc}")
        warning = None
        if errors:
            warning = f"{len(errors)} old item(s) could not be removed. First: {errors[0][:300]}"
        return removed, hidden, warning

    async def _bot_login(self, client: httpx.AsyncClient) -> str:
        """Login that owns this token's reviews (the Actions token cannot call /user)."""
        if self.config.bot_login:
            return self.config.bot_login
        resp = await client.get(f"{self.config.api_url.rstrip('/')}/user")
        if resp.status_code == 200:
            return resp.json()["login"]
        return "github-actions[bot]"

    async def _list_all(self, client: httpx.AsyncClient, url: str) -> list[dict]:
        items: list[dict] = []
        page = 1
        while True:
            resp = await client.get(url, params={"per_page": 100, "page": page})
            resp.raise_for_status()
            batch = resp.json()
            items.extend(batch)
            if len(batch) < 100:
                return items
            page += 1
