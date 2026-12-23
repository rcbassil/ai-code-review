"""Tests for diff batching, incomplete reviews, review updates and model precedence."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from ai_code_review.config import ReviewConfig, load_config
from ai_code_review.context.batcher import format_file_diff, split_diff
from ai_code_review.context.diff_parser import parse_unified_diff
from ai_code_review.github.client import SUMMARY_MARKER, GitHubClient
from ai_code_review.github.sync import finding_marker, plan_comment_sync
from ai_code_review.llm.mock import MockLLMClient
from ai_code_review.models.diff import PullRequestDiff
from ai_code_review.models.findings import AgentName, Category, ReviewFinding, Severity
from ai_code_review.models.github import InlineCommentPayload, ReviewPayload
from ai_code_review.pipeline.orchestrator import ReviewPipeline


def _diff(files: int, lines: int) -> PullRequestDiff:
    text = ""
    for n in range(files):
        body = "".join(f"+value_{n}_{i} = {i}\n" for i in range(lines))
        text += (
            f"diff --git a/f{n}.py b/f{n}.py\nnew file mode 100644\n--- /dev/null\n"
            f"+++ b/f{n}.py\n@@ -0,0 +1,{lines} @@\n{body}"
        )
    return parse_unified_diff(text)


def _config() -> ReviewConfig:
    cfg = ReviewConfig()
    cfg.context.enable_semgrep = False
    cfg.context.enable_ctags = False
    cfg.context.max_context_chars_per_agent = 4_000
    return cfg


def test_split_diff_keeps_every_line_within_budget() -> None:
    pr_diff = _diff(files=3, lines=300)
    batches, truncated = split_diff(pr_diff, 2_000)

    assert len(batches) > 3
    assert not truncated
    seen = [
        (f.path, line.new_line, line.content)
        for batch in batches
        for f in batch.files
        for hunk in f.hunks
        for line in hunk.lines
    ]
    expected = [
        (f.path, line.new_line, line.content)
        for f in pr_diff.files
        for hunk in f.hunks
        for line in hunk.lines
    ]
    assert seen == expected
    for batch in batches:
        assert sum(len(format_file_diff(f)) + 2 for f in batch.files) <= 2_000


class FailingClient(MockLLMClient):
    def __init__(self, failing: str) -> None:
        super().__init__()
        self.failing = failing

    async def structured_completion(self, **kwargs):
        if kwargs["agent_name"] == self.failing:
            raise RuntimeError("provider unavailable")
        return await super().structured_completion(**kwargs)


async def test_every_batch_is_reviewed(tmp_path: Path) -> None:
    result = await ReviewPipeline(_config(), llm_client=MockLLMClient()).run(
        tmp_path, _diff(files=3, lines=100)
    )

    assert not result.incomplete
    assert {f.path for f in result.final_findings} == {"f0.py", "f1.py", "f2.py"}
    assert len(result.metrics.agents) == 5


async def test_failed_agent_marks_review_incomplete_and_never_approves(tmp_path: Path) -> None:
    cfg = _config()
    cfg.github.review_event = "APPROVE"
    result = await ReviewPipeline(cfg, llm_client=FailingClient("security_agent")).run(
        tmp_path, _diff(files=1, lines=5)
    )

    assert result.incomplete
    assert "This review is incomplete" in result.review_payload.body
    assert result.review_payload.event == "COMMENT"


async def test_batches_over_the_cap_are_reported(tmp_path: Path) -> None:
    cfg = _config()
    cfg.context.max_diff_batches = 1
    result = await ReviewPipeline(cfg, llm_client=MockLLMClient()).run(
        tmp_path, _diff(files=3, lines=100)
    )

    assert result.incomplete
    assert "f2.py" in result.incomplete_reasons[0]


def _comment(line: int, title: str, suggestion: bool = False) -> InlineCommentPayload:
    finding = ReviewFinding(
        path="a.py",
        line=line,
        severity=Severity.HIGH,
        category=Category.LOGIC,
        title=title,
        comment="details",
        source_agent=AgentName.LOGIC,
    )
    fence = "\n```suggestion\nx = 1\n```" if suggestion else ""
    return InlineCommentPayload(
        path="a.py", line=line, body=f"{title}{fence}\n{finding_marker(finding)}"
    )


def _posted(comment: InlineCommentPayload, comment_id: int, line: int | None) -> dict:
    return {
        "id": comment_id,
        "path": comment.path,
        "side": "RIGHT",
        "line": line,
        "body": comment.body,
        "user": {"login": "github-actions[bot]"},
    }


def test_plan_comment_sync_matches_moved_findings_and_disarms_suggestions() -> None:
    old = _comment(10, "Missing None check", suggestion=True)
    moved = _comment(40, "Missing None check", suggestion=True)
    other = _comment(90, "Unclosed file handle")

    post, updates = plan_comment_sync([moved, other], [_posted(old, 1, 10)])

    assert post == [other]
    assert updates[0][0] == 1
    assert "```suggestion" not in updates[0][1]


def test_plan_comment_sync_reposts_outdated_findings() -> None:
    comment = _comment(10, "Missing None check")

    post, updates = plan_comment_sync([comment], [_posted(comment, 1, None)])

    assert post == [comment]
    assert not updates


async def test_rerun_updates_summary_instead_of_posting_again() -> None:
    comment = _comment(10, "Missing None check")
    writes: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/user":
            return httpx.Response(403)
        if request.method == "GET" and path.endswith("/reviews"):
            review = {"id": 7, "body": SUMMARY_MARKER, "user": {"login": "github-actions[bot]"}}
            return httpx.Response(200, json=[review])
        if request.method == "GET":
            return httpx.Response(200, json=[_posted(comment, 1, 10)])
        writes.append((request.method, path))
        return httpx.Response(200, json={"id": 7, "body": json.loads(request.content)["body"]})

    cfg = ReviewConfig()
    cfg.github.token = "test-token"
    cfg.github.rerun_mode = "update"
    gh = GitHubClient(cfg.github, transport=httpx.MockTransport(handler))

    result = await gh.post_review(
        "o/r", 1, ReviewPayload(body=SUMMARY_MARKER + " new", comments=[comment])
    )

    assert result.posted
    assert result.inline_comments_count == 0
    assert writes == [("PUT", "/repos/o/r/pulls/1/reviews/7")]


def test_config_file_model_is_kept_unless_env_is_non_empty(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("models:\n  default: openai/gpt-4.1\n", encoding="utf-8")

    monkeypatch.setenv("AI_REVIEW_MODEL", "")
    assert load_config(path).models.default == "openai/gpt-4.1"
    monkeypatch.setenv("AI_REVIEW_MODEL", "anthropic/other")
    assert load_config(path).models.default == "anthropic/other"


def _replace_client(writes: list[str], post_status: int = 200) -> GitHubClient:
    """A PR with one summary, two bot comments (one replied to) and a human's copy."""
    bot = {"login": "github-actions[bot]"}
    plain = _posted(_comment(10, "Missing None check"), 1, 10)
    discussed = _posted(_comment(60, "Unclosed file handle"), 2, 60)
    reply = {"id": 3, "in_reply_to_id": 2, "body": "why?", "user": {"login": "dev"}}
    spoofed = {**plain, "id": 4, "user": {"login": "dev"}}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/user":
            return httpx.Response(403)
        if request.method == "GET" and path.endswith("/reviews"):
            review = {"id": 7, "node_id": "R7", "body": SUMMARY_MARKER, "user": bot}
            return httpx.Response(200, json=[review])
        if request.method == "GET":
            return httpx.Response(200, json=[plain, discussed, reply, spoofed])
        writes.append(f"{request.method} {path}")
        if path == "/graphql":
            return httpx.Response(200, json={"data": {}})
        if request.method == "DELETE":
            return httpx.Response(204)
        body = json.loads(request.content)
        writes.append(f"comments={len(body['comments'])}")
        return httpx.Response(post_status, json={"id": 8})

    cfg = ReviewConfig()
    cfg.github.token = "test-token"
    return GitHubClient(cfg.github, transport=httpx.MockTransport(handler))


def _rerun_payload() -> ReviewPayload:
    return ReviewPayload(
        body=SUMMARY_MARKER,
        comments=[_comment(10, "Missing None check"), _comment(60, "Unclosed file handle")],
    )


async def test_replace_posts_first_then_removes_only_undiscussed_bot_comments() -> None:
    writes: list[str] = []

    result = await _replace_client(writes).post_review("o/r", 1, _rerun_payload())

    assert writes == [
        "POST /repos/o/r/pulls/1/reviews",
        "comments=1",  # the discussed finding is not repeated
        "DELETE /repos/o/r/pulls/comments/1",
        "POST /graphql",
    ]
    assert (result.removed_comments_count, result.hidden_reviews_count) == (1, 1)
    assert result.warning is None


async def test_replace_removes_nothing_when_the_run_is_incomplete() -> None:
    writes: list[str] = []

    await _replace_client(writes).post_review("o/r", 1, _rerun_payload(), incomplete=True)

    assert writes == ["POST /repos/o/r/pulls/1/reviews", "comments=0"]


async def test_replace_removes_nothing_when_posting_fails() -> None:
    writes: list[str] = []

    result = await _replace_client(writes, post_status=422).post_review(
        "o/r", 1, _rerun_payload()
    )

    assert not result.posted
    assert writes == ["POST /repos/o/r/pulls/1/reviews", "comments=1"]
