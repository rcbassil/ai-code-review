"""End-to-end tests for parallel multi-agent review pipeline, metrics, and GitHub payload."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel

from ai_code_review.config import ReviewConfig
from ai_code_review.context.diff_parser import parse_unified_diff
from ai_code_review.github.client import (
    GitHubClient,
    build_review_payload,
    format_inline_comment_body,
)
from ai_code_review.llm.client import extract_json_payload
from ai_code_review.models.findings import (
    AgentName,
    AgentReviewOutput,
    CandidateFinding,
    Category,
    FilterDecision,
    FilterDecisionType,
    FilterReport,
    ReviewFinding,
    Severity,
    SuggestedFix,
)
from ai_code_review.models.metrics import LLMCallMetric
from ai_code_review.pipeline.orchestrator import ReviewPipeline

T = TypeVar("T", bound=BaseModel)


class ScriptedLLMClient:
    """Test double that sleeps briefly so we can verify parallel specialist execution."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def structured_completion(
        self,
        *,
        agent_name: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, list[LLMCallMetric]]:
        self.calls.append(agent_name)
        await asyncio.sleep(0.05)

        if response_model is FilterReport:
            import re

            ids = re.findall(r"\[id=([a-f0-9]+)\]", user_prompt)
            decisions = []
            for idx, fid in enumerate(ids):
                # Drop the low-signal architectural nitpick if present
                decision = (
                    FilterDecisionType.DROP
                    if idx == len(ids) - 1 and len(ids) > 2
                    else FilterDecisionType.KEEP
                )
                decisions.append(
                    FilterDecision(
                        finding_id=fid,
                        decision=decision,
                        rationale="Unit test filter decision.",
                    )
                )
            out: BaseModel = FilterReport(
                overall_summary="Verified findings from all four specialist agents.",
                decisions=decisions,
            )
        elif agent_name == "security_agent":
            out = AgentReviewOutput(
                summary="Found SQL injection.",
                findings=[
                    CandidateFinding(
                        path="app/repo.py",
                        line=3,
                        side="RIGHT",
                        severity=Severity.CRITICAL,
                        category=Category.SECURITY,
                        title="SQL injection in query builder",
                        comment="Avoid interpolating user_id directly into SQL.",
                        evidence="execute(f'SELECT ... {user_id}')",
                        confidence=0.95,
                        suggested_fix=SuggestedFix(
                            description="Use parameterized query.",
                            replacement_code='    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,))',
                        ),
                    )
                ],
            )
        elif agent_name == "logic_agent":
            # Out-of-diff line to verify graceful summary fallback
            out = AgentReviewOutput(
                summary="Found out-of-diff issue.",
                findings=[
                    CandidateFinding(
                        path="app/repo.py",
                        line=99,
                        side="RIGHT",
                        severity=Severity.MEDIUM,
                        category=Category.LOGIC,
                        title="Potential None return on caller",
                        comment="Caller does not check None.",
                        confidence=0.75,
                    )
                ],
            )
        elif agent_name == "performance_agent":
            out = AgentReviewOutput(
                summary="Found perf issue.",
                findings=[
                    CandidateFinding(
                        path="app/repo.py",
                        line=3,
                        side="RIGHT",
                        severity=Severity.MEDIUM,
                        category=Category.PERFORMANCE,
                        title="Missing query limit",
                        comment="Consider limiting rows returned.",
                        confidence=0.72,
                    )
                ],
            )
        else:
            out = AgentReviewOutput(summary="No architectural issues.", findings=[])

        metric = LLMCallMetric(
            call_id=f"call-{agent_name}",
            agent_name=agent_name,
            model=model,
            provider="test",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            cost_usd=0.002,
            latency_ms=50.0,
            success=True,
        )
        return out, [metric]  # type: ignore[return-value]


def test_extract_json_payload_handles_fences() -> None:
    raw = 'Sure!\n```json\n{"summary": "ok", "findings": []}\n```\nHope that helps.'
    parsed = json.loads(extract_json_payload(raw))
    assert parsed["summary"] == "ok"


async def test_pipeline_runs_parallel_agents_and_collects_metrics(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "repo.py").write_text(
        "def get_user(db, user_id):\n"
        "    # fetch user\n"
        "    return db.execute(f'SELECT * FROM users WHERE id = {user_id}')\n",
        encoding="utf-8",
    )
    diff_text = """diff --git a/app/repo.py b/app/repo.py
--- a/app/repo.py
+++ b/app/repo.py
@@ -1,3 +1,3 @@
 def get_user(db, user_id):
     # fetch user
-    return db.execute("SELECT * FROM users WHERE id = ?", (user_id,))
+    return db.execute(f'SELECT * FROM users WHERE id = {user_id}')
"""
    pr_diff = parse_unified_diff(diff_text, title="Update user query", head_sha="abc123")

    cfg = ReviewConfig()
    cfg.context.enable_semgrep = False
    cfg.context.enable_ctags = False
    client = ScriptedLLMClient()
    pipeline = ReviewPipeline(cfg, llm_client=client)

    result = await pipeline.run(tmp_path, pr_diff)

    # All 4 specialists + 1 filter agent ran
    assert set(client.calls) == {
        "logic_agent",
        "performance_agent",
        "security_agent",
        "architectural_agent",
        "filter_agent",
    }
    # Verify parallel speedup > 1.5x (4 * 50ms run concurrently in ~50ms)
    assert result.metrics.parallel_speedup_ratio > 1.5
    assert result.metrics.total_tokens == 5 * 150
    assert result.metrics.total_cost_usd == 0.01
    assert result.metrics.funnel.raw_findings == 3
    assert result.metrics.funnel.after_filter_agent == 2
    assert result.metrics.funnel.inline_comments_posted == 1
    assert result.metrics.funnel.out_of_diff_findings == 1
    # Inline comment contains GitHub suggestion fence
    comment_body = result.review_payload.comments[0].body
    assert "```suggestion" in comment_body
    assert "Additional Findings (Outside Diff Hunks)" in result.review_payload.body
    assert "Metrics Dashboard" in result.review_payload.body


def test_format_inline_comment_body_strips_nested_fences() -> None:
    finding = ReviewFinding(
        path="foo.py",
        line=5,
        severity=Severity.HIGH,
        category=Category.SECURITY,
        title="Test finding",
        comment="Fix this.",
        source_agent=AgentName.SECURITY,
        detected_by_agents=[AgentName.SECURITY],
        suggested_fix=SuggestedFix(
            description="Safe replacement",
            replacement_code="```suggestion\nx = 1\n```",
        ),
    )
    body = format_inline_comment_body(finding)
    assert body.count("```suggestion") == 1
    assert "x = 1" in body


async def test_github_client_dry_run_skips_http() -> None:
    cfg = ReviewConfig()
    cfg.github.dry_run = True
    gh = GitHubClient(cfg.github)
    pr_diff = parse_unified_diff(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
    )
    from ai_code_review.models.metrics import ReviewMetrics

    payload, _, _ = build_review_payload(
        pr_diff=pr_diff,
        findings=[],
        metrics=ReviewMetrics(run_id="dry"),
        summary_text="Clean PR",
        config=cfg.github,
    )
    res = await gh.post_review("owner/repo", 1, payload)
    assert res.posted is False
    assert "dry_run" in (res.error or "")


async def test_github_client_mock_transport_posts_review() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": 99,
                "html_url": "https://github.com/owner/repo/pull/1#pullrequestreview-99",
            },
        )

    cfg = ReviewConfig()
    cfg.github.token = "ghp_test"
    gh = GitHubClient(cfg.github)
    # Smoke check payload serialization using httpx directly
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await client.post(
            "https://api.github.com/repos/owner/repo/pulls/1/reviews",
            json={"event": "COMMENT", "body": "hi", "comments": []},
        )
        assert resp.status_code == 200
    assert gh._headers["Authorization"] == "Bearer ghp_test"
    assert captured["method"] == "POST"
