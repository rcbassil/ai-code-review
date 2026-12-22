"""End-to-end multi-agent review pipeline orchestrator."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from ai_code_review.agents import (
    ArchitecturalAgent,
    FilterAgent,
    LogicAgent,
    PerformanceAgent,
    SecurityAgent,
)
from ai_code_review.agents.base import SpecialistAgent, StructuredLLMClient
from ai_code_review.config import ReviewConfig
from ai_code_review.context import ContextBuilder
from ai_code_review.github import build_review_payload
from ai_code_review.llm import LiteLLMClient, MockLLMClient
from ai_code_review.metrics import build_review_metrics
from ai_code_review.models.context import ReviewContext
from ai_code_review.models.diff import PullRequestDiff
from ai_code_review.models.findings import DeduplicationGroup, ReviewFinding
from ai_code_review.models.github import ReviewPayload
from ai_code_review.models.metrics import AgentMetric, LLMCallMetric, ReviewMetrics
from ai_code_review.pipeline.dedup import deduplicate_findings


class ReviewResult(BaseModel):
    """Complete output of an AI code review pipeline execution."""

    run_id: str
    pr_title: str
    summary: str
    agent_summaries: dict[str, str] = Field(default_factory=dict)
    raw_findings: list[ReviewFinding] = Field(default_factory=list)
    deduplicated_findings: list[ReviewFinding] = Field(default_factory=list)
    dedup_groups: list[DeduplicationGroup] = Field(default_factory=list)
    final_findings: list[ReviewFinding] = Field(default_factory=list)
    inline_findings: list[ReviewFinding] = Field(default_factory=list)
    out_of_diff_findings: list[ReviewFinding] = Field(default_factory=list)
    review_payload: ReviewPayload
    context: ReviewContext
    metrics: ReviewMetrics


class ReviewPipeline:
    """Runs Context -> 4 Parallel Agents -> Deterministic Dedup -> Filter Agent -> GitHub Payload."""

    def __init__(
        self,
        config: ReviewConfig,
        llm_client: StructuredLLMClient | None = None,
    ) -> None:
        self.config = config
        if llm_client is not None:
            self.llm_client = llm_client
        elif config.litellm.mock_mode:
            self.llm_client = MockLLMClient()
        else:
            self.llm_client = LiteLLMClient(
                config.litellm,
                fallbacks=config.models.fallbacks,
            )

    def _build_specialists(self) -> list[SpecialistAgent]:
        return [
            LogicAgent(self.llm_client, self.config.models.model_for("logic")),
            PerformanceAgent(self.llm_client, self.config.models.model_for("performance")),
            SecurityAgent(self.llm_client, self.config.models.model_for("security")),
            ArchitecturalAgent(self.llm_client, self.config.models.model_for("architectural")),
        ]

    async def run(
        self,
        repo_root: Path,
        pr_diff: PullRequestDiff,
    ) -> ReviewResult:
        run_id = uuid4().hex[:12]
        started_at = datetime.now(UTC)
        total_start = time.perf_counter()

        # 1. Context enrichment (Semgrep + Tree-sitter + Universal Ctags + NetworkX)
        context_builder = ContextBuilder(self.config.context)
        context, context_metric = context_builder.build(repo_root, pr_diff)

        # 2. Fan out all 4 specialist agents in parallel
        specialists = self._build_specialists()
        parallel_start = time.perf_counter()
        tasks = [
            agent.review(context_builder.slice_for_agent(agent.agent_name, pr_diff, context))
            for agent in specialists
        ]
        specialist_results = await asyncio.gather(*tasks)
        parallel_wall_ms = (time.perf_counter() - parallel_start) * 1000.0

        raw_findings: list[ReviewFinding] = []
        agent_metrics: list[AgentMetric] = []
        all_llm_calls: list[LLMCallMetric] = []
        agent_summaries: dict[str, str] = {}

        for agent, (findings, metric, calls, summary) in zip(
            specialists, specialist_results, strict=True
        ):
            raw_findings.extend(findings)
            agent_metrics.append(metric)
            all_llm_calls.extend(calls)
            agent_summaries[agent.agent_name.value] = summary

        # 3. Deterministic deduplication (zero tokens)
        dedup_start = time.perf_counter()
        deduped_findings, dedup_groups = deduplicate_findings(raw_findings, self.config.dedupe)
        dedup_ms = (time.perf_counter() - dedup_start) * 1000.0
        det_merged_count = sum(len(g.merged_ids) for g in dedup_groups)

        # 4. Final Filter & Critic Agent (false positive removal + semantic dedup + fix validation)
        filter_start = time.perf_counter()
        filter_agent = FilterAgent(
            self.llm_client,
            self.config.models.model_for("filter"),
            self.config.filter,
        )
        (
            final_findings,
            filter_dropped,
            filter_merged,
            filter_metric,
            filter_calls,
            filter_summary,
        ) = await filter_agent.filter_findings(pr_diff, context, deduped_findings)
        filter_ms = (time.perf_counter() - filter_start) * 1000.0

        agent_metrics.append(filter_metric)
        all_llm_calls.extend(filter_calls)

        total_wall_ms = (time.perf_counter() - total_start) * 1000.0

        # 5. Aggregate metrics & build GitHub review payload
        metrics = build_review_metrics(
            run_id=run_id,
            started_at=started_at,
            total_wall_ms=total_wall_ms,
            parallel_agents_wall_ms=parallel_wall_ms,
            dedup_ms=dedup_ms,
            filter_ms=filter_ms,
            github_post_ms=0.0,
            context_metric=context_metric,
            agent_metrics=agent_metrics,
            llm_calls=all_llm_calls,
            raw_count=len(raw_findings),
            after_dedup_count=len(deduped_findings),
            deterministic_merged_count=det_merged_count,
            filter_dropped_count=filter_dropped,
            filter_merged_count=filter_merged,
            final_findings=final_findings,
        )

        payload, inline_findings, out_of_diff = build_review_payload(
            pr_diff=pr_diff,
            findings=final_findings,
            metrics=metrics,
            summary_text=filter_summary,
            config=self.config.github,
        )

        return ReviewResult(
            run_id=run_id,
            pr_title=pr_diff.title,
            summary=filter_summary,
            agent_summaries=agent_summaries,
            raw_findings=raw_findings,
            deduplicated_findings=deduped_findings,
            dedup_groups=dedup_groups,
            final_findings=final_findings,
            inline_findings=inline_findings,
            out_of_diff_findings=out_of_diff,
            review_payload=payload,
            context=context,
            metrics=metrics,
        )
