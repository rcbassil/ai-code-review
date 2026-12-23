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
from ai_code_review.metrics import build_review_metrics, merge_agent_metrics
from ai_code_review.models.context import ReviewContext
from ai_code_review.models.diff import PullRequestDiff
from ai_code_review.models.findings import (
    DeduplicationGroup,
    FindingDecision,
    ReviewFinding,
)
from ai_code_review.models.github import ReviewPayload
from ai_code_review.models.metrics import AgentMetric, LLMCallMetric, ReviewMetrics
from ai_code_review.pipeline.decision_log import (
    FilterTrace,
    build_filter_decisions,
    log_decisions,
)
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
    incomplete_reasons: list[str] = Field(default_factory=list)
    filter_decisions: list[FindingDecision] = Field(default_factory=list)

    @property
    def incomplete(self) -> bool:
        return bool(self.incomplete_reasons)


def _scope_context(context: ReviewContext, batch: PullRequestDiff) -> ReviewContext:
    """Limit per-file context to the files in one batch."""
    paths = {f.path.lstrip("./") for f in batch.files}
    return context.model_copy(
        update={
            "semgrep_findings": [f for f in context.semgrep_findings if f.path in paths],
            "enclosing_symbols_by_file": {
                p: s for p, s in context.enclosing_symbols_by_file.items() if p in paths
            },
        }
    )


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

        # 2. Split the diff into batches and run all 4 specialists on each one
        batches, truncated_paths = context_builder.split_into_batches(pr_diff)
        max_batches = self.config.context.max_diff_batches
        skipped_batches = batches[max_batches:]
        batches = batches[:max_batches]
        incomplete = self._coverage_gaps(pr_diff, skipped_batches, truncated_paths)

        specialists = self._build_specialists()
        limit = asyncio.Semaphore(self.config.litellm.max_concurrency)

        async def _review(agent: SpecialistAgent, batch: PullRequestDiff):
            context_slice = context_builder.slice_for_agent(
                agent.agent_name, batch, _scope_context(context, batch)
            )
            async with limit:
                return await agent.review(context_slice)

        jobs = [(idx, agent) for idx in range(len(batches)) for agent in specialists]
        parallel_start = time.perf_counter()
        job_results = await asyncio.gather(*(_review(a, batches[i]) for i, a in jobs))
        parallel_wall_ms = (time.perf_counter() - parallel_start) * 1000.0

        raw_findings: list[ReviewFinding] = []
        batch_of: dict[str, int] = {}
        metrics_by_agent: dict[str, list[AgentMetric]] = {}
        all_llm_calls: list[LLMCallMetric] = []
        summaries: dict[str, list[str]] = {}

        for (idx, agent), (findings, metric, calls, summary) in zip(jobs, job_results, strict=True):
            name = agent.agent_name.value
            raw_findings.extend(findings)
            batch_of.update({f.id: idx for f in findings})
            metrics_by_agent.setdefault(name, []).append(metric)
            all_llm_calls.extend(calls)
            summaries.setdefault(name, []).append(summary)
            if metric.error:
                incomplete.append(f"{name} failed on batch {idx + 1} of {len(batches)}")

        agent_metrics = [merge_agent_metrics(m) for m in metrics_by_agent.values()]
        agent_summaries = {name: " ".join(parts) for name, parts in summaries.items()}

        # 3. Deterministic deduplication (zero tokens)
        dedup_start = time.perf_counter()
        deduped_findings, dedup_groups = deduplicate_findings(raw_findings, self.config.dedupe)
        dedup_ms = (time.perf_counter() - dedup_start) * 1000.0
        det_merged_count = sum(len(g.merged_ids) for g in dedup_groups)

        # 4. Filter & Critic Agent, run per batch so it sees the matching diff
        filter_start = time.perf_counter()
        filter_agent = FilterAgent(
            self.llm_client,
            self.config.models.model_for("filter"),
            self.config.filter,
        )
        grouped: dict[int, list[ReviewFinding]] = {}
        for finding in deduped_findings:
            grouped.setdefault(batch_of[finding.id], []).append(finding)

        traces: dict[str, FilterTrace] = {}

        async def _filter(batch: PullRequestDiff, candidates: list[ReviewFinding]):
            async with limit:
                return await filter_agent.filter_findings(batch, context, candidates, traces)

        filter_jobs = [(batches[i], c) for i, c in sorted(grouped.items())] or [(pr_diff, [])]
        filter_results = await asyncio.gather(*(_filter(b, c) for b, c in filter_jobs))
        filter_ms = (time.perf_counter() - filter_start) * 1000.0

        survivors: list[ReviewFinding] = []
        filter_dropped = filter_merged = 0
        filter_metrics: list[AgentMetric] = []
        filter_summaries: list[str] = []
        for kept, dropped, merged, metric, calls, summary in filter_results:
            survivors.extend(kept)
            filter_dropped += dropped
            filter_merged += merged
            filter_metrics.append(metric)
            all_llm_calls.extend(calls)
            filter_summaries.append(summary)
            if metric.error:
                incomplete.append("filter_agent failed; some findings were not critiqued")

        # Apply the ordering and the findings cap across all batches
        final_findings = filter_agent.apply_thresholds(survivors)
        filter_dropped += len(survivors) - len(final_findings)
        agent_metrics.append(merge_agent_metrics(filter_metrics))
        decisions = build_filter_decisions(
            deduped_findings, traces, final_findings, self.config.filter
        )
        log_decisions(raw_findings, dedup_groups, decisions)
        filter_summary = "\n\n".join(filter_summaries)

        # Summaries from a run with no working agent must not read as a clean result
        if incomplete and not final_findings:
            filter_summary = "No findings were produced, but parts of this change were not reviewed."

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
            incomplete_reasons=incomplete,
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
            incomplete_reasons=incomplete,
            filter_decisions=decisions,
        )

    def _coverage_gaps(
        self,
        pr_diff: PullRequestDiff,
        skipped_batches: list[PullRequestDiff],
        truncated_paths: list[str],
    ) -> list[str]:
        """Describe any part of the change that no agent will see."""
        gaps: list[str] = []
        no_patch = [
            f.path
            for f in pr_diff.files
            if not f.hunks and not f.is_binary and f.additions + f.deletions > 0
        ]
        if no_patch:
            gaps.append(f"No patch available (file too large): {', '.join(no_patch)}")
        if skipped_batches:
            paths = sorted({f.path for batch in skipped_batches for f in batch.files})
            gaps.append(
                f"Diff exceeded max_diff_batches; not fully reviewed: {', '.join(paths)}"
            )
        if truncated_paths:
            gaps.append(f"Very long lines were cut off in: {', '.join(truncated_paths)}")
        return gaps
