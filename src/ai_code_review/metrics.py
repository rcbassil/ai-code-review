"""Metrics aggregation helpers for ReviewMetrics."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

from ai_code_review.models.findings import ReviewFinding
from ai_code_review.models.metrics import (
    AgentMetric,
    ContextMetric,
    LLMCallMetric,
    PipelineFunnelMetric,
    ReviewMetrics,
)


def aggregate_agent_metric(
    *,
    agent_name: str,
    model: str,
    calls: list[LLMCallMetric],
    wall_latency_ms: float,
    findings_produced: int,
    context_chars: int = 0,
    error: str | None = None,
) -> AgentMetric:
    """Aggregate per-call LLM telemetry into a single AgentMetric."""
    status = "failed" if error and not calls else ("failed" if error else "completed")
    return AgentMetric(
        agent_name=agent_name,
        model=model,
        status=status,
        latency_ms=round(wall_latency_ms, 2),
        prompt_tokens=sum(c.prompt_tokens for c in calls),
        completion_tokens=sum(c.completion_tokens for c in calls),
        total_tokens=sum(c.total_tokens for c in calls),
        cached_tokens=sum(c.cached_tokens for c in calls),
        cost_usd=round(sum(c.cost_usd for c in calls), 6),
        calls=len(calls),
        retries=sum(c.retries for c in calls),
        repair_attempts=sum(c.repair_attempts for c in calls),
        findings_produced=findings_produced,
        error=error,
        context_chars=context_chars,
    )


def merge_agent_metrics(metrics: list[AgentMetric]) -> AgentMetric:
    """Combine one agent's per-batch metrics into a single row."""
    errors = list(dict.fromkeys(m.error for m in metrics if m.error))
    summed = {
        name: sum(getattr(m, name) for m in metrics)
        for name in (
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cached_tokens",
            "cost_usd",
            "calls",
            "retries",
            "repair_attempts",
            "findings_produced",
            "context_chars",
        )
    }
    return metrics[0].model_copy(
        update={
            **summed,
            "latency_ms": round(summed["latency_ms"], 2),
            "cost_usd": round(summed["cost_usd"], 6),
            "status": "failed" if errors else "completed",
            "error": "; ".join(errors) or None,
        }
    )


def build_review_metrics(
    *,
    run_id: str,
    started_at: datetime,
    total_wall_ms: float,
    parallel_agents_wall_ms: float,
    dedup_ms: float,
    filter_ms: float,
    github_post_ms: float,
    context_metric: ContextMetric,
    agent_metrics: list[AgentMetric],
    llm_calls: list[LLMCallMetric],
    raw_count: int,
    after_dedup_count: int,
    deterministic_merged_count: int,
    filter_dropped_count: int,
    filter_merged_count: int,
    final_findings: list[ReviewFinding],
    inline_posted: int = 0,
    out_of_diff_count: int = 0,
) -> ReviewMetrics:
    """Assemble final ReviewMetrics including speedup ratio and funnel breakdowns."""
    specialist_sum = sum(a.latency_ms for a in agent_metrics if a.agent_name != "filter_agent")
    speedup = (
        round(specialist_sum / parallel_agents_wall_ms, 2) if parallel_agents_wall_ms > 0 else 1.0
    )

    by_severity = dict(Counter(f.severity.value for f in final_findings))
    by_category = dict(Counter(f.category.value for f in final_findings))
    consensus_count = sum(1 for f in final_findings if len(f.detected_by_agents) > 1)
    avg_conf = (
        round(sum(f.confidence for f in final_findings) / len(final_findings), 3)
        if final_findings
        else 0.0
    )

    funnel = PipelineFunnelMetric(
        raw_findings=raw_count,
        after_deterministic_dedup=after_dedup_count,
        deterministic_merged_count=deterministic_merged_count,
        after_filter_agent=len(final_findings),
        filter_dropped_count=filter_dropped_count,
        filter_merged_count=filter_merged_count,
        inline_comments_posted=inline_posted,
        out_of_diff_findings=out_of_diff_count,
        multi_agent_consensus_findings=consensus_count,
        avg_confidence=avg_conf,
        by_severity=by_severity,
        by_category=by_category,
    )

    return ReviewMetrics(
        run_id=run_id,
        started_at=started_at,
        completed_at=datetime.now(UTC),
        total_wall_ms=round(total_wall_ms, 2),
        parallel_agents_wall_ms=round(parallel_agents_wall_ms, 2),
        dedup_ms=round(dedup_ms, 2),
        filter_ms=round(filter_ms, 2),
        github_post_ms=round(github_post_ms, 2),
        parallel_speedup_ratio=speedup,
        total_prompt_tokens=sum(c.prompt_tokens for c in llm_calls),
        total_completion_tokens=sum(c.completion_tokens for c in llm_calls),
        total_cached_tokens=sum(c.cached_tokens for c in llm_calls),
        total_tokens=sum(c.total_tokens for c in llm_calls),
        total_cost_usd=round(sum(c.cost_usd for c in llm_calls), 6),
        total_calls=len(llm_calls),
        total_retries=sum(c.retries for c in llm_calls),
        total_errors=sum(1 for c in llm_calls if not c.success),
        context=context_metric,
        agents=agent_metrics,
        llm_calls=llm_calls,
        funnel=funnel,
    )
